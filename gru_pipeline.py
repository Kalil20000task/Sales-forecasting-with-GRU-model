"""
Walmart weekly sales forecasting with a GRU
===========================================
Deep Learning 2026 VII (Politecnico di Bari) - Retail Sales Forecasting assignment.

What this script does, end to end:
  1. Loads the Walmart Recruiting - Store Sales Forecasting data (train.csv,
     features.csv, stores.csv). Only the labelled train.csv is used; the
     competition test file is never touched.
  2. Builds a (store, dept) x week panel, a chronological train/val/test split
     and rolling forecast origins.
  3. Fits every data-dependent transformation (per-series scale, covariate
     mean/std) on the TRAINING weeks only.
  4. Trains a global GRU (one model shared by all store-dept series) that maps
     the last `window` weeks to direct forecasts for horizons 1..4 weeks.
  5. Compares it with a seasonal-naive baseline (value 52 weeks earlier).
  6. Reports MAE, RMSE, WAPE (+ MASE) per horizon, slices by store type,
     department, store and holiday weeks, and writes the analysis plots.
  7. Optional feature ablation: "base" (sales history + calendar/holidays)
     vs "cov" (base + temperature, fuel, markdowns, CPI, unemployment).

Getting the data (Kaggle account + accepted competition rules required):
    kaggle competitions download -c walmart-recruiting-store-sales-forecasting
    unzip walmart-recruiting-store-sales-forecasting.zip -d data
    cd data && unzip -o train.csv.zip && unzip -o features.csv.zip && cd ..
  -> data/train.csv, data/features.csv, data/stores.csv

Usage (e.g. in Colab with a T4):
    python gru_pipeline.py --data_dir data --out_dir outputs --features both
    python gru_pipeline.py --features cov --max_series 300 --max_epochs 10   # quick try

Holiday backtest (Thanksgiving/Christmas fall in the training part of the
default 70/15/15 split, so test them in a separate, earlier fold):
    python gru_pipeline.py --val_start 2011-08-26 --test_start 2011-10-28 \
        --test_end 2012-01-27 --out_dir outputs_holiday

Hyperparameter tuning (grid search, selection on VALIDATION WAPE only; the test
set is evaluated once, for the selected configuration):
    python gru_pipeline.py --features both --tune                  # default grid (18 configs)
    python gru_pipeline.py --features base --tune \
        --tune_grid '{"hidden":[32,64,128],"lr":[0.0003,0.001],"layers":[1,2]}'
    python gru_pipeline.py --features both --tune --tune_sample 8    # random search: 8 grid points
  Results are appended to <out_dir>/tuning/tuning_<features>.csv after every
  trial, so a run interrupted by a Colab disconnect resumes where it stopped.
"""

import argparse
import itertools
import json
import os
import platform
import random
import time
import warnings
from dataclasses import asdict, dataclass, replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

# Holiday weeks as defined by the competition (week-ending Friday dates).
HOLIDAYS = {
    "super_bowl": ["2010-02-12", "2011-02-11", "2012-02-10", "2013-02-08"],
    "labor_day": ["2010-09-10", "2011-09-09", "2012-09-07", "2013-09-06"],
    "thanksgiving": ["2010-11-26", "2011-11-25", "2012-11-23", "2013-11-29"],
    "christmas": ["2010-12-31", "2011-12-30", "2012-12-28", "2013-12-27"],
}

COVARIATES = ["Temperature", "Fuel_Price", "MarkDown1", "MarkDown2", "MarkDown3",
              "MarkDown4", "MarkDown5", "CPI", "Unemployment"]
MARKDOWNS = [c for c in COVARIATES if c.startswith("MarkDown")]


@dataclass
class Config:
    data_dir: str = "data"
    out_dir: str = "outputs"
    features: str = "cov"          # "base" | "cov" | "both" (= run ablation)
    window: int = 52               # input length in weeks
    season: int = 52               # seasonal period for seasonal-naive / lag feature
    max_horizon: int = 4           # model predicts h = 1..max_horizon
    report_horizons: tuple = (1, 2, 4)
    train_frac: float = 0.70
    val_frac: float = 0.15
    val_start: str = ""            # optional explicit cut dates (override fractions)
    test_start: str = ""
    test_end: str = ""             # optional: drop weeks after this date
    min_coverage: float = 1.0      # keep series observed in >= this share of weeks
    max_series: int = 0            # 0 = all series; >0 = reproducible random subset
    hidden: int = 64
    layers: int = 2
    dropout: float = 0.1
    emb_dim: int = 8
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-5
    max_epochs: int = 60
    patience: int = 8
    grad_clip: float = 1.0
    seed: int = 42
    # --- hyperparameter tuning (grid search) ---
    tune: bool = False             # run the grid search before the final evaluation
    tune_grid: str = ""            # JSON {param: [values]}; empty = DEFAULT_GRID
    tune_sample: int = 0           # >0: evaluate only this many random grid points
    tune_max_epochs: int = 0       # >0: cap epochs per trial; best config is then retrained in full


# Default search space: 3 x 3 x 2 = 18 configurations per feature set.
DEFAULT_GRID = {"hidden": [32, 64, 128], "lr": [3e-4, 1e-3, 3e-3], "dropout": [0.1, 0.3]}
# Only model/optimisation settings may be tuned. Data, split, horizon and seed
# settings are fixed so every trial is scored on exactly the same validation set.
TUNABLE = {"hidden", "layers", "dropout", "emb_dim", "batch_size", "lr",
           "weight_decay", "window", "grad_clip", "patience"}


# --------------------------------------------------------------------------
# Utilities
# --------------------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Logger:
    def __init__(self, path):
        self.f = open(path, "w")

    def __call__(self, *msg):
        line = " ".join(str(m) for m in msg)
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


# --------------------------------------------------------------------------
# 1. Data: panel, split, features
# --------------------------------------------------------------------------

class Panel:
    """All arrays needed by the model, indexed [series, week] (+ feature dim).

    Y      raw weekly sales, 0 where unobserved             [S, T]
    M      1 if the week is observed in train.csv           [S, T]
    Ys     Y / series scale (scale fitted on train weeks)   [S, T]
    D      calendar / holiday features (shared)             [T, Fd]
    C      store-level covariates, standardized             [n_store, T, Fc]
    static store index, dept index, numeric static feats
    """


def build_panel(cfg, log):
    train = pd.read_csv(os.path.join(cfg.data_dir, "train.csv"), parse_dates=["Date"])
    feats = pd.read_csv(os.path.join(cfg.data_dir, "features.csv"), parse_dates=["Date"])
    stores = pd.read_csv(os.path.join(cfg.data_dir, "stores.csv"))

    dates = pd.DatetimeIndex(np.sort(train["Date"].unique()))
    if cfg.test_end:
        dates = dates[dates <= pd.Timestamp(cfg.test_end)]
        train = train[train["Date"].isin(dates)]
    gaps = np.diff(dates.values).astype("timedelta64[D]").astype(int)
    assert (gaps == 7).all(), "Expected one row per week (regular 7-day spacing)."
    T = len(dates)

    # ---- series selection --------------------------------------------------
    n_all = train.groupby(["Store", "Dept"]).ngroups
    counts = train.groupby(["Store", "Dept"]).size()
    keep = counts[counts >= int(np.ceil(cfg.min_coverage * T))].index
    log(f"[data] {len(train):,} rows, {n_all} store-dept series, {T} weeks "
        f"({dates[0].date()} -> {dates[-1].date()})")
    log(f"[data] kept {len(keep)} series with coverage >= {cfg.min_coverage:.0%} "
        f"(dropped {n_all - len(keep)} incomplete series)")
    if cfg.max_series and len(keep) > cfg.max_series:
        rng = np.random.RandomState(cfg.seed)
        keep = keep[np.sort(rng.choice(len(keep), cfg.max_series, replace=False))]
        log(f"[data] random subset of {len(keep)} series (seed {cfg.seed})")

    piv = (train.set_index(["Store", "Dept", "Date"])["Weekly_Sales"]
           .unstack("Date").reindex(index=keep, columns=dates))
    M = piv.notna().values
    Y = piv.fillna(0.0).values.astype(np.float32)
    n_neg = int((Y[M] < 0).sum())
    n_zero = int((Y[M] == 0).sum())
    log(f"[data] observed values: {M.sum():,}; negative (returns) {n_neg:,}; "
        f"exact zero {n_zero:,} -> kept as-is")

    # ---- chronological split -----------------------------------------------
    if cfg.val_start:
        n_train = int(dates.searchsorted(pd.Timestamp(cfg.val_start)))
    else:
        n_train = int(round(cfg.train_frac * T))
    if cfg.test_start:
        n_trval = int(dates.searchsorted(pd.Timestamp(cfg.test_start)))
    else:
        n_trval = n_train + int(round(cfg.val_frac * T))
    split = {"train": (0, n_train), "val": (n_train, n_trval), "test": (n_trval, T)}
    for k, (a, b) in split.items():
        log(f"[split] {k:5s}: weeks {a:3d}-{b - 1:3d}  "
            f"{dates[a].date()} -> {dates[b - 1].date()}  ({b - a} weeks)")

    # ---- per-series scale, fitted on training weeks only ---------------------
    tr_abs = np.where(M[:, :n_train], np.abs(Y[:, :n_train]), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        scale = np.nanmean(tr_abs, axis=1)
    scale = np.where(np.isfinite(scale) & (scale > 1.0), scale, 1.0).astype(np.float32)
    Ys = Y / scale[:, None]

    # MASE denominator: mean |y_t - y_{t-52}| over training weeks (seasonal scale)
    m = cfg.season
    if n_train > m:
        d = np.abs(Y[:, m:n_train] - Y[:, :n_train - m])
        dm = M[:, m:n_train] & M[:, :n_train - m]
        mase_scale = np.where(dm.sum(1) > 0, (d * dm).sum(1) / np.maximum(dm.sum(1), 1), np.nan)
    else:
        mase_scale = np.full(len(Y), np.nan)
    mase_scale = np.where(mase_scale > 0, mase_scale, np.nan)

    # ---- calendar / holiday features (known in advance) ----------------------
    hol = train.groupby("Date")["IsHoliday"].max().reindex(dates).fillna(False)
    dcols = {"is_holiday": hol.values.astype(np.float32)}
    for name, ds in HOLIDAYS.items():
        dcols[f"hol_{name}"] = dates.isin(pd.to_datetime(ds)).astype(np.float32)
    woy = dates.isocalendar().week.values.astype(np.float32)
    dcols["woy_sin"] = np.sin(2 * np.pi * woy / 52.1775)
    dcols["woy_cos"] = np.cos(2 * np.pi * woy / 52.1775)
    D = np.stack(list(dcols.values()), axis=1).astype(np.float32)
    hol_type = np.array(["none"] * T, dtype=object)
    for name, ds in HOLIDAYS.items():
        hol_type[dates.isin(pd.to_datetime(ds))] = name

    # ---- store covariates, standardized with training-week statistics -------
    store_ids = sorted(piv.index.get_level_values("Store").unique())
    s2i = {s: i for i, s in enumerate(store_ids)}
    f = feats.drop_duplicates(["Store", "Date"]).set_index(["Store", "Date"])[COVARIATES]
    f = f.reindex(pd.MultiIndex.from_product([store_ids, dates]))
    arr = f.values.astype(np.float64).reshape(len(store_ids), T, len(COVARIATES))
    md_idx = [COVARIATES.index(c) for c in MARKDOWNS]
    md_missing = np.isnan(arr[..., md_idx]).any(-1).astype(np.float32)
    miss_share = np.isnan(arr[:, :n_train]).mean(axis=(0, 1))
    log("[data] missing share in training weeks: " +
        ", ".join(f"{c}={s:.0%}" for c, s in zip(COVARIATES, miss_share)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu = np.nanmean(arr[:, :n_train], axis=(0, 1))
        sd = np.nanstd(arr[:, :n_train], axis=(0, 1))
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    # Missing values -> 0 after standardization (= training mean) + missing flag.
    arr = np.nan_to_num((arr - mu) / sd, nan=0.0)
    C = np.concatenate([arr, md_missing[..., None]], axis=-1).astype(np.float32)

    # ---- static features ------------------------------------------------------
    idx = piv.index.to_frame(index=False)
    st = stores.set_index("Store").reindex(idx["Store"])
    depts = sorted(idx["Dept"].unique())
    d2i = {d: i for i, d in enumerate(depts)}
    store_of = idx["Store"].map(s2i).values
    dept_of = idx["Dept"].map(d2i).values
    types = ["A", "B", "C"]
    type_oh = np.stack([(st["Type"].values == t) for t in types], 1).astype(np.float32)
    size = st["Size"].values.astype(np.float64)
    size = ((size - size.mean()) / (size.std() + 1e-9)).astype(np.float32)
    static_num = np.concatenate([type_oh, size[:, None]], 1)

    P = Panel()
    P.dates, P.T, P.split = dates, T, split
    P.series = idx
    P.store_type = st["Type"].values
    P.Y, P.M, P.Ys, P.scale, P.mase_scale = Y, M, Ys.astype(np.float32), scale, mase_scale
    P.D, P.dcols, P.C, P.hol_type = D, list(dcols), C, hol_type
    P.store_of, P.dept_of, P.static_num = store_of, dept_of, static_num
    P.n_store, P.n_dept = len(store_ids), len(depts)
    return P


def make_origins(P, cfg, split_name):
    """All (series, origin) pairs whose targets t+1..t+H all lie inside the split.

    origin t = last observed week. Inputs: weeks t-window+1..t.
    Seasonal lag for target t+h: week t+h-season (needs t >= season-1).
    """
    a, b = P.split[split_name]
    H = cfg.max_horizon
    t_min = max(cfg.window - 1, cfg.season - 1, a - 1)
    t_max = b - 1 - H
    ts = np.arange(t_min, t_max + 1)
    if len(ts) == 0:
        raise ValueError(f"No forecast origins fit in the {split_name} split; "
                         f"shorten --window or move the split dates.")
    S = len(P.Y)
    s_idx = np.repeat(np.arange(S), len(ts))
    t_idx = np.tile(ts, S)
    return s_idx, t_idx, ts


# --------------------------------------------------------------------------
# 2. Batch construction (on-device gather; no data copies per sample)
# --------------------------------------------------------------------------

class Batcher:
    def __init__(self, P, cfg, use_cov, device):
        self.cfg, self.use_cov, self.dev = cfg, use_cov, device
        t = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=device)
        self.Ys, self.M = t(P.Ys), t(P.M)
        self.D, self.C = t(P.D), t(P.C)
        self.store_of = t(P.store_of, torch.long)
        self.dept_of = t(P.dept_of, torch.long)
        self.static = t(P.static_num)
        self.offs = torch.arange(-cfg.window + 1, 1, device=device)
        self.hz = torch.arange(1, cfg.max_horizon + 1, device=device)
        self.in_dim = 2 + P.D.shape[1] + (P.C.shape[2] if use_cov else 0)
        self.fut_dim = P.D.shape[1] + 2

    def __call__(self, s, t):
        s = torch.as_tensor(s, device=self.dev)
        t = torch.as_tensor(t, device=self.dev)
        tw = t[:, None] + self.offs                         # [B, L] input weeks
        ss = s[:, None]
        parts = [self.Ys[ss, tw][..., None], self.M[ss, tw][..., None], self.D[tw]]
        if self.use_cov:  # covariates only up to the origin (no future values)
            parts.append(self.C[self.store_of[ss], tw])
        x = torch.cat(parts, -1)                            # [B, L, in_dim]
        tf = t[:, None] + self.hz                           # [B, H] target weeks
        tl = tf - self.cfg.season                           # seasonal-lag weeks
        fut = torch.cat([self.D[tf],                        # calendar of target week
                         self.Ys[ss, tl][..., None],        # value 52 weeks earlier
                         self.M[ss, tl][..., None]], -1)    # [B, H, fut_dim]
        return dict(x=x, fut=fut, store=self.store_of[s], dept=self.dept_of[s],
                    static=self.static[s], y=self.Ys[ss, tf], m=self.M[ss, tf])


# --------------------------------------------------------------------------
# 3. Model
# --------------------------------------------------------------------------

class GRUForecaster(nn.Module):
    """Global GRU encoder + per-horizon MLP head (direct multi-horizon).

    The encoder summarises the past window into h_T. For each horizon k the head
    sees [h_T, store/dept embeddings, static features, known future calendar
    features of week t+k, seasonal lag y_{t+k-52}, horizon embedding].
    """

    def __init__(self, in_dim, fut_dim, n_store, n_dept, static_dim, cfg):
        super().__init__()
        self.gru = nn.GRU(in_dim, cfg.hidden, cfg.layers, batch_first=True,
                          dropout=cfg.dropout if cfg.layers > 1 else 0.0)
        self.store_emb = nn.Embedding(n_store, cfg.emb_dim)
        self.dept_emb = nn.Embedding(n_dept, cfg.emb_dim)
        self.h_emb = nn.Embedding(cfg.max_horizon, cfg.emb_dim)
        head_in = cfg.hidden + 3 * cfg.emb_dim + static_dim + fut_dim
        self.head = nn.Sequential(
            nn.Linear(head_in, cfg.hidden), nn.ReLU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, 1))

    def forward(self, x, fut, store, dept, static):
        _, h = self.gru(x)
        h = h[-1]                                            # [B, hidden]
        ctx = torch.cat([h, self.store_emb(store), self.dept_emb(dept), static], -1)
        B, H, _ = fut.shape
        ctx = ctx[:, None, :].expand(B, H, ctx.shape[-1])
        he = self.h_emb(torch.arange(H, device=x.device))[None].expand(B, H, -1)
        return self.head(torch.cat([ctx, fut, he], -1)).squeeze(-1)   # [B, H]


# --------------------------------------------------------------------------
# 4. Training
# --------------------------------------------------------------------------

def predict(model, batcher, s_idx, t_idx, bs=1024):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(s_idx), bs):
            b = batcher(s_idx[i:i + bs], t_idx[i:i + bs])
            out.append(model(b["x"], b["fut"], b["store"], b["dept"], b["static"]).cpu())
    return torch.cat(out).numpy()                            # scaled units [N, H]


def wape_scaled(pred, P, s_idx, t_idx, cfg):
    """WAPE in original sales units over all horizons (for early stopping)."""
    tf = t_idx[:, None] + np.arange(1, cfg.max_horizon + 1)
    y = P.Y[s_idx[:, None], tf]
    m = P.M[s_idx[:, None], tf]
    yhat = pred * P.scale[s_idx][:, None]
    return float((np.abs(yhat - y) * m).sum() / max((np.abs(y) * m).sum(), 1e-9))


def train_model(P, cfg, use_cov, device, log, verbose=True):
    """Train one GRU; returns (model, batcher, history, train_seconds)."""
    t_start = time.time()
    set_seed(cfg.seed)
    batcher = Batcher(P, cfg, use_cov, device)
    s_tr, t_tr, ts_tr = make_origins(P, cfg, "train")
    s_va, t_va, ts_va = make_origins(P, cfg, "val")
    model = GRUForecaster(batcher.in_dim, batcher.fut_dim, P.n_store, P.n_dept,
                          P.static_num.shape[1], cfg).to(device)
    model.n_params = sum(p.numel() for p in model.parameters())
    if verbose:
        log(f"[train] {len(ts_tr)} train origins x {len(P.Y)} series = {len(s_tr):,} samples; "
            f"{len(ts_va)} val origins ({len(s_va):,} samples)")
        log(f"[model] GRU in_dim={batcher.in_dim} hidden={cfg.hidden} layers={cfg.layers} "
            f"params={model.n_params:,}")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)

    best, best_state, wait, hist = np.inf, None, 0, []
    rng = np.random.RandomState(cfg.seed)
    for ep in range(1, cfg.max_epochs + 1):
        model.train()
        perm = rng.permutation(len(s_tr))
        tot, n = 0.0, 0
        for i in range(0, len(perm), cfg.batch_size):
            j = perm[i:i + cfg.batch_size]
            b = batcher(s_tr[j], t_tr[j])
            pred = model(b["x"], b["fut"], b["store"], b["dept"], b["static"])
            # L1 on scaled sales, only where the target week is observed
            loss = (torch.abs(pred - b["y"]) * b["m"]).sum() / b["m"].sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            tot += loss.item() * len(j)
            n += len(j)
        val_wape = wape_scaled(predict(model, batcher, s_va, t_va), P, s_va, t_va, cfg)
        sched.step(val_wape)
        hist.append({"epoch": ep, "train_l1_scaled": tot / n, "val_wape": val_wape,
                     "lr": opt.param_groups[0]["lr"]})
        flag = ""
        if val_wape < best - 1e-5:
            best, wait, flag = val_wape, 0, " *"
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if verbose:
            log(f"  epoch {ep:3d}  train L1 {tot / n:.4f}  val WAPE {val_wape:.4f}{flag}")
        if wait >= cfg.patience:
            if verbose:
                log(f"[train] early stop at epoch {ep}; best val WAPE {best:.4f}")
            break
    model.load_state_dict(best_state)
    return model, batcher, pd.DataFrame(hist), time.time() - t_start


# --------------------------------------------------------------------------
# 4b. Hyperparameter tuning (grid search on validation WAPE)
# --------------------------------------------------------------------------

def build_grid(cfg):
    grid = json.loads(cfg.tune_grid) if cfg.tune_grid else DEFAULT_GRID
    defaults = asdict(Config())
    bad = [k for k in grid if k not in TUNABLE]
    if bad:
        raise ValueError(f"Cannot tune {bad}; tunable parameters: {sorted(TUNABLE)}")
    keys = sorted(grid)
    values = [[type(defaults[k])(v) for v in grid[k]] for k in keys]
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*values)]
    if cfg.tune_sample and cfg.tune_sample < len(combos):   # random search
        rng = np.random.RandomState(cfg.seed)
        idx = np.sort(rng.choice(len(combos), cfg.tune_sample, replace=False))
        combos = [combos[i] for i in idx]
    return combos


def tune(cfg, feature_set, P, device, log):
    """Train every grid point with the same seed and data, score it on the
    validation set, and return the best config + its trained model.

    The test set is never looked at here."""
    combos = build_grid(cfg)
    tdir = os.path.join(cfg.out_dir, "tuning")
    os.makedirs(tdir, exist_ok=True)
    path = os.path.join(tdir, f"tuning_{feature_set}.csv")
    done = set(pd.read_csv(path)["key"]) if os.path.exists(path) else set()
    keys_now = [json.dumps(c, sort_keys=True) for c in combos]
    todo = sum(k not in done for k in keys_now)
    log(f"\n========== tuning GRU, feature set = {feature_set} ==========")
    log(f"[tune] {len(combos)} configurations, {len(combos) - todo} already done, {todo} to run"
        + (f" (max {cfg.tune_max_epochs} epochs each)" if cfg.tune_max_epochs else ""))

    best = None   # (val_wape, key, trained tuple) for trials run in this session
    for i, (combo, key) in enumerate(zip(combos, keys_now), 1):
        if key in done:
            continue
        c = replace(cfg, **combo)
        if cfg.tune_max_epochs:
            c = replace(c, max_epochs=cfg.tune_max_epochs)
        model, batcher, hist, secs = train_model(P, c, feature_set == "cov", device, log,
                                                 verbose=False)
        row = {"key": key, **combo,
               "val_wape": float(hist["val_wape"].min()),
               "best_epoch": int(hist.loc[hist["val_wape"].idxmin(), "epoch"]),
               "epochs_run": int(hist["epoch"].max()),
               "params": int(model.n_params), "train_sec": round(secs, 1)}
        pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
        log(f"[tune] {feature_set} {i:2d}/{len(combos)}  {combo}  ->  val WAPE "
            f"{row['val_wape']:.4f}  (best epoch {row['best_epoch']}, {secs:.0f}s)")
        if best is None or row["val_wape"] < best[0]:
            best = (row["val_wape"], key, (model, batcher, hist, secs))
        else:
            del model

    res = pd.read_csv(path)
    res = (res[res["key"].isin(keys_now)].drop_duplicates("key", keep="last")
           .sort_values("val_wape").reset_index(drop=True))
    res.drop(columns="key").to_csv(os.path.join(tdir, f"tuning_{feature_set}_ranked.csv"),
                                   index=False)
    log(f"\n[tune] {feature_set}: top configurations by validation WAPE")
    log(res.drop(columns="key").head(10).round(4).to_string(index=False))

    # bar chart of all trials (for the report)
    labels = [", ".join(f"{k}={v}" for k, v in json.loads(k_).items()) for k_ in res["key"]]
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(res) + 1.2))
    ax.barh(range(len(res)), res["val_wape"], color=["tab:red"] + ["tab:blue"] * (len(res) - 1))
    ax.set_yticks(range(len(res))); ax.set_yticklabels(labels, fontsize=8); ax.invert_yaxis()
    lo, hi = res["val_wape"].min(), res["val_wape"].max()
    ax.set_xlim(lo - 0.1 * (hi - lo + 1e-4), hi + 0.1 * (hi - lo + 1e-4))
    ax.set_xlabel("validation WAPE (lower is better)")
    ax.set_title(f"Grid search, GRU {feature_set} (red = selected)")
    fig.tight_layout(); fig.savefig(os.path.join(tdir, f"tuning_{feature_set}.png"), dpi=130)
    plt.close(fig)

    best_key = res.loc[0, "key"]
    best_combo = json.loads(best_key)
    final_cfg = replace(cfg, **best_combo)
    log(f"[tune] selected for {feature_set}: {best_combo} (val WAPE {res.loc[0, 'val_wape']:.4f})")
    if best is not None and best[1] == best_key and not cfg.tune_max_epochs:
        trained = best[2]            # reuse the model already trained in this session
    else:                            # best came from an earlier session, or trials were capped
        log("[tune] retraining the selected configuration with full settings")
        trained = train_model(P, final_cfg, feature_set == "cov", device, log)
    return final_cfg, trained, res


# --------------------------------------------------------------------------
# 5. Evaluation
# --------------------------------------------------------------------------

def forecast_table(model, batcher, P, cfg, split_name):
    """Long table: one row per (series, origin, horizon) with GRU and baselines."""
    s_idx, t_idx, _ = make_origins(P, cfg, split_name)
    pred = predict(model, batcher, s_idx, t_idx) * P.scale[s_idx][:, None]
    rows = []
    for k in range(cfg.max_horizon):
        h = k + 1
        tf = t_idx + h
        tl = tf - cfg.season
        lag_ok = P.M[s_idx, tl]
        # Seasonal naive: value 52 weeks before the target week; if that week is
        # unobserved, fall back to plain naive (last observed value at origin).
        snaive = np.where(lag_ok, P.Y[s_idx, tl], P.Y[s_idx, t_idx])
        rows.append(pd.DataFrame({
            "series": s_idx, "Store": P.series["Store"].values[s_idx],
            "Dept": P.series["Dept"].values[s_idx], "Type": P.store_type[s_idx],
            "origin": P.dates[t_idx], "target": P.dates[tf], "horizon": h,
            "y_true": P.Y[s_idx, tf], "observed": P.M[s_idx, tf],
            "gru": pred[:, k], "seasonal_naive": snaive,
            "naive": P.Y[s_idx, t_idx],
            "holiday": P.hol_type[tf], "mase_scale": P.mase_scale[s_idx]}))
    df = pd.concat(rows, ignore_index=True)
    df = df[df["observed"]].drop(columns="observed")
    df["split"] = split_name
    return df


def metrics(df, col):
    e = df[col] - df["y_true"]
    denom = df["y_true"].abs().sum()
    ms = df["mase_scale"]
    ok = ms.notna()
    return pd.Series({
        "n": len(df),
        "MAE": e.abs().mean(),
        "RMSE": np.sqrt((e ** 2).mean()),
        "WAPE": e.abs().sum() / denom if denom > 0 else np.nan,
        "MASE": (e[ok].abs() / ms[ok]).mean() if ok.any() else np.nan,
        "bias": e.sum() / denom if denom > 0 else np.nan,   # >0 = over-forecast
    })


def metric_table(df, by, models=("gru", "seasonal_naive", "naive")):
    out = []
    for keys, g in df.groupby(by, observed=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for mname in models:
            r = metrics(g, mname)
            r = pd.concat([pd.Series(dict(zip(by, keys))), pd.Series({"model": mname}), r])
            out.append(r)
    return pd.DataFrame(out)


def evaluate(df, cfg, out, log):
    rep = df[df["horizon"].isin(cfg.report_horizons)]
    by_h = metric_table(rep, ["horizon"])
    by_h.to_csv(os.path.join(out, "metrics_by_horizon.csv"), index=False)
    log("\n[test] metrics by horizon (MAE/RMSE in $ of weekly sales)")
    log(by_h.round(4).to_string(index=False))

    # GRU vs seasonal naive: relative improvement per horizon
    piv = by_h.pivot(index="horizon", columns="model", values=["MAE", "RMSE", "WAPE"])
    comp = pd.DataFrame({m: 1 - piv[(m, "gru")] / piv[(m, "seasonal_naive")]
                         for m in ["MAE", "RMSE", "WAPE"]})
    comp.to_csv(os.path.join(out, "gru_vs_seasonal_naive.csv"))
    log("\n[test] GRU improvement over seasonal naive (positive = GRU better)")
    log(comp.map(lambda v: f"{v:+.1%}").to_string())

    metric_table(rep, ["horizon", "Type"]).to_csv(os.path.join(out, "metrics_by_type.csv"), index=False)
    metric_table(rep, ["horizon", "Dept"]).to_csv(os.path.join(out, "metrics_by_dept.csv"), index=False)
    metric_table(rep, ["horizon", "Store"]).to_csv(os.path.join(out, "metrics_by_store.csv"), index=False)
    rep = rep.assign(is_holiday=rep["holiday"] != "none")
    hol = metric_table(rep, ["horizon", "holiday"])
    hol.to_csv(os.path.join(out, "metrics_by_holiday.csv"), index=False)
    log("\n[test] holiday weeks in the test targets: "
        + (", ".join(sorted(set(rep["holiday"]) - {"none"})) or "none"))
    return by_h


# --------------------------------------------------------------------------
# 6. Analysis plots
# --------------------------------------------------------------------------

def plot_all(P, cfg, df, hist, out):
    figdir = os.path.join(out, "figures")
    os.makedirs(figdir, exist_ok=True)
    test = df[df["split"] == "test"]

    # (a) learning curve
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(hist["epoch"], hist["train_l1_scaled"], label="train L1 (scaled)")
    ax2 = ax1.twinx()
    ax2.plot(hist["epoch"], hist["val_wape"], color="tab:orange", label="val WAPE")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("train L1"); ax2.set_ylabel("val WAPE")
    fig.legend(loc="upper right"); fig.tight_layout()
    fig.savefig(os.path.join(figdir, "learning_curve.png"), dpi=130); plt.close(fig)

    # (b) WAPE by horizon, GRU vs baselines
    rep = test[test["horizon"].isin(cfg.report_horizons)]
    bh = metric_table(rep, ["horizon"])
    fig, ax = plt.subplots(figsize=(6, 4))
    w = 0.27
    for i, mname in enumerate(["gru", "seasonal_naive", "naive"]):
        v = bh[bh["model"] == mname]
        ax.bar(np.arange(len(v)) + (i - 1) * w, v["WAPE"], w, label=mname)
    ax.set_xticks(range(len(cfg.report_horizons)))
    ax.set_xticklabels([f"h={h}w" for h in cfg.report_horizons])
    ax.set_ylabel("WAPE (test)"); ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(figdir, "wape_by_horizon.png"), dpi=130); plt.close(fig)

    # (c) representative series: largest, median, most holiday-peaked
    tot = pd.Series(P.Y[:, :P.split["train"][1]].sum(1))
    peak = pd.Series(P.Y.max(1) / (np.abs(P.Y).mean(1) + 1e-9))
    picks = {"largest": int(tot.idxmax()),
             "median": int((tot - tot.median()).abs().idxmin()),
             "most_peaked": int(peak.idxmax())}
    for tag, s in picks.items():
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(P.dates, np.where(P.M[s], P.Y[s], np.nan), color="black", lw=1, label="actual")
        for k, (name, (a, b)) in enumerate(P.split.items()):
            if name != "train":
                ax.axvspan(P.dates[a], P.dates[b - 1], alpha=0.08,
                           color=["", "tab:blue", "tab:green"][k], label=f"{name} period")
        g = df[df["series"] == s]
        for h, c in zip(cfg.report_horizons, ["tab:red", "tab:purple", "tab:orange"]):
            gh = g[g["horizon"] == h].sort_values("target")
            ax.plot(gh["target"], gh["gru"], color=c, lw=1.4, label=f"GRU h={h}")
        gh = g[g["horizon"] == 1].sort_values("target")
        ax.plot(gh["target"], gh["seasonal_naive"], color="gray", ls="--", lw=1, label="seasonal naive")
        st, de = P.series.iloc[s]
        ax.set_title(f"Store {st} / Dept {de}  ({tag})"); ax.set_ylabel("weekly sales")
        ax.legend(fontsize=8, ncol=3); fig.tight_layout()
        fig.savefig(os.path.join(figdir, f"series_{tag}_S{st}_D{de}.png"), dpi=130); plt.close(fig)

    # (d) WAPE by department (top 15 depts by test sales), h=1
    t1 = test[test["horizon"] == 1]
    top = t1.groupby("Dept")["y_true"].sum().nlargest(15).index
    bd = metric_table(t1[t1["Dept"].isin(top)], ["Dept"], models=("gru", "seasonal_naive"))
    pv = bd.pivot(index="Dept", columns="model", values="WAPE").loc[top]
    ax = pv.plot.bar(figsize=(10, 4)); ax.set_ylabel("WAPE (test, h=1)")
    ax.set_title("WAPE by department (15 largest)"); plt.tight_layout()
    plt.savefig(os.path.join(figdir, "wape_by_dept.png"), dpi=130); plt.close()

    # (e) WAPE by store type and horizon
    bt = metric_table(rep, ["horizon", "Type"], models=("gru", "seasonal_naive"))
    pv = bt.pivot_table(index=["Type"], columns=["model", "horizon"], values="WAPE")
    ax = pv.plot.bar(figsize=(8, 4)); ax.set_ylabel("WAPE (test)")
    ax.set_title("WAPE by store type"); plt.tight_layout()
    plt.savefig(os.path.join(figdir, "wape_by_store_type.png"), dpi=130); plt.close()

    # (f) aggregate actual vs forecast over time + residual by target week (bias)
    agg = t1.groupby("target")[["y_true", "gru", "seasonal_naive"]].sum()
    fig, axs = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axs[0].plot(agg.index, agg["y_true"], "k", label="actual")
    axs[0].plot(agg.index, agg["gru"], "tab:red", label="GRU h=1")
    axs[0].plot(agg.index, agg["seasonal_naive"], "gray", ls="--", label="seasonal naive")
    axs[0].set_ylabel("total weekly sales"); axs[0].legend()
    for h in cfg.report_horizons:
        th = test[test["horizon"] == h]
        r = th.assign(res=th["gru"] - th["y_true"]).groupby("target")["res"].sum()
        tot_true = th.groupby("target")["y_true"].sum()
        axs[1].plot(r.index, r / tot_true, label=f"h={h}")
    axs[1].axhline(0, color="k", lw=0.8)
    hol_dates = [d for d in agg.index if P.hol_type[P.dates.get_loc(d)] != "none"]
    for d in hol_dates:
        for a in axs:
            a.axvline(d, color="tab:green", ls=":", lw=1)
    axs[1].set_ylabel("relative bias\n(>0 over-forecast)"); axs[1].legend(ncol=3)
    fig.suptitle("Test period, all series (dotted = holiday week)"); fig.tight_layout()
    fig.savefig(os.path.join(figdir, "aggregate_and_bias.png"), dpi=130); plt.close(fig)

    # (g) biggest over- and under-forecasts (for the failure analysis)
    e = test.assign(err=test["gru"] - test["y_true"])
    cols = ["Store", "Dept", "origin", "target", "horizon", "holiday", "y_true", "gru",
            "seasonal_naive", "err"]
    e.nlargest(20, "err")[cols].to_csv(os.path.join(out, "worst_over_forecasts.csv"), index=False)
    e.nsmallest(20, "err")[cols].to_csv(os.path.join(out, "worst_under_forecasts.csv"), index=False)

    # (h) residual seasonality check: mean scaled residual by week-of-year (val+test)
    vt = df.assign(res=(df["gru"] - df["y_true"]) / P.scale[df["series"].values],
                   woy=df["target"].dt.isocalendar().week.astype(int))
    rw = vt[vt["horizon"] == 1].groupby("woy")["res"].mean()
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.bar(rw.index, rw.values); ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("ISO week of target"); ax.set_ylabel("mean scaled residual")
    ax.set_title("Residual by week of year (val + test, h=1)"); fig.tight_layout()
    fig.savefig(os.path.join(figdir, "residual_by_week.png"), dpi=130); plt.close(fig)


# --------------------------------------------------------------------------
# 7. Main
# --------------------------------------------------------------------------

def run(cfg, feature_set, P, device, log, trained=None, tuning=None):
    out = os.path.join(cfg.out_dir, f"gru_{feature_set}")
    os.makedirs(out, exist_ok=True)
    log(f"\n========== GRU, feature set = {feature_set} ==========")
    if trained is None:
        trained = train_model(P, cfg, feature_set == "cov", device, log)
    model, batcher, hist, train_time = trained
    hist.to_csv(os.path.join(out, "training_history.csv"), index=False)
    torch.save(model.state_dict(), os.path.join(out, "model.pt"))

    df = pd.concat([forecast_table(model, batcher, P, cfg, "val"),
                    forecast_table(model, batcher, P, cfg, "test")], ignore_index=True)
    df.to_csv(os.path.join(out, "forecasts_val_test.csv.gz"), index=False)
    test = df[df["split"] == "test"]
    by_h = evaluate(test, cfg, out, log)
    plot_all(P, cfg, df, hist, out)

    _, _, ts_te = make_origins(P, cfg, "test")
    info = {
        "feature_set": feature_set,
        "config": asdict(cfg),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor() or "cpu",
        "torch": torch.__version__, "python": platform.python_version(),
        "train_runtime_sec": round(train_time, 1),
        "epochs_run": int(hist["epoch"].max()),
        "best_epoch": int(hist.loc[hist["val_wape"].idxmin(), "epoch"]),
        "n_series": int(len(P.Y)),
        "test_origins": [str(d.date()) for d in P.dates[ts_te]],
        "refit_policy": "single fit on the training period (early stopping on validation); "
                        "no refit across test origins; each test forecast uses only data "
                        "observed up to its origin",
        "input_features": (["sales_scaled", "observed_flag"] + P.dcols +
                           (COVARIATES + ["markdown_missing"] if feature_set == "cov" else [])),
        "future_known_features": P.dcols + ["seasonal_lag_52", "lag_observed"],
    }
    if tuning is not None:
        info["tuning"] = {
            "selection_rule": "lowest validation WAPE over horizons 1-4; test not used",
            "n_configurations": int(len(tuning)),
            "selected": {k: getattr(cfg, k) for k in json.loads(tuning.loc[0, "key"])},
            "selected_val_wape": float(tuning.loc[0, "val_wape"]),
        }
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)
    log(f"[done] {feature_set}: train time {train_time:.0f}s, outputs in {out}")
    return by_h.assign(feature_set=feature_set)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, v in asdict(Config()).items():
        if isinstance(v, bool):
            ap.add_argument(f"--{k}", action="store_true")
        elif isinstance(v, tuple):
            ap.add_argument(f"--{k}", type=int, nargs="+", default=list(v))
        else:
            ap.add_argument(f"--{k}", type=type(v), default=v)
    cfg = Config(**vars(ap.parse_args()))
    cfg.report_horizons = tuple(cfg.report_horizons)
    assert max(cfg.report_horizons) <= cfg.max_horizon

    os.makedirs(cfg.out_dir, exist_ok=True)
    log = Logger(os.path.join(cfg.out_dir, "log.txt"))
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"[env] device={device} torch={torch.__version__} seed={cfg.seed}")
    log("[config] " + json.dumps(asdict(cfg)))

    P = build_panel(cfg, log)
    sets = ["base", "cov"] if cfg.features == "both" else [cfg.features]
    results = []
    for fs in sets:
        if cfg.tune:   # each feature set gets its own search, same grid, same seed
            best_cfg, trained, res = tune(cfg, fs, P, device, log)
            results.append(run(best_cfg, fs, P, device, log, trained=trained, tuning=res))
        else:
            results.append(run(cfg, fs, P, device, log))

    if len(results) > 1:   # feature ablation summary
        abl = pd.concat(results)
        abl = abl[abl["model"] == "gru"][["feature_set", "horizon", "MAE", "RMSE", "WAPE", "MASE"]]
        base_snaive = results[0][results[0]["model"] == "seasonal_naive"]
        abl = pd.concat([abl, base_snaive.assign(feature_set="seasonal_naive")[abl.columns]])
        abl.to_csv(os.path.join(cfg.out_dir, "ablation.csv"), index=False)
        log("\n[ablation] test metrics, GRU base vs GRU + covariates")
        log(abl.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
