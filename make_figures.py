"""Extra forecast figures for the README (run after gru_pipeline.py).

    python make_figures.py --run_dir outputs_final/gru_base --data_dir data --out_dir docs/figures

1. forecast_origins.png  - actual sales and the 4-week GRU / seasonal-naive forecasts from several origins
                           (total of all series, the largest series and a median-size series)
2. forecast_by_horizon.png - continuous lines: every test week used as an origin, one panel per horizon t+1..t+4
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = [("gru", "tab:red", "-", "GRU"), ("seasonal_naive", "tab:gray", "--", "Seasonal naive")]


def load(run_dir, data_dir):
    f = pd.read_csv(Path(run_dir) / "forecasts_val_test.csv.gz", parse_dates=["origin", "target"])
    f = f[f["split"] == "test"]
    tr = pd.read_csv(Path(data_dir) / "train.csv", parse_dates=["Date"])
    tr = tr.merge(f[["Store", "Dept"]].drop_duplicates(), on=["Store", "Dept"])
    return f, tr


def origins_figure(f, tr, out):
    origins = sorted(f["origin"].unique())
    sel = [pd.Timestamp(o) for o in origins[::4]]
    vol = f[f["horizon"] == 1].groupby(["Store", "Dept"])["y_true"].sum().sort_values()
    big, med = vol.index[-1], vol.index[len(vol) // 2]
    panels = [(f"All {len(vol):,} store-department series (total weekly sales)", None),
              (f"Store {big[0]} / Dept {big[1]} (largest series)", big),
              (f"Store {med[0]} / Dept {med[1]} (median-size series)", med)]
    start = sel[0] - pd.Timedelta(weeks=16)
    fig, axs = plt.subplots(3, 1, figsize=(13, 12))
    for ax, (title, s) in zip(axs, panels):
        if s is None:
            h = tr.groupby("Date")["Weekly_Sales"].sum()
            g_all = f.groupby(["origin", "target", "horizon"])[["gru", "seasonal_naive"]].sum().reset_index()
        else:
            h = tr[(tr["Store"] == s[0]) & (tr["Dept"] == s[1])].set_index("Date")["Weekly_Sales"]
            g_all = f[(f["Store"] == s[0]) & (f["Dept"] == s[1])]
        h = h[(h.index >= start) & (h.index <= f["target"].max() + pd.Timedelta(weeks=2))].sort_index()
        ax.plot(h.index, h.values, color="black", lw=1.6, label="actual")
        for i, o in enumerate(sel):
            g = g_all[g_all["origin"] == o].sort_values("horizon")
            y0 = h.get(o, np.nan)
            for col, color, ls, lab in MODELS:
                ax.plot([o] + list(g["target"]), [y0] + list(g[col]), color=color, ls=ls, lw=1.6,
                        marker="o", ms=3, label=lab if i == 0 else None)
            ax.axvline(o, color="tab:blue", alpha=0.15, lw=1)
        ax.set_title(title)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v / 1e6:.1f}M" if v >= 1e6 else f"${v / 1e3:.0f}k"))
        ax.grid(alpha=0.3)
    axs[0].legend(loc="upper left")
    fig.suptitle("4-week forecasts from several origins (blue lines) in the test period", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "forecast_origins.png", dpi=130)
    plt.close(fig)


def horizon_figure(f, tr, out):
    h = tr.groupby("Date")["Weekly_Sales"].sum()
    agg = f.groupby(["target", "horizon"])[["y_true", "gru", "seasonal_naive"]].sum().reset_index()
    start = agg["target"].min() - pd.Timedelta(weeks=8)
    end = agg["target"].max() + pd.Timedelta(weeks=2)
    h = h[(h.index >= start) & (h.index <= end)]
    fig, axs = plt.subplots(4, 1, figsize=(13, 13), sharex=True)
    for ax, k in zip(axs, range(1, 5)):
        g = agg[agg["horizon"] == k].sort_values("target")
        ax.plot(h.index, h.values / 1e6, color="black", lw=1.8, label="actual")
        for col, color, ls, lab in MODELS:
            wape = (g[col] - g["y_true"]).abs().sum() / g["y_true"].abs().sum()
            ax.plot(g["target"], g[col] / 1e6, color=color, ls=ls, lw=1.6, label=f"{lab} (WAPE of total {wape:.1%})")
        ax.set_title(f"t+{k}: forecast made {k} week{'s' if k > 1 else ''} ahead")
        ax.set_ylabel("total sales ($M)")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=9)
    fig.suptitle("Every test week used as forecast origin - total weekly sales of all series", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "forecast_by_horizon.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="outputs_final/gru_base")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="docs/figures")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    f, tr = load(a.run_dir, a.data_dir)
    origins_figure(f, tr, out)
    horizon_figure(f, tr, out)
    print("wrote", out / "forecast_origins.png", "and", out / "forecast_by_horizon.png")
