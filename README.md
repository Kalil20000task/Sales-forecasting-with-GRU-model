# Walmart Weekly Sales Forecasting with a GRU

A global **GRU (gated recurrent unit) network** that forecasts weekly sales 1–4 weeks ahead for **2,660 Walmart store–department series** at once. It's evaluated with a strict chronological protocol against a seasonal-naive baseline, with a hyperparameter grid search, a feature ablation and a separate **holiday-season backtest**.

Deep Learning course project · MSc AI & Data Science, Politecnico di Bari · Kaleab Gebremariam

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kalil20000task/gru-sales-forecasting/blob/main/notebooks/colab_runner.ipynb)

![4-week forecasts from several origins](docs/figures/forecast_origins.png)

## Results

Test period: June – October 2012 (22 weeks, about 50,000 forecasts per horizon). Lower is better.

| Horizon | GRU WAPE | Seasonal naive | Naive (last value) | GRU vs seasonal naive |
|---|---|---|---|---|
| 1 week | **8.71%** | 10.43% | 9.75% | **+16.5%** |
| 2 weeks | **9.13%** | 10.49% | 11.73% | **+13.0%** |
| 4 weeks | **9.35%** | 10.50% | 12.39% | **+10.9%** |

- The GRU beats seasonal naive on **79% of the 2,660 series** at 1 week ahead and on **70%** at 4 weeks.
- It wins in every store type (WAPE at 1 week: A 8.3% vs 9.9%, B 10.0% vs 11.8%, C 7.1% vs 8.8%) and in the Labor Day week (9.9% vs 10.8%).
- MAE, RMSE and MASE (scaled by the in-sample seasonal-naive error) tell the same story: MASE < 1 at every horizon. Full tables are in [`results/main_test/`](results/main_test).

| WAPE by horizon | Every test week as origin (total sales) |
|---|---|
| ![](docs/figures/wape_by_horizon.png) | ![](docs/figures/forecast_by_horizon.png) |

### Holiday-season backtest: where the model fails

Thanksgiving and Christmas fall inside the training data of the default split, so a second fold tests on **Nov 2011 – Jan 2012**:

| Horizon | GRU WAPE | Seasonal naive |
|---|---|---|
| 1 week | 16.4% | **12.2%** |
| 4 weeks | 19.7% | **11.8%** |

**Here seasonal naive wins clearly.** The GRU under-predicts the Thanksgiving and Christmas peaks (Thanksgiving week WAPE 26% vs 10%). In this fold it was trained on only one earlier holiday season (2010), with mostly non-holiday weeks, so it learns to smooth through rare spikes. Seasonal naive simply copies last year's peak. ([figure](docs/figures/holiday_forecast_by_horizon.png), [tables](results/holiday_backtest/))

**Practical takeaway:** use the GRU for regular weeks and a seasonal reference in peak weeks, or let the network predict the change relative to last year (a seasonal residual) so peaks are carried over by construction. Both are listed under next steps.

## Method

- **Data:** the Kaggle *Walmart Recruiting – Store Sales Forecasting* `train.csv` (421,570 rows, 143 weeks). Only the labelled data is used. The Kaggle test file is never touched. 2,660 series with complete history are kept.
- **Split:** chronological train / validation / test (70 / 15 / 15% of weeks) with rolling forecast origins. Every scaler and statistic is fitted on training weeks only, so there's no leakage.
- **Model:** one global 2-layer GRU (hidden 64, 46,921 parameters) shared by all series. It reads the last 52 weeks (sales scaled per series, week-of-year sine and cosine, holiday flags) and predicts 4 horizons directly through a head that also sees store, department and horizon embeddings, store size and type, the calendar of the target week and the sales 52 weeks earlier. It's trained with L1 loss and early stopping on validation WAPE.
- **Baselines:** seasonal naive (same week last year) and naive (last observed value).
- **Hyperparameter search:** a grid of hidden size {32, 64, 128} × learning rate {3e-4, 1e-3, 3e-3} × dropout {0.1, 0.3}, 18 configurations, selected on **validation WAPE only**. The test set is evaluated once. All settings landed within 10.3–11.0% validation WAPE. The lower learning rate plus higher dropout won, because the default settings overfit after 2 epochs.
- **Feature ablation:** adding the external covariates (temperature, fuel price, CPI, unemployment, and markdowns, which are 92% missing) made the model **worse** than calendar plus sales history alone, so the final model uses no covariates.

## Run it

**Colab (recommended, free T4 GPU):** click the badge above and run the cells. It takes about 5 minutes for the final model.

**Local:**
```bash
pip install -r requirements.txt
# data: accept the competition rules on Kaggle, then
kaggle competitions download -c walmart-recruiting-store-sales-forecasting
unzip walmart-recruiting-store-sales-forecasting.zip -d data
cd data && unzip -o train.csv.zip && unzip -o features.csv.zip && cd ..

# final model (tuned settings)
python gru_pipeline.py --data_dir data --out_dir outputs_final --features base --hidden 64 --dropout 0.3 --lr 0.0003
# holiday backtest
python gru_pipeline.py --data_dir data --out_dir outputs_final_holiday --features base --hidden 64 --dropout 0.3 --lr 0.0003 \
    --val_start 2011-08-26 --test_start 2011-10-28 --test_end 2012-01-27
# feature ablation (base vs. base + covariates) and grid search
python gru_pipeline.py --data_dir data --out_dir outputs_ablation --features both
python gru_pipeline.py --data_dir data --out_dir outputs_tuned --features base --tune
# extra forecast figures
python make_figures.py --run_dir outputs_final/gru_base --out_dir docs/figures
```
Training takes about 15 minutes on a laptop CPU and a few minutes on a GPU. The grid search is resumable after a Colab disconnect.

Every run writes metrics by horizon, store type, department, store and holiday week; the worst over- and under-forecasts; the training history; the model weights; and the figures, to `<out_dir>/gru_<features>/`.

## Repository

```
gru_pipeline.py              data prep, model, training, tuning, evaluation, figures (single script)
make_figures.py              forecast-origin and per-horizon plots used in this README
notebooks/colab_runner.ipynb one-click Colab notebook
results/main_test/           metric tables of the final model (Jun-Oct 2012)
results/holiday_backtest/    metric tables of the holiday fold (Nov 2011-Jan 2012)
docs/figures/                figures
```

The Kaggle data is not included in the repo (competition rules). Download it as shown above.

## Next steps

- Predict the seasonal residual (y − y₋₅₂), or blend with seasonal naive in holiday weeks, to fix the peak under-forecasting
- Train on the longer history with more holiday seasons, and weight holiday weeks in the loss
- Compare with a Transformer-based model on the same protocol
- Multiple seeds to report the variance of the results

## Notes

Numbers in this README come from a CPU re-run with seed 42. GPU runs differ slightly: the original Colab run gave 8.52% / 9.22% WAPE at 1 / 4 weeks. WAPE here is computed per series and forecast. Summing all series first (the "total" lines in the plots) lets errors cancel out and favours seasonal naive.
