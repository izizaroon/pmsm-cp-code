# Conformal prediction of PMSM magnet temperature under drive-cycle shift

Code for the coverage audit in the paper. It reproduces every table and figure
of the paper and of its supplementary material, starting from the raw public
dataset.

## Data

The Paderborn "Electric Motor Temperature" dataset is not included here. Download
`measures_v2.csv` from

https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature

and put it in a folder `data/` next to the scripts:

```
pmsm_cp_code/
  data/measures_v2.csv
  01_build_features.py
  ...
```

## Install

Python 3.10 was used. The package versions are pinned in `requirements.txt`.

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

MAPIE is only used for a one-off cross-check of the split conformal code in
step 03 (result saved in `results/checks.json`). Without it the check is skipped
and nothing else changes.

## Run

Run the scripts in order from inside this folder. Each one reads the outputs of
the ones before it from `results/`.

| Step | Script | What it does | Gives | Time* |
|---|---|---|---|---|
| 1 | `01_build_features.py` | causal EWMA & rolling features per session, then keep every 10th row | `results/features.parquet` | 20 s |
| 2 | `02_make_splits.py` | 5 folds x 3 protocols (train / calibration / test rows) | `results/splits.npz`, `test_folds.json` | 5 s |
| 3 | `03_train_predictors.py` | ridge, LightGBM mean and LightGBM quantile models per split | `results/preds/` | 20 min |
| 4 | `04_conformal_wrappers.py` | split, CQR, weighted and ACI on every split, both levels | main result tables, figure data | 9 min |
| 5 | `05_revision_extras.py` | supplementary analyses (Tables S1 to S6) | `results/extras/` | 8 min + 3.7 h |
| 6 | `06_figures_tables.py` | Figures 1 to 4 and all tables | `results/figs/`, `results/tables/` | < 1 min |

\*Measured on a 6-core ARM computer with 8 GB RAM. Peak memory stays under 2 GB.

Part E of step 5 (exact linear quantile regression for ridge + CQR, Table S6)
takes most of the time. Set `RUNCQR = False` at the top of
`05_revision_extras.py` to skip it. Step 6 then leaves out Table S6.

All settings that change a result (seed, fold count, set sizes, clip range, ACI
step size, LightGBM settings) are in `utils.py`. The master seed is fixed, so a
rerun gives the same numbers.

## Where each result comes from

| Paper | File in `results/` |
|---|---|
| Table 1 | `tables/Table_1.csv` (from `point_metrics.csv`) |
| Table 2 | `tables/Table_2.csv` (from `audit_table.csv`) |
| Table 3 | `tables/Table_3a.csv`, `tables/Table_3b.csv` (from `table4_derating.csv`) |
| Figures 1 to 4 | `figs/Figure_1` to `figs/Figure_4` |
| Tables S1 to S6 | `tables/S1_*.csv` to `tables/S6_*.csv` (from `extras/`) |
| Hot rows, calibration sessions per fold | `tables/Hot_rows_per_fold.csv`, `tables/Calibration_sessions_per_fold.csv` |
| Per-fold records of every method | `audit_records_raw.csv` |

`tables/ALL_TABLES.md` holds all the tables in one file.

## Methods in the code

| Method | Function | Source |
|---|---|---|
| Split conformal | `utils.splitcp` | Vovk, Gammerman & Shafer (2005), Lei et al. (2018) |
| CQR | `utils.cqrcp` | Romano, Patterson & Candès (2019) |
| Weighted split conformal | `utils.domainodds`, `utils.wquantile` | Tibshirani, Foygel Barber, Candès & Ramdas (2019) |
| ACI | `utils.acicp` | Gibbs & Candès (2021), level floor as in Zaffran et al. (2022) |

Full references are in the paper.

## Licence

MIT, see `LICENSE`.
