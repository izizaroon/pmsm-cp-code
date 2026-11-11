# 03_TRAIN_PREDICTORS Fit the point & quantile predictors for every split
#
# python 03_train_predictors.py
#
# input:
# results/features.parquet, results/splits.npz
#
# output:
# results/preds/<protocol>_f<fold>.npz: predictions on the calibration & test
#     rows of that split
#     ridge_cal, ridge_te, lgbm_cal, lgbm_te: mean predictions
#     qlo90_cal, qhi90_cal, qlo90_te, qhi90_te: LightGBM quantile pair for
#     the 90% level (quantiles 0.05 & 0.95), and the same with 95
# results/checks.json: MAPIE cross-check of the split conformal code
#
# The predictors are fitted once and then held FIXED across all conformal
# methods, so that a change in coverage comes from the method only.

import json

import numpy as np

import utils as ut


# MAPIECHECK Compare our split conformal interval with MAPIE's
# (Taquet et al., arXiv:2207.12274), for one prefitted model
#
# d = mapiecheck(model, X_cal, y_cal, X_te, alp, mu_cal, mu_te)
#
# output:
# d: dict with the largest absolute difference of the two bounds
def mapiecheck(model, X_cal, y_cal, X_te, alp, mu_cal, mu_te):
    d = {}
    try:
        from mapie.regression import SplitConformalRegressor
        scr = SplitConformalRegressor(estimator=model, confidence_level=1.0 - alp,
                                      conformity_score="absolute", prefit=True)
        scr.conformalize(X_cal, y_cal)
        _, iv = scr.predict_interval(X_te)
        lo, hi = ut.splitcp(mu_cal, y_cal, mu_te, alp)
        d["max_abs_diff"] = float(np.max(np.abs(iv[:, 0, 0] - lo) + np.abs(iv[:, 1, 0] - hi)))
    except Exception as e:    # MAPIE not installed or API changed
        d["error"] = repr(e)
    return d


if __name__ == "__main__":
    # ===== Step 1: load data & splits =====
    X, y, grp, spd, trq, featcols = ut.loadframe()
    splits = ut.loadsplits()
    checks = {}

    # ===== Step 2: fit predictors per split =====
    for sp in splits:
        Xtr, ytr = X[sp["train"]], y[sp["train"]]
        Xcal, ycal = X[sp["cal"]], y[sp["cal"]]
        Xte = X[sp["test"]]
        out = {}

        # mean predictors
        for name, model in (("ridge", ut.makeridge()), ("lgbm", ut.makelgbm())):
            model.fit(Xtr, ytr)
            out[name + "_cal"] = model.predict(Xcal).astype(np.float64)
            out[name + "_te"] = model.predict(Xte).astype(np.float64)
            # MAPIE check once, LightGBM on fold 0 in-cycle, 90% level
            if name == "lgbm" and sp["fold"] == 0 and sp["protocol"] == "session":
                alp = 1.0 - 0.90
                checks["mapie_split_check"] = mapiecheck(model, Xcal, ycal, Xte, alp,
                                                         out["lgbm_cal"], out["lgbm_te"])

        # LightGBM quantile pairs for CQR, one pair per level
        for lev in ut.LEVELS:
            alp = 1.0 - lev
            tag = str(int(round(lev * 100)))
            for side, q in (("qlo", alp / 2.0), ("qhi", 1.0 - alp / 2.0)):
                model = ut.makelgbm(q)
                model.fit(Xtr, ytr)
                out[f"{side}{tag}_cal"] = model.predict(Xcal).astype(np.float64)
                out[f"{side}{tag}_te"] = model.predict(Xte).astype(np.float64)

        np.savez(ut.predfile(sp), **out)
        print(f"[fold {sp['fold']} | {sp['protocol']}] train {len(ytr)}, cal {len(ycal)}, "
              f"test {len(Xte)} done", flush=True)

    # ===== Step 3: save the cross-check =====
    (ut.RESDIR / "checks.json").write_text(json.dumps(checks, indent=2))
    print("MAPIE check:", checks.get("mapie_split_check"))
