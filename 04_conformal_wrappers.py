# 04_CONFORMAL_WRAPPERS Main coverage audit: every predictor x conformal
# method x protocol x fold x level
#
# python 04_conformal_wrappers.py
#
# input:
# results/features.parquet, results/splits.npz, results/preds/*.npz
#
# output:
# results/audit_records_raw.csv: one row per (method, protocol, fold, level)
# results/audit_table.csv: mean & sd over folds (coverage, width, Winkler)
# results/table4_derating.csv: mean & sd over folds (derating outcome)
# results/point_metrics.csv: point accuracy, both session-wise protocols
# results/figure_data.npz: arrays for Figures 2 to 4
#
# Methods:
#   split     split conformal, absolute residual score
#   cqr       conformalized quantile regression on the LightGBM quantile pair
#   weighted  covariate-shift weighted split conformal
#   aci       adaptive conformal inference, restarted per test session
# Ridge + CQR is not part of this grid. It needs a linear quantile regressor,
# which is run with an exact solver on a subsample in 05_revision_extras.py.

import numpy as np
import pandas as pd

import utils as ut

COMBOS = [("ridge", "split"), ("ridge", "weighted"), ("ridge", "aci"),
          ("lgbm", "split"), ("lgbm", "cqr"), ("lgbm", "weighted"), ("lgbm", "aci")]
METHODNAME = {"split": "Split conformal", "cqr": "CQR",
              "weighted": "Weighted (shift)", "aci": "ACI (shift)"}


# RUNSPLIT All methods on one split
#
# recs, precs, fig = runsplit(sp, X, y, grp, spd, trq, yrange)
#
# input:
# sp: one split from ut.loadsplits()
# X, y, grp, spd, trq: working frame (see ut.loadframe)
# yrange: pm range of the working frame
#
# output:
# recs: list of dict, interval & derating metrics per (method, level)
# precs: list of dict, point metrics (session-wise protocols only)
# fig: dict of arrays kept for the figures (fold 0 only)
def runsplit(sp, X, y, grp, spd, trq, yrange):
    ytr, ycal, yte = y[sp["train"]], y[sp["cal"]], y[sp["test"]]
    pr = np.load(ut.predfile(sp))
    # derating trips from the TRAINING targets only
    trips = {q: float(np.quantile(ytr, q)) for q in ut.TRIPQ}
    # ACI streams: one per test session, one single stream for the random split
    if sp["protocol"].startswith("session"):
        streamid = grp[sp["test"]]
    else:
        streamid = np.zeros(len(sp["test"]), int)

    # likelihood ratio weights for the weighted method (depend on X only)
    w_cal, _, wdiag = ut.domainodds(X[sp["cal"]], X[sp["test"]], "logistic", ut.SEED + sp["fold"])
    wraw = w_cal
    w_cal = np.clip(wraw, *ut.WCLIP)
    wdiag["weight_clip_frac"] = float(np.mean((wraw <= ut.WCLIP[0]) | (wraw >= ut.WCLIP[1])))
    ess = float(w_cal.sum() ** 2 / np.sum(w_cal ** 2)) if np.any(w_cal) else 0.0
    wdiag["weight_ess_frac"] = float(ess / len(w_cal))    # Kish effective sample size

    recs = []
    fig = {}
    for pred, wrap in COMBOS:
        mu_cal, mu_te = pr[pred + "_cal"], pr[pred + "_te"]
        for lev in ut.LEVELS:
            alp = 1.0 - lev
            extra = {}
            if wrap == "split":
                lo, hi = ut.splitcp(mu_cal, ycal, mu_te, alp)
            elif wrap == "cqr":
                tag = str(int(round(lev * 100)))
                lo, hi = ut.cqrcp(pr[f"qlo{tag}_cal"], pr[f"qhi{tag}_cal"], ycal,
                                  pr[f"qlo{tag}_te"], pr[f"qhi{tag}_te"], alp)
            elif wrap == "weighted":
                qhat = ut.wquantile(np.abs(ycal - mu_cal), w_cal, 1.0 - alp)
                lo, hi = mu_te - qhat, mu_te + qhat
                extra = dict(wdiag)
            elif wrap == "aci":
                lo, hi = ut.acicp(np.sort(np.abs(ycal - mu_cal)), mu_te, yte, streamid, alp)

            im = ut.ivmetrics(yte, lo, hi, alp, yrange)
            # point rule baseline = mean predictor of the same base learner
            dm = {}
            for q, trip in trips.items():
                for k, v in ut.getderate(yte, hi, mu_te, trip).items():
                    dm[f"{k}_q{int(round(q * 100))}"] = v
            recs.append(dict(predictor=pred, wrapper=wrap, protocol=sp["protocol"],
                             fold=sp["fold"], nominal=lev, **im, **dm, **extra,
                             n_test=len(yte)))

            # keep the example arrays for Figures 2 & 3 (fold 0, in-cycle, 90%)
            if (sp["protocol"] == "session" and sp["fold"] == 0 and pred == "lgbm"
                    and wrap in ("split", "aci") and abs(lev - 0.90) < 1e-9):
                key = f"lgbm_{wrap}_90"
                fig[key + "_y"] = yte.astype(np.float32)
                fig[key + "_lo"] = lo.astype(np.float32)
                fig[key + "_hi"] = hi.astype(np.float32)
                fig[key + "_mu"] = mu_te.astype(np.float32)
                fig[key + "_speed"] = spd[sp["test"]]
                fig[key + "_torque"] = trq[sp["test"]]
                fig[key + "_stream"] = np.asarray(streamid)

    # point metrics, both session-wise protocols
    precs = []
    if sp["protocol"].startswith("session"):
        for pred in ("ridge", "lgbm"):
            precs.append(dict(predictor=pred, protocol=sp["protocol"], fold=sp["fold"],
                              **ut.ptmetrics(yte, pr[pred + "_te"])))

    # calibration vs test residuals for Figure 4 (fold 0, every protocol)
    if sp["fold"] == 0:
        for pred in ("ridge", "lgbm"):
            fig[f"resid_{pred}_{sp['protocol']}_cal"] = np.abs(ycal - pr[pred + "_cal"]).astype(np.float32)
            fig[f"resid_{pred}_{sp['protocol']}_test"] = np.abs(yte - pr[pred + "_te"]).astype(np.float32)
    return recs, precs, fig


if __name__ == "__main__":
    # ===== Step 1: load data, splits =====
    X, y, grp, spd, trq, featcols = ut.loadframe()
    yrange = ut.getyrange(y)
    splits = ut.loadsplits()

    # ===== Step 2: run all methods on every split =====
    recs, precs, fig = [], [], {"y_range": np.array([yrange])}
    for sp in splits:
        r, p, f = runsplit(sp, X, y, grp, spd, trq, yrange)
        recs += r
        precs += p
        fig.update(f)
        print(f"[fold {sp['fold']} | {sp['protocol']}] done", flush=True)

    # ===== Step 3: summarise over folds & save =====
    df = pd.DataFrame(recs)
    df.to_csv(ut.RESDIR / "audit_records_raw.csv", index=False)

    pm = ut.summfolds(pd.DataFrame(precs), ["predictor", "protocol"], ["mae", "rmse", "max_abs_err"])
    pm.to_csv(ut.RESDIR / "point_metrics.csv", index=False)

    keys = ["predictor", "wrapper", "protocol", "nominal"]
    aud = ut.summfolds(df, keys, ["picp", "picp_upper", "mpiw", "nmpiw", "winkler", "halfwidth_iqr"])
    aud["coverage_gap"] = aud["picp_mean"] - aud["nominal"]
    aud["method"] = aud["wrapper"].map(METHODNAME)
    aud = aud.sort_values(["nominal", "predictor", "wrapper", "protocol"])
    aud.to_csv(ut.RESDIR / "audit_table.csv", index=False)

    dcols = [f"{m}_{t}_q{q}" for q in (90, 95)
             for m in ("missed_exceed", "nuisance_derate", "derate_duty") for t in ("iv", "pt")]
    der = ut.summfolds(df, keys, dcols)
    der["method"] = der["wrapper"].map(METHODNAME)
    der = der.sort_values(["nominal", "predictor", "wrapper", "protocol"])
    der.to_csv(ut.RESDIR / "table4_derating.csv", index=False)

    np.savez_compressed(ut.RESDIR / "figure_data.npz", **fig)
    print("saved audit tables to", ut.RESDIR)
