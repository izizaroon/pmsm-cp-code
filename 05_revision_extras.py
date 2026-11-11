# 05_REVISION_EXTRAS Additional analyses for the supplementary material
#
# python 05_revision_extras.py
#
# input:
# results/features.parquet, results/splits.npz, results/preds/*.npz
#
# output (results/extras/, raw = per fold, summary = mean & sd over folds):
# aci_sweep_*      ACI coverage against the step size gamma        (Table S1)
# aci_delay_*      ACI when the miss indicator arrives late        (Table S2)
# aci_cycle_*      level updated once per cycle, not per step      (Table S3)
# weighted_*       weighted conformal: classifier x clip x
#                  test-point weight                               (Table S4)
# ceiling_*        best coverage any reweighting of the calibration
#                  residuals could reach                           (Table S5)
# ridge_cqr_exact_n16000_*  linear quantile regression + CQR beside
#                  ridge + split, same training subsample          (Table S6)
#
# Parts A to D take a few minutes. Part E (exact linear quantile regression,
# 4 fits per split on 16,000 rows) takes about 3.7 h on a 6-core ARM computer,
# set RUNCQR = False to skip it.

import time

import numpy as np
import pandas as pd

import utils as ut

RUNCQR = True    # run part E (exact linear quantile regression)
NSUB = 16000     # training subsample size for part E

GAMMAS = [0.001, 0.005, 0.01, 0.02, 0.05]       # ACI step sizes
ROWSEC = ut.NTHIN / ut.FS                       # one working row = 5 s
DELAYMIN = [0, 1, 5, 15, 30]                    # feedback delay, min
CYCGAM = [0.25, 0.5, 1.0]                       # step sizes, per-cycle update
CLIPS = [(0.05, 20.0), (0.01, 100.0), (1e-3, 1e3)]
CLASSIF = ["logistic", "lgbm_crossfit"]
TESTW = ["mean_cal", "exact"]


# IVSHORT Coverage & width metrics used in the supplementary tables
def ivshort(y, lo, hi, alp, yrange):
    return dict(picp=ut.calpicp(y, lo, hi), nmpiw=ut.calnmpiw(lo, hi, yrange),
                mpiw=ut.calmpiw(lo, hi), winkler=ut.calwinkler(y, lo, hi, alp))


# IVFINITE Same as ivshort, but test rows given an unbounded interval are
# counted in inf_frac and left out of the width metrics
def ivfinite(y, lo, hi, alp, yrange):
    fin = np.isfinite(lo) & np.isfinite(hi)
    d = dict(picp=ut.calpicp(y, lo, hi), inf_frac=float(1 - fin.mean()))
    if fin.any():
        d.update(nmpiw=ut.calnmpiw(lo[fin], hi[fin], yrange),
                 winkler=ut.calwinkler(y[fin], lo[fin], hi[fin], alp))
    else:
        d.update(nmpiw=np.nan, winkler=np.nan)
    return d


# ACICYCLE ACI with the level held fixed inside each test cycle and updated
# once at the end of it, from that cycle's miss rate
#
# lo, hi = acicycle(ssort, mu_te, y_te, streamid, alp, gamc)
#
# input:
# gamc: step size of the per-cycle update
# (other inputs as ut.acicp)
def acicycle(ssort, mu_te, y_te, streamid, alp, gamc):
    n = len(ssort)
    alpfloor = 1.0 / (n + 1)
    lo = np.empty(len(mu_te))
    hi = np.empty(len(mu_te))
    alp_s = alp
    for sid in ut.ordunique(streamid):
        idx = np.where(streamid == sid)[0]
        alp_eff = min(max(alp_s, alpfloor), 1.0)
        qhat = ut.getqhat(ssort, 1.0 - alp_eff)
        lo[idx] = mu_te[idx] - qhat
        hi[idx] = mu_te[idx] + qhat
        miss = float(np.mean((y_te[idx] < lo[idx]) | (y_te[idx] > hi[idx])))
        # update level for the next cycle
        alp_s = min(max(alp_s + gamc * (alp - miss), alpfloor), 1.0)
    return lo, hi


# WCPEXACT Weighted conformal interval with either test-point weight
#
# lo, hi = wcpexact(sc, w_cal, w_te, mu_te, lev, testw)
#
# input:
# sc: absolute calibration residuals
# w_cal, w_te: clipped weights of calibration & test rows
# mu_te: predicted temp, test set
# lev: nominal level
# testw: 'mean_cal' = test mass is the mean calibration weight (as in the
#        main results), 'exact' = test mass is the row's own weight, so the
#        quantile differs row by row
def wcpexact(sc, w_cal, w_te, mu_te, lev, testw):
    order = np.argsort(sc)
    s = sc[order]
    cw = np.cumsum(w_cal[order])
    wsum = cw[-1]
    if testw == "mean_cal":
        qhat = np.full(len(mu_te), ut.wquantile(sc, w_cal, lev))
    else:
        # smallest s_i with cw_i / (wsum + w_te_j) >= lev, for each test row j
        k = np.searchsorted(cw, lev * (wsum + w_te), side="left")
        qhat = np.where(k >= len(s), np.inf, s[np.minimum(k, len(s) - 1)])
    return mu_te - qhat, mu_te + qhat


# PARTSATOD ACI sweep, ACI delay, per-cycle ACI, weighted sensitivity and
# the reweighting ceiling, on the two session-wise protocols
def partsatod(X, y, grp, yrange, splits):
    recs = {k: [] for k in ("aci_sweep", "aci_delay", "aci_cycle", "weighted", "ceiling")}
    for sp in splits:
        if sp["protocol"] == "random":
            continue
        ycal, yte = y[sp["cal"]], y[sp["test"]]
        streamid = grp[sp["test"]]
        pr = np.load(ut.predfile(sp))
        key = dict(protocol=sp["protocol"], fold=sp["fold"])

        # domain classifiers, shared by both predictors
        dom = {}
        for ck in CLASSIF:
            dom[ck] = ut.domainodds(X[sp["cal"]], X[sp["test"]], ck, ut.SEED + sp["fold"])

        for pred in ("ridge", "lgbm"):
            mu_cal, mu_te = pr[pred + "_cal"], pr[pred + "_te"]
            sc = np.abs(ycal - mu_cal)
            ssort = np.sort(sc)
            res_te = np.abs(yte - mu_te)
            for lev in ut.LEVELS:
                alp = 1.0 - lev
                base = dict(predictor=pred, nominal=lev, **key)

                # ===== A: ACI step size =====
                for gam in GAMMAS:
                    lo, hi = ut.acicp(ssort, mu_te, yte, streamid, alp, gam, 0)
                    recs["aci_sweep"].append(dict(base, gamma=gam, **ivshort(yte, lo, hi, alp, yrange)))

                # ===== B: ACI with delayed feedback, and per-cycle update =====
                for dmin in DELAYMIN:
                    nrow = int(round(dmin * 60 / ROWSEC))
                    lo, hi = ut.acicp(ssort, mu_te, yte, streamid, alp, ut.ACIGAM, nrow)
                    recs["aci_delay"].append(dict(base, gamma=ut.ACIGAM, delay_min=dmin, delay_rows=nrow,
                                                  **ivshort(yte, lo, hi, alp, yrange)))
                for gamc in CYCGAM:
                    lo, hi = acicycle(ssort, mu_te, yte, streamid, alp, gamc)
                    recs["aci_cycle"].append(dict(base, gamma_cycle=gamc,
                                                  **ivshort(yte, lo, hi, alp, yrange)))

                # ===== C: weighted conformal sensitivity =====
                for ck, (wc_raw, wt_raw, diag) in dom.items():
                    for clip in CLIPS:
                        wc = np.clip(wc_raw, *clip)
                        wt = np.clip(wt_raw, *clip)
                        clipfrac = float(np.mean((wc_raw <= clip[0]) | (wc_raw >= clip[1])))
                        ess = float(wc.sum() ** 2 / np.sum(wc ** 2) / len(wc))
                        for tw in TESTW:
                            lo, hi = wcpexact(sc, wc, wt, mu_te, lev, tw)
                            recs["weighted"].append(dict(
                                base, classifier=ck, clip_lo=clip[0], clip_hi=clip[1],
                                test_weight=tw, domain_auc=diag["domain_auc"], clip_frac=clipfrac,
                                ess_frac=ess, **ivfinite(yte, lo, hi, alp, yrange)))

                # ===== D: reweighting ceiling =====
                # any finite reweighting gives a quantile no larger than the largest
                # calibration residual, so coverage at qmax bounds every reweighted
                # interval from above
                qmax = float(ssort[-1])
                qneed = float(np.quantile(res_te, lev))
                recs["ceiling"].append(dict(
                    base, q_split=ut.getqhat(ssort, lev), q_max_cal=qmax, q_needed_test=qneed,
                    picp_at_qmax=float(np.mean(res_te <= qmax)),
                    cal_frac_below_q_needed=float(np.mean(sc <= qneed)),
                    cal_p50=float(np.median(sc)), test_p50=float(np.median(res_te)),
                    cal_p90=float(np.quantile(sc, 0.9)), test_p90=float(np.quantile(res_te, 0.9))))
        print(f"[fold {sp['fold']} | {sp['protocol']}] parts A-D done", flush=True)
    return recs


# PARTE Linear quantile regression (exact, HiGHS) + CQR, beside ridge +
# split conformal fitted on the same training subsample
#
# recs = parte(X, y, yrange, splits, nsub)
#
# input:
# nsub: training rows drawn at random from each fold's training set
#       (calibration and test sets are not subsampled)
def parte(X, y, yrange, splits, nsub):
    from sklearn.linear_model import QuantileRegressor
    from sklearn.preprocessing import StandardScaler

    recs = []
    for sp in splits:
        rng = np.random.default_rng(ut.SEED + 7000 + sp["fold"])
        isub = np.sort(rng.choice(sp["train"], size=min(nsub, len(sp["train"])), replace=False))
        Xs, ys = X[isub], y[isub]
        scl = StandardScaler().fit(Xs)
        Z, Zc, Zt = scl.transform(Xs), scl.transform(X[sp["cal"]]), scl.transform(X[sp["test"]])
        ycal, yte = y[sp["cal"]], y[sp["test"]]
        trips = {q: float(np.quantile(y[sp["train"]], q)) for q in ut.TRIPQ}
        # point rule baseline = full-training ridge, as in the main results
        mu_full = np.load(ut.predfile(sp))["ridge_te"]

        # ridge on the SAME subsample, for a size-matched comparison
        rm = ut.makeridge().fit(Xs, ys)
        mc_s = rm.predict(X[sp["cal"]]).astype(np.float64)
        mt_s = rm.predict(X[sp["test"]]).astype(np.float64)

        for lev in ut.LEVELS:
            alp = 1.0 - lev
            qp = {}
            for q in (alp / 2, 1 - alp / 2):
                t1 = time.time()
                m = QuantileRegressor(quantile=q, alpha=1e-6, solver="highs").fit(Z, ys)
                qp[q] = (m.predict(Zc), m.predict(Zt))
                print(f"[fold {sp['fold']} | {sp['protocol']}] QR q={q:.3f} n={len(ys)} "
                      f"{time.time() - t1:.0f} s", flush=True)
            (lc, lt), (hc, ht) = qp[alp / 2], qp[1 - alp / 2]
            ivs = {"cqr_exact": ut.cqrcp(lc, hc, ycal, lt, ht, alp),
                   "split_sub": ut.splitcp(mc_s, ycal, mt_s, alp)}
            for wrap, (lo, hi) in ivs.items():
                dm = {}
                for q, trip in trips.items():
                    for k, v in ut.getderate(yte, hi, mu_full, trip).items():
                        dm[f"{k}_q{int(round(q * 100))}"] = v
                recs.append(dict(predictor="ridge", wrapper=wrap, protocol=sp["protocol"],
                                 fold=sp["fold"], nominal=lev, n_train_sub=len(ys),
                                 **ivshort(yte, lo, hi, alp, yrange), **dm))
    return recs


if __name__ == "__main__":
    t0 = time.time()
    # ===== Step 1: load data, splits =====
    X, y, grp, spd, trq, featcols = ut.loadframe()
    yrange = ut.getyrange(y)
    splits = ut.loadsplits()

    # ===== Step 2: parts A to D =====
    recs = partsatod(X, y, grp, yrange, splits)
    base = ["predictor", "protocol", "nominal"]
    iv = ["picp", "nmpiw", "mpiw", "winkler"]
    spec = {"aci_sweep": (base + ["gamma"], iv),
            "aci_delay": (base + ["delay_min"], iv),
            "aci_cycle": (base + ["gamma_cycle"], iv),
            "weighted": (base + ["classifier", "clip_lo", "clip_hi", "test_weight"],
                         ["picp", "inf_frac", "nmpiw", "winkler", "domain_auc", "clip_frac", "ess_frac"]),
            "ceiling": (base, ["q_split", "q_max_cal", "q_needed_test", "picp_at_qmax",
                               "cal_frac_below_q_needed", "cal_p50", "test_p50", "cal_p90", "test_p90"])}
    for name, (keys, mets) in spec.items():
        df = pd.DataFrame(recs[name])
        df.to_csv(ut.EXTRADIR / f"{name}_raw.csv", index=False)
        ut.summfolds(df, keys, mets).to_csv(ut.EXTRADIR / f"{name}_summary.csv", index=False)
    print(f"parts A-D saved, {time.time() - t0:.0f} s", flush=True)

    # ===== Step 3: part E =====
    if RUNCQR:
        df = pd.DataFrame(parte(X, y, yrange, splits, NSUB))
        df.to_csv(ut.EXTRADIR / f"ridge_cqr_exact_n{NSUB}_raw.csv", index=False)
        mets = [c for c in df.columns if c not in ("predictor", "wrapper", "protocol", "fold",
                                                     "nominal", "n_train_sub")]
        ut.summfolds(df, ["predictor", "wrapper", "protocol", "nominal"], mets).to_csv(
            ut.EXTRADIR / f"ridge_cqr_exact_n{NSUB}_summary.csv", index=False)
        print(f"part E saved, {time.time() - t0:.0f} s", flush=True)
