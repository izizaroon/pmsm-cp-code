# UTILS Settings and shared functions for the PMSM magnet temperature
# conformal prediction study
#
# import utils as ut
#
# All settings that change a result are kept here, so every numbered
# script uses the same values. The scripts are run in order, 01 to 06,
# see README.md.

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

# ===== Settings: folders =====
HERE = Path(__file__).resolve().parent
DATADIR = HERE / "data"
RESDIR = HERE / "results"
PREDDIR = RESDIR / "preds"
EXTRADIR = RESDIR / "extras"
FIGDIR = RESDIR / "figs"
TABDIR = RESDIR / "tables"

RAWCSV = DATADIR / "measures_v2.csv"
FEATFILE = RESDIR / "features.parquet"
FEATCOLFILE = RESDIR / "featcols.txt"
SPLITFILE = RESDIR / "splits.npz"
FOLDFILE = RESDIR / "test_folds.json"

# ===== Settings: data =====
SEED = 20260707          # master seed, every other seed is derived from this
TARGET = "pm"            # permanent magnet (rotor) temperature, degC
GROUP = "profile_id"     # measurement session (drive cycle)

# measured inputs only. stator temperatures are NOT used as inputs, since in
# a production drive they are themselves estimated
RAWIN = ["ambient", "coolant", "u_d", "u_q", "motor_speed", "i_d", "i_q", "torque"]
FS = 2.0                 # sampling rate of the dataset, Hz
TEMPSIG = RAWIN + ["i_s", "p_el"]    # signals given EWMA & rolling features
TCONST = [1, 5, 30, 300, 900]        # time constants of the windows, s
NTHIN = 10               # keep every 10th row after feature build (1 row = 5 s)

# ===== Settings: evaluation =====
LEVELS = [0.90, 0.95]    # nominal coverage levels
TRIPQ = [0.90, 0.95]     # derating trips, as quantiles of the training pm
NFOLD = 5                # session folds
NTESTSESS = 8            # whole sessions held out per fold
CALFRAC = 0.25           # share of development rows used for calibration
CALMAX = 40000           # cap on calibration rows per fold
TRAINMAX = 150000        # cap on training rows per fold
PROTOCOLS = ["session", "session_cal", "random"]
NBINS = 4                # speed x torque bins for conditional coverage
WCLIP = (0.05, 20.0)     # clip range for the likelihood ratio weights
ACIGAM = 0.01            # ACI step size

# protocol names used in the paper
PROTONAME = {"random": "Random split",
             "session": "In-cycle calibration",
             "session_cal": "Held-out-cycle calibration"}

# LightGBM settings, same for mean & quantile models
LGBMPAR = dict(n_estimators=400, learning_rate=0.05, num_leaves=63,
               min_child_samples=200, subsample=0.8, subsample_freq=1,
               colsample_bytree=0.8, n_jobs=-1, random_state=SEED, verbose=-1)

for d in (RESDIR, PREDDIR, EXTRADIR, FIGDIR, TABDIR):
    d.mkdir(exist_ok=True)


# ===== Data loading =====

# LOADFRAME Load the working feature frame written by 01_build_features.py
#
# X, y, grp, spd, trq, featcols = loadframe()
#
# output:
# X: feature matrix (float32), columns in model order
# y: magnet temperature (float64), degC
# grp: session id of every row
# spd, trq: motor speed & torque, for the conditional coverage figure
# featcols: feature names
def loadframe():
    frame = pd.read_parquet(FEATFILE)
    featcols = FEATCOLFILE.read_text().splitlines()
    grp = frame[GROUP].to_numpy()
    y = frame[TARGET].to_numpy(np.float64)
    spd = frame["motor_speed"].to_numpy(np.float32)
    trq = frame["torque"].to_numpy(np.float32)
    X = frame[featcols].to_numpy(np.float32)
    del frame
    return X, y, grp, spd, trq, featcols


# LOADSPLITS Load the train/cal/test row indices written by 02_make_splits.py
#
# splits = loadsplits()
#
# output:
# splits: list of dict, one per (fold, protocol), with keys
#         fold, protocol, train, cal, test (row indices into the frame)
def loadsplits():
    d = np.load(SPLITFILE)
    man = json.loads(FOLDFILE.read_text())
    splits = []
    for cntfold in range(man["n_session_folds"]):
        for proto in ("session", "session_cal", "random"):
            tag = f"{proto}_f{cntfold}"
            splits.append(dict(fold=cntfold, protocol=proto,
                               train=d[tag + "_train"], cal=d[tag + "_cal"],
                               test=d[tag + "_test"]))
    return splits


# GETYRANGE Range of pm over the whole working frame, used to normalise width
def getyrange(y):
    return float(y.max() - y.min())


# ===== Predictors =====

# MAKERIDGE Ridge regression on standardised features
def makeridge():
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=SEED))


# MAKELGBM LightGBM mean regressor, or quantile regressor if q is given
#
# input:
# q: quantile level (0<q<1), None for the mean model
def makelgbm(q=None):
    import lightgbm as lgb
    if q is None:
        return lgb.LGBMRegressor(objective="regression", **LGBMPAR)
    return lgb.LGBMRegressor(objective="quantile", alpha=q, **LGBMPAR)


# ===== Point & interval metrics =====

# PTMETRICS Point accuracy of a mean predictor
#
# input:
# y, mu: measured & predicted temp
#
# output:
# dict with mae, rmse, max_abs_err (degC)
def ptmetrics(y, mu):
    err = mu - y
    return {"mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "max_abs_err": float(np.max(np.abs(err)))}


# CALPICP Prediction interval coverage probability (realised coverage)
def calpicp(y, lo, hi):
    return float(np.mean((y >= lo) & (y <= hi)))


# CALPICPUP One-sided coverage of the upper bound, P(y <= hi)
# (over-temperature protection only uses the upper bound)
def calpicpup(y, hi):
    return float(np.mean(np.asarray(y) <= np.asarray(hi)))


# CALMPIW Mean interval width, degC
def calmpiw(lo, hi):
    return float(np.mean(hi - lo))


# CALNMPIW Mean interval width divided by the pm range of the working frame
def calnmpiw(lo, hi, yrange):
    return float(np.mean(hi - lo) / yrange) if yrange > 0 else float("nan")


# CALWINKLER Winkler (interval) score, degC, lower is better
#
# input:
# y, lo, hi: measured temp & interval bounds
# alp: miscoverage level
#
# width + (2/alp) x distance outside the interval, averaged over rows
def calwinkler(y, lo, hi, alp):
    width = hi - lo
    below = y < lo
    above = y > hi
    pen = np.zeros_like(width, dtype=np.float64)
    pen[below] = (2.0 / alp) * (lo[below] - y[below])
    pen[above] = (2.0 / alp) * (y[above] - hi[above])
    return float(np.mean(width + pen))


# IVMETRICS All interval metrics for one set of intervals
#
# output:
# dict with picp, picp_upper, mpiw, nmpiw, winkler and the half-width
# median, 90th percentile & interquartile range (width dispersion)
def ivmetrics(y, lo, hi, alp, yrange):
    hw = (np.asarray(hi) - np.asarray(lo)) / 2.0
    return {"picp": calpicp(y, lo, hi),
            "picp_upper": calpicpup(y, hi),
            "mpiw": calmpiw(lo, hi),
            "nmpiw": calnmpiw(lo, hi, yrange),
            "winkler": calwinkler(y, lo, hi, alp),
            "halfwidth_p50": float(np.median(hw)),
            "halfwidth_p90": float(np.quantile(hw, 0.90)),
            "halfwidth_iqr": float(np.quantile(hw, 0.75) - np.quantile(hw, 0.25))}


# GETDERATE Outcome of the interval inside a derating rule
#
# d = getderate(y, hi, mu, trip)
#
# input:
# y: measured temp
# hi: interval upper bound (interval rule acts when hi >= trip)
# mu: point prediction (point rule acts when mu >= trip)
# trip: derating threshold, degC
#
# output:
# d: dict, for tag iv (interval rule) and pt (point rule)
#    missed_exceed_<tag>: share of hot rows (y >= trip) the rule missed
#    nuisance_derate_<tag>: share of safe rows the rule acted on
#    derate_duty_<tag>: share of all rows the rule acted on
#    plus the trip and the share of hot rows (hot_frac)
def getderate(y, hi, mu, trip):
    y = np.asarray(y)
    hot = y >= trip
    safe = ~hot
    nhot, nsafe = int(hot.sum()), int(safe.sum())
    d = {"trip": float(trip), "hot_frac": float(hot.mean())}
    for tag, act in (("iv", np.asarray(hi) >= trip), ("pt", np.asarray(mu) >= trip)):
        d[f"missed_exceed_{tag}"] = float((hot & ~act).sum() / nhot) if nhot else float("nan")
        d[f"nuisance_derate_{tag}"] = float((safe & act).sum() / nsafe) if nsafe else float("nan")
        d[f"derate_duty_{tag}"] = float(act.mean())
    return d


# CONDCOV Coverage inside each speed x torque quantile bin
#
# grid, cnts = condcov(y, lo, hi, spd, trq, nbins)
#
# output:
# grid: nbins x nbins coverage (rows = speed bin, cols = torque bin)
# cnts: number of test rows in each bin
def condcov(y, lo, hi, spd, trq, nbins):
    inband = (y >= lo) & (y <= hi)
    sedge = np.quantile(spd, np.linspace(0, 1, nbins + 1))
    tedge = np.quantile(trq, np.linspace(0, 1, nbins + 1))
    sedge[-1] += 1e-9    # include the max value in the top bin
    tedge[-1] += 1e-9
    sbin = np.clip(np.digitize(spd, sedge) - 1, 0, nbins - 1)
    tbin = np.clip(np.digitize(trq, tedge) - 1, 0, nbins - 1)
    grid = np.full((nbins, nbins), np.nan)
    cnts = np.zeros((nbins, nbins), dtype=int)
    for cnt in range(nbins):
        for cnt2 in range(nbins):
            m = (sbin == cnt) & (tbin == cnt2)
            cnts[cnt, cnt2] = int(m.sum())
            if cnts[cnt, cnt2] > 0:
                grid[cnt, cnt2] = float(inband[m].mean())
    return grid, cnts


# ===== Conformal prediction =====

# GETQHAT Finite-sample conformal quantile of sorted scores
#
# qhat = getqhat(ssort, lev)
#
# input:
# ssort: conformity scores, sorted ascending
# lev: 1 - miscoverage level
#
# output:
# qhat: the ceil((n+1)*lev)-th smallest score, +inf if that rank exceeds n
def getqhat(ssort, lev):
    n = len(ssort)
    if lev <= 0:
        return 0.0
    k = math.ceil((n + 1) * lev)
    if k > n:
        return float("inf")
    return float(ssort[k - 1])


# SPLITCP Split conformal prediction interval, absolute residual score
#
# lo, hi = splitcp(mu_cal, y_cal, mu_te, alp)
#
# input:
# mu_cal, y_cal: predicted & measured temp, calibration set
# mu_te: predicted temp, test set
# alp: miscoverage level (0.1 for 90%)
#
# output:
# lo, hi: interval bounds on test set
def splitcp(mu_cal, y_cal, mu_te, alp):
    res = np.sort(np.abs(y_cal - mu_cal))
    qhat = getqhat(res, 1.0 - alp)
    return mu_te - qhat, mu_te + qhat


# CQRCP Conformalized quantile regression interval
# (Romano, Patterson & Candes, NeurIPS 2019)
#
# lo, hi = cqrcp(qlo_cal, qhi_cal, y_cal, qlo_te, qhi_te, alp)
#
# input:
# qlo_cal, qhi_cal: lower & upper quantile predictions, calibration set
# y_cal: measured temp, calibration set
# qlo_te, qhi_te: lower & upper quantile predictions, test set
# alp: miscoverage level
#
# output:
# lo, hi: interval bounds on test set
def cqrcp(qlo_cal, qhi_cal, y_cal, qlo_te, qhi_te, alp):
    sc = np.sort(np.maximum(qlo_cal - y_cal, y_cal - qhi_cal))
    qhat = getqhat(sc, 1.0 - alp)
    # widen both quantile bounds by the same amount
    return qlo_te - qhat, qhi_te + qhat


# DOMAINODDS Likelihood ratio estimate p_test(x)/p_cal(x) from a domain
# classifier (calibration = 0, test = 1)
#
# w_cal, w_te, diag = domainodds(X_cal, X_te, kind, seed)
#
# input:
# X_cal, X_te: features of calibration & test rows (test LABELS not used)
# kind: 'logistic' (balanced logistic regression, used in the paper), or
#       'lgbm_crossfit' (LightGBM classifier, 2-fold cross-fitted)
# seed: random seed for the cross-fitting
#
# output:
# w_cal, w_te: unclipped odds for calibration & test rows
# diag: dict with domain_auc, and for logistic domain_converged, domain_n_iter
def domainodds(X_cal, X_te, kind, seed):
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    Xa = np.vstack([X_cal, X_te])
    da = np.concatenate([np.zeros(len(X_cal)), np.ones(len(X_te))])
    diag = {}
    if kind == "logistic":
        Xs = StandardScaler().fit_transform(Xa)
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            clf.fit(Xs, da)
            conv = not any(issubclass(x.category, ConvergenceWarning) for x in caught)
        p = clf.predict_proba(Xs)[:, 1]
        diag["domain_converged"] = bool(conv)
        diag["domain_n_iter"] = int(np.max(clf.n_iter_))
    elif kind == "lgbm_crossfit":
        import lightgbm as lgb
        p = np.empty(len(da))
        skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
        for itr, ite in skf.split(Xa, da):
            clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31,
                                     min_child_samples=200, subsample=0.8, subsample_freq=1,
                                     colsample_bytree=0.8, class_weight="balanced",
                                     random_state=seed, n_jobs=-1, verbose=-1)
            clf.fit(Xa[itr], da[itr])
            p[ite] = clf.predict_proba(Xa[ite])[:, 1]
    else:
        raise ValueError(kind)
    diag["domain_auc"] = float(roc_auc_score(da, p))
    p = np.clip(p, 1e-4, 1 - 1e-4)
    odds = p / (1.0 - p)    # balanced training, so odds = likelihood ratio
    return odds[:len(X_cal)], odds[len(X_cal):], diag


# WQUANTILE Weighted conformal quantile (Tibshirani, Foygel Barber, Candes &
# Ramdas, NeurIPS 2019)
#
# qhat = wquantile(sc, w, lev)
#
# input:
# sc: conformity scores, calibration set (any order)
# w: likelihood ratio weights of the calibration rows
# lev: 1 - miscoverage level
#
# output:
# qhat: weighted quantile, +inf if the level is not reached
#
# NOTE: the point mass at +inf for the unseen test score is given the MEAN
# calibration weight, not the test row's own weight w(x_test). The paper's
# supplementary table S4 shows the exact per-row version changes coverage by
# 0.001 at most (see wcpexact in 05_revision_extras.py).
def wquantile(sc, w, lev):
    order = np.argsort(sc)
    s = sc[order]
    ws = w[order]
    winf = float(np.mean(w))    # mass for the test score
    tot = ws.sum() + winf
    cw = np.cumsum(ws) / tot
    k = np.searchsorted(cw, lev, side="left")
    if k >= len(s):
        return float("inf")
    return float(s[k])


# ORDUNIQUE Unique values in order of first appearance (session order)
def ordunique(a):
    seen = set()
    out = []
    for x in a:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# ACICP Adaptive conformal inference (Gibbs & Candes, NeurIPS 2021)
#
# lo, hi = acicp(ssort, mu_te, y_te, streamid, alp, gam, delay)
#
# input:
# ssort: absolute calibration residuals, sorted ascending
# mu_te, y_te: predicted & measured temp, test set (in time order)
# streamid: stream of each test row. the level restarts at the start of
#           every stream (one stream = one held-out session)
# alp: target miscoverage level
# gam: step size (0.01 in the paper)
# delay: rows before the miss indicator of a step is available
#        (0 = the standard ACI assumption, used in the main results)
#
# output:
# lo, hi: interval bounds on test set
#
# The effective miscoverage is floored at 1/(n+1), so the widest interval is
# mu +/- max(residual) instead of +/-inf (as in Zaffran et al., ICML 2022).
def acicp(ssort, mu_te, y_te, streamid, alp, gam=ACIGAM, delay=0):
    n = len(ssort)
    alpfloor = 1.0 / (n + 1)
    lo = np.empty(len(mu_te))
    hi = np.empty(len(mu_te))
    streamid = np.asarray(streamid)
    for sid in ordunique(streamid):
        idx = np.where(streamid == sid)[0]
        alp_k = alp
        err = np.empty(len(idx))
        for cnt, t in enumerate(idx):
            alp_eff = min(max(alp_k, alpfloor), 1.0)
            qhat = getqhat(ssort, 1.0 - alp_eff)
            lo[t] = mu_te[t] - qhat
            hi[t] = mu_te[t] + qhat
            err[cnt] = 0.0 if (lo[t] <= y_te[t] <= hi[t]) else 1.0
            # update miscoverage level with the newest miss indicator available
            cntold = cnt - delay
            if cntold >= 0:
                alp_k = min(max(alp_k + gam * (alp - err[cntold]), alpfloor), 1.0)
    return lo, hi


# ===== Tables =====

# SUMMFOLDS Mean & standard deviation over folds
#
# out = summfolds(df, keys, mets)
#
# input:
# df: one row per fold
# keys: columns that identify a result (method, protocol, level...)
# mets: metric columns to summarise
#
# output:
# out: one row per key, columns <metric>_mean and <metric>_std
def summfolds(df, keys, mets):
    g = df.groupby(keys)[mets].agg(["mean", "std"]).reset_index()
    g.columns = keys + [f"{m}_{s}" for m in mets for s in ("mean", "std")]
    return g


# PREDFILE Path of the saved predictions for one split
def predfile(sp):
    return PREDDIR / f"{sp['protocol']}_f{sp['fold']}.npz"
