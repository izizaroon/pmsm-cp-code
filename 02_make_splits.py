# 02_MAKE_SPLITS Train / calibration / test rows for the three protocols
#
# python 02_make_splits.py
#
# input:
# results/features.parquet: from 01_build_features.py
#
# output:
# results/splits.npz: row indices for every (fold, protocol)
# results/test_folds.json: held-out sessions, set sizes and seeds per fold
#
# Five folds, each holding out 8 whole sessions as the test set. Per fold the
# three protocols differ ONLY in how the rows are grouped:
#   session     (in-cycle calibration) test = unseen sessions, calibration
#               rows drawn from the same sessions as the training rows
#   session_cal (held-out-cycle calibration) same test rows, calibration
#               from its own block of whole development sessions
#   random      the same pool of rows, reshuffled row by row, same set sizes
#               (exchangeable by construction)

import json

import numpy as np
import pandas as pd

import utils as ut


# MAKEFOLDS Partition the sessions into NFOLD held-out blocks
#
# folds = makefolds(sessid, seed)
#
# input:
# sessid: all session ids
# seed: master seed
#
# output:
# folds: list of NFOLD lists of NTESTSESS session ids
def makefolds(sessid, seed):
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(sessid))
    rng.shuffle(ids)
    folds = []
    for cnt in range(ut.NFOLD):
        k0 = cnt * ut.NTESTSESS
        folds.append(sorted(int(x) for x in ids[k0:k0 + ut.NTESTSESS]))
    return folds


# SPLITROWS Split development rows into train & cal, row by row
#
# itrain, ical = splitrows(idev, rng)
def splitrows(idev, rng):
    perm = rng.permutation(idev)
    ncal = min(int(round(ut.CALFRAC * len(perm))), ut.CALMAX)
    ical = perm[:ncal]
    itrain = perm[ncal:]
    if len(itrain) > ut.TRAINMAX:
        itrain = itrain[:ut.TRAINMAX]
    return np.sort(itrain), np.sort(ical)


# SPLITSESS Split development rows into train & cal along whole sessions
#
# itrain, ical, calsess = splitsess(idev, grp, ncal, ntrain, rng)
#
# input:
# idev: development row indices
# grp: session id of every row
# ncal, ntrain: target sizes (taken from the session protocol)
# rng: random generator of this fold
#
# output:
# itrain, ical: row indices, no session in both
# calsess: sessions given to calibration
#
# Sessions are taken in random order into the calibration block until it can
# give ncal rows. Both blocks are then subsampled to the target sizes.
def splitsess(idev, grp, ncal, ntrain, rng):
    gdev = grp[idev]
    sess = np.unique(gdev)
    order = rng.permutation(sess)

    calsess = []
    nacc = 0
    for s in order:
        if nacc >= ncal:
            break
        calsess.append(int(s))
        nacc += int((gdev == s).sum())

    calmask = np.isin(gdev, calsess)
    calpool = idev[calmask]
    trainpool = idev[~calmask]
    if len(calpool) > ncal:
        calpool = rng.choice(calpool, size=ncal, replace=False)
    if len(trainpool) > ntrain:
        trainpool = rng.choice(trainpool, size=ntrain, replace=False)
    return np.sort(trainpool), np.sort(calpool), sorted(calsess)


if __name__ == "__main__":
    # ===== Step 1: session folds =====
    grp = pd.read_parquet(ut.FEATFILE, columns=[ut.GROUP])[ut.GROUP].to_numpy()
    sessid = sorted(np.unique(grp).tolist())
    folds = makefolds(sessid, ut.SEED)
    iall = np.arange(len(grp))

    arrs = {}
    man = {"seed": ut.SEED, "n_session_folds": ut.NFOLD,
           "test_sessions_per_fold": ut.NTESTSESS, "build_thin": ut.NTHIN,
           "cal_frac": ut.CALFRAC, "cal_max_rows": ut.CALMAX,
           "train_max_rows": ut.TRAINMAX, "folds": {}}

    # ===== Step 2: three protocols per fold =====
    for cntfold, testsess in enumerate(folds):
        # one generator per fold, used in this order: session, session_cal, random
        rng = np.random.default_rng(ut.SEED + 1000 + cntfold)
        testmask = np.isin(grp, testsess)
        itest = iall[testmask]
        idev = iall[~testmask]

        # in-cycle calibration
        s_train, s_cal = splitrows(idev, rng)

        # held-out-cycle calibration, sizes matched to the above
        sc_train, sc_cal, calsess = splitsess(idev, grp, len(s_cal), len(s_train), rng)

        # random split, same pool of rows & same sizes
        pool = np.concatenate([idev, itest])
        perm = rng.permutation(pool)
        ntest, ncal, ntrain = len(itest), len(s_cal), len(s_train)
        r_test = np.sort(perm[:ntest])
        r_cal = np.sort(perm[ntest:ntest + ncal])
        r_train = np.sort(perm[ntest + ncal:ntest + ncal + ntrain])

        for proto, (itr, ica, ite) in (("session", (s_train, s_cal, itest)),
                                       ("session_cal", (sc_train, sc_cal, itest)),
                                       ("random", (r_train, r_cal, r_test))):
            arrs[f"{proto}_f{cntfold}_train"] = itr
            arrs[f"{proto}_f{cntfold}_cal"] = ica
            arrs[f"{proto}_f{cntfold}_test"] = ite

        man["folds"][str(cntfold)] = {
            "test_sessions": list(testsess), "n_test": int(ntest),
            "n_cal": int(ncal), "n_train": int(ntrain),
            "session_cal": {"cal_sessions": calsess, "n_cal": int(len(sc_cal)),
                            "n_train": int(len(sc_train)),
                            "train_shortfall": int(ntrain - len(sc_train))}}
        print(f"fold {cntfold}: test sessions {testsess}, train {ntrain}, cal {ncal}, "
              f"test {ntest}, held-out cal sessions {len(calsess)}")

    # ===== Step 3: save =====
    np.savez(ut.SPLITFILE, **arrs)
    man["y_range"] = ut.getyrange(pd.read_parquet(ut.FEATFILE, columns=[ut.TARGET])[ut.TARGET]
                                  .to_numpy(np.float64))
    ut.FOLDFILE.write_text(json.dumps(man, indent=2))
    print(f"saved {ut.SPLITFILE} and {ut.FOLDFILE}")
