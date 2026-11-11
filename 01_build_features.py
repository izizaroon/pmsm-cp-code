# 01_BUILD_FEATURES Build causal features from the raw Paderborn data
#
# python 01_build_features.py
#
# input:
# data/measures_v2.csv: raw dataset, 2 Hz, one profile_id per session
#                       (download link in README.md)
#
# output:
# results/features.parquet: working frame, one row every 5 s
# results/featcols.txt: feature names, in model order
#
# The magnet temperature has long thermal memory, so the instantaneous inputs
# are given exponentially weighted (EWMA) and rolling mean/std versions at
# several time constants. Everything is causal (past samples only) and is
# computed per session at the full 2 Hz, so no window crosses a session
# boundary. Only after that is every NTHIN-th row kept.

import numpy as np
import pandas as pd

import utils as ut


# ADDINTERACT Add physically motivated instantaneous features
#
# g = addinteract(g)
#
# input:
# g: rows of one session (raw columns)
#
# output:
# g: same rows with i_s, u_s, p_el, s_app, i_s_speed, torque_speed added
def addinteract(g):
    g = g.copy()
    g["i_s"] = np.sqrt(g["i_d"] ** 2 + g["i_q"] ** 2)       # current magnitude
    g["u_s"] = np.sqrt(g["u_d"] ** 2 + g["u_q"] ** 2)       # voltage magnitude
    g["p_el"] = g["u_d"] * g["i_d"] + g["u_q"] * g["i_q"]   # electrical power (without the 1.5)
    g["s_app"] = g["u_s"] * g["i_s"]                        # apparent power
    g["i_s_speed"] = g["i_s"] * g["motor_speed"]            # loss proxy
    g["torque_speed"] = g["torque"] * g["motor_speed"]      # mechanical power
    return g


INSTANT = ut.RAWIN + ["i_s", "u_s", "p_el", "s_app", "i_s_speed", "torque_speed"]


# GETFEATCOLS List of feature names, in the order the models see them
def getfeatcols():
    cols = list(INSTANT)
    for tc in ut.TCONST:
        for sig in ut.TEMPSIG:
            cols += [f"{sig}_ewm{tc}s", f"{sig}_rmean{tc}s", f"{sig}_rstd{tc}s"]
    return cols


# SESSFEAT Features of one session at full rate, then thinned
#
# feat = sessfeat(g)
#
# input:
# g: rows of one session, in time order
#
# output:
# feat: every NTHIN-th row, with session id, pm and all features
def sessfeat(g):
    g = addinteract(g)
    out = {sig: g[sig].to_numpy(dtype=np.float32) for sig in INSTANT}

    for tc in ut.TCONST:
        span = max(int(round(tc * ut.FS)), 2)    # window length in samples
        for sig in ut.TEMPSIG:
            s = g[sig]
            out[f"{sig}_ewm{tc}s"] = s.ewm(span=span, adjust=False).mean().to_numpy(np.float32)
            roll = s.rolling(span, min_periods=1)
            out[f"{sig}_rmean{tc}s"] = roll.mean().to_numpy(np.float32)
            out[f"{sig}_rstd{tc}s"] = roll.std().fillna(0.0).to_numpy(np.float32)

    feat = pd.DataFrame(out, index=g.index)
    feat[ut.GROUP] = g[ut.GROUP].to_numpy()
    feat[ut.TARGET] = g[ut.TARGET].to_numpy(np.float32)
    # thin only AFTER the windows are computed
    feat = feat.iloc[::ut.NTHIN]
    return feat


if __name__ == "__main__":
    # ===== Step 1: read raw data =====
    df = pd.read_csv(ut.RAWCSV)
    df[ut.GROUP] = df[ut.GROUP].astype(int)
    fcols = [c for c in df.columns if c != ut.GROUP]
    df[fcols] = df[fcols].astype(np.float32)
    print(f"raw data: {len(df):,} rows, {df[ut.GROUP].nunique()} sessions")

    # ===== Step 2: features, one session at a time =====
    featcols = getfeatcols()
    parts = []
    # sort=False keeps the sessions in file order, rows are already in time order
    for _, g in df.groupby(ut.GROUP, sort=False):
        parts.append(sessfeat(g))
    del df
    frame = pd.concat(parts, ignore_index=True)
    del parts
    frame[featcols] = frame[featcols].fillna(0.0).astype(np.float32)

    # ===== Step 3: save =====
    frame.to_parquet(ut.FEATFILE, index=False)
    ut.FEATCOLFILE.write_text("\n".join(featcols))
    print(f"features: {frame.shape[0]:,} rows x {len(featcols)} features, "
          f"saved to {ut.FEATFILE}")
