# 06_FIGURES_TABLES Figures 1 to 4 and all tables of the paper
#
# python 06_figures_tables.py
#
# input:
# results/audit_table.csv, results/table4_derating.csv,
# results/point_metrics.csv, results/figure_data.npz, results/test_folds.json
# (from 02 & 04), results/extras/*_summary.csv (from 05)
#
# output:
# results/figs/Figure_1..4 (.png at 600 dpi and .pdf)
# results/tables/*.csv and ALL_TABLES.md (every table in one file)
#
# Nothing is recomputed here, the script only reads the saved results.
# If 05 was run with RUNCQR = False, Table S6 is skipped.

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import utils as ut

# ===== Settings: names & colours =====
PROTOORDER = ["random", "session", "session_cal"]
PREDNAME = {"lgbm": "LightGBM", "ridge": "Ridge"}
WRAPNAME = {"split": "split conformal", "cqr": "CQR", "weighted": "weighted conformal",
            "aci": "ACI"}
# the 7 predictor + method pairs of the main grid (no ridge + CQR, see 04)
METHODS = ["ridge|split", "ridge|weighted", "ridge|aci",
           "lgbm|split", "lgbm|cqr", "lgbm|weighted", "lgbm|aci"]
METHODLAB = {"ridge|split": "Ridge\nsplit", "ridge|weighted": "Ridge\nweighted",
             "ridge|aci": "Ridge\nACI", "lgbm|split": "LightGBM\nsplit",
             "lgbm|cqr": "LightGBM\nCQR", "lgbm|weighted": "LightGBM\nweighted",
             "lgbm|aci": "LightGBM\nACI"}

# colourblind safe colours (Okabe-Ito)
COL = {"random": "#0072B2", "session_cal": "#009E73", "session": "#D55E00",
       "nominal": "#111111", "grid": "#DDDDDD", "band": "#56B4E9", "true": "#111111",
       "miss": "#D55E00", "cal": "#0072B2", "test": "#D55E00"}

ZOOM = (120, 130)    # time window for Figure 2(c), min

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.color": COL["grid"],
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 150})

mdparts = []    # collects every table for ALL_TABLES.md


# ===== Helpers =====

# SAVEFIG Save a figure as png (600 dpi) and pdf, then close it
def savefig(fig, name):
    p = ut.FIGDIR / f"{name}.png"
    fig.savefig(p, bbox_inches="tight", dpi=600)
    fig.savefig(p.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return p


# PMSD Format mean & sd as "m ± s"
#
# input:
# m, s: mean & sd
# k: decimals
# scl: scale factor (100 for percent)
def pmsd(m, s, k=2, scl=1.0):
    return f"{m * scl:.{k}f} ± {s * scl:.{k}f}"


# PUTTABLE Save one table as csv and add it to ALL_TABLES.md
def puttable(name, df, note=""):
    df.to_csv(ut.TABDIR / f"{name}.csv", index=False)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    mdparts.append(f"### {name}\n\n{note}\n\n" + "\n".join(lines) + "\n")


# GETFIG Example arrays saved by 04 for one method (fold 0, in-cycle, 90%)
def getfig(fd, wrap):
    key = f"lgbm_{wrap}_90"
    return {k: fd[f"{key}_{k}"] for k in ("y", "lo", "hi", "mu", "speed", "torque", "stream")}


# ===== Figures =====

# FIG1 Realised coverage of every method under the three protocols,
# (a) 90% and (b) 95% nominal
def fig1(aud):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    w = 0.8 / len(PROTOORDER)
    for ax, lev, tag in zip(axes, ut.LEVELS, ("(a)", "(b)")):
        sub = aud[np.isclose(aud["nominal"], lev)]
        x = np.arange(len(METHODS))
        for cnt, proto in enumerate(PROTOORDER):
            vals, errs = [], []
            for m in METHODS:
                p, wr = m.split("|")
                r = sub[(sub.predictor == p) & (sub.wrapper == wr) & (sub.protocol == proto)]
                vals.append(float(r["picp_mean"].iloc[0]) if len(r) else np.nan)
                errs.append(float(r["picp_std"].iloc[0]) if len(r) else 0.0)
            off = (cnt - (len(PROTOORDER) - 1) / 2.0) * w
            ax.bar(x + off, vals, w, yerr=errs, capsize=2, color=COL[proto],
                   label=ut.PROTONAME[proto], edgecolor="k", linewidth=0.4)
        ax.axhline(lev, color=COL["nominal"], ls="--", lw=1.2, label="Nominal level")
        ax.set_xticks(x)
        ax.set_xticklabels([METHODLAB[m] for m in METHODS], fontsize=8)
        ax.set_title(f"{tag} Nominal {lev:.0%}", fontsize=10)
        ax.set_ylim(0.0, 1.05)
    axes[0].set_ylabel("Realised coverage")
    axes[0].legend(loc="lower left", fontsize=7.5, framealpha=0.95)
    fig.tight_layout()
    return savefig(fig, "Figure_1")


# FIG2 Interval band over the longest held-out session, (a) split, (b) ACI,
# (c) a 10 min detail of (b) at step resolution
def fig2(fd):
    ds, da = getfig(fd, "split"), getfig(fd, "aci")
    # pick the longest test session
    sizes = [(s, int(np.sum(ds["stream"] == s))) for s in ut.ordunique(ds["stream"].tolist())]
    sid = max(sizes, key=lambda t: t[1])[0]
    m = ds["stream"] == sid
    t = np.arange(int(m.sum())) / (ut.FS / ut.NTHIN) / 60.0    # min

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), gridspec_kw=dict(height_ratios=[3, 3, 2]))
    for ax, d, name, tag in ((axes[0], ds, "Split conformal", "(a)"),
                             (axes[1], da, "Adaptive conformal inference", "(b)")):
        y, lo, hi = d["y"][m], d["lo"][m], d["hi"][m]
        # steps with no edge line, so each 5 s step shows as it is
        ax.fill_between(t, lo, hi, step="post", color=COL["band"], alpha=0.5,
                        linewidth=0, label="90% interval")
        ax.plot(t, y, color=COL["true"], lw=0.9, label="Measured magnet temperature")
        out = (y < lo) | (y > hi)
        ax.scatter(t[out], y[out], s=7, color=COL["miss"], zorder=5,
                   label=f"Outside interval ({out.mean():.1%})")
        ax.set_title(f"{tag} {name}, in-cycle calibration: coverage {1 - out.mean():.1%} "
                     f"on session {int(sid)}", fontsize=10)
        ax.set_ylabel("Temperature (°C)")
        ax.legend(loc="upper left", fontsize=8, ncol=3, framealpha=0.95)
    axes[1].set_xlabel("Time within held-out cycle (min)")
    axes[1].tick_params(labelbottom=True)

    # (c) detail of the ACI band
    win = (t >= ZOOM[0]) & (t < ZOOM[1])
    y, lo, hi = da["y"][m][win], da["lo"][m][win], da["hi"][m][win]
    tz = t[win]
    ax = axes[2]
    ax.fill_between(tz, lo, hi, step="post", color=COL["band"], alpha=0.5, linewidth=0)
    ax.step(tz, hi, where="post", color=COL["band"], lw=0.8)
    ax.step(tz, lo, where="post", color=COL["band"], lw=0.8)
    ax.plot(tz, y, color=COL["true"], lw=0.9)
    out = (y < lo) | (y > hi)
    ax.scatter(tz[out], y[out], s=10, color=COL["miss"], zorder=5)
    ax.set_xlim(*ZOOM)
    ax.set_title(f"(c) Detail of (b), {ZOOM[0]}–{ZOOM[1]} min, one step = "
                 f"{ut.NTHIN / ut.FS:.0f} s", fontsize=10)
    ax.set_ylabel("Temperature (°C)")
    ax.set_xlabel("Time within held-out cycle (min)")
    fig.tight_layout()
    return savefig(fig, "Figure_2")


# FIG3 Coverage per speed x torque bin, (a) split, (b) ACI
def fig3(fd):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, wrap, name in zip(axes, ("split", "aci"),
                              ("(a) Split conformal", "(b) Adaptive conformal inference")):
        d = getfig(fd, wrap)
        grid, _ = ut.condcov(d["y"], d["lo"], d["hi"], d["speed"], d["torque"], ut.NBINS)
        im = ax.imshow(grid, origin="lower", cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
        for cnt in range(ut.NBINS):
            for cnt2 in range(ut.NBINS):
                if not np.isnan(grid[cnt, cnt2]):
                    ax.text(cnt2, cnt, f"{grid[cnt, cnt2]:.2f}", ha="center", va="center",
                            fontsize=8)
        ax.set_xticks(range(ut.NBINS))
        ax.set_xticklabels([f"Q{j + 1}" for j in range(ut.NBINS)])
        ax.set_yticks(range(ut.NBINS))
        ax.set_yticklabels([f"Q{i + 1}" for i in range(ut.NBINS)])
        ax.grid(False)
        ax.set_xlabel("Torque quantile bin")
        if ax is axes[0]:
            ax.set_ylabel("Motor-speed quantile bin")
        ax.set_title(name, fontsize=10)
    fig.colorbar(im, ax=axes, fraction=0.046, pad=0.04, label="Realised coverage in bin")
    return savefig(fig, "Figure_3")


# FIG4 Calibration vs test absolute residuals, one panel per protocol
# (fold 0, LightGBM)
def fig4(fd, pred="lgbm"):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharex=True, sharey=True)
    hi = max(float(np.quantile(fd[f"resid_{pred}_{p}_test"], 0.99)) for p in PROTOORDER)
    bins = np.linspace(0, hi, 60)
    names = {"cal": "Calibration", "test": "Test"}
    for ax, proto, tag in zip(axes, PROTOORDER, ("(a)", "(b)", "(c)")):
        for k, ls in (("cal", "--"), ("test", ":")):
            r = fd[f"resid_{pred}_{proto}_{k}"]
            q = float(np.quantile(r, 0.90))
            ax.hist(r, bins=bins, density=True, alpha=0.55, color=COL[k],
                    label=f"{names[k]} (90th pct {q:.2f} °C)")
            ax.axvline(q, color=COL[k], ls=ls, lw=1.4)
        ax.set_title(f"{tag} {ut.PROTONAME[proto]}", fontsize=10)
        ax.set_xlabel("Absolute residual (°C)")
        ax.legend(fontsize=7.5, framealpha=0.95)
    axes[0].set_ylabel("Density")
    fig.tight_layout()
    return savefig(fig, "Figure_4")


# ===== Main tables =====

# TABLE1 Point accuracy, both session-wise protocols
def table1():
    p = pd.read_csv(ut.RESDIR / "point_metrics.csv")
    rows = []
    for pr in ("ridge", "lgbm"):
        for proto in ("session", "session_cal"):
            r = p[(p.predictor == pr) & (p.protocol == proto)].iloc[0]
            rows.append({"Predictor": PREDNAME[pr], "Protocol": ut.PROTONAME[proto],
                         "MAE (°C)": pmsd(r.mae_mean, r.mae_std),
                         "RMSE (°C)": pmsd(r.rmse_mean, r.rmse_std),
                         "Max. abs. error (°C)": pmsd(r.max_abs_err_mean, r.max_abs_err_std)})
    puttable("Table_1", pd.DataFrame(rows),
             "Point accuracy, mean ± SD over five folds, both session-wise protocols.")


# TABLE2 Coverage, width & Winkler score of the full grid, both levels
def table2():
    a = pd.read_csv(ut.RESDIR / "audit_table.csv")
    rows = []
    for lev in ut.LEVELS:
        for proto in ("session", "session_cal"):
            sub = a[(a.protocol == proto) & np.isclose(a.nominal, lev)]
            # width is given relative to LightGBM + split, same protocol & level
            base = sub[(sub.predictor == "lgbm") & (sub.wrapper == "split")].nmpiw_mean.iloc[0]
            for m in METHODS:
                pr, wr = m.split("|")
                r = sub[(sub.predictor == pr) & (sub.wrapper == wr)]
                if not len(r):
                    continue
                r = r.iloc[0]
                rows.append({"Nominal": f"{lev:.0%}", "Protocol": ut.PROTONAME[proto],
                             "Method": f"{PREDNAME[pr]} + {WRAPNAME[wr]}",
                             "PICP": f"{r.picp_mean:.3f}",
                             "Coverage gap": f"{r.coverage_gap:+.3f}",
                             "NMPIW": f"{r.nmpiw_mean:.3f}",
                             "Width ratio": f"{r.nmpiw_mean / base:.2f}×",
                             "Winkler (°C)": f"{r.winkler_mean:.2f}"})
    puttable("Table_2", pd.DataFrame(rows),
             "Mean over five folds. Width ratio is NMPIW relative to LightGBM + split conformal "
             "under the same protocol and level. Ridge + CQR is in Table S6.")


# TABLE3 Derating outcome, (a) 90th percentile trip with the 90% interval,
# (b) 95th percentile trip with the 95% interval
def table3():
    dall = pd.read_csv(ut.RESDIR / "table4_derating.csv")
    for q, tag in ((90, "a"), (95, "b")):
        d = dall[np.isclose(dall.nominal, q / 100)]
        rows = []
        for proto in PROTOORDER:
            for rule in ("point", "split", "weighted", "cqr", "aci"):
                row = {"Protocol": ut.PROTONAME[proto],
                       "Rule": "Point estimate (no interval)" if rule == "point" else f"+ {WRAPNAME[rule]}"}
                for pr in ("lgbm", "ridge"):
                    # the point rule is stored with every method, take it from split
                    if rule == "point":
                        r = d[(d.predictor == pr) & (d.wrapper == "split") & (d.protocol == proto)]
                        col = "pt"
                    else:
                        r = d[(d.predictor == pr) & (d.wrapper == rule) & (d.protocol == proto)]
                        col = "iv"
                    if len(r):
                        r = r.iloc[0]
                        row[f"{PREDNAME[pr]} missed (%)"] = pmsd(r[f"missed_exceed_{col}_q{q}_mean"],
                                                                 r[f"missed_exceed_{col}_q{q}_std"], 1, 100)
                        row[f"{PREDNAME[pr]} nuisance (%)"] = pmsd(r[f"nuisance_derate_{col}_q{q}_mean"],
                                                                   r[f"nuisance_derate_{col}_q{q}_std"], 1, 100)
                    else:
                        row[f"{PREDNAME[pr]} missed (%)"] = "—"
                        row[f"{PREDNAME[pr]} nuisance (%)"] = "—"
                rows.append(row)
        puttable(f"Table_3{tag}", pd.DataFrame(rows),
                 f"Derating at the {q}th-percentile trip, upper bound of the {q}% interval, "
                 f"mean ± SD over five folds.")


# HOTROWS Hot test rows per fold, and calibration sessions per fold
def hotrows():
    frame = pd.read_parquet(ut.FEATFILE, columns=[ut.GROUP, ut.TARGET])
    grp = frame[ut.GROUP].to_numpy()
    y = frame[ut.TARGET].to_numpy(np.float64)
    del frame
    rows = []
    for sp in ut.loadsplits():
        if sp["protocol"] == "random":
            continue
        ytr, yte = y[sp["train"]], y[sp["test"]]
        r = {"Fold": sp["fold"] + 1, "Protocol": ut.PROTONAME[sp["protocol"]], "Test rows": len(yte)}
        for q in ut.TRIPQ:
            trip = float(np.quantile(ytr, q))
            ishot = yte >= trip
            qq = int(q * 100)
            r[f"Trip {qq}th (°C)"] = f"{trip:.1f}"
            r[f"Hot rows {qq}th"] = int(ishot.sum())
            r[f"Hot share {qq}th (%)"] = f"{100 * ishot.sum() / len(yte):.1f}"
            # how many of the 8 test sessions the hot rows come from
            r[f"Sessions with hot rows {qq}th"] = int(len(np.unique(grp[sp["test"]][ishot])))
        rows.append(r)
    puttable("Hot_rows_per_fold", pd.DataFrame(rows),
             "Genuinely hot test rows (y >= trip) per fold. The trip is a quantile of that "
             "fold's training targets.")

    man = json.loads(ut.FOLDFILE.read_text())
    cs = [{"Fold": int(k) + 1,
           "Calibration sessions (held-out-cycle)": len(v["session_cal"]["cal_sessions"]),
           "Calibration rows": v["session_cal"]["n_cal"],
           "Test sessions": len(v["test_sessions"]), "Test rows": v["n_test"]}
          for k, v in sorted(man["folds"].items(), key=lambda kv: int(kv[0]))]
    puttable("Calibration_sessions_per_fold", pd.DataFrame(cs), "")


# ===== Supplementary tables =====

# SHORTPROTO Short protocol name for the supplementary tables
def shortproto(s):
    return s.replace("session_cal", "Held-out-cycle").replace("session", "In-cycle")


# SUPPTABLES Tables S1 to S6 from the outputs of 05_revision_extras.py
def supptables():
    ivc = ["picp_mean", "picp_std", "mpiw_mean", "winkler_mean"]

    s = pd.read_csv(ut.EXTRADIR / "aci_sweep_summary.csv")
    s = s.assign(protocol=s.protocol.map(shortproto), predictor=s.predictor.map(PREDNAME))
    puttable("S1_ACI_step_size", s[["nominal", "predictor", "protocol", "gamma"] + ivc].round(3),
             "ACI coverage and width against the step size gamma (main results use 0.01).")

    d = pd.read_csv(ut.EXTRADIR / "aci_delay_summary.csv")
    d = d.assign(protocol=d.protocol.map(shortproto), predictor=d.predictor.map(PREDNAME))
    puttable("S2_ACI_feedback_delay", d[["nominal", "predictor", "protocol", "delay_min"] + ivc].round(3),
             "ACI (gamma = 0.01) when the miss indicator for each step arrives delay_min minutes late.")

    c = pd.read_csv(ut.EXTRADIR / "aci_cycle_summary.csv")
    c = c.assign(protocol=c.protocol.map(shortproto), predictor=c.predictor.map(PREDNAME))
    puttable("S3_between_cycle_update", c[["nominal", "predictor", "protocol", "gamma_cycle"] + ivc].round(3),
             "Level fixed within each test cycle, updated once at its end from that cycle's miss rate.")

    w = pd.read_csv(ut.EXTRADIR / "weighted_summary.csv")
    w = w.assign(protocol=w.protocol.map(shortproto), predictor=w.predictor.map(PREDNAME))
    puttable("S4_weighted_sensitivity",
             w[["nominal", "predictor", "protocol", "classifier", "clip_lo", "clip_hi",
                "test_weight", "picp_mean", "picp_std", "inf_frac_mean", "nmpiw_mean",
                "domain_auc_mean", "clip_frac_mean", "ess_frac_mean"]].round(3),
             "Weighted split conformal: domain classifier x clip range x test-point weight. "
             "inf_frac = share of test rows given an unbounded interval (width metrics over "
             "finite rows only).")

    g = pd.read_csv(ut.EXTRADIR / "ceiling_summary.csv")
    g = g.assign(protocol=g.protocol.map(shortproto), predictor=g.predictor.map(PREDNAME))
    puttable("S5_reweighting_ceiling", g.round(4),
             "q_needed_test: test residual quantile at the nominal level. cal_frac_below_q_needed: "
             "share of calibration residuals below it. picp_at_qmax: coverage if the interval used "
             "the largest calibration residual, the widest any finite reweighting can produce.")

    # S6 only if part E of 05 was run
    f = ut.EXTRADIR / "ridge_cqr_exact_n16000_summary.csv"
    if not f.exists():
        print("Table S6 skipped, run 05 with RUNCQR = True first")
        return
    q = pd.read_csv(f)
    rows = []
    for lev in ut.LEVELS:
        qq = int(lev * 100)
        for proto in PROTOORDER:
            for wr, name in (("split_sub", "Ridge + split conformal"),
                             ("cqr_exact", "Linear QR + CQR")):
                r = q[(q.protocol == proto) & (q.wrapper == wr) & np.isclose(q.nominal, lev)].iloc[0]
                rows.append({"Nominal": f"{lev:.0%}", "Protocol": ut.PROTONAME[proto], "Method": name,
                             "PICP": pmsd(r.picp_mean, r.picp_std, 3),
                             "NMPIW": f"{r.nmpiw_mean:.3f}",
                             "Winkler (°C)": f"{r.winkler_mean:.2f}",
                             f"Missed at {qq}th trip (%)": pmsd(r[f"missed_exceed_iv_q{qq}_mean"],
                                                                r[f"missed_exceed_iv_q{qq}_std"], 1, 100),
                             f"Nuisance at {qq}th trip (%)": pmsd(r[f"nuisance_derate_iv_q{qq}_mean"],
                                                                  r[f"nuisance_derate_iv_q{qq}_std"], 1, 100)})
    puttable("S6_ridge_cqr_exact", pd.DataFrame(rows),
             "Linear quantile regression (exact, HiGHS) + CQR against ridge + split conformal, both "
             "fitted on the same 16,000-row random subsample of each fold's training rows "
             "(calibration and test sets unchanged). Mean ± SD over five folds.")


if __name__ == "__main__":
    # ===== Step 1: figures =====
    aud = pd.read_csv(ut.RESDIR / "audit_table.csv")
    fd = np.load(ut.RESDIR / "figure_data.npz")
    for p in (fig1(aud), fig2(fd), fig3(fd), fig4(fd)):
        print("saved", p)

    # ===== Step 2: tables =====
    table1()
    table2()
    table3()
    hotrows()
    supptables()
    (ut.TABDIR / "ALL_TABLES.md").write_text("# Tables (generated by 06_figures_tables.py)\n\n"
                                             + "\n".join(mdparts))
    print("saved tables to", ut.TABDIR)
