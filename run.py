"""Reproduce the main results of "Label Construction and the Measured Value of Nonlinear
Forecasting Models: Evidence from Bank Failure Prediction".

Usage:
    python run.py --ffiec data/ffiec/*.zip --failures data/fdic_failures.csv \
                  --date 2006-12-31 --out results
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).parent / "src"))
from dataset import BASE, EXTENDED, WIDER, build_cross_section, load_failures  # noqa: E402
from ffiec import load_zips, tidy  # noqa: E402
from models import (MODELS, _logit, delong_test, evaluate, nested_cv,  # noqa: E402
                    paired_bootstrap_ap)

OUTCOMES = {"stress": "Constructed stress indicator", "failure": "FDIC failure 2008-2010"}
LABELS = {"liq": "Liquid assets ratio", "ltd": "Loan-to-deposit", "lsize": "Log total assets",
          "equity_ratio": "Equity ratio", "tier1_lev": "Tier 1 leverage", "tier1_rb": "Tier 1 risk-based",
          "alll_loans": "Allowance / loans", "roa": "Return on assets",
          "brokered_dep": "Brokered deposits / deposits"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def with_extended(df):
    df = df.copy()
    df["liq_x_ltd"] = df["liq"] * df["ltd"]
    df["ltd_x_lsize"] = df["ltd"] * df["lsize"]
    df["liq_sq"] = df["liq"] ** 2
    df["ltd_sq"] = df["ltd"] ** 2
    return df


def surface(x, outcome, params, th, ax, title):
    """Fig 2: boosted-model probability over the liquidity x funding plane, size at median."""
    y = x[outcome].values.astype(int)
    gb = HistGradientBoostingClassifier(random_state=0, early_stopping=False, **params).fit(x[EXTENDED], y)
    lg = _logit().fit(x[BASE], y)
    liq = np.linspace(*x["liq"].quantile([0.01, 0.99]), 200)
    ltd = np.linspace(*x["ltd"].quantile([0.01, 0.99]), 200)
    L, T = np.meshgrid(liq, ltd)
    grid = with_extended(pd.DataFrame({"liq": L.ravel(), "ltd": T.ravel(), "lsize": x["lsize"].median()}))
    pg = gb.predict_proba(grid[EXTENDED])[:, 1].reshape(L.shape)
    pl = lg.predict_proba(grid[BASE])[:, 1].reshape(L.shape)
    im = ax.pcolormesh(L, T, pg, shading="auto", cmap="viridis")
    cs = ax.contour(L, T, pl, levels=6, colors="tab:blue", linestyles="dashed", linewidths=0.8)
    ax.clabel(cs, fontsize=6)
    if outcome == "stress":
        ax.axvline(th["liq_p75"], color="red", ls="--", lw=1)
        ax.axhline(th["ltd_p40"], color="red", ls="--", lw=1)
    ax.set_xlabel("Liquid assets ratio")
    ax.set_ylabel("Loan-to-deposit ratio")
    ax.set_title(title, fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.046)
    # largest step along the liquidity axis of the averaged (over ltd) surface
    prof = pg.mean(axis=0)
    j = int(np.argmax(np.abs(np.diff(prof))))
    return float((liq[j] + liq[j + 1]) / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ffiec", nargs="+", required=True, help="FFIEC CDR bulk zip files")
    ap.add_argument("--failures", required=True, help="FDIC failures CSV")
    ap.add_argument("--date", default="2006-12-31", help="measurement date")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    log("Loading Call Report bulk files")
    raw = load_zips(a.ffiec)
    periods = sorted(raw.index.get_level_values("period").unique())
    log(f"  raw panel: {len(raw):,} bank-quarters, {raw.index.get_level_values('rssd').nunique():,} institutions, "
        f"{periods[0].date()} .. {periods[-1].date()} ({len(periods)} quarters)")
    v = tidy(raw)
    fails = load_failures(a.failures)
    log(f"  FDIC failure records: {len(fails):,}")

    x, th, sample = build_cross_section(v, fails, a.date)
    log(f"  sample: {sample}")
    log(f"  frozen thresholds: { {k: round(float(t), 4) for k, t in th.items()} }")
    for o in OUTCOMES:
        if x[o].sum() < 20:
            sys.exit(f"Only {int(x[o].sum())} events for '{o}'. Check that the files cover the measurement "
                     f"date, the next quarter, and earlier quarters (training window), and that the "
                     f"failures CSV has CERT numbers.")
    report = {"measurement_date": a.date, "sample": sample,
              "thresholds": {k: float(t) for k, t in th.items()}}

    # Table 3: means by failure status
    t3 = x.groupby("failure")[BASE + WIDER].mean().T
    t3.columns = ["Survived", "Failed"]
    t3["Difference"] = t3["Failed"] - t3["Survived"]
    t3.index = [LABELS[i] for i in t3.index]
    t3.to_csv(out / "table3_means.csv")

    # Table 4: univariate discrimination (direction-free)
    t4 = {}
    for c in BASE + WIDER:
        row = {}
        for o in OUTCOMES:
            d = x[[c, o]].dropna()
            auc = roc_auc_score(d[o], d[c])
            row[OUTCOMES[o]] = max(auc, 1 - auc)
        t4[LABELS[c]] = row
    t4 = pd.DataFrame(t4).T.sort_values(OUTCOMES["failure"], ascending=False)
    t4.to_csv(out / "table4_univariate.csv")
    log("Table 4\n" + t4.round(4).to_string())

    # Tables 5-6: model hierarchy
    fig_roc, axes_roc = plt.subplots(1, 2, figsize=(10, 4.5))
    fig_s, axes_s = plt.subplots(1, 2, figsize=(11, 4.5))
    t5_rows, t6_rows = [], []
    for k, (o, oname) in enumerate(OUTCOMES.items()):
        y = x[o].values.astype(int)
        log(f"Nested CV for {oname}: {y.sum()} events ({y.mean():.2%})")
        oof, modal = nested_cv(x[EXTENDED], y, seeds=tuple(range(a.seeds)), log=log)
        p = {m: oof[m].mean(axis=0) for m in MODELS}  # average over seeds
        for m in MODELS:
            met = evaluate(y, p[m])
            seed_aucs = [roc_auc_score(y, s) for s in oof[m]]
            met["AUC min seed"], met["AUC max seed"] = min(seed_aucs), max(seed_aucs)
            t5_rows.append({"Outcome": oname, "Model": m, **met})
            fpr, tpr, _ = roc_curve(y, p[m])
            axes_roc[k].plot(fpr, tpr, label=f"{m} ({met['AUC']:.3f})")
        axes_roc[k].plot([0, 1], [0, 1], "k:", lw=0.8)
        axes_roc[k].set_title(f"{oname} ({y.sum()} events)", fontsize=9)
        axes_roc[k].set_xlabel("False positive rate")
        axes_roc[k].set_ylabel("True positive rate")
        axes_roc[k].legend(fontsize=7, loc="lower right")
        pairs = [(1, 0), (2, 0), (3, 0), (2, 1), (3, 1), (3, 2)]
        for i, j in pairs:
            d, se, z, pv = delong_test(y, p[MODELS[i]], p[MODELS[j]])
            t6_rows.append({"Outcome": oname, "Comparison": f"{MODELS[i]} vs. {MODELS[j]}",
                            "dAUC": d, "SE": se, "Z": z, "p": pv})
        dap, ci = paired_bootstrap_ap(y, p["Gradient boosting"], p["Additive logit"])
        report[f"{o}_AP_GB_minus_additive"] = {"diff": dap, "ci95": [float(ci[0]), float(ci[1])]}
        report[f"{o}_modal_params"] = {mm: {kk: (None if vv is None else vv) for kk, vv in pp.items()}
                                       for mm, pp in modal.items()}
        step = surface(x, o, modal["Gradient boosting"], th, axes_s[k], oname)
        report[f"{o}_largest_liquidity_step"] = step
        log(f"  largest step of boosted surface along liquidity: {step:.4f} (frozen liq gate {th['liq_p75']:.4f})")
        pd.DataFrame({"rssd": x.index, "y": y, **{m: p[m] for m in MODELS}}).to_csv(out / f"oof_{o}.csv", index=False)

    fig_roc.tight_layout(); fig_roc.savefig(out / "fig1_roc.png", dpi=150)
    fig_s.tight_layout(); fig_s.savefig(out / "fig2_surfaces.png", dpi=150)
    t5 = pd.DataFrame(t5_rows); t5.to_csv(out / "table5_hierarchy.csv", index=False)
    t6 = pd.DataFrame(t6_rows); t6.to_csv(out / "table6_delong.csv", index=False)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    log("Table 5\n" + t5[["Outcome", "Model", "AUC", "AUPRC", "Brier", "Calib. slope", "Recall @ 0.05"]].round(4).to_string())
    log("Table 6\n" + t6.round(4).to_string())
    log(f"Done. Outputs in {out}/")


if __name__ == "__main__":
    main()
