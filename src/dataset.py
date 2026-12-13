"""Build the institution-level cross-section of Section 3.3: features at the measurement
date, the constructed stress indicator at t+1, and FDIC failure 2008-2010."""
from __future__ import annotations

import numpy as np
import pandas as pd

BASE = ["liq", "ltd", "lsize"]
EXTENDED = BASE + ["liq_x_ltd", "ltd_x_lsize", "liq_sq", "ltd_sq"]
WIDER = ["equity_ratio", "tier1_lev", "tier1_rb", "alll_loans", "roa", "brokered_dep"]


def ratios(v: pd.DataFrame) -> pd.DataFrame:
    r = pd.DataFrame(index=v.index)
    ta = v["total_assets"].where(v["total_assets"] > 0)
    dep = v["deposits"].where(v["deposits"] > 0)
    liquid = v[["cash_nonint", "cash_int", "sec_htm", "sec_afs"]].fillna(0).sum(axis=1)
    r["liq"] = liquid / ta
    r["ltd"] = v["loans"] / dep
    r["lsize"] = np.log(ta)
    r["log_dep"] = np.log(dep)          # deposit base (level gate of the deposit condition)
    r["equity_ratio"] = v["equity"] / ta
    r["tier1_lev"] = v["tier1_lev"]      # bulk files report these as decimal fractions
    r["tier1_rb"] = v["tier1_rb"]
    r["alll_loans"] = v["alll"] / v["loans"].where(v["loans"] > 0)
    # trailing four-quarter net income / total assets (requires 4 consecutive quarters)
    ni = v["net_income_q"].reset_index().sort_values(["rssd", "period"])
    ni["qi"] = ni["period"].dt.year * 4 + ni["period"].dt.quarter
    g = ni.groupby("rssd")
    consecutive = (ni["qi"] - g["qi"].shift(3)) == 3
    ttm = g["net_income_q"].rolling(4, min_periods=4).sum().reset_index(level=0, drop=True)
    ni["ttm"] = ttm.where(consecutive)
    r["roa"] = ni.set_index(["rssd", "period"])["ttm"].reindex(r.index) / ta
    r["brokered_dep"] = v["brokered"] / dep
    r["cert"] = v["cert"]
    return r.replace([np.inf, -np.inf], np.nan)


def add_changes(r: pd.DataFrame) -> pd.DataFrame:
    """Change from t to t+1 for each bank, only when t+1 is the next calendar quarter."""
    d = r[["liq", "ltd", "log_dep"]].reset_index().sort_values(["rssd", "period"])
    d["qi"] = d["period"].dt.year * 4 + d["period"].dt.quarter
    nxt = d.groupby("rssd").shift(-1)
    ok = (nxt["qi"] - d["qi"]) == 1
    d["d_liq"] = (nxt["liq"] - d["liq"]).where(ok)
    d["d_ltd"] = (nxt["ltd"] - d["ltd"]).where(ok)
    d["dep_growth"] = (nxt["log_dep"] - d["log_dep"]).where(ok)
    d["next_period"] = d["period"] + pd.offsets.QuarterEnd(1)
    return d.set_index(["rssd", "period"])[["d_liq", "d_ltd", "dep_growth"]]


def stress_thresholds(r: pd.DataFrame, ch: pd.DataFrame, measure_date: pd.Timestamp) -> dict:
    """Frozen thresholds from the training window: all bank-quarter transitions t -> t+1
    with t+1 <= measurement date (no information from after the measurement date)."""
    periods = ch.index.get_level_values("period")
    train = ch[(periods + pd.offsets.QuarterEnd(1)) <= measure_date]
    lev = r[r.index.get_level_values("period") <= measure_date]
    return {
        "d_liq_p10": train["d_liq"].quantile(0.10),
        "liq_p75": lev["liq"].quantile(0.75),
        "d_ltd_p90": train["d_ltd"].quantile(0.90),
        "ltd_p40": lev["ltd"].quantile(0.40),
        "dep_growth_p10": train["dep_growth"].quantile(0.10),
        "log_dep_p75": lev["log_dep"].quantile(0.75),
    }


def constructed_label(x: pd.DataFrame, th: dict) -> pd.Series:
    c1 = (x["d_liq"] < th["d_liq_p10"]) & (x["liq"] < th["liq_p75"])
    c2 = (x["d_ltd"] > th["d_ltd_p90"]) & (x["ltd"] > th["ltd_p40"])
    c3 = (x["dep_growth"] < th["dep_growth_p10"]) & (x["log_dep"] < th["log_dep_p75"])
    lab = (c1.astype(int) + c2.astype(int) + c3.astype(int)) >= 2
    computable = x[["d_liq", "d_ltd", "dep_growth"]].notna().all(axis=1)
    return lab.astype(float).where(computable)


def load_failures(path: str) -> pd.DataFrame:
    """FDIC BankFind failures export, or the FDIC Failed Bank List CSV."""
    f = pd.read_csv(path, encoding="latin-1", low_memory=False)
    cols = {c.strip().upper(): c for c in f.columns}
    cert = next(cols[k] for k in cols if k in ("CERT", "CERT NUMBER", "FDIC CERTIFICATE NUMBER") or k.startswith("CERT"))
    date = next(cols[k] for k in cols if "FAILDATE" in k or "CLOSING" in k or k == "FAIL DATE")
    out = pd.DataFrame({"cert": pd.to_numeric(f[cert], errors="coerce"),
                        "fail_date": pd.to_datetime(f[date], errors="coerce")})
    rt = next((cols[k] for k in cols if k in ("RESTYPE", "RESOLUTION TYPE")), None)
    if rt is not None:  # keep failures only; drop open-bank assistance
        out["restype"] = f[rt].astype(str).str.upper().str.strip()
        out = out[out["restype"].str.startswith("FAIL")]
    return out.dropna(subset=["cert", "fail_date"])


def winsorise(s: pd.Series, lo=0.01, hi=0.99) -> pd.Series:
    a, b = s.quantile([lo, hi])
    return s.clip(a, b)


def build_cross_section(v: pd.DataFrame, failures: pd.DataFrame, measure_date: str,
                        fail_start="2008-01-01", fail_end="2010-12-31"):
    md = pd.Timestamp(measure_date)
    r = ratios(v)
    ch = add_changes(r)
    th = stress_thresholds(r, ch, md)

    x = r.xs(md, level="period").join(ch.xs(md, level="period"))
    n_filing = len(x)
    x["stress"] = constructed_label(x, th)
    x = x[x["stress"].notna() & x[BASE].notna().all(axis=1)]
    n_computable = len(x)

    first_fail = failures.groupby("cert")["fail_date"].min()
    x["fail_date"] = x["cert"].map(first_fail)
    resolved_before = (x["fail_date"] < pd.Timestamp(fail_start))
    x = x[~resolved_before.fillna(False)]
    x["failure"] = x["fail_date"].between(pd.Timestamp(fail_start), pd.Timestamp(fail_end)).astype(float)

    for c in BASE + WIDER:
        x[c] = winsorise(x[c])
    x["liq_x_ltd"] = x["liq"] * x["ltd"]
    x["ltd_x_lsize"] = x["ltd"] * x["lsize"]
    x["liq_sq"] = x["liq"] ** 2
    x["ltd_sq"] = x["ltd"] ** 2

    sample = {"filing": n_filing, "stress_computable": n_computable,
              "resolved_before_start": int(resolved_before.fillna(False).sum()),
              "analysis": len(x), "stress_events": int(x["stress"].sum()),
              "failures": int(x["failure"].sum())}
    return x, th, sample
