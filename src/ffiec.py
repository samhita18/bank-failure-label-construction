"""Load FFIEC CDR bulk Call Report files (tab-delimited zips) into a bank-quarter panel.

Works with both bulk products:
  * "Call Reports -- Single Period"            (one zip per quarter, one .txt per schedule)
  * "Call Reports -- Balance Sheet, Income Statement, Past Due -- Four Periods" (one zip per year)

Rules from the paper (Section 3.1):
  * the first data row of each bulk file holds field descriptions -> dropped
  * RCON is used when available, RCFD otherwise; the two are never added
  * RIAD items are year-to-date -> de-cumulated within institution-year;
    a missing preceding quarter gives a missing quarterly value
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# MDRM item numbers used in the analysis (prefix added below)
ITEMS = {
    "total_assets": "2170",      # RC 12
    "cash_nonint": "0081",       # RC 1.a
    "cash_int": "0071",          # RC 1.b
    "sec_htm": "1754",           # RC 2.a (amortized cost)
    "sec_afs": "1773",           # RC 2.b (fair value)
    "loans": "2122",             # RC 4.b loans & leases net of unearned income
    "deposits": "2200",          # RC 13.a deposits in domestic offices
    "equity": "3210",            # RC 28 total bank equity capital
    "alll": "3123",              # RC 4.c allowance for loan and lease losses
    "tier1_lev": "7204",         # RC-R tier 1 leverage ratio (%)
    "tier1_rb": "7206",          # RC-R tier 1 risk-based ratio (%)
    "brokered": "2365",          # RC-E memo: total brokered deposits
}
RIAD_ITEMS = {"net_income_ytd": "RIAD4340"}
POR_CERT_COLS = ["FDIC Certificate Number", "FDIC CERTIFICATE NUMBER", "Financial Institution FDIC Certificate Number"]

WANTED = {f"{p}{code}" for code in ITEMS.values() for p in ("RCON", "RCFD")} | set(RIAD_ITEMS.values())


def _period_from_name(name: str):
    m = re.search(r"(\d{2})(\d{2})(\d{4})", Path(name).name)  # MMDDYYYY
    if not m:
        return None
    mm, dd, yyyy = m.groups()
    return pd.Timestamp(int(yyyy), int(mm), int(dd))


def _read_txt(raw: bytes) -> pd.DataFrame:
    header = raw.split(b"\n", 1)[0].decode("latin-1").rstrip("\r").split("\t")
    clean = [c.strip().strip('"') for c in header]
    wanted = WANTED | set(POR_CERT_COLS) | {"IDRSSD"}
    use = [i for i, c in enumerate(clean)
           if c in wanted or c.upper() == "IDRSSD" or re.search(r"reporting period|report date|period end", c, re.I)]
    if not any(clean[i].upper() == "IDRSSD" for i in use) or len(use) < 2:
        return pd.DataFrame()
    df = pd.read_csv(io.BytesIO(raw), sep="\t", dtype=str, quoting=3, usecols=use,
                     encoding="latin-1", low_memory=False)
    df.columns = [c.strip().strip('"') for c in df.columns]
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    rssd_col = next((c for c in df.columns if c.upper() == "IDRSSD"), None)
    if rssd_col is None:
        return pd.DataFrame()
    df = df.rename(columns={rssd_col: "IDRSSD"})
    df["IDRSSD"] = df["IDRSSD"].str.strip().str.strip('"')
    df = df[df["IDRSSD"].str.fullmatch(r"\d+", na=False)]  # drops the description row
    return df


def _find_period_col(cols):
    for c in cols:
        if re.search(r"reporting period|report date|period end", c, re.I):
            return c
    return None


def load_zips(paths) -> pd.DataFrame:
    """Return a long panel indexed by (rssd, period) with raw RCON/RCFD/RIAD columns and cert."""
    frames = []
    for zp in paths:
        with zipfile.ZipFile(zp) as z:
            for name in z.namelist():
                if not name.lower().endswith(".txt") or "readme" in name.lower():
                    continue
                df = _read_txt(z.read(name))
                if df.empty:
                    continue
                pcol = _find_period_col(df.columns)
                if pcol is not None:
                    df["period"] = pd.to_datetime(df[pcol].str.strip().str.strip('"'), errors="coerce")
                else:
                    per = _period_from_name(name)
                    if per is None:
                        raise ValueError(f"Cannot infer reporting period for {zp}:{name}")
                    df["period"] = per
                keep = [c for c in df.columns if c in WANTED]
                cert = next((c for c in df.columns if c in POR_CERT_COLS), None)
                if cert:
                    df["cert"] = df[cert]
                    keep.append("cert")
                if not keep:
                    continue
                sub = df[["IDRSSD", "period"] + keep].copy()
                frames.append(sub)
    if not frames:
        raise ValueError("No usable Call Report files found in the zips given.")
    long = pd.concat(frames, ignore_index=True)
    long = long.rename(columns={"IDRSSD": "rssd"})
    long["rssd"] = long["rssd"].astype(np.int64)
    value_cols = [c for c in long.columns if c not in ("rssd", "period")]
    for c in value_cols:
        long[c] = pd.to_numeric(long[c].astype(str).str.strip().str.strip('"'), errors="coerce")
    # the same item can appear in several schedule files / products: take the first non-missing
    panel = long.groupby(["rssd", "period"], sort=True)[value_cols].first()
    return panel


def tidy(panel: pd.DataFrame) -> pd.DataFrame:
    """Apply RCON-else-RCFD, de-cumulate RIAD, and return named variables."""
    out = pd.DataFrame(index=panel.index)
    for name, code in ITEMS.items():
        rcon, rcfd = f"RCON{code}", f"RCFD{code}"
        a = panel[rcon] if rcon in panel else pd.Series(np.nan, index=panel.index)
        b = panel[rcfd] if rcfd in panel else pd.Series(np.nan, index=panel.index)
        out[name] = a.where(a.notna(), b)
    out["cert"] = panel["cert"] if "cert" in panel else np.nan

    # RIAD: year-to-date -> quarterly
    ytd = panel["RIAD4340"] if "RIAD4340" in panel else pd.Series(np.nan, index=panel.index)
    df = ytd.rename("ytd").reset_index()
    df["year"] = df["period"].dt.year
    df["q"] = df["period"].dt.quarter
    df = df.sort_values(["rssd", "period"])
    prev_ytd = df.groupby(["rssd", "year"])["ytd"].shift(1)
    prev_q = df.groupby(["rssd", "year"])["q"].shift(1)
    q_ni = np.where(df["q"] == 1, df["ytd"],
                    np.where(prev_q == df["q"] - 1, df["ytd"] - prev_ytd, np.nan))
    out["net_income_q"] = pd.Series(q_ni, index=pd.MultiIndex.from_frame(df[["rssd", "period"]])).reindex(out.index)
    return out
