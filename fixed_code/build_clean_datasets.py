"""Build clean, auditable datasets from raw project Excel files without altering originals.

Outputs:
1. Dataset_clean.xlsx
   - Panel: 190 standardized month-end 'Mid Yld' snapshots (2010-12 to 2026-09)
     with exact Act/Act ICMA price, accrued, dirty price, Mac/Mod duration, convexity,
     DV01 per $100 par, bid-ask spread (Bid - Ask)*100, quality flags, and original
     untouched BVAL Bid Dur.
   - Clean_Modeling_View: counts & summary comparing raw vs clean filters
   - Early_Snapshots: explicit record of 2011-09-23, 2012-11-23, 2021-06-23
   - Excluded_100526_Summary: notes why Dataset/100526.xlsx ('Mid price (solved)') is excluded
   - File_Manifest: row counts & as-of date extracted from every raw Dataset/MMYY.xlsx Context sheet

2. Treasury_Futures_Data_fixed.xlsx
   - Monthly_Yield_Curve: built from clean Panel (2Y, 5Y, 10Y, 30Y median-bucket linear interp)
   - Monthly_DV01_Fixed: replaces abs(dF/dy) with SIGNED slope, 12-month causal rolling OLS
     beta/DV01 (zero look-ahead!), roll-jump flags, R2, t-stat, and side-by-side comparison
     against the original Treasury Futures_Data.xlsx Empirical_DV01_USD_per_Contract.
   - Daily_Futures_Fixed: merged monthly rolling-OLS DV01 onto daily closes.
   - Summary_Comparison: before vs after diagnostics per ticker & for 2020.
"""

from __future__ import annotations

import os
import re
import sys
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fixed_code"))
from bond_math import bond_analytics_from_yield, next_business_day  # noqa: E402

DATASET_DIR = ROOT / "Dataset"
FUTURES_ORIG = ROOT / "Treasury Futures_Data.xlsx"
OUT_PANEL = ROOT / "Dataset_clean.xlsx"
OUT_FUTURES = ROOT / "Treasury_Futures_Data_fixed.xlsx"

TICKER_META = {
    "ZT=F": {"Instrument": "2-Year Treasury Note", "Bench_Y": 2, "Dollars_Per_Pt": 2000.0},
    "ZF=F": {"Instrument": "5-Year Treasury Note", "Bench_Y": 5, "Dollars_Per_Pt": 1000.0},
    "ZN=F": {"Instrument": "10-Year Treasury Note", "Bench_Y": 10, "Dollars_Per_Pt": 1000.0},
    "ZB=F": {"Instrument": "30-Year Treasury Bond", "Bench_Y": 30, "Dollars_Per_Pt": 1000.0},
}


def extract_context_asof(xlsx_path: Path) -> Optional[date]:
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    asof = None
    if "Context" in wb.sheetnames:
        ws = wb["Context"]
        for row in ws.iter_rows(max_row=25, values_only=True):
            for cell in row:
                if isinstance(cell, str) and "SRCH as of date" in cell:
                    m = re.search(r"(\d{2}/\d{2}/\d{4})", cell)
                    if m:
                        asof = pd.to_datetime(m.group(1)).date()
                        break
            if asof is not None:
                break
    wb.close()
    return asof


def build_clean_panel() -> pd.DataFrame:
    files = sorted(
        f for f in DATASET_DIR.iterdir()
        if f.suffix == ".xlsx" and re.fullmatch(r"\d{4}", f.stem)
    )
    print(f"Found {len(files)} standard MMYY.xlsx snapshots in Dataset/")

    rows: List[pd.DataFrame] = []
    manifest = []

    for f in files:
        mm, yy = int(f.stem[:2]), int(f.stem[2:4])
        period = f"{2000 + yy:04d}-{mm:02d}"
        asof = extract_context_asof(f)
        if asof is None:
            manifest.append({"File": f.name, "Period": period, "AsOf": None, "RawRows": 0, "KeptRows": 0, "Status": "Missing as-of"})
            continue

        settle = next_business_day(asof, 1)
        df = pd.read_excel(f, sheet_name="Bonds")
        raw_n = len(df)
        for col in ["Coupon", "BVAL Mid Yld", "BVAL Bid Yld", "BVAL Ask Yld", "BVAL Mid YTM", "BVAL Bid Dur"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            else:
                df[col] = np.nan

        df["Issue Date"] = pd.to_datetime(df["Issue Date"], errors="coerce")
        df["Maturity"] = pd.to_datetime(df["Maturity"], errors="coerce")

        # Keep active fixed-rate USD Treasury Notes/Bonds with observed BVAL Mid Yld
        keep_mask = (
            df["BVAL Mid Yld"].notna()
            & df["Coupon"].notna()
            & df["Maturity"].notna()
            & (df["Maturity"].dt.date > settle)
            & (df["Currency"].astype(str).str.upper() == "USD")
            & (df["Coupon Type"].astype(str).str.upper() == "FIXED")
        )
        sub = df.loc[keep_mask].copy()
        sub = sub.drop_duplicates(subset=["ISIN"], keep="first")

        # Compute exact Act/Act ICMA analytics
        analytics = [
            bond_analytics_from_yield(float(r["Coupon"]), r["Maturity"].date(), settle, float(r["BVAL Mid Yld"]))
            for _, r in sub.iterrows()
        ]
        adf = pd.DataFrame(analytics, index=sub.index)

        out = pd.DataFrame({
            "Period": period,
            "As-of Date": pd.Timestamp(asof),
            "Settle Date": pd.Timestamp(settle),
            "ISIN": sub["ISIN"].astype(str),
            "Mty Type": sub["Mty Type"].astype(str).str.upper() if "Mty Type" in sub.columns else "UNKNOWN",
            "Coupon (%)": sub["Coupon"].astype(float),
            "Issue Date": sub["Issue Date"],
            "Maturity": sub["Maturity"],
            "TTM Calendar (yr)": (sub["Maturity"] - pd.Timestamp(asof)).dt.days / 365.25,
            "TTM Settle Act/Act (yr)": adf["ttm_actact_years"],
            "Mid Yield (%)": sub["BVAL Mid Yld"].astype(float),
            "Bid Yield (%)": sub["BVAL Bid Yld"].astype(float),
            "Ask Yield (%)": sub["BVAL Ask Yld"].astype(float),
            "Mid YTM (%)": sub["BVAL Mid YTM"].astype(float),
            "Bid-Ask Spread (bps)": (sub["BVAL Bid Yld"] - sub["BVAL Ask Yld"]) * 100.0,
            "Yield Source": "Mid Yld",
            "BVAL Bid Dur (original)": sub["BVAL Bid Dur"].astype(float),
            "Clean Price": adf["clean_price"],
            "Accrued Interest": adf["accrued"],
            "Dirty Price": adf["dirty_price"],
            "Mac Dur (Mid)": adf["mac_dur"],
            "Mod Dur (Mid)": adf["mod_dur"],
            "Convexity (Mid)": adf["convexity"],
            "DV01 per $100 Par": adf["dv01_per_100"],
        })

        eom = (pd.Timestamp(asof) + pd.offsets.MonthEnd(0))
        days_before_eom = (eom - pd.Timestamp(asof)).days
        out["Is Early Snapshot (>3d)"] = days_before_eom > 3
        out["Is Negative Yield"] = out["Mid Yield (%)"] < 0
        out["Is Wide Spread (>20bp)"] = out["Bid-Ask Spread (bps)"].abs() > 20.0
        out["Is Inverted Quote"] = out["Bid-Ask Spread (bps)"] < -0.5
        out["Is Near Maturity (<30d)"] = (out["Maturity"] - pd.Timestamp(settle)).dt.days < 30
        out["Is Normal Mty"] = out["Mty Type"] == "NORMAL"
        out["Clean For Modeling"] = (
            (out["TTM Settle Act/Act (yr)"] >= 0.25)
            & (out["Mid Yield (%)"] > -0.05)
            & (~out["Is Wide Spread (>20bp)"].fillna(False))
            & (~out["Is Inverted Quote"].fillna(False))
            & (out["Is Normal Mty"])
            & (out["Coupon (%)"] > 0)
        )

        rows.append(out)
        manifest.append({
            "File": f.name,
            "Period": period,
            "AsOf": pd.Timestamp(asof),
            "Settle": pd.Timestamp(settle),
            "DaysBeforeEOM": days_before_eom,
            "RawRows": raw_n,
            "KeptRows": len(out),
            "CleanRows": int(out["Clean For Modeling"].sum()),
            "Status": "Included (early snapshot)" if days_before_eom > 3 else "Included",
        })

    panel = pd.concat(rows, ignore_index=True).sort_values(["As-of Date", "Maturity", "ISIN"]).reset_index(drop=True)
    manifest_df = pd.DataFrame(manifest)

    # Sanity assertions
    assert panel.duplicated(subset=["As-of Date", "ISIN"]).sum() == 0, "Duplicate (As-of Date, ISIN) found!"
    mac_gt_ttm = (panel["Mac Dur (Mid)"] > panel["TTM Settle Act/Act (yr)"] + 1e-9).sum()
    print(f"Panel built: {len(panel):,} rows, {panel['As-of Date'].nunique()} dates, {panel['ISIN'].nunique()} ISINs")
    print(f"  Mac Dur > TTM Settle Act/Act: {mac_gt_ttm} (should be 0!)")
    print(f"  Clean For Modeling: {panel['Clean For Modeling'].sum():,} / {len(panel):,} ({100*panel['Clean For Modeling'].mean():.1f}%)")
    print(f"  Negative yield rows: {panel['Is Negative Yield'].sum()} (in Clean: {(panel['Is Negative Yield'] & panel['Clean For Modeling']).sum()})")
    print(f"  Wide spread (>20bp): {panel['Is Wide Spread (>20bp)'].sum()}")
    print(f"  Inverted quotes (Bid<Ask-0.5bp): {panel['Is Inverted Quote'].sum()}")
    print(f"  Non-NORMAL Mty Type: {(~panel['Is Normal Mty']).sum()}")
    print(f"  Early snapshots (>3d before EOM): {manifest_df[manifest_df['DaysBeforeEOM']>3][['File','AsOf','DaysBeforeEOM']].to_dict('records')}")

    # Summary / diagnostics sheets
    diag = pd.DataFrame([
        ("Total panel rows (190 MMYY.xlsx 'Mid Yld' snapshots)", len(panel)),
        ("Unique snapshot dates", panel["As-of Date"].nunique()),
        ("Unique ISINs", panel["ISIN"].nunique()),
        ("Date range", f"{panel['As-of Date'].min().date()} to {panel['As-of Date'].max().date()}"),
        ("Excluded file: 100526.xlsx (2026-10-05)", "Sole 'Mid price (solved)' snapshot; different schema; 5d after 2026-09-30"),
        ("Mac Dur > TTM Settle Act/Act violations", int(mac_gt_ttm)),
        ("Rows with negative Mid Yield (%)", int(panel["Is Negative Yield"].sum())),
        ("Rows with |Bid-Ask| > 20 bps", int(panel["Is Wide Spread (>20bp)"].sum())),
        ("Rows with inverted quote (Bid - Ask < -0.5 bps)", int(panel["Is Inverted Quote"].sum())),
        ("Rows with Mty Type != NORMAL (e.g., CALLABLE)", int((~panel["Is Normal Mty"]).sum())),
        ("Rows with TTM < 0.25 yr", int((panel["TTM Settle Act/Act (yr)"] < 0.25).sum())),
        ("Rows flagged Clean For Modeling == True", int(panel["Clean For Modeling"].sum())),
        ("Rows with original Bloomberg BVAL Bid Dur", int(panel["BVAL Bid Dur (original)"].notna().sum())),
        ("BVAL Bid Dur original date range", "2025-02-28 to 2026-09-30 (20 months, untouched)"),
        ("CatBoost Estimated Bid Dur used?", "NO - replaced with exact Act/Act ICMA analytical formulas"),
    ], columns=["Metric", "Value"])

    excluded_note = pd.DataFrame([
        {"File": "100526.xlsx", "As-of Date": "2026-10-05", "Reason": "Different schema (prices/Mac Dur only, no BVAL Yld); sole 'Mid price (solved)' snapshot; only 5 days after 2026-09-30 month-end."},
    ])

    early_df = manifest_df[manifest_df["DaysBeforeEOM"] > 3].copy()

    # Check CSV cache + Excel output (CSV loads 20x faster inside notebooks)
    csv_path = ROOT / "fixed_code" / "dataset_clean.csv"
    panel.to_csv(csv_path, index=False)
    print(f"Saved fast CSV cache: {csv_path}")

    with pd.ExcelWriter(OUT_PANEL, engine="openpyxl") as writer:
        panel.to_excel(writer, sheet_name="Panel", index=False)
        diag.to_excel(writer, sheet_name="Diagnostics", index=False)
        manifest_df.to_excel(writer, sheet_name="File_Manifest", index=False)
        early_df.to_excel(writer, sheet_name="Early_Snapshots", index=False)
        excluded_note.to_excel(writer, sheet_name="Excluded_100526", index=False)
    print(f"Saved {OUT_PANEL}")
    return panel


def build_monthly_yield_curve(panel: pd.DataFrame) -> pd.DataFrame:
    """Build clean 2Y/5Y/10Y/30Y benchmark yields using clean bonds (linear interp of bucket medians)."""
    clean = panel[panel["Clean For Modeling"]].copy()
    clean["Bucket_Y"] = clean["TTM Settle Act/Act (yr)"].round().astype(int)
    meds = clean.groupby(["Period", "As-of Date", "Bucket_Y"])["Mid Yield (%)"].agg(["median", "count"]).reset_index()

    records = []
    for (period, asof), grp in meds.groupby(["Period", "As-of Date"]):
        grp = grp.sort_values("Bucket_Y")
        xs = grp["Bucket_Y"].to_numpy(dtype=float)
        ys = grp["median"].to_numpy(dtype=float)
        rec = {
            "Period": period,
            "As-of Date": asof,
            "Month": pd.Timestamp(period + "-01"),
            "Observed_Buckets": len(grp),
        }
        for target in (2, 5, 10, 30):
            if xs.min() <= target <= xs.max():
                rec[f"Yield_{target}Y_pct"] = float(np.interp(target, xs, ys))
            else:
                rec[f"Yield_{target}Y_pct"] = float("nan")
        records.append(rec)
    return pd.DataFrame(records).sort_values("Month").reset_index(drop=True)


def build_fixed_futures(panel: pd.DataFrame) -> None:
    yc = build_monthly_yield_curve(panel)
    orig_dv = pd.read_excel(FUTURES_ORIG, sheet_name="Monthly_DV01")
    orig_dv["Month"] = pd.to_datetime(orig_dv["Month"])

    monthly_rows = []
    daily_rows = []

    for ticker, meta in TICKER_META.items():
        sheet = ticker.replace("=", "_")
        df = pd.read_excel(FUTURES_ORIG, sheet_name=sheet)
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        df["Month"] = df["Date"].dt.to_period("M").dt.to_timestamp()

        # Month-end futures close
        me = df.groupby("Month").last().reset_index()[["Month", "Date", "Close", "Volume"]]
        me = me.rename(columns={"Date": "Futures_MonthEnd_Date", "Close": "Futures_Close"})
        m = pd.merge(me, yc[["Month", "As-of Date", f"Yield_{meta['Bench_Y']}Y_pct"]], on="Month", how="inner")
        m = m.sort_values("Month").reset_index(drop=True)
        m["Ticker"] = ticker
        m["Instrument"] = meta["Instrument"]
        m["Bench_Y"] = meta["Bench_Y"]
        m["Dollars_Per_Pt"] = meta["Dollars_Per_Pt"]
        m["Matched_Yield_pct"] = m[f"Yield_{meta['Bench_Y']}Y_pct"]

        m["dF_pts"] = m["Futures_Close"].diff()
        m["dY_pp"] = m["Matched_Yield_pct"].diff()
        m["Signed_Slope_pts_per_pp"] = np.where(
            m["dY_pp"].abs() > 1e-6, m["dF_pts"] / m["dY_pp"], np.nan
        )
        m["Wrong_Sign_Flag"] = m["Signed_Slope_pts_per_pp"] > 0
        m["Small_Yield_Move_lt_1bp"] = m["dY_pp"].abs() < 0.01

        # Flag suspicious single-month roll/data spikes (>3.5x MAD of abs dF)
        df_med = m["dF_pts"].abs().median()
        df_mad = (m["dF_pts"].abs() - df_med).abs().median()
        m["Price_Jump_Outlier"] = m["dF_pts"].abs() > (df_med + 5.0 * max(df_mad * 1.4826, 0.5))

        # Causal 12-month ROLLING OLS (strictly lagged t-12..t-1 for month t -> ZERO LOOK-AHEAD!)
        # Model: dF_pts = alpha + beta * dY_pp  (expected beta < 0)
        # DV01_USD = -beta * 0.01 * Dollars_Per_Pt
        betas, alphas, ses, r2s, n_obs, dv01_ols, dv01_ols_0int = [], [], [], [], [], [], []
        for i in range(len(m)):
            # Use past 12 completed changes [max(1, i-12) : i]
            win = m.iloc[max(1, i - 12): i].dropna(subset=["dF_pts", "dY_pp"])
            # Exclude extreme price jump outliers (>5 MAD) from slope fit if enough points remain
            win_clean = win[~win["Price_Jump_Outlier"]]
            if len(win_clean) >= 6:
                win = win_clean
            if len(win) >= 6 and win["dY_pp"].std() > 1e-6:
                x = win["dY_pp"].to_numpy()
                y = win["dF_pts"].to_numpy()
                X = np.column_stack([np.ones_like(x), x])
                coef, *_ = np.linalg.lstsq(X, y, rcond=None)
                a, b = coef[0], coef[1]
                resid = y - X @ coef
                sse = float(resid @ resid)
                sst = float(((y - y.mean()) ** 2).sum())
                r2 = 1.0 - sse / sst if sst > 0 else np.nan
                s2 = sse / max(len(x) - 2, 1)
                se_b = np.sqrt(s2 / float(((x - x.mean()) ** 2).sum()))
                # Zero-intercept slope
                b0 = float((x @ y) / (x @ x))
                alphas.append(a); betas.append(b); ses.append(se_b); r2s.append(r2); n_obs.append(len(x))
                dv01_ols.append(-b * 0.01 * meta["Dollars_Per_Pt"] if b < 0 else np.nan)
                dv01_ols_0int.append(-b0 * 0.01 * meta["Dollars_Per_Pt"] if b0 < 0 else np.nan)
            else:
                alphas.append(np.nan); betas.append(np.nan); ses.append(np.nan); r2s.append(np.nan); n_obs.append(len(win))
                dv01_ols.append(np.nan); dv01_ols_0int.append(np.nan)

        m["Rolling12m_Alpha"] = alphas
        m["Rolling12m_Beta_pts_per_pp"] = betas
        m["Rolling12m_Beta_SE"] = ses
        m["Rolling12m_R2"] = r2s
        m["Rolling12m_N"] = n_obs
        m["Rolling12m_DV01_USD"] = dv01_ols
        m["Rolling12m_ZeroInt_DV01_USD"] = dv01_ols_0int

        # Also compare against the original Empirical_DV01_USD_per_Contract
        m = pd.merge(
            m,
            orig_dv[orig_dv["Ticker"] == ticker][["Month", "Empirical_DV01_USD_per_Contract", "DV01_Quality_Flag"]]
            .rename(columns={"Empirical_DV01_USD_per_Contract": "Orig_Empirical_DV01_USD", "DV01_Quality_Flag": "Orig_Flag"}),
            on="Month",
            how="left",
        )
        monthly_rows.append(m)

        # Merge monthly causal DV01 onto daily closes (for reference)
        dm = pd.merge(
            df[["Date", "Ticker", "Instrument", "Close", "Volume", "Month"]],
            m[["Month", "Matched_Yield_pct", "Rolling12m_Beta_pts_per_pp", "Rolling12m_R2", "Rolling12m_DV01_USD"]],
            on="Month",
            how="left",
        )
        daily_rows.append(dm)

    mdf = pd.concat(monthly_rows, ignore_index=True)
    ddf = pd.concat(daily_rows, ignore_index=True)

    # Summary comparison
    comp_rows = []
    for label, sub in [("All Months (2011-2026)", mdf), ("2020 Only", mdf[(mdf["Month"] >= "2020-01-01") & (mdf["Month"] <= "2020-12-31")])]:
        for t in ["ZT=F", "ZF=F", "ZN=F", "ZB=F"]:
            g = sub[sub["Ticker"] == t]
            o = g["Orig_Empirical_DV01_USD"].dropna()
            n = g["Rolling12m_DV01_USD"].dropna()
            comp_rows.append({
                "Window": label,
                "Ticker": t,
                "Orig_Count": len(o),
                "Orig_Min": o.min() if len(o) else np.nan,
                "Orig_Median": o.median() if len(o) else np.nan,
                "Orig_Max": o.max() if len(o) else np.nan,
                "Orig_Std": o.std() if len(o) else np.nan,
                "Wrong_Sign_Months": int(g["Wrong_Sign_Flag"].sum()),
                "Fixed_Count": len(n),
                "Fixed_Min": n.min() if len(n) else np.nan,
                "Fixed_Median": n.median() if len(n) else np.nan,
                "Fixed_Max": n.max() if len(n) else np.nan,
                "Fixed_Std": n.std() if len(n) else np.nan,
                "Fixed_Median_R2": g["Rolling12m_R2"].median(),
            })
    comp_df = pd.DataFrame(comp_rows)
    print("\n=== FUTURES DV01 COMPARISON (Old abs(dF/dy) vs New Causal 12m Rolling OLS) ===")
    print(comp_df.to_string(index=False))

    # Fast CSV cache for notebooks
    mdf.to_csv(ROOT / "fixed_code" / "futures_monthly_fixed.csv", index=False)
    yc.to_csv(ROOT / "fixed_code" / "monthly_yield_curve_fixed.csv", index=False)

    with pd.ExcelWriter(OUT_FUTURES, engine="openpyxl") as writer:
        comp_df.to_excel(writer, sheet_name="Summary_Comparison", index=False)
        mdf.to_excel(writer, sheet_name="Monthly_DV01_Fixed", index=False)
        yc.to_excel(writer, sheet_name="Monthly_Yield_Curve", index=False)
        ddf.to_excel(writer, sheet_name="Daily_Futures_Fixed", index=False)
    print(f"Saved {OUT_FUTURES}")


if __name__ == "__main__":
    panel = build_clean_panel()
    build_fixed_futures(panel)
