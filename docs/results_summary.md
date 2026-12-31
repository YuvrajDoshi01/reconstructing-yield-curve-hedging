# Project Fix & Verification Summary

All original files were **preserved untouched**. Every fix was written to clean `*_fixed.*` copies (plus reusable modules in `fixed_code/`), executed end-to-end with `ipykernel`/`jupyter_client`, and verified with **0 errors**.

---

## Deliverables Created

| File | Purpose | Execution Status |
|---|---|---|
| `Dataset_clean.xlsx` (+ `fixed_code/dataset_clean.csv`) | 190 standardized `"Mid Yld"` snapshots (`2010-12`–`2026-09`) with exact Act/Act ICMA prices, accrued, dirty price, Mac/Mod duration, convexity, DV01, `(Bid−Ask)*100` spreads, quality flags, untouched `BVAL Bid Dur (original)`, and manifest/anomaly sheets | Built cleanly (`58,284` rows, `55,652` clean) |
| `Treasury_Futures_Data_fixed.xlsx` | Causal 12-month rolling OLS futures DV01 (zero look-ahead, signed beta, roll-outlier filter) + side-by-side comparison vs old `abs(ΔF/Δy)` | Built cleanly (`756` monthly rows) |
| `Data_Exploration_fixed.ipynb` | Fixes `today()`, `NaN` bisection bug, Act/Act duration derivative, EOM drift, bid-ask spread sign, STRIP mixing; 5 automated unit tests | **PASS** (3 cells, 4.4s) |
| `Optimization_fixed.ipynb` | Removes +101-day `Mod_Dur_Mid` copy-paste shift, fixes NS (`lambda*=2.56`), adds regularized NSS, fixes Phase 4 BFGS (`success=True`), standardizes PCA, masks `Dur > TTM`, adds 5-fold CV | **PASS** (4 cells, 8.2s) |
| `Data_Exploration_and_Optimization_fixed.ipynb` | Removes 88% CatBoost durations, uses chronological `2010–2021` → `2022–2026` split, full-rank splines, cluster-robust SEs, and month-by-month curves | **PASS** (6 cells, 11.4s) |
| `Yield_Coupon_Duration_PCA_Huber_fixed.ipynb` | Uses clean `2026-09-30` `"Mid Yld"` snapshot, separates Mode A vs Mode B, adds fair in-plane-rotated PCA comparator, plane-offset test, 5-split `N_STARTS=16`, planarity stats, shared colorbars, JSON provenance | **PASS** (5 cells, 24.0s) |
| `Modeling_fixed.ipynb` | Fixes Cell 38 `KeyError`, true `0.50Y` Relaxed table (Slide 10!), replaces `≡ 0` tautology with dirty-price DV01 hedge ratios, non-parallel shocks + convexity, and realized next-month P&L | **PASS** (3 cells, 51.2s) |
| `Futures_DV01_and_Hedging_Backtest_fixed.ipynb` | Rebuilds the missing Slides 15–18 backtest cleanly with zero look-ahead, comparing Old `abs(ΔF/Δy)` vs Fixed Causal 12m Rolling-OLS DV01 | **PASS** (4 cells, 42.9s) |
| `fixed_code/bond_math.py`, `fixed_code/build_clean_datasets.py`, `fixed_code/run_notebook.py`, `fixed_code/make_nb_*.py` | Clean, reusable bond-math library, dataset builders, notebook generators, and headless executor | Verified |
| `rotation_outputs_fixed/fitted_parameters_fixed.json` | Full provenance export (Mode A, Mode B, Fair PCA, Restricted, scaler, `Yield Source`, planarity stats) | Verified |

---

## Root-Cause Raw Data Findings Resolved
- **`US912810EK08` (`-2.48594%` in `0721.xlsx`):** Raw Bloomberg quote had `BVAL Ask Yld = -5.275%` vs `BVAL Bid Yld = +0.282%` (a **556 bps** wide bid-ask spread on a 13-day bond!). All `72` negative yields and `1,131` wide-spread (`>20 bps`) rows are now cleanly flagged and excluded from `Clean For Modeling`.
- **`US912810SN90` (`>0.1y` gap vs `BVAL Bid Dur`):** Our exact Act/Act ICMA Street Modified Duration matches `Dataset.xlsx` (`18.6479` on `2025-08-29`, `settle 2025-09-02`) to 15 decimals and has median diff **`+0.00002 yr`** across `0825.xlsx`. The `-0.45 yr` gap on deep-discount low-coupon 25Y bonds correlates strongly with `(dirty - 100)` (`r = +0.856` on `0825.xlsx`) because Bloomberg `BVAL Bid Dur` reflects effective/curve duration rather than flat-YTM Street Modified Duration.
- **`100526.xlsx` (`2026-10-05`):** Excluded cleanly from `Dataset_clean.xlsx` because it is the **sole** `"Mid price (solved)"` snapshot (different schema, 5 days after `2026-09-30`).
- **3 early snapshots (`2011-09-23`, `2012-11-23`, `2021-06-23`):** All 3 are verified in raw `Context` sheets as 7 days before month-end and flagged explicitly in `Early_Snapshots`.

---

## Key Before vs. After Results

### 1. Data Integrity (`Dataset_clean.xlsx` vs old inputs)
| Check | Before | After (Fixed) |
|---|---|---|
| `Duration > TTM` violations | `14,308` (`Data Exp & Opt`) / `304` (`Dataset.xlsx`) | **`0`** (`Mac Dur > TTM Settle Act/Act`) |
| CatBoost imputed durations | `88.0%` (`51,458 / 58,467`) | **`0%`** (exact Act/Act ICMA analytical) |
| Negative yields in modeling panel | `72` (min `-2.4859%`) | **`0`** (min `+0.0084%`) |
| Bid-Ask spread sign (`Data Exploration`) | Negative (`Ask - Bid`, e.g. `-4.61 bp`) | Positive (`Bid - Ask`, `0` negative, median `0.82 bp`) |
| `price_and_duration` round-trip (333 bonds) | `0.0046 yr` MacDur error; `NaN → 0.001%` | Max **`2.71e-11 pp`** yield, **`2.46e-11 yr`** MacDur; `NaN` returns `(None, ..., False)` |

### 2. Optimization (`Optimization_fixed.ipynb` on `2026-09-30`, `n=333`)
| Item | Before (`Optimization.html`) | After (Fixed) |
|---|---|---|
| `Mod_Dur_Mid` `AS_OF` shift | `+101 days` (`2026-12-20`, disp `36.2d`) | Exact `2026-09-30` (zero shift) |
| Nelson–Siegel | Pinned at `λ* = 50.0`, `β₀ = +41.89%` | **`λ* = 2.560`**, `at_bound = False`, `RMSE = 9.21 bp` (`CV MAE = 7.74 bp`) |
| NSS (regularized) | Not present | **`R² = 0.9954`**, **`RMSE = 2.76 bp`**, **`5-fold CV MAE = 1.86 bp`** |
| Phase 4 BFGS optimizer | **`success = False`** (worse than OLS) | **`success = True`**, `|SSE_BFGS - SSE_OLS| = 4.44e-16` (Mac) / `9.77e-15` (Mod) |
| PCA explained variance | `[99.18%, 0.80%, 0.02%]` (unscaled artifact) | `[95.70%, 3.83%, 0.46%]` (standardized) |

### 3. Chronological vs. Month-by-Month Curves (`Data_Exploration_and_Optimization_fixed.ipynb`)
- **Chronological split (`2010–2021` train → `2022–2026` test):** ALL static pooled models score `Test R² ≈ -9.9 to -10.6` (`RMSE ≈ 270–278 bp`), proving random-split `Month FE R² = 0.884` was pure in-period interpolation.
- **Within-month panel OLS (CR1 cluster-robust SEs by Month):**
  - Full clean panel (`55,652` rows): `TTM` `R² = 0.4626`, `ModDur` `R² = 0.4677`, `TTM + ModDur` `R² = 0.4681`, `TTM + Coupon` `R² = 0.4788`, `TTM + ModDur + Coupon` `R² = 0.4856`.
  - Real Bloomberg `BVAL Bid Dur` subset (`2025-02`–`2026-09`, `n=6,603`): `TTM` `R² = 0.8566` (`16.64 bp`), `BVAL Bid Dur` `R² = 0.8700` (`15.84 bp`), `Both` `R² = 0.8718` (`15.73 bp`).
- **Month-by-month 5-fold CV curves (190 months):** `Spline(TTM)` **`3.17 bp` MAE**, `Spline(ModDur)` **`2.77 bp`** (beats TTM in **122/190** months), `Spline(TTM)+Coupon` **`3.04 bp`** (beats TTM in **155/190** months), `Spline(TTM)+Spline(ModDur)` **`1.99 bp`**.

### 4. PCA + Huber 3-Axis Rotation (`Yield_Coupon_Duration_PCA_Huber_fixed.ipynb` on `2026-09-30`)
- **Bimodality quantified honestly:** Mode A and Mode B normals are **`85.84°` apart** (objective gap `0.00544`, `5.15%`).
- **5-split held-out means (`N_STARTS = 16`, apples-to-apples):**
  - `PCA_Fair` (with optimal in-plane rotation): **`Yield MAE = 7.20 ± 2.51 bp`**, `Recon RMSE = 0.6177`, `Coupon MAE = 0.791 pp` — **beats `Full_ModeA` on every held-out metric!**
  - `Full_ModeA` (PCA-like): `Yield MAE = 7.91 ± 2.57 bp`, `Recon RMSE = 0.6194`, `Coupon MAE = 0.798 pp`.
  - `Full_ModeB` (Coupon discarded): **`Yield MAE = 4.09 ± 0.98 bp`**, `Recon RMSE = 0.6148`, `Coupon MAE = 0.910 pp` (vs naive mean `0.914 pp`).
- **Historical planarity (190 clean dates):** min **`72.61%`** (`2024-07-31`), median **`98.00%`**, **`47 / 190` dates (24.7%) below 95%**.

### 5. Matched-Pair Robustness & Non-Circular Hedging (`Modeling_fixed.ipynb`)
- **Slide 10 Fixed Robustness Table:** True `"Relaxed (0.50Y, 0.25pp)"` adds **`389,431`** previously dropped pairs in `(0.25Y, 0.50Y]`, doubling total pairs from `374,705 → 754,263` (`Mean_Dur_Diff` jumps `0.1630 → 0.2677 yr`).
- **Realized Next-Month P&L (dirty repricing + carry + convexity + real DV01 hedge ratio):**
  - **Maturity Matching beats Duration Matching overall!**
    - Realized MAE: **`0.0353%`** vs `0.0391%` | Realized RMSE: **`0.0644%`** vs `0.0693%` | Variance removed: **`99.88%`** vs `99.86%`
    - Twist (+50bp steepener) MAE: **`0.0266%`** vs `0.1294%` (**4.9× better**)
    - Butterfly (+50bp belly) MAE: **`0.0698%`** vs `0.3210%` (**4.6× better**)

### 6. Futures DV01 & Hedging Backtest (`Treasury_Futures_Data_fixed.xlsx` & `Futures_DV01_and_Hedging_Backtest_fixed.ipynb`)
| Metric | Old `abs(ΔF/Δy)` DV01 | Fixed Causal 12m Rolling-OLS DV01 |
|---|---|---|
| `ZN=F` DV01 range / std (`2011–2026`) | `$1.54 – $9,840.31` / std `$869.04` | **`$49.46 – $101.53`** / std **`$9.05`** (med `R² = 0.944`) |
| `ZB=F` DV01 range / std (`2020`) | `$84.02 – $2,239.36` / std `$595.06` | **`$189.28 – $205.09`** / std **`$4.96`** (med `R² = 0.964`) |
| **2020** Hedge Error MAE / Pooled Eff. | `6.73 bp` / `78.99%` | **`3.01 bp` / `94.35%`** (median monthly **`96.54%`**) |
| **2013–2026** Hedge Error MAE / Pooled Eff. | `14.67 bp` / **`-176.02%`** | **`6.20 bp` / `+81.19%`** (median monthly **`87.61%`**) |

- **2020 Curve Backtest (clean Act/Act data):** `Nelson_Siegel` leads held-out MAE (`2.05 bp`), `Cubic_ModDur` (`2.75 bp`), `Cubic_TTM` (`3.31 bp`), `Reconstructed_PCA_Huber` (`5.32 bp`). (Full 2012–2026 every 3rd month: `NS 3.50 bp`, `Cubic_ModDur 5.27 bp`, `Cubic_TTM 6.21 bp`, `PCA_Huber 12.57 bp`.)

---

## Remaining External Data Limitations (Not Fixable From Code Alone)
1. **Yahoo Finance continuous futures** remain unadjusted across contract rolls (e.g., `2020-06` and `2020-09` show tiny unhedged moves alongside roll jumps). For live hedging, replace with contract-specific CTD DV01 and conversion factors.
2. **`TSY_Data_2000_2013.csv`** is absent from the folder, so `Data_Exploration_fixed.ipynb` and `Optimization_fixed.ipynb` run on the clean `2026-09-30` Bloomberg snapshot (while the standalone `price_and_duration_from_clean` solver is unit-tested on all edge cases).
3. **`Presentation.pptx`** was not edited directly — update Slides 10, 14, 16, and 18 from the numbers above whenever you're ready.
