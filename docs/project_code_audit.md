# Full Project Code & Quantitative-Finance Audit

**Project:** Reconstructing the Yield Curve for Improved Hedging  
**Audited artifacts:**
1. `Data Exploration & Optimization.ipynb` (35 cells; identical code to `Data Exploration & Optimization.html`)
2. `Yield_Coupon_Duration_PCA_Huber.ipynb` (36 cells)
3. `Modeling.html` (49 cells; no `.ipynb` source present)
4. `Data Exploration.html` (28 cells; no `.ipynb` source present)
5. `Optimization.html` (49 cells; no `.ipynb` source present)
6. Datasets: `Dataset.xlsx`, `Merged_Bond_Information_with_Estimated_Duration.xlsx`, `Treasury Futures_Data.xlsx`, and `Dataset/` (191 Excel files).

> **Missing source files note:**
> - `Data Exploration.html`, `Optimization.html`, and `Modeling.html` have no `.ipynb` source files in the workspace.
> - `TSY_Data_2000_2013.csv` (referenced by `Data Exploration.html` and `Optimization.html`) is not present.
> - The notebook/script that generated the 2020 backtest & futures hedging tables on Slides 15–18 of `Presentation.pptx` is not present (only its input `Treasury Futures_Data.xlsx` is).

---

## Executive Summary: Cross-Project Root Causes

Across the entire repository, the project's headline results are distorted by five systemic problems:

1. **Broken duration & yield data pipelines:** `Data Exploration & Optimization.ipynb` uses **88.0% low-confidence CatBoost-imputed durations** (violating `Duration ≤ TTM` on **24.47%** of rows and missing 30Y durations by **~8 years**). Meanwhile `Dataset.xlsx` contains **72 negative yields down to `-2.49%`**, `304` rows with `Mac Dur > YTM`, 3 month-end snapshots shifted 7 days early, and a lone `2026-10-05` snapshot (`353` rows) that is the **only** date using `"Mid price (solved)"` instead of `"Mid Yld"`.
2. **Severe data leakage, tautologies & circular evaluation:** Random 80/20 panel splitting lets `Month Fixed Effects` leak test-month intercepts (`R² = 0.884` is in-period interpolation). `Modeling.html` reports `residual_after_hedging = D_p - (D_p/D_h) * D_h ≡ 0` (pure float64 noise) and evaluates Duration Matching on the exact metric it optimizes.
3. **Bimodal / unstable 3-axis Huber rotation:** In `Yield_Coupon_Duration_PCA_Huber.ipynb`, two **85°-orthogonal** planes tie within **0.6%** on the Huber objective. On the full snapshot Mode A wins; on held-out split 501 Mode B wins (dumping all of Coupon into the discarded axis `w`). Cell 31 (and Slide 14 of `Presentation.pptx`) silently conflates metrics from those two orthogonal models.
4. **Silent optimization failures & blind copy-paste corruption:** In `Optimization.html`, a find-and-replace (`Mac_Dur_Mid → Mod_Dur_Mid`) shifts the calibrated `AS_OF` date forward by **+101 days** (`2026-12-20`, dispersion `36.18` days vs `0.76` days), Nelson-Siegel hits its upper bound `lambda* = 50.0` (`beta0 = +41.89%`), and Phase 4 BFGS fails with `success=False` in both halves.
5. **Broken futures DV01 proxy (`Treasury Futures_Data.xlsx`):** `Empirical_DV01_USD_per_Contract` takes `abs(ΔF / Δy)` on Yahoo Finance unadjusted continuous futures — flipping **65 / 748 (8.7%)** wrong-sign slopes to positive and exploding DV01 up to **`$9,840/contract`** (`ZN=F` 2019-07) and **`$3,169/contract`** (`ZB=F` 2015-03).

---

## 1. `Data Exploration & Optimization.ipynb` (and identical `.html`, 35 cells)

### Critical
- **C1. 88.0% of `BVAL_Bid_Dur` are low-confidence CatBoost imputations overwriting real data (Cells 1, 3–5, 9, 15–33)**
  - Cell 3 overwrites `BVAL_Bid_Dur` in place (`df["BVAL_Bid_Dur"] = df["BVAL_Bid_Dur"].fillna(df["Estimated_Bid_Dur"])`), despite the comment `# Preserve original Bloomberg values in BVAL_Bid_Dur.`
  - In the `n = 58,467` post-Cell-5 dataset: only **7,009 rows (11.99%)** are real Bloomberg (`2025-02` to `2026-09`); **51,458 (88.01%)** are imputed (`51,399` labeled `"LOW - outside known duration date range"`).
  - Extrapolating backward 14 years breaks bond math: `30y+` (`n=63`, Coupon `3.125%`, Yield `~3.08%`) receives `11.392514` (repeated across 4 distinct bonds) instead of true `~19+` years (~40% error). Across `51,455` valid imputed rows there are only `23,991` unique values (`6.925353` repeats 89 times).
- **C2. 14,308 rows (24.47%) violate `Duration ≤ TTM` — detected, printed, ignored (Cells 3, 5, 15)**
  - **100% (14,308 / 14,308)** occur in imputed rows (0 real Bloomberg rows violate `Dur ≤ TTM + 0.05`).
  - Max excess `+1.2532` yrs, median `+0.3049` yrs (e.g., `US912828KE99`, `TTM = 0.1588y`, `Dur = 0.7817y` — **4.9×** its remaining life).
- **C3. Random 80/20 panel split leaks test-month intercepts & same-ISIN history (Cells 16, 29–33)**
  - `train_test_split(data, test_size=0.20, random_state=42)` splits `1,108` ISINs × `189` months randomly.
  - `C(Month)` estimates an intercept for every test month from the other 80% of bonds on that same date — turning `R² = 0.8842` into in-period interpolation (and guaranteeing failure on any future unseen month).
  - All 10 non-FE parametric models show `Test R² > Train R²` by `~+0.006`.
- **C4. Endogeneity & regime-leakage confound "Duration beats TTM" (Cells 12, 15, 17–33)**
  - Duration is a decreasing function of Yield, and Coupon proxies historical rate regime. Pooled RF jumps from `R² = 0.1224` (`TTM`) to `0.5837` (`TTM + Dur`) without a `Month` column by fingerprinting `(TTM, Dur)` to back out regime/bond identity.
  - Once `Month` is controlled (Cell 29, 5C): `BVAL_Bid_Dur` coefficient collapses **17×** (`+0.3268 → +0.0193`), `TTM_years` flips from `-0.0865` to `+0.0477`, incremental Test `R²` shrinks to **`+0.00024` (`0.055 bps` RMSE)**, and **`TTM + Month FE` beats `Duration + Month FE` on all 3 metrics** (`R² = 0.8839 vs 0.8794`).
  - Verified on real Bloomberg rows only (`n=7,009`): pooled `R²(TTM) = 0.5046`, `R²(Dur) = 0.5064`, `R²(TTM+Dur) = 0.5096` (no sign flip).
- **C5. Pooled multi-regime curves & constant slope (Cells 7, 17–29)**
  - Forces a single static slope across 2011–2026 (ZIRP, hikes, inversion, re-steepening). Even with `Month FE`, Test RMSE is `~54 bps` with Kurtosis `10.0–11.9`.
  - Despite its filename and unused `scipy.optimize` imports in Cell 13, the notebook contains **no** NS/NSS fitting, bootstrapping, PCA, DV01, or hedging optimization.

### High
- **H1. Rank-deficient spline design matrices (Cell 27):** `cr(..., df=4)` + default intercept creates exact collinearity (`Cond. No. 1.32e+16` to `1.79e+16`, smallest eigenvalues `~1e-28`). Individual coefficients, SEs, and p-values are non-identifiable.
- **H2. Valuation date & day-count bug (Cells 3–4, 15):** Converts `"YYYY-MM"` to the **1st of the month** instead of month-end (15–31 day offset) and uses `/ 365.25` instead of Act/Act. Three `2025-04-30` maturities in `2025-05` turn negative (`-0.002738`).
- **H3. Unfiltered negative yields & matured bonds (Cells 1, 4–5, 15):** Raw file has `109,248` matured rows (`TTM < 0` with positive imputed durations!). Modeled set keeps `72` negative-yield rows down to **`-2.485940%`** (`US912810EK08`, `2021-07`, `TTM = 0.123y`).
- **H4. Invalid i.i.d. inference & meaningless Durbin-Watson (Cells 17, 23, 26–29, 32):** `nonrobust` SEs ignore cross-sectional & serial panel dependence (`F = 80.80, p = 0.0` for a `0.055 bps` effect). `DW = 1.979–1.990` is meaningless after random shuffling.
- **H5. RF overfitting & misleading win count (Cells 30–33):** `RF - Duration` Train→Test gap is `0.2137` (`0.5226 → 0.3089`); `RF - Both` gap is `0.1346`. Cell 33 declares `"WIN COUNTS: Duration 4, TTM 1"` by counting confounded pooled models.
- **H6. Invalid unit-dependent "tilt angles" (Cell 24):** `np.degrees(np.arctan(b1))` takes `arctan` of slopes in `pp/year`; scaling yield to bps changes `18.1° → 88.2°`.

### Medium / Low
- Severe multicollinearity (`r = 0.953`, `Cond. No. 1.06e+03–2.60e+03`), sign flips in quadratic/linear combined models (Cells 24, 26, 29).
- Impossible `Duration > TTM` rectangles plotted in 3D meshgrids (Cells 21, 28); Cell 28 embeds `46,771` points in `Scatter3d` (bloating `.ipynb` to ~35 MB).
- Cell 27 copy-paste assigns unused median column to `ttm_grid`/`dur_grid`; Cell 32 swallows `anova_lm` exceptions; Cell 13 is completely unused; `calculate_metrics` redefined 3 times with incompatible schemas; `Model 4/5/6` numbering collisions; Cell 9 `30y+` correlation `+0.853` is an imputation artifact.

---

## 2. `Yield_Coupon_Duration_PCA_Huber.ipynb` (36 cells, `exec_count 1..16` sequential)

> Core algebra (`Q = Z @ R.T`, `SO(3)` matrices, Huber derivatives, bp unit conversion, `Mod = Mac / (1 + y/200)`) is mathematically correct. The failures are objective design, data selection, and reporting.

### Critical
- **C1. Severe objective bimodality — 85° phase flip between two nearly tied minima (Cells 7, 9, 19, 21, 23, 31)**
  - Because `DISCARD_WEIGHT = 1.0` weights `v - p(u)` and `w` equally and Huber loss linearizes beyond `δ = 0.15`, two nearly orthogonal orientations tie within **~0.6%**:
    - **Mode A (PCA-like):** keeps D & Y in `u`, puts Coupon on `v`, discards D–Y residual (`disc_RMS ≈ 0.28`, `curve_RMS ≈ 0.98`, `yield_MAE ≈ 8–12 bp`).
    - **Mode B (Coupon-discarded):** keeps D & Y curve in `(u, v)`, dumps **all of Coupon** into `w` (`disc_RMS ≈ 1.02–1.06`, `curve_RMS ≈ 0.10`, `yield_MAE ≈ 4.9 bp`).
  - Verified via multi-start optimization on `Dataset.xlsx`:
    - Full snapshot (`n=353`, Cell 9): Mode A `0.109528` vs Mode B `0.110199` (**diff `0.000671`**, `85.07°` apart) → picks **Mode A**.
    - Train split 501 (`n=282`, Cell 19): Mode A `0.108379` vs Mode B `0.107690` (**diff `0.000689`**, `86.60°` apart) → flips to **Mode B**.
  - Stability splits (Cell 23): Seed 501 flips **`85.37°`** (`yield_MAE = 4.93 bp`), while Seeds 502 & 503 stay at `1.10°`/`1.83°` (`yield_MAE = 8.60 / 11.71 bp`, `duration_MAE = 0.73 / 1.23 yrs`).
  - Sensitivity grid (Cell 21) jumps discontinuously between Mode B and Mode A.
- **C2. Cell 31 (and Slide 14 of `Presentation.pptx`) conflates metrics from two 85°-orthogonal models**
  - Cell 31 prints full-snapshot **Mode A** residuals (`curve_RMS = 0.9753`, `disc_RMS = 0.2787`) right next to held-out **Mode B** yield MAE (`4.93 bp`) as if they describe one model — while omitting `PCA plane + Huber cubic`, which beats Full on reconstruction RMSE in **both** Cells 9 and 19.
- **C3. Primary snapshot (`2026-10-05`) is the SOLE date with solved-price yields (Cell 4)**
  - `ASOF_DATE = None` picks `dates[-1]` = `2026-10-05`. **353 / 353 (100%)** of its rows have `Yield Source == "Mid price (solved)"`, whereas **58,284 / 58,284 (100%)** of all other 190 dates are `"Mid Yld"`. Cell 4 prints only aggregate counts, masking this.

### High
- **H1. Full 3-axis rotation loses to PCA & barely beats predicting the mean coupon (Cells 9, 19):**
  - Full snapshot reconstruction RMSE: Full `0.5856` vs PCA `0.5689`; yield MAE: `8.07` vs `7.47 bp`; yield RMSE: `11.14` vs `9.60 bp` (16% worse); duration MAE: `0.730` vs Restricted `0.049` (15× worse).
  - Held-out reconstruction RMSE: Full `0.6166` — worse than **both** PCA (`0.5665`) and Restricted (`0.6134`). Held-out Coupon MAE `1.0010 pp` vs naive constant-mean baseline `1.0105 pp` (**0.9% gain**).
- **H2. Origin-locked plane + Huber loss causes systematic bias (Cells 6–7, 17):** Forcing `mean(w) = 0` on skewed cross-sections yields `mean(v - p(u)) = +0.2198 SD` and `mean(yield_error) = +1.92 bp` (range `-17.42` to `+42.24 bp`, max = 87% of snapshot yield SD `48.66 bp`), never printed in notebook text.
- **H3. Unfair PCA comparator (Cell 7):** `PCA plane + Huber cubic` locks `(u, v)` to `(PC1, PC2)` without optimizing the in-plane angle, whereas `fit3` tests 6 in-plane rotations.
- **H4. Historical planarity below 95% on 57 / 191 dates (Cell 25):** Plotly JSON shows `min = 73.51%` (`2023-10-31`) — **26.5% variance orthogonal to the best plane**; 29.8% of dates fall below 95% (never printed in text).
- **H5. Unaudited panel anomalies (Cell 4):** Leaves 72 negative yields (to `-2.49%`), `0.00275y` durations, and `88.1%` missing `BVAL Bid Dur (original)` unexamined.

### Medium / Low
- `rotvec` branch-cut proximity (`-178.29°` in Cell 9), finite-difference Jacobian, inconsistent `random_starts` (`16` in main vs `5` in Cells 21, 23, 25), no plane-offset term in Cell 23 angle, hidden global `cut` coupling.
- Missing colorbars/`cmin`/`cmax` in Cells 15, 25, 27 (`history_fig` silently re-scales Viridis across different rate regimes); `aspectmode="cube"` distorts market-unit plot (Cell 11).
- Duplicate dropdown labels possible if `ASOF_DATE` equals first/middle date (Cell 25).
- JS IRLS solves normal equations (`BᵀWB` with fixed ridge `1e-10`) instead of QR/SVD; slider `step=".01"` snaps on touch (Cell 27).
- `fitted_parameters.json` omits comparator models, seed, `Yield Source`, and bimodality warning (Cell 34).
- Double-bundled `plotly.js` bloats `.ipynb` to `9.1 MB` (Cell 27 alone is `2.83 MB`). Unused imports (`warnings`, `get_plotlyjs`, `FIGURES`).

---

## 3. `Modeling.html` (49 cells, no `.ipynb` source)

> Despite its name, this notebook contains **no** yield-curve reconstruction, ML modeling, NS/NSS/PCA fitting, train/test split, CV, futures hedging, DV01, or backtest.

### Critical
- **C1. Out-of-order execution causes `KeyError` on clean run (Cell 38 `In [128]`):** References `hedge_results["hedge_ratio"]`, which is not created until **Cell 41 (`In [71]`)**. Also overwrites `final_stage4_summary` from Cell 48 (`In [78]`).
- **C2. "Relaxed" robustness check (Slide 10 of `Presentation.pptx`) is silently capped at `0.25Y` (Cell 28 `In [126]`):** `bond_pairs` was pre-filtered in Cell 22 (`np.searchsorted(maturity, maturity + 0.25)`). Thus `"Relaxed" (0.50Y, 0.25pp)` contains **zero pairs with `0.25 < ΔT ≤ 0.50`** (`Main = 273,169` pairs, max dur diff `3.3150`; `Relaxed = 283,920` pairs, identical max dur diff `3.3150`).
- **C3. `residual_after_hedging` is an algebraic tautology identically equal to zero (Cells 41, 43):** `D_p - (D_p / D_h) * D_h ≡ 0`. Printed output shows pure float64 noise (`mean = 6.60e-19`, `std = 4.52e-16` for Duration Matching; `3.84e-18`, `4.47e-16` for Maturity Matching).
- **C4. Circular hedging comparison & missing curve risk (Cells 37–48):** Duration Matching selects the bond minimizing `|D_p - D_h|` and is evaluated on `|D_p - D_h|` (linearly scaled). Meanwhile it incurs huge maturity mismatches (**`0.982y`** in 10–20Y, **`0.992y`** in 20+Y vs `0.189y`/`0.255y` for Maturity Matching), yet non-parallel twists, yield beta, convexity, and realized P&L are never tested.

### High
- **H1. Unfiltered `-2.49%` yield & ignored `yield_source` (Cells 0–1, 18, 29, 36).**
- **H2. Signed residual cancellation in shock test (Cells 44, 47):** Averages signed residuals (understating mean mismatch **10.95×** for Duration Matching and **6.23×** for Maturity Matching), omits convexity (1.5–3%+ on 20–30Y bonds at ±100bp), and ignores `hedge_ratio` (hardcoded 1:1 market-value hedge).
- **H3. Market-value hedge ratio only, no dirty prices/DV01 (Cells 24, 41, 44).**
- **H4. Half-year maturity buckets confound width with dispersion (Cells 8–10, 19–21, 32):** `0.5Y` bucket width explains nearly the entire `~0.43–0.45Y` duration range in short buckets.
- **H5. Inconsistent bucket filtering silently drops `≥ 7.5Y` (Cells 9, 20–21):** Bucket `7.0` appears with only `34 / 191` dates in Cell 20 (jumping `std` from `0.282` to `0.417`); long end is omitted entirely.
- **H6. Econometric misspecification in Stage 1 OLS (Cells 5–6, 14):** `nonrobust` SEs (`DW = 1.288`), linear fit to concave duration curve, Cell 6 `Cond. No. 2.32e+03`, one-way ISIN clustering only.

### Medium / Low
- Scrambled alphabetical maturity-range order (`"10-20", "2-5", "20-inf", "5-10"`) in Cells 40 & 46; irregular dates (`2011-09-23`, `2026-10-05`) treated as monthly in `.diff()`; `1–2Y` bonds (`9,480` rows) excluded as portfolios while kept as hedges; repeated overlapping pairs treated as i.i.d.; `years_to_maturity` anchored to `as_of_date` while `mod_dur` uses `settle_date`; silent `dropna()` / positional column rename; Matplotlib `tight_layout` warning (Cell 33); slow `iterrows()` over `320,392` rows (Cell 44); unused imports/variables.

---

## 4. `Data Exploration.html` (28 cells, no `.ipynb` source)

### Critical
- **C1. `AS_OF = pd.Timestamp.today()` biases all `TTM_years` and breaks `Dur ≤ TTM` (Cell 3, evidenced Cell 18):**
  - Shifted by **-8.0 days** (`-0.0219 yrs`) at run time (`2026-09-18` vs true `2026-09-10`); shifts by **~0.31 yrs** if re-run today. Both `Mac_Dur_Mid` min (`2.679`) and max (`17.179`) exceed `TTM_years` min (`2.656`) and max (`17.158`). Masked by `bad_duration` tolerance `+ 0.05`.

### High
- **H1. Silent bogus `0.001%` yields on missing `clean_price` + unbracketed bisection (Cells 22–23, 25–26):**
  - No `isna(clean_price)` guard: `dirty_price_given_y(mid) > NaN` is always `False`, forcing `hi = mid` until returning fabricated `Yld = 0.001%` with fake durations (no exception raised). Hardcoded bounds `(0.00001, 0.30)` silently clamp negative/zero/high yields. Bare `except Exception:` swallows errors without logging counts.
- **H2. Mixed day-count conventions in `price_and_duration` (Cell 22, evidenced Cell 25):** Discounts with Act/Act ICMA (`0.000000` YTM error) but computes Macaulay duration with `(cd - settle).days / 365.25` (introduces up to `0.0046 yr` error).
- **H3. Inverted Bid-Ask yield spread sign (Cell 16):** `(Yld_Ask - Yld_Bid) * 100` produces negative spreads (e.g., `-4.61 bps`). Should be `(Bid - Ask) * 100`.
- **H4. Uninvestigated 94.2% drop & STRIPs pooled with coupon bonds (Cells 3–4, 8–9, 17–18):** Drops `1,831 / 1,943` rows leaving `85` STRIPs + `27` coupon bonds (`Coupon` 25/50/75% quartiles are all `0.0`).

### Medium / Low
- Cell 20 prints `"from 1429 STRIP rows"` while actually averaging only `85` non-NaN rows; cumulative end-of-month drift in `coupon_schedule` (turns `10/31` into `10/30` after passing February); comment unit mismatch `1 / (1 + y/2)` vs `1 / (1 + y/200)` (Cell 10); overwrites global `df` (Cell 20); inaccurate `y = x` zero-coupon boundary line plotted against `Mod_Dur_Mid` (Cell 7); typo `"Modifed Duration"` (Cell 12).

---

## 5. `Optimization.html` (49 cells, no `.ipynb` source)

> Cells 24–44 are a copy-paste duplicate of Cells 1–21 with blind find-and-replace `Mac_Dur_Mid → Mod_Dur_Mid`, overwriting every global variable.

### Critical
- **C1. Blind find-and-replace shifts `AS_OF` by +101 days, corrupting all of Cells 27–44 (Cell 27 `In [126]`):**
  - Calibrating `Maturity - Mod_Dur_Mid * 365.25` (invalid for modified duration!) moves `AS_OF` from **`2026-09-10` (dispersion `0.763` days)** to **`2026-12-20` (dispersion `36.180` days — 47× worse!)**.
  - Every `TTM_years` shrinks by `0.2765 yrs`; Phase 2F duration-risk proxy drops from `33.56% / 33.15%` (Cell 14) to `30.45% / 29.85%` (Cell 37).
- **C2. Nelson-Siegel hits upper bound `lambda* = 50.0` with exploding cancelling betas (Cells 10, 33):**
  - `lambda* = 49.999999` (bound `50.0`), `Betas = [41.8856, -37.3462, -35.2896]` (`y(∞) = 41.89%`!), `RMSE = 7.45 bp`. Neither cell checks `result_ns.success` or bound saturation.

### High
- **H1. Duplicate `"Mod_Dur_Mid"` in `check_cols` breaks missing-data output (Cell 26) & drops `Mac_Dur_Mid`.**
- **H2. Phase 4 BFGS optimizer FAILS (`success=False`) in BOTH halves (Cells 16, 39):** `"Desired error not necessarily achieved due to precision loss."` Final SSE strictly worse than exact OLS (`0.00709911` vs `0.00709896`). Caused by unscaled collinear quadratic design + no analytic `jac` + `gtol=1e-12`. Comment falsely claims OLS warm-start while code starts at `np.zeros(6)`.
- **H3. Endogeneity/yield leakage (Phases 2E, 3, 4).**
- **H4. Sparse sample (`n=27`, 88.9% in 10–20Y) & 1D cubic beats 2D quadratic surface even in-sample:** 1D cubic (`4 params`, `R²=0.9953, RMSE=1.4 bp`) beats 2D surface (`6 params`, `R²=0.9939, RMSE=1.62 bp`). Systematic residual runs (13 consecutive positive residuals) show missing `T³` curvature. No train/test split or adjusted R². 3D meshgrid plots impossible `Duration > TTM` regions.

### Medium / Low
- Unstandardized PCA (Cells 20, 43): `Var(TTM) / Var(Yield) = 250.8×`, so `PC1 = 99.69%` is a pure units artifact.
- Phase 2E adds `TTM - Dur` (exact linear reparameterization of `TTM, Dur`) — adjusted `R²` actually **drops** (`0.9493 → ≤0.9485`).
- Cell 14 switches silently to `Mod_Dur_Mid`; Cell 35 mixes coupon timing with semiannual discounting; Phase 2C compares coupon YTMs to a zero-coupon NS curve (apples-to-oranges); unlabeled duplicate `"FINAL PROJECT SUMMARY"` blocks omit failures; `ns_basis` eager divide-by-zero; no hedging/DV01 code.

---

## 6. Dataset & Futures Workbook Issues

### `Treasury Futures_Data.xlsx` (`Monthly_DV01`, `1,251` rows, `748` calculable)
- **`abs(ΔF / Δy)` hides wrong-sign moves:** **65 / 748 (8.7%)** calculable rows have **positive** raw slope (`ΔF` and `Δy` moved in the same direction due to contract rolls/basis/noise), silently flipped to positive DV01.
- **Exploding small-denominator DV01:** `34` rows flagged `|Δy| < 1 bp`, producing absurd DV01s:
  - `ZN=F` `2019-07`: **`$9,840.31/contract`** (normal ~$70–$85)
  - `ZN=F` `2026-06`: **`$6,648.94/contract`**
  - `ZT=F` `2021-04`: **`$5,532.52/contract`**
  - `ZB=F` `2015-03` (even **without** `<1bp` flag!): `+16.84375` pts on `-5.31 bps` → **`$3,169.26/contract`** (likely unadjusted roll/price anomaly!).
- **2020 backtest subset (48 rows, used in Slides 15–18):** `6` wrong-sign slopes, `7` `<1bp` flags, `ZT=F min = $0.00`, `ZB=F max = $2,239.36`.
- Uses **unadjusted** Yahoo Finance continuous futures (`ZT=F`, `ZF=F`, `ZN=F`, `ZB=F`), with no CTD/conversion-factor data.

### `Dataset.xlsx` (`Panel`, `58,637` rows, `191` dates)
- **`2026-10-05` (`353` rows):** 100% `"Mid price (solved)"` — sole non-`"Mid Yld"` date in the panel; comes from `Dataset/100526.xlsx`, which has a different schema (`Mac Dur (Bid/Mid)`, `Ask/Bid/Mid Price`) than the 190 `MMYY.xlsx` files.
- **Negative yields:** `72` rows `< 0`, minimum **`-2.485940%`** (`2021-07-30`, `US912810EK08`, `8.125%`, `2021-08-15`, `TTM = 0.044y`).
- **`Duration > YTM`:** `304` rows have `Mac Dur > Years to Maturity`; `104` have `Mod Dur > Years to Maturity` (likely `Settle Date` / `365.25` vs Act/Act coupon-period discrepancy).
- **Early snapshots:** 3 month-ends are **7 days early** (`2011-09-23`, `2012-11-23`, `2021-06-23`), plus `2026-10-05` is only 5 days after `2026-09-30`.
- **`BVAL Bid Dur (original)` vs `Mod Dur (Mid) computed` (`n=6,981`, `2025-02` to `2026-09`):** median diff is `+0.0012y` (confirming BVAL Bid Dur is Modified duration), **but `1,073` rows (15.4%) differ by `> 0.1y`** (up to **`-0.448y`** on `US912810SN90` in `2025-08-29`), worth verifying against raw Bloomberg fields.

---

## Priority Fix Order

1. **Unify on clean analytical durations:** Drop `Estimated_Bid_Dur` (CatBoost) completely from `Data Exploration & Optimization.ipynb`; compute exact Act/Act ICMA `Mac Dur` / `Mod Dur` / `DV01` (and dirty price) from coupon, maturity, settle date, and yield — and reconcile the `>0.1y` gaps on `US912810SN90` and filter/verify the `72` negative-yield near-maturity rows.
2. **Fix snapshot selection & dates:** Exclude `2026-10-05` (or label `"Mid price (solved)"` explicitly), fix `AS_OF` in `Data Exploration.html` (never `today()`) and `Optimization.html` (never `Mod_Dur_Mid`), and check elapsed days for `2011-09-23`, `2012-11-23`, `2021-06-23`.
3. **Eliminate leakage & circularity:** Replace random 80/20 panel splits with chronological walk-forward splits; replace `residual_after_hedging` tautology and circular `|D_p - D_h|` scoring with realized next-period P&L under actual curve moves (plus non-parallel slope/curvature shocks & convexity); fix `bond_pairs` pre-filtering so the `0.50Y` robustness check actually includes `0.25–0.50Y`.
4. **Fix the Huber rotation ambiguity:** Break the Mode A / Mode B tie explicitly (e.g., constrain/weight coupon vs yield reconstruction deliberately, allow a plane intercept offset, give PCA the same in-plane rotation optimization, and never mix Mode A full-snapshot and Mode B held-out metrics).
5. **Replace empirical futures DV01:** Use roll-adjusted futures returns with a regression beta (or contract-specific CTD DV01 / conversion factor) instead of `abs(ΔF / Δy)`.
6. **Fix broken numerical code:** `Modeling.html` Cell 38 order, `Optimization.html` NS bound (`lambda*=50`) & Phase 4 scaling/analytic gradient (`success=False`), `Data Exploration.html` `NaN` bisection guard + EOM drift + spread sign, and `Data Exploration & Optimization.ipynb` `cr(..., constraints="center")`.
7. **Archive/commit missing sources:** Add `.ipynb` sources for `Data Exploration.html`, `Optimization.html`, `Modeling.html`, and the 2020 backtest/hedging notebook behind Slides 15–18.
