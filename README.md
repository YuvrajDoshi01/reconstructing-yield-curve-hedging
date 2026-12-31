# Reconstructing the Yield Curve for Improved Hedging

**NC State University — Financial Mathematics Research Project**  
*Team:* Yuvraj Doshi · Anh Khong · Aditya Shiwal · Dev Bandhiya  
*Mentors:* Dr. Tao Pang · Mr. Patrick Roberts · Zach Wiebe

A traditional yield curve plots **yield against maturity**. However, maturity only captures the date of the *final* cash flow—two bonds with the exact same maturity can have very different coupon rates, cash-flow timing, and interest-rate risk (duration). This project tests whether reconstructing the U.S. Treasury yield curve in **three dimensions—(Modified Duration, Coupon, Yield)**—and projecting it onto an optimal **2D curve** produces a more coherent term structure, more accurate pricing, and better interest-rate hedges than standard maturity-based industry benchmarks.

All code in this repository reflects the **audited and remediated pipeline** (see [`docs/project_code_audit.md`](docs/project_code_audit.md) and [`docs/results_summary.md`](docs/results_summary.md) for the full list of bugs found and fixed relative to the original notebooks).

---

## 1. Data Collected & Cleaning Pipeline

### U.S. Treasury Bond Panel (`Dataset_clean.xlsx`)
- **Source:** Bloomberg Terminal (`SRCH` point-in-time search), monthly month-end snapshots.
- **Study window:** **December 2010 – September 2026** (**190 monthly snapshots**, limited by Bloomberg history availability).
- **Screening criteria:**
  - Asset class: Governments · Currency: `USD`
  - Issuer / Ticker: U.S. Treasury Note/Bond (`T`)
  - Coupon type: `FIXED` · Maturity type: `NORMAL`
  - Maturity: `≥ 01/01/2000` (active bonds with `Maturity > Settle Date`)
- **Raw Bloomberg fields:** `Issuer Name`, `ISIN`, `Ticker`, `Coupon Type`, `Issue Date`, `Coupon`, `Maturity`, `Currency`, `Mty Type`, `BVAL Ask/Bid/Mid YTM`, `BVAL Ask/Bid/Mid Yld`, and `BVAL Bid Dur` (Bloomberg only populates `BVAL Bid Dur` for the 20 most recent months: **Feb 2025 – Sep 2026**, `6,981` rows).
- **Analytical risk computation (`fixed_code/bond_math.py`):** Rather than imputing missing durations with ML (which previously introduced `14,308` violations of `Duration ≤ TTM`), every row is priced exactly from `Coupon`, `Maturity`, `T+1` business-day `Settle Date`, and `BVAL Mid Yld` under **Actual/Actual ICMA semiannual compounding**, yielding exact:
  - `Clean Price`, `Accrued Interest`, `Dirty Price`
  - `Macaulay Duration`, `Modified Duration`, `Convexity`, `DV01 per $100 Par`
  - `Bid-Ask Spread (bps) = (Bid Yield − Ask Yield) × 100`
- **Data quality summary:**
  - Total standardized panel: **`58,284` bond-month rows** (`1,110` unique ISINs, `190` dates, **`0` `Mac Dur > TTM` violations**).
  - Clean modeling subset (`Clean For Modeling`): **`55,652` rows (95.5%)**, requiring `TTM ≥ 0.25 yr`, `Mid Yield > −0.05%`, `|Bid-Ask| ≤ 20 bps`, non-inverted quotes, `Mty Type == NORMAL`, and `Coupon > 0`.
  - Explicitly excluded/flagged anomalies:
    - `100526.xlsx` (`2026-10-05`): excluded (sole `"Mid price (solved)"` snapshot, different schema, 5 days after `2026-09-30`).
    - **`72` negative-yield rows** (worst: `US912810EK08` at `-2.49%` on `2021-07-30`, traced to a corrupted **556 bps** wide quote: `Ask −5.28%` vs `Bid +0.28%`).
    - **`1,131` wide-spread rows** (`|Bid − Ask| > 20 bps`).
    - **`3` early month-end snapshots** (`2011-09-23`, `2012-11-23`, `2021-06-23`, 7 days before month-end).
  - Untouched original `BVAL Bid Dur` is preserved for validation (`median diff` vs computed Street Modified Duration is **`+0.00075 yr`** across `6,981` overlapping rows; deep-discount long bonds differ by up to `−0.45 yr` because Bloomberg reports effective/curve duration rather than flat-YTM Street duration).

### Treasury Futures Panel (`Treasury_Futures_Data_fixed.xlsx`)
- **Source:** Yahoo Finance daily continuous futures closes mapped to 2Y/5Y/10Y/30Y bucket-median Treasury yields (`Monthly_Yield_Curve`):
  - `ZT=F` (2-Year Note, `$2,000`/pt) · `ZF=F` (5-Year Note, `$1,000`/pt) · `ZN=F` (10-Year Note, `$1,000`/pt) · `ZB=F` (30-Year Bond, `$1,000`/pt).
- **DV01 methodology:** Replaced the unstable empirical `|ΔF / Δy|` proxy with a **strictly causal 12-month rolling OLS** (`ΔF_t = α + β Δy_t` using only past months `t−12..t−1`, signed `β`, and outlier filtering for roll jumps), producing `DV01 = −β × 0.01 × ($/pt)`.
- **Known limitation:** Yahoo Finance continuous futures are unadjusted across contract rolls and lack CTD/conversion-factor data; contract-specific CTD DV01 is recommended for live hedging.

---

## 2. Strategy for Building the 2D Yield Curve (`Yield_Coupon_Duration_PCA_Huber_fixed.ipynb`)

Each bond in a monthly cross-section is a point in 3D space: `(Modified Duration, Coupon, Yield)`. Because these axes have completely different scales (years vs. percent), raw Euclidean geometry ignores yield variation. Our pipeline turns the 3D point cloud into a single 2D curve in four steps:

1. **Standardize (z-score)** `Mod Dur`, `Coupon`, and `Yield` so each coordinate has mean `0` and unit variance: `Z = (X − μ) / σ`.
2. **Rotate in 3D** using an orthogonal rotation matrix $R \in SO(3)$ ($\det R = +1$) into new coordinates `(u, v, w) = Z Rᵀ`:
   - `(u, v)` is the **2D plane** kept to draw the curve.
   - `w` is the **discarded orthogonal axis** (out-of-plane residual).
3. **Fit a Huber-robust cubic** $v = p_\beta(u) = \beta_0 + \beta_1 u + \beta_2 u^2 + \beta_3 u^3$ inside the plane while penalizing `w`, minimizing:

   $$\min_{R \in SO(3),\,\beta}\; \frac{1}{N}\sum_{i=1}^{N}\rho_\delta\!\big(v_i - p_\beta(u_i)\big)\;+\;\lambda\,\frac{1}{N}\sum_{i=1}^{N}\rho_\delta(w_i)$$

   with Huber threshold $\delta = 0.15$ and discard weight $\lambda = 1.0$ (using Huber loss keeps illiquid/outlier bonds from twisting the plane).
4. **Reconstruct** predictions $(u_i, p_\beta(u_i), 0)$ back to market units via $R^\top$ and inverse scaling.

### Three Rotation Variants Compared
| Method | Degrees of Freedom | Description |
|---|---|---|
| **Restricted Rotation** | 1 angle ($\theta$) | Rotates `(Mod Dur, Coupon)` only; standardized `Yield` stays fixed as the vertical axis `v`. |
| **Fair PCA + Huber Cubic** | PCA plane + in-plane angle ($\phi$) | SVD/PCA picks the flattest 2D sheet minimizing $L_2$ out-of-plane variance; we then optimize the in-plane rotation $\phi$ for the cubic fit so comparison against the full model is apples-to-apples. |
| **Full 3-Axis Rotation** | 3 angles (`rotvec` on $SO(3)$) + $\beta$ | Optimizes all three rotation axes and the cubic jointly via multi-start TRF (`N_STARTS = 16`). |

### Critical Discovery: Bimodality (Mode A vs. Mode B) & Planarity
Because $\lambda = 1.0$ weights `v − p(u)` and `w` identically and Huber loss becomes linear past $\delta = 0.15$, **two nearly orthogonal orientations (85.84° apart)** sit close together in objective value (`0.1057` vs `0.1112` on `2026-09-30`):
- **Mode A (PCA-like):** keeps `Duration` and `Coupon` in the plane and discards the `Duration–Yield` residual.
- **Mode B (Coupon-discarded):** keeps the clean `Duration–Yield` curve in `(u, v)` and dumps `Coupon` into `w` (much lower yield MAE, but essentially drops coupon information).

Across all **190 clean months (2010–2026)**, standardized 2D variance planarity has a **median of `98.00%`**, but drops as low as **`72.61%` on `2024-07-31`** (peak yield-curve inversion) with **`47 / 190` months (24.7%) falling below 95%**.

---

## 3. Comparison to Industry Methods & Results

### A. Single-Snapshot 2D Projection & Rotation (`2026-09-30`, `n = 333` clean `"Mid Yld"` bonds)
Naive constant-mean baselines: Yield MAE **`32.38 bp`**, Coupon MAE **`0.914 pp`**, Duration MAE **`4.273 yr`**.

| Model | Mode | Held-Out Yield MAE (bp) | Held-Out Yield RMSE (bp) | Std Recon RMSE | Dur MAE (yr) | Coupon MAE (pp) |
|---|---:|---:|---:|---:|---:|---:|
| **Fair PCA + Huber Cubic** (5-split avg) | Mode A | **7.20 ± 2.51** | **9.97 ± 3.51** | **0.6177** | **0.819** | **0.791** |
| **Full 3-Axis Rotation** (5-split avg) | Mode A | 7.91 ± 2.57 | 11.22 ± 3.20 | 0.6194 | 0.925 | 0.798 |
| **Full 3-Axis Rotation** (5-split avg) | Mode B | **4.09 ± 0.98** | **5.70 ± 1.48** | 0.6148 | 0.422 | 0.910 |
| Restricted Rotation (full snapshot) | Mode B | 7.12 | 10.63 | 0.5969 | 0.000 | 0.914 |

**Takeaway:** Once PCA is given the same in-plane rotation freedom, **Fair PCA beats Full 3-Axis Mode A on every held-out metric**, while Mode B achieves `4.09 bp` yield error specifically by discarding coupon.

### B. Industry Term-Structure Curves (`Optimization_fixed.ipynb`, `2026-09-30`, 5-fold CV, `n = 333`)
| Industry / Parametric Model | Params | 5-Fold CV R² | CV Adj R² | CV RMSE (bp) | CV MAE (bp) |
|---|---:|---:|---:|---:|---:|
| **Nelson–Siegel–Svensson (NSS, reg.)** | 6 | **0.9952** | **0.9951** | **2.80** | **1.86** |
| **2D Quadratic Surface `(TTM, ModDur)`** | 6 | 0.9461 | 0.9451 | 9.42 | 7.55 |
| **Nelson–Siegel (`λ* = 2.56`)** | 4 | 0.9477 | 0.9470 | 9.28 | 7.74 |
| **1D Cubic (`ModDur`)** | 4 | 0.9445 | 0.9438 | 9.55 | 7.80 |
| **1D Cubic (`TTM`)** | 4 | 0.9265 | 0.9256 | 11.00 | 8.48 |
| **2D Quadratic Surface `(TTM, Coupon)`** | 6 | 0.9099 | 0.9083 | 12.17 | 8.57 |

*(Both Phase 4 BFGS surface fits converged cleanly with `success = True`, matching exact OLS SSE to `4.4e-16` / `9.8e-15`.)*

### C. Month-by-Month Cross-Sectional Splines (`Data_Exploration_and_Optimization_fixed.ipynb`, 190 months)
Fitting full-rank natural cubic splines **separately per month** (chronological pooling across 2010–2021 → 2022–2026 fails completely with `Test R² ≈ −10.4` due to the rate-hike regime shift):

| Monthly Model (5-fold CV avg, 190 months) | Avg RMSE (bp) | Avg MAE (bp) | Wins vs. `Spline(TTM)` |
|---|---:|---:|---:|
| `Spline(TTM)` | 4.11 | 3.17 | — |
| `Spline(TTM) + Coupon` | 3.92 | 3.04 | **155 / 190 months** |
| `Spline(ModDur)` | 3.81 | 2.77 | **122 / 190 months** |
| `Spline(TTM) + Spline(ModDur)`* | 2.69 | 1.99 | — |

*\*Note: `ModDur` depends mathematically on yield, so `TTM + ModDur` carries mechanical endogeneity when pricing yields directly.*

### D. Curve Pricing & Rich/Cheap Backtest (`Futures_DV01_and_Hedging_Backtest_fixed.ipynb`)
| Sample | Model | 5-Fold Held-Out MAE (bp) | Walk-Forward `t→t+1` MAE (bp) | Rich/Cheap Rank IC |
|---|---|---:|---:|---:|
| **2020** (12 months) | **Nelson–Siegel** | **2.05** | 12.73 | **0.026** |
| **2020** | Cubic (`ModDur`) | 2.75 | 13.10 | 0.016 |
| **2020** | Cubic (`TTM`) | 3.31 | 13.29 | −0.006 |
| **2020** | Reconstructed PCA + Huber | 5.32 | **9.67** | 0.019 |
| **2012–2026** (every 3rd mo) | **Nelson–Siegel** | **3.50** | **14.51** | **0.072** |
| **2012–2026** | Cubic (`ModDur`) | 5.27 | 15.23 | **0.072** |
| **2012–2026** | Cubic (`TTM`) | 6.21 | 15.50 | 0.064 |
| **2012–2026** | Reconstructed PCA + Huber | 12.57 | 15.35 | 0.034 |

### E. Treasury Futures DV01 & Hedging Effectiveness (Zero Look-Ahead)
Fixing `abs(ΔF / Δy)` with causal 12-month rolling OLS dramatically stabilizes DV01 and cuts hedge errors by **>2×**:

| Window | DV01 Method | Pooled Hedge Eff. (%) | Median Monthly VR (%) | Hedge Error MAE (bp) | Hedge Error RMSE (bp) |
|---|---|---:|---:|---:|---:|
| **2020** | Old `abs(ΔF / Δy)` | 78.99% | 69.35% | 6.73 | 8.45 |
| **2020** | **Fixed Causal 12m OLS** | **94.35%** | **96.54%** | **3.01** | **3.95** |
| **2013–2026** | Old `abs(ΔF / Δy)` | **−176.02%** | 62.38% | 14.67 | 19.63 |
| **2013–2026** | **Fixed Causal 12m OLS** | **+81.19%** | **87.61%** | **6.20** | **7.48** |

**Futures DV01 Stability (`2011–2026`, `$/contract`):**
- `ZT=F` (2Y): std `$457.50 → $7.61` (median `R² = 0.866`)
- `ZF=F` (5Y): std `$304.77 → $4.79` (median `R² = 0.920`)
- `ZN=F` (10Y): std `$869.04 → $9.05` (median `R² = 0.944`)
- `ZB=F` (30Y): std `$501.40 → $35.01` (median `R² = 0.926`)

### F. Bond-for-Bond Hedging: Maturity vs. Duration Matching (`Modeling_fixed.ipynb`, Non-Circular)
Matched-pair robustness (true `0.50Y` cap restores `389,431` previously dropped pairs: Relaxed `374,705 → 754,263` pairs, mean duration difference **`0.268 yr`**, max **`3.404 yr`**). Using exact **dirty-price DV01 hedge ratios** ($P_p D_p / P_h D_h$), realized next-month dirty repricing (including coupon carry & convexity), and non-parallel curve shocks:

| Strategy | Mean `|ΔTTM|` (yr) | Mean `|ΔDur|` (yr) | Twist +50bp MAE (%) | Butterfly +50bp MAE (%) | Realized Next-Mo MAE (%) | Realized RMSE (%) | Var. Removed (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Maturity Matching** | **0.067** | 0.254 | **0.0266** | **0.0698** | **0.0353** | **0.0644** | **99.88%** |
| Duration Matching | 0.370 | **0.038** | 0.1294 | 0.3210 | 0.0391 | 0.0693 | 99.86% |

**Bottom line:** While Duration Matching aligns first-order duration slightly closer on parallel shifts, it picks hedges **~1 year away in maturity** on the long end (`10–20y`: `0.973y`, `20+y`: `0.986y`). Under real curve twists and butterfly moves, **Maturity Matching outperforms Duration Matching overall (4.6–4.9× lower error on non-parallel shocks)**—meaning duration information is most valuable *alongside* maturity/key-rate matching rather than replacing it.

---

## 4. Repository Structure

```text
├── Dataset_clean.xlsx                              # 190 clean month-end snapshots (Act/Act analytics + flags)
├── Treasury_Futures_Data_fixed.xlsx                # Causal 12m rolling-OLS futures DV01 + comparison
├── Data_Exploration_fixed.ipynb                    # Unit-tested Act/Act bond math & snapshot EDA
├── Optimization_fixed.ipynb                        # NS, NSS, BFGS 2D surface, standardized PCA, 5-fold CV
├── Data_Exploration_and_Optimization_fixed.ipynb   # Chronological split, full-rank splines, cluster-robust OLS
├── Yield_Coupon_Duration_PCA_Huber_fixed.ipynb     # 3D->2D Huber rotation (Mode A/B, fair PCA, planarity)
├── Modeling_fixed.ipynb                            # Fixed Slide 10 table & non-circular realized P&L hedging
├── Futures_DV01_and_Hedging_Backtest_fixed.ipynb   # Zero-leakage 2020 & 2013-2026 curve/futures backtest
├── fixed_code/
│   ├── bond_math.py                                # Exact Act/Act ICMA pricing, duration, convexity, solver
│   ├── build_clean_datasets.py                     # Rebuilds Dataset_clean.xlsx & Treasury_Futures_Data_fixed.xlsx
│   ├── run_notebook.py                             # Headless Jupyter notebook executor
│   └── make_nb_*.py                                # Reproducible notebook generator scripts
├── rotation_outputs_fixed/
│   └── fitted_parameters_fixed.json                # Provenance export for 2026-09-30 rotation models
└── docs/
    ├── project_code_audit.md                       # Complete audit of original notebooks & datasets
    └── results_summary.md                          # Before-vs-after verification summary
```

## 5. Quick Start

```bash
pip install -r requirements.txt

# Optional: rebuild clean datasets from raw local Bloomberg/futures Excel files
python3 fixed_code/build_clean_datasets.py

# Execute any fixed notebook headlessly (saves outputs in place)
python3 fixed_code/run_notebook.py Data_Exploration_fixed.ipynb
```

*Note: Large raw Bloomberg snapshot folders and legacy unfixed binaries (`*.mp4`, `*.html`, `*.pptx`, `Dataset/`, original large workbooks) are excluded via `.gitignore`.*
