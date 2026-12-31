# Reconstructing the Yield Curve for Improved Hedging

Audited and remediated quantitative-finance codebase for US Treasury yield-curve reconstruction, duration/coupon analysis, PCA + Huber 3D rotation, and Treasury futures hedging (Dec 2010 – Sep 2026).

> **Note on data:** This repository tracks the cleaned analytical outputs (`Dataset_clean.xlsx`, `Treasury_Futures_Data_fixed.xlsx`), all fixed & executed notebooks, helper modules, and audit/results documentation. Large raw Bloomberg snapshot folders and legacy unfixed binaries are excluded via `.gitignore`.

## Key Fixes Implemented

1. **Exact Act/Act ICMA Bond Math (`fixed_code/bond_math.py`)**
   - Replaced 88% low-confidence CatBoost-imputed durations (`14,308` violations of `Duration ≤ TTM`) with exact closed-form semiannual US Treasury pricing, accrued interest, dirty price, Macaulay/Modified duration, convexity, and DV01 per `$100` par (`0` `Mac Dur > TTM` violations).
   - Fixed anchor-based coupon scheduling (eliminating February end-of-month clamping drift), added explicit `NaN`/maturity guards and negative-yield bracketing to the yield solver (`2.71e-11 pp` round-trip accuracy across 333 bonds).
2. **Clean Datasets (`Dataset_clean.xlsx`, `Treasury_Futures_Data_fixed.xlsx`)**
   - Excluded `100526.xlsx` (`2026-10-05`, the sole `"Mid price (solved)"` snapshot), flagged the 3 early month-end snapshots (`2011-09-23`, `2012-11-23`, `2021-06-23`), all `72` negative yields (including a 556 bp wide bid-ask quote artifact in `0721.xlsx`), and `1,131` wide-spread (`>20 bps`) quotes.
   - Replaced `abs(ΔF / Δy)` empirical futures DV01 (which flipped 8.7% wrong-sign moves and exploded to `$9,840/contract`) with causal 12-month rolling OLS DV01 (`ZN=F` std `$869.04 → $9.05`).
3. **Six Audited & Executed Notebooks**
   - `Data_Exploration_fixed.ipynb` — unit-tested bond math, fixed bid-ask spread sign `(Bid - Ask)*100`, no `pd.Timestamp.today()`, no STRIP mixing.
   - `Optimization_fixed.ipynb` — removed `+101`-day `Mod_Dur_Mid` copy-paste shift, bounded Nelson–Siegel (`λ* = 2.56`), regularized NSS (`5-fold CV MAE = 1.86 bp`), standardized Phase 4 BFGS with analytic gradient (`success = True`, SSE matches OLS to `4.4e-16`).
   - `Data_Exploration_and_Optimization_fixed.ipynb` — chronological `2010–2021 → 2022–2026` split, full-rank splines (`include_bias=False`), cluster-robust SEs by month, month-by-month 5-fold CV curves (`TTM 3.17 bp`, `ModDur 2.77 bp`, `TTM+Coupon 3.04 bp`).
   - `Yield_Coupon_Duration_PCA_Huber_fixed.ipynb` — clean `2026-09-30` `"Mid Yld"` snapshot, separates 85.8°-orthogonal Mode A vs Mode B minima, adds fair in-plane-rotated PCA comparator (beats Mode A on every held-out metric), exports provenance JSON.
   - `Modeling_fixed.ipynb` — fixes `Cell 38` `KeyError`, restores missing `389,431` pairs in `(0.25Y, 0.50Y]` for Slide 10's robustness table, replaces the `residual_after_hedging ≡ 0` tautology with realized next-month dirty repricing P&L and non-parallel curve shocks.
   - `Futures_DV01_and_Hedging_Backtest_fixed.ipynb` — rebuilds the zero-leakage 2020 & 2013–2026 backtests (2020 hedge error MAE `6.73 → 3.01 bp`, pooled hedge effectiveness `78.99% → 94.35%`; 2013–2026 `-176.02% → +81.19%`).

## Documentation
- [`docs/project_code_audit.md`](docs/project_code_audit.md) — full audit of every original notebook, HTML export, and dataset.
- [`docs/results_summary.md`](docs/results_summary.md) — complete before-vs-after quantitative results.

## Quick Start
```bash
pip install -r requirements.txt
# Regenerate datasets (requires raw Dataset/ MMYY.xlsx & Treasury Futures_Data.xlsx locally):
python3 fixed_code/build_clean_datasets.py
# Execute any notebook headlessly:
python3 fixed_code/run_notebook.py Data_Exploration_fixed.ipynb
```
