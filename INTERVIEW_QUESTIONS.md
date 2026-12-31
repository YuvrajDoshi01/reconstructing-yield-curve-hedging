# Interview Questions & Answers — Reconstructing the Yield Curve for Improved Hedging

A comprehensive prep sheet covering **fixed income, quantitative modeling, optimization, statistics/ML, data engineering, and critical self-reflection** questions an interviewer can ask about this project — grounded in the **exact audited, verified numbers** from this repository.

---

## 1. The 60-Second Elevator Pitch
> "I worked on a four-person NC State Financial Mathematics project studying whether modeling U.S. Treasury yields in 3D — `(Modified Duration, Coupon, Yield)` — and projecting onto an optimal 2D curve produces cleaner pricing and better interest-rate hedges than standard maturity-based curves. Across 190 monthly Bloomberg snapshots (Dec 2010 – Sep 2026, 55,652 clean bonds), I audited the full pipeline, uncovered and fixed several critical data and modeling flaws — including 88% ML-imputed durations, a bimodal 85.8°-orthogonal Huber optimization, a `101`-day date-calibration shift, a capped robustness table, and an exploding empirical futures DV01 (`abs(ΔF/Δy)`). After fixing everything with exact Act/Act ICMA bond math and zero-leakage validation, regularized NSS led pricing (`1.86 bp` CV MAE), causal 12-month rolling OLS futures DV01 cut 2020 hedge error from `6.73 bp` to `3.01 bp` (`94.35%` pooled effectiveness), and non-circular bond-matching showed Maturity Matching actually beats Duration Matching on curve twists and butterflies by `4.6–4.9×`."

---

## 2. Fixed Income & Bond Math Questions

**Q1. Why isn't maturity alone enough to characterize a bond's interest-rate risk?**
- Maturity only tells you when the *final* principal payment arrives; it ignores intermediate coupons. Two 10-year Treasuries with `0.625%` vs `4.5%` coupons have very different cash-flow timing and price sensitivity. Macaulay duration is the present-value-weighted average time to cash flows, and Modified duration measures the first-order percentage price sensitivity to yield changes (`−(1/P) dP/dy = MacDur / (1 + y/2)` for semiannual Treasuries).

**Q2. What is the exact relationship between Macaulay duration, Modified duration, and DV01? Watch the units!**
- When yield `y` is quoted in **percent** (e.g., `4.73%`), `ModDur = MacDur / (1 + y/200)` — *not* `1 + y/2`! (A classic unit bug in the original notebook.)
- `DV01` (dollar value of 1 bp per `$100` par) is `DirtyPrice × ModDur × 0.0001`. Using `ModDur` alone without `DirtyPrice` gives a *market-value* hedge ratio, not a *par-notional* hedge ratio.

**Q3. How did you handle day-count conventions and settlement dates?**
- U.S. Treasuries use **Actual/Actual ICMA** with `T+1` business-day settlement and semiannual coupon schedules anchored strictly to maturity. Early code mixed Act/Act ICMA discounting with `(cd − settle).days / 365.25` for duration (introducing up to `0.0046 yr` error) and mutated dates cumulatively backward (causing February clamping drift on `10/31` bonds). Anchoring `add_months(maturity, −6k)` and using `t_per = w + i` for both pricing and duration derivatives eliminated `Mac Dur > TTM` violations completely (`304 → 0`) and achieved `2.71e-11 pp` round-trip accuracy.

**Q4. Why did Bloomberg's `BVAL Bid Dur` differ from your computed Modified Duration by up to `0.45 yr` on long bonds like `US912810SN90`?**
- Our Act/Act ICMA formula reproduces Street flat-YTM Modified Duration exactly (median difference **`+0.00002 yr`** on `2025-08-29`). The gap correlates strongly with `(Dirty Price − 100)` (`r = +0.856` on `2025-08-29`) because Bloomberg `BVAL Bid Dur` reflects effective/curve duration under a par-curve shift, whereas Street Modified Duration perturbs a flat bond-specific YTM. On a deep-discount 25Y `1.25%` coupon bond trading around `47.5` on an upward-sloping curve, effective duration is ~`0.45 yr` longer than flat-YTM Modified Duration.

**Q5. Why did you exclude `72` negative-yield rows when U.S. Treasuries had near-zero rates in 2020–2021?**
- Checking the raw Bloomberg bid/ask quotes revealed extreme stale/illiquid quote noise right before maturity. For example, `US912810EK08` (`2021-07-30`, 13 days to maturity) printed `BVAL Mid Yld = −2.49%` only because `Ask = −5.28%` and `Bid = +0.28%` — a **556 bps** wide bid-ask spread! Filtering `TTM ≥ 0.25 yr` and `|Bid − Ask| ≤ 20 bps` removes those artifacts systematically instead of arbitrarily hardcoding yield cutoffs.

**Q6. What is the conceptual problem with `abs(ΔF / Δy)` as a futures DV01 proxy, and how did you fix it?**
- Three flaws: (1) taking `abs()` hides **wrong-sign** moves (when futures and yields move in the same direction due to rolls/basis — **65 / 748 = 8.7%** of months!); (2) dividing by tiny `|Δy| < 1 bp` blows up DV01 (up to **`$9,840/contract`** on `ZN=F`, when true 10Y futures DV01 is ~`$70–$85`); (3) unadjusted Yahoo Finance roll jumps create massive spikes (e.g., `ZB=F` `2015-03` = `$3,169`).
- **Fix:** Causal 12-month rolling OLS (`ΔF = α + βΔy`, strictly lagged `t−12..t−1`, signed `β`, excluding `>5 MAD` roll jumps), giving `DV01 = −β × 0.01 × ($/pt)`. That cut `ZN=F` DV01 std from **`$869.04 → $9.05`** (`median R² = 0.944`) and improved 2020 pooled hedge effectiveness from **`78.99% → 94.35%`** (`MAE 6.73 → 3.01 bp`).
- **Next step for production:** Yahoo Finance continuous futures still lack delivery/CTD/conversion-factor data; true futures DV01 requires `DV01_CTD / CF_CTD` adjusted for the quality/timing option.

**Q7. Why did Maturity Matching beat Duration Matching on realized next-month P&L in `Modeling_fixed.ipynb`?**
- Matching purely on `|D_p − D_h|` pairs long bonds with hedge bonds nearly **1 year away in maturity** (`0.973 yr` in 10–20Y, `0.986 yr` in 20+Y). While that slightly improves first-order parallel sensitivity, real yield-curve moves include slope twists and butterfly curvature. On a `+50 bp` steepener twist or butterfly shock, Maturity Matching cut error by **4.6–4.9×** (`0.027%` vs `0.129%`, `0.070%` vs `0.321%`) and won overall on realized next-month dirty repricing P&L (`MAE 0.0353%` vs `0.0391%`). In practice, desks hedge **both** duration and key-rate/maturity buckets (or PCA factor loadings).

---

## 3. Optimization, Geometry & Math Questions

**Q8. Why must you standardize `(ModDur, Coupon, Yield)` before PCA or 3D rotation?**
- Euclidean distances are not unit-invariant. In raw units, `Var(TTM)/Var(Yield)` can exceed **`250×`** (`11.3` yr² vs `0.045` %²). Unscaled PCA/SVD treats yield variance as rounding noise and reports a fake **`99.2%–99.7%`** PC1 explained variance dominated purely by time units. After z-scoring, standardized PCA yields `[95.7%, 3.8%, 0.5%]`.

**Q9. How does your 3D-to-2D rotation ensure a valid rotation (not a reflection)?**
- We enforce `R ∈ SO(3)`: `Rᵀ R = I₃` and `det(R) = +1`. After SVD, if `det(Vᵀ) = −1`, we negate the last row (the discarded normal `w`). In the joint optimizer we parameterize rotations with **Rodrigues rotation vectors** (`scipy.spatial.transform.Rotation.from_rotvec`), which map unconstrained ℝ³ vectors onto `SO(3)`. *Caveat:* `rotvec` has a branch cut at `‖θ‖ = π` (and our fitted angle sat at `−178.29°`), so Lie-algebra incremental updates or unit quaternions are cleaner for continuous tracking.

**Q10. What is the bimodal (Mode A vs. Mode B) failure you discovered in the Huber objective?**
- Our objective gives equal weight (`λ = 1.0`) to the in-plane curve residual `v − p(u)` and the discarded axis `w`, with Huber loss turning linear beyond `δ = 0.15`. That creates **two nearly orthogonal local minima (`85.84°` apart)** within `~0.6%–5.2%` of each other:
  - **Mode A (PCA-like):** keeps `Duration` and `Coupon` in the plane; discards the `D–Y` residual (`yield MAE ≈ 5.7–7.9 bp`).
  - **Mode B (Coupon-discarded):** keeps the `Duration–Yield` curve in `(u, v)`; dumps all of `Coupon` into `w` (`yield MAE ≈ 4.0–4.9 bp`, `coupon MAE ≈ 0.91 pp`, virtually equal to guessing the mean coupon `0.914 pp`).
- On the original `2026-10-05` snapshot, the full snapshot picked **Mode A (`0.1095`)** while held-out split 501 flipped to **Mode B (`4.93 bp`)** — accidentally mixing two orthogonal models in one summary! Separating the two modes and reporting them honestly eliminated that bug.

**Q11. Why did `Fair PCA + Huber Cubic` beat `Full 3-Axis Rotation (Mode A)` out of sample?**
- The original code unfairly locked PCA to `(PC1, PC2)` while giving the full model 6 in-plane rotation starts. Once PCA gets the same in-plane rotation angle `φ` to align the asymmetric cubic `v = p(u)`, **Fair PCA beat Full Mode A on every held-out metric** across 5 splits (`Yield MAE 7.20 vs 7.91 bp`, `Recon RMSE 0.6177 vs 0.6194`, `Coupon MAE 0.791 vs 0.798 pp`). Full 3-axis optimization adds 2 extra plane-tilt degrees of freedom that slightly overfit the sample.

**Q12. How did Huber loss perform compared to L2 (OLS) and industry methods (NS, NSS, splines)?**
- **vs. L2 (OLS) on the exact same curve/plane:** Huber consistently lowers **MAE** on 1D curves (`TTM Cubic`: `8.48 → 7.57 bp`; `ModDur Cubic`: `7.80 → 7.37 bp`) at a slight RMSE tradeoff (`11.00 → 11.73 bp`), and improves **both MAE and RMSE** when raw outliers are present (`2021-07` w/ `−2.49%` quote on PCA plane: `MAE 11.75 → 11.06 bp`, `RMSE 18.03 → 17.31 bp`). On already-clean data (`2026-09-30`), L2 and Huber are virtually tied (`5.81` vs `5.99 bp`).
- **vs. Industry models (`NSS`, `NS`, `Splines`):** The bottleneck is the **functional basis**, not the loss function. On `2026-09-30`, regularized **NSS** achieves **`1.86 bp` 5-fold CV MAE** vs **`7.20 bp`** (Fair PCA Mode A) / **`4.09 bp`** (Mode B) — because a single rotated cubic polynomial cannot bend flexibly enough across the belly, short end, and 30Y wing. Huber loss works *best* when combined with a flexible industry basis (e.g., **Huber-loss NSS** or **Huber-weighted smoothing splines**).

**Q13. Why did Nelson–Siegel originally explode to `β₀ = +41.89%` at `λ* = 50.0`?**
- As `λ → ∞`, the NS loadings `(1, f₁(t/λ), f₂(t/λ))` degenerate into near-collinear linear functions `(1, 1 − x/2, x/2)`. On a sparse `n=27` sample covering only `2.7–17.2 yr`, no interior minimum existed, so unconstrained search pushed `λ*` straight to the artificial bound `50.0` with huge offsetting betas (`+41.89, −37.35, −35.29`). Bounding `λ ∈ [0.25, 8.0]` with multi-start L-BFGS-B gave a well-behaved interior optimum (`λ* = 2.56, RMSE = 9.21 bp`), and adding Svensson's second hump (`NSS` with tiny ridge regularization) dropped error to **`2.76 bp` RMSE / `1.86 bp` CV MAE**.

**Q14. Why did the BFGS surface optimizer fail with `success = False` in the original notebook?**
- Three classic numerical causes: (1) unscaled quadratic design `[1, T, D, T², TD, D²]` had condition number `~2,340`; (2) no analytic gradient was supplied; (3) `gtol = 1e-12` demanded accuracy tighter than finite-difference precision (`~1e-8`). Standardizing `(T, D)` (`Cond. No. 2,340 → 126`) and supplying the exact analytic Jacobian (`2 Xᵀ(Xp − y)`) achieved **`success = True`** matching closed-form OLS SSE to **`4.44e-16`**.

---

## 4. Statistics, Validation & Data-Leakage Questions

**Q15. Explain every type of data leakage / statistical flaw you caught in this project.**
1. **Random panel split + Month Fixed Effects (`R² = 0.884` illusion):** Splitting `1,108 ISINs × 189 months` randomly puts 80% of every month in train, so `C(Month)` estimates exact test-month intercepts from contemporaneous bonds (in-period interpolation, useless for forecasting!). Under a chronological `2010–2021 → 2022–2026` split, static pooled models score `Test R² ≈ −10.4`.
2. **Endogeneity (target leakage):** Duration is a decreasing function of yield (`∂D/∂y < 0`), so predicting yield from duration leaks the target (and coupon leaks historical issuance regime). That's why pooled Random Forest jumped `+0.46 R²` without a `Month` column.
3. **Rank-deficient splines:** `patsy.cr(x, df=4)` sums to `1`, so adding an OLS intercept yielded `Cond. No. ≈ 1.8e+16` and non-identifiable coefficients/p-values.
4. **Nonrobust SEs & shuffled Durbin–Watson:** I.i.d. SEs on a panel severely inflate t-stats (`F = 80.8, p = 0.0` for a `0.055 bps` effect!), and `DW ≈ 1.99` after `train_test_split` shuffling is meaningless. Replaced with CR1 cluster-robust SEs by Month.
5. **Tautological & circular evaluation:** `D_p − (D_p / D_h) D_h ≡ 0` measures float64 rounding noise (`6.6e-19`), not hedge effectiveness; evaluating Duration Matching on `|D_p − D_h|` is circular.
6. **Silent pre-filter bug (Slide 10):** Pre-filtering `bond_pairs` to `0.25Y` silently capped the `"Relaxed (0.50Y)"` robustness check, dropping **`389,431` pairs**.

**Q16. Why shouldn't you use CatBoost to impute missing Treasury durations?**
- Tree models cannot extrapolate out of distribution. Training on 20 high-rate months (`2025–2026`) and predicting 14 years back across ZIRP/COVID regimes broke fundamental bond invariants (`14,308` rows had `Duration > TTM`, and 30Y bonds got `11.4 yr` instead of `~19+ yr`). **Rule of thumb:** *never use ML to approximate a known closed-form financial formula.*

**Q17. What does `Planarity = 72.6%` during peak inversion (`2024-07-31`) tell you financially?**
- When the curve is sharply inverted and volatile, coupon/issuance-vintage dispersion across bonds widens relative to the main slope, so standardized `(ModDur, Coupon, Yield)` stops lying on a flat 2D sheet (`27.4%` of variance sits orthogonal to the best plane). A 2D projection loses real information precisely in the stress regimes where risk managers care most.

**Q18. Why was `Mean_Monthly_VR_pct` negative (`−159.7%`) in 2020 even though `Pooled_Hedge_Eff_pct` was `94.35%`?**
- Two quiet months (`2020-06` and `2020-09`) had tiny unhedged bond moves (`$0.20` and `$0.45` RMS) while unadjusted Yahoo Finance contract rolls created `$0.95` and `$1.03` hedged errors (`VR = −2,194%` and `−413%`). Averaging per-month ratios explodes on small denominators. **Pooled variance removed** (`1 − Σe² / Σu²`) and **median monthly VR (`96.54%`)** are the proper metrics.

---

## 5. Behavioral / "What Would You Do Differently?" Questions

**Q19. If you had 3 more months on this project, what would you build next?**
1. Replace Yahoo Finance continuous futures with **exchange/Bloomberg contract-specific CTD DV01 and conversion factors** to eliminate roll noise.
2. Combine **Huber loss with flexible industry curve bases** (NSS, monotone I-splines, or key-rate B-splines) and directly **optimize pricing / realized P&L hedge error** inside the objective rather than geometric orthogonal distance.
3. Add **convexity hedging** and **multi-factor PCA / key-rate hedges** (level, slope, curvature — directly addressing why single-bond Duration Matching lost on twists/butterflies).
4. Use **dirty-price-weighted / bid-ask-inverse liquidity weights** (`1 / spread`) instead of equal weighting every Treasury bond.

**Q20. Tell me about a time your code gave a "good" number that turned out to be wrong.**
- Perfect showcase story: our original notebook reported **`4.93 bp` held-out MAE**, **`R² = 0.884`**, and **`0.0` residual after hedging**. Auditing the code revealed *all three* were illusions: `4.93 bp` mixed two 85°-orthogonal modes on the single solved-price date (`2026-10-05`), `R² = 0.884` leaked test-month intercepts through random splitting, and `0.0` residual was an algebraic tautology (`D_p − (D_p/D_h) D_h ≡ 0`). I built a reproducible audit, fixed every flaw from first principles, and reported the true, unvarnished benchmarks instead. Interviewers **love** that kind of intellectual honesty and debugging rigor.
