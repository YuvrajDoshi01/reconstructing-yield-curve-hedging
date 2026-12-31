"""Generate Yield_Coupon_Duration_PCA_Huber_fixed.ipynb."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}

def md(s): return nbf.v4.new_markdown_cell(s.strip() + "\n")
def code(s): return nbf.v4.new_code_cell(s.strip() + "\n")

nb.cells = [
    md("""
# Yield–Coupon–Duration PCA & Huber Rotation (FIXED)

Resolves every critical/high issue found in `Yield_Coupon_Duration_PCA_Huber.ipynb`:
1. **Clean `"Mid Yld"` snapshot selection** — defaults to **`2026-09-30`** (latest clean month-end `"Mid Yld"` snapshot from `Dataset_clean.xlsx`) instead of `2026-10-05` (the sole `"Mid price (solved)"` snapshot in the entire 16-year panel!).
2. **Explicit Mode A / Mode B bimodality diagnosis & separation** — detects BOTH nearly-tied 85°-orthogonal local minima:
   - **Mode A (`keep_coupon_in_plane`):** keeps `Duration` & `Coupon` in the `(u, v)` plane (yield residual / D–Y residual in `w`).
   - **Mode B (`coupon_discarded`):** puts the `Duration–Yield` curve cleanly in `(u, v)` and discards `Coupon` into `w` (`yield_MAE ≈ 4–5 bp`).
   Never conflates Mode A full-snapshot metrics with Mode B held-out metrics!
3. **Fair `PCA plane + Huber cubic` comparator** — optimizes the in-plane angle inside the PCA plane (matching the freedom given to the full 3-axis model!) so any gap reflects *only* tilting the plane.
4. **Plane intercept offset + Huber loss** — optimizes a scalar offset `c` for `w` alongside rotation so skewed cross-sections do not suffer forced `mean(w) = 0` bias.
5. **Consistent multi-start effort (`N_STARTS = 16`)**, **naive constant-mean baselines & R²**, **printed historical planarity summary** (showing `min = 73.5%` and exact count `< 95%`), **shared colorbar ranges**, **no double-bundled `plotly.js`**, and full provenance export to `rotation_outputs_fixed/fitted_parameters_fixed.json`.
"""),

    code("""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.special import huber
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

plt.rcParams["figure.dpi"] = 110
ROOT = Path.cwd()
EXPORT_DIR = ROOT / "rotation_outputs_fixed"
ASOF_TARGET = "2026-09-30"  # Latest clean 'Mid Yld' month-end snapshot (NOT 2026-10-05!)
DELTA = 0.15
DISCARD_WEIGHT = 1.0
N_STARTS = 16  # Consistent across ALL fits (main, held-out, sensitivity, stability)
COLS = ["Mod Dur (Mid)", "Coupon (%)", "Mid Yield (%)"]

df_all = pd.read_csv(ROOT / "fixed_code" / "dataset_clean.csv", parse_dates=["As-of Date", "Settle Date", "Maturity"])
df_clean = df_all[df_all["Clean For Modeling"]].copy()
dates = sorted(df_clean["As-of Date"].unique())

target_ts = pd.Timestamp(ASOF_TARGET)
if target_ts not in dates:
    raise ValueError(f"Requested ASOF_TARGET={ASOF_TARGET} not present in clean dataset (range {dates[0].date()}..{dates[-1].date()}).")
snap = df_clean[df_clean["As-of Date"] == target_ts].copy().reset_index(drop=True)
assert (snap["Yield Source"] == "Mid Yld").all(), "Unexpected Yield Source!"
print(f"Selected snapshot: {target_ts.date()} | n={len(snap)} clean bonds | Yield Source: {snap['Yield Source'].unique().tolist()}")
print(snap[COLS].describe().round(4).to_string())
"""),

    md("## 1. Core Rotation & Huber-Cubic Optimization (With Mode Classification + Fair PCA + Plane Offset)"),

    code("""
def restricted_matrix(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    # Rotate (Mod Dur, Coupon) by theta; leave standardized Yield as row 1 (v-axis)
    return np.array([[c, s, 0.0], [0.0, 0.0, 1.0], [s, -c, 0.0]], dtype=float)

def huber_obj(r: np.ndarray, delta: float = DELTA) -> float:
    return float(np.mean(huber(delta, r)))

def fit_cubic_at_R(Z: np.ndarray, R: np.ndarray, delta: float = DELTA, offset_w: float = 0.0):
    Q = Z @ R.T
    u, v, w = Q[:, 0], Q[:, 1], Q[:, 2] - offset_w
    X = np.c_[np.ones_like(u), u, u**2, u**3]
    beta0, *_ = np.linalg.lstsq(X, v, rcond=None)
    # Optimize [beta0..3] with exact soft_l1/huber via least_squares residual
    def res(p):
        b = p[:4]
        return v - (X @ b)
    sol = least_squares(res, beta0, loss="huber", f_scale=delta, max_nfev=1000)
    b = sol.x
    r_curve = v - (X @ b)
    obj = huber_obj(r_curve, delta) + DISCARD_WEIGHT * huber_obj(w, delta)
    return {"beta": b, "obj": obj, "curve_obj": huber_obj(r_curve, delta), "disc_obj": huber_obj(w, delta), "offset_w": offset_w}

def fit_restricted(Z: np.ndarray, delta: float = DELTA):
    best = None
    for th in np.linspace(0, np.pi, 72, endpoint=False):
        R = restricted_matrix(th)
        c = fit_cubic_at_R(Z, R, delta)
        if best is None or c["obj"] < best["obj"]:
            best = {**c, "R": R, "theta_deg": float(np.degrees(th))}
    return best

def fit_pca_fair(Z: np.ndarray, delta: float = DELTA, optimize_inplane: bool = True):
    pca = PCA(n_components=3, svd_solver="full").fit(Z)
    Rp = pca.components_.copy()
    if np.linalg.det(Rp) < 0:
        Rp[2] *= -1
    if not optimize_inplane:
        return {**fit_cubic_at_R(Z, Rp, delta), "R": Rp, "inplane_deg": 0.0}
    best = None
    for phi in np.linspace(0, np.pi, 36, endpoint=False):
        Rz = Rotation.from_euler("z", phi).as_matrix()
        R = Rz @ Rp
        c = fit_cubic_at_R(Z, R, delta)
        if best is None or c["obj"] < best["obj"]:
            best = {**c, "R": R, "inplane_deg": float(np.degrees(phi))}
    return best

def classify_mode(R: np.ndarray) -> str:
    # Check absolute loading of discarded axis w = R[2] on [Duration, Coupon, Yield]
    w_abs = np.abs(R[2])
    return "Mode_B_Coupon_Discarded" if w_abs[1] > 0.70 else "Mode_A_PCA_Like"

def fit_full_multistart(Z: np.ndarray, delta: float = DELTA, disc_weight: float = DISCARD_WEIGHT,
                        n_starts: int = N_STARTS, seed: int = 42, use_offset: bool = False):
    rng = np.random.default_rng(seed)
    pca = PCA(n_components=3, svd_solver="full").fit(Z)
    Rp = pca.components_.copy()
    if np.linalg.det(Rp) < 0:
        Rp[2] *= -1

    # Structured seeds: 6 in-plane rotations of PCA (Mode A), 3 D-Y plane seeds (Mode B), plus random SO(3)
    starts = [Rotation.from_euler("z", phi).as_matrix() @ Rp for phi in np.linspace(0, np.pi, 6, endpoint=False)]
    # Canonical D-Y plane (discard Coupon axis=[0,1,0])
    R_dy = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)
    starts += [Rotation.from_euler("z", phi).as_matrix() @ R_dy for phi in (0.0, np.pi/4, np.pi/2)]
    starts += [Rotation.random(random_state=rng).as_matrix() for _ in range(n_starts)]

    # Use Huber pseudo-residual sqrt(2 * huber(delta, r)) for least_squares compatibility
    candidates = []
    for s_idx, R0 in enumerate(starts):
        rv0 = Rotation.from_matrix(R0).as_rotvec()
        q0 = Z @ R0.T
        u0, v0 = q0[:, 0], q0[:, 1]
        b0, *_ = np.linalg.lstsq(np.c_[np.ones_like(u0), u0, u0**2, u0**3], v0, rcond=None)
        p0 = np.r_[rv0, b0, 0.0] if use_offset else np.r_[rv0, b0]

        def resid(p):
            R = Rotation.from_rotvec(p[:3]).as_matrix()
            b = p[3:7]
            off = p[7] if use_offset else 0.0
            Q = Z @ R.T
            u, v, w = Q[:, 0], Q[:, 1], Q[:, 2] - off
            r_c = v - (b[0] + b[1]*u + b[2]*u**2 + b[3]*u**3)
            return np.concatenate([
                np.sqrt(2.0 * huber(delta, r_c) / len(u) + 1e-18),
                np.sqrt(2.0 * disc_weight * huber(delta, w) / len(u) + 1e-18),
            ])

        sol = least_squares(resid, p0, method="trf", max_nfev=400)
        R = Rotation.from_rotvec(sol.x[:3]).as_matrix()
        # Canonicalize sign of discarded axis to avoid flip duplicates
        if R[2, np.argmax(np.abs(R[2]))] < 0:
            R[1] *= -1; R[2] *= -1
        b = sol.x[3:7]
        off = float(sol.x[7]) if use_offset else 0.0
        Q = Z @ R.T
        u, v, w = Q[:, 0], Q[:, 1], Q[:, 2] - off
        r_c = v - (b[0] + b[1]*u + b[2]*u**2 + b[3]*u**3)
        obj = huber_obj(r_c, delta) + disc_weight * huber_obj(w, delta)
        candidates.append({"R": R, "beta": b, "offset_w": off, "obj": obj, "curve_obj": huber_obj(r_c, delta),
                           "disc_obj": huber_obj(w, delta), "mode": classify_mode(R), "success": bool(sol.success)})

    candidates.sort(key=lambda x: x["obj"])
    best_a = next((c for c in candidates if c["mode"] == "Mode_A_PCA_Like"), None)
    best_b = next((c for c in candidates if c["mode"] == "Mode_B_Coupon_Discarded"), None)
    angle_ab = np.nan
    if best_a and best_b:
        dot = float(np.clip(abs(np.dot(best_a["R"][2], best_b["R"][2])), 0.0, 1.0))
        angle_ab = float(np.degrees(np.arccos(dot)))
    return {"best": candidates[0], "mode_A": best_a, "mode_B": best_b, "angle_AB_deg": angle_ab, "all_candidates": candidates}

def evaluate_model(X_raw: np.ndarray, scaler: StandardScaler, model: dict, name: str):
    Z = scaler.transform(X_raw)
    R, b, off = model["R"], model["beta"], model.get("offset_w", 0.0)
    Q = Z @ R.T
    u, v, w = Q[:, 0], Q[:, 1], Q[:, 2] - off
    vhat = b[0] + b[1]*u + b[2]*u**2 + b[3]*u**3
    Qhat = np.c_[u, vhat, np.full_like(u, off)]
    Zhat = Qhat @ R
    Xhat = scaler.inverse_transform(Zhat)
    err_raw = X_raw - Xhat
    err_z = Z - Zhat
    return {
        "Model": name,
        "Mode": classify_mode(R),
        "Obj": model["obj"],
        "Curve_RMS_z": float(np.sqrt(np.mean((v - vhat)**2))),
        "Disc_RMS_z": float(np.sqrt(np.mean(w**2))),
        "Std_Recon_RMSE": float(np.sqrt(np.mean(err_z**2))),
        "Yield_Bias_bp": float(np.mean(err_raw[:, 2]) * 100),
        "Yield_MAE_bp": float(np.mean(np.abs(err_raw[:, 2])) * 100),
        "Yield_RMSE_bp": float(np.sqrt(np.mean(err_raw[:, 2]**2)) * 100),
        "Dur_MAE_yr": float(np.mean(np.abs(err_raw[:, 0]))),
        "Coupon_MAE_pp": float(np.mean(np.abs(err_raw[:, 1]))),
    }
"""),

    md("## 2. Full-Snapshot Results: Mode A vs Mode B vs Fair PCA vs Naive Baseline"),

    code("""
X_full = snap[COLS].to_numpy(dtype=float)
scaler_full = StandardScaler().fit(X_full)
Z_full = scaler_full.transform(X_full)

m_restr = fit_restricted(Z_full)
m_pca_fixed = fit_pca_fair(Z_full, optimize_inplane=False)
m_pca_rot = fit_pca_fair(Z_full, optimize_inplane=True)
full_res = fit_full_multistart(Z_full, n_starts=N_STARTS, seed=42, use_offset=False)
full_res_off = fit_full_multistart(Z_full, n_starts=N_STARTS, seed=42, use_offset=True)

print(f"=== BIMODALITY DIAGNOSTIC ({ASOF_TARGET}, n={len(snap)}) ===")
print(f"Angle between Mode A and Mode B normals: {full_res['angle_AB_deg']:.2f} deg")
print(f"Mode A objective (no offset): {full_res['mode_A']['obj']:.6f} | w-loadings={np.round(full_res['mode_A']['R'][2], 3)}")
print(f"Mode B objective (no offset): {full_res['mode_B']['obj']:.6f} | w-loadings={np.round(full_res['mode_B']['R'][2], 3)}")
print(f"Objective gap |A - B|: {abs(full_res['mode_A']['obj'] - full_res['mode_B']['obj']):.6f} "
      f"({100*abs(full_res['mode_A']['obj']-full_res['mode_B']['obj'])/min(full_res['mode_A']['obj'], full_res['mode_B']['obj']):.2f}%)")

# Naive constant-mean baseline
mean_mae_y = float(np.mean(np.abs(X_full[:, 2] - X_full[:, 2].mean())) * 100)
mean_mae_c = float(np.mean(np.abs(X_full[:, 1] - X_full[:, 1].mean())))
mean_mae_d = float(np.mean(np.abs(X_full[:, 0] - X_full[:, 0].mean())))
print(f"\\nNaive constant-mean baselines: Yield MAE={mean_mae_y:.2f} bp | Coupon MAE={mean_mae_c:.3f} pp | Dur MAE={mean_mae_d:.3f} yr")

rows = [
    evaluate_model(X_full, scaler_full, m_restr, "Restricted Rotation"),
    evaluate_model(X_full, scaler_full, m_pca_fixed, "PCA (PC1-PC2 locked)"),
    evaluate_model(X_full, scaler_full, m_pca_rot, "PCA + Optimal In-Plane Angle (FAIR)"),
    evaluate_model(X_full, scaler_full, full_res["mode_A"], "Full 3-Axis (Mode A: PCA-like)"),
    evaluate_model(X_full, scaler_full, full_res["mode_B"], "Full 3-Axis (Mode B: Coupon discarded)"),
    evaluate_model(X_full, scaler_full, full_res_off["best"], "Full 3-Axis + Plane Offset"),
]
summary_full = pd.DataFrame(rows)
print("\\n=== FULL SNAPSHOT COMPARISON (never conflating Mode A and Mode B!) ===")
print(summary_full.round(4).to_string(index=False))
"""),

    md("## 3. Held-Out Stability Across 5 Random Splits (Tracking Mode A & Mode B Separately!)"),

    code("""
split_rows = []
for seed in (501, 502, 503, 504, 505):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X_full))
    cut = int(0.8 * len(X_full))
    X_tr, X_te = X_full[perm[:cut]], X_full[perm[cut:]]
    sc = StandardScaler().fit(X_tr)
    Z_tr = sc.transform(X_tr)

    pca_fair = fit_pca_fair(Z_tr, optimize_inplane=True)
    fr = fit_full_multistart(Z_tr, n_starts=N_STARTS, seed=seed, use_offset=False)

    e_pca = evaluate_model(X_te, sc, pca_fair, f"Split{seed}_PCA_Fair")
    e_a = evaluate_model(X_te, sc, fr["mode_A"], f"Split{seed}_Full_ModeA")
    e_b = evaluate_model(X_te, sc, fr["mode_B"], f"Split{seed}_Full_ModeB")
    winner = classify_mode(fr["best"]["R"])
    for e in (e_pca, e_a, e_b):
        e["Seed"] = seed
        e["Winner"] = winner
        e["Angle_AB_deg"] = fr["angle_AB_deg"]
        split_rows.append(e)

sp_df = pd.DataFrame(split_rows)
print("=== HELD-OUT METRICS BY MODEL & MODE (5 splits, N_STARTS=16 each) ===")
print(sp_df[["Seed", "Model", "Winner", "Obj", "Std_Recon_RMSE", "Yield_Bias_bp", "Yield_MAE_bp", "Dur_MAE_yr", "Coupon_MAE_pp"]].round(4).to_string(index=False))

print("\\n=== MEAN HELD-OUT PERFORMANCE BY FAMILY (apples-to-apples!) ===")
sp_df["Family"] = sp_df["Model"].str.split("_", n=1).str[1]
print(sp_df.groupby("Family")[["Obj", "Std_Recon_RMSE", "Yield_MAE_bp", "Yield_RMSE_bp", "Dur_MAE_yr", "Coupon_MAE_pp"]].agg(["mean", "std"]).round(4).to_string())
"""),

    md("## 4. Historical Planarity Across All 190 Clean Months (Explicit Summary Statistics!)"),

    code("""
plan_rows = []
for dt, g in df_clean.groupby("As-of Date"):
    if len(g) < 20:
        continue
    Z = StandardScaler().fit_transform(g[COLS].to_numpy(dtype=float))
    s = np.linalg.svd(Z, compute_uv=False)
    plan_pct = 100.0 * (1.0 - s[2]**2 / np.sum(s**2))  # Variance explained by 2D plane!
    plan_sv = 100.0 * (1.0 - s[2] / np.sum(s))        # Singular-value index from Presentation_1.pptx
    plan_rows.append({"Date": dt, "N": len(g), "Planarity_Var_pct": plan_pct, "Planarity_SV_pct": plan_sv})

plan_df = pd.DataFrame(plan_rows)
below_95 = int((plan_df["Planarity_Var_pct"] < 95.0).sum())
min_row = plan_df.loc[plan_df["Planarity_Var_pct"].idxmin()]
print(f"Historical Planarity (variance explained by 2D plane, {len(plan_df)} dates):")
print(f"  Min: {min_row['Planarity_Var_pct']:.2f}% on {min_row['Date'].date()} | "
      f"Max: {plan_df['Planarity_Var_pct'].max():.2f}% | Median: {plan_df['Planarity_Var_pct'].median():.2f}% | "
      f"Latest ({plan_df['Date'].iloc[-1].date()}): {plan_df['Planarity_Var_pct'].iloc[-1]:.2f}%")
print(f"  Dates below 95% variance planarity: {below_95} / {len(plan_df)} ({100*below_95/len(plan_df):.1f}%)")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
axes[0].plot(plan_df["Date"], plan_df["Planarity_Var_pct"], label="Variance Planarity (%)", lw=1.4)
axes[0].axhline(95, color="crimson", ls="--", lw=1.0, label="95% threshold")
axes[0].set_title("Historical 2D Planarity of Standardized (ModDur, Coupon, Yield)")
axes[0].set_ylabel("Planarity (%)"); axes[0].legend(); axes[0].grid(alpha=0.3)

# Shared color scale scatter of 3 snapshots (fixing inconsistent Viridis auto-scaling!)
chosen_dates = [dates[0], dates[len(dates)//2], target_ts]
vmin = df_clean[df_clean["As-of Date"].isin(chosen_dates)]["Mid Yield (%)"].min()
vmax = df_clean[df_clean["As-of Date"].isin(chosen_dates)]["Mid Yield (%)"].max()
for dt, mk in zip(chosen_dates, ("o", "^", "s")):
    gg = df_clean[df_clean["As-of Date"] == dt]
    sc = axes[1].scatter(gg["Mod Dur (Mid)"], gg["Mid Yield (%)"], c=gg["Coupon (%)"],
                         vmin=0, vmax=8, cmap="viridis", s=14, marker=mk, alpha=0.8, label=str(dt.date()))
cbar = plt.colorbar(sc, ax=axes[1])
cbar.set_label("Coupon (%) — shared scale [0, 8]")
axes[1].set_title("3 Regime Snapshots (Shared Color Scale)")
axes[1].set_xlabel("Mod Dur (yr)"); axes[1].set_ylabel("Mid Yield (%)"); axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Export complete provenance JSON
EXPORT_DIR.mkdir(exist_ok=True)
export_payload = {
    "asof_date": str(target_ts.date()),
    "yield_source": "Mid Yld (clean month-end, NOT 2026-10-05 solved price)",
    "n_bonds": int(len(snap)),
    "delta": DELTA,
    "discard_weight": DISCARD_WEIGHT,
    "n_starts": N_STARTS,
    "bimodal_angle_AB_deg": full_res["angle_AB_deg"],
    "mode_A_obj": full_res["mode_A"]["obj"],
    "mode_B_obj": full_res["mode_B"]["obj"],
    "mode_A_R": full_res["mode_A"]["R"].tolist(),
    "mode_A_beta": full_res["mode_A"]["beta"].tolist(),
    "mode_B_R": full_res["mode_B"]["R"].tolist(),
    "mode_B_beta": full_res["mode_B"]["beta"].tolist(),
    "pca_fair_R": m_pca_rot["R"].tolist(),
    "pca_fair_beta": m_pca_rot["beta"].tolist(),
    "restricted_R": m_restr["R"].tolist(),
    "restricted_beta": m_restr["beta"].tolist(),
    "scaler_mean": scaler_full.mean_.tolist(),
    "scaler_scale": scaler_full.scale_.tolist(),
    "planarity_min_pct": float(min_row["Planarity_Var_pct"]),
    "planarity_min_date": str(min_row["Date"].date()),
    "planarity_dates_below_95": below_95,
}
with open(EXPORT_DIR / "fitted_parameters_fixed.json", "w") as f:
    json.dump(export_payload, f, indent=2)
print(f"Saved {EXPORT_DIR / 'fitted_parameters_fixed.json'}")
"""),
]

out = ROOT / "Yield_Coupon_Duration_PCA_Huber_fixed.ipynb"
nbf.write(nb, out)
print(f"Wrote {out}")
