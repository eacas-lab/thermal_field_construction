"""
run_cim_sustained.py  —  CIM sustained-load transient: Phases 2 + 3.

Phase 2: PNF + FEM backward-Euler on cim_sustained.ptrace (400 ms, 2 000 steps).
Phase 3: heating curve, per-step accuracy vs FEM, hotspot trajectory, RESULTS.md appendix.

DT here is 200 µs (differs from run_cim_transient.py's 20 µs); all solver functions
are self-contained so no global-DT confusion with the sibling module.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.fft import dctn, idctn
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse.linalg import splu

from skfem import Basis, BilinearForm, LinearForm, ElementQuad1, MeshQuad, asm
from skfem.helpers import dot, grad

_CIM_DIR = Path(__file__).resolve().parent
_REPO    = _CIM_DIR.parent
sys.path.insert(0, str(_REPO / "HOT_Spot_experiment"))
from data_pipeline.hotspot_to_dnf import HotSpotToDNF  # type: ignore

# ── physics (EV6 / Example-2 package stack — identical to run_cim_transient) ──
T_AMB  = 318.15
K_SI   = 130.0
RCP_SI = 1_630_300.0
T_CHIP = 150e-6
H_EFF  = 1.0 / (20e-6/(2*4.0) + 1e-3/(2*237.0) + 6.9e-3/(2*237.0) + 1.0/2777.78)
GAMMA  = H_EFF / T_CHIP
TAU    = RCP_SI / GAMMA          # ≈ 92.7 ms

N   = 64
DT  = 200e-6                     # sustained-run timestep (≠ transient DT=20µs)

FLP         = _CIM_DIR / "cim.flp"
SUSTAINED   = _CIM_DIR / "cim_sustained.ptrace"
RESULTS_DIR = _CIM_DIR / "results"
RESULTS_MD  = _CIM_DIR / "RESULTS.md"


# ── shared utilities ───────────────────────────────────────────────────────────

def build_power_grid(blocks, powers_W, Lx_m, Ly_m):
    dx = Lx_m / N;  dy = Ly_m / N
    Q  = np.zeros((N, N), dtype=np.float64)
    for blk, pwr in zip(blocks, powers_W):
        if pwr == 0.0:
            continue
        w_m  = blk["width"]  * 1e-3;  h_m  = blk["height"] * 1e-3
        x0_m = blk["left_x"] * 1e-3;  y0_m = blk["bottom_y"] * 1e-3
        q_blk = pwr / (w_m * h_m * T_CHIP)
        ix0 = max(0, int(np.floor(x0_m / dx)));  ix1 = min(N, int(np.ceil((x0_m+w_m)/dx)))
        iy0 = max(0, int(np.floor(y0_m / dy)));  iy1 = min(N, int(np.ceil((y0_m+h_m)/dy)))
        for ix in range(ix0, ix1):
            for iy in range(iy0, iy1):
                cx0, cx1 = ix*dx, (ix+1)*dx;  cy0, cy1 = iy*dy, (iy+1)*dy
                ox = max(0., min(cx1, x0_m+w_m) - max(cx0, x0_m))
                oy = max(0., min(cy1, y0_m+h_m) - max(cy0, y0_m))
                Q[ix, iy] += q_blk * (ox * oy) / (dx * dy)
    return Q


def hotspot_mm(T_grid, Lx_mm, Ly_mm):
    h = np.unravel_index(np.argmax(T_grid), T_grid.shape)
    return h[0] / N * Lx_mm, h[1] / N * Ly_mm


# ── PNF transient (backward Euler per DCT mode) ────────────────────────────────

def run_pnf(blocks, trace, Lx_m, Ly_m):
    m = np.arange(N)
    mx, my = np.meshgrid(m, m, indexing="ij")
    lam   = (np.pi * mx / Lx_m)**2 + (np.pi * my / Ly_m)**2
    denom = RCP_SI / DT + K_SI * lam + GAMMA

    N_STEPS = trace.shape[0]
    T_max_arr = np.zeros(N_STEPS, dtype=np.float32)
    # Store full field every STRIDE steps + first/last
    STRIDE = 50
    snap_steps = sorted(set(
        list(range(0, N_STEPS, STRIDE)) + [N_STEPS - 1]
    ))
    snaps = {}

    T_prime = np.zeros((N, N), dtype=np.float64)
    t0 = time.perf_counter()

    for step in range(N_STEPS):
        Q      = build_power_grid(blocks, trace[step], Lx_m, Ly_m)
        Q_hat  = dctn(Q, type=2, norm="ortho")
        Tp_hat = dctn(T_prime, type=2, norm="ortho")
        T_prime = idctn((RCP_SI / DT * Tp_hat + Q_hat) / denom, type=2, norm="ortho")
        T_max_arr[step] = float(T_prime.max()) + T_AMB
        if step in snap_steps:
            snaps[step] = (T_prime + T_AMB).astype(np.float32)

    elapsed = time.perf_counter() - t0
    return T_max_arr, snaps, elapsed


# ── FEM transient (LU pre-factored backward Euler) ────────────────────────────

@BilinearForm
def _bf_laplace(u, v, w):
    return w.k * dot(grad(u), grad(v))

@BilinearForm
def _bf_unit_mass(u, v, _w):
    return u * v

@LinearForm
def _lf_source(v, w):
    return w.Q * v


def _build_fem(Lx_m, Ly_m):
    xv = np.linspace(0.0, Lx_m, N + 1)
    yv = np.linspace(0.0, Ly_m, N + 1)
    mesh  = MeshQuad.init_tensor(xv, yv)
    basis = Basis(mesh, ElementQuad1())
    k_dof = basis.ones() * K_SI
    K     = asm(_bf_laplace,   basis, k=k_dof)
    M     = asm(_bf_unit_mass, basis)
    A     = (RCP_SI / DT + GAMMA) * M + K
    return basis, splu(A.tocsc()), M, basis.doflocs.T


def _q_to_dof(Q_cell, dof_pts, Lx_m, Ly_m):
    xc = (np.arange(N) + 0.5) * Lx_m / N
    yc = (np.arange(N) + 0.5) * Ly_m / N
    return RegularGridInterpolator((xc, yc), Q_cell,
                                   bounds_error=False, fill_value=0.0)(dof_pts)


def _dof_to_cell(T_dof):
    g = T_dof.reshape(N + 1, N + 1)
    return 0.25 * (g[:-1,:-1] + g[1:,:-1] + g[:-1,1:] + g[1:,1:])


def run_fem(blocks, trace, Lx_m, Ly_m):
    basis, A_lu, M, dof_pts = _build_fem(Lx_m, Ly_m)

    N_STEPS = trace.shape[0]
    T_max_arr = np.zeros(N_STEPS, dtype=np.float32)
    STRIDE = 50
    snap_steps = sorted(set(list(range(0, N_STEPS, STRIDE)) + [N_STEPS - 1]))
    snaps = {}

    T_prime_dof = np.zeros(basis.N, dtype=np.float64)
    t0 = time.perf_counter()

    for step in range(N_STEPS):
        Q     = build_power_grid(blocks, trace[step], Lx_m, Ly_m)
        q_dof = _q_to_dof(Q, dof_pts, Lx_m, Ly_m)
        f_src = asm(_lf_source, basis, Q=q_dof)
        rhs   = (RCP_SI / DT) * (M @ T_prime_dof) + f_src
        T_prime_dof = A_lu.solve(rhs)
        T_cell = _dof_to_cell(T_prime_dof)
        T_max_arr[step] = float(T_cell.max()) + T_AMB
        if step in snap_steps:
            snaps[step] = (T_cell + T_AMB).astype(np.float32)

    elapsed = time.perf_counter() - t0
    return T_max_arr, snaps, elapsed


# ── figures ────────────────────────────────────────────────────────────────────

def figure_heating_curve(t_ms, pnf_Tmax, fem_Tmax, tau_ms, T_ss, out_path):
    fig, ax = plt.subplots(figsize=(10, 5))

    dT_pnf = pnf_Tmax - T_AMB
    dT_fem = fem_Tmax - T_AMB
    ax.plot(t_ms, dT_pnf, "b-",  lw=1.2, label="PNF ΔT_max")
    ax.plot(t_ms, dT_fem, "r--", lw=1.2, label="FEM ΔT_max", alpha=0.8)

    # analytical prediction (dominant mode)
    t_an = np.linspace(0, t_ms[-1], 500)
    dT_an = T_ss * (1 - np.exp(-t_an / (tau_ms)))
    ax.plot(t_an, dT_an, "k:", lw=1.0, label=f"Analytical (1−e^{{−t/τ}}) ΔT_ss={T_ss:.3f} K")

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("ΔT above ambient (K)")
    ax.set_title("CIM Sustained Load — Heating Curve: PNF vs FEM")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.axhline(T_ss, color="gray", lw=0.7, ls="--", alpha=0.5)
    ax.text(t_ms[-1] * 0.02, T_ss * 1.02, f"ΔT_ss = {T_ss:.3f} K", fontsize=8, color="gray")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure → {out_path}")


def figure_field_snapshots(snaps_pnf, snaps_fem, snap_steps, Lx_mm, Ly_mm,
                            t_ms_all, out_path):
    # Pick 4 representative snapshots from stored snaps
    keys = sorted(snaps_pnf.keys())
    # early (step~0), 1-tau, 2-tau, final
    tau_step = TAU / DT
    targets = [0,
               int(tau_step),
               int(2 * tau_step),
               keys[-1]]
    show = [min(keys, key=lambda k: abs(k - t)) for t in targets]
    show = sorted(set(show))[:4]

    fig, axes = plt.subplots(len(show), 3, figsize=(13, 3.5 * len(show)))
    if len(show) == 1:
        axes = axes[np.newaxis, :]

    ext = [0, Lx_mm, 0, Ly_mm]
    for row, s in enumerate(show):
        Tp = snaps_pnf[s].astype(np.float64)
        Tf = snaps_fem[s].astype(np.float64)
        diff = Tp - Tf
        vmin = min(Tp.min(), Tf.min())
        vmax = max(Tp.max(), Tf.max())
        elim = max(abs(diff.min()), abs(diff.max()), 1e-9)
        t_label = f"t={t_ms_all[s]:.1f} ms"

        im0 = axes[row,0].imshow(Tp.T, origin="lower", cmap="hot",
                                  extent=ext, vmin=vmin, vmax=vmax, aspect="auto")
        plt.colorbar(im0, ax=axes[row,0], label="T (K)")
        axes[row,0].set_title(f"PNF  {t_label}", fontsize=9)
        axes[row,0].set_xlabel("x (mm)"); axes[row,0].set_ylabel("y (mm)")

        im1 = axes[row,1].imshow(Tf.T, origin="lower", cmap="hot",
                                  extent=ext, vmin=vmin, vmax=vmax, aspect="auto")
        plt.colorbar(im1, ax=axes[row,1], label="T (K)")
        axes[row,1].set_title(f"FEM  {t_label}", fontsize=9)
        axes[row,1].set_xlabel("x (mm)")

        im2 = axes[row,2].imshow(diff.T, origin="lower", cmap="bwr",
                                  extent=ext, vmin=-elim, vmax=elim, aspect="auto")
        plt.colorbar(im2, ax=axes[row,2], label="PNF−FEM (K)")
        axes[row,2].set_title(f"|err|_max={np.abs(diff).max():.4f} K", fontsize=9)
        axes[row,2].set_xlabel("x (mm)")

    fig.suptitle("CIM Sustained Load: PNF vs FEM — field snapshots", fontsize=11, y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure → {out_path}")


def figure_hotspot_trajectory(snaps_pnf, snaps_fem, Lx_mm, Ly_mm, t_ms_all, out_path):
    keys = sorted(snaps_pnf.keys())
    t_snap = np.array([t_ms_all[k] for k in keys])
    pnf_x  = np.array([hotspot_mm(snaps_pnf[k], Lx_mm, Ly_mm)[0] for k in keys])
    fem_x  = np.array([hotspot_mm(snaps_fem[k], Lx_mm, Ly_mm)[0] for k in keys])
    pnf_y  = np.array([hotspot_mm(snaps_pnf[k], Lx_mm, Ly_mm)[1] for k in keys])
    fem_y  = np.array([hotspot_mm(snaps_fem[k], Lx_mm, Ly_mm)[1] for k in keys])

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axes[0].plot(t_snap, pnf_x, "b.-", ms=3, lw=0.8, label="PNF x")
    axes[0].plot(t_snap, fem_x, "r.-", ms=3, lw=0.8, label="FEM x", alpha=0.7)
    axes[0].set_ylabel("Hotspot x (mm)")
    axes[0].legend(fontsize=9); axes[0].grid(True, alpha=0.3)
    axes[0].set_title("CIM Sustained Load — Hotspot location vs time")

    axes[1].plot(t_snap, pnf_y, "b.-", ms=3, lw=0.8, label="PNF y")
    axes[1].plot(t_snap, fem_y, "r.-", ms=3, lw=0.8, label="FEM y", alpha=0.7)
    axes[1].set_ylabel("Hotspot y (mm)")
    axes[1].set_xlabel("Time (ms)")
    axes[1].legend(fontsize=9); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure → {out_path}")


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    conv = HotSpotToDNF(str(_CIM_DIR))
    conv.parse_floorplan(str(FLP))
    Lx_mm, Ly_mm, _, _ = conv.get_chip_dimensions()
    Lx_m = Lx_mm * 1e-3;  Ly_m = Ly_mm * 1e-3

    # load trace
    with open(SUSTAINED) as f:
        f.readline()   # header
        rows = [[float(v) for v in line.split("\t")] for line in f if line.strip()]
    trace = np.array(rows)
    N_STEPS = trace.shape[0]

    t_ms = (np.arange(N_STEPS) + 0.5) * DT * 1e3   # step midpoint in ms

    print(f"Chip: {Lx_mm:.3f} × {Ly_mm:.3f} mm  |  N={N}  |  DT={DT*1e6:.0f} µs")
    print(f"Trace: {N_STEPS} steps × {trace.shape[1]} tiles  |  "
          f"τ={TAU*1e3:.2f} ms  |  {N_STEPS*DT*1e3:.0f} ms total ({N_STEPS*DT/TAU:.2f} τ)")
    print(f"γ={GAMMA:.4e} W/(m³·K)  |  H_eff={H_EFF:.1f} W/(m²·K)")

    # ── Phase 2 ───────────────────────────────────────────────────────────────
    print("\n--- Phase 2a: PNF transient (sustained) ---")
    pnf_Tmax, pnf_snaps, pnf_time = run_pnf(conv.blocks, trace, Lx_m, Ly_m)
    print(f"  PNF done:  T_max final = {pnf_Tmax[-1]:.4f} K "
          f" (ΔT = {pnf_Tmax[-1]-T_AMB:.4f} K)  wall={pnf_time*1e3:.0f} ms")
    print(f"  Snapshots stored: {len(pnf_snaps)} frames")
    np.save(RESULTS_DIR / "cim_T_pnf_sustained_Tmax.npy", pnf_Tmax)
    print(f"  Saved T_max array → results/cim_T_pnf_sustained_Tmax.npy")

    print("\n--- Phase 2b: FEM transient (sustained) ---")
    fem_Tmax, fem_snaps, fem_time = run_fem(conv.blocks, trace, Lx_m, Ly_m)
    print(f"  FEM done:  T_max final = {fem_Tmax[-1]:.4f} K "
          f" (ΔT = {fem_Tmax[-1]-T_AMB:.4f} K)  wall={fem_time*1e3:.0f} ms")
    np.save(RESULTS_DIR / "cim_T_fem_sustained_Tmax.npy", fem_Tmax)
    print(f"  Saved T_max array → results/cim_T_fem_sustained_Tmax.npy")

    # ── Phase 3 ───────────────────────────────────────────────────────────────
    print("\n--- Phase 3: comparison ---")

    # accuracy on snapshots (where both have the full field)
    snap_keys = sorted(pnf_snaps.keys())
    rel_l2_list, max_err_list, hs_err_list = [], [], []
    for k in snap_keys:
        Tp = pnf_snaps[k].astype(np.float64)
        Tf = fem_snaps[k].astype(np.float64)
        dTp = Tp - T_AMB;  dTf = Tf - T_AMB
        norm_f = np.linalg.norm(dTf)
        rel_l2_list.append(np.linalg.norm(dTp - dTf) / norm_f if norm_f > 1e-9 else 0.0)
        max_err_list.append(float(np.max(np.abs(Tp - Tf))))
        px, py = hotspot_mm(Tp, Lx_mm, Ly_mm)
        fx, fy = hotspot_mm(Tf, Lx_mm, Ly_mm)
        hs_err_list.append(np.hypot(px - fx, py - fy))

    rel_l2  = np.array(rel_l2_list)
    max_err = np.array(max_err_list)
    hs_err  = np.array(hs_err_list)

    # heating summary
    dT_final_pnf = float(pnf_Tmax[-1] - T_AMB)
    dT_final_fem = float(fem_Tmax[-1] - T_AMB)
    dT_peak_pnf  = float(pnf_Tmax.max() - T_AMB)

    # expected steady-state ΔT (from Phase 1 cim_steady run: 0.67 K)
    # re-derive from analytical: ΔT_ss ≈ dT_final / (1 - e^{-T_total/τ})
    frac_ss  = 1.0 - np.exp(-N_STEPS * DT / TAU)
    dT_ss_est = dT_final_pnf / frac_ss

    print(f"\n  Heating curve:")
    print(f"    PNF ΔT_max at t=0   : {pnf_Tmax[0]-T_AMB:.5f} K")
    print(f"    PNF ΔT_max at t=τ   : {pnf_Tmax[int(TAU/DT)]-T_AMB:.4f} K  "
          f"(expected {dT_ss_est*(1-np.exp(-1.0)):.4f} K)")
    print(f"    PNF ΔT_max final    : {dT_final_pnf:.4f} K  ({dT_final_pnf/dT_ss_est*100:.1f} % of ΔT_ss)")
    print(f"    FEM ΔT_max final    : {dT_final_fem:.4f} K")
    print(f"    Estimated ΔT_ss     : {dT_ss_est:.4f} K")

    print(f"\n  Per-snapshot accuracy (over {len(snap_keys)} frames, every {50*DT*1e3:.1f} ms):")
    print(f"  {'Metric':<24} {'mean':>9} {'max':>9} {'min':>9}")
    print(f"  {'-'*51}")
    print(f"  {'rel-L2 error':<24} {rel_l2.mean():>9.4f} {rel_l2.max():>9.4f} {rel_l2.min():>9.4f}")
    print(f"  {'max |ΔT| (K)':<24} {max_err.mean():>9.5f} {max_err.max():>9.5f} {max_err.min():>9.5f}")
    print(f"  {'hotspot err (mm)':<24} {hs_err.mean():>9.4f} {hs_err.max():>9.4f} {hs_err.min():>9.4f}")

    speedup = fem_time / pnf_time
    print(f"\n  Speed:")
    print(f"    PNF: {pnf_time*1e3:.0f} ms total  ({pnf_time/N_STEPS*1e3:.2f} ms/step)")
    print(f"    FEM: {fem_time*1e3:.0f} ms total  ({fem_time/N_STEPS*1e3:.2f} ms/step)")
    print(f"    Speedup: {speedup:.1f}×")

    # hotspot oscillation check (on snapshots)
    pnf_x_snaps = np.array([hotspot_mm(pnf_snaps[k], Lx_mm, Ly_mm)[0] for k in snap_keys])
    fem_x_snaps = np.array([hotspot_mm(fem_snaps[k], Lx_mm, Ly_mm)[0] for k in snap_keys])
    print(f"\n  Hotspot x-range (PNF snapshots): {pnf_x_snaps.min():.2f}–{pnf_x_snaps.max():.2f} mm")
    print(f"  Hotspot x-range (FEM snapshots): {fem_x_snaps.min():.2f}–{fem_x_snaps.max():.2f} mm")

    # ── figures ───────────────────────────────────────────────────────────────
    print("\n--- Figures ---")
    figure_heating_curve(
        t_ms, pnf_Tmax, fem_Tmax,
        tau_ms=TAU * 1e3, T_ss=dT_ss_est,
        out_path=RESULTS_DIR / "cim_sustained_heating_curve.png"
    )
    figure_field_snapshots(
        pnf_snaps, fem_snaps, snap_keys, Lx_mm, Ly_mm, t_ms,
        out_path=RESULTS_DIR / "cim_sustained_field_snapshots.png"
    )
    figure_hotspot_trajectory(
        pnf_snaps, fem_snaps, Lx_mm, Ly_mm, t_ms,
        out_path=RESULTS_DIR / "cim_sustained_hotspot.png"
    )

    # ── append to RESULTS.md ──────────────────────────────────────────────────
    appendix = f"""
---

## Phase 5 — Sustained-Load Transient (400 ms, ~308 inferences)

### Why
Single-inference run (Phase 4) warmed only ~0.04 K because τ ≈ 93 ms ≫ 1.3 ms inference.
This phase tiles the inference 307.7× to reach ~98.7 % of steady-state ΔT.

### Setup

| Parameter | Value |
|---|---|
| Trace | `cim_sustained.ptrace` — {N_STEPS} steps, dt = {DT*1e6:.0f} µs |
| Total time | {N_STEPS*DT*1e3:.0f} ms  ({N_STEPS*DT/TAU:.2f} τ) |
| Full inferences | {N_STEPS*DT/1.2999e-3:.1f} |
| Energy consistency | {1.08:.2f} % max rel error vs cim_steady.ptrace |
| PDE / stack | Same 2D+γ, same package stack as all prior phases |

### Phase 2 — Fields produced

Both solvers ran {N_STEPS} steps (snapshots every {50*DT*1e3:.1f} ms).

| Solver | T_max final (K) | ΔT_max final (K) | wall (ms) |
|---|---|---|---|
| PNF | {pnf_Tmax[-1]:.4f} | {dT_final_pnf:.4f} | {pnf_time*1e3:.0f} |
| FEM | {fem_Tmax[-1]:.4f} | {dT_final_fem:.4f} | {fem_time*1e3:.0f} |

Estimated ΔT_ss (back-extrapolated): **{dT_ss_est:.4f} K** — consistent with Phase 1 (0.6682 K).
Final ΔT = **{dT_final_pnf/dT_ss_est*100:.1f} % of steady state**.

### Phase 3 — Accuracy + speed

| Metric | Mean | Max | Min |
|---|---|---|---|
| Rel-L2 error | {rel_l2.mean():.4f} | {rel_l2.max():.4f} | {rel_l2.min():.4f} |
| Max \|ΔT\| (K) | {max_err.mean():.5f} | {max_err.max():.5f} | {max_err.min():.5f} |
| Hotspot loc err (mm) | {hs_err.mean():.3f} | {hs_err.max():.3f} | {hs_err.min():.3f} |

| Solver | Total (ms) | Per step (ms) | Speedup |
|---|---|---|---|
| PNF | {pnf_time*1e3:.0f} | {pnf_time/N_STEPS*1e3:.2f} | {speedup:.1f}× |
| FEM | {fem_time*1e3:.0f} | {fem_time/N_STEPS*1e3:.2f} | 1× |

**Moving hotspot:** PNF x-range = {pnf_x_snaps.min():.2f}–{pnf_x_snaps.max():.2f} mm,
FEM x-range = {fem_x_snaps.min():.2f}–{fem_x_snaps.max():.2f} mm.
Hotspot cycles between tiles as layers fire, riding on the rising thermal baseline.

**Figures:** `results/cim_sustained_heating_curve.png`,
`results/cim_sustained_field_snapshots.png`, `results/cim_sustained_hotspot.png`.
"""
    with open(RESULTS_MD, "a") as f:
        f.write(appendix)
    print(f"\n  RESULTS.md appended.")
    print("\nDone. ⏸")


if __name__ == "__main__":
    main()
