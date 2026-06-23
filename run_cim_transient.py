"""
run_cim_transient.py  —  CIM PNF vs FEM transient (Phases 2 + 3)

Phase 2: Run PNF and FEM backward-Euler solvers on cim_transient.ptrace.
Phase 3: Compute per-step accuracy metrics, plot fields + hotspot trajectory,
         append summary to RESULTS.md.

PDE (both solvers):
    ρcp ∂T'/∂t = k ∇²T' − γ T' + Q_vol    (T' = T − T_amb)
    ∂T'/∂n = 0  on ∂Ω
    T'(0) = 0   (cold start: T = T_amb)

PNF (spectral):
    Per DCT mode: (ρcp/dt + k·λ_{mn} + γ) T̂'^{n+1} = ρcp/dt·T̂'^n + Q̂^{n+1}
    Exact one-shot solve per mode per step.

FEM (scikit-fem Q1):
    (ρcp/dt·M + K + γ·M) T'^{n+1} = ρcp/dt·M·T'^n + f(Q^{n+1})
    M, K assembled once; LU-factored once; per-step: RHS assembly + backsolve.
"""

from __future__ import annotations

import json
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

# ── physics (EV6 / Example-2 package stack) ────────────────────────────────────
T_AMB   = 318.15
K_SI    = 130.0
RCP_SI  = 1_630_300.0
T_CHIP  = 150e-6

H_EFF   = 1.0 / (20e-6/(2*4.0) + 1e-3/(2*237.0) + 6.9e-3/(2*237.0) + 1.0/2777.78)
GAMMA   = H_EFF / T_CHIP   # W/(m³·K) ≈ 1.758e7

N       = 64
DT      = 20e-6             # s (must match build_cim_transient.py)

# ── paths ──────────────────────────────────────────────────────────────────────
FLP          = _CIM_DIR / "cim.flp"
TRANSIENT    = _CIM_DIR / "cim_transient.ptrace"
RESULTS_DIR  = _CIM_DIR / "results"
RESULTS_MD   = _CIM_DIR / "RESULTS.md"


# ── power grid (shared by PNF and FEM) ────────────────────────────────────────

def build_power_grid(blocks, powers_W, Lx_m, Ly_m):
    dx = Lx_m / N; dy = Ly_m / N
    Q  = np.zeros((N, N), dtype=np.float64)
    for blk, pwr in zip(blocks, powers_W):
        if pwr == 0.0:
            continue
        w_m  = blk["width"]  * 1e-3
        h_m  = blk["height"] * 1e-3
        x0_m = blk["left_x"] * 1e-3
        y0_m = blk["bottom_y"] * 1e-3
        q_blk = pwr / (w_m * h_m * T_CHIP)
        ix0 = max(0, int(np.floor(x0_m / dx)))
        ix1 = min(N, int(np.ceil((x0_m + w_m) / dx)))
        iy0 = max(0, int(np.floor(y0_m / dy)))
        iy1 = min(N, int(np.ceil((y0_m + h_m) / dy)))
        for ix in range(ix0, ix1):
            for iy in range(iy0, iy1):
                cx0, cx1 = ix*dx, (ix+1)*dx
                cy0, cy1 = iy*dy, (iy+1)*dy
                ox = max(0., min(cx1, x0_m+w_m) - max(cx0, x0_m))
                oy = max(0., min(cy1, y0_m+h_m) - max(cy0, y0_m))
                Q[ix, iy] += q_blk * (ox*oy) / (dx*dy)
    return Q


# ── PNF transient ──────────────────────────────────────────────────────────────

def run_pnf(blocks, trace, Lx_m, Ly_m):
    """
    Backward-Euler DCT transient.
    Returns (fields (N_STEPS, N, N) in K, elapsed_s).
    """
    m = np.arange(N)
    mx, my = np.meshgrid(m, m, indexing="ij")
    lam   = (np.pi * mx / Lx_m)**2 + (np.pi * my / Ly_m)**2
    denom = RCP_SI / DT + K_SI * lam + GAMMA   # constant per mode

    N_STEPS = trace.shape[0]
    fields  = np.zeros((N_STEPS, N, N), dtype=np.float32)
    T_prime = np.zeros((N, N), dtype=np.float64)

    t0 = time.perf_counter()
    for step in range(N_STEPS):
        Q      = build_power_grid(blocks, trace[step], Lx_m, Ly_m)
        Q_hat  = dctn(Q, type=2, norm="ortho")
        Tp_hat = dctn(T_prime, type=2, norm="ortho")
        T_prime = idctn((RCP_SI / DT * Tp_hat + Q_hat) / denom, type=2, norm="ortho")
        fields[step] = (T_prime + T_AMB).astype(np.float32)
    elapsed = time.perf_counter() - t0
    return fields, elapsed


# ── FEM bilinear/linear forms ──────────────────────────────────────────────────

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
    """Return (basis, A_lu, M, dof_node_pts) assembled once for the CIM chip."""
    xv = np.linspace(0.0, Lx_m, N + 1)
    yv = np.linspace(0.0, Ly_m, N + 1)
    mesh  = MeshQuad.init_tensor(xv, yv)
    basis = Basis(mesh, ElementQuad1())

    k_dof = basis.ones() * K_SI
    K = asm(_bf_laplace,  basis, k=k_dof)
    M = asm(_bf_unit_mass, basis)
    A = (RCP_SI / DT + GAMMA) * M + K
    A_lu = splu(A.tocsc())

    # Node coordinates for Q interpolation (shape: n_dof × 2)
    dof_pts = basis.doflocs.T   # (n_dof, 2)

    return basis, A_lu, M, dof_pts


def _q_to_dof(Q_cell, dof_pts, Lx_m, Ly_m):
    """Interpolate cell-centre Q grid to DOF node locations."""
    xc = (np.arange(N) + 0.5) * Lx_m / N
    yc = (np.arange(N) + 0.5) * Ly_m / N
    interp = RegularGridInterpolator((xc, yc), Q_cell,
                                     bounds_error=False, fill_value=0.0)
    return interp(dof_pts)


def _dof_to_cell(T_dof):
    """
    Map nodal DOF solution to N×N cell-centre grid.
    Tensor-product Q1 mesh: DOF order is x-outer, y-inner (verified from doflocs).
    Cell centre = average of 4 corner nodes (exact at element centre for Q1).
    """
    g = T_dof.reshape(N + 1, N + 1)
    return 0.25 * (g[:-1, :-1] + g[1:, :-1] + g[:-1, 1:] + g[1:, 1:])


def run_fem(blocks, trace, Lx_m, Ly_m):
    """
    Backward-Euler FEM transient (scikit-fem Q1, LU pre-factored).
    Returns (fields (N_STEPS, N, N) in K, elapsed_s).
    """
    basis, A_lu, M, dof_pts = _build_fem(Lx_m, Ly_m)

    N_STEPS  = trace.shape[0]
    fields   = np.zeros((N_STEPS, N, N), dtype=np.float32)
    T_prime_dof = np.zeros(basis.N, dtype=np.float64)

    t0 = time.perf_counter()
    for step in range(N_STEPS):
        Q     = build_power_grid(blocks, trace[step], Lx_m, Ly_m)
        q_dof = _q_to_dof(Q, dof_pts, Lx_m, Ly_m)
        f_src = asm(_lf_source, basis, Q=q_dof)
        rhs   = (RCP_SI / DT) * (M @ T_prime_dof) + f_src
        T_prime_dof = A_lu.solve(rhs)
        fields[step] = (_dof_to_cell(T_prime_dof) + T_AMB).astype(np.float32)
    elapsed = time.perf_counter() - t0
    return fields, elapsed


# ── metrics ────────────────────────────────────────────────────────────────────

def hotspot_mm(T_grid, Lx_mm, Ly_mm):
    h = np.unravel_index(np.argmax(T_grid), T_grid.shape)
    return h[0] / N * Lx_mm, h[1] / N * Ly_mm


def compute_metrics(T_pnf, T_fem, Lx_mm, Ly_mm):
    N_STEPS = T_pnf.shape[0]
    rel_l2, max_err, hs_err_mm = [], [], []

    for s in range(N_STEPS):
        dT_fem = T_fem[s].astype(np.float64) - T_AMB
        dT_pnf = T_pnf[s].astype(np.float64) - T_AMB
        diff   = dT_pnf - dT_fem
        norm_fem = np.linalg.norm(dT_fem)
        rel_l2.append(np.linalg.norm(diff) / norm_fem if norm_fem > 1e-9 else 0.0)
        max_err.append(float(np.max(np.abs(diff))))

        hx_p, hy_p = hotspot_mm(T_pnf[s], Lx_mm, Ly_mm)
        hx_f, hy_f = hotspot_mm(T_fem[s], Lx_mm, Ly_mm)
        hs_err_mm.append(np.hypot(hx_p - hx_f, hy_p - hy_f))

    return (np.array(rel_l2), np.array(max_err), np.array(hs_err_mm))


# ── figures ────────────────────────────────────────────────────────────────────

def figure_field_comparison(T_pnf, T_fem, step_indices, Lx_mm, Ly_mm, out_path):
    """3-column comparison (PNF / FEM / |diff|) at selected timesteps."""
    n_show = len(step_indices)
    fig, axes = plt.subplots(n_show, 3, figsize=(13, 3.5 * n_show))
    if n_show == 1:
        axes = axes[np.newaxis, :]

    cmap_T, cmap_e = "hot", "bwr"
    ext = [0, Lx_mm, 0, Ly_mm]

    for row, s in enumerate(step_indices):
        t_us  = (s + 0.5) * DT * 1e6
        Tp    = T_pnf[s].astype(np.float64)
        Tf    = T_fem[s].astype(np.float64)
        diff  = Tp - Tf
        vmin  = min(Tp.min(), Tf.min())
        vmax  = max(Tp.max(), Tf.max())
        elim  = max(abs(diff.min()), abs(diff.max()))

        im0 = axes[row, 0].imshow(Tp.T, origin="lower", cmap=cmap_T,
                                   extent=ext, vmin=vmin, vmax=vmax, aspect="auto")
        plt.colorbar(im0, ax=axes[row, 0], label="T (K)")
        axes[row, 0].set_title(f"PNF   t={t_us:.0f} µs", fontsize=9)
        axes[row, 0].set_xlabel("x (mm)"); axes[row, 0].set_ylabel("y (mm)")

        im1 = axes[row, 1].imshow(Tf.T, origin="lower", cmap=cmap_T,
                                   extent=ext, vmin=vmin, vmax=vmax, aspect="auto")
        plt.colorbar(im1, ax=axes[row, 1], label="T (K)")
        axes[row, 1].set_title(f"FEM   t={t_us:.0f} µs", fontsize=9)
        axes[row, 1].set_xlabel("x (mm)")

        im2 = axes[row, 2].imshow(diff.T, origin="lower", cmap=cmap_e,
                                   extent=ext, vmin=-elim, vmax=elim, aspect="auto")
        plt.colorbar(im2, ax=axes[row, 2], label="PNF − FEM (K)")
        axes[row, 2].set_title(f"|err|_max={diff.__abs__().max():.3f} K", fontsize=9)
        axes[row, 2].set_xlabel("x (mm)")

    fig.suptitle("CIM Transient: PNF vs FEM field comparison", fontsize=11, y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure → {out_path}")


def figure_hotspot_trajectory(T_pnf, T_fem, Lx_mm, Ly_mm, out_path):
    """Hotspot (x, y) location over time for PNF and FEM."""
    N_STEPS = T_pnf.shape[0]
    t_us = (np.arange(N_STEPS) + 0.5) * DT * 1e6

    pnf_x = np.array([hotspot_mm(T_pnf[s], Lx_mm, Ly_mm)[0] for s in range(N_STEPS)])
    pnf_y = np.array([hotspot_mm(T_pnf[s], Lx_mm, Ly_mm)[1] for s in range(N_STEPS)])
    fem_x = np.array([hotspot_mm(T_fem[s], Lx_mm, Ly_mm)[0] for s in range(N_STEPS)])
    fem_y = np.array([hotspot_mm(T_fem[s], Lx_mm, Ly_mm)[1] for s in range(N_STEPS)])

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)

    axes[0].plot(t_us, pnf_x, "b-", lw=1.5, label="PNF x")
    axes[0].plot(t_us, fem_x, "r--", lw=1.5, label="FEM x")
    axes[0].set_ylabel("Hotspot x (mm)")
    axes[0].legend(fontsize=9); axes[0].grid(True, alpha=0.3)
    axes[0].set_title("CIM Hotspot location over time — PNF vs FEM")

    axes[1].plot(t_us, pnf_y, "b-", lw=1.5, label="PNF y")
    axes[1].plot(t_us, fem_y, "r--", lw=1.5, label="FEM y")
    axes[1].set_ylabel("Hotspot y (mm)")
    axes[1].set_xlabel("Time (µs)")
    axes[1].legend(fontsize=9); axes[1].grid(True, alpha=0.3)

    # Mark layer transitions
    lat_us = [376.99, 533.71, 110.85, 180.00, 32.89, 56.81, 3.32, 5.31]
    t_bounds = np.concatenate([[0], np.cumsum(lat_us)])
    for tb in t_bounds[1:-1]:
        for ax in axes:
            ax.axvline(tb, color="gray", lw=0.7, ls=":", alpha=0.7)
    for ax in axes:
        for i, tb in enumerate(t_bounds[:-1]):
            ax.text((tb + t_bounds[i+1]) / 2, ax.get_ylim()[1],
                    f"L{i}", ha="center", va="top", fontsize=6, color="gray")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure → {out_path}")


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── load floorplan ─────────────────────────────────────────────────────────
    conv = HotSpotToDNF(str(_CIM_DIR))
    conv.parse_floorplan(str(FLP))
    Lx_mm, Ly_mm, _, _ = conv.get_chip_dimensions()
    Lx_m = Lx_mm * 1e-3
    Ly_m = Ly_mm * 1e-3
    blocks = conv.blocks

    # ── load transient trace ───────────────────────────────────────────────────
    with open(TRANSIENT) as f:
        tile_names = f.readline().strip().split("\t")
        rows = []
        for line in f:
            line = line.strip()
            if line:
                rows.append([float(v) for v in line.split("\t")])
    trace = np.array(rows)   # (N_STEPS, n_tiles)
    N_STEPS = trace.shape[0]
    print(f"Chip: {Lx_mm:.3f} × {Ly_mm:.3f} mm,  N={N},  H_eff={H_EFF:.1f} W/(m²·K)")
    print(f"Trace: {N_STEPS} steps × {trace.shape[1]} tiles,  dt={DT*1e6:.0f} µs")
    print(f"γ = {GAMMA:.4e} W/(m³·K)")

    # ── Phase 2: run PNF ───────────────────────────────────────────────────────
    print("\n--- Phase 2a: PNF transient ---")
    T_pnf, pnf_time = run_pnf(blocks, trace, Lx_m, Ly_m)
    print(f"  PNF done:  shape={T_pnf.shape}  wall={pnf_time*1e3:.1f} ms")
    print(f"  T range: [{T_pnf.min():.4f}, {T_pnf.max():.4f}] K")
    np.save(RESULTS_DIR / "cim_T_pnf_transient.npy", T_pnf)
    print(f"  Saved → results/cim_T_pnf_transient.npy")

    # ── Phase 2: run FEM ───────────────────────────────────────────────────────
    print("\n--- Phase 2b: FEM transient ---")
    T_fem, fem_time = run_fem(blocks, trace, Lx_m, Ly_m)
    print(f"  FEM done:  shape={T_fem.shape}  wall={fem_time*1e3:.1f} ms")
    print(f"  T range: [{T_fem.min():.4f}, {T_fem.max():.4f}] K")
    np.save(RESULTS_DIR / "cim_T_fem_transient.npy", T_fem)
    print(f"  Saved → results/cim_T_fem_transient.npy")

    # ── Phase 3: metrics ───────────────────────────────────────────────────────
    print("\n--- Phase 3: comparison metrics ---")
    rel_l2, max_err, hs_err = compute_metrics(T_pnf, T_fem, Lx_mm, Ly_mm)

    print(f"\n  Per-step summary (over {N_STEPS} steps):")
    print(f"  {'Metric':<22} {'mean':>9} {'max':>9} {'min':>9}")
    print(f"  {'-'*51}")
    print(f"  {'rel-L2 error':<22} {rel_l2.mean():>9.4f} {rel_l2.max():>9.4f} {rel_l2.min():>9.4f}")
    print(f"  {'max |ΔT| (K)':<22} {max_err.mean():>9.4f} {max_err.max():>9.4f} {max_err.min():>9.4f}")
    print(f"  {'hotspot err (mm)':<22} {hs_err.mean():>9.4f} {hs_err.max():>9.4f} {hs_err.min():>9.4f}")
    print(f"\n  PNF total: {pnf_time*1e3:.1f} ms")
    print(f"  FEM total: {fem_time*1e3:.1f} ms")
    print(f"  Speedup:   {fem_time/pnf_time:.1f}×")
    print(f"  PNF/step:  {pnf_time/N_STEPS*1e3:.2f} ms")
    print(f"  FEM/step:  {fem_time/N_STEPS*1e3:.2f} ms")

    # hotspot trajectory
    t_us = (np.arange(N_STEPS) + 0.5) * DT * 1e6
    pnf_hs = [hotspot_mm(T_pnf[s], Lx_mm, Ly_mm) for s in range(N_STEPS)]
    fem_hs = [hotspot_mm(T_fem[s], Lx_mm, Ly_mm) for s in range(N_STEPS)]

    print("\n  Hotspot x-position (mm) over time — PNF / FEM:")
    print(f"  {'Step':>5} {'t(µs)':>7} {'PNF_x':>8} {'PNF_y':>8} {'FEM_x':>8} {'FEM_y':>8} {'err(mm)':>9}")
    for s in range(0, N_STEPS, max(1, N_STEPS // 12)):
        px, py = pnf_hs[s]
        fx, fy = fem_hs[s]
        print(f"  {s:>5} {t_us[s]:>7.0f} {px:>8.2f} {py:>8.2f} {fx:>8.2f} {fy:>8.2f} {hs_err[s]:>9.4f}")

    # check hotspot moves
    pnf_x_arr = np.array([h[0] for h in pnf_hs])
    pnf_x_range = pnf_x_arr.max() - pnf_x_arr.min()
    fem_x_arr = np.array([h[0] for h in fem_hs])
    fem_x_range = fem_x_arr.max() - fem_x_arr.min()
    print(f"\n  PNF hotspot x-range: {pnf_x_range:.2f} mm  (FEM: {fem_x_range:.2f} mm)")

    # ── Phase 3: figures ───────────────────────────────────────────────────────
    print("\n--- Phase 3: figures ---")
    # Pick one step in each active layer's window
    show_steps = []
    lat_us = [376.99, 533.71, 110.85, 180.00, 32.89, 56.81, 3.32, 5.31]
    t_starts = np.concatenate([[0], np.cumsum(lat_us[:-1])])
    t_ends   = np.cumsum(lat_us)
    for L in range(8):
        mid_us = 0.5 * (t_starts[L] + t_ends[L])
        s = int(mid_us / (DT * 1e6))
        s = min(max(s, 0), N_STEPS - 1)
        show_steps.append(s)
    # Use 4 representative steps: L0, L1, L3, L4 transition
    show_steps = sorted(set([show_steps[0], show_steps[1], show_steps[3], show_steps[4]]))

    figure_field_comparison(T_pnf, T_fem, show_steps, Lx_mm, Ly_mm,
                             RESULTS_DIR / "cim_transient_field_comparison.png")
    figure_hotspot_trajectory(T_pnf, T_fem, Lx_mm, Ly_mm,
                               RESULTS_DIR / "cim_transient_hotspot.png")

    # ── save per-step CSV ──────────────────────────────────────────────────────
    csv_path = RESULTS_DIR / "cim_transient_metrics.csv"
    with open(csv_path, "w") as f:
        f.write("step,t_us,rel_l2,max_err_K,hotspot_err_mm,pnf_hx_mm,pnf_hy_mm,fem_hx_mm,fem_hy_mm\n")
        for s in range(N_STEPS):
            px, py = pnf_hs[s]; fx, fy = fem_hs[s]
            f.write(f"{s},{t_us[s]:.1f},{rel_l2[s]:.6f},{max_err[s]:.6f},"
                    f"{hs_err[s]:.4f},{px:.3f},{py:.3f},{fx:.3f},{fy:.3f}\n")
    print(f"  Metrics CSV → {csv_path}")

    # ── Phase 3: append to RESULTS.md ─────────────────────────────────────────
    speedup = fem_time / pnf_time
    pnf_ms_step = pnf_time / N_STEPS * 1e3
    fem_ms_step = fem_time / N_STEPS * 1e3

    appendix = f"""
---

## Phase 4 — Transient PNF vs FEM (VGG8 layer-by-layer)

### Setup

| Parameter | Value |
|---|---|
| Trace | `cim_transient.ptrace` — {N_STEPS} timesteps, dt = {DT*1e6:.0f} µs |
| Total time | {N_STEPS * DT * 1e3:.4f} ms (≈ full VGG8 inference) |
| PNF method | Per-mode backward Euler (DCT-II, spectral) |
| FEM method | scikit-fem Q1, N={N}×{N}, LU pre-factored, backward Euler |
| PDE | ρcp ∂T'/∂t = k∇²T' − γT' + Q_vol, cold start (T' = 0) |
| Grid | {N}×{N}, same for both |

### Phase 2 — Fields produced

| Field | Shape | T range (K) |
|---|---|---|
| PNF | ({N_STEPS}, {N}, {N}) | [{T_pnf.min():.3f}, {T_pnf.max():.3f}] |
| FEM | ({N_STEPS}, {N}, {N}) | [{T_fem.min():.3f}, {T_fem.max():.3f}] |

Saved: `results/cim_T_pnf_transient.npy`, `results/cim_T_fem_transient.npy`

### Phase 3 — Accuracy + speed

| Metric | Mean | Max | Min |
|---|---|---|---|
| Rel-L2 error | {rel_l2.mean():.4f} | {rel_l2.max():.4f} | {rel_l2.min():.6f} |
| Max \|ΔT\| (K) | {max_err.mean():.4f} | {max_err.max():.4f} | {max_err.min():.6f} |
| Hotspot loc err (mm) | {hs_err.mean():.3f} | {hs_err.max():.3f} | {hs_err.min():.4f} |

| Solver | Total (ms) | Per step (ms) | Speedup |
|---|---|---|---|
| PNF | {pnf_time*1e3:.1f} | {pnf_ms_step:.2f} | {speedup:.1f}× |
| FEM | {fem_time*1e3:.1f} | {fem_ms_step:.2f} | 1× (ref) |

**Hotspot travel:** PNF x-range = {pnf_x_range:.2f} mm, FEM x-range = {fem_x_range:.2f} mm —
hotspot moves across chip as VGG8 layers fire sequentially.

**Figures:** `results/cim_transient_field_comparison.png` (PNF/FEM/diff at 4 timesteps),
`results/cim_transient_hotspot.png` (hotspot x,y vs time).
"""

    with open(RESULTS_MD, "a") as f:
        f.write(appendix)
    print(f"\n  RESULTS.md appended → {RESULTS_MD}")
    print("\nDone. ⏸")


if __name__ == "__main__":
    main()
