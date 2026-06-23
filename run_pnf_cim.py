"""
CIM thermal twin — PNF steady-state solver (Phases 1 & 2).

Physics pipeline mirrors EV6 (pnf_dct3d.py / Phase 3a):
  - HotSpotToDNF parses cim.flp + ptrace
  - 2D + γ DCT direct solve for the steady-state silicon surface temperature
    (same equation as EV6 Phase 3a Gaussian+γ; spectral solve is exact)
  - Same package stack as EV6 / Example-2:
      silicon 150 µm, TIM 20 µm k=4, spreader 1 mm k=237,
      heatsink 6.9 mm k=237, h_conv=2777.78 W/(m²·K)
  - γ = H_eff / t_chip  (lumped vertical heat-loss to ambient)

Note: cim.flp stores coordinates in mm (not HotSpot-standard meters),
so unit conversion is handled explicitly in build_power_grid().

Run:
  python3 cim_thermal_twin/run_pnf_cim.py          # both phases
  python3 cim_thermal_twin/run_pnf_cim.py --steady  # Phase 1 only
  python3 cim_thermal_twin/run_pnf_cim.py --peak    # Phase 2 only
"""

from __future__ import annotations

import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.fft import dctn, idctn

# ── repo paths ─────────────────────────────────────────────────────────────────
_CIM_DIR = Path(__file__).resolve().parent
_REPO    = _CIM_DIR.parent
sys.path.insert(0, str(_CIM_DIR))  # data_pipeline/ lives alongside scripts

from data_pipeline.hotspot_to_dnf import HotSpotToDNF  # type: ignore

# ── physics constants (EV6 / Example-2 package stack) ─────────────────────────
T_AMB   = 318.15       # K
K_SI    = 130.0        # W/(m·K)
RCP_SI  = 1_630_300.0  # J/(m³·K)
T_CHIP  = 150e-6       # m  silicon thickness

K_TIM   = 4.0
T_TIM   = 20e-6        # m

K_SP    = 237.0
T_SP    = 1e-3         # m

K_HS    = 237.0
T_HS    = 6.9e-3       # m

H_CONV  = 2777.78      # W/(m²·K)  (r_convec=0.1 K/W, s_sink=60mm)

N = 64  # grid cells per side (same as EV6)

# Lumped vertical resistance from silicon top-face to ambient
# (half-thickness for each layer, then full convection resistance)
R_VERT = (T_TIM / (2 * K_TIM)
          + T_SP  / (2 * K_SP)
          + T_HS  / (2 * K_HS)
          + 1.0   / H_CONV)    # m²·K/W
H_EFF  = 1.0 / R_VERT          # W/(m²·K)
GAMMA  = H_EFF / T_CHIP        # W/(m³·K) — 2D+γ volumetric loss coefficient


# ── power grid builder ─────────────────────────────────────────────────────────

def build_power_grid(blocks: list, powers_W: np.ndarray,
                     Lx_m: float, Ly_m: float) -> np.ndarray:
    """
    Map per-tile power (W) to an N×N volumetric heat-generation grid [W/m³].

    cim.flp stores coordinates in mm; convert to meters here.
    Uses area-weighted overlap between tiles and grid cells.
    """
    dx = Lx_m / N
    dy = Ly_m / N
    Q  = np.zeros((N, N), dtype=np.float64)

    for blk, pwr in zip(blocks, powers_W):
        if pwr == 0.0:
            continue
        w_m  = blk["width"]    * 1e-3   # mm → m
        h_m  = blk["height"]   * 1e-3
        x0_m = blk["left_x"]   * 1e-3
        y0_m = blk["bottom_y"] * 1e-3

        q_blk = pwr / (w_m * h_m * T_CHIP)  # W/m³ within tile

        ix0 = max(0, int(np.floor(x0_m / dx)))
        ix1 = min(N, int(np.ceil((x0_m + w_m) / dx)))
        iy0 = max(0, int(np.floor(y0_m / dy)))
        iy1 = min(N, int(np.ceil((y0_m + h_m) / dy)))

        for ix in range(ix0, ix1):
            for iy in range(iy0, iy1):
                cx0, cx1 = ix * dx, (ix + 1) * dx
                cy0, cy1 = iy * dy, (iy + 1) * dy
                ox = max(0.0, min(cx1, x0_m + w_m) - max(cx0, x0_m))
                oy = max(0.0, min(cy1, y0_m + h_m) - max(cy0, y0_m))
                Q[ix, iy] += q_blk * (ox * oy) / (dx * dy)

    return Q


# ── 2D+γ DCT direct solve ──────────────────────────────────────────────────────

def steady_state_dct(Q: np.ndarray, Lx_m: float, Ly_m: float) -> np.ndarray:
    """
    Exact steady-state solve for 2D+γ equation on the silicon die:
      k ∇²T' - γ T' = -Q / t_chip      (T' = T - T_amb)

    DCT-II spectral form (ortho normalisation):
      T̂'_{mn} = Q̂_{mn} / (t_chip · (k · λ_{mn} + γ))

    Non-square eigenvalues:
      λ_{mn} = (π m / Lx)² + (π n / Ly)²

    Returns T (K) on N×N grid.
    """
    m = np.arange(N)
    mx, my = np.meshgrid(m, m, indexing="ij")   # (N, N)
    lam = (np.pi * mx / Lx_m) ** 2 + (np.pi * my / Ly_m) ** 2

    Q_hat   = dctn(Q, type=2, norm="ortho")
    T_hat   = Q_hat / (K_SI * lam + GAMMA)   # PDE: k∇²T' - γT' = -Q_vol → T̂' = Q̂/(kλ+γ)
    T_prime = idctn(T_hat, type=2, norm="ortho")
    return T_prime + T_AMB


# ── figure helper ──────────────────────────────────────────────────────────────

def save_figure(T: np.ndarray, Lx_mm: float, Ly_mm: float,
                label: str, out_path: Path, total_mW: float) -> None:
    T_max  = float(T.max())
    T_min  = float(T.min())
    hot    = np.unravel_index(np.argmax(T), T.shape)
    hx_mm  = hot[0] / N * Lx_mm
    hy_mm  = hot[1] / N * Ly_mm

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    im0 = axes[0].imshow(T.T, origin="lower", cmap="hot",
                         extent=[0, Lx_mm, 0, Ly_mm], aspect="auto")
    plt.colorbar(im0, ax=axes[0], label="T (K)")
    axes[0].set_title(f"Silicon surface T — {label}")
    axes[0].set_xlabel("x (mm)"); axes[0].set_ylabel("y (mm)")
    axes[0].plot(hx_mm, hy_mm, "c*", ms=14, label=f"Hotspot {T_max:.2f} K")
    axes[0].legend(fontsize=9)

    im1 = axes[1].imshow((T - T_AMB).T, origin="lower", cmap="inferno",
                         extent=[0, Lx_mm, 0, Ly_mm], aspect="auto")
    plt.colorbar(im1, ax=axes[1], label=f"ΔT above {T_AMB:.0f} K")
    axes[1].set_title(f"ΔT above ambient — {label}")
    axes[1].set_xlabel("x (mm)"); axes[1].set_ylabel("y (mm)")

    fig.suptitle(
        f"CIM PNF Thermal Field — {label}\n"
        f"P_total={total_mW:.2f} mW  |  "
        f"T: [{T_min:.2f}, {T_max:.2f}] K  |  "
        f"ΔT_max={T_max - T_AMB:.2f} K  |  "
        f"Hotspot ({hx_mm:.2f}, {hy_mm:.2f}) mm",
        fontsize=10,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure  → {out_path}")


# ── main case runner ───────────────────────────────────────────────────────────

def run_case(label: str, flp_path: Path, ptrace_path: Path,
             results_dir: Path) -> dict:
    print(f"\n{'='*64}")
    print(f"  CIM PNF — {label}")
    print(f"{'='*64}")

    conv = HotSpotToDNF(str(flp_path.parent))
    conv.parse_floorplan(str(flp_path))
    conv.parse_ptrace(str(ptrace_path))

    Lx_mm, Ly_mm, _, _ = conv.get_chip_dimensions()  # mm (cim.flp units)
    Lx_m = Lx_mm * 1e-3
    Ly_m = Ly_mm * 1e-3

    powers_W   = conv.power_trace[0]
    total_mW   = float(powers_W.sum() * 1e3)

    print(f"  Chip bounding box : {Lx_mm:.4f} × {Ly_mm:.4f} mm")
    print(f"  Total power       : {total_mW:.3f} mW")
    print(f"  H_eff (lumped pkg): {H_EFF:.1f} W/(m²·K)")
    print(f"  γ                 : {GAMMA:.4e} W/(m³·K)")
    print(f"  Grid              : {N}×{N}  dx={Lx_mm/N:.3f} mm  dy={Ly_mm/N:.3f} mm")

    t0 = time.perf_counter()
    Q    = build_power_grid(conv.blocks, powers_W, Lx_m, Ly_m)
    T_ss = steady_state_dct(Q, Lx_m, Ly_m)
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    T_max = float(T_ss.max())
    T_min = float(T_ss.min())
    hot   = np.unravel_index(np.argmax(T_ss), T_ss.shape)
    hx_mm = hot[0] / N * Lx_mm
    hy_mm = hot[1] / N * Ly_mm

    Q_check_mW = float(Q.sum() * (Lx_m / N) * (Ly_m / N) * T_CHIP * 1e3)

    print(f"\n  --- Results ---")
    print(f"  T_ambient : {T_AMB:.2f} K")
    print(f"  T_min     : {T_min:.4f} K  (ΔT = {T_min-T_AMB:.4f} K)")
    print(f"  T_max     : {T_max:.4f} K  (ΔT = {T_max-T_AMB:.4f} K)")
    print(f"  Hotspot   : grid cell ({hot[0]}, {hot[1]}) → ({hx_mm:.3f}, {hy_mm:.3f}) mm")
    print(f"  Q grid check: {Q_check_mW:.3f} mW  (ptrace sum = {total_mW:.3f} mW)")
    print(f"  Solve time: {elapsed_ms:.2f} ms (DCT direct solve)")

    # Identify which tile the hotspot falls in
    for blk in conv.blocks:
        bx0, bx1 = blk["left_x"], blk["left_x"] + blk["width"]
        by0, by1 = blk["bottom_y"], blk["bottom_y"] + blk["height"]
        if bx0 <= hx_mm <= bx1 and by0 <= hy_mm <= by1:
            print(f"  Hotspot tile: {blk['name']}  "
                  f"({blk['left_x']:.3f}–{bx1:.3f} mm × "
                  f"{blk['bottom_y']:.3f}–{by1:.3f} mm)")
            break

    # Save
    results_dir.mkdir(parents=True, exist_ok=True)
    slug    = label.lower().replace(" ", "_").replace("-", "_")
    npy_out = results_dir / f"cim_T_{slug}.npy"
    np.save(npy_out, T_ss)
    print(f"  Field   → {npy_out}")

    fig_out = results_dir / f"cim_T_{slug}.png"
    save_figure(T_ss, Lx_mm, Ly_mm, label, fig_out, total_mW)

    meta = {
        "label":           label,
        "flp":             str(flp_path),
        "ptrace":          str(ptrace_path),
        "chip_Lx_mm":      Lx_mm,
        "chip_Ly_mm":      Ly_mm,
        "N":               N,
        "t_chip_um":       T_CHIP * 1e6,
        "k_si":            K_SI,
        "H_eff":           H_EFF,
        "gamma":           GAMMA,
        "T_amb_K":         T_AMB,
        "total_power_mW":  total_mW,
        "Q_grid_check_mW": Q_check_mW,
        "T_min_K":         T_min,
        "T_max_K":         T_max,
        "DT_max_K":        T_max - T_AMB,
        "hotspot_grid":    [int(hot[0]), int(hot[1])],
        "hotspot_mm":      [round(hx_mm, 4), round(hy_mm, 4)],
        "solve_ms":        round(elapsed_ms, 3),
        "npy_out":         str(npy_out),
        "fig_out":         str(fig_out),
    }
    json_out = results_dir / f"cim_meta_{slug}.json"
    with open(json_out, "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"  Meta    → {json_out}")

    return meta


# ── entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description="CIM PNF thermal solver")
    ap.add_argument("--steady", action="store_true", help="Run steady-state case only")
    ap.add_argument("--peak",   action="store_true", help="Run peak case only")
    args = ap.parse_args()

    run_steady = (not args.peak) or args.steady
    run_peak   = (not args.steady) or args.peak
    if args.steady and args.peak:
        run_steady = run_peak = True

    results_dir = _CIM_DIR / "results"

    print("\n" + "="*64)
    print("  CIM Thermal Twin — PNF Solver")
    print(f"  Physics: 2D+γ DCT steady-state (EV6 / Example-2 stack)")
    print(f"  R_vert = {R_VERT*1e6:.1f} µm²·K/W   H_eff = {H_EFF:.1f} W/(m²·K)")
    print("="*64)

    results = {}

    if run_steady:
        results["steady"] = run_case(
            label      = "steady-state",
            flp_path   = _CIM_DIR / "cim.flp",
            ptrace_path= _CIM_DIR / "cim_steady.ptrace",
            results_dir= results_dir,
        )

    if run_peak:
        results["peak"] = run_case(
            label      = "peak",
            flp_path   = _CIM_DIR / "cim.flp",
            ptrace_path= _CIM_DIR / "cim.ptrace",
            results_dir= results_dir,
        )

    if "steady" in results and "peak" in results:
        ss  = results["steady"]
        pk  = results["peak"]
        print(f"\n{'='*64}")
        print("  Comparison — steady-state vs peak")
        print(f"{'='*64}")
        print(f"  {'Metric':<22} {'Steady':>12} {'Peak':>12} {'Ratio':>8}")
        print(f"  {'-'*56}")
        print(f"  {'Total power (mW)':<22} {ss['total_power_mW']:>12.3f} {pk['total_power_mW']:>12.3f} "
              f"{pk['total_power_mW']/ss['total_power_mW']:>7.1f}×")
        print(f"  {'T_max (K)':<22} {ss['T_max_K']:>12.4f} {pk['T_max_K']:>12.4f}")
        print(f"  {'ΔT_max (K)':<22} {ss['DT_max_K']:>12.4f} {pk['DT_max_K']:>12.4f} "
              f"{pk['DT_max_K']/ss['DT_max_K']:>7.1f}×")
        print(f"  {'Hotspot (mm)':<22} ({ss['hotspot_mm'][0]:.2f},{ss['hotspot_mm'][1]:.2f}) "
              f"       ({pk['hotspot_mm'][0]:.2f},{pk['hotspot_mm'][1]:.2f})")


if __name__ == "__main__":
    main()
