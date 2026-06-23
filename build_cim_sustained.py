"""
build_cim_sustained.py  —  Phase 1: sustained-load CIM power trace.

Tiles the single-inference VGG8 layer schedule repeatedly for TOTAL_TIME seconds
so the chip actually heats up toward steady state (τ ≈ 93 ms).

Parameters chosen:
  DT         = 200 µs   (resolves dominant layer windows; keeps N_steps manageable)
  TOTAL_TIME = 400 ms   (= 4.31 τ  →  1 − e^{−4.31} ≈ 98.7 % of steady-state ΔT)

Per-layer latency derived identically to build_cim_transient.py:
  lat[L] / CHIP_LAT ≈ steady[L] / peak[L]   (exact when leakage ≈ 0; error < 1 %)

During each step, the contribution from each layer is overlap-weighted, including
steps that straddle an inference-cycle boundary (correct energy accounting).

Output: cim_sustained.ptrace   (N_STEPS rows × 47 cols)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_CIM_DIR = Path(__file__).resolve().parent
_REPO    = _CIM_DIR.parent
sys.path.insert(0, str(_CIM_DIR))  # data_pipeline/ lives alongside scripts
from data_pipeline.hotspot_to_dnf import HotSpotToDNF  # type: ignore

# ── run parameters ─────────────────────────────────────────────────────────────
CHIP_LAT   = 1.2999e-3        # s  — one VGG8 inference
TAU        = 1_630_300.0 / (1.0 / (20e-6/(2*4.0) + 1e-3/(2*237.0)
                               + 6.9e-3/(2*237.0) + 1.0/2777.78) / 150e-6)
DT         = 200e-6           # s  — timestep for sustained trace
TOTAL_TIME = 400e-3           # s  — 4.31 τ → ~98.7 % of steady-state ΔT
N_STEPS    = int(round(TOTAL_TIME / DT))   # = 2000

FLP       = _CIM_DIR / "cim.flp"
PTRACE    = _CIM_DIR / "cim.ptrace"
SS_PTRACE = _CIM_DIR / "cim_steady.ptrace"
OUT       = _CIM_DIR / "cim_sustained.ptrace"
META      = _CIM_DIR / "results" / "sustained_schedule.json"


def parse_ptrace(path: Path):
    with open(path) as f:
        header = f.readline().strip().split("\t")
        values = [float(v) for v in f.readline().strip().split("\t")]
    return header, np.array(values)


def main():
    _, peak_W   = parse_ptrace(PTRACE)
    _, steady_W = parse_ptrace(SS_PTRACE)
    tile_names, _ = parse_ptrace(PTRACE)

    n_tiles = len(tile_names)
    layer_ids = np.array([int(n.split("_")[0].replace("layer", "")) for n in tile_names])
    n_layers  = layer_ids.max() + 1

    # ── per-layer latency ─────────────────────────────────────────────────────
    raw_lat = np.zeros(n_layers)
    for L in range(n_layers):
        r = np.where(layer_ids == L)[0][0]
        raw_lat[L] = CHIP_LAT * (steady_W[r] / peak_W[r]) if peak_W[r] > 0 else 0.0
    lat      = raw_lat * (CHIP_LAT / raw_lat.sum())   # normalise to sum = CHIP_LAT
    t_start  = np.concatenate([[0.0], np.cumsum(lat[:-1])])
    t_end    = np.cumsum(lat)

    tau_actual = TAU
    frac_ss = 1.0 - np.exp(-TOTAL_TIME / tau_actual)

    print(f"Thermal τ            : {tau_actual*1e3:.2f} ms")
    print(f"DT                   : {DT*1e6:.0f} µs")
    print(f"TOTAL_TIME           : {TOTAL_TIME*1e3:.0f} ms  ({TOTAL_TIME/tau_actual:.2f} τ)")
    print(f"N_STEPS              : {N_STEPS}")
    print(f"Full inferences      : {TOTAL_TIME/CHIP_LAT:.1f}")
    print(f"Expected ΔT fraction : {frac_ss*100:.1f} % of steady state")
    print()

    # ── build trace (overlap-weighted, handles inference-boundary wrapping) ───
    trace = np.zeros((N_STEPS, n_tiles), dtype=np.float64)

    for step in range(N_STEPS):
        step_t0 = step * DT
        step_t1 = step_t0 + DT

        # position within current inference cycle
        t_local0 = step_t0 % CHIP_LAT
        # handle step potentially spanning more than one full inference cycle
        # (won't happen for DT=200µs < CHIP_LAT=1.3ms, but general)
        remaining = DT
        t_cur     = t_local0

        while remaining > 1e-15:
            # advance to the end of the current inference or end of step
            advance   = min(remaining, CHIP_LAT - t_cur)
            t_end_seg = t_cur + advance

            for L in range(n_layers):
                overlap = max(0.0, min(t_end_seg, t_end[L]) - max(t_cur, t_start[L]))
                if overlap > 0.0:
                    trace[step, layer_ids == L] += (overlap / DT) * peak_W[layer_ids == L]

            remaining -= advance
            t_cur      = 0.0   # next segment starts at beginning of cycle

    # ── energy-consistency check ──────────────────────────────────────────────
    numerical_avg = trace.sum(axis=0) * DT / TOTAL_TIME
    rel_err = np.abs(numerical_avg - steady_W) / (steady_W + 1e-15)

    print(f"Energy consistency (numerical avg vs cim_steady.ptrace):")
    print(f"  Max  rel error : {rel_err.max()*100:.3f} %")
    print(f"  Mean rel error : {rel_err.mean()*100:.3f} %")
    total_energy_mJ = float(trace.sum(axis=1).sum() * DT * 1e3)
    print(f"  Total chip energy over {TOTAL_TIME*1e3:.0f} ms : {total_energy_mJ:.4f} mJ")
    print()

    # layer schedule summary (single inference)
    print(f"{'Layer':<7} {'nTiles':<8} {'lat (µs)':<12} {'t_start (µs)':<15}"
          f" {'t_end (µs)':<12} {'peak/tile (mW)':<18} {'steady/tile (mW)'}")
    print("-" * 88)
    for L in range(n_layers):
        r   = np.where(layer_ids == L)[0][0]
        n_t = int((layer_ids == L).sum())
        print(f"  {L:<5} {n_t:<8} {lat[L]*1e6:<12.2f} {t_start[L]*1e6:<15.2f}"
              f" {t_end[L]*1e6:<12.2f} {peak_W[r]*1e3:<18.4f} {steady_W[r]*1e3:.4f}")

    # ── write output ──────────────────────────────────────────────────────────
    with open(OUT, "w") as f:
        f.write("\t".join(tile_names) + "\n")
        for step in range(N_STEPS):
            f.write("\t".join(f"{v:.8e}" for v in trace[step]) + "\n")
    print(f"\ncim_sustained.ptrace → {OUT}  ({N_STEPS} rows × {n_tiles} cols)")

    META.parent.mkdir(parents=True, exist_ok=True)

    class _NpEnc(json.JSONEncoder):
        def default(self, o):
            if isinstance(o, (np.integer,)): return int(o)
            if isinstance(o, (np.floating,)): return float(o)
            return super().default(o)

    with open(META, "w") as f:
        json.dump({
            "DT_us": DT * 1e6,
            "TOTAL_TIME_ms": TOTAL_TIME * 1e3,
            "N_STEPS": N_STEPS,
            "CHIP_LAT_ms": CHIP_LAT * 1e3,
            "n_inferences": TOTAL_TIME / CHIP_LAT,
            "tau_ms": tau_actual * 1e3,
            "tau_multiples": TOTAL_TIME / tau_actual,
            "expected_frac_ss_pct": frac_ss * 100,
            "energy_check": {
                "max_rel_err_pct": float(rel_err.max() * 100),
                "mean_rel_err_pct": float(rel_err.mean() * 100),
            },
        }, f, indent=2, cls=_NpEnc)
    print(f"Metadata            → {META}")


if __name__ == "__main__":
    main()
