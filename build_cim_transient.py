"""
Build cim_transient.ptrace — multi-row power trace for VGG8 CIM transient PNF/FEM comparison.

Per-layer latency is derived from the ratio:
    lat[L] / total_lat ≈ steady_power[L] / peak_power[L]
(exact when leakage ≈ 0; error < ~1% for all layers here).

VGG8 runs layer-by-layer (not pipelined): tiles in layer L carry peak power
only during [t_start[L], t_end[L]]; all other tiles carry 0 W (leakage neglected).

Outputs:
    cim_transient.ptrace   — TSV, header row + N_STEPS power rows, same tile order as cim.ptrace
    results/transient_schedule.json — schedule metadata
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

# ── parameters ─────────────────────────────────────────────────────────────────

CHIP_LAT  = 1.2999e-3   # s  (total VGG8 inference latency from NeuroSim)
DT        = 20e-6        # s  (20 µs timestep)
N_STEPS   = int(np.ceil(CHIP_LAT / DT))  # = 65

FLP    = _CIM_DIR / "cim.flp"
PTRACE = _CIM_DIR / "cim.ptrace"
SS_PTRACE = _CIM_DIR / "cim_steady.ptrace"
OUT    = _CIM_DIR / "cim_transient.ptrace"
META   = _CIM_DIR / "results" / "transient_schedule.json"

# ── parse inputs ───────────────────────────────────────────────────────────────

def parse_ptrace(path: Path) -> tuple[list[str], np.ndarray]:
    """Return (tile_names, power_array shape (1, n_tiles)) from a single-row ptrace."""
    with open(path) as f:
        header = f.readline().strip().split("\t")
        values = [float(v) for v in f.readline().strip().split("\t")]
    return header, np.array(values)


def main() -> None:
    conv = HotSpotToDNF(str(_CIM_DIR))
    conv.parse_floorplan(str(FLP))

    tile_names, peak_W  = parse_ptrace(PTRACE)
    _,          steady_W = parse_ptrace(SS_PTRACE)

    assert len(tile_names) == len(peak_W) == len(steady_W), "ptrace column mismatch"
    n_tiles = len(tile_names)

    # ── derive per-layer tile membership ───────────────────────────────────────
    # tile names are "layerL_tileT" — group by L
    layer_ids = []
    for name in tile_names:
        layer_ids.append(int(name.split("_")[0].replace("layer", "")))
    layer_ids = np.array(layer_ids)
    n_layers  = layer_ids.max() + 1

    # per-layer: one representative tile index (all tiles in a layer have same power)
    layer_rep = {}
    for L in range(n_layers):
        idx = np.where(layer_ids == L)[0]
        layer_rep[L] = idx[0]   # first tile in layer L

    # ── per-layer latency: lat[L] = CHIP_LAT * steady[L] / peak[L] ─────────────
    raw_lat = np.zeros(n_layers)
    for L in range(n_layers):
        r = layer_rep[L]
        p = peak_W[r]
        s = steady_W[r]
        raw_lat[L] = CHIP_LAT * (s / p) if p > 0 else 0.0

    # normalise so latencies sum exactly to CHIP_LAT
    lat = raw_lat * (CHIP_LAT / raw_lat.sum())

    # cumulative start/end times
    t_start = np.concatenate([[0.0], np.cumsum(lat[:-1])])
    t_end   = np.cumsum(lat)

    print(f"Chip total latency : {CHIP_LAT*1e3:.4f} ms")
    print(f"dt                 : {DT*1e6:.1f} µs")
    print(f"N_STEPS            : {N_STEPS}")
    print()
    print(f"{'Layer':<8} {'nTiles':<8} {'lat (µs)':<12} {'t_start (µs)':<15} {'t_end (µs)':<12}"
          f" {'peak_tile (mW)':<16} {'steady_tile (mW)'}")
    print("-" * 85)
    for L in range(n_layers):
        r = layer_rep[L]
        n_t = int((layer_ids == L).sum())
        print(f"  {L:<6} {n_t:<8} {lat[L]*1e6:<12.2f} {t_start[L]*1e6:<15.2f} {t_end[L]*1e6:<12.2f}"
              f" {peak_W[r]*1e3:<16.4f} {steady_W[r]*1e3:.4f}")

    # ── build transient trace ─────────────────────────────────────────────────
    # shape: (N_STEPS, n_tiles)  — power in W
    trace = np.zeros((N_STEPS, n_tiles), dtype=np.float64)

    # time at centre of each step
    t_mid = (np.arange(N_STEPS) + 0.5) * DT

    # Overlap-weighted assignment: each step gets (overlap_duration/DT) * peak_power.
    # This correctly handles sub-timestep layers (lat < DT) by distributing their
    # energy into whichever step(s) they overlap.
    for step in range(N_STEPS):
        step_t0 = step * DT
        step_t1 = step_t0 + DT
        for L in range(n_layers):
            overlap = max(0.0, min(step_t1, t_end[L]) - max(step_t0, t_start[L]))
            if overlap > 0:
                frac = overlap / DT
                mask = (layer_ids == L)
                trace[step, mask] += frac * peak_W[mask]

    # ── energy consistency check ──────────────────────────────────────────────
    # Analytical reference: time_avg[tile] = peak_W[tile] * lat[L_of_tile] / CHIP_LAT ≈ steady_W
    analytical_avg = np.zeros(n_tiles)
    for L in range(n_layers):
        mask = (layer_ids == L)
        analytical_avg[mask] = peak_W[mask] * lat[L] / CHIP_LAT

    # Numerical from trace: integral / CHIP_LAT (trapezoidal with uniform DT)
    numerical_avg = trace.sum(axis=0) * DT / CHIP_LAT

    rel_err = np.abs(numerical_avg - steady_W) / (steady_W + 1e-12)
    max_rel_err = float(rel_err.max())
    mean_rel_err = float(rel_err.mean())

    print()
    print(f"Energy consistency (time-avg vs steady ptrace):")
    print(f"  Max  rel error : {max_rel_err*100:.2f}%")
    print(f"  Mean rel error : {mean_rel_err*100:.2f}%")

    # total energy dissipated in transient trace (integral ≈ sum * DT)
    total_energy_mJ = float(trace.sum(axis=1).sum() * DT * 1e3)  # mJ
    peak_total_mW   = float(peak_W.sum() * 1e3)
    steady_total_mW = float(steady_W.sum() * 1e3)
    print(f"\n  Total power (steady ptrace)    : {steady_total_mW:.3f} mW")
    print(f"  Total power (peak ptrace)      : {peak_total_mW:.3f} mW")
    print(f"  Chip energy over {CHIP_LAT*1e3:.4f} ms     : {total_energy_mJ:.4f} mJ")

    # ── write cim_transient.ptrace ────────────────────────────────────────────
    with open(OUT, "w") as f:
        f.write("\t".join(tile_names) + "\n")
        for step in range(N_STEPS):
            f.write("\t".join(f"{v:.8e}" for v in trace[step]) + "\n")
    print(f"\ncim_transient.ptrace → {OUT}  ({N_STEPS} rows × {n_tiles} cols)")

    # ── write schedule metadata ───────────────────────────────────────────────
    META.parent.mkdir(parents=True, exist_ok=True)
    schedule = {
        "CHIP_LAT_ms": CHIP_LAT * 1e3,
        "dt_us":       DT * 1e6,
        "N_STEPS":     N_STEPS,
        "n_tiles":     n_tiles,
        "n_layers":    n_layers,
        "layers": [
            {
                "layer":       L,
                "n_tiles":     int(int((layer_ids == L).sum())),
                "lat_us":      float(lat[L] * 1e6),
                "t_start_us":  float(t_start[L] * 1e6),
                "t_end_us":    float(t_end[L] * 1e6),
                "peak_mW_per_tile":   float(peak_W[layer_rep[L]] * 1e3),
                "steady_mW_per_tile": float(steady_W[layer_rep[L]] * 1e3),
            }
            for L in range(n_layers)
        ],
        "energy_check": {
            "max_rel_err_pct":  max_rel_err * 100,
            "mean_rel_err_pct": mean_rel_err * 100,
        },
    }
    class _NpEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.integer,)): return int(obj)
            if isinstance(obj, (np.floating,)): return float(obj)
            return super().default(obj)

    with open(META, "w") as f:
        json.dump(schedule, f, indent=2, cls=_NpEncoder)
    print(f"Schedule metadata  → {META}")


if __name__ == "__main__":
    main()
