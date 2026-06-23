# CIM Thermal Twin — PNF Results

## Overview

CIM (Compute-In-Memory) accelerator thermal field computed by the PNF solver,
using floorplan and power traces extracted from NeuroSIM V1.0 Monolithic3D
(VGG8 on CIFAR-10). Same physics pipeline as EV6 / Example-2 in
`HOT_Spot_experiment/`.

---

## Inputs

| File | Description |
|---|---|
| `cim.flp` | 47-tile non-overlapping floorplan (uniform cell grid, mm) |
| `cim_steady.ptrace` | Steady-state per-tile power: duty-cycle-scaled, 54.68 mW total |
| `cim.ptrace` | Peak per-tile power: instantaneous active-phase, 1192.7 mW total |

**Floorplan:** 47 tiles — 34 CM (0.890 × 0.890 mm) + 13 NM (1.404 × 1.404 mm)
across 8 VGG8 layers. Bounding box: 9.828 × 9.314 mm, 7-column uniform grid,
cell pitch = 1.404 mm.

---

## Solver

**Script:** `cim_thermal_twin/run_pnf_cim.py`

**Method:** 2D + γ DCT direct solve (steady-state, exact):

```
k ∇²T' − γ T' = −Q_vol     (T' = T − T_amb)
T̂'_{mn} = Q̂_{mn} / (k · λ_{mn} + γ)
λ_{mn} = (π m / Lx)² + (π n / Ly)²    [non-square chip]
```

**Package stack** (same as EV6 / Example-2):

| Layer | k (W/m·K) | t |
|---|---|---|
| Silicon die | 130.0 | 150 µm |
| TIM | 4.0 | 20 µm |
| Spreader (Al) | 237.0 | 1 mm |
| Heatsink (Al) | 237.0 | 6.9 mm |
| Convection | — | h_conv = 2777.78 W/(m²·K) |

Lumped vertical conductance: H_eff = 2637 W/(m²·K), γ = 1.758×10⁷ W/(m³·K).

Grid: N = 64 × 64, T_amb = 318.15 K.

---

## Phase 1 — Steady-State Field

**Input:** `cim_steady.ptrace` (duty-cycle-averaged power, layer-by-layer mode,
total inference latency = 1.2999 ms)

| Metric | Value |
|---|---|
| Total power | 54.68 mW |
| T_ambient | 318.15 K |
| T_min | 318.21 K (ΔT = +0.06 K) |
| **T_max** | **318.82 K (ΔT = +0.67 K)** |
| Hotspot location | (2.15, 0.00) mm — cell (14, 0) |
| **Hotspot tile** | **layer1_tile0** (NM, 1.404–2.808 × 0–1.404 mm) |
| Solve time | 2 ms |

**Output:** `results/cim_T_steady_state.npy` (64×64, K), `results/cim_T_steady_state.png`

**Sanity check:** `layer1_tile0` is the highest-power tile in the steady-state trace
(16.17 mW, 2× the next highest). ΔT_mean = P / (Lx·Ly·H_eff) = 55 mW / (91.6 mm² × 2637) = 0.23 K;
hotspot at 0.67 K ≈ 3× mean — consistent with a concentrated NM tile source.

---

## Phase 2 — Peak / Worst-Case Field

**Input:** `cim.ptrace` (instantaneous active-phase power during the active layer's
inference window — layer 6 dominates with 32 CM tiles × 16.83 mW = 538 mW)

| Metric | Value |
|---|---|
| Total power | 1192.7 mW |
| T_ambient | 318.15 K |
| T_min | 320.87 K (ΔT = +2.72 K) |
| **T_max** | **325.63 K (ΔT = +7.48 K)** |
| Hotspot location | (9.67, 0.00) mm — cell (63, 0) |
| **Hotspot tile** | **layer4_tile0** (NM, 8.424–9.828 × 0–1.404 mm) |
| Solve time | 2 ms |

**Output:** `results/cim_T_peak.npy` (64×64, K), `results/cim_T_peak.png`

**Hotspot shift:** In steady-state, layer1_tile0 (highest average power) dominates.
Under peak load, layer4_tile0 becomes the hotspot — it occupies the bottom-right
corner of the chip, adjacent to layer5_tile3 (56.72 mW, the single highest-power
tile in the peak trace). The Neumann BC (zero-flux chip edge) effectively mirrors
heat sources at the boundary, amplifying the corner temperature. The large distributed
layer6 load (32 × 16.83 mW = 538 mW, rows 3–8) lifts the entire floor by ~2.7 K.

---

## Steady vs Peak Comparison

| Metric | Steady | Peak | Ratio |
|---|---|---|---|
| Total power | 54.68 mW | 1192.7 mW | 21.8× |
| ΔT_max | 0.67 K | 7.48 K | 11.1× |
| Hotspot tile | layer1_tile0 | layer4_tile0 | shifted |
| Hotspot (mm) | (2.15, 0.00) | (9.67, 0.00) | both y=0 row |

The ΔT ratio (11.1×) is lower than the power ratio (21.8×) because the spatial
distribution of power changes between cases: peak power is concentrated in NM tiles
(layers 0–5) and layer6 (32 CM tiles), shifting the hotspot to the corner; the
duty-cycle weighting in steady-state lifts layer1 (highest average per-tile load)
to the top.

---

## Provenance

- NeuroSIM simulation: `external/3D_NeuroSim_V1.0/Monolithic3D/NeuroSIM/main.cpp`
  (instrumented with append-only dump blocks; simulation logic unchanged)
- Floorplan extraction: uniform cell grid (cell = max tile dim = 1.404 mm)
- Power extraction: layer-by-layer mode, VGG8 CIFAR-10, technode ≤ 22 nm (ζ=1.23 applied)
- PNF solver: `run_pnf_cim.py`, same 2D+γ DCT physics as EV6 Phase 3a

---

## Phase 4 — Transient PNF vs FEM (VGG8 layer-by-layer)

### Setup

| Parameter | Value |
|---|---|
| Trace | `cim_transient.ptrace` — 65 timesteps, dt = 20 µs |
| Total time | 1.3000 ms (≈ full VGG8 inference) |
| PNF method | Per-mode backward Euler (DCT-II, spectral) |
| FEM method | scikit-fem Q1, N=64×64, LU pre-factored, backward Euler |
| PDE | ρcp ∂T'/∂t = k∇²T' − γT' + Q_vol, cold start (T' = 0) |
| Grid | 64×64, same for both |

### Phase 2 — Fields produced

| Field | Shape | T range (K) |
|---|---|---|
| PNF | (65, 64, 64) | [318.150, 318.193] |
| FEM | (65, 64, 64) | [318.150, 318.193] |

Saved: `results/cim_T_pnf_transient.npy`, `results/cim_T_fem_transient.npy`

### Phase 3 — Accuracy + speed

| Metric | Mean | Max | Min |
|---|---|---|---|
| Rel-L2 error | 0.1996 | 0.3780 | 0.104832 |
| Max \|ΔT\| (K) | 0.0064 | 0.0114 | 0.000305 |
| Hotspot loc err (mm) | 0.566 | 1.894 | 0.3071 |

| Solver | Total (ms) | Per step (ms) | Speedup |
|---|---|---|---|
| PNF | 14.3 | 0.22 | 8.8× |
| FEM | 125.7 | 1.93 | 1× (ref) |

**Hotspot travel:** PNF x-range = 2.15 mm, FEM x-range = 1.69 mm —
hotspot moves across chip as VGG8 layers fire sequentially.

**Figures:** `results/cim_transient_field_comparison.png` (PNF/FEM/diff at 4 timesteps),
`results/cim_transient_hotspot.png` (hotspot x,y vs time).

---

## Phase 5 — Sustained-Load Transient (400 ms, ~308 inferences)

### Why
Single-inference run (Phase 4) warmed only ~0.04 K because τ ≈ 93 ms ≫ 1.3 ms inference.
This phase tiles the inference 307.7× to reach ~98.7 % of steady-state ΔT.

### Setup

| Parameter | Value |
|---|---|
| Trace | `cim_sustained.ptrace` — 2000 steps, dt = 200 µs |
| Total time | 400 ms  (4.31 τ) |
| Full inferences | 307.7 |
| Energy consistency | 1.08 % max rel error vs cim_steady.ptrace |
| PDE / stack | Same 2D+γ, same package stack as all prior phases |

### Phase 2 — Fields produced

Both solvers ran 2000 steps (snapshots every 10.0 ms).

| Solver | T_max final (K) | ΔT_max final (K) | wall (ms) |
|---|---|---|---|
| PNF | 318.8252 | 0.6752 | 852 |
| FEM | 318.7762 | 0.6262 | 4221 |

Estimated ΔT_ss (back-extrapolated): **0.6843 K** — consistent with Phase 1 (0.6682 K).
Final ΔT = **98.7 % of steady state**.

### Phase 3 — Accuracy + speed

| Metric | Mean | Max | Min |
|---|---|---|---|
| Rel-L2 error | 0.0591 | 0.3094 | 0.0511 |
| Max \|ΔT\| (K) | 0.04315 | 0.05185 | 0.00238 |
| Hotspot loc err (mm) | 0.099 | 0.423 | 0.000 |

| Solver | Total (ms) | Per step (ms) | Speedup |
|---|---|---|---|
| PNF | 852 | 0.43 | 5.0× |
| FEM | 4221 | 2.11 | 1× |

**Moving hotspot:** PNF x-range = 0.00–2.15 mm,
FEM x-range = 0.31–2.15 mm.
Hotspot cycles between tiles as layers fire, riding on the rising thermal baseline.

**Figures:** `results/cim_sustained_heating_curve.png`,
`results/cim_sustained_field_snapshots.png`, `results/cim_sustained_hotspot.png`.
