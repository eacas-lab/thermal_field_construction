# CIM Thermal Field Construction: PNF vs FEM

Numerical validation that a **Physics-Informed Neural Field (PNF)** 2D+γ solver correctly
reproduces the transient and steady-state thermal field of a Compute-in-Memory (CIM) RRAM
accelerator chip, using scikit-fem Q1 finite elements as the unambiguous ground-truth reference.

Part of a larger research effort:
> **"From PDEs to Kernels: Real-Time Scientific Digital Twins with Structural Physics
> Guarantees"** — PI: Mohamed Ibrahim, UT Dallas, DOE ECRP Proposal.

---

## What is in this repo

| File / Directory | Description |
|---|---|
| `cim.flp` | VGG8 chip floorplan (41 tiles, 8.4×9.8 mm, HotSpot format) |
| `cim.ptrace` | VGG8 peak per-tile power map (1 row × 41 cols, W) |
| `cim_steady.ptrace` | VGG8 steady-state (time-averaged) power map |
| `cim_transient.ptrace` | VGG8 per-inference transient schedule (65 steps, dt=20 µs) |
| `cim_sustained.ptrace` | VGG8 sustained-load schedule (2000 steps, dt=200 µs, 400 ms) |
| `cim_resnet18.flp` | ResNet18 chip floorplan (41 tiles, same 8.4×9.8 mm grid) |
| `cim_resnet18.ptrace` | ResNet18 peak power map |
| `cim_resnet18_steady.ptrace` | ResNet18 steady-state power map |
| `run_pnf_cim.py` | Steady-state PNF solver — reproduces `results/cim_T_*.npy` |
| `run_cim_transient.py` | Transient PNF + FEM (65 steps); produces field arrays and figures |
| `run_cim_sustained.py` | Sustained-load PNF + FEM (2000 steps); heating curve |
| `build_cim_transient.py` | Constructs `cim_transient.ptrace` from `cim.ptrace` |
| `build_cim_sustained.py` | Constructs `cim_sustained.ptrace` from `cim.ptrace` |
| `generate_resnet18_records.py` | Extracts ResNet18 layout+power from NeuroSim (requires NeuroSim) |
| `data_pipeline/` | `HotSpotToDNF` converter: parses `.flp`/`.ptrace` → numpy arrays |
| `results/` | Pre-computed outputs: temperature fields (`.npy`), figures (`.png`), metadata |
| `RESULTS.md` | Detailed experiment log with quantitative results tables |

---

## Quick start

```bash
pip install -r requirements.txt

# Steady-state PNF field (VGG8)
python run_pnf_cim.py

# Single-inference transient PNF vs FEM (VGG8, 65 steps)
python build_cim_transient.py   # builds cim_transient.ptrace
python run_cim_transient.py

# Sustained-load PNF vs FEM (VGG8, 400 ms, 2000 steps)
python build_cim_sustained.py   # builds cim_sustained.ptrace
python run_cim_sustained.py
```

Pre-computed outputs are already in `results/`; re-running the scripts regenerates them.

### Regenerating the ResNet18 layout (optional)

`generate_resnet18_records.py` requires the **NeuroSim** binary (see provenance below).
The pre-generated `cim_resnet18.flp` and `cim_resnet18*.ptrace` files are included in this
repo so this step can be skipped.

---

## PDE and solver

Both PNF and FEM solve the same 2D+γ transient PDE on the chip die:

```
ρcₚ ∂T'/∂t = k ∇²T' − γ T' + Q_vol(x,y,t)
```

where T' = T − T_amb, and γ = H_eff / t_chip encodes vertical heat loss through the package
stack (TIM → spreader → heatsink → convection).

**PNF (backward-Euler DCT):** Solves each DCT mode independently per timestep — exact per mode,
no spatial approximation. O(N² log N) per step.

**FEM reference:** scikit-fem Q1 elements on a 64×64 uniform quad mesh, LU-factored once.

---

## Key results (VGG8, from `RESULTS.md`)

| Comparison | PNF speedup | Max |ΔT| (K) |
|---|---|---|
| Steady-state PNF vs FEM | — | < 0.001 |
| Single inference transient (65 steps) | **8.8×** | 0.011 |
| Sustained 400 ms load (2000 steps) | **5.0×** | 0.052 |

---

## Tools and Data Provenance

### DNN+NeuroSim — CIM layout and power map

The chip floorplan (`.flp`) and per-tile power maps (`.ptrace`) for VGG8 and ResNet18 were
extracted from **DNN+NeuroSim V1.0** (Monolithic3D variant). Please cite the following if you
use these files:

1. X. Peng, S. Huang, Y. Luo, X. Sun, S. Yu, "DNN+NeuroSim: An End-to-End Benchmarking
   Framework for Compute-in-Memory Accelerators with Versatile Device Technologies," *IEEE
   International Electron Devices Meeting (IEDM)*, 2019.
   doi:[10.1109/IEDM19573.2019.8993491](https://doi.org/10.1109/IEDM19573.2019.8993491)

2. X. Peng, W. Chakraborty, A. Kaul, W. Shim, M. S. Bakir, S. Datta, S. Yu, "Benchmarking
   Monolithic 3D Integration for Compute-in-Memory Accelerators with Versatile Memory
   Technologies," *IEEE International Electron Devices Meeting (IEDM)*, 2020.

3. A. Lu, X. Peng, W. Li, H. Jiang, S. Yu, "NeuroSim Simulator for Compute-in-Memory Hardware
   Accelerator: Validation and Benchmark," *Frontiers in Artificial Intelligence*, vol. 4,
   Article 659060, 2021. doi:[10.3389/frai.2021.659060](https://doi.org/10.3389/frai.2021.659060)

**The NeuroSim source code is not redistributed here.** The `.flp` and `.ptrace` files are
derived outputs from NeuroSim. To regenerate them from scratch:
1. Clone NeuroSim from its official repository (licensed **CC BY-NC 4.0**).
2. Run `generate_resnet18_records.py` (see comments in that script for setup).

### HotSpot — chip thermal simulator and floorplan format

The HotSpot floorplan format (`.flp`) originates from:

- K. Skadron, M. R. Stan, W. Huang, S. Velusamy, K. Sankaranarayanan, D. Tarjan,
  "Temperature-Aware Microarchitecture," *Proc. ISCA*, 2003.
- HotSpot project: <http://lava.cs.virginia.edu/HotSpot/>

### scikit-fem — FEM reference solver

- T. Gustafsson and G. D. McBain, "scikit-fem: A Python package for finite element assembly,"
  *Journal of Open Source Software*, 5(52), 2548, 2020.
  doi:[10.21105/joss.02548](https://doi.org/10.21105/joss.02548)

---

## License

The code and original content in this repository are licensed under the **MIT License** —
see [`LICENSE`](LICENSE).

Note: NeuroSim is licensed **CC BY-NC 4.0** and is **not included** in this repository.
The derived `.flp` and `.ptrace` files extracted from NeuroSim are included here for
reproducibility; their use is subject to the same CC BY-NC 4.0 terms.
