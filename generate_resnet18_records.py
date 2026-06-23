"""
generate_resnet18_records.py  —  Phase 1 (ResNet18): generate NeuroSim layer records.

Bypasses the Python inference.py / ImageNet dependency by:
  1. Loading pretrained ResNet18 weights (torchvision).
  2. WAGE-quantizing them with the same wl_weight=8 used for VGG8.
  3. Writing synthetic 50%-random-bit activation CSVs of the CORRECT
     dimensions (item_num = conv output spatial size, features = Cin*k*k).
  4. Writing trace_command.sh in the forward-pass order that the C++ binary
     expects (= NetWork_ResNet18.csv row order).
  5. Running the C++ binary → cim.flp / cim.ptrace / cim_steady.ptrace.
  6. Copying raw outputs to cim_resnet18_raw.flp / cim_resnet18.ptrace /
     cim_resnet18_steady.ptrace, then restoring VGG8 originals.

Activation note: stretch_input in hook.py crashes for stride>1 layers
(IndexError: loop_count > item_num), so the standard Python hook cannot
be used for ResNet18.  This script writes correctly-sized CSVs directly.

Files generated:
  cim_resnet18_raw.flp       — raw NeuroSim floorplan (before overlap fix)
  cim_resnet18.ptrace        — peak power trace  (1 row × N_tiles cols)
  cim_resnet18_steady.ptrace — steady-state power (1 row × N_tiles cols)
"""

from __future__ import annotations
import os
import sys
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch

# ── paths ───────────────────────────────────────────────────────────────────────
CIM_DIR = Path(__file__).resolve().parent
MONO3D  = CIM_DIR / "external/3D_NeuroSim_V1.0/Monolithic3D"

os.chdir(str(MONO3D))
sys.path.insert(0, str(MONO3D))

from utee import wage_quantizer  # noqa: E402 — after chdir + sys.path

# ── parameters (must match Param.cpp / VGG8 run) ───────────────────────────────
WL_WEIGHT  = 8
WL_INPUT   = 8
TEMP       = 300
MODEL_NAME = "ResNet18"
RECORD_DIR = Path(f"./layer_record_{MODEL_NAME}")

# ── ResNet18 layer table  (one row per NetWork_ResNet18.csv row, forward order) ─
# Columns: csv_row, H_in, W_in, Cin, k, Cout, stride, padding, tag
# Forward-pass order matches CSV row order (verified empirically):
#   layer2/3/4: conv1 → conv2 → downsample  (same in both CSV and fwd pass)
# The Python 'name' counter differs (downsample created first in _make_layer),
# but we only need CSV-row order and the resulting filename strings.
#
# Layer name strings (= self.name in NeuroSim QConv2d/QLinear, used in filenames):
#   conv1:        Conv_{name}_
#   conv3x3:      Conv3x3_{name}_
#   conv1x1 (ds): Conv1x1_{name}_
#   fc:           FC_{name}_
# 'name' counter at construction time (from _make_layer call order):
#   0 = conv1, 1-4 = layer1 blocks, 5 = layer2 downsample, 6-7 = layer2.0,
#   8-9 = layer2.1, 10 = layer3 downsample, 11-12 = layer3.0, 13-14 = layer3.1,
#   15 = layer4 downsample, 16-17 = layer4.0, 18-19 = layer4.1, 20 = fc.

LAYERS: list[tuple] = [
    # (csv_row, pname,  H,   W,  Cin,  k, Cout,  s, pad, tag)
    (  0,   0, 224, 224,   3,  7,   64,  2, 3, "conv1"   ),
    (  1,   1,  56,  56,  64,  3,   64,  1, 1, "l1.0.c1" ),
    (  2,   2,  56,  56,  64,  3,   64,  1, 1, "l1.0.c2" ),
    (  3,   3,  56,  56,  64,  3,   64,  1, 1, "l1.1.c1" ),
    (  4,   4,  56,  56,  64,  3,   64,  1, 1, "l1.1.c2" ),
    (  5,   6,  56,  56,  64,  3,  128,  2, 1, "l2.0.c1" ),  # pname=6 (conv before ds)
    (  6,   7,  28,  28, 128,  3,  128,  1, 1, "l2.0.c2" ),  # pname=7
    (  7,   5,  56,  56,  64,  1,  128,  2, 0, "l2.0.ds" ),  # pname=5 (ds fires last)
    (  8,   8,  28,  28, 128,  3,  128,  1, 1, "l2.1.c1" ),
    (  9,   9,  28,  28, 128,  3,  128,  1, 1, "l2.1.c2" ),
    ( 10,  11,  28,  28, 128,  3,  256,  2, 1, "l3.0.c1" ),  # pname=11
    ( 11,  12,  14,  14, 256,  3,  256,  1, 1, "l3.0.c2" ),  # pname=12
    ( 12,  10,  28,  28, 128,  1,  256,  2, 0, "l3.0.ds" ),  # pname=10
    ( 13,  13,  14,  14, 256,  3,  256,  1, 1, "l3.1.c1" ),
    ( 14,  14,  14,  14, 256,  3,  256,  1, 1, "l3.1.c2" ),
    ( 15,  16,  14,  14, 256,  3,  512,  2, 1, "l4.0.c1" ),  # pname=16
    ( 16,  17,   7,   7, 512,  3,  512,  1, 1, "l4.0.c2" ),  # pname=17
    ( 17,  15,  14,  14, 256,  1,  512,  2, 0, "l4.0.ds" ),  # pname=15
    ( 18,  18,   7,   7, 512,  3,  512,  1, 1, "l4.1.c1" ),
    ( 19,  19,   7,   7, 512,  3,  512,  1, 1, "l4.1.c2" ),
    ( 20,  20,   1,   1, 512,  1, 1000,  1, 0, "fc"      ),
]


def layer_name_str(pname: int, k: int, tag: str) -> str:
    """NeuroSim filename suffix (= self.name attribute of QConv2d/QLinear)."""
    if tag == "fc":
        return f"FC_{pname}_"
    if tag == "conv1":
        return f"Conv_{pname}_"
    if k == 3:
        return f"Conv3x3_{pname}_"
    return f"Conv1x1_{pname}_"   # 1×1 downsamples


def item_num(H: int, W: int, k: int, stride: int, padding: int) -> int:
    """Number of MAC positions: correct output spatial size (with stride/padding)."""
    oh = (H + 2 * padding - k) // stride + 1
    ow = (W + 2 * padding - k) // stride + 1
    return oh * ow


def write_weight_csv(weight_np: np.ndarray, Cin: int, k: int, Cout: int, path: Path) -> None:
    """Write weight CSV in NeuroSim format: shape (Cin*k*k, Cout) floats."""
    w_q = wage_quantizer.Q(torch.from_numpy(weight_np.astype(np.float32)), WL_WEIGHT)
    w_matrix = w_q.numpy().reshape(Cout, -1).T   # (features, Cout)
    np.savetxt(str(path), w_matrix, delimiter=",", fmt="%10.5f")


def write_activation_csv(features: int, n_pos: int, path: Path, is_fc: bool) -> None:
    """Write synthetic 50%-random-bit activation CSV.

    Conv format:  (features, n_pos * WL_INPUT)  — one column-block per position.
    FC format:    (features, WL_INPUT)           — single position.
    """
    rng = np.random.default_rng(seed=42)
    n_cols = WL_INPUT if is_fc else n_pos * WL_INPUT
    bits = rng.integers(0, 2, size=(features, n_cols), dtype=np.uint8)
    np.savetxt(str(path), bits, delimiter=",", fmt="%d")


# ── load pretrained weights ─────────────────────────────────────────────────────
print("Loading pretrained ResNet18 (torchvision)...")
import torchvision.models as tvm
tv_model = tvm.resnet18(pretrained=True)
tv_model.eval()

# Capture layers in forward-pass order (matches CSV row order, verified separately).
_fwd_layers: list[tuple[str, torch.nn.Module]] = []

def _fwd_hook(name: str):
    def _h(m, inp, out):
        _fwd_layers.append((name, m))
    return _h

_handles = []
for n, m in tv_model.named_modules():
    if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
        _handles.append(m.register_forward_hook(_fwd_hook(n)))
with torch.no_grad():
    tv_model(torch.randn(1, 3, 224, 224))
for h in _handles:
    h.remove()

assert len(_fwd_layers) == len(LAYERS), (
    f"Layer count mismatch: torchvision={len(_fwd_layers)}, table={len(LAYERS)}"
)

# ── backup VGG8 originals ───────────────────────────────────────────────────────
VGG8_FILES = ["cim.flp", "cim.ptrace", "cim_steady.ptrace"]
print("\nBacking up VGG8 originals...")
for fname in VGG8_FILES:
    src = CIM_DIR / fname
    dst = CIM_DIR / fname.replace("cim", "cim_vgg8_backup")
    if src.exists():
        shutil.copy(src, dst)
        print(f"  {fname} → {dst.name}")

# ── create layer_record directory ──────────────────────────────────────────────
RECORD_DIR.mkdir(exist_ok=True)

# ── write trace_command.sh header ──────────────────────────────────────────────
trace_cmd = RECORD_DIR / "trace_command.sh"
with open(trace_cmd, "w") as f:
    f.write(f"./NeuroSIM/main ./NeuroSIM/NetWork_{MODEL_NAME}.csv "
            f"{WL_WEIGHT} {WL_INPUT} {TEMP} ")

# ── write per-layer CSVs ────────────────────────────────────────────────────────
print(f"\nWriting {len(LAYERS)} layer CSVs to {RECORD_DIR}/")
print(f"{'row':>3}  {'tag':<10}  {'pname':>5}  {'features':>9}  "
      f"{'n_pos':>7}  {'weight_shape':>18}  {'act_shape'}")
print("-" * 80)

np.random.seed(42)
for csv_row, pname, H, W, Cin, k, Cout, stride, padding, tag in LAYERS:
    is_fc  = (tag == "fc")
    ns     = layer_name_str(pname, k, tag)
    w_path = RECORD_DIR / f"weight{ns}.csv"
    i_path = RECORD_DIR / f"input{ns}.csv"

    # Append to trace_command.sh (forward-pass order = CSV row order)
    with open(trace_cmd, "a") as f:
        f.write(f"./{RECORD_DIR}/weight{ns}.csv ./{RECORD_DIR}/input{ns}.csv ")

    # Weights from pretrained torchvision (csv_row index = forward-pass index)
    _, tv_layer = _fwd_layers[csv_row]
    w_np = tv_layer.weight.detach().cpu().numpy()  # (Cout, Cin, k, k) or (Cout, Cin)
    write_weight_csv(w_np, Cin, k, Cout, w_path)

    # Activation CSV
    features = Cin * k * k
    n_pos    = 1 if is_fc else item_num(H, W, k, stride, padding)
    write_activation_csv(features, n_pos, i_path, is_fc)

    w_shape = f"({features},{Cout})"
    a_cols  = WL_INPUT if is_fc else n_pos * WL_INPUT
    a_shape = f"({features},{a_cols})"
    print(f"{csv_row:3d}  {tag:<10}  {pname:5d}  {features:9d}  "
          f"{n_pos:7d}  {w_shape:>18}  {a_shape}")

print("\nAll CSVs written.")

# ── run NeuroSim C++ binary ─────────────────────────────────────────────────────
print("\nRunning NeuroSIM binary...")
result = subprocess.run(["/bin/bash", str(trace_cmd)], capture_output=False)
if result.returncode != 0:
    print(f"\nERROR: binary exited with code {result.returncode}")
    sys.exit(1)
print("Binary completed.")

# ── copy ResNet18 outputs ───────────────────────────────────────────────────────
print("\nCopying ResNet18 outputs...")
copy_map = [
    ("cim.flp",          "cim_resnet18_raw.flp"),
    ("cim.ptrace",       "cim_resnet18.ptrace"),
    ("cim_steady.ptrace","cim_resnet18_steady.ptrace"),
]
for src_name, dst_name in copy_map:
    src = CIM_DIR / src_name
    dst = CIM_DIR / dst_name
    shutil.copy(src, dst)
    print(f"  {src_name} → {dst_name}")

# ── restore VGG8 originals ──────────────────────────────────────────────────────
print("\nRestoring VGG8 originals...")
for fname in VGG8_FILES:
    bak = CIM_DIR / fname.replace("cim", "cim_vgg8_backup")
    dst = CIM_DIR / fname
    if bak.exists():
        shutil.copy(bak, dst)
        print(f"  {bak.name} → {fname}")

# ── summary ─────────────────────────────────────────────────────────────────────
print("\n── ResNet18 CIM generation complete ──")
print(f"  Floorplan  : cim_resnet18_raw.flp (needs overlap fix)")
print(f"  Peak trace : cim_resnet18.ptrace")
print(f"  Steady     : cim_resnet18_steady.ptrace")
print(f"  VGG8 files : restored (cim.flp, cim.ptrace, cim_steady.ptrace)")
