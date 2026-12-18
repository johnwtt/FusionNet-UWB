"""Export the trained gain network to plain NumPy for the Raspberry Pi (no torch on the robot).

  python3 training/export_weights.py
  reads  models/trained_kalmannet_c_adaptive.pth
  writes models/kalmannet_c.npz and pipeline/kalmannet_c.npz (the copy the robot loads)
Same weight export as deploy_rpi/export.py (that script also regenerates old per-room site files, not needed here)."""
# file paths
from pathlib import Path
# numpy for the output file; torch to read the trained checkpoint
import numpy as np, torch
# fusionnet/ folder (parent of training/)
ROOT = Path(__file__).resolve().parent.parent
# load the trained network weights (state dict) on the CPU
sd = torch.load(ROOT / 'models' / 'trained_kalmannet_c_adaptive.pth', map_location='cpu')
# every weight tensor -> float32 numpy array, same names
w = {k: v.numpy().astype(np.float32) for k, v in sd.items()}
# two output files: models/ and the copy the robot loads
for out in (ROOT / 'models' / 'kalmannet_c.npz', ROOT / 'pipeline' / 'kalmannet_c.npz'):
    # write the arrays into the .npz file; print its path
    np.savez(out, **w); print('wrote', out)
