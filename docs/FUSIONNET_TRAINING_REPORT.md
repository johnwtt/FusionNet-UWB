# FusionNet training: what supervises the network, and line-by-line explanation of the training code

Line numbers in this report refer to the code without inline comments (the 2026-12-01 version). On 2026-12-04 explanation comments were added above the code lines; the code itself is unchanged, so add the comment lines to get the line number in the current file. The uncommented copy is kept in `fusionnet_backup_20261204_before_comments/` on the build server.

Date: 2026-12-01. Applies to the deployed model `deploy_rpi/kalmannet_c.npz` (FusionNet / KalmanNet-C gain network).

---

## 1. Summary

- **Training script of the deployed model: `train_knetc_multitraj.py`**, not `train_knetc_adaptive.py`
  (correction of earlier notes). Evidence in section 2.
- The network outputs **γ** (one number per anchor, averaged), which scales the Kalman gain.
- **Two supervision signals** are summed in the loss at every training step:
  1. **Position label (main):** the point on the known driven path (straight line / rectangle / square in room 315)
     nearest to the LSE fix of that frame. Compared with the filter position *after* the γ-scaled update.
  2. **γ label (rule-based, weight 0.15):** a target value for γ chosen by three hand-written rules:
     | Situation in the frame | Rule | γ target |
     |---|---|---|
     | Poor measurement quality | `res_rms/500 > 0.8` or `consistency < 0.6` | 0.55 |
     | Manoeuvre / corner | ‖LSE fix − predicted position‖ > 200 mm | 1.35 |
     | Otherwise (steady driving) | — | 0.92 |
- So the **supervisor** is (a) the reference path and (b) three heuristic rules; the **supervised** quantity is the
  updated position p̂ₜ (through γ) and γ itself.
- **Loss per step:**  Lₜ = mean(((p̂ₜ − p_labelₜ)/1000)²) + 0.15·(γ̄ₜ − γ_targetₜ)²
  (position error in metres; γ̄ₜ = mean of γ over the anchors whose range passed the gate).

## 2. Which script produced the deployed weights

| Check | `train_knetc_adaptive.py` | `train_knetc_multitraj.py` | Deployed (`uwb_pipeline.py`) |
|---|---|---|---|
| γ output mapping | 1.5·σ(·) → (0, 1.5) | 0.35 + 1.2·σ(·) → (0.35, 1.55) | 0.35 + 1.2·σ(·) |
| Motion features 1–8 | unit direction vectors | (Δ/300 or Δ/500) clipped to ±3 | (Δ/300 or Δ/500) clipped to ±3 |
| Writes `trained_kalmannet_c_adaptive.pth` | yes | yes | — |
| File time (19 Oct 2026) | edited 18:57 | edited 19:13 | checkpoint saved **19:17** |

`kalmannet_c.npz` is identical (max difference 0.0) to `models/checkpoints/trained_kalmannet_c_adaptive.pth`.
Only `train_knetc_multitraj.py` matches the deployed output mapping and features, and it was the last script edited
before the checkpoint was saved. The γ seen on the robot (12-01 run: min 0.54, mean 0.96, max 1.40) sits on the three
rule targets 0.55 / 0.92 / 1.35, which the other script does not have.
A re-run of the script with the same seed was made to confirm (result in section 6).

This corrects two earlier statements: (1) "the training script is `train_knetc_adaptive.py`" and
(2) "training used unit-direction features, so training and robot inputs differ" — the deployed model was trained with
the same scaled features the robot uses.

## 3. Training data

| Run (room 315, anchors 10 236 × 5 909 mm, anchor height 1200 mm) | Frames | Reference path (mm) |
|---|---|---|
| `rect` | 2842 | (301,789) → (8595,789) → (8595,4398) → (301,4398) → (301,789) |
| `square` | 1570 | (6163,789) → (8563,789) → (8563,4407) → (6163,4407) → (6163,789) |
| `straight` | 905 | (301,789) → (6163,789) |

Input ranges: `data315/mcc_voted_distances/data315_<run>_mcc_voted.csv` — ranges already cleaned by the MCC voting
pre-processor, with an `is_reliable` flag per frame. Total 5317 frames.

## 4. What differs from the deployed filter

| | Training | Deployed (robot) |
|---|---|---|
| Room | 315 | room 0 (G2 hall), 4000 × 8800 mm |
| Anchor height | 1200 mm | 1400 mm |
| State model | 4 states, constant velocity, dt fixed 0.02 s | odometry (unicycle) model, measured dt |
| Measurement update | plain Kalman update, R = 300² mm², gate 1200 mm | Huber-weighted update, gate 1200 mm |
| γ used | mean over gated anchors | mean over all 4 outputs |
| Ranges | MCC-voted (cleaned offline) | raw |
| Position label | nearest path point to the LSE fix (uses the path; offline only) | no label; the path is never used by the filter |

Notes for the thesis:
- The position label checks only the distance *across* the path; error *along* the path is hardly penalised.
- The path is used only to make training labels offline; the running filter never uses it.
- The γ rules are a design choice (prior knowledge), not learned; the network learns *when* each situation occurs
  from the 12 inputs and its memory.

## 5. Line-by-line explanation of `train_knetc_multitraj.py`

### Header and imports (lines 1–21)

| Line | Code | Explanation |
|---|---|---|
| 1 | `#!/usr/bin/env python3` | Run with the Python 3 interpreter when started as a program. |
| 2–10 | docstring | Describes the script: trains KalmanNet-C on three trajectories; intended γ behaviour: >1 (up to 1.5) in manoeuvres, 0.85–1.0 on straights, <0.7 when quality is poor. |
| 11 | (blank) | |
| 12 | `import sys, os, math, time` | Standard modules; only `math` is used (square roots, exp). |
| 13 | `from pathlib import Path` | Path objects for file locations. |
| 14 | `import numpy as np, pandas as pd` | Arrays (numpy) and CSV reading (pandas). |
| 15 | `import torch, torch.nn as nn` | PyTorch: the network and automatic gradients. |
| 16 | `from scipy.spatial import cKDTree` | Fast nearest-neighbour search, used to find the nearest path point. |
| 17 | (blank) | |
| 18 | `ROOT = Path(...)` | Project folder holding `data315/`. |
| 19 | (blank) | |
| 20 | `anchors = np.array([...])` | 2-D positions (mm) of the 4 anchors in room 315, order 0x1001…0x1004. |
| 21 | `h_anchor = 1200.0` | Height difference anchor–tag (mm), used to turn 3-D ranges into floor distances. |

### `build_dense_path` (lines 23–35): reference path sampled every 1 mm

| Line | Explanation |
|---|---|
| 23 | Function: input a polyline (corner points), output points along it every `spacing` mm (default 1). |
| 24 | `segs`: vector of each segment (next corner − corner). |
| 25 | `seg_lens`: length of each segment. |
| 26 | `tot_len`: total path length. |
| 27 | `n_pts`: number of output points (total length / spacing). |
| 28 | `cum`: distance along the path at the start of each segment (0, L1, L1+L2, …). |
| 29 | `query`: the along-path distances at which to place points, evenly from 0 to the end. |
| 30 | `gt`: empty array for the output points. |
| 31 | Loop over each requested distance `q`. |
| 32 | `idx`: which segment contains distance `q` (search in `cum`, kept within the valid range). |
| 33 | `frac`: how far into that segment (0…1); `1e-9` avoids division by zero. |
| 34 | Point = segment start + `frac` × segment vector. |
| 35 | Return all points. |
| 36 | (blank) |

### `solve_lse` (lines 37–46): position from 4 ranges (least squares)

| Line | Explanation |
|---|---|
| 37 | Function: input 4 ranges `d`, output (x, y). |
| 38 | Start of a block that catches numerical failures. |
| 39 | `dg`: floor distance to each anchor, √(range² − h²); negative values clipped to 0. |
| 40 | `a0`: anchor 1, used as reference. |
| 41 | `M`: 3×2 matrix, rows 2·(anchor i − anchor 1) for i = 2, 3, 4 (difference of circle equations). |
| 42 | `b`: right-hand side of the same three linear equations. |
| 43 | Least-squares solution of M·p = b → position `pos`. |
| 44 | Return the position. |
| 45–46 | If anything fails, return "no solution" (NaN, NaN). |
| 47 | (blank) |

### `compute_side_feature_single` (lines 48–58): the 4 quality inputs (inputs 9–12)

| Line | Explanation |
|---|---|
| 48 | Function: input the 4 ranges `d` and the LSE fix `p`. |
| 49–50 | No LSE fix: return [0 (invalid), 2.0 (large residual), 0 (no consistency), 1.0 (worst geometry)]. |
| 51 | `d_pred`: ranges the 4 anchors *would* give if the tag were at `p` (3-D distance with height h). |
| 52 | `res`: residual of each anchor = measured − predicted range. |
| 53 | `res_rms`: root-mean-square of the 4 residuals. |
| 54 | `score_mcc`: sum over anchors of exp(−r²/(2·500²)) — about 1 per anchor that agrees with the fix, about 0 per anchor that disagrees (exponent capped at 30). |
| 55–56 | Same geometry matrix `M` as in `solve_lse`. |
| 57 | `cond`: condition number of `M` (how well the anchor layout fixes a position), capped at 10. |
| 58 | Return the 4 inputs scaled to about 0…1: [valid = 1, res_rms/500, score/4, cond/10]. |
| 59 | (blank) |

### `KalmanNetC` (lines 60–78): the gain network

| Line | Explanation |
|---|---|
| 60 | Network class, a PyTorch module. |
| 61 | Constructor: 12 inputs, 80 hidden units. |
| 62 | Initialise the PyTorch module. |
| 63–66 | `fc_in`: fully connected layer 12 → 80 followed by ReLU (negative values set to 0). |
| 67 | `gru`: two stacked GRU layers of 80 units; the GRU keeps a memory between frames. |
| 68 | `fc_out`: fully connected layer 80 → 4 (one raw output per anchor). |
| 69 | Start the output weights small (Xavier uniform × 0.2), so early outputs are near the centre. |
| 70 | Set the output layer's constant offset terms to 0, so the first γ ≈ 0.35 + 1.2·0.5 = 0.95. |
| 71 | (blank) |
| 72 | `step`: one time step; input features `f_in` and the GRU memory `h_gru`. |
| 73 | Pass features through `fc_in`. |
| 74 | Pass through the two GRU layers; returns output and new memory. |
| 75 | Map the GRU output to 4 raw numbers. |
| 76 | Comment: the mapping gives γ in [0.35, 1.55], centre 0.95. |
| 77 | γ = 0.35 + 1.2·sigmoid(raw) — the same formula as `GainNet` on the robot. |
| 78 | Return the 4 γ values (batch of one) and the memory. |
| 79 | (blank) |

### `load_data` (lines 80–106): one training run and its labels

| Line | Explanation |
|---|---|
| 80 | Function: input the run name (`rect`, `straight`, `square`). |
| 81–85 | Reference path corner points (mm) of each run. |
| 86 | File with the MCC-voted ranges of the run. |
| 87 | Read it. |
| 88 | `n`: number of frames. |
| 89 | `d_clean`: the 4 ranges per frame (columns d0…d3). |
| 90 | `is_rel`: per-frame reliability flag from the voting step (all true if the column is missing). |
| 91 | (blank) |
| 92 | Sample the reference path every 1 mm. |
| 93 | Build the nearest-neighbour search tree on those points. |
| 94 | (blank) |
| 95 | `pos_clean`: LSE fix for every frame. |
| 96–98 | Frames with no LSE fix take the previous frame's fix. |
| 99 | Quality inputs 9–12 for every frame. |
| 100 | **Position labels:** for each frame, the path point nearest to its LSE fix. |
| 101 | (blank) |
| 102–106 | Return everything for the run, with `p0` = first corner of the path (filter start) and `N` = frame count. |
| 107 | (blank) |

### `main` — set-up (lines 108–127)

| Line | Explanation |
|---|---|
| 108 | Main function. |
| 109–110 | Fixed random seeds (PyTorch and numpy) so a re-run gives the same result. |
| 111 | (blank) |
| 112 | Progress message. |
| 113–115 | Load the three runs. |
| 116 | Training order per epoch: rectangle, square, straight. |
| 117 | (blank) |
| 118–119 | Print name, frame count and start point of each run. |
| 120 | (blank) |
| 121 | Create the network. |
| 122 | Adam optimiser, learning rate 1.5·10⁻³, weight decay 10⁻⁵ (small pull of weights towards 0). |
| 123 | (blank) |
| 124 | 20 passes over the data (epochs). |
| 125 | Process-noise levels: position 1² , velocity 18² (per second). |
| 126 | `R`: measurement noise, 300 mm standard deviation per range, independent. |
| 127 | (blank) |
| 128 | Progress message. |

### `main` — training loop (lines 129–250)

| Line | Explanation |
|---|---|
| 129 | Loop over epochs. |
| 130–131 | Reset the epoch loss total and the list of γ values. |
| 132 | (blank) |
| 133 | Loop over the three runs. |
| 134–140 | Take the run's frame count, ranges, reliability flags, LSE fixes, quality inputs, labels and start point. |
| 141 | (blank) |
| 142 | Filter state x = [x, y, vx, vy], start at the path start, speed 0. |
| 143 | Start uncertainty: 300 mm in position, 100 mm/s in velocity. |
| 144 | `x_prev`: previous updated position (for input 5–6). |
| 145 | `x_prior_prev`: previous predicted position (for input 7–8). |
| 146 | `y_prev`: previous LSE fix (for input 1–2). |
| 147 | Empty GRU memory at the start of each run. |
| 148 | (blank) |
| 149 | Loss total of this run. |
| 150 | Gradient step every 100 frames (truncated back-propagation through time). |
| 151 | Loss accumulated in the current 100-frame chunk. |
| 152 | (blank) |
| 153 | Loop over frames. |
| 154 | Fixed time step 0.02 s (50 Hz). |
| 155 | Comment: prediction. |
| 156–161 | `F`: constant-velocity model, position += velocity·dt. |
| 162 | `Q`: process noise for this step (grows with dt). |
| 163 | Predicted state. |
| 164 | Predicted covariance P = F·P·Fᵀ + Q. |
| 165 | `p_prior`: predicted position (copy). |
| 166 | (blank) |
| 167 | Comment: input scaling in mm. |
| 168 | Inputs 1–2: change of LSE fix since last frame / 300, clipped to ±3. |
| 169 | Inputs 3–4: LSE fix − predicted position / 500, clipped. |
| 170 | Inputs 5–6: predicted position − previous updated position / 300, clipped. |
| 171 | Inputs 7–8: predicted position − previous predicted position / 500, clipped. |
| 172 | Join inputs 1–8 and the 4 quality inputs into the 12-number vector. |
| 173 | Convert to a PyTorch tensor of shape (batch 1, time 1, 12). |
| 174 | (blank) |
| 175 | Run the network one step → 4 γ values and new memory. |
| 176 | Store the mean γ for the progress print. |
| 177 | (blank) |
| 178 | Comment: measurement update. |
| 179 | Update only if the frame is flagged reliable and the LSE fix exists. |
| 180–181 | `h_z`: predicted ranges; `H`: measurement Jacobian (4 anchors × 4 states). |
| 182 | For each anchor: |
| 183–184 | x and y distance from the predicted position to the anchor. |
| 185 | Floor distance (`1e-6` avoids division by zero). |
| 186 | 3-D (slant) distance including the height h. |
| 187 | Predicted range = slant distance. |
| 188–189 | Jacobian row: change of range per mm of x and y (direction cosines); velocity columns stay 0. |
| 190 | Innovation = measured − predicted range, per anchor. |
| 191 | Gate: keep anchors whose innovation is under 1200 mm. |
| 192 | Continue only if at least one anchor passed. |
| 193–195 | Keep the rows of `H`, `R` and the innovations of the passing anchors. |
| 196 | Innovation covariance S = H·P·Hᵀ + R. |
| 197 | Kalman gain K = P·Hᵀ·S⁻¹. |
| 198 | (blank) |
| 199 | γ̄: mean of the network's γ over the passing anchors (keeps the gradient link). |
| 200 | (blank) |
| 201 | Comment: differentiable target comparison. |
| 202 | Predicted position as a tensor (no gradient; it does not depend on this step's γ). |
| 203 | The plain Kalman correction K·innovation as a tensor. |
| 204 | **Updated position** = prediction + γ̄ × correction — the quantity compared with the label; the gradient reaches the network through γ̄. |
| 205 | (blank) |
| 206 | **Position label** of this frame. |
| 207 | (blank) |
| 208 | Comment: manoeuvre detection. |
| 209 | Distance between the LSE fix and the predicted position. |
| 210 | Corner/manoeuvre if that distance exceeds 200 mm. |
| 211 | (blank) |
| 212 | Comment: loss in metres so the two loss terms have similar size. |
| 213 | Position error converted to metres. |
| 214 | Tracking loss: mean squared error over x and y. |
| 215 | (blank) |
| 216 | Comment: poor-quality check. |
| 217 | Poor quality if res_rms/500 > 0.8 (residual RMS > 400 mm) or consistency < 0.6. |
| 218 | (blank) |
| 219–220 | Poor quality: loss + 0.15·(γ̄ − 0.55)² — pushes γ down (trust the prediction more). |
| 221–222 | Manoeuvre: loss + 0.15·(γ̄ − 1.35)² — pushes γ up (follow the measurement faster). |
| 223–224 | Otherwise: loss + 0.15·(γ̄ − 0.92)² — near-standard gain. |
| 225 | (blank) |
| 226 | Add this frame's loss to the chunk. |
| 227 | (blank) |
| 228 | Comment: the real filter update (numbers only). |
| 229 | Gain scaled by the current γ̄ value (no gradient). |
| 230 | State update x = x + γ̄·K·innovation. |
| 231 | Covariance update P = (I − γ̄·K·H)·P. |
| 232 | (blank) |
| 233–235 | Store this frame's predicted position, updated position and LSE fix for the next frame's inputs. |
| 236 | (blank) |
| 237 | Every 100 frames, or at the last frame: |
| 238 | Clear old gradients. |
| 239 | Back-propagate the chunk loss through the γ values (and the GRU memory within the chunk). |
| 240 | Adam step: change the network weights. |
| 241 | Add the chunk loss to the run total. |
| 242 | Reset the chunk loss. |
| 243–244 | Cut the gradient link of the GRU memory, so the next chunk does not back-propagate into this one. |
| 245 | (blank) |
| 246 | Add the run loss (per frame) to the epoch total. |
| 247 | (blank) |
| 248–250 | Every 5 epochs (and the first): print total loss and γ minimum, mean, maximum, spread. |

### Save (lines 251–257)

| Line | Explanation |
|---|---|
| 251 | (blank) |
| 252 | Output file `trained_kalmannet_c_adaptive.pth`. |
| 253 | Save the network weights. |
| 254 | Message. |
| 255 | (blank) |
| 256–257 | Run `main()` when the file is started as a program. |

## 6. Reproduction check

`train_knetc_multitraj.py` was re-run unchanged on 2026-12-01 (seed 42, CPU, PyTorch 2.11, output written to a
separate file). The new weights are **identical** to the deployed `kalmannet_c.npz` (maximum absolute difference 0.0
over every weight array). This confirms that this script, with the three room-315 runs, produced the deployed model.

Training log of the re-run:

| Epoch | Total loss | γ min | γ mean | γ max | γ spread (std) |
|---|---|---|---|---|---|
| 1 | 0.2 | 0.952 | 1.183 | 1.294 | 0.081 |
| 5 | 0.2 | 0.807 | 1.201 | 1.392 | 0.174 |
| 10 | 0.2 | 0.851 | 1.196 | 1.393 | 0.188 |
| 15 | 0.2 | 0.877 | 1.191 | 1.408 | 0.188 |
| 20 | 0.2 | 0.643 | 1.186 | 1.397 | 0.193 |

On the training runs γ averages 1.19 (many frames count as "manoeuvre", target 1.35); on the robot in room 0 it
averages 0.96. The earlier attempt to reproduce the weights with `train_knetc_adaptive.py` failed (difference 1.53)
because it is a different script.

## 7. Line-by-line explanation of the network code running on the robot (`deploy_rpi/uwb_pipeline.py`)

The trained weights are copied unchanged into `deploy_rpi/kalmannet_c.npz` (one array per PyTorch weight). On the
robot the network runs in plain numpy, without PyTorch, using the same maths.

### Quality inputs 9–12: `side_features` (lines 112–117)

| Line | Explanation |
|---|---|
| 112 | Function: input the 4 ranges `d`, the LSE fix `p`, anchor positions `A`, height `h`, and the geometry condition number (computed once per site). |
| 113 | Docstring: returns [solver valid, residual RMS/500, consistency/4, condition/10], same as in training. |
| 114 | No LSE fix: return [0, 2.0, 0, 1.0] (invalid, large residual, no consistency, worst geometry) — same as training line 49–50. |
| 115 | Residual per anchor = measured range − range the anchor would give at `p` (3-D distance with height h). |
| 116 | Consistency score: sum over anchors of exp(−r²/(2·500²)), exponent capped at 30. |
| 117 | Return the 4 inputs scaled exactly as in training line 58. |

### The gain network: `GainNet` (lines 121–136)

| Line | Explanation |
|---|---|
| 121 | Class holding the network. |
| 122 | Docstring: Linear 12→80 + ReLU → two GRU layers of 80 → Linear 80→4 → γ = 0.35 + 1.2·sigmoid; GRU maths as in PyTorch. |
| 123 | Constructor: input the weight arrays loaded from `kalmannet_c.npz`. |
| 124 | Store every array as 32-bit floats; `self.h` (GRU memory) starts empty. |
| 126–127 | Sigmoid function 1/(1+e⁻ˣ). |
| 129 | `step`: one frame; input the 12-number feature vector `f`. |
| 130 | First layer: weights × f + offset vector, then ReLU (negative values set to 0) → 80 numbers. |
| 131 | First call: GRU memory of both layers set to zeros (80 numbers each). |
| 132 | Loop over the two GRU layers. |
| 133 | `gi`: input weights × layer input + offset; `gh`: memory weights × previous memory + offset. Each holds three blocks of 80 (reset, update, candidate). |
| 134 | `H` = 80 (block size). Reset gate r = sigmoid(first blocks); update gate z = sigmoid(second blocks). |
| 135 | Candidate n = tanh(input part + r × memory part); new memory = (1 − z)·n + z·old memory; it becomes the input of the next layer. |
| 136 | Output layer: weights × last memory + offset → 4 numbers → γ = 0.35 + 1.2·sigmoid, each in (0.35, 1.55) — same formula as training line 77. |

### Where γ is made and used in each frame (`Pipeline._unicycle_step`, lines 284–292)

| Line | Explanation |
|---|---|
| 284 | Quality inputs 9–12 for this frame (`side_features` above). |
| 285–286 | Inputs 1–8, built exactly as training lines 168–171: (LSE fix − previous LSE fix)/300, (LSE fix − predicted position)/500, (predicted − previous updated position)/300, (predicted − previous predicted position)/500, each clipped to ±3; then joined with inputs 9–12 into 12 numbers. |
| 287 | γ = mean of the 4 network outputs (setting `use_gamma` false would use γ = 1, i.e. a plain Kalman filter). |
| 292 | Range update: the Kalman gain K = P·Hᵀ·(H·P·Hᵀ + R)⁻¹ is multiplied by γ, then the state and covariance are updated with that scaled gain. γ > 1 follows the measurement faster; γ < 1 trusts the motion prediction more. |

### Differences between training and robot use of γ

- Training averages γ over the anchors that passed the 1200 mm gate (training line 199); the robot averages all 4
  outputs (line 287).
- Training updates a 4-state constant-velocity filter with fixed dt 0.02 s; the robot uses the odometry (unicycle)
  model with the measured time step and a Huber-weighted range update.
