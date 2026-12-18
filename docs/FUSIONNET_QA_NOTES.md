# FusionNet: questions and answers (2026-12-04/05)

Answers collected from the code review sessions. Line numbers refer to the **commented** code in this bundle
as of 2026-12-05 (`pipeline/uwb_pipeline.py`, `training/train_knetc_multitraj.py`); they move if comments change.
Thesis references are to `deploy_rpi/thesis/chapters/` (Vietnamese) as of 2026-12-06; the training subsection added on
2026-12-04 was removed again, so the training details below (section 6, 9) are not in the thesis.

Contents
1. Where the code runs (robot_server.py vs uwb_pipeline.py)
2. The network class GainNet, and how it relates to the training model
3. Where the model weights are loaded
4. The 12 inputs and their origin
5. Why /300 and /500, and the units after division
6. From a raw log to the 12 inputs (training data)
7. The LSE fix y_k in detail (training solver)
8. From raw ranges to gamma (one robot frame)
9. The 4 network outputs and the raw scores
10. The trust-factor equation (inputs -> gamma)
11. How gamma weights UWB against wheel + IMU (proof and measured weights)
12. gamma > 1
13. How gamma affects the AMR, and how much it helps
14. Do wheel and IMU data go through the model?
15. Where x_k is in the code and thesis
16. The speed factor s (0.45) and its unit
17. Is our MCC adaptive?
18. Known gaps and open items

---

## 1. Where the code runs

On the Raspberry Pi you start `robot_server.py`; it imports `uwb_pipeline.py`, which does the localisation.
`uwb_pipeline.py` is a library and is never run on its own.

```
python3 robot_server.py --site site_robot.json          <- the program you start
   |- from uwb_pipeline import Pipeline, make_lse, lse_rmse_grid      robot_server.py:29
   |- Pipeline.load(site, 'kalmannet_c.npz')                          robot_server.py:119 (start and Reset)
   '- every UWB frame: est = self.pipe.step(time.time(), d, v, hd)    robot_server.py:222
```

| File | Role on the Pi |
|---|---|
| `robot_server.py` | Running program: reads the UWB tag and car serial ports, builds 4-anchor frames (80 ms window), forwards the drive commands from the web page to the car, serves the web page, writes the log |
| `uwb_pipeline.py` | Algorithm: LSE, 12 inputs, GainNet (gamma), wheel + IMU prediction, range update; returns the position |
| `run_device.py` | Alternative headless entry (tag port or CSV), also imports `uwb_pipeline` (`run_device.py:29`, `pipe.step` at `:121`) |

## 2. The class GainNet

`GainNet` (`uwb_pipeline.py:206`) is the neural network that produces the trust factor gamma. It is a NumPy
copy of the trained PyTorch model so the Pi needs no PyTorch. It only runs forward; its weights never change.

```
12 inputs f_k -> Linear 12->80 + ReLU -> GRU layer 1 (80) -> GRU layer 2 (80) -> Linear 80->4 -> 0.35 + 1.2*sigmoid -> 4 values
                                          memory h[0]           memory h[1]                         Pipeline averages them -> gamma
```

| Part | Code | Meaning |
|---|---|---|
| `__init__(self, w)` | `self.w = {...float32}; self.h = None` | stores the 12 weight arrays; GRU memory empty |
| `_sig(x)` | `1/(1+e^-x)` | sigmoid, squeezes any number into 0..1 |
| `step(self, f)` (`:219`) | forward pass | 12 inputs -> 4 numbers in 0.35..1.55, updates the memory |
| `self.h` | `[h_layer1, h_layer2]`, 80 values each | memory: gamma depends on recent frames, not only this one |

Size: 79,124 numbers = input layer 1,040 (12x80+80) + GRU layer 1 38,880 + GRU layer 2 38,880 + output 324 (80x4+4).

Use in `Pipeline`: created at `:356` (`self.net = GainNet(weights)`); called every frame at `:578`
(`gamma = float(np.mean(self.net.step(f)))`); memory cleared (`self.net.h = None`) at filter start / Reset;
skipped (gamma = 1) when the site sets `use_gamma: false`.

**Training model vs robot model**

| | Training model | Robot model |
|---|---|---|
| File / class | `training/train_knetc_multitraj.py:104`, `KalmanNetC(nn.Module)` | `pipeline/uwb_pipeline.py:206`, `GainNet` |
| Library | PyTorch (`nn.Linear`, `nn.GRU`) | NumPy, written out by hand |
| Weights | learned (`chunk_loss.backward()` `:464`, `optimizer.step()`) | fixed, read from `kalmannet_c.npz` |
| Saved / loaded | `torch.save` -> `.pth` (`:489`) | `.npz` made by `training/export_weights.py` |

Check: same weights in both, 200 random input frames with memory carried over: largest output difference
6e-7 (float32 rounding). The robot's gamma equals what the trained PyTorch model would give.

## 3. Where the model weights are loaded

| Step | Line | Code |
|---|---|---|
| 1 | `uwb_pipeline.py:379-381` | `Pipeline.load(site_json, weights_npz)`: `cls(json.load(open(site_json)), dict(np.load(weights_npz)), start)` |
| 2 | `:356` | `Pipeline.__init__` -> `self.net = GainNet(weights)` |
| 3 | `:206-` | `GainNet.__init__` keeps the arrays as float32 |

The 12 arrays: a weight matrix and an offset vector for the input layer (`fc_in.0`), four arrays per GRU layer
(input weights `gru.weight_ih_l0`, memory weights `gru.weight_hh_l0`, and their two offset vectors; the same for
`_l1`), and a weight matrix and an offset vector for the output layer (`fc_out`).

`kalmannet_c.npz` is in `pipeline/` and `models/` (md5 `d7d81216...`, same as `deploy_rpi/` and the build server).

## 4. The 12 inputs and their origin

Building blocks (robot, `_unicycle_step` from `:443`):

| Symbol | Code | Origin | Where |
|---|---|---|---|
| `d` | `d` | 4 UWB ranges minus the site's fixed range offset (0 on the robot site) | start of `_unicycle_step` |
| `y_k` | `lse` | UWB only: team LSE fix (or last fix if none this frame) | `self._lse(d)` |
| `y_{k-1}` | `self.y_prev` | last frame's LSE fix | `:613` |
| `p_{k|k-1}` | `p_prior` | wheel + IMU prediction | `:522` |
| `p_{k-1|k-1}` | `self.p_prev` | last frame's final estimate | `:613` |
| `p_{k-1|k-2}` | `self.p_prior_prev` | last frame's prediction | `:613` |
| `cond` | `self.cond` | anchor layout only, `min(cond(M), 10)`, computed once | `:358` |

| # | Formula | Meaning | Origin | Typical raw size (training data, median / 95 %) |
|---|---|---|---|---|
| 1-2 | `(y_k - y_{k-1})/300`, clip +-3 | how far the UWB fix jumped | UWB only | 45 / 282 mm |
| 3-4 | `(y_k - p_{k|k-1})/500`, clip +-3 | innovation: fix vs prediction | UWB + wheel/IMU | 167 / 703 mm |
| 5-6 | `(p_{k|k-1} - p_{k-1|k-1})/300`, clip +-3 | predicted step | wheel + IMU | 2 / 11 mm |
| 7-8 | `(p_{k|k-1} - p_{k-1|k-2})/500`, clip +-3 | change between predictions = this step + last correction | wheel/IMU + last UWB correction | 5 / 15 mm |
| 9 | 1 if a fix exists, else 0 | fix valid | UWB | always 1 in training |
| 10 | `RMS(d_i - range implied by y_k)/500` | range disagreement with the fix | UWB | |
| 11 | `sum exp(-r_i^2/(2*500^2))/4` | correntropy agreement (1 = all agree) | UWB | |
| 12 | `cond/10` | anchor geometry | anchor layout | 0.2215 room 315, 0.269 room 0 |

Inputs 9-12: `side_features` (`:190`); inputs 1-8 and the join: `f = np.concatenate(...)` (`:571`);
into the network at `:578`. No fix: inputs 9-12 = `[0, 2.0, 0, 1.0]`.
Each (x, y) difference gives two inputs (odd = x, even = y).

In training the formulas are the same but `y_k` is the linear LSE on MCC-cleaned ranges, `p_{k|k-1}` is a
constant-velocity prediction (no wheel/IMU), and input 12 = 0.2215.

## 5. Why /300 and /500, and units

**Origin.** Hand-set in the training script (`# Feature scaling: dynamic ranges in mm`); nothing derives them
or shows other values were tried. The robot must use the same values: the weights were trained on them.

**Purpose.** Bring inputs near +-1: the first layer is weights x input and the GRU gates (sigmoid, tanh) go flat
for large values. /300 for frame-to-frame differences, /500 for differences against the prediction (larger).
The +-3 clip caps a bad frame at 900 mm (/300) or 1500 mm (/500).

**Fit** (measured on rect + square, 2 of the 3 training runs, replaying the training filter with gamma = 1):

| Inputs | Scale | Median / 95 % raw | 95 % after dividing | Clipped |
|---|---|---|---|---|
| 1-2 fix jump | 300 | 45 / 282 mm | 0.94 | 0.33 % |
| 3-4 innovation | 500 | 167 / 703 mm | 1.41 | 0.12 % |
| 5-6 predicted step | 300 | 2 / 11 mm | 0.04 | 0 % |
| 7-8 prediction change | 500 | 5 / 15 mm | 0.03 | 0 % |

Inputs 1-4 fit. Inputs 5-8 stay below ~0.05: the network sees them as nearly 0. The first-layer weights do not
compensate (column norms 5-8: 1.2-2.0; inputs 3-4: 2.6-2.7); at the 95 % level inputs 5-8 add 0.04-0.08 to
the first layer, inputs 3-4 about 3.6-3.9. A better scale for 5-8 would be about /20 (needs retraining).

**Units after division: none.** mm / mm. Value 1.0 = 300 mm (inputs 1-2, 5-6) or 500 mm (3-4, 7-8).
Back to mm: x 300 or x 500; to cm: x 30 or x 50. Example: input 1 = 0.94 -> 282 mm (28.2 cm).

## 6. From a raw log to the 12 inputs (training data)

**Stage A: raw log -> cleaned CSV** (`mcc_voting_preprocessor.py` at the project root, run once, offline).
Raw file (e.g. `datasets/data315/Rectangle_315G2_8294x3609.csv`): one line per anchor message,
`timestamp, robot_V, robot_deg, anchor_id, range, FP_*, CIR0..CIR49`. CIR columns are not used.

1. Frames: messages split by anchor; the k-th message of each anchor forms frame k (by count, not time).
   11,370 messages -> 2,842 frames for the rectangle run.
2. Candidates: 4 three-anchor fixes (each leaves one anchor out) + 1 four-anchor fix, h = 1200 mm.
3. Drop candidates outside the room box, or (when moving > 30 mm/s) more than 250 mm backwards against the
   direction of the last 10 frames.
4. Score: `sum exp(-res^2/(2*500^2))` over the 4 anchors.
5. If the 4-anchor score >= 3.75: keep the raw ranges. Else softmax vote (tau 0.2) -> one position; ranges more
   than 250 mm longer than it implies are pulled toward the implied value.
6. No candidate left, or the vote jumps backwards: `is_reliable = 0`, previous ranges repeated.

Output: `data315_<run>_mcc_voted.csv` (`timestamp, d0..d3, v_mm_s, gz, is_reliable`). The two in
`datasets/train/` are byte-identical to `datasets/data315/mcc_voted_distances/`. **Training reads 3 runs**
(rect 2,842, square 1,570, straight 905 frames); `data315_straight_mcc_voted.csv` is missing from this
bundle (copy in `datasets/data315/mcc_voted_distances/`), so `load_data('straight')` would fail here.

**Stage B: cleaned CSV -> fix + inputs 9-12** (`load_data`, `train_knetc_multitraj.py:143`, once per run).
LSE fix `y_t` per frame (linear `solve_lse`, `:58`); inputs 9-12 per frame (`compute_side_feature_single`, `:81`).
Labels: nearest point on the reference route to the LSE fix (`gt_targets`, `:188`).

**Stage C: inside the filter loop -> inputs 1-8** (every frame, every epoch, from `:334`).
Prediction with constant velocity, dt = 0.02 s; differences as in section 4; join with inputs 9-12;
the network gives gamma; this frame's fix, prediction and estimate are kept for the next frame
(start: all three = the route start point).

## 7. The LSE fix y_k in detail (training solver, `solve_lse`)

Worked frame: first row of `data315_rect_mcc_voted.csv`, `d = [1689, 5291, 11520, 10563]` mm,
anchors a0 (0,0), a1 (0,5909), a2 (10236,5909), a3 (10236,0).

1. Floor distance: `dg_i = sqrt(max(0, d_i^2 - 1200^2))` -> `[1188.6, 5153.1, 11457.3, 10494.6]`.
2. One circle per anchor: `(x - a_ix)^2 + (y - a_iy)^2 = dg_i^2`.
3. Subtract circle i from circle 0 (removes x^2 + y^2):
   `2(a_ix - a0x) x + 2(a_iy - a0y) y = (dg0^2 - dg_i^2) - (a0x^2 - a_ix^2) - (a0y^2 - a_iy^2)`, i = 1..3 -> `M p = b`:
   ```
   M = [[    0, 11818],      b = [ 9774321,
        [20472, 11818],            9834298,
        [20472,     0]]           -3948552]
   ```
   M depends only on the anchors (same every frame); only b changes.
4. `np.linalg.lstsq` -> `y_t = (-127.6, 940.1)` mm (equations miss by about +-1.3e6 mm^2).
5. Fallback never used in training: cond(M) = 2.2, so every frame has a fix and input 9 is always 1.
6. Residual check: the fix implies `[1530, 5113, 11556, 10475]` vs measured -> residual `[159, 178, -36, 88]`,
   input 10 = RMS 127 / 500 = 0.25. Frames with `is_reliable = 0` repeat the previous ranges -> same fix ->
   inputs 1-2 exactly 0 (420 frames rect, 146 square).

Limits: anchor 0 appears in every equation (its error counts three times); errors are minimised in mm^2, not mm;
the robot uses the team LSE (anchor pairs + Gauss-Newton), so its fixes differ slightly from training.

## 8. From raw ranges to gamma (one robot frame)

1. **Frame**: robot_server keeps the newest range per anchor; 4 ranges within 80 ms -> `d`. (run_device: one CSV
   line `timestamp, d0..d3, v_mm_s[, heading_deg]`.) Wheel speed `v` and IMU heading come from the car.
2. **LSE fix** `y_k` from `d` (team LSE, h = 1200 mm); last fix if it fails.
3. **Prediction** `x += s v dt cos th`, `y += s v dt sin th`, `th += change of IMU heading`, `s` learned.
4. **Inputs 9-12** from `d` and `y_k` (`side_features`).
5. **Inputs 1-8** from the differences (section 4).
6. **GainNet** -> 4 outputs -> mean = gamma.
7. **Update**: gain from the 4 slant ranges (ranges more than 1200 mm off are dropped; Huber: larger misses count
   less), multiplied by gamma: `K = P H^T (H P H^T + R)^-1 * gamma`, `x = x_pred + K nu`. Then the current fix,
   prediction and estimate are stored for the next frame.

## 9. The 4 network outputs and the raw scores

**What they are.** Four "trust UWB" values per frame. Each: `out_i = 0.35 + 1.2 sigmoid(raw_i)`, 0.35..1.55.
Only their mean (gamma) is used: robot = mean of all 4 (`:578`); training = mean over anchors that passed the
1200 mm gate. They were meant as one value per anchor, but the loss scores only the mean, so they never learned
that. They are four slightly different readings of the same GRU memory.

**Raw score.** `raw_i = w_i . h + b_i` (`w_i` = row i of `fc_out.weight`, 80 weights; `h` = top GRU memory, 80
values in -1..1; `b_i` about 0: `[0.002, -0.001, 0.005, -0.01]`). No unit. Meaning: the network's
"trust UWB more (+) / less (-)" score.

| raw | output | meaning |
|---|---|---|
| very negative (-5) | ~0.36 | least trust in UWB |
| 0 | 0.95 | about a normal Kalman update |
| very positive (+5) | ~1.54 | most trust in UWB |

Example quiet frame (made-up input, trained weights, after 30 frames): raw `[0.142, 0.338, -0.703, -0.454]` ->
outputs `[0.993, 1.051, 0.747, 0.816]` -> gamma 0.902. Largest terms of output 1's raw score: memory 49
(0.969 x 0.238 = +0.230), memory 36 (0.969 x 0.222 = +0.215), memory 8 (0.930 x -0.129 = -0.120).
The 80 memory values have no nameable meaning; they are features the network built in training.

**Measured** (replay of rect + square, 4,412 frames, training filter):

| | Mean | SD | Min | Max |
|---|---|---|---|---|
| Output 1 | 1.216 | 0.152 | 0.617 | 1.351 |
| Output 2 | 1.281 | 0.156 | 0.571 | 1.410 |
| Output 3 | 1.216 | 0.296 | 0.628 | 1.442 |
| Output 4 | 1.193 | 0.257 | 0.497 | 1.408 |
| gamma | 1.227 | 0.203 | 0.578 | 1.398 |

Correlation between outputs 0.56-0.97. Correlation of output i with anchor j's range error shows no diagonal
pattern; output 2 drops with any large error (-0.44 / -0.50 for anchors 0 / 1), output 3 hardly reacts.

| Frame type (training rule) | Frames | Target | gamma given |
|---|---|---|---|
| Normal | 1,405 (32 %) | 0.92 | 0.977 |
| "Corner" (fix > 200 mm from prediction) | 2,783 (63 %) | 1.35 | 1.368 |
| Poor quality (RMS > 400 mm or score < 0.6) | 224 (5 %) | 0.55 | 1.033 |

The 200 mm "corner" rule fires on most frames (median innovation 167 mm). Poor-quality frames are not handled.

## 10. The trust-factor equation

```
1. a_k = ReLU(W_in f_k + b_in)                                          12 -> 80
2. per GRU layer (x_k = a_k for layer 1, layer 1's h_k for layer 2):
   r_k = sigma(W_r x_k + U_r h_{k-1} + b_r)                              reset gate
   z_k = sigma(W_z x_k + U_z h_{k-1} + b_z)                              update gate
   n_k = tanh(W_n x_k + b_n + r_k * (U_n h_{k-1} + b'_n))               candidate memory
   h_k = (1 - z_k) * n_k + z_k * h_{k-1}                                 new memory
3. raw_i = w_i . h_k + b_i                                              80 -> 4
4. gamma_i = 0.35 + 1.2 sigma(raw_i)                                    0.35 < gamma_i < 1.55
5. gamma_k = (gamma_1 + gamma_2 + gamma_3 + gamma_4)/4                  robot
6. K_k = gamma_k P_{k|k-1} H^T (H P_{k|k-1} H^T + R)^-1
   x_k = x_{k|k-1} + K_k nu_k,   P_k = (I - K_k H) P_{k|k-1}
```
sigma(x) = 1/(1 + e^-x); `*` = element-wise. Short form:
`gamma_k = mean_i [0.35 + 1.2 sigma(w_i . GRU(ReLU(W_in f_k + b_in), memory) + b_i)]`.
Thesis: eq. (3.49) for gamma, eq. `kn_upd` (section 3.7.12) for the update.

## 11. How gamma weights UWB against wheel + IMU

Wheel and IMU are not weighted against each other: together they form one prediction `x_pred`.

**Weighted-average form** (same update rewritten; not in the thesis):
```
x_k = (I - gamma K H) x_pred + gamma K (ranges)        weight on wheel + IMU: I - gamma K H;  on UWB: gamma K H
one axis:  W_UWB = gamma P/(P + R_eff)
           W_odo = 1 - W_UWB = (R_eff + (1 - gamma) P)/(P + R_eff)
```
**Proof that lower gamma trusts wheel + IMU more:** `dW_UWB/dgamma = K > 0` and `dW_odo/dgamma = -K < 0`
(K > 0 because P > 0, R > 0). gamma -> 0: `x_k = x_pred` (dead reckoning); gamma = 1: standard Kalman.
**As a noise level:** `gamma P/(P+R) = P/(P+R_eff')` gives `R_eff' = (P + R)/gamma - P`; gamma < 1 -> UWB
treated as noisier than sigma_r = 250 mm.

**Prediction uncertainty** (`P = F P F^T + Q`, `:520-522`), growth per frame:
```
along the heading:   var_along += q_pos^2 dt + (u dt)^2 var_s          (wheel: speed-factor uncertainty)
across the heading:  var_cross += q_pos^2 dt + (s u dt)^2 var_theta    (IMU: heading uncertainty)
```
q_pos = 20 mm/sqrt(s), q_theta = 1 deg/sqrt(s), q_s = 0.01/sqrt(s).
**UWB noise** (`:587`): `R_i = 250^2`, or `250^2 * |nu_i| / 60` when `|nu_i| > 60 mm` (Huber).
**Steady state:** `P ~ sqrt(Q R_eff)`, so `W_UWB ~ gamma sqrt(Q / R_eff)`.

**Measured on the 3 thesis runs** (moving frames, `gamma K H = I - P_k P_{k|k-1}^-1` from the filter's matrices):

| Run | Weight on UWB: median (5-95 %) | Weight on wheel + IMU | Prediction sigma |
|---|---|---|---|
| 20261101_193515 | 0.028 (0.022-0.038) | 0.972 | 36.8 mm |
| 20261102_201404 | 0.026 (0.021-0.033) | 0.974 | 35.1 mm |
| 20261102_203930 | 0.026 (0.021-0.035) | 0.974 | 35.5 mm |

About 97 % of each update comes from wheel + IMU; UWB closes a gap in ~1/0.027 = 37 frames (~1.9 s at
20 frames/s). With gamma 0.6 the UWB weight is ~0.016; with 1.35 ~0.036.

Limit: `P = (I - gamma K H) P` is the optimal covariance only at gamma = 1; with gamma != 1 the stated P is
approximate. It does not change the weighting argument.

## 12. gamma > 1

The filter trusts UWB more than a standard Kalman filter: `gamma K > K`.
Good: catches up faster in turns (less lag) - the training target for "corner" frames was 1.35.
Bad: follows UWB noise and multipath jumps more.
P shrinks more than justified -> next K smaller (self-limiting).
Overshoot past the measurement needs `gamma K > 1` (K > 0.645 at gamma 1.55): prediction uncertainty above
~340 mm for one range, ~240 mm with 4. The filter starts at 200 mm and resets to 150 mm after the heading
check, so it does not happen in practice; nothing in the code prevents it.
Thesis runs: gamma mostly 0.89-1.30 (5th-95th percentile), max 1.40.

## 13. How gamma affects the AMR

gamma does not steer the robot: driving is manual from the web page (`/cmd` goes straight to the car).
gamma changes only the estimate: map dot and trail, log, cross-track error, and how fast heading and the speed
factor are corrected (gamma scales the whole Kalman correction).

| gamma | Pull toward UWB (if a normal update is 100 mm) | Effect |
|---|---|---|
| 0.6 | 60 mm | smoother, less jitter; slower in turns and against drift |
| 0.95 | 95 mm | about a normal Kalman filter |
| 1.35 | 135 mm | faster in turns; follows UWB noise more |

**How much the network helps** (`evaluation/multi_run.py`, 3 thesis runs):

| | RMSE | 95 % | Max | Lag |
|---|---|---|---|---|
| FusionNet with network (gamma ~0.95, 0.89-1.30) | 57.8 mm | 108.7 mm | 182.3 mm | 2.0 frames |
| Same filter, gamma = 1 | 58.7 mm | 109.7 mm | 180.4 mm | 1.7 frames |

The network adds ~1 mm (1.5 %). Most of FusionNet's gain over LSE comes from the wheel + IMU model, the learned
speed factor and the gated range update. (Not yet in the thesis.)

## 14. Do wheel and IMU data go through the model?

- **Filter: yes**, in the prediction (`:512`): `x += s v dt cos th`, `y += s v dt sin th`, `th += dth_imu`
  (only the change of the IMU heading). Wheel speed also detects motion start (> 1 mm/s) and drives the
  start-heading check over the first 800 mm.
- **Network: not directly.** No input is wheel speed or heading. Inputs 3-8 use the prediction `p_{k|k-1}`,
  so odometry reaches the network only as "where the prediction put the robot" (see section 4).
- **Training: no wheel or IMU at all** (constant-velocity prediction). On the robot, inputs 3-8 come from
  odometry-based predictions the network never saw.

## 15. Where x_k is

Robot (`uwb_pipeline.py`, `_unicycle_step`); state `[x, y, theta, s]` (x[0], x[1] mm; x[2] rad; x[3] speed
factor; x[4] range-offset state, not covered here):

| Line | Code | Meaning |
|---|---|---|
| 470 | `self.x = np.concatenate([[p0[0], p0[1], self.start_heading, c['s0']], ...])` | x_0 |
| 507 | `x = self.x` | x_{k-1} |
| 512 | `xp = x.copy(); xp[0] += ...` | x_{k|k-1} = x_pred (wheel + IMU) |
| 605 | `xp = xp + K @ iv` | x_k = x_{k|k-1} + gamma K nu (K includes `* gamma`) |
| 616 | `self.x, self.P = xp, P` | store x_k, P_k |
| 619 | `return xp[:2].copy()` | output (x_k, y_k) |

Training (`train_knetc_multitraj.py`), state `[x, y, v_x, v_y]`: start `x = np.array([p0[0], p0[1], 0, 0])`,
prediction `x = F @ x`, update `x = x + k_num @ innov_v` (`k_num = gamma K`).
Thesis: `ch3_theory.tex` line 407 (state, section 3.7.8), line 473 eq. `kn_upd` (update, section 3.7.12).

## 16. The speed factor s

`s` = real speed / speed the car reports (mm/s / mm/s): **no unit**. With s = 0.45 a reported 300 mm/s becomes
135 mm/s in the prediction.

**Why 0.45:** not measured with a tape; it is what UWB showed. `s` is a filter state corrected every frame;
on the early-November room-0 runs it settled at 0.43-0.47 every time (site note: "learned s 0.43-0.46 on all
runs"; equations file: "ended at 0.45-0.47"). The teammates found 0.4424 independently (`--v-scale 0.4424`).
So the start value is set close to where the filter ends anyway. The car reported about 2.2x too fast on that
setup (cause not recorded; likely wheel size or encoder setting).

Settings: `s0_std` 0.1 (start spread), `q_s` 0.01/sqrt(s) (slow drift), clamp [0.1, 3].
End of the 3 thesis runs: 0.452 / 0.459 / 0.466 (`thesis_eval/results/multi_run.json`).

| Site file | s0 | Why |
|---|---|---|
| `site_thesis_room0.json` | 0.45 | before 2026-11-04 the car reported ~2.2x too fast |
| `site_robot.json` | 1.0 | from 2026-11-04 the car reports true speed (learned ~1.04) |

## 17. Is our MCC adaptive?

No. All settings are fixed and the robot does not run MCC.

| Where | What | Settings | On the robot? |
|---|---|---|---|
| `mcc_voting_preprocessor.py`, `Voter` (`:247`) | range cleaning by triplet voting | sigma 500 mm, tau 0.2, gates 250 / -250 mm | no (training data only; no `voter` block in the robot sites) |
| input 11 (`side_features`) | correntropy score | sigma 500 mm | yes, only as a network input |
| robot range update | Huber weight, not MCC | 60 mm | yes |

Per-frame weights change with the residuals (normal MCC behaviour), but the kernel width never adapts
(adaptive MCC would set sigma from residual statistics, e.g. a running MAD or Silverman's rule). The only
adaptive element in FusionNet is gamma from the GRU.

## 18. Known gaps and open items

- Training/robot mismatch: MCC-cleaned ranges, linear LSE and constant-velocity prediction in training vs raw
  ranges, team LSE and wheel + IMU prediction on the robot (thesis Ch6).
- Inputs 5-8 near 0 (scales too large); 4 outputs not per-anchor; poor-quality target not learned; "corner"
  rule fires on 63 % of frames (thesis Ch6).
- The network adds ~1 mm RMSE on the thesis runs (not yet in the thesis).
- 2026-12-14: weights, `.pth`, the straight training file, `evaluation/baselines/` and `results/` copied in (from
  `deploy_rpi/`, `models/checkpoints/` and the build server, hashes checked). `firmware/` and the large datasets
  folders stay on the build server (`~/kalmannet_training/fusionnet`).
- `deploy_rpi/site_robot.json` (deployed copy) still has the old `_v_scale_note` ("starts at 0.45").
- Push of the commented bundle to the build server pending (not reachable from this network).
