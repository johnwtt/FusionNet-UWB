# FusionNet project: line-by-line code report

Date: 2026-12-01

## 1. Scope

This report explains every line of our own code in the FusionNet project. The project folder is
`~/kalmannet_training/fusionnet` on the build server, and the robot copy is `~/deploy_rpi` on the Pi.

The report documents the versions that run on the robot today. They are the files in the fusionnet folder's
`pipeline/`, `training/` and `evaluation/` (updated 2026-12-01).

Line numbers in this report refer to the code without inline comments (the 2026-12-01 version). On 2026-12-04 explanation comments were added above the code lines; the code itself is unchanged, so add the comment lines to get the line number in the current file. The uncommented copy is kept in `fusionnet_backup_20261204_before_comments/` on the build server.

| Folder | File | Lines | Role |
|---|---|---|---|
| pipeline | `uwb_pipeline.py` | 352 | Localisation filter and FusionNet gain network (numpy only) |
| pipeline | `robot_server.py` | 337 | Robot program on the Pi: car, UWB tag, live web page |
| pipeline | `run_device.py` | 81 | Run the filter on a text stream (serial, file or stdin) |
| training | `train_knetc_multitraj.py` | 257 | Training of the gain network (see `FUSIONNET_TRAINING_REPORT.md`, section 5) |
| training | `export_weights.py` | 13 | Convert the trained PyTorch weights to numpy for the Pi |
| evaluation | `export_inputs12.py` | 68 | Export the 12 network inputs and γ of a run |
| evaluation | `multi_load.py` | 12 | Load a robot_server log for replay |
| evaluation | `run_compare.py` | 122 | Replay and score methods on logged runs |
| evaluation | `multi_run.py` | 108 | Chapter V metrics, ablation and figures |

Not covered:
- The teammates' baseline code (`evaluation/baselines/`).
- The helper scripts inside `datasets/`.
- The Nordic firmware SDK.
- `training/not_used/train_knetc_adaptive.py`. This script did **not** produce the deployed weights.

Lines that handle the **range offset** (a constant correction applied to the measured ranges) are marked
"range-offset handling, not covered". Where a line does other work as well, only the other work is explained.

Notation:
- Positions are in mm, speeds in mm/s, time in s and angles in rad, unless a line says otherwise.
- "LSE fix" means the least-squares position computed from the 4 ranges of one frame.

---

## 2. `pipeline/uwb_pipeline.py`

This file is the localisation pipeline as one module. It needs only numpy.

### 2.1 Header and LSE solvers (lines 1–88)

| Line | Explanation |
|---|---|
| 1 | Opens the module docstring. |
| 2 | States what the module is: the pipeline as a light module for the Raspberry Pi 4. |
| 3 | Only numpy is needed. The gain network runs as plain numpy GRU equations. |
| 4 | Blank docstring line. |
| 5 | One sample = one UWB frame: 4 slant ranges, wheel speed and optionally the robot heading. Processing is causal (past and present data only). |
| 6 | Optional step: MCC triplet voting of the ranges. |
| 7 | Range-offset handling, not covered. |
| 8 | Main chain: LSE fix → 4 quality inputs → prediction → FusionNet gain scale → Huber range update. |
| 9 | Then the wheel-speed / zero-velocity update, room clamp and the optional heading velocity update. |
| 10–11 | Lists the older scripts this module was ported from, and the units used. |
| 12 | Blank. |
| 13–15 | Usage example: load a site file and weights, then call `step` once per frame to get (x, y). |
| 16 | Closes the docstring. |
| 17–18 | Imports: `json` (site files), `math`, `numpy`. |
| 19 | Blank. |
| 20 | `TRIPLETS`: the 4 ways to pick 3 of the 4 anchors (each row leaves one anchor out). The voter uses them. |
| 21–22 | Blank. |
| 23 | `solve_lse(d, A, h)`: linear least-squares position from 4 slant ranges `d`, anchor positions `A` and height difference `h`. |
| 24 | Converts each slant range to a floor-plane range: √(d² − h²), not below 0. `a0` = anchor 1, the reference anchor. |
| 25 | Matrix `M` = 2·(anchor i − anchor 1) for anchors 2–4. Subtracting the circle equation of anchor 1 makes the problem linear. |
| 26 | Right-hand side `b` of the linear system M·p = b. |
| 27–28 | Solves M·p = b by least squares and returns (x, y). |
| 29–30 | On a numeric failure, returns NaN (no fix). |
| 31–32 | Blank. |
| 33 | Class `TeamLSE`: the Gauss-Newton LSE also used in the IMM system. Our filter uses it as its measurement-quality reference. |
| 34–36 | Docstring. Floor range √(max(10, r² − h²)); linear start from all 6 anchor pairs; at most 10 Gauss-Newton steps (damping 1e-4, stop when the step is < 0.05 mm), warm-started from the previous fix. |
| 37 | Docstring: `h` is the anchor height above the tag. The rest of the line is range-offset handling, not covered. |
| 38 | Constructor: anchors `A`, height `h` and an optional offset argument (range-offset handling, not covered). |
| 39 | Stores the anchors and height as floats. The rest of the line is range-offset handling, not covered. |
| 40 | `state` = previous fix (used as the warm start); empty at first. |
| 41 | Blank. |
| 42 | `_linear(r2)`: start position from floor ranges `r2`. `ok` marks the anchors with a valid range. |
| 43 | Empty lists for the rows and right-hand side. |
| 44–46 | Loop over every pair (i, j) of anchors. Skip pairs that include an invalid anchor. |
| 47 | Each pair gives one linear equation: 2(Aj − Ai)·p = ri² − rj² + |Aj|² − |Ai|². |
| 48 | With fewer than 2 equations, return the centre of the anchors. |
| 49 | Least-squares solution of the pair equations. |
| 50–51 | If the solution is NaN, return an average of the anchors weighted by 1/range. |
| 52 | Return the linear start position. |
| 53 | Blank. |
| 54 | `__call__(ranges)`: compute one fix. |
| 55 | Docstring: input the 4 slant ranges (NaN = missing); output (x, y). |
| 56 | Converts the ranges to an array. The rest of the line is range-offset handling, not covered. |
| 57 | Keeps ranges that are finite and between 100 mm and 30 m. |
| 58 | Floor-plane range √(max(10, r² − h²)) for valid anchors, 0 for invalid. |
| 59 | Start point: the previous fix if there is one, else the linear start. |
| 60 | Copy of the start point to iterate on. |
| 61 | Gauss-Newton needs at least 3 valid anchors. |
| 62 | At most 10 iterations. |
| 63 | Vector from each valid anchor to the current point, its length `d`, and a mask that drops anchors closer than 1e-4 mm. |
| 64 | Stop if fewer than 3 anchors remain. |
| 65 | Jacobian rows = unit vectors from the anchors; residual = predicted range − measured floor range. |
| 66 | Gauss-Newton step: solve (JᵀJ + 1e-4·I)·dx = −Jᵀ·res. |
| 67 | If the matrix is singular, stop. |
| 68 | Apply the step. |
| 69 | Stop when the step is shorter than 0.05 mm. |
| 70 | With fewer than 3 anchors, keep the start point. |
| 71 | Save the fix for the next warm start and return it. |
| 72–73 | Blank. |
| 74 | `make_lse(site)`: builds the LSE that the site file asks for. |
| 75–76 | Docstring: the `lse` block chooses the method; `'team'` = `TeamLSE`. |
| 77–78 | Docstring: `'v8'` = linear LSE with anchor 1 as reference and equal weights, one fix per complete 4-range frame. |
| 79 | Docstring: without an `lse` block, our linear `solve_lse` is used. |
| 80 | Docstring: returns a function ranges → (x, y). |
| 81 | Reads the `lse` block and the anchor positions. The rest of the line is range-offset handling, not covered. |
| 82–83 | Method `'team'`: return a `TeamLSE` with the block's height (default 1200 mm). The offset argument is range-offset handling, not covered. |
| 84 | Method `'v8'`. |
| 85 | Height for this method. The rest of the line is range-offset handling, not covered. |
| 86 | Returns a function that calls `solve_lse` with the site anchors and that height. |
| 87 | Default case: site height `h`. The rest of the line is range-offset handling, not covered. |
| 88 | Returns a function that calls `solve_lse`. |

### 2.2 LSE accuracy map for the web page (lines 89–110)

| Line | Explanation |
|---|---|
| 89–90 | Blank. |
| 91 | `lse_rmse_grid`: predicted LSE position error on a grid over the room, for range noise σ. Used only for the contour lines on the live map. |
| 92 | Docstring: model RMSE in mm, independent range noise σ. |
| 93 | Docstring, linear method: the range noise is propagated through the linear system. The covariance of `b` is mapped by the pseudo-inverse M⁺. |
| 94–95 | Docstring, `'team'` method: covariance = (JᵀWJ)⁻¹. The rows of J are unit vectors to the anchors; the weights include the slant-to-floor scaling. |
| 96 | Docstring: return format (grid origin, step, size, values row by row). |
| 97 | Anchor array; linear matrix `M` as in `solve_lse`; its pseudo-inverse `Mp`. |
| 98 | Grid origin = lowest anchor x/y minus a 700 mm margin. |
| 99 | Number of grid points in x and y. |
| 100 | Grid coordinates X, Y. |
| 101 | Squared slant range from each grid point to each anchor. |
| 102 | `'team'` method. |
| 103 | Floor-plane vectors from the anchors to each grid point. |
| 104 | Floor distance (at least 1 mm), unit vectors `u`, and weights w = (floor²/slant²)/σ². |
| 105 | Information matrix F = Σ w·u·uᵀ; RMSE = √trace(F⁻¹). A tiny 1e-12 term keeps the inversion stable. |
| 106 | Linear method. |
| 107 | Covariance of `b`: 4σ²·(d0² on every element + di² on the diagonal). |
| 108 | Position RMSE = √trace(M⁺·C·M⁺ᵀ). |
| 109 | Returns the grid description and the rounded values as a list. |

### 2.3 Quality inputs and the gain network (lines 110–137)

| Line | Explanation |
|---|---|
| 110–111 | Blank. |
| 112 | `side_features`: network inputs 9–12. Arguments: ranges `d`, LSE fix `p`, anchors `A`, height `h`, geometry condition number `cond_M`. |
| 113 | Docstring: [fix valid, residual RMS/500, consistency/4, condition/10]. |
| 114 | No fix: returns [0, 2, 0, 1] (invalid, large residual, no consistency, worst geometry). |
| 115 | Residual per anchor = measured range − range predicted at the fix (3-D distance with height h). |
| 116 | Consistency score = Σ exp(−r²/(2·500²)), with the exponent capped at 30. Each anchor that agrees with the fix adds about 1. |
| 117 | Returns the 4 inputs scaled to about 0–1, as float32. |
| 118–119 | Blank. |
| 120 | Section comment: gain network (numpy GRU). |
| 121 | Class `GainNet` (the FusionNet gain network). |
| 122 | Docstring: Linear 12→80 + ReLU → 2-layer GRU(80) → Linear 80→4 → γ = 0.35 + 1.2·sigmoid; same maths as the PyTorch GRU. |
| 123 | Constructor: input the weight arrays from `kalmannet_c.npz`. |
| 124 | Stores every array as float32. `self.h` (GRU memory) starts empty. |
| 125 | Blank. |
| 126–127 | Sigmoid 1/(1 + e⁻ˣ). |
| 128 | Blank. |
| 129 | `step(f)`: one frame; `f` = the 12 inputs. |
| 130 | Input layer: weights·f + offset vector, then ReLU (negative values set to 0). Output: 80 numbers. |
| 131 | First call: both GRU memories set to 80 zeros. |
| 132 | Loop over the 2 GRU layers. |
| 133 | `gi` = input weights·layer input + offset; `gh` = memory weights·old memory + offset. Each holds three blocks of 80 values (reset, update, candidate). |
| 134 | `H` = 80. Reset gate r = σ(gi₁ + gh₁); update gate z = σ(gi₂ + gh₂). |
| 135 | Candidate n = tanh(gi₃ + r·gh₃). New memory = (1 − z)·n + z·old memory. It is the input of the next layer. |
| 136 | Output layer: weights·memory + offset → 4 numbers → γ = 0.35 + 1.2·sigmoid, each in (0.35, 1.55). |
| 137–138 | Blank. |

### 2.4 Streaming MCC voter (lines 139–182)

The robot site file does not switch the voter on. It is kept for the older room-315 site files.

| Line | Explanation |
|---|---|
| 139 | Section comment. |
| 140 | Class `Voter`. |
| 141 | Docstring: the MCC triplet voting, one sample at a time, causal (current ranges + past positions). |
| 142 | Constructor: anchors, height, room box `bbox`, start point `p0`, kernel width σ = 500 mm, softmax temperature τ = 0.2, outlier gate 250 mm, backward gate −250 mm. |
| 143 | Stores these settings. |
| 144 | Track of recent voted positions (starts at `p0`); `d_prev` = last output ranges. |
| 145 | Blank. |
| 146 | `_triplet(idx, s)`: position from 3 anchors only. |
| 147 | Floor ranges of those 3 anchors; first one is the reference. |
| 148 | 2×2 linear system, built like `solve_lse`. |
| 149–150 | Solve it exactly; NaN if singular. |
| 151 | Blank. |
| 152 | `step(s, v_wheel)`: vote on one set of 4 ranges. |
| 153 | Short names; ranges as an array. |
| 154 | 5 candidate positions: the 4 triplet fixes and the 4-anchor fix. |
| 155 | `fwd` = whether the direction of travel is known; `u` = that direction. |
| 156 | Only with ≥ 10 past positions and wheel speed > 30 mm/s. |
| 157 | Displacement over the last 10 positions and its length. |
| 158 | If it is > 30 mm, take its unit vector as the travel direction. |
| 159 | Lists of valid candidates and their scores; `s4` = score of the 4-anchor fix. |
| 160 | Loop over the candidates. |
| 161 | Skip a candidate that is NaN or outside the room box. |
| 162 | When moving, skip a candidate more than 250 mm behind the last position. |
| 163 | Residuals of all 4 ranges at that candidate. |
| 164 | Score = Σ exp(−r²/(2σ²)) (exponent capped at 50). Store the candidate and its score. |
| 165 | Remember the 4-anchor fix's score. |
| 166 | `hold()`: keeps the previous output ranges. |
| 167 | Repeats the last position in the track; returns the previous ranges (or the current ones the first time). |
| 168–169 | No valid candidate: hold; the frame is marked not reliable. |
| 170–171 | 4-anchor fix agrees with almost all ranges (score ≥ 3.75 of 4): keep the raw ranges; store that fix. |
| 172 | Otherwise: |
| 173 | Softmax weights exp((score − max)/τ); weighted mean position `pv`. |
| 174–175 | If `pv` is more than 250 mm behind the travel direction: hold, not reliable. |
| 176 | Otherwise: |
| 177 | Store `pv`; expected ranges from `pv`. |
| 178 | Excess of each range above its expected value, beyond the 250 mm gate. |
| 179 | Blend weight `al` = exp(−excess²/(2(0.6σ)²)). Output = al·measured + (1 − al)·expected; frame reliable. A range that is much too long is pulled to its expected value. |
| 180 | Keep the last 10 positions; store the output ranges. |
| 181 | Return the ranges and the reliable flag. |
| 182–183 | Blank. |

### 2.5 Filter setup (lines 184–226)

| Line | Explanation |
|---|---|
| 184 | Section comment: fusion filter. |
| 185 | `STILL_V` = 1 mm/s. A wheel speed above this means the robot has started moving. |
| 186–187 | Blank. |
| 188 | Class `Pipeline`. |
| 189 | Constructor: site settings, network weights, optional start point. |
| 190–191 | Docstring: the start point is where the robot is placed (default: the site file's `start.xy`). |
| 192 | Start point = argument, else the site's `start.xy`. |
| 193 | `start.fixed`: the robot is placed exactly on the start point. `start.sd_mm` (default 50 mm) = how well it is placed. |
| 194 | Stores the start point, anchors `A` and height `h`. |
| 195 | Range-offset handling, not covered. |
| 196 | `v_scale`: calibration factor for the wheel speed (default 1). |
| 197 | Noise settings for the older 4-state model: `q_pos`, `q_vel`, range noise `r_std`, Huber threshold. The first part of the line is range-offset handling, not covered. |
| 198 | Optional room bounds (clamp) and optional heading block. |
| 199 | Creates the voter if the site file has a `voter` block. |
| 200 | Creates the gain network. The state size `n` is range-offset handling, not covered. |
| 201 | Geometry condition number of the linear LSE matrix, capped at 10. This is network input 12. |
| 202 | Empty state, time, last LSE fix. `still_n` is unused; older scripts still set it. |
| 203 | If the site asks for the `'team'` or `'v8'` LSE, build it here. |
| 204 | `unicycle` block = settings of the odometry model (used on the robot). |
| 205 | Start heading from the site file (degrees → rad); `th_prev` = last IMU heading. |
| 206 | Blank. |
| 207–208 | `est_heading`: read-only property. |
| 209 | Docstring: the filter heading (odometry model only), else None. |
| 210 | Returns heading state `x[2]` when the odometry model is in use and running. |
| 211 | Blank. |
| 212–214 | `load(site_json, weights_npz)`: reads the JSON site file and the `.npz` weights, then builds a `Pipeline`. |
| 215 | Blank. |
| 216 | `_lse(d)`: the LSE fix used by the filter. |
| 217–218 | Range-offset handling, not covered. The line returns the site LSE if one is set, else `solve_lse`. |
| 219 | Blank. |
| 220–222 | Range-offset handling, not covered (start state of the older model with the extra state). |
| 223–224 | Older 4-state model: state [x, y, vx, vy] at `p0`; start covariance 300 mm (position) and 100 mm/s (velocity). |
| 225 | Clears the GRU memory; the previous positions used by the inputs are set to `p0`. |
| 226 | Blank. |

### 2.6 `step`: older constant-velocity mode (lines 227–247)

On the robot the site has a `unicycle` block, so line 230 sends every frame to `_unicycle_step` (section 2.7).

| Line | Explanation |
|---|---|
| 227 | `step(t, ranges, v_wheel, heading)`: one UWB frame. |
| 228 | Docstring: returns (x, y) in mm. |
| 229 | Applies the wheel-speed calibration. |
| 230 | With the odometry model, hand the frame to `_unicycle_step`. |
| 231 | Older mode: ranges as an array; frame reliable by default. |
| 232 | Runs the voter if it is set. |
| 233 | The first part of the line is range-offset handling, not covered. Short names for anchors and height. |
| 234 | LSE fix. |
| 235 | No fix: reuse the last one, else NaN. |
| 236 | First frame: start the filter at the start point or at the fix. |
| 237 | Time step: 0.016 s on the first frame, else the measured step clipped to 1–100 ms. |
| 238 | Quality inputs 9–12. |
| 239 | Prediction + gain-scaled range update (`_forward`, section 2.9). |
| 240 | Heading block. |
| 241 | With a heading block, a heading and speed > 5 mm/s: odometry velocity update. |
| 242 | Heading in map frame = s·IMU + offset. `Hv` picks the velocity states. |
| 243 | Kalman gain for a velocity measurement with noise `r_head`. |
| 244 | Measured velocity = speed·(cos, sin)(heading). Update state and covariance. |
| 245 | Store time and LSE fix. |
| 246 | Return (x, y). |
| 247 | Blank. |

### 2.7 `_unicycle_step`: the filter running on the robot (lines 248–298)

| Line | Explanation |
|---|---|
| 248 | `_unicycle_step`: one frame of the odometry model. |
| 249 | Docstring: prediction x += s·v·dt·cos θ, y += s·v·dt·sin θ, θ += change of the IMU heading. |
| 250 | Docstring: `s` (true / encoder speed) is a state. The rest of the line is range-offset handling, not covered. |
| 251 | Docstring: the update is the Huber range update scaled by the gain network. |
| 252 | Docstring: only heading changes from the IMU are used; the start heading comes from the site file. |
| 253 | Short names for the odometry settings, anchors and height. The rest of the line is range-offset handling, not covered. |
| 254–256 | Range-offset handling, not covered. Sets the state size `n` (the first 4 states are x, y, θ, s). |
| 257 | LSE fix of this frame. |
| 258 | First frame: create the state. |
| 259 | `fixed` = robot placed on the site start point. |
| 260 | Start position: the start point if fixed; else the LSE fix; else the start point; else the anchor centre. |
| 261 | State = [x, y, start heading, speed factor `s0`]. The rest of the line is range-offset handling, not covered. |
| 262 | Start position uncertainty: `start.sd_mm` if fixed, else 200 mm. |
| 263 | Covariance: position sd, heading sd `th0_deg`, speed-factor sd `s0_std`. The rest of the line is range-offset handling, not covered. |
| 264 | Clears the GRU memory; previous positions for the inputs = start. |
| 265 | Range-offset handling, not covered; `moved` = False (robot not yet moving). |
| 266 | Stores the first IMU heading as the reference. |
| 267 | No LSE fix: reuse the last one, else the filter position. |
| 268 | First wheel motion (speed > 1 mm/s): |
| 269 | mark the robot as moving; |
| 270 | if `heading_acquire_mm` > 0, the start-heading check is on; |
| 271 | start it: assumed heading, start position, distance 0, empty lists of dead-reckoned and LSE points. |
| 272 | Time step: 0.05 s on the first frame, else the measured step clipped to 1–200 ms. Store the time. |
| 273 | Heading change `dth` = 0 by default. |
| 274 | If an IMU heading is given: |
| 275 | change since the last frame, wrapped to (−π, π]; |
| 276 | store it. |
| 277 | Forward speed `u` (negative values set to 0). |
| 278 | If the start-heading check is active, feed it this frame (section 2.8). |
| 279 | Current state; cos and sin of the heading. |
| 280 | Prediction: x += s·u·dt·cos θ; y += s·u·dt·sin θ; θ += dth (wrapped). |
| 281 | Jacobian `F` of the prediction with respect to θ and s. |
| 282 | Process noise `Q`: position `q_pos`, heading `q_th_deg`, speed factor `q_s`, each × dt. The last term is range-offset handling, not covered. |
| 283 | Predicted covariance P = F·P·Fᵀ + Q; `p_prior` = predicted position. |
| 284 | Quality inputs 9–12. |
| 285–286 | Network inputs 1–8, clipped to ±3: (LSE − previous LSE)/300, (LSE − prediction)/500, (prediction − previous updated position)/300, (prediction − previous prediction)/500. Joined with inputs 9–12 into 12 float32 values. |
| 287 | γ = mean of the 4 network outputs. With `use_gamma` false, γ = 1 (plain Kalman gain). |
| 288 | Vector from each anchor to the predicted position; predicted slant range `ds`; innovation = measured − predicted range (the offset term in this expression is range-offset handling, not covered); `vm` keeps anchors with \|innovation\| < gate (1200 mm). |
| 289 | Update only if some anchor passed the gate and the LSE fix is valid. |
| 290 | Measurement Jacobian `H`: unit vector from anchor to position in the x and y columns (the last part of the line is range-offset handling, not covered); keep the gated rows. |
| 291 | Range noise `r_std²`. Huber weighting: for \|innovation\| > `huber`, the noise grows by \|innovation\|/`huber`. |
| 292 | Kalman gain K = P·Hᵀ(H·P·Hᵀ + R)⁻¹, **multiplied by γ**. Then state += K·innovation and P = (I − K·H)·P. |
| 293 | Wrap the heading; keep the speed factor between 0.1 and 3. |
| 294 | Clamp the position to the room bounds, if the site sets them. |
| 295 | Store prediction, updated position and LSE fix for the next frame's inputs. |
| 296 | Store the new state and covariance. |
| 297 | Return (x, y). |
| 298 | Blank. |

### 2.8 `_acquire_heading`: start-heading check (lines 299–319)

Lets the robot start with an unknown heading. It is active only when `heading_acquire_mm` > 0 in the site file.

| Line | Explanation |
|---|---|
| 299 | `_acquire_heading`: called every frame while the check is running. |
| 300–304 | Docstring. Dead-reckon the first metres from the assumed heading and record the LSE fixes. The rotation that best maps the dead-reckoned path onto the fixes is the heading error. If it is larger than `heading_acquire_min_deg`, correct heading and position. |
| 305 | Add the IMU heading change; distance this frame = s0·u·dt. |
| 306 | Move the dead-reckoned point; add to the distance. |
| 307 | If the fix is valid, store the dead-reckoned point and the fix. |
| 308 | Continue until the distance reaches `heading_acquire_mm`. |
| 309 | Check finished; turn the recorded lists into arrays. |
| 310 | Fewer than 10 points: no decision. |
| 311 | Centre both paths. |
| 312 | Best rotation angle between the paths (2-D Procrustes): atan2(Σ cross product, Σ dot product). |
| 313 | Measured heading = dead-reckoned heading + that rotation. |
| 314 | Store the angle; difference between measured and filter heading. |
| 315 | If the difference is below the threshold (default 45°), change nothing. |
| 316 | Rotation matrix for the angle. |
| 317 | Set the heading to the measured value. Move the position to the rotated end of the dead-reckoned path in the LSE frame. |
| 318 | Reset the uncertainty of x, y (150 mm) and heading (10°), and clear their correlations. |
| 319 | Blank. |

### 2.9 `_forward`: older constant-velocity filter (lines 320–352)

| Line | Explanation |
|---|---|
| 320 | `_forward`: one prediction and update for the [x, y, vx, vy] model. |
| 321 | Docstring: port of the older sensor-fusion step (no smoothing lag). |
| 322 | State size; time step clipped to 1–100 ms; wheel speed (≥ 0). |
| 323 | Constant-velocity transition: x += vx·dt, y += vy·dt. |
| 324 | Process noise for position and velocity × dt. The last term is range-offset handling, not covered. |
| 325 | Predicted state and covariance; `p_prior` = predicted position. |
| 326 | LSE fix. |
| 327 | No fix: use the prediction. |
| 328–329 | The 12 network inputs, built as in line 285. |
| 330 | γ = mean of the 4 network outputs. |
| 331 | Copies of the predicted state and covariance. |
| 332 | Update only if the frame is reliable and the LSE fix is valid. |
| 333 | Floor and slant distance from each anchor to the predicted position. |
| 334 | Jacobian: unit vectors in the x and y columns. The first part of the line (predicted range term) is range-offset handling, not covered. |
| 335 | Range-offset handling, not covered. |
| 336 | Innovation = measured − predicted range; keep anchors within 1200 mm. |
| 337 | Update only if some anchor is kept. |
| 338 | Kept rows; range noise `r_std²`; Huber mask. |
| 339 | Huber: noise × \|innovation\|/threshold for large innovations. |
| 340 | Kalman gain multiplied by γ. |
| 341 | State and covariance update. |
| 342 | Wheel speed < 5 mm/s: zero-velocity update. |
| 343 | Measurement picks the velocity states. |
| 344 | Update toward velocity 0 with noise 5 mm/s. |
| 345 | Otherwise: |
| 346 | filter speed √(vx² + vy²); |
| 347 | if it is above 10 mm/s: |
| 348 | the measurement is the speed along the current direction of travel; |
| 349 | update toward the wheel speed with noise 20 mm/s. |
| 350–351 | Clamp to the room bounds if set. |
| 352 | Store prediction, position, LSE fix, state and covariance. |

---

## 3. `pipeline/robot_server.py`

One program on the Pi. It owns the car serial port and the UWB tag port, runs the pipeline, and serves the live web page.

### 3.1 Header, constants and helpers (lines 1–56)

| Line | Explanation |
|---|---|
| 1 | Run with python3. |
| 2–4 | Docstring: one process that owns the car UART and the UWB tag, runs our pipeline and serves one browser page. |
| 5 | Blank. |
| 6–8 | Page layout: left drive control, centre map, right metrics; `/control` gives the same page. |
| 9 | Blank. |
| 10–11 | Safety: the car moves only while a button or key is held. The page repeats the command every 100 ms; the server sends STOP if no command arrives for 0.35 s. STOP is confirmed at start and exit. |
| 12 | Only one program may use each serial port. |
| 13 | Blank. |
| 14–15 | Usage examples. |
| 16 | Closes the docstring. |
| 17 | Standard-library imports. |
| 18 | HTTP server classes. |
| 19 | `Path`. |
| 20 | numpy. |
| 21 | Blank. |
| 22 | `HERE` = this folder; added to the import path. |
| 23 | Imports the pipeline, the LSE factory and the LSE accuracy grid. |
| 24 | Folder of the car driver (`serial_keyboard.py`); can be set with `DRIVER_DIR`. |
| 25 | Default UWB tag port (J-Link USB serial of the tag). |
| 26 | Default car port (CH340 USB serial). |
| 27 | Anchor IDs 1001–1004, in site order. |
| 28 | A frame must have all 4 ranges within 0.08 s; dead-man time 0.35 s; car command period 0.1 s; a run is "final" 3 s after the last drive command. |
| 29 | Maximum trail points kept (~16 min at 20 Hz). |
| 30–31 | Blank. |
| 32 | `site_lse_grid(site)`: LSE accuracy map for the contours. |
| 33 | Docstring. |
| 34 | Range noise σ from the site file (`lse_sigma_mm`). |
| 35 | LSE method and height in use. |
| 36 | No σ: no map; else compute it with the matching method. |
| 37–38 | Blank. |
| 39 | `port_users(dev)`: which other processes have this serial device open. |
| 40 | Docstring. |
| 41 | Real device path; own PID; result list. |
| 42 | Loop over all processes in `/proc`. |
| 43 | Skip self. |
| 44–45 | If any open file of that process is the device… |
| 46 | …record its PID and command line. |
| 47 | Ignore processes that cannot be read or have exited. |
| 48 | Return the list. |
| 49–50 | Blank. |
| 51 | `cross_track(p, route)`: distance from a point to the reference route. |
| 52 | Best distance so far = infinity. |
| 53 | Loop over the route segments. |
| 54 | Project the point onto the segment (clamped to its ends); keep the smallest distance. |
| 55 | Return it. |
| 56–57 | Blank. |

### 3.2 Class `Robot` (lines 58–155)

| Line | Explanation |
|---|---|
| 58 | Class `Robot`: shared state of the program. |
| 59 | Constructor; `a` = command-line arguments. |
| 60 | Read the site file; a lock for shared data; a stop event for the threads. |
| 61 | Reference route (scoring and display only, not used by the filter). |
| 62 | Start point and start heading from the arguments. |
| 63 | Sign that maps the car's theta to the map heading. |
| 64 | Commanded linear (m/s) and angular (rad/s) speed; time of the last command. |
| 65 | Time of the last non-zero drive command. |
| 66 | Metrics on/off (E key). |
| 67 | Default turn rate (replaced by the driver's value). |
| 68 | Car status fields. |
| 69 | Localisation status fields. |
| 70 | Running sums for the cross-track RMSE of the filter and of the LSE; build the pipeline. |
| 71 | `runs/` folder for logs. |
| 72 | Raw log file named by date and time, line-buffered (readable while running). |
| 73 | Column header of the raw log. |
| 74 | Blank. |
| 75 | `new_pipe()`: (re)start localisation. |
| 76 | Under the lock: |
| 77 | new `Pipeline` (site file, weights, start); LSE for display; reset sums. |
| 78 | Reset the displayed position and metrics; increase the run number; metrics on. |
| 79 | Empty trails (whole run, for page reloads). |
| 80 | Blank. |
| 81 | Section comment: one thread owns the car UART. |
| 82 | `car_loop()`. |
| 83–86 | Import the driver, connect at 1.5 Mbaud, confirm STOP, read the minimum turn rate. |
| 87–88 | On failure, record the error and end the thread. |
| 89 | Car connected; next send time. |
| 90–91 | Loop until stop. |
| 92 | Poll the car; current time. |
| 93 | Under the lock: |
| 94 | dead-man check: is the last command younger than 0.35 s? |
| 95 | if not, command (0, 0). |
| 96 | Store mode and fault. |
| 97 | Store wheel speeds, yaw, battery. |
| 98 | Store IMU speed and theta (used by the filter). |
| 99 | Store the command for the log. |
| 100 | Every 0.1 s send the velocity command; (0, 0) = STOP. |
| 101 | Sleep 10 ms. |
| 102–104 | On exit: confirm STOP, else send (0, 0). |
| 105 | Close the port; car not connected. |
| 106 | Blank. |
| 107 | Section comment: UWB + localisation. |
| 108 | `uwb_loop()`. |
| 109–111 | Open the tag port at 921600 baud; clear old input. |
| 112–113 | On failure, record the error and end the thread. |
| 114 | UWB ready; 4 empty range slots; last 50 frame times (for the rate). |
| 115 | Loop until stop. |
| 116 | Read one line from the tag. |
| 117–118 | On a read error, record it and stop the loop. |
| 119 | Keep only lines starting with `0x` (range lines). |
| 120 | Split by commas. |
| 121 | Skip lines with an unknown anchor ID. |
| 122 | Second field = range in mm. |
| 123 | Skip if it is not a number. |
| 124 | Store (range, time) in that anchor's slot. |
| 125 | Wait until all 4 slots are filled. |
| 126 | If the oldest range is more than 0.08 s old… |
| 127 | …drop old ranges and wait again. |
| 128 | The 4 ranges form one frame; clear the slots. |
| 129 | Under the lock: |
| 130 | wheel speed and theta from the car. |
| 131 | heading = start heading + sign·theta (rad); None without IMU. |
| 132 | **One pipeline step**, timed in ms. |
| 133 | Display LSE fix; cross-track distance of the estimate; frame time. |
| 134 | Heading for display: the filter's, else the IMU's. |
| 135 | If metrics are on: |
| 136 | add to the filter's cross-track sum; |
| 137 | add to the LSE's sum if the fix is valid; |
| 138 | update the current cross-track and both RMSE values. |
| 139 | Add the estimate to the trail. |
| 140 | Add the LSE fix to its trail. |
| 141–142 | Update position, heading, frame count, step time, LSE fix and UWB rate. |
| 143 | Copy the car status. |
| 144 | Helpers for missing values in the log. |
| 145–148 | Write one log row: time, ranges, speed, theta, estimate, heading, LSE, car status, command, filter heading. |
| 149 | Close the port at the end. |
| 150 | Blank. |
| 151 | `snapshot()`: state sent to the page. |
| 152 | Under the lock: |
| 153 | `final` = no drive command for 3 s. |
| 154 | Return car status, localisation status and the time. |
| 155–156 | Blank. |

### 3.3 Web page (lines 157–262)

These lines are one HTML/CSS/JavaScript text that the server sends to the browser.

| Line | Explanation |
|---|---|
| 157–158 | HTML head: character set, phone viewport, title placeholder. |
| 159 | Colour tokens (light theme). |
| 160 | Dark-theme colours. |
| 161 | Base page style. |
| 162–163 | Header style; status dot. |
| 164 | Card, label and value styles. |
| 165 | End of the head. |
| 166 | Blank. |
| 167 | `VIEW` = head with title "AMR Live" + body. |
| 168 | Header: status dot, title, car status. |
| 169–170 | Three-column layout: controls, map, metrics. |
| 171 | One column on narrow screens. |
| 172 | Drive pad: 3×3 grid, no text selection or touch scrolling. |
| 173–174 | Button and slider styles. |
| 175 | End of the style. |
| 176 | Controls column. |
| 177–180 | Drive pad: Forward, Left, STOP, Right, Back. |
| 181 | Help text: hold to drive; Space = STOP; E = stop/resume metrics. |
| 182 | Speed slider 0.10–0.50 m/s (default 0.12). |
| 183 | Turn slider 0.20–3.00 rad/s (default 1.00). |
| 184 | Current command text. |
| 185–187 | Car mode, wheel speeds, yaw, fault. |
| 188 | Reset button (restarts localisation). |
| 189 | Note: the filter starts at the first LSE fix; heading = site start heading. |
| 190 | Map canvas. |
| 191 | Metrics column. |
| 192 | Position. |
| 193 | Cross-track now / RMSE. |
| 194–195 | Run RMSE of the LSE and of the pipeline; "running", "final" or "stopped". |
| 196 | UWB rate and processing time. |
| 197 | Speed and heading. |
| 198 | Battery. |
| 199–201 | Legend: green = estimate, orange = LSE fixes, grey = route, squares = anchors; optional LSE-accuracy contours; Clear-trail button. |
| 202 | Start of the script. |
| 203 | Page state: site, trails, control on, run number, frames seen. |
| 204 | `loadHist()`: fetch the whole current run's trails from `/trail` (keeps the trails after a page reload). Canvas and `$` helper. |
| 205 | Last received state. |
| 206 | Fetch `/site` (anchors, route, start, map grid); hide the controls if `control` is false; set the title; compute the anchor box; draw. |
| 207 | Clear-trail button; contour checkbox redraws. |
| 208 | `css()`: read a colour token. |
| 209 | `contours(G, P)`: draw the LSE-accuracy contour lines. Helpers for grid value and coordinates. |
| 210 | Value range inside the anchor box. |
| 211 | Contour step (5–200 mm) so at most ~8 levels; list of levels. |
| 212 | Line width and font. |
| 213 | For each level: start a path. |
| 214 | For each grid cell: corner values and corners. |
| 215 | Find where the level crosses each cell edge (linear interpolation). |
| 216 | Draw a line between crossing pairs. |
| 217 | Pick one label position inside the room. |
| 218 | Stroke the lines; write the level label. |
| 219 | `draw(s)`: scale the canvas to the screen. |
| 220 | Anchor and route points. |
| 221 | Map extent with a 700 mm margin; scale factor. |
| 222 | Centre the map; `P` = map mm → screen pixels (y up); clear. |
| 223 | Grid style. |
| 224 | Vertical grid lines every metre, with labels. |
| 225 | Horizontal grid lines every metre, with labels. |
| 226 | Contours if enabled. |
| 227 | Reference route (grey). |
| 228 | Anchors as squares with names A1001–A1004. |
| 229 | Start point as a circle. |
| 230 | LSE fixes (orange dots). |
| 231 | Estimate trail (green line). |
| 232 | Current position (green dot). |
| 233 | Heading arrow. |
| 234 | Comment: drive control. |
| 235 | Held keys; sliders; repeat timer. |
| 236 | `post()`: send JSON with POST. |
| 237 | `command()`: linear = (forward − back)·speed; angular = (left − right)·turn rate. |
| 238 | `update()`: highlight held buttons; current command. |
| 239 | Show the command text. |
| 240 | If moving: send `/cmd` now and every 100 ms; else send `/stop`. |
| 241 | `press`, `release`, `stopAll`. |
| 242–243 | Pointer events: press on down; release on up, cancel or capture loss. |
| 244 | STOP button. |
| 245–246 | Slider changes update the labels and the command. |
| 247 | Arrow keys → directions. |
| 248 | Key down: E toggles metrics; Space stops; arrows drive. |
| 249 | Key up releases; losing focus or hiding the tab stops the car. |
| 250 | Reset button: POST `/reset`; clear trails. |
| 251 | Comment: live updates. |
| 252 | Car mode names; open the `/events` stream. |
| 253 | On each update: if the run changed or frames were missed, reload the trails; status dot colour. |
| 254 | Add the position and LSE fix to the trails (max 20,000 points). |
| 255 | Position text, or "waiting for UWB" / "UWB not available". |
| 256 | Cross-track values, run RMSE, run state, UWB rate and step time. |
| 257 | Speed and heading. |
| 258 | Battery. |
| 259 | Car connected or not. |
| 260 | Car mode and wheel speeds. |
| 261 | Yaw and fault; redraw the map. |
| 262 | End of script and page. |
| 263–264 | Blank. |

### 3.4 HTTP handler and `main` (lines 265–337)

| Line | Explanation |
|---|---|
| 265 | `make_handler(robot)`: builds the request handler class. |
| 266 | Handler class. |
| 267 | Turn off per-request logging. |
| 268–270 | `_send()`: send a response with status, type and length. |
| 271 | GET requests: |
| 272 | `/` or `/view` → the page. |
| 273 | `/control` → the same page (old link). |
| 274–276 | `/site` → anchors, route, start, default speed and turn, LSE map. |
| 277–279 | `/trail` → the whole current run's trails. |
| 280–281 | `/events` → server-sent event stream. |
| 282–284 | Send the snapshot every 0.1 s until stop. |
| 285 | The browser closed the stream: end quietly. |
| 286 | Return. |
| 287 | Any other path → 404. |
| 288 | POST requests. |
| 289 | Read the JSON body. |
| 290 | `/cmd` with linear and angular speed: |
| 291–292 | parse the numbers; 400 if invalid; |
| 293–294 | reject non-finite values, \|linear\| > 0.5 m/s or \|angular\| > 3 rad/s; |
| 295–296 | store the command and its time (feeds the dead-man check); |
| 297 | remember the time of a non-zero command; |
| 298 | reply OK. |
| 299–301 | `/stop` → command (0, 0). |
| 302 | `/reset` → restart localisation. |
| 303–305 | `/metrics` → metrics on or off. |
| 306 | Any other path → 404. |
| 307 | Return the handler class. |
| 308–309 | Blank. |
| 310 | `main()`. |
| 311 | Default site file `site_robot.json`; read its start block. |
| 312 | Argument parser. |
| 313 | `--site`, `--port` (default 8080). |
| 314 | `--start` (default site start, else 800,400); `--heading` (default site heading). |
| 315 | `--speed`, `--uwb-port`, `--car-port`. |
| 316 | `--no-car`: view only. |
| 317 | Parse arguments. |
| 318–319 | Find other programs using the UWB or car port. |
| 320–322 | If any port is busy, exit with the list of those programs. |
| 323 | Create the robot state. |
| 324 | Threads: UWB loop, plus the car loop unless `--no-car`. |
| 325 | Start them. |
| 326 | HTTP server on all interfaces. |
| 327 | Print the page address. |
| 328–329 | Serve until Ctrl+C. |
| 330–331 | On exit: signal the threads to stop; close the server. |
| 332 | Wait up to 3 s for each thread (the car loop sends STOP). |
| 333 | Close the log. |
| 334–335 | Blank. |
| 336–337 | Run `main()` when started as a script. |

---

## 4. `pipeline/run_device.py`

| Line | Explanation |
|---|---|
| 1 | Run with python3. |
| 2–3 | Docstring: run the pipeline on the Pi; needs numpy (pyserial only for `--serial`). |
| 4 | Blank. |
| 5–7 | Input: one line per frame `timestamp,d0,d1,d2,d3,v_mm_s[,heading_deg]`. |
| 8 | Output: `timestamp,x_mm,y_mm,proc_ms` on stdout, plus optional UDP messages. |
| 9 | Blank. |
| 10–13 | Usage examples: stdin, serial, file replay at recorded speed, UDP output. |
| 14 | Blank. |
| 15–16 | One stream runs on one core; for more streams, run one process each. |
| 17 | Closes the docstring. |
| 18–19 | Limit numpy to 1 thread (the matrices are tiny; threads only add cost). |
| 20 | Standard imports. |
| 21 | `datetime` (ISO time stamps). |
| 22 | `Path`. |
| 23 | Import the pipeline. |
| 24 | Blank. |
| 25 | `HERE` = this folder. |
| 26–27 | Blank. |
| 28 | `parse(line)`: one input line → (t, ranges, speed, heading). |
| 29 | Split by commas. |
| 30 | Skip headers and junk (fewer than 6 fields or a non-number range). |
| 31 | Time as seconds… |
| 32 | …or as an ISO date-time. |
| 33 | Heading in degrees → rad, if present. |
| 34 | Return the values. |
| 35–36 | Blank. |
| 37 | `lines(a)`: input source. |
| 38–43 | Serial port: open it and yield each line. |
| 44–45 | File: open it. |
| 46 | First time stamp; wall-clock start. |
| 47 | For each line: |
| 48 | with `--realtime`, parse it; |
| 49 | remember the first time; |
| 50 | how long to wait to keep the recorded rate; |
| 51 | sleep if needed; |
| 52 | yield the line. |
| 53–54 | Else read stdin. |
| 55–56 | Blank. |
| 57 | `main()`. |
| 58 | Argument parser. |
| 59 | `--site` (required), `--weights` (default `kalmannet_c.npz`). |
| 60 | `--serial`, `--baud`. |
| 61 | `--file`, `--realtime`. |
| 62 | `--udp host:port`. |
| 63 | Parse. |
| 64 | Site path as given, else in this folder. |
| 65 | Load the pipeline; use the heading only if the site needs it. |
| 66 | No UDP by default. |
| 67–68 | UDP socket and address. |
| 69 | Write the CSV header. |
| 70 | For each line: |
| 71–72 | parse it; skip junk; |
| 73 | unpack; start the timer; |
| 74 | **one pipeline step**; |
| 75 | step time in ms; |
| 76 | write the CSV line; |
| 77 | send a UDP JSON message if set. |
| 78–79 | Blank. |
| 80–81 | Run `main()` when started as a script. |

---

## 5. Training

### 5.1 `training/train_knetc_multitraj.py`

Every line is explained in `FUSIONNET_TRAINING_REPORT.md`, section 5. The fusionnet copy differs from the original in
three path lines only; the line numbers are unchanged:

| Line | fusionnet copy |
|---|---|
| ROOT | `ROOT` = the fusionnet folder (two levels above the script). |
| voted range files | Read from `datasets/train/data315_<run>_mcc_voted.csv`. |
| output | Saved to `models/trained_kalmannet_c_adaptive.pth`. |

The files `data315_rect_mcc_voted.csv` and `data315_square_mcc_voted.csv` were added to `datasets/train/`, so all three training runs are present.

### 5.2 `training/export_weights.py`

| Line | Explanation |
|---|---|
| 1–6 | Docstring: export the trained network to numpy for the Pi; reads the `.pth`, writes `models/kalmannet_c.npz` and `pipeline/kalmannet_c.npz`. |
| 7 | `Path`. |
| 8 | numpy and torch. |
| 9 | `ROOT` = the fusionnet folder. |
| 10 | Load the trained weights (state dict) on the CPU. |
| 11 | Convert each tensor to a float32 numpy array, keeping its PyTorch name (`fc_in.0.weight`, `gru.weight_ih_l0`, …). `GainNet` reads these names. |
| 12–13 | Write the same `.npz` to both places and print each path. |

---

## 6. Evaluation

### 6.1 `evaluation/export_inputs12.py`

| Line | Explanation |
|---|---|
| 1 | Run with python3. |
| 2 | Docstring: export the 12 network inputs and γ for every frame of a robot_server run. |
| 3 | Blank. |
| 4–5 | The run's logged ranges, wheel speed and IMU heading are replayed through the deployed pipeline, exactly as robot_server feeds it. |
| 6–7 | Where the inputs are built: `_unicycle_step` (the `f = np.concatenate` line) and `side_features`. |
| 8 | Blank. |
| 9–10 | Usage. |
| 11 | Blank. |
| 12–14 | Output columns. |
| 15–22 | Definition of each input (same as section 2.7, lines 284–286). |
| 23 | Frames before the robot first moves have no network step in older versions; their input columns are then NaN. |
| 24 | Closes the docstring. |
| 25 | Imports. |
| 26 | `Path`. |
| 27 | numpy, pandas. |
| 28 | Blank. |
| 29 | `ROOT` = fusionnet folder; add `pipeline/` to the import path. |
| 30 | Import the pipeline module. |
| 31 | Blank. |
| 32–33 | Names of the 12 input columns. |
| 34–35 | Blank. |
| 36 | `export_inputs12(run_file, site_file, weights_file)`. |
| 37 | Docstring. |
| 38 | Read the site file and its start block. |
| 39 | Start heading and theta sign, as in robot_server. |
| 40 | Read the log; keep rows with 4 valid ranges. |
| 41 | Build the pipeline with the site start point. |
| 42 | `cap` = captured values; keep the original `net.step`. |
| 43 | `hook(f)`: wrapper around the network step… |
| 44 | …calls it, saves the input `f` and γ (mean of the 4 outputs), returns the output unchanged. |
| 45 | Install the wrapper. |
| 46 | Result rows. |
| 47 | For each logged frame: |
| 48 | clear the capture; |
| 49 | heading = start heading + sign·theta, as robot_server; |
| 50 | wheel speed (0 if missing); |
| 51 | one pipeline step; |
| 52 | store time, speed, 12 inputs, γ and the replayed position. |
| 53 | Make a table. |
| 54 | Add time since the start. |
| 55–56 | Check: largest distance between the replayed and the logged estimate. |
| 57 | Return the table. |
| 58–59 | Blank. |
| 60 | Script entry. |
| 61 | Argument parser. |
| 62 | Run file, `--site` (default `pipeline/site_robot.json`), `--out`. |
| 63 | Parse. |
| 64 | Run the export. |
| 65 | Output path (default `results/inputs12/inputs12_<run>.txt`). |
| 66 | Write tab-separated text, 4 decimals, `nan` for missing. |
| 67–68 | Print frame count, frames with a network step, the replay check and the path. |

### 6.2 `evaluation/multi_load.py`

| Line | Explanation |
|---|---|
| 1–2 | Docstring: load a robot_server log as (messages, frames). Each frame becomes 4 anchor messages, spread over the frame interval and ending at the frame time. |
| 3 | numpy, pandas. |
| 4 | Anchor IDs. |
| 5 | `load_server(path)`. |
| 6 | Read the log; keep rows with valid time, ranges, speed and theta. |
| 7 | Frame times; frame intervals (first one = median); empty lists. |
| 8 | For each frame: |
| 9 | its 4 ranges; |
| 10 | 4 messages at times spread over the interval (at most 0.1 s), with range, speed and theta; |
| 11 | one frame entry: index of its last message, time, ranges, speed, theta. |
| 12 | Return messages and frames. |

### 6.3 `evaluation/run_compare.py`

| Line | Explanation |
|---|---|
| 1 | Run with python3. |
| 2–3 | Docstring: compare the LSE, KF and UKF baselines with our pipeline, replayed causally on the same runs. |
| 4–5 | All methods get the logged messages in order and are scored at the same frame instants. Error = cross-track distance to the route. |
| 6–7 | For KF/UKF the odometry convention (theta sign, speed scale) is chosen per scenario from 4 options on the first two runs, which favours the baselines. |
| 8 | Blank. |
| 9 | Usage. |
| 10 | Imports. |
| 11 | Process pool. |
| 12 | numpy. |
| 13 | `ROOT` = `pipeline/`; add it to the import path. |
| 14 | Import our pipeline. |
| 15 | Baseline code folder and output folder from the command line. |
| 16 | Import the baseline tracker. |
| 17 | Anchor IDs; 0.08 s frame window. |
| 18 | Helper: path of a logged run file. |
| 19 | Test scenarios: |
| 20–22 | room A, line of sight: site file, title, 10 runs; |
| 23–25 | room B, line of sight: 13 runs; |
| 26–27 | room A with a disturbed anchor: 4 runs. |
| 28 | End of scenarios. |
| 29 | Blank. |
| 30 | `load(path)`: read a CSV log of anchor messages. |
| 31 | Read all rows. |
| 32 | Message list. |
| 33–35 | Each row → (time, anchor, range, speed, heading); skip bad rows. |
| 36 | Frames and slots. |
| 37 | For each message: |
| 38 | skip unknown anchors; |
| 39 | store it in its slot; |
| 40 | when all 4 slots are filled: |
| 41 | if all are within 0.08 s, record a frame (index of the completing message, time, ranges, speed, heading); |
| 42 | clear the slots. |
| 43 | Return messages and frames. |
| 44 | Blank. |
| 45 | `route_err(P, Rt)`: cross-track distance of every point to the route. |
| 46 | Points; best distance = infinity. |
| 47 | For each route segment: |
| 48 | project, clamp to the segment, keep the smallest distance. |
| 49 | Return it. |
| 50 | Blank. |
| 51 | `run_team(algo, msg, frames, site, ts, vs)`: replay a baseline. |
| 52 | Anchor positions by ID. |
| 53 | Create the baseline tracker (height 1200 mm, theta sign, speed scale). |
| 54 | Map from message index to frame; output array; step times. |
| 55 | For each message: |
| 56 | skip unknown anchors; |
| 57 | process it, timed; |
| 58 | at frame-completing messages, store the position if valid. |
| 59 | Return positions and step times. |
| 60 | Blank. |
| 61 | `run_ours(frames, site)`: replay our pipeline. |
| 62 | Build it with the weights; output and timing arrays. |
| 63 | For each frame: |
| 64 | one step (heading in rad), timed. |
| 65 | Return positions and times. |
| 66 | Blank. |
| 67 | `lag(P, L)`: delay of a track against the LSE track, in frames. |
| 68 | Frames where both are valid, away from the ends. |
| 69 | Too few frames: 0. |
| 70 | The shift between −40 and +40 frames with the smallest mean distance. |
| 71 | Blank. |
| 72 | `one(job)`: one run with one method (for the pool). |
| 73 | Unpack the job. |
| 74 | Read the site; load the run. |
| 75 | Our pipeline… |
| 76 | …or a baseline. |
| 77 | Return the job, positions, times and frame times. |
| 78 | Blank. |
| 79 | Script entry. |
| 80 | Output folder; 4 worker processes; conventions. |
| 81 | For each scenario: |
| 82 | jobs for the first two runs × KF/UKF × 2 signs × 2 scales; |
| 83 | scores; |
| 84 | for each result: |
| 85 | route and cross-track error; |
| 86 | store its RMSE. |
| 87 | For KF and UKF: |
| 88 | pick the convention with the lowest mean RMSE; |
| 89 | print it. |
| 90 | Results; job list. |
| 91–95 | For every run of every scenario: jobs for LSE, KF, UKF (chosen convention) and our pipeline. |
| 96 | Store. |
| 97 | Run all jobs: |
| 98 | find the scenario and run name; |
| 99 | store the result. |
| 100 | Method names for the output. |
| 101 | Arrays and summary. |
| 102 | For each scenario: |
| 103 | route; summary header. |
| 104 | Error lists per method. |
| 105 | For each run: |
| 106 | LSE track (used for the lag). |
| 107 | For each method: |
| 108 | cross-track errors of valid frames; |
| 109–110 | RMSE, mean, sd, median, 95th percentile, max, lag, step time, frame count, valid share; |
| 111 | keep the tracks and times. |
| 112 | Store the run's metrics. |
| 113 | Print RMSE / lag per method. |
| 114 | Pooled over runs, per method: |
| 115 | all errors; |
| 116 | per-run RMSE values; |
| 117–120 | pooled RMSE, mean, sd, percentiles, max, mean and sd of run RMSE, mean lag, step times. |
| 121 | Save tracks (`trajectories.npz`) and metrics (`summary.json`). |
| 122 | Print pooled RMSE per scenario. |

### 6.4 `evaluation/multi_run.py`

| Line | Explanation |
|---|---|
| 1 | Run with python3. |
| 2–3 | Docstring: Chapter V analysis on three room-0 runs: pooled and per-run metrics, ablation, γ statistics, figures. |
| 4–5 | Baselines fed as four anchor messages per frame; KF/UKF convention picked by lowest mean RMSE; ours = `uwb_pipeline.py` with `site_thesis_room0.json`. |
| 6 | Imports. |
| 7 | numpy. |
| 8 | matplotlib without a display. |
| 9 | Paths; add `pipeline/` and this folder to the import path. |
| 10 | Set the command line that `run_compare` reads at import. |
| 11 | Import `run_compare`. |
| 12 | Log loader. |
| 13 | Our pipeline. |
| 14 | The three runs. |
| 15 | Site file; route; anchors. |
| 16 | Figure and metric folders; network weights. |
| 17 | Method names. |
| 18 | Load the three runs. |
| 19 | `err` = cross-track errors of valid points; `rmse` = their RMSE. |
| 20 | Comment: KF/UKF convention. |
| 21 | LSE has a fixed convention. |
| 22 | For KF and UKF: |
| 23 | mean RMSE over the runs for each sign and scale; |
| 24 | keep the best; print the scores. |
| 25 | `ours(r, mod_uni, fixed_start, hook)`: replay our pipeline on run `r`. |
| 26 | Copy of the site settings. |
| 27 | Optional change of the odometry settings (ablation). |
| 28 | Build the pipeline; frames; output. |
| 29 | Optional wrapper around the network step (to record γ). |
| 30 | For each frame: |
| 31–32 | with `fixed_start`, the first frame puts the position on the site start point; |
| 33 | otherwise one normal step. |
| 34 | Return the track and the pipeline. |
| 35 | Tracks, step times, frame times. |
| 36 | For each run: |
| 37 | frame times; |
| 38 | LSE, KF, UKF tracks; |
| 39 | our track. |
| 40–41 | `stats(e)`: RMSE, mean, median, 95th percentile, max, sd, share of errors < 50/100/200 mm. |
| 42 | Per-run metrics and lag for each method. |
| 43 | All errors per method. |
| 44 | Pooled metrics, mean lag, per-run RMSE. |
| 45–46 | Step time: mean, 99th percentile, max, number of steps. |
| 47 | `legs_of(P)`: error per route side. |
| 48 | Valid points; best distance, segment, side sign; route centre. |
| 49 | For each segment: |
| 50 | projection and distance; |
| 51 | normal vector pointing to the route centre; |
| 52 | keep the nearest segment and the signed offset (positive = inside). |
| 53 | Return them. |
| 54 | Per-leg results. |
| 55 | For each method: |
| 56 | errors, segments and signs of all runs; |
| 57 | RMSE and median offset per leg. |
| 58 | Comment: ablation. |
| 59 | `pool(fn)`: pooled metrics and mean lag of a replay function. |
| 60 | Full pipeline. |
| 61 | Without the gain network (γ = 1). |
| 62 | With the start fixed on the start point. |
| 63 | Comment: γ and speed factor. |
| 64 | Results. |
| 65 | For each run: |
| 66 | replay with a hook that records γ; final speed factor. |
| 67 | γ statistics over all runs: mean, min, max, 5th and 95th percentile. |
| 68 | Run information. |
| 69 | For each run: |
| 70 | times, frames, wheel speeds; first frame with motion; |
| 71–72 | frame and message counts, duration, time standing still, frame rate, encoder distance, path length. |
| 73 | Collect all results. |
| 74 | Save `multi_run.json`. |
| 75–81 | Print a rounded summary. |
| 82 | Comment: figures. |
| 83 | Plot style (serif font, grid). |
| 84 | Colour per method. |
| 85 | Run labels (Vietnamese); laps per run. |
| 86 | Figure with 3 panels. |
| 87 | For each run: |
| 88 | reference route (thick grey); |
| 89 | LSE and FusionNet tracks in m; |
| 90 | LSE dots and FusionNet line; |
| 91 | anchors; |
| 92 | anchor labels; |
| 93 | axis limits, equal scale, x label. |
| 94 | y label; common legend. |
| 95 | Save `trajectory.pdf`. |
| 96 | Error CDF figure. |
| 97 | Sorted errors per method against cumulative %. |
| 98 | Labels; save `cdf.pdf`. |
| 99 | Box plot of errors per method. |
| 100 | Box colours. |
| 101 | Label; save `boxplot.pdf`. |
| 102 | Error-over-time figure for run 1 (2 panels). |
| 103 | For LSE and FusionNet: |
| 104 | cross-track error against time. |
| 105 | Label and legend. |
| 106 | γ against time, with a line at γ = 1. |
| 107 | Save `error_time.pdf`. |
| 108 | Print "figures written". |
