#!/usr/bin/env python3
"""
train_knetc_multitraj.py
========================
Trains KalmanNet-C on multi-trajectory UWB data (Rectangle, Square, Straight)
to learn dynamic, trajectory-adaptive Kalman gain modulation:
  - Higher gain (gamma > 1.0, up to 1.5) during maneuvers / corners / direction changes
  - Smooth nominal gain (gamma ~ 0.85 - 1.0) along steady straightaways
  - Reduced gain (gamma < 0.7) during low-confidence / high residual RMS / multipath
"""

# import path, files, maths, timing
import sys, os, math, time
# file paths
from pathlib import Path
# numpy maths; pandas reads the training CSVs
import numpy as np, pandas as pd
# PyTorch: tensors, automatic gradients, network layers
import torch, torch.nn as nn
# k-d tree for fast nearest-point search on the reference path
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent   # the fusionnet/ folder

# room-315 anchor x/y positions [mm], anchor order of the data
anchors = np.array([[0., 0.], [0., 5909.], [10236., 5909.], [10236., 0.]], dtype=np.float32)
# anchor height above the tag [mm]
h_anchor = 1200.0

# turn a corner list into points every `spacing` mm along the path
def build_dense_path(path, spacing=1.0):
    # segment vectors between corners
    segs = np.diff(path, axis=0)
    # segment lengths
    seg_lens = np.linalg.norm(segs, axis=1)
    # total path length
    tot_len = np.sum(seg_lens)
    # number of output points
    n_pts = int(tot_len / spacing)
    # distance along the path at each corner (starts at 0)
    cum = np.insert(np.cumsum(seg_lens), 0, 0)
    # evenly spaced distances along the path
    query = np.linspace(0, tot_len, n_pts)
    # output array
    gt = np.zeros((n_pts, 2))
    # each distance
    for i, q in enumerate(query):
        # which segment contains it
        idx = np.clip(np.searchsorted(cum, q, 'right') - 1, 0, len(segs) - 1)
        # fraction along that segment (1e-9 avoids divide by zero)
        frac = (q - cum[idx]) / (seg_lens[idx] + 1e-9)
        # point = segment start + fraction * segment
        gt[i] = path[idx] + frac * segs[idx]
    # return the dense path
    return gt

# linear LSE fix from 4 slant ranges (same maths as pipeline solve_lse)
def solve_lse(d):
    # return NaN on any failure
    try:
        # slant -> floor range (Pythagoras, never negative)
        dg = np.array([math.sqrt(max(0.0, si**2 - h_anchor**2)) for si in d])
        # reference anchor
        a0 = anchors[0]
        # rows: difference of anchor i and anchor 0 circle equations
        M = np.array([[2.0*(anchors[i,0]-a0[0]), 2.0*(anchors[i,1]-a0[1])] for i in range(1, 4)])
        # right-hand side of the same subtraction
        b = np.array([(dg[0]**2 - dg[i]**2) - (a0[0]**2 - anchors[i,0]**2) - (a0[1]**2 - anchors[i,1]**2) for i in range(1, 4)])
        # least-squares solve
        pos, *_ = np.linalg.lstsq(M, b, rcond=None)
        # return (x, y)
        return pos
    # any failure
    except Exception:
        # no fix
        return np.array([np.nan, np.nan])

# the 4 quality inputs (network inputs 9-12) for one frame; same as pipeline side_features, which explains
# each one: 9 fix valid, 10 range residual RMS / 500, 11 share of anchors agreeing with the fix, 12 anchor
# geometry condition / 10 (constant 0.22 for these room-315 anchors)
def compute_side_feature_single(d, p):
    # no fix
    if np.isnan(p[0]):
        # invalid, residual 2.0, score 0, condition 1.0
        return np.array([0.0, 2.0, 0.0, 1.0], dtype=np.float32)
    # ranges predicted from the fix
    d_pred = np.array([math.sqrt((p[0]-anchors[i,0])**2 + (p[1]-anchors[i,1])**2 + h_anchor**2) for i in range(4)])
    # residuals
    res = d - d_pred
    # residual RMS
    res_rms = math.sqrt(np.mean(res**2))
    # agreement score (about 1 per agreeing anchor, exponent capped at 30)
    score_mcc = sum(math.exp(-min(r**2 / (2.0 * 500.0**2), 30.0)) for r in res)
    # reference anchor
    a0 = anchors[0]
    # linear system matrix of the LSE
    M = np.array([[2.0*(anchors[i,0]-a0[0]), 2.0*(anchors[i,1]-a0[1])] for i in range(1, 4)])
    # its condition number, capped at 10
    cond = min(np.linalg.cond(M), 10.0)
    # [valid, RMS/500, score/4, condition/10]
    return np.array([1.0, res_rms / 500.0, score_mcc / 4.0, cond / 10.0], dtype=np.float32)

# the gain network
class KalmanNetC(nn.Module):
    # 12 inputs, 80 hidden units
    def __init__(self, in_features=12, hidden_dim=80):
        # PyTorch module setup
        super().__init__()
        # input layer:
        self.fc_in = nn.Sequential(
            # 12 -> 80 linear map
            nn.Linear(in_features, hidden_dim),
            # ReLU
            nn.ReLU()
        )
        # 2-layer GRU with 80 units (input shape: batch, time, features)
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=2, batch_first=True)
        # output layer 80 -> 4
        # 4 outputs, but only their mean is used (here and on the robot) and the loss scores only the mean, so the outputs
        # are not per-anchor gains. Replay on rect + square: outputs correlate 0.56-0.97 with each other, and no output
        # follows its own anchor's range residual; only output 2 drops when the fix is poor (thesis Ch6 'Hạn chế').
        self.fc_out = nn.Linear(hidden_dim, 4)
        # small random start weights for the output layer (scale 0.2)
        nn.init.xavier_uniform_(self.fc_out.weight, gain=0.2)
        # output layer offsets start at 0, so gamma starts at 0.95
        nn.init.constant_(self.fc_out.bias, 0.0)

    # one time step; h_gru = GRU memory
    def step(self, f_in, h_gru=None):
        # input layer
        z = self.fc_in(f_in)
        # GRU step; new memory
        out, h_gru = self.gru(z, h_gru)
        # 4 raw outputs
        raw_gamma = self.fc_out(out.squeeze(1))
        # Maps raw output to adaptive gain range [0.35, 1.55] with center at 0.95
        # raw_gamma = 4 raw scores (no unit): + = trust UWB more, - = less; 0 -> gamma 0.95. Squeezed to 0.35..1.55.
        gamma = 0.35 + 1.2 * torch.sigmoid(raw_gamma)
        # first (only) batch item; new memory
        return gamma[0], h_gru

# load one training run
def load_data(run_key):
    # reference path corners [mm] per run
    paths = {
        # rectangle loop
        'rect': np.array([[301., 789.], [8595., 789.], [8595., 4398.], [301., 4398.], [301., 789.]]),
        # straight line
        'straight': np.array([[301., 789.], [6163., 789.]]),
        # square loop
        'square': np.array([[6163., 789.], [8563., 789.], [8563., 4407.], [6163., 4407.], [6163., 789.]])
    }
    # voted range file of this run
    # Training detail (docs/FUSIONNET_QA_NOTES.md section 6, not in the thesis): these CSVs are already cleaned by MCC triplet voting
    # (mcc_voting_preprocessor.py, process_data315): raw per-anchor messages paired by count into frames, 5 candidate fixes
    # scored by correntropy, ranges more than 250 mm too long pulled back, is_reliable = 0 where no candidate survives.
    # The robot gets raw ranges with no voting; this mismatch is a limitation in thesis Ch6 ('Hạn chế').
    voted_f = ROOT / 'datasets' / 'train' / f'data315_{run_key}_mcc_voted.csv'
    # read it
    df_v = pd.read_csv(voted_f)
    # frame count
    n = len(df_v)
    # 4 ranges per frame
    d_clean = df_v[['d0', 'd1', 'd2', 'd3']].values.astype(float)
    # voter reliability flag (all true if the column is missing)
    is_rel = df_v['is_reliable'].values.astype(bool) if 'is_reliable' in df_v.columns else np.ones(n, dtype=bool)

    # reference path every 1 mm
    dense_path = build_dense_path(paths[run_key])
    # search tree on it
    tree = cKDTree(dense_path)
    
    # LSE fix of every frame
    # Training detail (docs/FUSIONNET_QA_NOTES.md section 6, not in the thesis): training uses this linear LSE (thesis 3.4, anchor 1 as reference). The robot uses the team LSE
    # with Gauss-Newton refinement, so inputs 1-4 and 10-11 differ slightly between training and robot (thesis Ch6).
    pos_clean = np.array([solve_lse(d) for d in d_clean])
    # every frame after the first
    for i in range(1, n):
        # no fix
        if np.isnan(pos_clean[i, 0]):
            # repeat the previous fix
            pos_clean[i] = pos_clean[i-1]
    # 4 quality inputs of every frame
    side_feats = np.array([compute_side_feature_single(d_clean[i], pos_clean[i]) for i in range(n)], dtype=np.float32)
    # position label = nearest reference-path point to the LSE fix
    # Training detail (docs/FUSIONNET_QA_NOTES.md section 6, not in the thesis): label p*_k = nearest point on the reference route to this frame's LSE fix.
    # Used only as a training label; the robot filter never uses the route.
    gt_targets = np.array([dense_path[tree.query(pos_clean[i])[1]] for i in range(n)], dtype=np.float32)

    # return everything as a dict:
    return {
        # name, ranges, reliability,
        'name': run_key, 'd_clean': d_clean, 'is_rel': is_rel,
        # fixes, quality inputs,
        'pos_clean': pos_clean, 'side_feats': side_feats,
        # labels, start point (first corner), frame count
        'gt_targets': gt_targets, 'p0': paths[run_key][0], 'N': n
    }

# training entry
def main():
    # fixed seeds so a re-run gives the same weights
    torch.manual_seed(42)
    np.random.seed(42)

    print("Loading datasets for adaptive KalmanNet-C multi-trajectory training...")
    # load the three runs
    ds_rect = load_data('rect')
    ds_straight = load_data('straight')
    ds_square = load_data('square')
    # training order: rect, square, straight
    datasets = [ds_rect, ds_square, ds_straight]

    # print each run's size and start
    for d in datasets:
        print(f"  - {d['name']}: {d['N']} steps, p0={d['p0']}")

    # new network
    model = KalmanNetC(in_features=12, hidden_dim=80)
    # Adam optimiser, learning rate 1.5e-3, small weight decay 1e-5
    # Training detail (docs/FUSIONNET_QA_NOTES.md section 6, not in the thesis): Adam, learning rate 1.5e-3, weight decay 1e-5, 20 epochs, one parameter update per 100-frame chunk.
    optimizer = torch.optim.Adam(model.parameters(), lr=1.5e-3, weight_decay=1e-5)

    # 20 passes over all runs
    epochs = 20
    # process noise: position 1 mm, velocity 18 mm/s (per sqrt(s))
    q_pos, q_vel = 1.0**2, 18.0**2
    # range noise 300 mm per anchor
    R = np.diag([300.0**2] * 4)

    print("\nStarting training loop across trajectories...")
    # each epoch
    for epoch in range(1, epochs + 1):
        # loss sum of this epoch
        total_loss = 0.0
        # gamma values of this epoch (for the printout)
        all_gammas = []

        # each run
        for ds in datasets:
            # frame count
            N = ds['N']
            # ranges
            d_clean = ds['d_clean']
            # reliability
            is_rel = ds['is_rel']
            # LSE fixes
            pos_clean = ds['pos_clean']
            # quality inputs
            side_feats = ds['side_feats']
            # labels
            gt_targets = ds['gt_targets']
            # start point
            p0 = ds['p0']

            # state [x, y, vx, vy] at the start, at rest
            # x_0 = start state [x, y, v_x, v_y] (constant-velocity model of training; the robot state is [x, y, theta, s])
            x = np.array([p0[0], p0[1], 0.0, 0.0], dtype=float)
            # start uncertainty: 300 mm, 100 mm/s
            P = np.diag([300.0**2, 300.0**2, 100.0**2, 100.0**2])
            # previous updated position
            x_prev = x[:2].copy()
            # previous predicted position
            x_prior_prev = x[:2].copy()
            # previous LSE fix
            y_prev = pos_clean[0].copy()
            # empty GRU memory
            h_gru = None

            # loss sum of this run
            ds_loss = 0.0
            # backpropagate every 100 frames
            chunk_size = 100
            # loss of the current chunk
            chunk_loss = 0.0

            # each frame
            for t in range(N):
                # fixed time step 20 ms
                # Training detail (docs/FUSIONNET_QA_NOTES.md section 6, not in the thesis): constant-velocity model, fixed dt 0.02 s, no odometry. The robot predicts
                # with wheel speed x speed factor s and the IMU heading (thesis 3.7.10); this mismatch is listed in thesis Ch6.
                dt = 0.02
                # State prediction
                # constant-velocity transition matrix
                F = np.array([
                    # x += vx dt
                    [1.0, 0.0, dt,  0.0],
                    # y += vy dt
                    [0.0, 1.0, 0.0, dt ],
                    # vx kept
                    [0.0, 0.0, 1.0, 0.0],
                    # vy kept
                    [0.0, 0.0, 0.0, 1.0]
                ], dtype=float)
                # process noise for this step
                Q = np.diag([q_pos * dt, q_pos * dt, q_vel * dt, q_vel * dt])
                # predicted state
                # x_{k|k-1}: prediction (constant velocity)
                x = F @ x
                # predicted covariance
                P = F @ P @ F.T + Q
                # predicted position
                p_prior = x[:2].copy()

                # Thesis eq. (3.48) and the paragraph after it (3.7.11) explain the /300, /500 scales and the +-3 clip; Ch6 lists inputs 5-8 being near 0.
                # Feature scaling: dynamic ranges in mm
                # The 8 motion inputs (each an (x, y) pair). pos_clean[t] = LSE fix y_t, y_prev = y_{t-1},
                # p_prior = x[:2] = prediction p_{t|t-1}, x_prev = updated position p_{t-1|t-1}, x_prior_prev = p_{t-1|t-2}.
                # Why /300 and /500 (and the +-3 clip):
                #   What the division does: it turns a distance in mm into a plain number the network can use. /300 means
                #   300 mm becomes 1.0; /500 means 500 mm becomes 1.0. Neural networks train and work best when inputs sit
                #   roughly between -1 and +1: the first layer is weights x input, and the GRU after it uses sigmoid and tanh
                #   gates that go flat (saturate) for large values. Raw mm values (hundreds or thousands) would push them flat.
                #   Where the numbers come from: they were set by hand in this training script with the note
                #   'dynamic ranges in mm'. Nothing in the project derives them or shows other values were tried. The idea:
                #   /300 for frame-to-frame changes (inputs 1-2 and 5-6), /500 for prediction-vs-other gaps that spread wider
                #   (inputs 3-4 and 7-8).
                #   The clip at +-3 caps one bad frame: at most 900 mm (/300) or 1500 mm (/500) reaches the network.
                #   How well they fit (measured on 2 of the 3 training runs, rect + square (straight not in this folder), replaying the training filter with gamma = 1;
                #   raw sizes are |value| in mm, median / 95th percentile -> 95th percentile after dividing):
                #     inputs 1-2  fix jump        /300 :  45 / 282 mm -> 0.94   (0.33 % of values clipped)
                #     inputs 3-4  innovation      /500 : 167 / 703 mm -> 1.41   (0.12 % clipped)
                #     inputs 5-6  predicted step  /300 :   2 /  11 mm -> 0.04   (none clipped)
                #     inputs 7-8  prediction diff /500 :   5 /  15 mm -> 0.03   (none clipped)
                #   Inputs 1-4: the scales fit; values land near +-1 and almost nothing is clipped.
                #   Inputs 5-8: the scales are far too large for steps of a few mm, so these inputs stay below about 0.05.
                #   The trained first-layer weights for inputs 5-8 are not larger than for the others (column norms 1.2-2.0,
                #   inputs 3-4: 2.6-2.7), so the network did not make up for it: at the 95th percentile inputs 5-8 add about
                #   0.04-0.08 to the first layer, inputs 3-4 about 3.6-3.9. In practice the network decides mostly from
                #   inputs 1-4 and 9-12; inputs 5-8 carry little information.
                #   Changing a scale in only one of the two files (training, robot) breaks the network: the weights were trained for exactly these values.
                #   A better scale for inputs 5-8 (e.g. /20) would need retraining.
                # inputs 1-2: (y_t - y_{t-1}) / 300, clipped to +-3: how far the LSE fix jumped since last frame
                f1 = np.clip((pos_clean[t] - y_prev) / 300.0, -3.0, 3.0)
                # inputs 3-4: (y_t - p_{t|t-1}) / 500, clipped: innovation, measurement vs motion-model prediction
                f2 = np.clip((pos_clean[t] - p_prior) / 500.0, -3.0, 3.0)
                # inputs 5-6: (p_{t|t-1} - p_{t-1|t-1}) / 300, clipped: motion predicted for this step (velocity * dt)
                f3 = np.clip((x[:2] - x_prev) / 300.0, -3.0, 3.0)
                # inputs 7-8: (p_{t|t-1} - p_{t-1|t-2}) / 500, clipped: this step's motion + last frame's correction
                f4 = np.clip((x[:2] - x_prior_prev) / 500.0, -3.0, 3.0)
                # 12-number input: inputs 1-8 (motion) + inputs 9-12 (quality: valid, residual RMS, agreement, geometry)
                feat_vec = np.concatenate([f1, f2, f3, f4, side_feats[t]]).astype(np.float32)
                # shape (batch 1, time 1, 12)
                f_tensor = torch.tensor(feat_vec).view(1, 1, 12)

                # network step: 4 gamma values and new memory
                gamma_t, h_gru = model.step(f_tensor, h_gru)
                # record their mean
                all_gammas.append(gamma_t.mean().item())

                # Measurement Update
                # update only with a reliable frame and a valid fix
                if is_rel[t] and side_feats[t, 0] > 0.5:
                    # predicted ranges
                    h_z = np.zeros(4)
                    # range Jacobian
                    H = np.zeros((4, 4))
                    # each anchor
                    for i in range(4):
                        # x distance to anchor
                        dx = float(x[0] - anchors[i, 0])
                        # y distance to anchor
                        dy = float(x[1] - anchors[i, 1])
                        # floor distance (+1e-6 against divide by zero)
                        dist_g = math.sqrt(dx*dx + dy*dy) + 1e-6
                        # slant distance
                        dist_slant = math.sqrt(dist_g**2 + h_anchor**2)
                        # predicted range
                        h_z[i] = dist_slant
                        # derivative w.r.t. x
                        H[i, 0] = dx / dist_slant
                        # derivative w.r.t. y
                        H[i, 1] = dy / dist_slant
                    # innovation per range
                    innov = d_clean[t] - h_z
                    # gate at 1200 mm
                    valid = np.abs(innov) < 1200.0
                    # at least one range passes
                    if np.any(valid):
                        # gated rows
                        H_v = H[valid]
                        # gated noise
                        R_v = R[np.ix_(valid, valid)]
                        # gated innovations
                        innov_v = innov[valid]
                        # innovation covariance
                        S = H_v @ P @ H_v.T + R_v
                        # plain Kalman gain
                        K = P @ H_v.T @ np.linalg.inv(S)

                        # gamma = mean of the gated anchors' outputs (keeps the gradient)
                        # gamma = mean of the outputs of the anchors that passed the 1200 mm gate (docs/FUSIONNET_QA_NOTES.md section 6).
                        gamma_mean = gamma_t[valid].mean()

                        # Differentiable tracking target
                        # prediction as tensor
                        pos_pred_t = torch.tensor(x[:2], dtype=torch.float32)
                        # Kalman correction as tensor
                        # K @ innov is a constant tensor: the gradient flows through gamma and the GRU memory only,
                        # not through the filter state x, P (docs/FUSIONNET_QA_NOTES.md section 6).
                        delta_t = torch.tensor(K @ innov_v, dtype=torch.float32)
                        # updated position = prediction + gamma * correction (differentiable in gamma)
                        pos_upd_t = pos_pred_t + gamma_mean * delta_t[:2]

                        # label as tensor
                        target_t = torch.tensor(gt_targets[t], dtype=torch.float32)
                        
                        # Maneuver detection: innovation energy
                        # distance from LSE fix to prediction
                        innov_norm = float(np.linalg.norm(pos_clean[t] - p_prior))
                        # Training rule: 'corner' = LSE fix more than 200 mm from the prediction. In a replay of rect + square this holds
                        # on 63 % of frames (median innovation 167 mm), so it marks most frames, not only corners (thesis Ch6).
                        is_corner = innov_norm > 200.0  # Turn / maneuver threshold

                        # Loss in meter scale so regularization and tracking gradients balance
                        pos_err_m = (pos_upd_t - target_t) / 1000.0
                        # tracking loss: mean squared error in m^2
                        loss_track = torch.mean(pos_err_m**2)

                        # High residual / poor quality check
                        # Training rule: poor quality = residual RMS > 400 mm (0.8 x 500) or agreement score < 0.6. These are 5 % of frames;
                        # the trained network gives them gamma 1.03 on average instead of the 0.55 target (thesis Ch6).
                        is_poor_quality = (side_feats[t, 1] > 0.8) or (side_feats[t, 2] < 0.6)

                        # poor quality:
                        # Loss = mean squared position error in m^2 (x and y averaged, i.e. 1/2 ||.||^2)
                        # + 0.15 * (gamma - target)^2, target from the rules above.
                        if is_poor_quality:
                            # pull gamma towards 0.55 (weight 0.15)
                            step_loss = loss_track + 0.15 * (gamma_mean - 0.55)**2
                        # fix far from prediction (> 200 mm):
                        elif is_corner:
                            # pull gamma towards 1.35
                            step_loss = loss_track + 0.15 * (gamma_mean - 1.35)**2
                        # otherwise:
                        else:
                            # pull gamma towards 0.92
                            step_loss = loss_track + 0.15 * (gamma_mean - 0.92)**2

                        # add to the chunk loss
                        chunk_loss = chunk_loss + step_loss

                        # Numerical update
                        # numeric gain = gamma * K (no gradient)
                        k_num = gamma_mean.item() * K
                        # state update
                        # x_k = x_{k|k-1} + gamma K nu (k_num = gamma * K)
                        x = x + k_num @ innov_v
                        # covariance update
                        P = (np.eye(4) - k_num @ H_v) @ P

                # store prediction for the next frame
                x_prior_prev = p_prior.copy()
                # store updated position
                x_prev = x[:2].copy()
                # store LSE fix
                y_prev = pos_clean[t].copy()

                # end of a 100-frame chunk or of the run
                if (t + 1) % chunk_size == 0 or t == N - 1:
                    # clear old gradients
                    optimizer.zero_grad()
                    # gradients of the chunk loss
                    chunk_loss.backward()
                    # Adam step on the weights
                    optimizer.step()
                    # add to run loss
                    ds_loss += chunk_loss.item()
                    # new chunk
                    chunk_loss = 0.0
                    if h_gru is not None:
                        # cut the gradient path through the GRU memory (truncated backprop)
                        # cut the gradient at the 100-frame chunk boundary (truncated backpropagation through time)
                        h_gru = h_gru.detach()

            # add the per-frame average loss of this run
            total_loss += ds_loss / N

        # print on epoch 1 and every 5th
        if epoch % 5 == 0 or epoch == 1:
            # gammas as array
            g_arr = np.array(all_gammas)
            # loss and gamma statistics
            print(f"Epoch {epoch:2d}/{epochs} | Total Loss: {total_loss:.1f} | Gamma min={g_arr.min():.3f}, mean={g_arr.mean():.3f}, max={g_arr.max():.3f}, std={g_arr.std():.3f}")

    # output checkpoint path
    out_ckpt = ROOT / 'models' / 'trained_kalmannet_c_adaptive.pth'
    # save the trained weights
    torch.save(model.state_dict(), out_ckpt)
    # print the path
    print(f"\n[+] Successfully trained and saved adaptive KalmanNet-C checkpoint to:\n    {out_ckpt}")

# run main() only when started as a program
if __name__ == '__main__':
    # start
    main()
