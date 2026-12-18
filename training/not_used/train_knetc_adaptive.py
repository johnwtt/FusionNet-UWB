#!/usr/bin/env python3
"""
train_knetc_adaptive.py
=======================
Trains the KalmanNet-C GRU network to dynamically modulate the Kalman gain
gamma_t across the trajectory based on the 12D motion and quality features:
  - 8D Motion Innovations: [Δy, ν_t, Δx_post, Δx_upd]
  - 4D Condition C Quality: [solver_valid, res_rms, mcc_score, gdop_cond]

Outputs:
  trained_kalmannet_c_adaptive.pth
"""

import sys, os, math, time
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent   # the fusionnet/ folder

anchors = np.array([[0., 0.], [0., 5909.], [10236., 5909.], [10236., 0.]], dtype=np.float32)
h_anchor = 1200.0

def build_dense_path(path, spacing=1.0):
    segs = np.diff(path, axis=0)
    seg_lens = np.linalg.norm(segs, axis=1)
    tot_len = np.sum(seg_lens)
    n_pts = int(tot_len / spacing)
    cum = np.insert(np.cumsum(seg_lens), 0, 0)
    query = np.linspace(0, tot_len, n_pts)
    gt = np.zeros((n_pts, 2))
    for i, q in enumerate(query):
        idx = np.clip(np.searchsorted(cum, q, 'right') - 1, 0, len(segs) - 1)
        frac = (q - cum[idx]) / (seg_lens[idx] + 1e-9)
        gt[i] = path[idx] + frac * segs[idx]
    return gt

def solve_lse(d):
    try:
        dg = np.array([math.sqrt(max(0.0, si**2 - h_anchor**2)) for si in d])
        a0 = anchors[0]
        M = np.array([[2.0*(anchors[i,0]-a0[0]), 2.0*(anchors[i,1]-a0[1])] for i in range(1, 4)])
        b = np.array([(dg[0]**2 - dg[i]**2) - (a0[0]**2 - anchors[i,0]**2) - (a0[1]**2 - anchors[i,1]**2) for i in range(1, 4)])
        pos, *_ = np.linalg.lstsq(M, b, rcond=None)
        return pos
    except Exception:
        return np.array([np.nan, np.nan])

def compute_side_feature_single(d, p):
    if np.isnan(p[0]):
        return np.array([0.0, 2.0, 0.0, 1.0], dtype=np.float32)
    d_pred = np.array([math.sqrt((p[0]-anchors[i,0])**2 + (p[1]-anchors[i,1])**2 + h_anchor**2) for i in range(4)])
    res = d - d_pred
    res_rms = math.sqrt(np.mean(res**2))
    score_mcc = sum(math.exp(-min(r**2 / (2.0 * 500.0**2), 30.0)) for r in res)
    a0 = anchors[0]
    M = np.array([[2.0*(anchors[i,0]-a0[0]), 2.0*(anchors[i,1]-a0[1])] for i in range(1, 4)])
    cond = min(np.linalg.cond(M), 10.0)
    return np.array([1.0, res_rms / 500.0, score_mcc / 4.0, cond / 10.0], dtype=np.float32)

class KalmanNetC(nn.Module):
    def __init__(self, in_features=12, hidden_dim=80):
        super().__init__()
        self.fc_in = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU()
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=2, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, 4)
        nn.init.xavier_uniform_(self.fc_out.weight, gain=0.2)
        nn.init.constant_(self.fc_out.bias, 1.5)

    def step(self, f_in, h_gru=None):
        z = self.fc_in(f_in)
        out, h_gru = self.gru(z, h_gru)
        raw_gamma = self.fc_out(out.squeeze(1))
        gamma = torch.sigmoid(raw_gamma) * 1.5
        return gamma[0], h_gru

def load_dataset(fname, run_key):
    paths = {
        'rect': np.array([[301., 789.], [8595., 789.], [8595., 4398.], [301., 4398.], [301., 789.]]),
        'straight': np.array([[301., 789.], [6163., 789.]])
    }
    df = pd.read_csv(ROOT / 'datasets' / 'train' / fname)
    aids = ['0x1001', '0x1002', '0x1003', '0x1004']
    per = {a: df[df.anchor_id == a].reset_index(drop=True) for a in aids}
    n = min(len(v) for v in per.values())
    d_raw = np.stack([per[a]['range'].values[:n] for a in aids], 1).astype(float)
    
    # Load MCC clean if available
    voted_f = ROOT / 'datasets' / 'train' / f'data315_{run_key}_mcc_voted.csv'
    if voted_f.exists():
        df_v = pd.read_csv(voted_f)
        d_clean = df_v[['d0', 'd1', 'd2', 'd3']].values.astype(float)[:n]
        is_rel = df_v['is_reliable'].values.astype(bool)[:n]
    else:
        d_clean = d_raw.copy()
        is_rel = np.ones(n, dtype=bool)

    dense_path = build_dense_path(paths[run_key])
    tree = cKDTree(dense_path)
    return d_clean, is_rel, dense_path, tree, paths[run_key][0]

def main():
    torch.manual_seed(42)
    np.random.seed(42)

    print("Loading training datasets...")
    d_clean, is_rel, dense_path, tree, p0 = load_dataset('315G2_forward_6163mm.csv', 'straight')
    N = len(d_clean)

    # Pre-extract measurement fixes and condition C features
    pos_clean = np.array([solve_lse(d) for d in d_clean])
    for i in range(1, N):
        if np.isnan(pos_clean[i, 0]):
            pos_clean[i] = pos_clean[i-1]
    side_feats = np.array([compute_side_feature_single(d_clean[i], pos_clean[i]) for i in range(N)], dtype=np.float32)

    # Find closest ground truth points for training targets
    gt_targets = np.array([dense_path[tree.query(pos_clean[i])[1]] for i in range(N)], dtype=np.float32)

    model = KalmanNetC(in_features=12, hidden_dim=80)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    print(f"Training KalmanNet-C on {N} steps to learn adaptive gain gamma_t...")
    epochs = 40
    q_pos, q_vel = 1.0**2, 18.0**2
    R = np.diag([300.0**2] * 4)

    for epoch in range(1, epochs + 1):
        x = np.array([p0[0], p0[1], 0.0, 0.0], dtype=float)
        P = np.diag([300.0**2, 300.0**2, 100.0**2, 100.0**2])
        x_prev = x[:2].copy()
        x_prior_prev = x[:2].copy()
        y_prev = pos_clean[0].copy()
        h_gru = None

        loss = 0.0
        gammas = []

        # Run unrolled trajectory
        for t in range(N):
            dt = 0.02
            # 1. State Prediction
            F = np.array([
                [1.0, 0.0, dt,  0.0],
                [0.0, 1.0, 0.0, dt ],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0]
            ], dtype=float)
            Q = np.diag([q_pos * dt, q_pos * dt, q_vel * dt, q_vel * dt])
            x = F @ x
            P = F @ P @ F.T + Q
            p_prior = x[:2].copy()

            # 2. Features
            def norm_f(v):
                return v / (np.linalg.norm(v) + 1e-4)

            f1 = norm_f(pos_clean[t] - y_prev)
            f2 = norm_f(pos_clean[t] - p_prior)
            f3 = norm_f(x[:2] - x_prev)
            f4 = norm_f(x[:2] - x_prior_prev)
            feat_vec = np.concatenate([f1, f2, f3, f4, side_feats[t]]).astype(np.float32)
            f_tensor = torch.tensor(feat_vec).view(1, 1, 12)

            gamma_t, h_gru = model.step(f_tensor, h_gru)
            gammas.append(gamma_t.mean().item())

            # 3. Measurement Update
            if is_rel[t] and side_feats[t, 0] > 0.5:
                h_z = np.zeros(4)
                H = np.zeros((4, 4))
                for i in range(4):
                    dx = float(x[0] - anchors[i, 0])
                    dy = float(x[1] - anchors[i, 1])
                    dist_g = math.sqrt(dx*dx + dy*dy) + 1e-6
                    dist_slant = math.sqrt(dist_g**2 + h_anchor**2)
                    h_z[i] = dist_slant
                    H[i, 0] = dx / dist_slant
                    H[i, 1] = dy / dist_slant
                innov = d_clean[t] - h_z
                valid = np.abs(innov) < 1200.0
                if np.any(valid):
                    H_v = H[valid]
                    R_v = R[np.ix_(valid, valid)]
                    innov_v = innov[valid]
                    S = H_v @ P @ H_v.T + R_v
                    K = P @ H_v.T @ np.linalg.inv(S)

                    # Differentiable update for position
                    gamma_mean = gamma_t[valid].mean()
                    K_gain_scale = gamma_mean

                    # Update x[:2] with gradient tracking
                    pos_pred_t = torch.tensor(x[:2], dtype=torch.float32)
                    delta_t = torch.tensor(K @ innov_v, dtype=torch.float32)
                    pos_upd_t = pos_pred_t + K_gain_scale * delta_t[:2]

                    # Target
                    target_t = torch.tensor(gt_targets[t], dtype=torch.float32)
                    step_loss = torch.mean((pos_upd_t - target_t)**2) + 0.05 * (gamma_mean - 1.0)**2
                    loss = loss + step_loss

                    # Numerical state update
                    k_num = K_gain_scale.item() * K
                    x = x + k_num @ innov_v
                    P = (np.eye(4) - k_num @ H_v) @ P

            x_prior_prev = p_prior.copy()
            x_prev = x[:2].copy()
            y_prev = pos_clean[t].copy()

        loss = loss / N
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 5 == 0 or epoch == 1:
            g_arr = np.array(gammas)
            print(f"Epoch {epoch:2d}/{epochs} | Loss: {loss.item():.1f} | Gamma min={g_arr.min():.3f}, mean={g_arr.mean():.3f}, max={g_arr.max():.3f}, std={g_arr.std():.3f}")

    out_ckpt = ROOT / 'models' / 'trained_kalmannet_c_adaptive.pth'
    torch.save(model.state_dict(), out_ckpt)
    print(f"\n[+] Trained adaptive KalmanNet-C checkpoint saved to: {out_ckpt}")

if __name__ == '__main__':
    main()
