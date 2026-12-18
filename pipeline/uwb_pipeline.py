"""
uwb_pipeline.py -- the replay_fusion.py localisation pipeline as a dependency-light module for the Raspberry Pi 4.
Only numpy is required (no PyTorch): the KalmanNetC gain network runs as plain numpy GRU equations.

Per sample (one UWB epoch: 4 slant ranges + wheel speed [+ robot heading]), causal, forward only:
  [optional] MCC triplet voting of the ranges (mcc_voting_preprocessor.py, streaming)  -> ranges, is_reliable
  [optional] per-anchor range bias removal (site calibration)
  LSE fix -> 4 quality features -> CV-EKF prediction -> KalmanNetC gain scale -> Huber slant-range update
  -> wheel speed / zero-velocity update -> room clamp -> [optional] odometry velocity vector along the heading
Line-for-line port of sensor_fusion.SensorFusionKalmanNet.step_forward + live_corridor_replay.KalmanNetC +
mcc_voting_preprocessor.mcc_vote_clean_series + replay_fusion.Stream. Units: mm, mm/s, s, rad.

  from uwb_pipeline import Pipeline
  pipe = Pipeline.load('site_room315_rect.json', 'kalmannet_c.npz')
  x_mm, y_mm = pipe.step(t, [d0, d1, d2, d3], v_mm_s, heading_rad)
"""
# json reads the site file; math gives cos/sin/radians for scalars
import json, math
# numpy does all vector and matrix maths (no PyTorch needed on the robot)
import numpy as np

# the 4 ways to pick 3 of the 4 anchors (anchor left out: 0, 1, 2, 3); used by the MCC voter
TRIPLETS = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]


# Linear least-squares (LSE) position fix from 4 slant ranges d, anchor x/y table A, height difference h
def solve_lse(d, A, h):
    # slant (3D) range -> floor (2D) range by Pythagoras; max(0, ...) avoids sqrt of a negative; a0 = reference anchor
    dg = np.sqrt(np.maximum(0.0, np.asarray(d, float) ** 2 - h ** 2)); a0 = A[0]
    # rows of the linear system: subtracting the anchor-0 circle equation from each other circle removes x^2 + y^2
    M = 2.0 * (A[1:] - a0)
    # right-hand side of the same subtraction (range terms minus anchor-coordinate terms)
    b = (dg[0] ** 2 - dg[1:] ** 2) - (a0[0] ** 2 - A[1:, 0] ** 2) - (a0[1] ** 2 - A[1:, 1] ** 2)
    # try the solve; a degenerate system raises instead of returning a fix
    try:
        # least-squares solution (x, y) of M p = b for the 3 equations
        return np.linalg.lstsq(M, b, rcond=None)[0]
    # any numerical failure
    except Exception:
        # return NaN so callers know there is no fix this frame
        return np.array([np.nan, np.nan])


# LSE as written by the teammates' IMM code; kept stateful so each fix starts from the previous one
class TeamLSE:
    """LSE of the IMM team (bing/algo/imm/forPi: realtime_lse.py + uwb_common.solve_lse_full), same maths and constants:
    2D range sqrt(max(10, r^2 - H^2)); linear start from all 6 anchor pairs; <= 10 Gauss-Newton steps (damping 1e-4,
    stop at |dx| < 0.05 mm) warm-started from the previous fix. Stateful (warm start): one instance per run.
    h: anchor height above the tag [mm]; bias: per-anchor range bias subtracted first (their code: none)."""
    # constructor: store anchors, height, and per-anchor range offsets
    def __init__(self, A, h, bias=None):
        # anchors as float array, height as float, offsets default to zeros  (range-offset handling, not covered)
        self.A = np.asarray(A, float); self.h = float(h); self.bias = np.zeros(len(self.A)) if bias is None else np.asarray(bias, float)
        # no previous fix yet
        self.state = None

    # closed-form start point from all anchor pairs; r2 = 2D ranges (0 = missing)
    def _linear(self, r2):
        # ok marks anchors with a usable range; rows/b collect one linear equation per anchor pair
        A, ok = self.A, r2 > 0.0; rows, b = [], []
        # first anchor of the pair
        for i in range(len(A)):
            # second anchor of the pair (each pair once)
            for j in range(i + 1, len(A)):
                # skip the pair if either range is missing
                if not (ok[i] and ok[j]): continue
                # pair equation: difference of two circle equations is linear in (x, y)
                rows.append(2.0 * (A[j] - A[i])); b.append(r2[i] ** 2 - r2[j] ** 2 + A[j] @ A[j] - A[i] @ A[i])
        # fewer than 2 equations cannot fix 2 unknowns: fall back to the anchor centre
        if len(rows) < 2: return A.mean(0)
        # least-squares solve of all pair equations
        x = np.linalg.lstsq(np.array(rows), np.array(b), rcond=None)[0]
        # the solve can give NaN when rows are degenerate
        if np.isnan(x).any():
            # fallback: anchor positions averaged with weights 1/range (closer anchors count more)
            w = 1.0 / np.maximum(1.0, r2[ok]); return (w[:, None] * A[ok]).sum(0) / w.sum()
        # return the linear start point
        return x

    # one fix from 4 ranges
    def __call__(self, ranges):
        """ranges: 3D ranges [mm] of the 4 anchors (site order); NaN = missing. Returns the (x, y) fix [mm]."""
        # ranges as floats, offsets removed  (range-offset handling, not covered)
        r = np.asarray(ranges, float) - self.bias
        # keep only finite ranges between 0.1 m and 30 m
        ok = np.isfinite(r) & (r >= 100.0) & (r <= 30000.0)                    # their message filter
        # 3D -> 2D range with a floor of sqrt(10) mm; unusable ranges set to 0
        r2 = np.where(ok, np.sqrt(np.maximum(10.0, np.where(ok, r, 0.0) ** 2 - self.h ** 2)), 0.0)
        # start point: previous fix if it exists and is finite, otherwise the linear pair solve
        x0 = self.state.copy() if self.state is not None and not np.isnan(self.state).any() else self._linear(r2)
        # working copy that Gauss-Newton will move
        x = x0.copy()
        # need at least 3 ranges to refine 2 unknowns
        if ok.sum() >= 3:
            # at most 10 Gauss-Newton iterations
            for _ in range(10):
                # vector from each usable anchor to the estimate, its length, and a mask that drops zero-length cases
                diff = x - self.A[ok]; d = np.linalg.norm(diff, axis=1); m = d >= 1e-4
                # too few valid anchors left: stop refining
                if m.sum() < 3: break
                # J: unit vectors (derivative of range w.r.t. x, y); res: predicted minus measured 2D range
                J = diff[m] / d[m, None]; res = d[m] - r2[ok][m]
                # Gauss-Newton step with small damping 1e-4 so J^T J is always invertible
                try: dx = np.linalg.solve(J.T @ J + np.eye(2) * 1e-4, -(J.T @ res))
                # singular matrix: keep the current estimate
                except np.linalg.LinAlgError: break
                # apply the step
                x = x + dx
                # stop when the step is below 0.05 mm (converged)
                if np.linalg.norm(dx) < 0.05: break
        # fewer than 3 ranges: keep the start point unchanged
        else: x = x0
        # remember this fix for the next warm start and return it
        self.state = x.copy(); return x


# factory: build the LSE function the site file asks for
def make_lse(site):
    """The LSE the site file asks for. 'lse': {'method', 'h', 'use_bias'}:
      'team' -> TeamLSE (IMM team: 6 pairs + Gauss-Newton);
      'v8'   -> the team's realtime_mccV8 LSE: linear, anchor 1 as reference, 2D range sqrt(max(0, r^2 - h^2)), equal
                weights (lse_weighted with ones == solve_lse), one fix per complete 4-range cycle (the pipeline's frame);
    no 'lse' block: our linear solve_lse with the site h and range bias (old behaviour).
    Returns a callable ranges(3D, raw) -> (x, y)."""
    # read the 'lse' block, the anchor table, and the per-anchor offsets  (range-offset handling, not covered)
    c = site.get('lse', {}); A = np.asarray(site['anchors'], float); bias = np.asarray(site.get('range_bias', [0, 0, 0, 0]), float)
    # 'team': the IMM team's Gauss-Newton LSE
    if c.get('method') == 'team':
        # build it with the configured height; offsets only if the site flag enables them  (range-offset handling, not covered)
        return TeamLSE(A, float(c.get('h', 1200.0)), bias if c.get('use_bias', False) else None)
    # 'v8': the team's linear LSE variant
    if c.get('method') == 'v8':
        # height for v8 and its offsets (zeros unless enabled)  (range-offset handling, not covered)
        h8 = float(c.get('h', 1200.0)); b8 = bias if c.get('use_bias', False) else np.zeros(len(A))
        # return a function: subtract offsets, then our linear solve_lse
        return lambda ranges: solve_lse(np.asarray(ranges, float) - b8, A, h8)
    # no 'lse' block: site height; offsets on by default  (range-offset handling, not covered)
    h = float(site['h']); b = bias if site.get('use_bias', True) else np.zeros(4)
    # return a function using our linear solve_lse
    return lambda ranges: solve_lse(np.asarray(ranges, float) - b, A, h)


# expected LSE position error over a grid of room points for range noise sigma (used for the map overlay)
def lse_rmse_grid(A, h, sigma, step=100.0, margin=700.0, method='linear'):
    """Model position RMSE [mm] of the LSE on a grid, independent 3D range noise sigma [mm].
    method 'linear' (solve_lse): propagated through the exact linear system (db_i = 2 d0 dd0 - 2 di ddi; cov_p = M+ cov_b M+^T).
    method 'team' (TeamLSE, Gauss-Newton to the least-squares fit): cov_p = (J^T W J)^-1, J rows = 2D unit vectors to the
    anchors, W_i = (r2d_i / r3d_i)^2 / sigma^2 (the 3D -> 2D projection scales the noise by r3d / r2d).
    Returns dict(x0, y0, step, nx, ny, v[row-major, y outer])."""
    # anchor table, the linear system matrix, and its pseudo-inverse
    A = np.asarray(A, float); M = 2.0 * (A[1:] - A[0]); Mp = np.linalg.pinv(M)
    # grid starts margin mm left/below the leftmost/lowest anchor
    x0, y0 = A[:, 0].min() - margin, A[:, 1].min() - margin
    # number of grid columns and rows so the grid covers the anchors plus margin
    nx = int((A[:, 0].max() + margin - x0) // step) + 1; ny = int((A[:, 1].max() + margin - y0) // step) + 1
    # grid point coordinates (2D arrays)
    X, Y = np.meshgrid(x0 + step * np.arange(nx), y0 + step * np.arange(ny))
    # squared 3D range from every grid point to every anchor
    d2 = (X[..., None] - A[:, 0]) ** 2 + (Y[..., None] - A[:, 1]) ** 2 + h * h                 # (ny, nx, 4) squared 3D ranges
    # error model of the Gauss-Newton (team) LSE
    if method == 'team':
        # 2D vectors from anchors to each grid point
        g = np.stack([X[..., None] - A[:, 0], Y[..., None] - A[:, 1]], -1)                      # (ny, nx, 4, 2)
        # 2D range (floor 1 mm), unit vectors, and weights: noise grows by 3D/2D range ratio when projected to the floor
        r2 = np.maximum(np.linalg.norm(g, axis=-1), 1.0); u = g / r2[..., None]; w = (r2 * r2 / d2) / sigma ** 2
        # information matrix F = sum w u u^T; RMSE = sqrt(trace(F^-1)) (tiny term keeps F invertible)
        F = np.einsum('yxa,yxai,yxaj->yxij', w, u, u); v = np.sqrt(np.trace(np.linalg.inv(F + 1e-12 * np.eye(2)), axis1=-2, axis2=-1))
    # error model of our linear LSE
    else:
        # covariance of the right-hand side b: anchor-0 noise is shared by all 3 rows, each own anchor adds to its row
        C = 4.0 * sigma ** 2 * (d2[..., :1, None] * np.ones((3, 3)) + d2[..., 1:, None] * np.eye(3))  # cov of b, (ny, nx, 3, 3)
        # position covariance = M+ C M+^T; RMSE = sqrt of its trace
        v = np.sqrt(np.einsum('ij,yxjk,ik->yx', Mp, C, Mp))
    # return grid origin, step, size, sigma and the RMSE values rounded to 0.1 mm as a flat list
    return dict(x0=float(x0), y0=float(y0), step=float(step), nx=nx, ny=ny, sigma=float(sigma), v=np.round(v, 1).ravel().tolist())


# the 4 measurement-quality inputs of the gain network (inputs 9-12 of f_k):
#   9  valid  : 1 if the LSE gave a fix, else 0 (and inputs 10-12 then take fixed values 2.0, 0, 1.0).
#   10 res_rms/500 : RMS over the 4 anchors of (measured range - range predicted from the LSE fix), / 500 mm.
#      4 ranges for 2 unknowns, so the ranges cannot all fit one point if some are wrong: residual RMS
#      measures how inconsistent the ranges are (NLOS / multipath). 0.2 = 100 mm; training calls > 0.8
#      (400 mm) poor quality and pushes gamma down towards 0.55.
#   11 score/4 : (1/4) sum_i exp(-r_i^2 / (2 * 500^2)), r_i = residual of anchor i. Each anchor adds 1.0
#      at r = 0, 0.61 at 500 mm, 0.14 at 1000 mm. So it is about the share of anchors that agree with the fix
#      (1 = all four). Training calls < 0.6 poor quality. Exponent capped at 30 to avoid underflow.
#   12 cond/10 : condition number of the LSE matrix M = 2 (A_i - A_0), capped at 10, / 10. It depends only on
#      the anchor layout, not on the robot position, so it is constant for a site: 0.22 for the room-315
#      training anchors, 0.27 for the room-0 robot site. It tells how well the anchor layout fixes x and y.
def side_features(d, p, A, h, cond_M):
    """Quality inputs [solver_valid, res_rms/500, mcc_score/4, cond/10] (live_corridor_replay.compute_side_features)."""
    # no LSE fix: report invalid, large residual (2.0), zero agreement, full condition (1.0)
    if np.isnan(p[0]): return np.array([0.0, 2.0, 0.0, 1.0], np.float32)
    # residual of each range: measured minus range predicted from the LSE fix
    res = d - np.sqrt((p[0] - A[:, 0]) ** 2 + (p[1] - A[:, 1]) ** 2 + h ** 2)
    # agreement score: about 1 per anchor whose residual is small vs 500 mm, about 0 if large (exponent capped at 30)
    # Correntropy (MCC) score with a FIXED kernel width sigma = 500 mm: not adaptive (no sigma from residual statistics).
    # It is only network input 11; it weights nothing in the filter. The range update below uses a Huber weight, not MCC.
    score = float(np.sum(np.exp(-np.minimum(res ** 2 / (2.0 * 500.0 ** 2), 30.0))))
    # return [valid=1, residual RMS/500, score/4, geometry condition/10] as float32
    return np.array([1.0, math.sqrt(np.mean(res ** 2)) / 500.0, score / 4.0, cond_M / 10.0], np.float32)


# ------------------------------------------------------------------ gain network (numpy GRU)
# the gain network: outputs gamma, a multiplier on the Kalman gain
class GainNet:
    """KalmanNetC: Linear(12->80)+ReLU -> 2-layer GRU(80) -> Linear(80->4) -> gamma = 0.35 + 1.2*sigmoid. PyTorch GRU maths."""
    # constructor: takes the trained weights (dict of arrays)
    def __init__(self, w):
        # store every weight as float32; hidden state h is empty until the first step
        self.w = {k: np.asarray(v, np.float32) for k, v in w.items()}; self.h = None

    # helper that needs no instance
    @staticmethod
    # logistic sigmoid 1/(1+e^-x): squeezes any number into 0..1
    def _sig(x): return 1.0 / (1.0 + np.exp(-x))

    # one time step of the network on the 12-number input f
    def step(self, f):
        # input layer: weights @ f + offset, then ReLU (negative -> 0); result has 80 numbers
        w = self.w; x = np.maximum(w['fc_in.0.weight'] @ f + w['fc_in.0.bias'], 0.0)
        # first call: start both GRU layers with all-zero hidden states
        if self.h is None: self.h = [np.zeros(w['gru.weight_hh_l0'].shape[1], np.float32) for _ in range(2)]
        # run GRU layer 0 then layer 1
        for l in range(2):
            # gi: input contribution, gh: hidden-state contribution, each stacked for the 3 gates (r, z, n)
            gi = w[f'gru.weight_ih_l{l}'] @ x + w[f'gru.bias_ih_l{l}']; gh = w[f'gru.weight_hh_l{l}'] @ self.h[l] + w[f'gru.bias_hh_l{l}']
            # H = 80 units; r = reset gate, z = update gate (both sigmoid)
            H = gh.shape[0] // 3; r = self._sig(gi[:H] + gh[:H]); z = self._sig(gi[H:2 * H] + gh[H:2 * H])
            # n = candidate state (tanh); new hidden = mix of candidate and old by z; output feeds the next layer
            n = np.tanh(gi[2 * H:] + r * gh[2 * H:]); self.h[l] = (1.0 - z) * n + z * self.h[l]; x = self.h[l]
        # output layer to 4 numbers, sigmoid, then map to 0.35..1.55 (gamma)
        # Raw score of output i: raw_i = w_i . h + b_i (w_i = row i of fc_out.weight, 80 weights; h = top GRU memory, 80 values
        # in -1..1; b_i ~ 0). No unit; it is the network's "trust UWB more (+) / less (-)" score:
        # raw 0 -> 0.95 (about a normal Kalman update), very negative -> 0.35, very positive -> 1.55.
        # Example quiet frame: raw [0.142, 0.338, -0.703, -0.454] -> outputs [0.993, 1.051, 0.747, 0.816] -> mean gamma 0.902.
        # The squeeze 0.35 + 1.2*sigmoid keeps any raw score inside a safe gain range.
        # Full chain: gamma = mean_i [0.35 + 1.2*sigmoid(w_i . GRU2(GRU1(ReLU(W_in f + b_in))) + b_i)].
        return 0.35 + 1.2 * self._sig(w['fc_out.weight'] @ x + w['fc_out.bias'])


# ------------------------------------------------------------------ streaming MCC voter
# MCC voter: replaces outlier ranges using agreement between candidate fixes
# MCC triplet voting (same maths as mcc_voting_preprocessor.py). Fixed sigma 500 mm, tau 0.2, gates 250 / -250 mm:
# not adaptive; only the per-frame weights change with the residuals. Used only when the site has a 'voter' block;
# site_robot.json and site_thesis_room0.json have none, so the robot does not vote.
class Voter:
    """mcc_voting_preprocessor.mcc_vote_clean_series, one sample at a time (causal: current ranges + past positions)."""
    # constructor: anchors, height, room box, start point; sigma/tau/gate/backward_gate are fixed tuning values in mm
    def __init__(self, A, h, bbox, p0, sigma=500.0, tau=0.2, gate=250.0, backward_gate=-250.0):
        # store inputs and tuning values
        self.A, self.h, self.bb = A, h, bbox; self.sigma, self.tau, self.gate, self.bgate = sigma, tau, gate, backward_gate
        # recent positions (starts at p0) and the last output ranges
        self.p_traj = [np.asarray(p0, float)]; self.d_prev = None

    # position from 3 anchors only (idx), 2 linear equations, 2 unknowns
    def _triplet(self, idx, s):
        # 3D -> 2D ranges for these 3 anchors; first is the reference
        dg = np.sqrt(np.maximum(0.0, s[idx] ** 2 - self.h ** 2)); a = self.A[idx]; a0 = a[0]
        # same circle-subtraction system as solve_lse, with 2 rows
        M = 2.0 * (a[1:3] - a0); b = (dg[0] ** 2 - dg[1:3] ** 2) - (a0[0] ** 2 - a[1:3, 0] ** 2) - (a0[1] ** 2 - a[1:3, 1] ** 2)
        # exact solve of the 2x2 system
        try: return np.linalg.solve(M, b)
        # singular geometry: no fix
        except Exception: return np.array([np.nan, np.nan])

    # one voting step on ranges s with wheel speed v_wheel
    def step(self, s, v_wheel):
        # short names; ranges as floats
        A, h, sig = self.A, self.h, self.sigma; s = np.asarray(s, float)
        # 5 candidate fixes: 4 from anchor triplets, 1 from all 4 anchors
        cands = [self._triplet(t, s) for t in TRIPLETS] + [solve_lse(s, A, h)]
        # fwd: whether a motion direction is known; u: that direction
        fwd, u = False, np.zeros(2)
        # only with 10 past positions and the wheels turning faster than 30 mm/s
        if len(self.p_traj) >= 10 and v_wheel > 30.0:
            # displacement over the last 10 positions and its length
            disp = self.p_traj[-1] - self.p_traj[-10]; nd = np.linalg.norm(disp)
            # moved more than 30 mm: use its unit direction
            if nd > 30.0: u, fwd = disp / nd, True
        # vc: kept candidates, vs: their scores, s4: score of the 4-anchor fix
        vc, vs, s4 = [], [], 0.0
        # check each candidate
        for i, p in enumerate(cands):
            # drop NaN fixes and fixes outside the room box
            if np.any(np.isnan(p)) or not (self.bb['x'][0] <= p[0] <= self.bb['x'][1] and self.bb['y'][0] <= p[1] <= self.bb['y'][1]): continue
            # drop fixes that lie more than 250 mm behind the robot along its motion
            if fwd and np.dot(p - self.p_traj[-1], u) < self.bgate: continue
            # residual of all 4 ranges for this candidate
            res = s - np.sqrt((p[0] - A[:, 0]) ** 2 + (p[1] - A[:, 1]) ** 2 + h ** 2)
            # agreement score (sum of Gaussians, exponent capped at 50); keep candidate and score
            sc = float(np.sum(np.exp(-np.minimum(res ** 2 / (2.0 * sig ** 2), 50.0)))); vc.append(p); vs.append(sc)
            # remember the score of the 4-anchor fix (index 4)
            if i == 4: s4 = sc
        # fallback used when no good candidate exists
        def hold():
            # reuse last output ranges (or current ones at start), repeat the last position
            out = self.d_prev if self.d_prev is not None else s; self.p_traj.append(self.p_traj[-1].copy()); return out
        # no candidate survived
        if not vc:
            # hold previous ranges; mark as unreliable
            out, rel = hold(), False
        # all 4 ranges agree well (score >= 3.75 of 4)
        elif s4 >= 3.75:
            # pass ranges through unchanged; reliable; store the 4-anchor fix
            out, rel = s.copy(), True; self.p_traj.append(cands[4].copy())
        # otherwise blend the candidates
        else:
            # softmax weights from the scores (tau sets sharpness), weighted mean position pv
            vs = np.array(vs); w = np.exp((vs - vs.max()) / self.tau); w /= w.sum(); pv = sum(wi * pi for wi, pi in zip(w, vc))
            # blended position goes backwards against the motion
            if fwd and np.dot(pv - self.p_traj[-1], u) < self.bgate:
                # hold previous ranges; unreliable
                out, rel = hold(), False
            # blend accepted
            else:
                # store it; ranges expected from pv
                self.p_traj.append(pv); s_exp = np.sqrt((pv[0] - A[:, 0]) ** 2 + (pv[1] - A[:, 1]) ** 2 + h ** 2)
                # how much each range exceeds its expected value beyond the 250 mm gate
                exc = np.maximum(0.0, (s - s_exp) - self.gate)
                # alpha near 1 keeps the measured range, near 0 replaces it by the expected one; reliable
                al = np.exp(-np.minimum(exc ** 2 / (2.0 * (sig * 0.6) ** 2), 30.0)); out, rel = al * s + (1.0 - al) * s_exp, True
        # keep only the last 10 positions; remember output ranges
        self.p_traj = self.p_traj[-10:]; self.d_prev = out
        # return cleaned ranges and the reliability flag
        return out, rel


# ------------------------------------------------------------------ fusion filter
STILL_V = 1.0                                         # wheel speed [mm/s] above which the robot has started moving


# the fusion filter: one call to step() per UWB frame
class Pipeline:
    # constructor: site settings dict, network weights, optional known start point
    def __init__(self, site, weights, start=None):
        """start: known (x, y) mm where the robot is placed (default: the site file's start.xy, fixed, not estimated);
        the filter starts there instead of at the first LSE fix (only when neither is given)."""
        # short name for the site; start point from argument, else from site start.xy
        c = site; start = start if start is not None else c.get('start', {}).get('xy')
        # start block: whether start.xy is exact, and its standard deviation (default 50 mm)
        st = c.get('start', {}); self.start_fixed = bool(st.get('fixed', False)); self.start_sd = float(st.get('sd_mm', 50.0))   # start.fixed: robot placed on start.xy
        # start point as array (or None); anchor table; height
        self.start = None if start is None else np.asarray(start, float); self.A = np.asarray(c['anchors'], float); self.h = float(c['h'])
        # range-offset handling (not covered)
        self.bias = np.asarray(c.get('range_bias', [0, 0, 0, 0]), float)
        # wheel-speed scale factor (true speed / encoder speed)
        self.v_scale = float(c.get('v_scale', 1.0))                             # wheel-speed calibration (true / encoder)
        # offset flag  (range-offset handling, not covered); process noise q_pos/q_vel; range noise r_std; Huber threshold
        self.use_b = bool(c['use_bias']); self.q_pos, self.q_vel = c['q_pos'], c['q_vel']; self.r_std, self.hub = c['r_std'], c['huber_delta']
        # optional room limits and odometry-heading settings
        self.bounds = c.get('bounds'); self.heading = c.get('heading')          # {s, off, r_head} or None
        # build the MCC voter only if the site defines one
        self.voter = Voter(self.A, float(c['voter']['h']), c['voter']['bbox'], c['voter']['p0']) if c.get('voter') else None
        # gain network from the weights; n = state size (5 with the extra range state, else 4)
        self.net = GainNet(weights); self.n = 5 if self.use_b else 4
        # input 12: condition number of the LSE matrix M (anchor layout only), capped at 10; computed once, constant for the site
        M = 2.0 * (self.A[1:] - self.A[0]); self.cond = min(float(np.linalg.cond(M)), 10.0)
        # filter state empty until the first frame; no previous time or fix
        self.x = None; self.t_prev = None; self.lse_prev = None; self.still_n = None   # still_n: unused (kept for old scripts)
        # use the team LSE if the site asks for it, otherwise None (our linear LSE)
        self.site_lse = make_lse(c) if c.get('lse', {}).get('method') in ('team', 'v8') else None   # site 'lse' block: a team LSE
        # unicycle (odometry) motion settings; None selects the constant-velocity filter
        self.uni = c.get('unicycle')                          # odometry motion model: state x, y, heading, speed factor, range bias
        # start heading from the site (degrees -> radians); no previous IMU heading yet
        self.start_heading = math.radians(float(c.get('start', {}).get('heading_deg', 0.0))); self.th_prev = None

    # read-only attribute
    @property
    # current heading estimate
    def est_heading(self):
        """Filter heading [rad]: unicycle mode only (includes start-heading acquisition); None otherwise."""
        # heading is state index 2 in unicycle mode; otherwise no heading estimate
        return float(self.x[2]) if self.uni is not None and self.x is not None else None

    # alternative constructor from file names
    @classmethod
    # load from a site JSON path and a weights .npz path
    def load(cls, site_json, weights_npz, start=None):
        # read both files and call the normal constructor
        return cls(json.load(open(site_json)), dict(np.load(weights_npz)), start)

    # LSE fix for this frame
    def _lse(self, d):
        """LSE fix from bias-corrected ranges d: the site's team LSE (it applies its own bias setting) or our linear LSE."""
        # team LSE takes raw ranges (adds the offsets back), else our linear solve_lse  (range-offset handling, not covered)
        return self.site_lse(d + self.bias) if self.site_lse is not None else solve_lse(d, self.A, self.h)

    # start the constant-velocity filter at position p0
    def _reset(self, p0):
        # with the extra range state  (range-offset handling, not covered)
        if self.use_b:
            # state [x, y, vx, vy, offset] and its start uncertainty  (range-offset handling, not covered)
            self.x = np.array([p0[0], p0[1], 0.0, 0.0, 100.0]); self.P = np.diag([200.0 ** 2, 200.0 ** 2, 50.0 ** 2, 50.0 ** 2, 100.0 ** 2])
        # without it
        else:
            # state [x, y, vx, vy] at rest; 300 mm position and 100 mm/s velocity uncertainty
            self.x = np.array([p0[0], p0[1], 0.0, 0.0]); self.P = np.diag([300.0 ** 2, 300.0 ** 2, 100.0 ** 2, 100.0 ** 2])
        # clear the network memory; previous positions all set to p0
        self.net.h = None; self.p_prev = self.p_prior_prev = self.y_prev = np.array(p0, float)

    # one UWB frame in, position out
    def step(self, t, ranges, v_wheel, heading=None):
        """One UWB epoch -> (x, y) in mm. t [s], ranges [mm] (4 anchors, site order), v_wheel [mm/s], heading [rad] or None."""
        # apply the wheel-speed scale factor
        v_wheel = float(v_wheel) * self.v_scale
        # unicycle mode: hand over to _unicycle_step
        if self.uni is not None: return self._unicycle_step(t, np.asarray(ranges, float), v_wheel, heading)
        # ranges as floats; reliable unless the voter says otherwise
        d = np.asarray(ranges, float); rel = True
        # MCC voting if configured
        if self.voter is not None: d, rel = self.voter.step(d, v_wheel)
        # remove range offsets  (range-offset handling, not covered); short names
        d = d - self.bias; A, h = self.A, self.h
        # LSE fix
        lse = self._lse(d)
        # no fix: reuse the last one (or NaN at the very start)
        if np.isnan(lse[0]): lse = self.lse_prev if self.lse_prev is not None else np.array([np.nan, np.nan])
        # first frame: start the filter at the known start point, else at the LSE fix
        if self.t_prev is None: self._reset(self.start if self.start is not None else lse)
        # time step: 16 ms at start, else measured, limited to 1..100 ms
        dt = 0.016 if self.t_prev is None else float(np.clip(t - self.t_prev, 0.001, 0.1))
        # the 4 quality inputs of the network
        side = side_features(d, lse, A, h, self.cond)
        # predict + network + range update + speed update
        self._forward(d, v_wheel, dt, rel, side)
        # odometry-heading settings
        hd = self.heading
        # only if configured, a heading is given and the robot moves (> 5 mm/s)
        if hd is not None and heading is not None and v_wheel > 5.0:            # odometry velocity vector along the heading
            # heading in room frame = s * IMU heading + offset; Hv picks the velocity states
            th = hd['s'] * heading + hd['off']; Hv = np.zeros((2, self.n)); Hv[0, 2] = Hv[1, 3] = 1.0
            # Kalman gain for a velocity measurement with noise r_head
            Kv = self.P @ Hv.T @ np.linalg.inv(Hv @ self.P @ Hv.T + np.diag([hd['r_head'] ** 2] * 2))
            # correct velocity towards wheel speed along the heading; update covariance
            self.x = self.x + Kv @ (v_wheel * np.array([math.cos(th), math.sin(th)]) - self.x[2:4]); self.P = (np.eye(self.n) - Kv @ Hv) @ self.P
        # remember time and fix for the next frame
        self.t_prev, self.lse_prev = t, lse
        # return a copy of (x, y)
        return self.x[:2].copy()

    # odometry (unicycle) filter step
    def _unicycle_step(self, t, ranges, v_wheel, heading):
        """Odometry motion model. Prediction: x += s*v*dt*cos(th), y += s*v*dt*sin(th), th += change of the IMU heading;
        s (true/encoder speed) and the range bias are states: one shared bias, or one per anchor with unicycle.per_anchor_bias.
        Update: Huber slant-range update scaled by the KalmanNetC gain.
        heading: robot heading [rad] from the IMU (only its increments are used; the start heading comes from the site)."""
        # settings; short names; ranges with offsets removed  (range-offset handling, not covered)
        c = self.uni; A, h = self.A, self.h; d = ranges - self.bias
        # range-offset handling (not covered)
        nb = 0 if not c.get('range_bias', True) else len(A) if c.get('per_anchor_bias') else 1; n = 4 + nb   # range-bias states:
        # range-offset handling (not covered)
        Bm = np.eye(len(A)) if nb > 1 else np.ones((len(A), nb))             # none (range_bias false), per anchor, or one shared;
                                                                             # range i is biased by Bm[i] @ x[4:]
        # LSE fix
        lse = self._lse(d)
        # first frame: set up the state
        if self.x is None:                                    # start at the LSE fix (site start only if there is none yet), or at
            # use start.xy exactly only if the site says the robot is placed there
            fixed = self.start_fixed and self.start is not None   # start.xy when the site says the robot is placed there (start.fixed)
            # start point: start.xy if fixed, else the LSE fix, else start.xy, else the anchor centre
            p0 = self.start if fixed else lse if np.isfinite(lse).all() else (self.start if self.start is not None else self.A.mean(0))
            # state [x, y, heading, speed factor, ...]  (range-offset handling, not covered, for the extra entries)
            # s0 (site unicycle.s0) = start value of the speed factor s = true speed / encoder speed; no unit (thesis 3.7.9).
            # Thesis runs (site_thesis_room0.json): s0 = 0.45, because s learned 0.43-0.47 on the room-0 runs (the encoder read
            # about 2.2x too fast). s at the end of the 3 thesis runs: 0.452 / 0.459 / 0.466 (thesis Ch5), close to the 0.4424
            # the KF/UKF baselines use. Current robot (site_robot.json): s0 = 1.0, the car reports true speed since 2026-11-04.
            # x_0 = start state [x, y, theta, s] (thesis 3.7.8 eq. x_k = [x_k, y_k, theta_k, s_k]^T, ch3_theory.tex line 407):
            # x[0], x[1] = position mm, x[2] = heading rad, x[3] = speed factor s; x[4] = range-offset state (not covered).
            self.x = np.concatenate([[p0[0], p0[1], self.start_heading, c['s0']], np.full(nb, float(c.get('b0', 100.0)))])   # b0: starting range bias [mm]
            # start position uncertainty: start.sd_mm if fixed, else 200 mm
            sd = self.start_sd if fixed else 200.0                # start.sd_mm: how well the robot is placed on start.xy
            # start covariance: position, heading (th0_deg), speed factor (s0_std), extra entries  (range-offset handling, not covered)
            self.P = np.diag([sd ** 2, sd ** 2, math.radians(c['th0_deg']) ** 2, c['s0_std'] ** 2] + [100.0 ** 2] * nb)
            # clear network memory; previous positions = start point
            self.net.h = None; self.p_prev = self.p_prior_prev = self.y_prev = np.array(p0, float)
            # (range-offset handling, not covered); robot has not moved yet
            self.bias_n = np.zeros(nb); self.moved = False
            # remember the first IMU heading so later frames use only its change
            if heading is not None and np.isfinite(heading): self.th_prev = heading
        # no LSE fix: reuse last fix, else the current position
        if np.isnan(lse[0]): lse = self.lse_prev if self.lse_prev is not None else self.x[:2].copy()
        # first frame where the wheels turn faster than STILL_V
        if not self.moved and abs(float(v_wheel)) > STILL_V:  # first wheel motion: start the start-heading check
            # mark as moved
            self.moved = True
            # start-heading check enabled
            if c.get('heading_acquire_mm', 0) > 0:              # check the assumed start heading over the first metres
                # start it: heading, position, distance 0, empty dead-reckoned and LSE lists
                self.acq = dict(th=float(self.x[2]), p=self.x[:2].copy(), dist=0.0, dr=[], ls=[])
        # time step: 50 ms at start, else measured, limited to 1..200 ms; store time
        dt = 0.05 if self.t_prev is None else float(np.clip(t - self.t_prev, 0.001, 0.2)); self.t_prev = t
        # heading change this frame, 0 by default
        dth = 0.0
        # valid IMU heading
        if heading is not None and np.isfinite(heading):
            # change since the last frame, wrapped to -pi..pi
            if self.th_prev is not None: dth = (heading - self.th_prev + math.pi) % (2 * math.pi) - math.pi
            # store for the next frame
            self.th_prev = heading
        # forward wheel speed only (negative -> 0)
        u = max(0.0, float(v_wheel))
        # start-heading check still running: feed it this frame
        if getattr(self, 'acq', None) is not None: self._acquire_heading(c, u, dt, dth, lse)
        # state and cos/sin of its heading
        # x = x_{k-1}: last frame's estimate
        x = self.x; ct, st = math.cos(x[2]), math.sin(x[2])
        # prediction: move s*u*dt along the heading; heading += IMU change, wrapped
        # Wheel speed u and IMU heading change dth enter here, in the prediction (not the network). Wheel and IMU are not
        # weighted against each other: together they form one prediction, which gets the weight 1 - gamma*K in the update.
        # xp = x_{k|k-1} = x_pred: wheel + IMU prediction (thesis 3.7.10 eq. kn_pred)
        xp = x.copy(); xp[0] += x[3] * u * dt * ct; xp[1] += x[3] * u * dt * st; xp[2] = (x[2] + dth + math.pi) % (2 * math.pi) - math.pi
        # Jacobian F of the prediction w.r.t. heading and speed factor
        F = np.eye(n); F[0, 2] = -x[3] * u * dt * st; F[0, 3] = u * dt * ct; F[1, 2] = x[3] * u * dt * ct; F[1, 3] = u * dt * st
        # process noise per state, growing with dt  (range-offset handling, not covered, for the extra entries)
        # How wheel and IMU uncertainty grow the position uncertainty each frame (through F P F^T + Q):
        #   along the heading:  var_along += q_pos^2 dt + (u dt)^2 var_s        (wheel: speed-factor uncertainty)
        #   across the heading: var_cross += q_pos^2 dt + (s u dt)^2 var_theta  (IMU: heading uncertainty)
        # Smaller P (prediction) -> smaller K -> more weight on wheel + IMU. On the 3 thesis runs the prediction sigma is ~36 mm.
        Q = np.diag([c['q_pos'] ** 2 * dt, c['q_pos'] ** 2 * dt, math.radians(c['q_th_deg']) ** 2 * dt, c['q_s'] ** 2 * dt] + [float(c.get('q_b', 0.2)) ** 2 * dt] * nb)   # q_b: range-bias random walk [mm/sqrt(s)]
        # predicted covariance; predicted position
        P = F @ self.P @ F.T + Q; p_prior = xp[:2].copy()
        # inputs 9-12: the 4 quality inputs of this frame's LSE fix
        side = side_features(d, lse, A, h, self.cond)
        # The 12 network inputs f_k (same order and scaling as training lines f1..f4 + side_feats).
        # Notation: y_k = LSE fix this frame, y_{k-1} = LSE fix last frame (self.y_prev),
        # p_{k|k-1} = predicted position this frame (p_prior), p_{k-1|k-1} = updated position last frame (self.p_prev),
        # p_{k-1|k-2} = predicted position last frame (self.p_prior_prev). All in mm; each input is an (x, y) pair.
        #
        # Inputs 1-2  (y_k - y_{k-1}) / 300, clipped to [-3, 3]: how far the LSE fix jumped since the last frame.
        #     Normal driving moves a few mm per frame (input near 0.0x); a jump of 300 mm gives 1; the clip caps it at 900 mm.
        #     Large values mean a noisy or jumping measurement, independent of the filter.
        # Inputs 3-4  (y_k - p_{k|k-1}) / 500, clipped: the position innovation, i.e. how far the measurement is from
        #     where the motion model expects the robot. Large values mean either a bad measurement (multipath)
        #     or a wrong prediction (e.g. a turn the model has not followed yet). Clip caps it at 1500 mm.
        # Inputs 5-6  (p_{k|k-1} - p_{k-1|k-1}) / 300, clipped: the motion predicted for this step
        #     (here s * v * dt along the heading). Tells the network how fast and in which direction the robot moves.
        # Inputs 7-8  (p_{k|k-1} - p_{k-1|k-2}) / 500, clipped: change between consecutive predictions.
        #     It equals (p_{k|k-1} - p_{k-1|k-1}) + (p_{k-1|k-1} - p_{k-1|k-2}) = this step's motion + last frame's
        #     measurement correction, so it shows how much the filter had to correct itself last frame.
        # Inputs 9-12 come from side_features() (see there): fix valid, residual RMS, agreement score, anchor geometry.
        #
        # Thesis: eq. (3.48) and the paragraph after it (3.7.11) give this explanation; Ch6 lists inputs 5-8 being near 0.
        # Why /300 and /500 (and the +-3 clip):
        #   What the division does: it turns a distance in mm into a plain number the network can use. /300 means
        #   300 mm becomes 1.0; /500 means 500 mm becomes 1.0. Neural networks train and work best when inputs sit
        #   roughly between -1 and +1: the first layer is weights x input, and the GRU after it uses sigmoid and tanh
        #   gates that go flat (saturate) for large values. Raw mm values (hundreds or thousands) would push them flat.
        #   Where the numbers come from: they were set by hand in train_knetc_multitraj.py with the note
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
        # When the LSE has no fix, y_k is the last fix, so inputs 1-2 are 0 and input 9 is 0.
        # Wheel and IMU reach the network only through p_prior (inputs 3-8); no input is wheel speed or heading itself.
        # In training the prediction was constant-velocity, so the network never saw odometry-based predictions.
        f = np.concatenate([np.clip((lse - self.y_prev) / 300, -3, 3), np.clip((lse - p_prior) / 500, -3, 3), np.clip((p_prior - self.p_prev) / 300, -3, 3),
                            np.clip((p_prior - self.p_prior_prev) / 500, -3, 3), side]).astype(np.float32)
        # gamma = mean of the 4 network outputs (or 1 if the network is switched off). The network keeps its GRU memory
        # between frames, so gamma depends on the history of the inputs, not only this frame. In training, gamma was the
        # mean over the anchors that passed the gate; here it is the mean of all 4 outputs.
        # only the mean of the 4 outputs is used; the 4 values are not per-anchor gains (thesis eq. 3.49 and Ch6).
        # On the 3 thesis runs gamma averaged 0.95 (5th / 95th percentile 0.89 / 1.30).
        gamma = float(np.mean(self.net.step(f))) if c.get('use_gamma', True) else 1.0
        # predicted slant range to each anchor, innovation (measured - predicted), and the 1200 mm gate  (range-offset handling, not covered, inside)
        dx = xp[0] - A[:, 0]; dy = xp[1] - A[:, 1]; ds = np.sqrt(dx * dx + dy * dy + h * h); inn = d - (ds + Bm @ xp[4:]); vm = np.abs(inn) < c.get('gate', 1200.0)
        # update only if some range passes the gate and the LSE fix is valid
        if vm.any() and side[0] > 0.5:
            # H: derivative of each range w.r.t. x, y  (range-offset handling, not covered, for columns 4+); keep gated rows
            H = np.zeros((len(A), n)); H[:, 0] = dx / ds; H[:, 1] = dy / ds; H[:, 4:] = Bm; Hv, iv = H[vm], inn[vm]
            # Huber: ranges with innovation above c['huber'] get larger noise, in proportion
            # UWB noise per range: R_i = r_std^2 (250^2), and R_i = 250^2 * |nu_i| / huber (60 mm) when |nu_i| > 60 mm (Huber).
            Rd = np.full(len(iv), self.r_std ** 2); big = np.abs(iv) > c['huber']; Rd[big] *= np.abs(iv[big]) / c['huber']
            # Kalman gain times gamma; state and covariance update
            # How gamma sets the trust (thesis 3.7.12). Update as a weighted average:
            #   x = (I - gamma K H) x_pred + gamma K (ranges)      weight on wheel + IMU: I - gamma K H;  weight on UWB: gamma K H
            #   one axis: W_UWB = gamma P/(P + R_eff),  W_odo = 1 - W_UWB = (R_eff + (1 - gamma) P)/(P + R_eff)
            #   dW_UWB/dgamma = K > 0: lower gamma -> less UWB, more wheel + IMU; gamma -> 0 = dead reckoning; gamma = 1 = Kalman.
            #   Same as an inflated UWB noise: R_eff' = (P + R)/gamma - P (gamma < 1 -> R_eff' > R).
            #   Steady state: P ~ sqrt(Q R_eff), so W_UWB ~ gamma sqrt(Q / R_eff).
            # Measured on the 3 thesis runs (moving frames, gamma K H from the filter's matrices): W_UWB median 0.026-0.028
            # (5-95 %: 0.021-0.038), i.e. ~97 % of each update comes from wheel + IMU; UWB closes a gap in ~37 frames (~1.9 s).
            # gamma > 1: more weight on UWB than Kalman (faster in turns, follows UWB noise more). Overshoot past the
            # measurement needs gamma K > 1 (K > 0.645 at gamma 1.55); not reached in practice, not prevented in code.
            # P = (I - gamma K H) P is the optimal covariance only at gamma = 1; with gamma != 1 the stated P is approximate.
            # Effect on results (evaluation/multi_run.py, 3 thesis runs): with network RMSE 57.8 mm, gamma fixed at 1 58.7 mm;
            # the network adds ~1 mm. gamma changes only the position/heading/speed-factor estimate; it does not steer the
            # robot (driving is manual from the web page).
            # x_k = x_{k|k-1} + gamma K nu (thesis 3.7.12 eq. kn_upd, ch3_theory.tex line 473; K here already includes * gamma).
            # After this line xp holds x_k. The weighted-average form above is the same update rewritten (not in the thesis).
            K = P @ Hv.T @ np.linalg.inv(Hv @ P @ Hv.T + np.diag(Rd)) * gamma; xp = xp + K @ iv; P = (np.eye(n) - K @ Hv) @ P
        # wrap heading; keep speed factor within 0.1..3.0
        # speed factor s kept within [0.1, 3] (thesis 3.7.12, end of the update step)
        xp[2] = (xp[2] + math.pi) % (2 * math.pi) - math.pi; xp[3] = float(np.clip(xp[3], 0.1, 3.0))
        # clip position to the room limits if set
        if self.bounds is not None: xp[0] = np.clip(xp[0], *self.bounds[0]); xp[1] = np.clip(xp[1], *self.bounds[1])
        # remember for the next frame's inputs: p_prior -> p_{k-1|k-2} (inputs 7-8), updated position -> p_{k-1|k-1}
        # (inputs 5-6), LSE fix -> y_{k-1} (inputs 1-2)
        self.p_prior_prev, self.p_prev, self.y_prev, self.lse_prev = p_prior, xp[:2].copy(), lse.copy(), lse
        # store new state and covariance
        # store x_k and P_k for the next frame
        self.x, self.P = xp, P
        # return a copy of (x, y)
        # output the position part (x_k, y_k) of x_k
        return xp[:2].copy()

    # start-heading check (see docstring)
    def _acquire_heading(self, c, u, dt, dth, lse):
        """Start-heading check (unicycle.heading_acquire_mm > 0): dead-reckon the first heading_acquire_mm of wheel travel
        from the assumed start heading (s0, IMU heading increments) and record the LSE fixes; then the rotation that best
        maps the dead-reckoned path onto the LSE fixes (2D Procrustes on the centred paths) is the start-heading error.
        If the filter's heading still differs from the measured one by more than heading_acquire_min_deg, the heading is
        set to it and the position moved to the rotated dead-reckoned end point in the LSE frame. Lets the robot start at any corner / facing any way; causal."""
        # add IMU heading change; distance travelled this frame using s0
        a = self.acq; a['th'] += dth; step = float(c['s0']) * u * dt
        # dead-reckon the position; add to total distance
        a['p'] = a['p'] + step * np.array([math.cos(a['th']), math.sin(a['th'])]); a['dist'] += step
        # record dead-reckoned point and LSE fix when the fix is valid
        if np.isfinite(lse).all(): a['dr'].append(a['p'].copy()); a['ls'].append(np.asarray(lse, float).copy())
        # not far enough yet: wait
        if a['dist'] < float(c['heading_acquire_mm']): return
        # check done (runs once); arrays of the two paths
        self.acq = None; D = np.array(a['dr']); L = np.array(a['ls'])
        # fewer than 10 points: not enough to decide
        if len(D) < 10: return
        # centre both paths on their means
        D0, L0 = D - D.mean(0), L - L.mean(0)
        # best rotation from dead-reckoned to LSE path (2D Procrustes: atan2 of cross over dot sums)
        delta = math.atan2(float(np.sum(D0[:, 0] * L0[:, 1] - D0[:, 1] * L0[:, 0])), float(np.sum(D0 * L0)))
        target = a['th'] + delta                                 # measured heading now; the filter may already be close to it
        # store the measured error in degrees; difference to the filter heading, wrapped
        self.heading_delta = math.degrees(delta); off = (target - self.x[2] + math.pi) % (2 * math.pi) - math.pi
        # below the threshold (default 45 deg): leave the filter as it is
        if abs(math.degrees(off)) < float(c.get('heading_acquire_min_deg', 45.0)): return
        # rotation matrix by delta
        R = np.array([[math.cos(delta), -math.sin(delta)], [math.sin(delta), math.cos(delta)]])
        # set heading; move position to the rotated end point placed in the LSE frame; store the correction
        self.x[2] = (target + math.pi) % (2 * math.pi) - math.pi; self.x[:2] = L.mean(0) + R @ (D[-1] - D.mean(0)); self.heading_fixed = math.degrees(off)
        # reset uncertainty of x, y (150 mm) and heading (10 deg), clearing their correlations
        for i, sd in ((0, 150.0), (1, 150.0), (2, math.radians(10.0))): self.P[i, :] = self.P[:, i] = 0.0; self.P[i, i] = sd ** 2

    # constant-velocity filter step (used when no unicycle block is set)
    def _forward(self, d, v_wheel, dt, rel, side):
        """sensor_fusion.SensorFusionKalmanNet.step_forward (lag 0)."""
        # state size; time step limited to 1..100 ms; forward wheel speed
        n = self.n; dt = float(np.clip(dt, 0.001, 0.1)); vt = float(max(0.0, v_wheel))
        # constant-velocity model: position += velocity * dt
        F = np.eye(n); F[0, 2] = F[1, 3] = dt
        # process noise per state  (range-offset handling, not covered, for the 5th entry)
        q = [self.q_pos ** 2 * dt, self.q_pos ** 2 * dt, self.q_vel ** 2 * dt, self.q_vel ** 2 * dt] + ([0.2 ** 2 * dt] if self.use_b else [])
        # predicted state and covariance; predicted position
        x_p = F @ self.x; P_p = F @ self.P @ F.T + np.diag(q); p_prior = x_p[:2].copy()
        # LSE fix
        lse = self._lse(d)
        # no fix: use the prediction instead
        if np.any(np.isnan(lse)): lse = p_prior.copy()
        # the 12 network inputs, same definitions as in _unicycle_step (see the explanation there); here the prediction
        # is the constant-velocity model, so inputs 5-6 = velocity * dt. When there is no fix, y_k = prediction (inputs 3-4 = 0)
        f = np.concatenate([np.clip((lse - self.y_prev) / 300.0, -3, 3), np.clip((lse - p_prior) / 500.0, -3, 3),
                            np.clip((x_p[:2] - self.p_prev) / 300.0, -3, 3), np.clip((x_p[:2] - self.p_prior_prev) / 500.0, -3, 3), side]).astype(np.float32)
        # gamma = mean of the 4 network outputs
        gamma = float(np.mean(self.net.step(f)))
        # start from the prediction
        x, P = x_p.copy(), P_p.copy()
        # update only if the voter marked the ranges reliable and the LSE fix is valid
        if rel and side[0] > 0.5:
            # vectors to anchors; 2D range (+1e-6 against divide by zero); slant range
            dx = x[0] - self.A[:, 0]; dy = x[1] - self.A[:, 1]; dg = np.sqrt(dx * dx + dy * dy) + 1e-6; ds = np.sqrt(dg ** 2 + self.h ** 2)
            # predicted ranges  (range-offset handling, not covered); H = derivative of range w.r.t. x, y
            hz = ds + (x[4] if self.use_b else 0.0); H = np.zeros((4, n)); H[:, 0] = dx / ds; H[:, 1] = dy / ds
            # range-offset handling (not covered)
            if self.use_b: H[:, 4] = 1.0
            # innovation per range; gate at 1200 mm
            inn = d - hz; v = np.abs(inn) < 1200.0
            # at least one range passes
            if v.any():
                # keep gated rows; range noise r_std^2; mark large innovations
                Hv, iv = H[v], inn[v]; R = np.full(len(iv), self.r_std ** 2); big = np.abs(iv) > self.hub
                # Huber: larger noise for them, in proportion to the innovation
                R[big] = self.r_std ** 2 * (np.abs(iv[big]) / self.hub)
                # Kalman gain times gamma
                K = P @ Hv.T @ np.linalg.inv(Hv @ P @ Hv.T + np.diag(R)) * gamma
                # state and covariance update
                x = x + K @ iv; P = (np.eye(n) - K @ Hv) @ P
        # robot (nearly) still: wheel speed below 5 mm/s
        if vt < 5.0:
            # measurement matrix picks vx, vy
            Hz = np.zeros((2, n)); Hz[0, 2] = Hz[1, 3] = 1.0
            # zero-velocity update with 5 mm/s noise
            Kz = P @ Hz.T @ np.linalg.inv(Hz @ P @ Hz.T + np.diag([25.0, 25.0])); x = x + Kz @ (-x[2:4]); P = (np.eye(n) - Kz @ Hz) @ P
        # robot moving
        else:
            # current speed from the velocity state
            sp = math.sqrt(x[2] ** 2 + x[3] ** 2)
            # only if the speed is above 10 mm/s (direction defined)
            if sp > 10.0:
                # measurement = speed along the current velocity direction
                Hs = np.zeros((1, n)); Hs[0, 2], Hs[0, 3] = x[2] / sp, x[3] / sp
                # speed update towards the wheel speed (20 mm/s noise)
                Ks = P @ Hs.T @ np.linalg.inv(Hs @ P @ Hs.T + np.array([[400.0]])); x = x + (Ks @ np.array([vt - sp])).ravel(); P = (np.eye(n) - Ks @ Hs) @ P
        # room limits set
        if self.bounds is not None:
            # clip x and y
            x[0] = np.clip(x[0], *self.bounds[0]); x[1] = np.clip(x[1], *self.bounds[1])
        # remember prior (inputs 7-8), updated position (inputs 5-6), fix (inputs 1-2) for the next frame; store state and covariance
        self.p_prior_prev, self.p_prev, self.y_prev = p_prior, x[:2].copy(), lse.copy(); self.x, self.P = x, P
