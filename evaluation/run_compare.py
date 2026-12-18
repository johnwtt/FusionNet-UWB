#!/usr/bin/env python3
"""Thesis comparison: LSE, KF (SF-KF), UKF (SF-UKF) from the team's realtime_mccV5.py (code and parameters unchanged)
versus our KalmanNet pipeline (deploy_rpi/uwb_pipeline.py with the deployed site file), replayed causally on the same runs.
Every method is fed the logged anchor messages in order; all are scored at the same frame instants (the message that
completes a 4-anchor frame). Error = distance from the estimate to the reference route (cross-track), as in the team thesis.
For KF/UKF the odometry convention (theta sign, speed scale) is picked per scenario from {-1,+1} x {0.4424, 1.0} on the
first two runs (most favourable to the baselines), then fixed for the scenario.

  python3 run_compare.py TEAMCODE_DIR OUT_DIR"""
# import path, files, JSON, radians, timing, copies, CSV reader
import sys, os, json, math, time, copy, csv
# process pool to replay runs in parallel
from multiprocessing import Pool
# numpy maths
import numpy as np
# this folder; pipeline/ folder (made importable)
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(os.path.dirname(HERE), 'pipeline'); sys.path.insert(0, ROOT)
# our filter
from uwb_pipeline import Pipeline
# team code folder and output folder from the command line; team code importable
TEAM, OUT = sys.argv[1], sys.argv[2]; sys.path.insert(0, TEAM)
# the team's real-time LSE/KF/UKF code, unchanged
import realtime_mccV5 as team
# anchor ids; 80 ms window for a complete frame
IDS = ['0x1001', '0x1002', '0x1003', '0x1004']; WIN = 0.08
# path helper for the team's logged runs
R = lambda p: os.path.join(ROOT, 'runs_from_pi/team', p)
# scenarios: site file, title, run files
SCEN = {
 # room A, line of sight
 'A_los': dict(site='site_robot.json', title='Phòng A, LOS', files=[R('live/' + f) for f in (
   'aimm2_realtime_204517.csv', 'result_SF-MCCUKF_204224.csv', 'result_SF-MCCUKF_203640.csv', 'aimm2_realtime_203206.csv', 'result_SF-MCCUKF_202902.csv',
   'lse3_realtime_202542.csv', 'result_SF-MCCUKF_202251.csv', 'result_GUKF_210615.csv', 'result_GUKF_205337.csv', 'result_MCCUKF_203911.csv')]),
 # room B, line of sight
 'B_los': dict(site='site_robot_1104.json', title='Phòng B, LOS', files=[R('new_1104/' + f) for f in (
   'aimm_test.csv', 'aimm1_test.csv', 'aimm2_test.csv', 'aimm3_test.csv', 'aimmtest.csv', 'eimm1_test.csv', 'ekf1_test.csv', 'ekf2_test.csv',
   'lse_test.csv', 'lse1_test.csv', 'lse2_test.csv', 'lse3_test.csv', 'lse4_test.csv')]),
 # room A with a disturbed anchor
 'A_int': dict(site='site_robot.json', title='Phòng A, anchor bị nhiễu', files=[R('new_1104/' + f) for f in (
   'result_SF-UKF.csv', 'result_SF-MCCUKF_latest.csv', 'lse_realtime_20261104_200805.csv', 'shot_run.csv')]),
}

# read one team log
def load(path):
    # all CSV rows
    rows = list(csv.DictReader(open(path, newline='')))
    # anchor messages
    msg = []
    # every row
    for r in rows:
        # (time, anchor, range, speed, heading); skip broken rows
        try: msg.append((float(r['timestamp']), r['anchor_id'].strip().lower(), float(r['range_raw_3d']), float(r['robot_v']), float(r['robot_deg'])))
        except (KeyError, ValueError): continue
    # frames and the newest range per anchor
    frames, slots = [], {}
    # every message
    for k, (t, a, rg, v, dg) in enumerate(msg):
        # skip unknown anchors
        if a not in IDS: continue
        # store its range and time
        slots[a] = (rg, t)
        # all 4 anchors present
        if len(slots) == 4:
            # within 80 ms: one frame (index of the completing message, time, ranges, speed, heading)
            if t - min(s[1] for s in slots.values()) <= WIN: frames.append((k, t, [slots[i][0] for i in IDS], v, dg))
            # start collecting the next frame
            slots = {}
    # return messages and frames
    return msg, frames

# cross-track error of each point P to route Rt
def route_err(P, Rt):
    # points as floats; best distance so far
    P = np.asarray(P, float); best = np.full(len(P), np.inf)
    # every route leg
    for a, c in zip(Rt[:-1], Rt[1:]):
        # project on the leg (clamped), keep the smallest distance
        s = c - a; u = np.clip(((P - a) @ s) / (s @ s), 0, 1); best = np.minimum(best, np.linalg.norm(P - (a + u[:, None] * s), axis=1))
    # return the errors
    return best

# replay one team method on one run
def run_team(algo, msg, frames, site, ts, vs):
    # anchor id -> position
    anchors = {i: np.array(a, float) for i, a in zip(IDS, site['anchors'])}
    # team tracker with height 1200 mm and the given heading sign and speed scale
    tr = team.RealtimeTracker(algo, anchors, anchor_height=1200.0, theta_sign=ts, theta_offset=0.0, v_scale=vs)
    # message index -> frame index; output positions; step times
    want = {f[0]: j for j, f in enumerate(frames)}; out = np.full((len(frames), 2), np.nan); dts = []
    # every message
    for k, (t, a, rg, v, dg) in enumerate(msg):
        # skip unknown anchors
        if a not in anchors: continue
        # feed the message; keep its position; time it
        t0 = time.perf_counter(); pos = tr.process_measurement(t, a, rg, v, dg)[0]; dts.append(time.perf_counter() - t0)
        # at frame-completing messages, store a valid position
        if k in want and tr.initialized and np.isfinite(pos).all(): out[want[k]] = pos
    # positions and step times
    return out, np.array(dts)

# replay our filter on one run
def run_ours(frames, site):
    # filter with the deployed weights; output; step times
    p = Pipeline(site, dict(np.load(os.path.join(ROOT, 'kalmannet_c.npz')))); out = np.zeros((len(frames), 2)); dts = []; gam = []
    # every frame
    for j, (k, t, d, v, dg) in enumerate(frames):
        # one step; time it
        t0 = time.perf_counter(); out[j] = p.step(t, d, v, math.radians(dg)); dts.append(time.perf_counter() - t0)
    # positions and step times
    return out, np.array(dts)

# lag in samples: shift (-40..40) that best aligns P with L
def lag(P, L):
    # frames finite in both, away from the ends
    ok = np.isfinite(P).all(1) & np.isfinite(L).all(1); idx = np.where(ok)[0]; idx = idx[(idx > 40) & (idx < len(P) - 41)]
    # too few: 0
    if len(idx) < 50: return 0
    # shift with the smallest mean distance
    return min(range(-40, 41), key=lambda q: np.nanmean(np.linalg.norm(P[idx] - L[idx - q], axis=1)))

# one replay job (for the pool)
def one(job):
    # run file, site, method, heading sign, speed scale
    path, site_file, algo, ts, vs = job
    # load site and run
    site = json.load(open(os.path.join(ROOT, site_file))); msg, frames = load(path)
    # ours
    if algo == 'KalmanNet': P, dts = run_ours(frames, site)
    # team method
    else: P, dts = run_team(algo, msg, frames, site, ts, vs)
    # job, positions, step times, frame times
    return job, P, dts, np.array([f[1] for f in frames])

# run only when started as a program
if __name__ == '__main__':
    # output folder; 4 worker processes; best conventions
    os.makedirs(OUT, exist_ok=True); pool = Pool(4); conv = {}
    # 
    for sk, sc in SCEN.items():                                   # odometry convention for KF / UKF, from the first two runs
        # jobs: first 2 runs x KF/UKF x heading sign x speed scale
        jobs = [(f, sc['site'], a, ts, vs) for f in sc['files'][:2] for a in ('SF-KF', 'SF-UKF') for ts in (-1.0, 1.0) for vs in (0.4424, 1.0)]
        # scores per (method, sign, scale)
        score = {}
        # run the jobs
        for job, P, _, _ in pool.map(one, jobs):
            # route of the site; cross-track errors
            Rt = np.array(json.load(open(os.path.join(ROOT, job[1])))['route']); e = route_err(P[np.isfinite(P).all(1)], Rt)
            # add this run's RMSE
            score.setdefault((job[2], job[3], job[4]), []).append(float(np.sqrt(np.mean(e ** 2))))
        # for KF and UKF
        for a in ('SF-KF', 'SF-UKF'):
            # convention with the lowest mean RMSE
            best = min((k for k in score if k[0] == a), key=lambda k: np.mean(score[k])); conv[(sk, a)] = best[1:]
            # print it and all scores
            print(sk, a, 'convention theta_sign %+.0f v_scale %.4f' % best[1:], {f'{k[1]:+.0f}/{k[2]}': round(np.mean(v)) for k, v in score.items() if k[0] == a}, flush=True)
    # results; full job list
    res = {}; jobs = []
    # every scenario
    for sk, sc in SCEN.items():
        # every run file
        for f in sc['files']:
            # LSE
            jobs.append((f, sc['site'], 'LSE', -1.0, 1.0))
            # KF and UKF with their chosen convention
            for a in ('SF-KF', 'SF-UKF'): jobs.append((f, sc['site'], a, *conv[(sk, a)]))
            # ours
            jobs.append((f, sc['site'], 'KalmanNet', 0, 0))
    # store of results
    store = {}
    # run all jobs
    for job, P, dts, t in pool.map(one, jobs):
        # find the scenario; run name without .csv
        sk = next(k for k, s in SCEN.items() if job[0] in s['files']); run = os.path.basename(job[0])[:-4]
        # store positions, step times, frame times
        store[(sk, run, job[2])] = (P, dts, t)
    # display names
    NAME = {'LSE': 'LSE', 'SF-KF': 'KF', 'SF-UKF': 'UKF', 'KalmanNet': 'KalmanNet'}
    # arrays to save; summary
    npz = {}; summary = {}
    # every scenario
    for sk, sc in SCEN.items():
        # its route; summary entry with title and conventions
        Rt = np.array(json.load(open(os.path.join(ROOT, sc['site'])))['route']); summary[sk] = dict(title=sc['title'], runs={}, pooled={}, conv={NAME[a]: conv[(sk, a)] for a in ('SF-KF', 'SF-UKF')})
        # pooled errors per method
        pooled = {m: [] for m in NAME.values()}
        # every run
        for f in sc['files']:
            # run name; LSE track (for lag); per-run results
            run = os.path.basename(f)[:-4]; L = store[(sk, run, 'LSE')][0]; rr = {}
            # every method
            for a, m in NAME.items():
                # errors of finite points; add to pool
                P, dts, t = store[(sk, run, a)]; ok = np.isfinite(P).all(1); e = route_err(P[ok], Rt); pooled[m].append(e)
                # statistics: RMSE, mean, std, median, 95th percentile,
                rr[m] = dict(rmse=float(np.sqrt(np.mean(e ** 2))), mean=float(e.mean()), std=float(e.std()), p50=float(np.percentile(e, 50)), p95=float(np.percentile(e, 95)),
                             # max, lag, step time mean/max, count, share valid
                             max=float(e.max()), lag=int(lag(P, L)), ms_mean=float(dts.mean() * 1e3), ms_max=float(dts.max() * 1e3), n=int(ok.sum()), valid=float(ok.mean()))
                # save track and frame times
                npz[f'{sk}__{run}__{m}'] = P.astype(np.float32); npz[f'{sk}__{run}__t'] = t
            # store per-run results
            summary[sk]['runs'][run] = rr
            # print RMSE/lag per method
            print(sk, run, ' '.join(f"{m} {rr[m]['rmse']:.0f}/{rr[m]['lag']}" for m in NAME.values()), flush=True)
        # pooled per method
        for m, es in pooled.items():
            # joined errors (saved)
            e = np.concatenate(es); npz[f'{sk}__ERR__{m}'] = e.astype(np.float32)
            # per-run RMSEs
            rm = [summary[sk]['runs'][r][m]['rmse'] for r in summary[sk]['runs']]
            # pooled RMSE, mean, std, median,
            summary[sk]['pooled'][m] = dict(rmse=float(np.sqrt(np.mean(e ** 2))), mean=float(e.mean()), std=float(e.std()), p50=float(np.percentile(e, 50)),
                # 95th percentile, max, mean and std of per-run RMSE,
                p95=float(np.percentile(e, 95)), max=float(e.max()), rmse_run_mean=float(np.mean(rm)), rmse_run_std=float(np.std(rm)),
                # mean lag,
                lag_mean=float(np.mean([summary[sk]['runs'][r][m]['lag'] for r in summary[sk]['runs']])),
                # mean and max step time
                ms_mean=float(np.mean([summary[sk]['runs'][r][m]['ms_mean'] for r in summary[sk]['runs']])), ms_max=float(np.max([summary[sk]['runs'][r][m]['ms_max'] for r in summary[sk]['runs']])))
    # write trajectories.npz and summary.json
    np.savez_compressed(os.path.join(OUT, 'trajectories.npz'), **npz); json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1, default=float)
    # print pooled RMSE per scenario
    for sk in SCEN: print(sk, {m: round(v['rmse']) for m, v in summary[sk]['pooled'].items()})
