#!/usr/bin/env python3
"""Chapter V analysis on three room-0 (G2 hall) robot_server runs: metrics of LSE / KF / UKF / KalmanNet pooled over the runs and
per run, ablation of the KalmanNet pipeline, gamma statistics, and the thesis figures (PDF).
KF / UKF / LSE: the team's realtime_mccV5.py, fed each logged frame as four anchor messages; the KF/UKF odometry convention is
picked from {-1,+1} x {0.4424, 1.0} by lowest mean RMSE over the runs. KalmanNet: uwb_pipeline.py with site_thesis_room0.json."""
# import path, files, JSON, radians, deep copies of the site
import sys, os, json, math, copy
# numpy maths
import numpy as np
# matplotlib without a screen (writes files only)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
# this folder and fusionnet/; make pipeline/ and evaluation/ importable
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, os.path.join(ROOT, 'pipeline')); sys.path.insert(0, HERE)
# arguments that run_compare.py reads at import: team code folder and output folder
sys.argv = ['run_compare.py', os.path.join(HERE, 'baselines'), os.path.join(ROOT, 'results/metrics')]
# comparison helpers (team methods, route error, lag)
import run_compare as rc
# log loader
from multi_load import load_server
# our filter
from uwb_pipeline import Pipeline
# the three Chapter V runs
RUNS = ['20261101_193515', '20261102_201404', '20261102_203930']
# thesis site file; its route and anchors
SITE = json.load(open(os.path.join(ROOT, 'pipeline/site_thesis_room0.json'))); Rt = np.array(SITE['route'], float); A = np.array(SITE['anchors'])
# output folders; deployed network weights
FIG = os.path.join(ROOT, 'results/figures'); OUT = os.path.join(ROOT, 'results/metrics'); W = dict(np.load(os.path.join(ROOT, 'models/kalmannet_c.npz')))
# method display names; list of methods
NAME = {'LSE': 'LSE', 'SF-KF': 'KF', 'SF-UKF': 'UKF', 'FusionNet': 'FusionNet'}; M = list(NAME.values())
# load the three run logs
data = {r: load_server(os.path.join(ROOT, f'datasets/robot_runs/room0_g2_1to5nov/{r}_server_raw.txt')) for r in RUNS}
# err(): cross-track error of finite points; rmse(): its root mean square
err = lambda P: rc.route_err(P[np.isfinite(P).all(1)], Rt); rmse = lambda P: float(np.sqrt(np.mean(err(P) ** 2)))
# ---- KF / UKF odometry convention (most favourable to the baselines)
# LSE has no odometry convention
conv = {'LSE': (-1.0, 1.0)}
# for KF and UKF
for a in ('SF-KF', 'SF-UKF'):
    # RMSE averaged over runs for each heading sign (-1/+1) and speed scale (0.4424/1.0)
    sc = {(ts, vs): np.mean([rmse(rc.run_team(a, *data[r], SITE, ts, vs)[0]) for r in RUNS]) for ts in (-1.0, 1.0) for vs in (0.4424, 1.0)}
    # keep the best pair; print all scores
    conv[a] = min(sc, key=sc.get); print(a, {f'{k[0]:+.0f}/{k[1]}': round(v, 1) for k, v in sc.items()}, '->', conv[a], flush=True)
# replay our filter on run r, optionally with changed unicycle settings, a fixed start, or a gamma hook
def ours(r, mod_uni=None, fixed_start=False, hook=None):
    # own copy of the site so changes do not leak
    s = copy.deepcopy(SITE)
    # apply changed unicycle settings
    if mod_uni: s['unicycle'].update(mod_uni)
    # new filter; frames of the run; output array
    p = Pipeline(s, W); frames = data[r][1]; out = np.zeros((len(frames), 2))
    # wrap the network step so hook() sees each output
    if hook: orig = p.net.step; p.net.step = lambda f: hook(orig(f))
    # every frame
    for j, (k, tt, dd, v, dg) in enumerate(frames):
        # fixed-start variant, first frame
        if fixed_start and p.x is None:
            # step once, then put the position on start.xy; store it; next frame
            p.step(tt, dd, v, math.radians(dg)); p.x[:2] = s['start']['xy']; p.still_n = None; out[j] = p.x[:2]; continue
        # normal step
        out[j] = p.step(tt, dd, v, math.radians(dg))
    # positions and the filter
    return out, p
# trajectories, step times, frame times
traj, dts, times = {}, {}, {}
# every run
for r in RUNS:
    # messages, frames, frame times
    msg, fr = data[r]; times[r] = np.array([f[1] for f in fr])
    # LSE, KF, UKF from the team code with their best convention
    for a in ('LSE', 'SF-KF', 'SF-UKF'): traj[r, NAME[a]], dts[r, NAME[a]] = rc.run_team(a, msg, fr, SITE, *conv[a])
    # our filter
    traj[r, 'FusionNet'], dts[r, 'FusionNet'] = rc.run_ours(fr, SITE)
# error statistics: RMSE, mean, median, 95th percentile, max,
def stats(e): return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mean=float(e.mean()), p50=float(np.percentile(e, 50)), p95=float(np.percentile(e, 95)), max=float(e.max()),
                          # std, and share of frames under 50/100/200 mm
                          std=float(e.std()), f05=float(np.mean(e < 50)), f10=float(np.mean(e < 100)), f20=float(np.mean(e < 200)))
# per run and method: statistics and lag vs LSE
per_run = {r: {m: dict(stats(err(traj[r, m])), lag=int(rc.lag(traj[r, m], traj[r, 'LSE']))) for m in M} for r in RUNS}
# all runs' errors joined per method
errs = {m: np.concatenate([err(traj[r, m]) for r in RUNS]) for m in M}
# pooled statistics, mean lag, RMSE of each run
pooled = {m: dict(stats(errs[m]), lag_mean=float(np.mean([per_run[r][m]['lag'] for r in RUNS])), rmse_runs=[per_run[r][m]['rmse'] for r in RUNS]) for m in M}
# step time per method: mean, 99th percentile,
timing = {m: dict(ms_mean=float(np.concatenate([dts[r, m] for r in RUNS]).mean() * 1e3), ms_p99=float(np.percentile(np.concatenate([dts[r, m] for r in RUNS]), 99) * 1e3),
                  # max (ms), and number of steps
                  ms_max=float(np.concatenate([dts[r, m] for r in RUNS]).max() * 1e3), steps=int(sum(len(dts[r, m]) for r in RUNS))) for m in M}
# per-point: distance, nearest route leg, signed side
def legs_of(P):
    # finite points; best distance, its leg, its sign; route centre
    P = P[np.isfinite(P).all(1)]; best = np.full(len(P), np.inf); seg = np.zeros(len(P), int); sgn = np.zeros(len(P)); cen = Rt[:-1].mean(0)
    # every leg
    for j, (a, c) in enumerate(zip(Rt[:-1], Rt[1:])):
        # projection on the leg and distance
        sv = c - a; u = np.clip(((P - a) @ sv) / (sv @ sv), 0, 1); q = a + u[:, None] * sv; d = np.linalg.norm(P - q, axis=1)
        # leg normal pointing to the route centre
        nrm = np.array([-sv[1], sv[0]]) / np.linalg.norm(sv); nrm = nrm if (cen - a) @ nrm > 0 else -nrm
        # keep the nearest leg; signed offset (+ = inside)
        mm = d < best; best[mm] = d[mm]; seg[mm] = j; sgn[mm] = ((P - q) @ nrm)[mm]
    # return them
    return best, seg, sgn
# per-leg results
legs = {}
# every method
for m in M:
    # join all runs
    B, S_, G = [np.concatenate(x) for x in zip(*[legs_of(traj[r, m]) for r in RUNS])]
    # per leg: RMSE and median signed offset
    legs[m] = [dict(rmse=float(np.sqrt(np.mean(B[S_ == j] ** 2))), offset=float(np.median(G[S_ == j]))) for j in range(len(Rt) - 1)]
# ---- ablation (pooled over the runs)
# pooled stats and mean lag of a replay function fn(r)
def pool(fn): e = np.concatenate([err(fn(r)) for r in RUNS]); s = stats(e); s['lag'] = float(np.mean([rc.lag(fn(r), traj[r, 'LSE']) for r in RUNS])); return s
# full pipeline
abl = {'full': dict(stats(errs['FusionNet']), lag=pooled['FusionNet']['lag_mean']),
       # without the gain network (gamma = 1)
       'no_gru': pool(lambda r: ours(r, mod_uni={'use_gamma': False})[0]),
       # start fixed on start.xy
       'fixed_start': pool(lambda r: ours(r, fixed_start=True)[0])}
# ---- gamma and speed factor
# gamma values and final speed factor per run
gam = {}; speed = {}
# every run
for r in RUNS:
    # replay recording the mean gamma of each step; speed factor = state 3 at the end
    g = []; P, p = ours(r, hook=lambda x: (g.append(float(np.mean(x))), x)[1]); gam[r] = np.array(g); speed[r] = float(p.x[3])
# all gamma values joined; mean, min, max, 5th and 95th percentile
ga = np.concatenate(list(gam.values())); gstat = dict(mean=float(ga.mean()), min=float(ga.min()), max=float(ga.max()), p5=float(np.percentile(ga, 5)), p95=float(np.percentile(ga, 95)))
# run info
runinfo = {}
# every run
for r in RUNS:
    # frame times, frames, wheel speeds, first frame with motion
    t = times[r]; fr = data[r][1]; v = np.array([f[3] for f in fr]); mv = int(np.argmax(np.abs(v) > 1.0))
    # frames, messages, duration, standstill time at start, frame rate,
    runinfo[r] = dict(frames=len(fr), msgs=len(data[r][0]), dur=float(t[-1] - t[0]), still_s=float(t[mv] - t[0]), rate_hz=float(len(fr) / (t[-1] - t[0])),
                      enc_units=float(np.sum(np.abs(v[1:]) * np.diff(t)) / 1000), path_m=float(np.sum(np.linalg.norm(np.diff(traj[r, 'FusionNet'][::10], axis=0), axis=1)) / 1000))   # v logged in raw encoder units on these days
# collect all results
info = dict(runs=RUNS, runinfo=runinfo, conv={NAME[k]: v for k, v in conv.items()}, per_run=per_run, pooled=pooled, timing=timing, legs=legs, ablation=abl, gamma=gstat, speed=speed)
# write them to multi_run.json
json.dump(info, open(os.path.join(OUT, 'multi_run.json'), 'w'), indent=1)
# print a rounded summary: run info,
print(json.dumps(dict(runinfo={r: {k: round(v, 2) for k, v in x.items()} for r, x in runinfo.items()},
    # per-run RMSE and lag,
    per_run={r: {m: (round(x[m]['rmse'], 1), x[m]['lag']) for m in M} for r, x in per_run.items()},
    # pooled stats,
    pooled={m: {q: round(v, 3) if q.startswith('f') else round(v, 1) for q, v in x.items() if q != 'rmse_runs'} for m, x in pooled.items()},
    # timing,
    timing={m: {q: round(v, 3) for q, v in x.items()} for m, x in timing.items()},
    # per-leg values,
    legs={m: [(round(l['rmse']), round(l['offset'])) for l in x] for m, x in legs.items()},
    # ablation,
    ablation={k: (round(v['rmse'], 1), round(v['p50'], 1), round(v['p95'], 1), round(v['max'], 1), round(v['std'], 1), round(v['lag'], 1)) for k, v in abl.items()},
    # gamma and speed factor, conventions
    gamma={k: round(v, 3) for k, v in gstat.items()}, speed={k: round(v, 3) for k, v in speed.items()}, conv=info['conv']), indent=1))
# ---- figures
# plot style: serif font, grid
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif'], 'mathtext.fontset': 'stix', 'font.size': 10, 'axes.grid': True, 'grid.alpha': .3})
# colour per method
COL = {'LSE': '#e0702c', 'KF': '#4a6fa5', 'UKF': '#7b4fd1', 'FusionNet': '#12936a'}
LAB = ['Lần chạy 1', 'Lần chạy 2', 'Lần chạy 3']; LAPS = dict(zip(RUNS, (1, 2, 1)))   # laps driven (path of the estimate / route length)
# figure 1: one map per run
fig, axs = plt.subplots(1, 3, figsize=(10.5, 8.0), sharey=True)
for ax, r, lab in zip(axs, RUNS, LAB):
    # reference route as a wide grey band
    ax.plot(Rt[:, 0] / 1e3, Rt[:, 1] / 1e3, color='0.55', lw=6, alpha=.35, solid_joinstyle='round', label='Quỹ đạo tham chiếu')
    # LSE and FusionNet positions in metres
    L = traj[r, 'LSE'] / 1e3; K = traj[r, 'FusionNet'] / 1e3
    # LSE as dots, FusionNet as a line
    ax.scatter(L[:, 0], L[:, 1], s=1.2, color=COL['LSE'], alpha=.3, label='LSE', rasterized=True); ax.plot(K[:, 0], K[:, 1], color=COL['FusionNet'], lw=1.2, label='FusionNet')
    # anchors as squares
    ax.scatter(A[:, 0] / 1e3, A[:, 1] / 1e3, marker='s', s=50, color='#f2c79c', edgecolor='k', zorder=5, label='Anchor')
    # anchor labels A1-A4 placed inside the room
    for i, a in enumerate(A): ax.annotate(f'A{i + 1}', (a[0] / 1e3, a[1] / 1e3), xytext=(-22 if a[0] > 0 else 6, -12 if a[1] > 0 else 6), textcoords='offset points')
    # same axes for all maps, equal scale
    ax.set_xlim(-0.5, 4.6); ax.set_ylim(-0.5, 9.2); ax.set_aspect('equal'); ax.set_xlabel('x (m)')
# y label; shared legend below; larger legend markers
axs[0].set_ylabel('y (m)'); h, l = axs[0].get_legend_handles_labels(); lg = fig.legend(h, l, loc='lower center', ncol=4, frameon=False); lg.legend_handles[1].set_sizes([25]); lg.legend_handles[3].set_sizes([50])
# layout; save trajectory.pdf
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(os.path.join(FIG, 'trajectory.pdf'), dpi=300); plt.close(fig)
# figure 2: error CDF
fig, ax = plt.subplots(figsize=(6.2, 3.8))
# sorted errors vs cumulative percentage, one line per method
for m in M: e = np.sort(errs[m]) / 1e3; ax.plot(e, np.arange(1, len(e) + 1) / len(e) * 100, color=COL[m], lw=1.6, label=m)
# labels, 0-0.5 m range, legend; save cdf.pdf
ax.set_xlabel('Sai số vị trí (m)'); ax.set_ylabel('Xác suất tích lũy (%)'); ax.set_xlim(0, 0.5); ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(FIG, 'cdf.pdf')); plt.close(fig)
# figure 3: box plot of errors per method
fig, ax = plt.subplots(figsize=(6.2, 3.8)); bp = ax.boxplot([errs[m] / 1e3 for m in M], tick_labels=M, showfliers=True, flierprops=dict(markersize=2, alpha=.4), patch_artist=True, widths=.5)
# fill each box with the method colour
for b, m in zip(bp['boxes'], M): b.set_facecolor(COL[m]); b.set_alpha(.55)
# label; save boxplot.pdf
ax.set_ylabel('Sai số vị trí (m)'); fig.tight_layout(); fig.savefig(os.path.join(FIG, 'boxplot.pdf')); plt.close(fig)
# figure 4 for run 1: time axis; two panels
r = RUNS[0]; t = times[r] - times[r][0]; fig, axs = plt.subplots(2, 1, figsize=(6.2, 4.6), sharex=True)
# LSE and FusionNet
for m in ('LSE', 'FusionNet'):
    # top: error over time
    P = traj[r, m]; ok = np.isfinite(P).all(1); axs[0].plot(t[ok], rc.route_err(P[ok], Rt) / 1e3, color=COL[m], lw=.7 if m == 'LSE' else 1.3, label=m)
# label and legend
axs[0].set_ylabel('Sai số (m)'); axs[0].legend(ncol=2, fontsize=8.5)
# bottom: gamma over time with a dashed line at 1; labels
g = gam[r]; axs[1].plot(t[len(t) - len(g):], g, color=COL['FusionNet'], lw=1); axs[1].axhline(1.0, color='0.4', lw=.8, ls='--'); axs[1].set_ylabel(r'Hệ số $\gamma_k$'); axs[1].set_xlabel('Thời gian (s)')
# save error_time.pdf
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'error_time.pdf')); plt.close(fig)
# done
print('figures written')
