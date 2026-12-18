#!/usr/bin/env python3
"""
replay_result.py -- result of one robot_server log (a live *_server_raw.txt or a *_replay_raw.txt from --replay).

Reads the estimate (x_mm, y_mm) and the LSE fix (lse_x_mm, lse_y_mm) of every frame, measures the cross-track error
(shortest distance to the reference route of the site file), prints RMSE, P50, P95, Max and Std for the whole run and
for the frames where the wheels move, and saves a trajectory plot (route, LSE fixes, estimate) next to the log.

  python3 evaluation/replay_result.py LOG SITE                 # e.g. pipeline/runs/<time>_replay_raw.txt
  python3 evaluation/replay_result.py LOG SITE --compare LIVE  # also: largest difference to the live log, frame by frame
"""
# command line, CSV reading, maths, file paths
import argparse, csv, json, math
from pathlib import Path
# numpy for the error arrays
import numpy as np


# shortest distance [mm] from each point to the route polyline (cross-track error)
def cross_track(P, route):
    # one column per route segment a -> b
    best = np.full(len(P), np.inf)
    for a, b in zip(route[:-1], route[1:]):
        # project each point on the segment (t clamped to 0..1) and keep the smallest distance
        s = b - a; t = np.clip(((P - a) @ s) / (s @ s), 0.0, 1.0); best = np.minimum(best, np.linalg.norm(P - (a + t[:, None] * s), axis=1))
    return best


# RMSE, P50, P95, Max, Std of an error array [mm]
def stats(e):
    return dict(n=len(e), rmse=float(np.sqrt(np.mean(e ** 2))), p50=float(np.percentile(e, 50)), p95=float(np.percentile(e, 95)), max=float(e.max()), std=float(e.std()))


# float or NaN for empty / 'nan' fields
def num(x):
    try: return float(x)
    except (TypeError, ValueError): return math.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('log'); ap.add_argument('site'); ap.add_argument('--compare', metavar='LIVE', help='live log of the same run')
    a = ap.parse_args()
    # read the log rows and the route of the site file
    rows = list(csv.DictReader(open(a.log))); route = np.array(json.load(open(a.site))['route'], float)
    # estimate, LSE fix and wheel speed per frame
    est = np.array([[num(r['x_mm']), num(r['y_mm'])] for r in rows]); lse = np.array([[num(r['lse_x_mm']), num(r['lse_y_mm'])] for r in rows])
    moving = np.array([num(r['v_mm_s']) > 1.0 for r in rows])                     # wheels turning (encoder speed above 1 mm/s)
    ok_e, ok_l = np.isfinite(est).all(1), np.isfinite(lse).all(1)
    # cross-track errors
    xe = cross_track(est[ok_e], route); xl = cross_track(lse[ok_l], route)
    xe_m = cross_track(est[ok_e & moving], route); xl_m = cross_track(lse[ok_l & moving], route)
    dur = num(rows[-1]['timestamp']) - num(rows[0]['timestamp'])
    print(f'{Path(a.log).name}: {len(rows)} frames, {dur:.0f} s, {int(moving.sum())} frames with the wheels moving')
    print(f'{"cross-track error (mm)":<34}{"RMSE":>8}{"P50":>8}{"P95":>8}{"Max":>8}{"Std":>8}{"frames":>8}')
    for name, e in (('FusionNet, whole run', xe), ('LSE, whole run', xl), ('FusionNet, wheels moving', xe_m), ('LSE, wheels moving', xl_m)):
        s = stats(e); print(f'{name:<34}{s["rmse"]:8.1f}{s["p50"]:8.1f}{s["p95"]:8.1f}{s["max"]:8.1f}{s["std"]:8.1f}{s["n"]:8d}')
    # optional check against the live log of the same run
    if a.compare:
        live = list(csv.DictReader(open(a.compare))); n = min(len(live), len(rows))
        L = np.array([[num(r['x_mm']), num(r['y_mm'])] for r in live[:n]]); d = np.linalg.norm(L - est[:n], axis=1)
        print(f'replay vs live log: {n} frames compared, difference median {np.median(d):.2f} mm, max {d.max():.2f} mm')
    # trajectory plot next to the log
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    A = np.array(json.load(open(a.site))['anchors'], float)
    fig, ax = plt.subplots(figsize=(5, 8))
    ax.plot(route[:, 0] / 1000, route[:, 1] / 1000, color='0.8', lw=8, solid_joinstyle='round', label='Quỹ đạo tham chiếu')
    ax.scatter(lse[ok_l, 0] / 1000, lse[ok_l, 1] / 1000, s=2, color='#E07B39', alpha=0.35, label='LSE')
    ax.plot(est[ok_e, 0] / 1000, est[ok_e, 1] / 1000, color='#12936B', lw=1.2, label='FusionNet')
    ax.scatter(A[:, 0] / 1000, A[:, 1] / 1000, marker='s', s=60, color='#F4C9A0', edgecolor='k', label='Anchor')
    ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.set_aspect('equal'); ax.grid(alpha=0.3)
    ax.set_title(f'{Path(a.log).stem}\nRMSE FusionNet {stats(xe)["rmse"]:.1f} mm, LSE {stats(xl)["rmse"]:.1f} mm', fontsize=9)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=8, frameon=False)
    out = Path(a.log).with_suffix('.png'); fig.savefig(out, dpi=150, bbox_inches='tight'); print(f'plot: {out}')


if __name__ == '__main__':
    main()
