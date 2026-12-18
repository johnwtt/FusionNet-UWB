#!/usr/bin/env python3
"""Export the 12 FusionNet network inputs (eq. 3.48) and gamma for every frame of a robot_server run.

Replays the run's logged ranges, wheel speed and IMU heading through the deployed pipeline (uwb_pipeline.py +
kalmannet_c.npz) exactly as robot_server.py feeds it, and records the input vector the gain network gets at each step.
The 12 inputs are built in pipeline/uwb_pipeline.py, Pipeline._unicycle_step (the `f = np.concatenate(...)` line) and
side_features() (inputs 9-12).

  python3 evaluation/export_inputs12.py datasets/robot_runs/room0_g2_1dec/20261201_094305_server_raw.txt \
      [--site pipeline/site_robot.json] [--out results/inputs12/inputs12_RUN.txt]

Output: tab-separated text, one row per frame:
  t_s timestamp v_mm_s | 1-2 dy_x dy_y | 3-4 innov_x innov_y | 5-6 dpred_x dpred_y | 7-8 dprior_x dprior_y |
  9 lse_valid | 10 res_rms | 11 consistency | 12 cond | gamma x_replay y_replay
  1-2   (y_k - y_{k-1}) / 300, clipped to [-3, 3]          y = LSE fix
  3-4   (y_k - p_{k|k-1}) / 500, clipped                    p_{k|k-1} = odometry prediction
  5-6   (p_{k|k-1} - p_{k-1|k-1}) / 300, clipped            predicted motion this step
  7-8   (p_{k|k-1} - p_{k-1|k-2}) / 500, clipped            change between consecutive predictions
  9     1 if the LSE fix exists, else 0
  10    RMS range residual at the LSE fix / 500 mm
  11    (1/4) sum_i exp(-r_i^2 / (2 * 500^2))                share of anchors consistent with the LSE fix
  12    min(cond(M), 10) / 10                               anchor geometry
Frames before the robot first moves have no network step: their input columns are empty (nan).
"""
# command line, JSON, radians, import path
import argparse, json, math, sys
# file paths
from pathlib import Path
# numpy maths; pandas reads the log and writes the table
import numpy as np, pandas as pd

# fusionnet/ folder; make pipeline/ importable
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / 'pipeline'))   # the fusionnet/ folder
# the deployed pipeline module
import uwb_pipeline as U

# column names of the 12 network inputs
NAMES = ['dy_x', 'dy_y', 'innov_x', 'innov_y', 'dpred_x', 'dpred_y', 'dprior_x', 'dprior_y',
         # 
         'lse_valid', 'res_rms', 'consistency', 'cond']


# replay function
def export_inputs12(run_file, site_file, weights_file=ROOT / 'models' / 'kalmannet_c.npz'):
    """Replay one robot_server run; return a DataFrame with the 12 network inputs and gamma per frame."""
    # read the site file and its start block
    site = json.load(open(site_file)); st = site.get('start', {})
    # start heading and IMU heading sign, used exactly as robot_server.py uses them
    h0, ts = float(st.get('heading_deg', 0.0)), float(site.get('theta_sign', 1.0))      # as robot_server.py
    # read the log; keep rows with all 4 ranges finite
    df = pd.read_csv(run_file); df = df[np.isfinite(df[['d0', 'd1', 'd2', 'd3']]).all(1)].reset_index(drop=True)
    # new filter with the deployed weights and the site start point
    p = U.Pipeline(site, dict(np.load(weights_file)), st.get('xy'))
    # cap holds the captured input/output; keep the original network step
    cap, net_step = {}, p.net.step
    # 
    def hook(f):                                          # record the input and output of each network step
        # run the real step, then copy the input f and the mean output (gamma)
        out = net_step(f); cap['f'], cap['g'] = f.copy(), float(np.mean(out)); return out
    # replace the network step by the recording version
    p.net.step = hook
    # output rows
    rows = []
    # every logged frame
    for r in df.itertuples():
        # clear the capture (frames without a network step stay empty)
        cap.clear()
        # IMU heading -> filter heading, as robot_server.py does; missing -> None
        hd = math.radians(h0 + ts * r.theta_deg) if np.isfinite(r.theta_deg) else None
        # wheel speed, 0 if missing
        v = r.v_mm_s if np.isfinite(r.v_mm_s) else 0.0
        # one filter step on the logged ranges
        est = p.step(r.timestamp, np.array([r.d0, r.d1, r.d2, r.d3], float), v, hd)
        # row: time, speed, 12 inputs (NaN if none), gamma, replayed position
        rows.append([r.timestamp, r.v_mm_s, *cap.get('f', [np.nan] * 12), cap.get('g', np.nan), est[0], est[1]])
    # build the table
    out = pd.DataFrame(rows, columns=['timestamp', 'v_mm_s', *NAMES, 'gamma', 'x_replay', 'y_replay'])
    # add time since the first frame
    out.insert(0, 't_s', out.timestamp - out.timestamp.iloc[0])
    # 
    if 'x_mm' in df:                                      # check: replay should reproduce the logged estimate
        # largest distance between replayed and logged position
        out.attrs['max_dev_mm'] = float(np.nanmax(np.hypot(out.x_replay - df.x_mm, out.y_replay - df.y_mm)))
    # return the table
    return out


# run only when started as a program
if __name__ == '__main__':
    # command-line parser
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # run log (required), site file, output path
    ap.add_argument('run'); ap.add_argument('--site', default=str(ROOT / 'pipeline' / 'site_robot.json')); ap.add_argument('--out')
    # read the arguments
    a = ap.parse_args()
    # do the replay
    out = export_inputs12(a.run, a.site)
    # default output path results/inputs12/inputs12_<run>.txt
    dst = a.out or str(ROOT / 'results' / 'inputs12' / ('inputs12_' + Path(a.run).name.replace('_server_raw.txt', '') + '.txt'))
    # write tab-separated, 4 decimals, nan for empty
    out.to_csv(dst, sep='\t', index=False, float_format='%.4f', na_rep='nan')
    # print frame count, frames with a network step,
    print(f'{len(out)} frames, {int(out.gamma.notna().sum())} with a network step; '
          # the replay check and the output path
          f'replay vs logged position max {out.attrs.get("max_dev_mm", float("nan")):.1f} mm -> {dst}')
