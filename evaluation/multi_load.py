"""Load a robot_server raw log (one row per complete 4-anchor frame) as the (msg, frames) pair used by run_compare:
each frame becomes four anchor messages, spread evenly over the frame interval and ending at the frame time."""
# numpy maths; pandas reads the log
import numpy as np, pandas as pd
# anchor message ids in site order
IDS = ['0x1001', '0x1002', '0x1003', '0x1004']
# load one robot_server log
def load_server(path):
    # read it; keep rows where time, ranges, speed and heading are all finite
    df = pd.read_csv(path); df = df[np.isfinite(df[['timestamp', 'd0', 'd1', 'd2', 'd3', 'v_mm_s', 'theta_deg']]).all(1)].reset_index(drop=True)
    # frame times; frame intervals (first one = median); output lists
    t = df.timestamp.values; dt = np.r_[np.median(np.diff(t)), np.diff(t)]; msg, frames = [], []
    # every frame
    for j, r in enumerate(df.itertuples()):
        # its 4 ranges
        d = [r.d0, r.d1, r.d2, r.d3]
        # one message per anchor, spaced over the frame interval (at most 100 ms), last at the frame time
        for i, a in enumerate(IDS): msg.append((r.timestamp - (3 - i) * min(dt[j], 0.1) / 4, a, float(d[i]), float(r.v_mm_s), float(r.theta_deg)))
        # frame: index of its last message, time, ranges, speed, heading
        frames.append((len(msg) - 1, float(r.timestamp), [float(x) for x in d], float(r.v_mm_s), float(r.theta_deg)))
    # return messages and frames
    return msg, frames
