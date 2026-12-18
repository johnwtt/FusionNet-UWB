#!/usr/bin/env python3
"""
robot_server.py -- one process on the Pi that owns the car UART and the UWB tag, runs our localisation pipeline, and
serves one browser GUI (python3 + numpy only; pyserial for the ports):

  http://<pi>:8080/view      left: drive control (hold-to-drive buttons / arrow keys, speed, turn, STOP, reset, car status)
                             centre: map, anchors, route, estimate trail + heading, raw LSE fixes; right: cross-track, rates
                             (/control serves the same page)

Safety: the car moves only while a drive button/key is held. The page repeats the command every 100 ms; the server sends
STOP if no command arrives for 0.35 s (tab closed, network lost, key released). STOP is confirmed at start and at exit.
Do not run serial_keyboard.py, mcc.py or live_run.py at the same time (one program per serial port).

  python3 robot_server.py                          # site_robot.json, start/heading from the site file
  python3 robot_server.py --site site_robot.json --start 800,400 --heading 0 --port 8080

Replay (laptop, no robot): feeds a recorded *_server_raw.txt log through the same filter and the same page.
No serial port is opened; drive controls are hidden; Reset restarts the replay from the first frame.
  python3 robot_server.py --replay runs/20261201_131016_server_raw.txt            # real time
  python3 robot_server.py --replay runs/20261201_131016_server_raw.txt --rate 4   # 4x faster (0 = as fast as possible)
  python3 robot_server.py --replay LOG --site SITE --rate 0 --once                 # batch: run the log, print the result, exit
  python3 robot_server.py --replay LOG --site SITE --skip-still                    # real time, standing periods skipped
At the end of the log the replay pauses (program and page stay up); press 'c' (terminal or page) to play it again.
"""
# standard library: command line, JSON, maths, files/processes, import path, threads, clock, deque
import argparse, json, math, os, sys, threading, time, collections
# built-in HTTP server: one thread per browser connection
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
# Path for file locations
from pathlib import Path
# numpy for vector maths
import numpy as np

# folder of this file; added to the import path so uwb_pipeline.py next to it is found
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
# the fusion filter, the LSE factory and the LSE error map from our pipeline module
from uwb_pipeline import Pipeline, make_lse, lse_rmse_grid
# folder of the car driver (serial_keyboard.py); can be changed by the DRIVER_DIR environment variable
DRIVER_DIR = Path(os.environ.get('DRIVER_DIR', Path.home() / 'uwb/uwb_robot_localization/bing/realtime/micro_ros_firmware'))
# default serial device of the UWB tag (stable by-id name)
UWB_DEFAULT = '/dev/serial/by-id/usb-SEGGER_J-Link_000760192143-if00'
# default serial device of the car controller UART
CAR_DEFAULT = '/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0'
# UWB anchor IDs in site order (anchor 0..3)
IDS = ['1001', '1002', '1003', '1004']
# UWB frame window 80 ms; stop the car after 0.35 s without command; resend command every 100 ms; run 'final' 3 s after last drive
UWB_WINDOW_S, DEADMAN_S, CMD_PERIOD_S, FINAL_AFTER_S = 0.08, 0.35, 0.10, 3.0
TRAIL_MAX = 20000                                    # points kept per trail (~16 min at 20 Hz)


# LSE error map for the page's contour lines
def site_lse_grid(site):
    """Model LSE position-RMSE grid for the map contours (None if the site file has no lse_sigma_mm)."""
    # range noise for the map; None turns the map off
    sig = site.get('lse_sigma_mm')
    # pick the height and LSE kind the site uses (team/v8 height from the lse block, else site h)
    c = site.get('lse', {}); team = c.get('method') == 'team'; h = float(c.get('h', 1200.0)) if c.get('method') in ('team', 'v8') else float(site['h'])
    # no noise given: no map; else compute the grid with the matching error model
    return None if sig is None else lse_rmse_grid(site['anchors'], h, float(sig), method='team' if team else 'linear')


# find other programs that hold a serial port open
def port_users(dev):
    """Other processes that have this serial device open (from /proc/*/fd)."""
    # resolved device path, own process id, result list
    real, me, users = os.path.realpath(dev), os.getpid(), []
    # every numeric entry of /proc is a running process
    for pid in filter(str.isdigit, os.listdir('/proc')):
        # skip this program itself
        if int(pid) == me: continue
        # a process can end or deny access while being checked
        try:
            # does any open file handle of that process point at the device?
            if any(os.path.realpath(f'/proc/{pid}/fd/{fd}') == real for fd in os.listdir(f'/proc/{pid}/fd')):
                # yes: record its pid and command line (NUL separators -> spaces)
                users.append(f"{pid} {open(f'/proc/{pid}/cmdline').read().replace(chr(0), ' ').strip()}")
        # ignore processes that cannot be read or have ended
        except (PermissionError, FileNotFoundError, ProcessLookupError): pass
    # return the list (empty = port free)
    return users


# shortest distance [mm] from point p to the route polyline (cross-track error)
def cross_track(p, route):
    # start with infinity
    best = math.inf
    # every route segment a -> b
    for a, b in zip(route[:-1], route[1:]):
        # project p on the segment (t clamped to 0..1), distance to that point, keep the smallest
        s = b - a; t = min(max(float((p - a) @ s / (s @ s)), 0.0), 1.0); best = min(best, float(np.linalg.norm(p - (a + t * s))))
    # return the smallest distance
    return best


# all robot state shared by the threads and the web server
class Robot:
    # a = parsed command-line arguments
    def __init__(self, a):
        # keep the arguments; read the site file; one lock for shared data; event that tells threads to stop
        self.a = a; self.site = json.load(open(a.site)); self.lock = threading.Lock(); self.stop_ev = threading.Event()
        self.route = np.array(self.site['route'], float)                 # reference route (scoring/display only)
        # start position from '--start x,y'; start heading in degrees
        self.start = [float(v) for v in a.start.split(',')]; self.heading0 = a.heading
        self.theta_sign = float(self.site.get('theta_sign', 1.0))       # STM32 theta -> map heading direction
        self.lin, self.ang, self.cmd_t = 0.0, 0.0, 0.0                    # commanded m/s, rad/s (+ = turn left)
        self.drive_t = None                                               # last non-zero drive command (run 'final' 3 s after)
        self.metrics_on = True                                            # 'e' key / POST /metrics: stop or resume all metrics
        self.resume = False                                               # replay: 'c' pressed (terminal or page) -> play again after the pause
        self.turn_default = 1.0                                           # replaced by the driver's MIN_TURN_RATE
        # latest car status values (none known yet)
        self.car = dict(ok=False, mode=None, fault=None, left=None, right=None, yaw=None, battery=None, v=None, theta=None, err=None)
        # latest localisation values shown on the page
        self.loc = dict(ok=False, x=None, y=None, hd=None, lse=None, frames=0, hz=0.0, ms=0.0, xt=None, xt_rms=None, err=None)
        # sums for the running cross-track RMSE (ours and LSE); create the first filter
        self.xt_sq, self.xt_n, self.lx_sq, self.lx_n = 0.0, 0, 0.0, 0; self.new_pipe()
        # make the runs/ folder for logs
        runs = HERE / 'runs'; runs.mkdir(exist_ok=True)
        # open a new log file named by date and time
        # replay output gets its own suffix so it is never mistaken for a recorded run
        kind = 'replay_raw' if getattr(a, 'replay', None) else 'server_raw'
        self.raw = open(runs / time.strftime(f'%Y%m%d_%H%M%S_{kind}.txt'), 'w', buffering=1)    # line-buffered: readable while running
        # write the CSV header line of the log
        self.raw.write('timestamp,d0,d1,d2,d3,v_mm_s,theta_deg,x_mm,y_mm,heading_used_deg,lse_x_mm,lse_y_mm,car_mode,car_fault,wheel_left_m_s,wheel_right_m_s,car_yaw_deg,battery_v,cmd_linear_m_s,cmd_angular_rad_s,est_heading_deg\n')

    # create a fresh filter (start and after the Reset button)
    def new_pipe(self):
        # hold the lock so the UWB thread does not use a half-built filter
        with self.lock:
            # load filter + weights with the start point; new LSE; reset RMSE sums
            self.pipe = Pipeline.load(self.a.site, HERE / 'kalmannet_c.npz', self.start); self.lse = make_lse(self.site); self.xt_sq, self.xt_n, self.lx_sq, self.lx_n = 0.0, 0, 0.0, 0
            # clear the shown values; new run number so the page reloads its trails; metrics on
            self.loc.update(frames=0, x=None, y=None, xt=None, xt_rms=None, xt_lse_rms=None, run=self.loc.get('run', -1) + 1); self.metrics_on = True
            # empty trail histories (at most TRAIL_MAX points each)
            self.hist_est, self.hist_lse = collections.deque(maxlen=TRAIL_MAX), collections.deque(maxlen=TRAIL_MAX)   # whole run for /trail
            # arrival times of the last 50 frames, for the UWB rate shown on the page
            self.frame_times = collections.deque(maxlen=50)

    # ---------------- car: one thread owns the UART
    # car thread: talks to the car controller
    def car_loop(self):
        # connection can fail (no car, wrong port)
        try:
            # make the driver folder importable
            sys.path.insert(0, str(DRIVER_DIR))
            # the teammates' car driver module
            import serial_keyboard as drive
            # open the UART at 1.5 Mbaud; send STOP and wait for confirmation; read the driver's default turn rate
            v = drive.connect_vehicle(self.a.car_port, 1500000); v.stop_and_confirm(1.0); self.turn_default = float(drive.MIN_TURN_RATE)
        # any failure
        except Exception as e:
            # show the error on the page and end this thread
            self.car['err'] = f'car: {e}'; return
        # car connected; time of the next command send
        self.car['ok'] = True; nxt = 0.0
        # always stop the car at the end (finally block below)
        try:
            # until the program stops
            while not self.stop_ev.is_set():
                # read car messages; current time
                st = v.poll(); now = time.monotonic()
                # shared data under the lock
                with self.lock:
                    live = now - self.cmd_t < DEADMAN_S                                 # dead-man: no fresh command -> stop
                    # use the commanded speeds only while commands are fresh, else zero
                    lin, ang = (self.lin, self.ang) if live else (0.0, 0.0)
                    # status message: mode and fault code
                    if st: self.car.update(mode=st.mode, fault=st.fault)
                    # measured wheel speeds, yaw, battery voltage
                    if v.measured: self.car.update(left=v.measured[0], right=v.measured[1], yaw=v.measured[2], battery=v.measured[3])
                    # IMU message: forward speed and heading
                    if v.imu: self.car.update(v=v.imu[0], theta=v.imu[1])
                    # remember the speeds actually sent (for the log)
                    self.car['cmd'] = [lin, ang]
                if now >= nxt: v.send_velocity(lin, ang); nxt = now + CMD_PERIOD_S      # (0, 0) = CMD,STOP
                # sleep 10 ms so the loop does not use a full CPU core
                time.sleep(0.01)
        # on exit or error
        finally:
            # send STOP and wait for confirmation
            try: v.stop_and_confirm(1.0)
            # if that fails, at least send zero speed
            except Exception: v.send_velocity(0.0, 0.0)
            # close the port; mark car as not connected
            v.close(); self.car['ok'] = False

    # ---------------- UWB + localisation
    # one UWB frame (4 ranges): filter step, page values, trail and log line.
    # t = frame time in seconds (wall clock live, logged time in replay); now = time used for the UWB rate
    def process_frame(self, d, t, now):
        # shared data under the lock
        with self.lock:
            # latest wheel speed (0 if unknown) and car heading
            vv = self.car['v'] or 0.0; th = self.car['theta']
            hd = None if th is None else math.radians(self.heading0 + self.theta_sign * th)   # driver zeroes yaw at its first reading
            # run one filter step and time it in ms
            t0 = time.perf_counter(); est = self.pipe.step(t, d, vv, hd); ms = (time.perf_counter() - t0) * 1e3
            # LSE fix for display; cross-track error of our estimate; frame time for the rate
            lse = self.lse(d); xt = cross_track(est, self.route); self.frame_times.append(now)
            fh = self.pipe.est_heading; fh = hd if fh is None else fh   # display/record the filter heading, not the raw IMU one
            # metrics running (E key toggles)
            if self.metrics_on:
                # add to the RMSE sums of our estimate
                self.xt_sq += xt * xt; self.xt_n += 1
                # LSE cross-track, if the LSE has a fix
                if not np.isnan(lse[0]): lx = cross_track(lse, self.route); self.lx_sq += lx * lx; self.lx_n += 1
                # update the shown cross-track values (now and RMSE)
                self.loc.update(xt=xt, xt_rms=math.sqrt(self.xt_sq / self.xt_n), xt_lse_rms=math.sqrt(self.lx_sq / self.lx_n) if self.lx_n else None)
            # add the estimate to the trail history (0.1 mm rounding)
            self.hist_est.append([round(float(est[0]), 1), round(float(est[1]), 1)])
            # add the LSE fix to its history
            if not np.isnan(lse[0]): self.hist_lse.append([round(float(lse[0]), 1), round(float(lse[1]), 1)])
            # publish position, heading, frame count, processing time, LSE fix,
            self.loc.update(x=float(est[0]), y=float(est[1]), hd=fh, frames=self.loc['frames'] + 1, ms=ms, lse=None if np.isnan(lse[0]) else [float(lse[0]), float(lse[1])],
                            # and the UWB rate in Hz over the last 50 frames
                            hz=(len(self.frame_times) - 1) / max(self.frame_times[-1] - self.frame_times[0], 1e-6) if len(self.frame_times) > 1 else 0.0)
        # copy car values under the lock
        with self.lock: c = dict(self.car)
        # NaN for missing values; g() reads one car value; last command or NaN
        nan = float('nan'); g = lambda k: nan if c.get(k) is None else c[k]; cmd = c.get('cmd') or [nan, nan]
        # write one CSV log line: time, 4 ranges, wheel speed, car heading, estimate,
        self.raw.write(f"{t:.3f},{d[0]:.0f},{d[1]:.0f},{d[2]:.0f},{d[3]:.0f},{vv:.1f},{(th if th is not None else nan):.2f},{est[0]:.1f},{est[1]:.1f},"
                       # heading used, LSE fix,
                       f"{(math.degrees(hd) if hd is not None else nan):.2f},{(lse[0] if not np.isnan(lse[0]) else nan):.1f},{(lse[1] if not np.isnan(lse[1]) else nan):.1f},"
                       # car mode, fault, wheel speeds, yaw, battery, command,
                       f"{g('mode')},{g('fault')},{g('left')},{g('right')},{g('yaw')},{g('battery')},{cmd[0]},{cmd[1]},"
                       # and the filter heading
                       f"{(math.degrees(fh) if fh is not None else nan):.2f}\n")

    # UWB thread: reads ranges and runs the filter
    def uwb_loop(self):
        # opening the port can fail
        try:
            # pyserial
            import serial
            # open the tag at 921600 baud with 50 ms read timeout; drop old data
            s = serial.Serial(self.a.uwb_port, 921600, timeout=0.05); s.reset_input_buffer()
        # any failure
        except Exception as e:
            # show the error on the page and end this thread
            self.loc['err'] = f'UWB: {e}'; return
        # UWB ok; one slot per anchor for the newest range; last 50 frame times for the rate
        self.loc['ok'] = True; slots = [None] * 4
        # until the program stops
        while not self.stop_ev.is_set():
            # read one text line from the tag
            try: line = s.readline().decode('ascii', 'ignore').strip()
            # read error (e.g. tag unplugged)
            except Exception as e:
                # show it and leave the loop
                self.loc.update(ok=False, err=f'UWB read error: {e}'); break
            # range lines start with 0x; skip everything else
            if not line.startswith('0x'): continue
            # fields: anchor id, range, ...
            p = line.split(',')
            # skip short lines and unknown anchor ids
            if len(p) < 2 or p[0][2:6].upper() not in IDS: continue
            # range in mm
            try: rng = float(p[1])
            # not a number: skip
            except ValueError: continue
            # store range and arrival time in that anchor's slot
            now = time.monotonic(); slots[IDS.index(p[0][2:6].upper())] = (rng, now)
            # wait until all 4 anchors have a range
            if any(x is None for x in slots): continue
            # oldest range older than the 80 ms window
            if now - min(x[1] for x in slots) > UWB_WINDOW_S:
                # drop stale slots and keep waiting
                slots = [x if x and now - x[1] <= UWB_WINDOW_S else None for x in slots]; continue
            # 4 ranges -> one frame; empty the slots
            d = np.array([x[0] for x in slots]); slots = [None] * 4
            # filter step, page values and log line for this frame (wall clock for the filter, monotonic for the rate)
            self.process_frame(d, time.time(), now)
        # close the UWB port at the end
        s.close()

    # ---------------- replay: a recorded *_server_raw.txt log instead of the serial ports
    # replay thread: feeds the logged frames through process_frame at the logged pace (x rate)
    def replay_loop(self):
        # CSV reader for the log
        import csv
        # float or None: empty and 'nan' fields become None
        def num(x):
            # text that is not a number -> None
            try: v = float(x)
            except (TypeError, ValueError): return None
            # NaN -> None
            return None if math.isnan(v) else v
        # read the whole log once; keep rows with a time stamp and 4 ranges
        rows = [r for r in csv.DictReader(open(self.a.replay)) if num(r.get('timestamp')) is not None and all(num(r.get(f'd{i}')) is not None for i in range(4))]
        # nothing usable: show the error on the page and end this thread
        if not rows: self.loc['err'] = f'replay: no frames in {self.a.replay}'; return
        # UWB and car count as connected; their values come from the log
        self.loc['ok'] = True; self.car.update(ok=True)
        # --skip-still: mark frames inside standing periods longer than 2 s (wheel speed <= 1 mm/s); they are still
        # fed through the filter, only without waiting, so the estimate and the RMSE stay the same
        fast = [False] * len(rows)
        if self.a.skip_still:
            i = 0
            while i < len(rows):
                j = i
                # extend j over consecutive standing frames
                while j < len(rows) and (num(rows[j].get('v_mm_s')) or 0.0) <= 1.0: j += 1
                # long enough: play these frames at once
                if j > i and num(rows[j - 1]['timestamp']) - num(rows[i]['timestamp']) > 2.0: fast[i:j] = [True] * (j - i)
                i = max(j, i + 1)
        # one pass over the log per loop; Reset (new run number) starts a new pass
        while not self.stop_ev.is_set():
            # run number of this pass; first logged time; wall clock at the start; Reset seen
            run = self.loc['run']; t_first = num(rows[0]['timestamp']); w_first = time.monotonic(); restarted = False
            # logged seconds skipped so far (standing periods with --skip-still); previous frame time
            skipped, t_prev = 0.0, t_first
            # every logged frame in order
            for k, r in enumerate(rows):
                # Reset pressed or program stopping: leave this pass
                if self.stop_ev.is_set() or self.loc['run'] != run: restarted = True; break
                # logged frame time
                t = num(r['timestamp'])
                # standing frame with --skip-still: its time step does not count towards the replay clock
                if fast[k]: skipped += t - t_prev
                t_prev = t
                # wait until this frame is due (logged time minus skipped time, / rate); rate 0 = no waiting
                if self.a.rate > 0 and not fast[k]:
                    # seconds left until the frame is due
                    wait = w_first + (t - t_first - skipped) / self.a.rate - time.monotonic()
                    # sleep only if the frame is early
                    if wait > 0: time.sleep(wait)
                # car values exactly as the live program had them for this frame
                with self.lock:
                    self.car.update(v=num(r.get('v_mm_s')) or 0.0, theta=num(r.get('theta_deg')), mode=num(r.get('car_mode')), fault=num(r.get('car_fault')),
                                    left=num(r.get('wheel_left_m_s')), right=num(r.get('wheel_right_m_s')), yaw=num(r.get('car_yaw_deg')),
                                    battery=num(r.get('battery_v')), cmd=[num(r.get('cmd_linear_m_s')), num(r.get('cmd_angular_rad_s'))])
                # same frame processing as live; logged time for the filter step and for the rate
                self.process_frame(np.array([num(r[f'd{i}']) for i in range(4)]), t, t)
            # Reset during the pass: start the next pass at once
            if restarted: continue
            # end of the log: copy the shown values
            with self.lock: lo = dict(self.loc)
            # mm text or '-'
            f = lambda v: '-' if v is None else f'{v:.1f} mm'
            # print the run summary once
            print(f"replay done: {lo['frames']} frames, cross-track RMSE pipeline {f(lo.get('xt_rms'))}, LSE {f(lo.get('xt_lse_rms'))}"
                  "  (Reset on the page replays again)", flush=True)
            # print where the replay output went (same columns as a live log)
            print(f'replay output: {self.raw.name}', flush=True)
            # --once: stop the whole program after one pass
            if self.a.once: self.stop_ev.set(); return
            # pause: the program and the page stay up with the final picture; 'c' (terminal or page) or Reset plays again
            print("replay finished: paused -- press 'c' (terminal or page) to play it again, Ctrl+C quits", flush=True)
            self.resume = False; self.loc['paused'] = True
            while not self.stop_ev.is_set() and self.loc['run'] == run and not self.resume: time.sleep(0.1)
            self.loc['paused'] = False
            # 'c' pressed: new filter and new run number, so the next pass starts from the first frame
            if self.resume and not self.stop_ev.is_set(): self.resume = False; self.new_pipe(); print('playing again', flush=True)

    # replay: read single keys from the terminal; 'c' plays the replay again when it is paused at the end
    def key_loop(self):
        # terminal handling (Linux/macOS); no terminal (e.g. started from a script): nothing to read
        import termios, tty, select
        if not sys.stdin.isatty(): return
        # switch the terminal to single-key input (Ctrl+C still works); restore it at exit
        fd = sys.stdin.fileno(); old = termios.tcgetattr(fd); tty.setcbreak(fd)
        try:
            # until the program stops: check for a key every 0.2 s
            while not self.stop_ev.is_set():
                if select.select([sys.stdin], [], [], 0.2)[0] and sys.stdin.read(1) in ('c', 'C') and self.loc.get('paused'): self.resume = True
        finally:
            # give the terminal back its normal line input
            termios.tcsetattr(fd, termios.TCSADRAIN, old)

    # one copy of everything the page shows
    def snapshot(self):
        # under the lock
        with self.lock:
            final = self.drive_t is not None and time.monotonic() - self.drive_t > FINAL_AFTER_S   # no drive command for 3 s
            # return car and localisation values with time
            return dict(car=dict(self.car), loc=dict(self.loc, final=final, metrics_on=self.metrics_on), t=time.time())


# Web page, part 1: shared HTML head and style (text sent to the browser; the lines inside are HTML/CSS, not Python):
#   line 1: HTML start, UTF-8, mobile scaling;  line 2: page title (filled in by %s);
#   line 3: colour variables (background, card, text, muted, lines, ok/warn/bad, accent);  line 4: darker colours in dark mode;
#   line 5: base font and colours;  lines 6-7: header bar, title size, link colour, status dot;
#   line 8: card box, small grey label (.k), big number (.v);  line 9: end of style, start of body
PAGE_HEAD = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>%s</title><style>
:root{--bg:#f6f5f2;--card:#fff;--ink:#1f1f1e;--mut:#6b6a65;--line:#d9d7d0;--ok:#1baf7a;--warn:#d98a1c;--bad:#d6402a;--acc:#2a78d6}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#20201e;--ink:#ecebe6;--mut:#a3a29c;--line:#3a3935}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.4 system-ui,sans-serif}
header{display:flex;gap:12px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line)}header h1{font-size:17px;margin:0}
header a{color:var(--acc);text-decoration:none;margin-left:auto}.dot{width:10px;height:10px;border-radius:50%%;background:var(--bad)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}.k{color:var(--mut);font-size:12px}.v{font-size:20px;font-variant-numeric:tabular-nums}
</style></head><body>"""

# Web page, part 2: the live view (HTML, CSS and JavaScript as one text). Lines below, top to bottom:
#   header: status dot, title, car-connection text;
#   layout style: 3 columns (controls, map, numbers), 1 column on narrow screens; drive pad grid; button style;
#   left column: Forward/Left/STOP/Right/Back buttons; help text; speed slider (0.10-0.50 m/s); turn slider (0.20-3.00 rad/s);
#     current command; car mode, wheel speeds, yaw, fault; Reset button and its note;
#   centre: the map canvas;
#   right column: position, cross-track now/RMSE, run RMSE of raw LSE and pipeline, UWB rate and processing time,
#     speed/heading, battery, legend, contour on/off box, Clear trail button;
#   script:
#     state variables (site, trails, control on, run id, frames seen); loadHist() reloads the whole run's trails from /trail;
#     fetch /site: anchors, route, start, map grid, default speed/turn; hide controls if control is off; map bounding box;
#     Clear trail and contour box handlers; css() reads a colour variable;
#     contours(): picks a level step so about 8 levels fit, then draws each level by marching squares over the grid
#       (where a level crosses a cell edge, interpolate the crossing point and join the pairs) and labels a few;
#     draw(): sizes the canvas, fits room + 700 mm margin, P() maps mm to pixels, 1 m grid with labels, contours,
#       route (grey), anchors (squares with ids), start (circle), LSE fixes (orange dots), estimate trail (green),
#       current position (green dot) and heading arrow;
#     drive control: held keys set; post() sends JSON; command() = speed x (forward - back), turn x (left - right);
#       update() highlights buttons, shows the command, resends it every 100 ms while held, else posts /stop;
#       press/release/stopAll; pointer handlers on buttons; STOP button; slider handlers resend while held;
#       keyboard: arrows drive, Space stops, E toggles metrics; key release, window blur and tab hide all stop the car;
#       Reset posts /reset and clears trails;
#     live updates: /events stream; each message: reload trails if a new run started or frames were missed,
#       status dot, append to trails (max 20000), then fill every number on the page and redraw
VIEW = PAGE_HEAD % 'AMR Live' + """
<header><span class="dot" id="dot"></span><h1 id="ttl">AMR live</h1><span class="k" id="carst" style="margin-left:auto">car: -</span></header>
<main id="main"><style>
#main{display:grid;grid-template-columns:300px minmax(0,1fr) 230px;gap:12px;padding:12px 16px}
@media (max-width:900px){#main{grid-template-columns:1fr}#c{height:70vh!important}}
.pad{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;user-select:none;touch-action:none}
button{font:inherit;padding:12px 6px;border-radius:10px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
button.d.on{background:var(--acc);color:#fff}label{display:flex;gap:8px;align-items:center;margin-top:8px}.v2{font-size:15px;font-variant-numeric:tabular-nums}
</style>
<div id="ctl" style="display:grid;gap:8px;align-content:start">
 <div class="card pad">
  <div></div><button class="d" data-k="up">&#9650;<br>Forward</button><div></div>
  <button class="d" data-k="left">&#9664;<br>Left</button><button id="stop" style="background:var(--bad);color:#fff">STOP</button><button class="d" data-k="right">&#9654;<br>Right</button>
  <div></div><button class="d" data-k="down">&#9660;<br>Back</button><div></div></div>
 <div class="card"><div class="k">Hold buttons or arrow keys to drive; combine forward/back with left/right for an arc. Release to stop. Space = STOP. E = stop / resume all metrics.</div>
  <label>Speed <input id="sl_spd" type="range" min="0.10" max="0.50" step="0.01" value="0.12" style="flex:1"><span id="sl_spdv" class="v2">0.12</span> m/s</label>
  <label>Turn <input id="sl_trn" type="range" min="0.20" max="3.00" step="0.05" value="1.00" style="flex:1"><span id="sl_trnv" class="v2">1.00</span> rad/s</label>
  <div class="k" style="margin-top:6px">Command: <span id="cmdv">stopped</span></div></div>
 <div class="card" style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
  <div><div class="k">Car mode</div><div class="v2" id="car">-</div></div><div><div class="k">Wheels L / R (m/s)</div><div class="v2" id="wh">-</div></div>
  <div><div class="k">Yaw</div><div class="v2" id="yaw">-</div></div><div><div class="k">Fault</div><div class="v2" id="flt">-</div></div></div>
 <div class="card"><button id="reset" style="width:100%">Reset localisation to start</button>
  <div class="k" style="margin-top:6px">Filter starts at the first LSE fix; heading = site start heading.</div></div></div>
<div class="card" style="padding:6px"><canvas id="c" style="width:100%;height:calc(100vh - 110px);display:block"></canvas></div>
<div style="display:grid;gap:8px;align-content:start">
 <div class="card"><div class="k">Position (mm)</div><div class="v" id="pos">-</div></div>
 <div class="card"><div class="k">Cross-track now / RMSE (mm)</div><div class="v" id="xt">-</div></div>
 <div class="card"><div class="k">Run cross-track RMSE, <b id="fst">running</b> (mm)</div>
  <div style="display:grid;grid-template-columns:auto 1fr;gap:2px 10px;margin-top:4px"><span class="k">LSE (raw)</span><span class="v" id="fl">-</span><span class="k">Pipeline</span><span class="v" id="fp">-</span></div></div>
 <div class="card"><div class="k">UWB rate / processing</div><div class="v" id="rate">-</div></div>
 <div class="card"><div class="k">Speed / heading</div><div class="v" id="spd">-</div></div>
 <div class="card"><div class="k">Battery</div><div class="v" id="bat">-</div></div>
 <div class="card k">Green: estimate (our pipeline). Orange: raw LSE fix. Grey line: reference route (scoring only). Squares: anchors. E key: stop / resume all metrics.<span id="cgl" style="display:none"><br>Blue lines: model LSE position RMSE (mm), range noise &sigma; = <span id="csig"></span> mm.
  <label style="margin-top:4px"><input type="checkbox" id="cont" checked> LSE RMSE contours</label></span>
  <br><button id="clr" style="margin-top:8px;padding:6px 10px">Clear trail</button></div></div></main>
<script>
let site=null,trail=[],fixes=[],ctl=true,runId=null,seen=0,hist=false;
function loadHist(){fetch('/trail').then(r=>r.ok?r.json():null).then(h=>{if(!h)return;hist=true;runId=h.run;trail=h.ours;fixes=h.lse;seen=h.frames;draw(last)}).catch(()=>{})}loadHist();const c=document.getElementById('c'),g=c.getContext('2d'),$=id=>document.getElementById(id);
let last={loc:{},car:{}};
fetch('/site').then(r=>r.json()).then(s=>{site=s;if(s.control===false){ctl=false;$('ctl').style.display='none';$('main').style.gridTemplateColumns='minmax(0,1fr) 230px';$('carst').style.display='none'}if(s.title){$('ttl').textContent=s.title;document.title=s.title}s.bb=[Math.min(...s.anchors.map(a=>a[0])),Math.max(...s.anchors.map(a=>a[0])),Math.min(...s.anchors.map(a=>a[1])),Math.max(...s.anchors.map(a=>a[1]))];if(s.lse_grid){$('cgl').style.display='';$('csig').textContent=s.lse_grid.sigma}draw(last);if(s.speed){sl.value=s.speed;sl.oninput()}if(s.turn){tr.value=Math.min(3,Math.max(.2,s.turn));tr.oninput()}});
$('clr').onclick=()=>{trail=[];fixes=[]};$('cont').onchange=()=>draw(last);
function css(n){return getComputedStyle(document.documentElement).getPropertyValue(n)}
function contours(G,P){const v=(i,j)=>G.v[j*G.nx+i],X=i=>G.x0+i*G.step,Y=j=>G.y0+j*G.step;
 let lo=Infinity,hi=-Infinity;for(let j=0;j<G.ny;j++)for(let i=0;i<G.nx;i++){const x=X(i),y=Y(j);if(x>=site.bb[0]&&x<=site.bb[1]&&y>=site.bb[2]&&y<=site.bb[3]){lo=Math.min(lo,v(i,j));hi=Math.max(hi,v(i,j))}}
 const st=[5,10,20,25,50,100].find(s=>(hi-lo)/s<=8)||200,L=[];for(let l=Math.ceil(lo/st)*st;l<=hi;l+=st)L.push(l);
 g.lineWidth=1.2;g.font='11px system-ui';
 for(const l of L){g.strokeStyle='rgba(60,130,220,.55)';g.beginPath();let lab=null;
  for(let j=0;j<G.ny-1;j++)for(let i=0;i<G.nx-1;i++){const c=[v(i,j),v(i+1,j),v(i+1,j+1),v(i,j+1)],q=[[i,j],[i+1,j],[i+1,j+1],[i,j+1]],pts=[];
   for(let e=0;e<4;e++){const a=c[e],b=c[(e+1)%4];if((a<l)!==(b<l)){const t=(l-a)/(b-a),p0=q[e],p1=q[(e+1)%4];pts.push(P(X(p0[0]+t*(p1[0]-p0[0])),Y(p0[1]+t*(p1[1]-p0[1]))))}}
   for(let n=0;n+1<pts.length;n+=2){g.moveTo(...pts[n]);g.lineTo(...pts[n+1]);const x=X(i),y=Y(j);
    if(!lab&&x>site.bb[0]&&x<site.bb[1]&&y>site.bb[2]&&y<site.bb[3]&&(i+j*3+l)%7===0)lab=pts[n]}}
  g.stroke();if(lab){g.fillStyle='rgba(60,130,220,.9)';g.fillText(l,lab[0]+2,lab[1]-2)}}}
function draw(s){if(!site)return;const W=c.clientWidth,H=c.clientHeight;c.width=W*devicePixelRatio;c.height=H*devicePixelRatio;g.setTransform(devicePixelRatio,0,0,devicePixelRatio,0,0);
 const A=site.anchors,R=site.route,xs=A.map(a=>a[0]).concat(R.map(r=>r[0])),ys=A.map(a=>a[1]).concat(R.map(r=>r[1]));
 const x0=Math.min(...xs)-700,x1=Math.max(...xs)+700,y0=Math.min(...ys)-700,y1=Math.max(...ys)+700,k=Math.min(W/(x1-x0),H/(y1-y0));
 const ox=(W-(x1-x0)*k)/2,oy=(H-(y1-y0)*k)/2,P=(x,y)=>[ox+(x-x0)*k,H-oy-(y-y0)*k];g.clearRect(0,0,W,H);
 g.strokeStyle=css('--line');g.lineWidth=1;g.font='11px system-ui';g.fillStyle=css('--mut');
 for(let gx=Math.ceil(x0/1000)*1000;gx<=x1;gx+=1000){const[a]=P(gx,0);g.beginPath();g.moveTo(a,0);g.lineTo(a,H);g.stroke();g.fillText(gx/1000+' m',a+2,H-4)}
 for(let gy=Math.ceil(y0/1000)*1000;gy<=y1;gy+=1000){const[,b]=P(0,gy);g.beginPath();g.moveTo(0,b);g.lineTo(W,b);g.stroke();g.fillText(gy/1000+' m',2,b-2)}
 if(site.lse_grid&&$('cont').checked)contours(site.lse_grid,P);
 g.strokeStyle='rgba(150,148,140,.9)';g.lineWidth=1;g.lineJoin='round';g.beginPath();R.forEach((r,i)=>{const[a,b]=P(r[0],r[1]);i?g.lineTo(a,b):g.moveTo(a,b)});g.stroke();
 A.forEach((a,i)=>{const[p,q]=P(a[0],a[1]);g.fillStyle='#ffd8b5';g.strokeStyle=css('--ink');g.lineWidth=1.2;g.fillRect(p-6,q-6,12,12);g.strokeRect(p-6,q-6,12,12);g.fillStyle=css('--ink');g.fillText('A'+(1001+i),p+8,q-8)});
 const st=site.start;if(st){const[p,q]=P(st[0],st[1]);g.strokeStyle=css('--acc');g.lineWidth=2;g.beginPath();g.arc(p,q,7,0,7);g.stroke()}
 g.fillStyle='rgba(235,104,52,.45)';fixes.forEach(f=>{const[p,q]=P(f[0],f[1]);g.fillRect(p-1.5,q-1.5,3,3)});
 g.strokeStyle=css('--ok');g.lineWidth=2.4;g.beginPath();trail.forEach((t,i)=>{const[p,q]=P(t[0],t[1]);i?g.lineTo(p,q):g.moveTo(p,q)});g.stroke();
 const L=s.loc;if(L.x!=null){const[p,q]=P(L.x,L.y);g.fillStyle=css('--ok');g.beginPath();g.arc(p,q,7,0,7);g.fill();
  if(L.hd!=null){g.strokeStyle=css('--ink');g.lineWidth=2;g.beginPath();g.moveTo(p,q);g.lineTo(p+22*Math.cos(L.hd),q-22*Math.sin(L.hd));g.stroke()}}}
// ---- drive control (hold-to-drive; server stops the car if no command for 0.35 s)
const held=new Set(),sl=$('sl_spd'),tr=$('sl_trn');let timer=null;
function post(u,b){return fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})})}
function command(){return{linear:((held.has('up')?1:0)-(held.has('down')?1:0))*(+sl.value),angular:((held.has('left')?1:0)-(held.has('right')?1:0))*(+tr.value)}}
function update(){if(!ctl)return;document.querySelectorAll('.d').forEach(b=>b.classList.toggle('on',held.has(b.dataset.k)));const m=command(),moving=m.linear!==0||m.angular!==0;
 $('cmdv').textContent=moving?`${m.linear.toFixed(2)} m/s, ${m.angular.toFixed(2)} rad/s`:'stopped';
 clearInterval(timer);timer=null;if(moving){const send=()=>post('/cmd',command());send();timer=setInterval(send,100)}else post('/stop')}
function press(k){if(!held.has(k)){held.add(k);update()}}function release(k){if(held.delete(k))update()}function stopAll(){held.clear();update()}
document.querySelectorAll('.d').forEach(b=>{b.onpointerdown=e=>{b.setPointerCapture(e.pointerId);press(b.dataset.k)};
 b.onpointerup=b.onpointercancel=b.onlostpointercapture=()=>release(b.dataset.k)});
$('stop').onclick=stopAll;
sl.oninput=()=>{$('sl_spdv').textContent=(+sl.value).toFixed(2);if(held.size)update()};
tr.oninput=()=>{$('sl_trnv').textContent=(+tr.value).toFixed(2);if(held.size)update()};
const K={ArrowUp:'up',ArrowDown:'down',ArrowLeft:'left',ArrowRight:'right'};
let metricsOn=true;addEventListener('keydown',e=>{if(e.target.tagName==='INPUT')return;if(e.key==='e'||e.key==='E'){if(!e.repeat)post('/metrics',{on:!metricsOn});e.preventDefault();return}if(!ctl&&(e.key==='c'||e.key==='C')){post('/keep',{});e.preventDefault();return}if(!ctl)return;if(e.key===' '){stopAll();e.preventDefault()}else if(K[e.key]){press(K[e.key]);e.preventDefault()}});
addEventListener('keyup',e=>{if(K[e.key])release(K[e.key])});addEventListener('blur',stopAll);document.addEventListener('visibilitychange',stopAll);
$('reset').onclick=()=>{post('/reset');trail=[];fixes=[]};
// ---- live updates
const names=['STOP','FORWARD','BACK','LEFT','RIGHT','?'];const es=new EventSource('/events');
es.onmessage=e=>{const s=last=JSON.parse(e.data),L=s.loc,C=s.car,f=v=>v==null?'-':Math.round(v);if(site&&site.title)$('ttl').textContent=site.title+(L.paused?'  (finished, paused: press c to play again)':'');if(hist&&(L.run!==runId||L.frames-seen>5)){seen=L.frames;runId=L.run;loadHist();return}seen=L.frames;$('dot').style.background=L.ok&&L.frames?css('--ok'):css('--bad');
 if(L.x!=null){trail.push([L.x,L.y]);if(trail.length>20000)trail.shift()}if(L.lse){fixes.push(L.lse);if(fixes.length>20000)fixes.shift()}
 $('pos').textContent=L.x==null?(L.err?'UWB not available':'waiting for UWB'):f(L.x)+', '+f(L.y);$('pos').title=L.err||'';
 $('xt').textContent=f(L.xt)+' / '+f(L.xt_rms);$('fl').textContent=f(L.xt_lse_rms);$('fp').textContent=f(L.xt_rms);if(L.metrics_on!=null)metricsOn=L.metrics_on;$('fst').textContent=metricsOn?(L.final?'final':'running'):'stopped (E)';$('rate').textContent=(L.hz||0).toFixed(1)+' Hz / '+(L.ms||0).toFixed(1)+' ms';
 $('spd').textContent=(C.v==null?'-':f(C.v)+' mm/s')+' / '+(L.hd==null?'-':(L.hd*180/Math.PI).toFixed(0)+'°');
 $('bat').textContent=C.battery==null?'-':C.battery.toFixed(2)+' V';
 $('carst').textContent='car: '+(C.ok?'connected':'not connected');$('carst').title=C.err||'';
 $('car').textContent=C.ok?names[C.mode??5]:'-';$('wh').textContent=C.left==null?'-':C.left.toFixed(2)+' / '+C.right.toFixed(2);
 $('yaw').textContent=C.yaw==null?'-':C.yaw.toFixed(1)+'°';$('flt').textContent=C.fault??'-';draw(s)};
</script></body></html>"""


# builds the HTTP request handler bound to this robot
def make_handler(robot):
    # handler class: one instance per request
    class H(BaseHTTPRequestHandler):
        # silence the per-request console log
        def log_message(self, *a): pass
        # send one reply with a status code and content type
        def _send(self, code, body, ctype='application/json'):
            # text -> bytes
            b = body.encode() if isinstance(body, str) else body
            # status line, headers (type, length), then the body
            self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
        # GET requests
        def do_GET(self):
            # / and /view: send the live page
            if self.path in ('/', '/view'): return self._send(200, VIEW, 'text/html; charset=utf-8')
            if self.path == '/control': return self._send(200, VIEW, 'text/html; charset=utf-8')   # old link: same page
            # site data for the page
            if self.path == '/site':
                # anchors, route, start, default speed/turn,
                return self._send(200, json.dumps(dict(anchors=robot.site['anchors'], route=robot.route.tolist(), start=robot.start,
                                                       # and the LSE error grid as JSON
                                                       speed=robot.a.speed, turn=robot.turn_default, lse_grid=site_lse_grid(robot.site),
                                                       # replay: no drive controls; title names the log file
                                                       **(dict(control=False, title=f'Replay: {Path(robot.a.replay).name}') if robot.a.replay else {}))))
            if self.path == '/trail':                                          # whole current run, so a reloaded page keeps its trails
                # under the lock
                with robot.lock:
                    # run number, both trails, frame count
                    return self._send(200, json.dumps(dict(run=robot.loc['run'], ours=list(robot.hist_est), lse=list(robot.hist_lse), frames=robot.loc['frames'])))
            # live stream (server-sent events)
            if self.path == '/events':
                # stream headers, no caching
                self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.send_header('Cache-Control', 'no-cache'); self.end_headers()
                # the browser can close the stream at any time
                try:
                    # until the program stops
                    while not robot.stop_ev.is_set():
                        # send the snapshot as one event every 100 ms (10 per second)
                        self.wfile.write(f"data: {json.dumps(robot.snapshot())}\n\n".encode()); self.wfile.flush(); time.sleep(0.1)
                # browser gone: end quietly
                except (BrokenPipeError, ConnectionResetError): pass
                # end of this request
                return
            # unknown path
            self._send(404, '{}')
        # POST requests
        def do_POST(self):
            # read the JSON body (empty -> {})
            n = int(self.headers.get('Content-Length', 0) or 0); body = json.loads(self.rfile.read(n) or b'{}') if n else {}
            if self.path == '/cmd':                                             # {"linear": m/s, "angular": rad/s}
                # read the two numbers
                try: lin, ang = float(body.get('linear', 0)), float(body.get('angular', 0))
                # not numbers: reject
                except (TypeError, ValueError): return self._send(400, '{"error":"bad command"}')
                # reject non-finite values and values above 0.5 m/s or 3 rad/s
                if not (math.isfinite(lin) and math.isfinite(ang) and abs(lin) <= 0.50 and abs(ang) <= 3.0):
                    # error reply with the limits
                    return self._send(400, '{"error":"limits: |linear| <= 0.5 m/s, |angular| <= 3 rad/s"}')
                # under the lock
                with robot.lock:
                    # store the command and its time (feeds the dead-man check)
                    robot.lin, robot.ang, robot.cmd_t = lin, ang, time.monotonic()
                    # non-zero command: remember when the robot last drove
                    if lin or ang: robot.drive_t = robot.cmd_t
                # ok
                return self._send(200, '{}')
            # STOP button / key release
            if self.path == '/stop':
                # zero command now
                with robot.lock: robot.lin, robot.ang, robot.cmd_t = 0.0, 0.0, time.monotonic()
                # ok
                return self._send(200, '{}')
            # Reset button: new filter
            if self.path == '/reset': robot.new_pipe(); return self._send(200, '{}')
            # replay: 'c' on the page plays the replay again when it is paused at the end
            if self.path == '/keep':
                if robot.loc.get('paused'): robot.resume = True
                return self._send(200, '{}')
            if self.path == '/metrics':                                        # {"on": false} stops all metrics, true resumes
                # set metrics on/off (no value: toggle)
                with robot.lock: robot.metrics_on = bool(body.get('on', not robot.metrics_on))
                # reply with the new state
                return self._send(200, json.dumps(dict(on=robot.metrics_on)))
            # unknown path
            self._send(404, '{}')
    # return the handler class
    return H


# program entry
def main():
    # default site file and its start block
    site_default = HERE / 'site_robot.json'; st = json.load(open(site_default)).get('start', {})
    # command-line parser; help text = the module docstring
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # site file and web port
    ap.add_argument('--site', default=str(site_default)); ap.add_argument('--port', type=int, default=8080)
    # start point and start heading (defaults from the site file)
    ap.add_argument('--start', default=','.join(f'{v:g}' for v in st.get('xy', [800, 400]))); ap.add_argument('--heading', type=float, default=st.get('heading_deg', 0.0))
    # default drive speed; UWB and car serial devices
    ap.add_argument('--speed', type=float, default=0.12); ap.add_argument('--uwb-port', default=UWB_DEFAULT); ap.add_argument('--car-port', default=CAR_DEFAULT)
    # --no-car: map and numbers only, car port left closed
    ap.add_argument('--no-car', action='store_true', help='live view only: do not open the car UART')
    # --replay: run a recorded log on this computer instead of the serial ports; --rate: replay speed factor
    ap.add_argument('--replay', metavar='LOG', help='replay a recorded *_server_raw.txt log (no serial ports, no car)')
    ap.add_argument('--rate', type=float, default=1.0, help='replay speed: 1 = real time, 4 = 4x faster, 0 = as fast as possible')
    # --once: exit when the replay ends instead of keeping the page open
    ap.add_argument('--once', action='store_true', help='with --replay: exit after one pass through the log')
    # --skip-still: no waiting through standing periods longer than 2 s (frames still go through the filter)
    ap.add_argument('--skip-still', action='store_true', help='with --replay: play standing periods (> 2 s) instantly')
    # read the arguments
    a = ap.parse_args()
    # check which ports (UWB, and car unless --no-car) are already open by another program
    # replay opens no serial port, so there is nothing to check
    busy = {} if a.replay else {name: port_users(dev) for name, dev in (('UWB tag', a.uwb_port), ('car UART', None if a.no_car else a.car_port)) if dev}
    # keep only ports that are in use
    busy = {k: v for k, v in busy.items() if v}
    # any port in use
    if busy:
        # stop with a message naming the program(s) to close first
        sys.exit('Port(s) already in use -- stop that program first (one program per serial port):\n' +
                 '\n'.join(f'  {k}: {u}' for k, v in busy.items() for u in v))
    # create the shared robot state
    robot = Robot(a)
    # UWB thread, plus the car thread unless --no-car
    ths = ([threading.Thread(target=robot.replay_loop, daemon=True), threading.Thread(target=robot.key_loop, daemon=True)] if a.replay else
           # live: UWB thread, plus the car thread unless --no-car
           [threading.Thread(target=robot.uwb_loop, daemon=True)] + ([] if a.no_car else [threading.Thread(target=robot.car_loop, daemon=True)]))
    # start the threads
    for t in ths: t.start()
    # web server on all addresses at the given port
    srv = ThreadingHTTPServer(('0.0.0.0', a.port), make_handler(robot)); srv.daemon_threads = True
    # print the address
    if a.replay: print(f'Replay of {a.replay} at x{a.rate:g}: http://localhost:{a.port}/view    (Ctrl+C to stop)', flush=True)
    else: print(f'Live view + control: http://<pi-address>:{a.port}/view    (Ctrl+C to stop; car is stopped on exit)', flush=True)
    # replay: a helper thread shuts the web server down when the replay sets the stop event (--once)
    if a.replay: threading.Thread(target=lambda: (robot.stop_ev.wait(), srv.shutdown()), daemon=True).start()
    # serve until Ctrl+C
    try: srv.serve_forever()
    # Ctrl+C: leave the loop
    except KeyboardInterrupt: pass
    # always clean up
    finally:
        # tell threads to stop; close the server socket
        robot.stop_ev.set(); srv.server_close()
        # wait up to 3 s for each thread (car thread sends STOP)
        for t in ths: t.join(3)
        # close the log file
        robot.raw.close(); print('stopped', flush=True)


# run main() only when started as a program, not when imported
if __name__ == '__main__':
    # start the program
    main()
