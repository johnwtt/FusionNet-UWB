#!/usr/bin/env python3
"""
run_device.py -- run the localisation pipeline on the Raspberry Pi. Needs python3 + numpy (pyserial only for --serial).

Input: one line per UWB epoch, same columns as the logs:  timestamp,d0,d1,d2,d3,v_mm_s[,heading_deg]
  timestamp in s (or ISO date-time), ranges in mm (anchor order of the site file), wheel speed in mm/s,
  heading_deg = robot heading in degrees (used only by sites with a 'heading' block, e.g. Room 315).
Output: one CSV line per epoch on stdout:  timestamp,x_mm,y_mm,proc_ms   (+ optional UDP JSON datagrams)

  python3 run_device.py --site site_room315.json < /dev/ttyACM0            # lines from any source on stdin
  python3 run_device.py --site site_room0.json --serial /dev/ttyACM0 --baud 115200
  python3 run_device.py --site site_room0.json --file data3.txt --realtime  # replay a log at its recorded rate
  python3 run_device.py --site site_room315.json --serial /dev/ttyACM0 --udp 192.168.1.10:5005

One input stream is processed in order on one core (each estimate depends on the previous one). To use all four
cores of the Pi, run one process per tag / input stream; numpy is limited to one thread per process.
"""
# os is needed first to set environment variables before numpy loads
import os
# one thread for numpy's math libraries (matrices are tiny, threads only add overhead)
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')   # tiny matrices: threads only cost
# command line, stdin/stdout, timing, JSON, radians, UDP socket
import argparse, sys, time, json, math, socket
# parse ISO date-time timestamps
from datetime import datetime
# file paths
from pathlib import Path
# the fusion filter
from uwb_pipeline import Pipeline

# folder of this file (default weights live here)
HERE = Path(__file__).resolve().parent


# turn one CSV text line into (t, ranges, wheel speed, heading) or None
def parse(line):
    # split the line at commas
    p = line.strip().split(',')
    # skip lines with fewer than 6 fields or a non-numeric first range (header or junk)
    if len(p) < 6 or not p[1].replace('.', '', 1).replace('-', '', 1).isdigit(): return None      # header / junk
    # timestamp as seconds
    try: t = float(p[0])
    # otherwise as ISO date-time, converted to seconds
    except ValueError: t = datetime.fromisoformat(p[0]).timestamp()
    # optional 7th field: heading in degrees -> radians; missing -> None
    hd = math.radians(float(p[6])) if len(p) > 6 and p[6] != '' else None
    # return time, 4 ranges, wheel speed, heading
    return t, [float(x) for x in p[1:5]], float(p[5]), hd


# generator: yields input text lines from serial, file or stdin
def lines(a):
    # --serial given: read a serial port
    if a.serial:
        import serial                                                          # pip install pyserial
        # open the port with 1 s read timeout
        port = serial.Serial(a.serial, a.baud, timeout=1.0)
        # read forever
        while True:
            # one line of bytes
            raw = port.readline()
            # non-empty: decode to text and yield
            if raw: yield raw.decode('ascii', 'ignore')
    # --file given: read a log file
    elif a.file:
        # open it
        with open(a.file) as fh:
            # first log time and wall-clock start (for --realtime)
            first, t0w = None, time.perf_counter()
            # every line of the file
            for line in fh:
                # --realtime and a valid data line
                if a.realtime and (r := parse(line)) is not None:
                    # remember the first log time
                    first = r[0] if first is None else first
                    # how long to wait so the replay keeps the logged timing
                    wait = (r[0] - first) - (time.perf_counter() - t0w)
                    # wait if ahead
                    if wait > 0: time.sleep(wait)
                # hand the line on
                yield line
    # neither: read stdin
    else:
        # yield every stdin line
        yield from sys.stdin


# program entry
def main():
    # command-line parser; help text = module docstring
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # site file (required) and weights file (default next to this script)
    ap.add_argument('--site', required=True); ap.add_argument('--weights', default=str(HERE / 'kalmannet_c.npz'))
    # serial port and baud rate
    ap.add_argument('--serial'); ap.add_argument('--baud', type=int, default=115200)
    # log file and real-time replay switch
    ap.add_argument('--file'); ap.add_argument('--realtime', action='store_true')
    ap.add_argument('--udp', help='host:port to send {"t","x","y"} JSON datagrams to')
    # read the arguments
    a = ap.parse_args()
    # site path as given, or looked up next to this script
    site = a.site if Path(a.site).exists() else HERE / a.site
    pipe = Pipeline.load(site, a.weights); use_heading = pipe.heading is not None or pipe.uni is not None   # odometry model needs heading
    # no UDP output by default
    udp = None
    # --udp host:port given
    if a.udp:
        # split host and port; make a UDP socket
        host, port = a.udp.rsplit(':', 1); udp = (socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, int(port)))
    # write the output CSV header
    out = sys.stdout; out.write('timestamp,x_mm,y_mm,proc_ms\n')
    # every input line
    for line in lines(a):
        # parse it
        r = parse(line)
        # skip header/junk
        if r is None: continue
        # unpack; start timer
        t, d, v, hd = r; t0 = time.perf_counter()
        # one filter step; pass the heading only if the site uses it
        x, y = pipe.step(t, d, v, hd if use_heading else None)
        # processing time in ms
        ms = (time.perf_counter() - t0) * 1e3
        # write one output line and flush so readers see it at once
        out.write(f'{t:.3f},{x:.1f},{y:.1f},{ms:.2f}\n'); out.flush()
        # also send the position as a JSON datagram
        if udp: udp[0].sendto(json.dumps({'t': t, 'x': round(float(x), 1), 'y': round(float(y), 1)}).encode(), udp[1])


# run main() only when started as a program
if __name__ == '__main__':
    # start
    main()
