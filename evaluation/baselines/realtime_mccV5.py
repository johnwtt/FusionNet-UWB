#!/usr/bin/env python3
"""
realtime_sfmccukf.py
====================
Dinh vi realtime UWB + Odometry/IMU, chon thuat toan bang --algo:
    LSE | SF-KF | SF-UKF | MCCUKF | GUKF | SF-MCCUKF   (mac dinh SF-MCCUKF)

  - Moi thuat toan cap nhat moi ban tin anchor. LSE chi doi du 4 anchor lan dau.
  - Chi khoi tao va chay thuat toan duoc chon bang --algo.
    Khong tinh LSE doi chieu khi chon thuat toan khac.
  - V5 LSE: anchor 0 lam moc, chi 3 cap (0,1), (0,2), (0,3).
    Giai tuyen tinh moi phep do, dung range moi nhat cua cac anchor con lai.
  - SF-MCCUKF dung bandwidth co dinh SFMCC_KERN_BW.
  - CSV: timestamp,elapsed_sec,X_<algo>_mm,Y_<algo>_mm,robot_v,robot_deg,anchor_id,range_raw_3d
    CSV chi co toa do cua thuat toan duoc chon.
  - robot_v theo mm/s; --v-scale tuy chinh van toc dau vao bo loc.
"""

import argparse
import csv
from datetime import datetime
import json
import math
import socket
from pathlib import Path
from queue import Queue, Empty
import re
import sys
import threading
import time

import numpy as np

from uwb_common import (
    load_anchor_setup, auto_detect_ports, resolve_file,
    RobotReader, CirReader, SimReaderThread, KeyboardTeleop, KeyboardListener,
    DEFAULT_CIR_PORT, DEFAULT_CIR_BAUD,
    DEFAULT_ROBOT_PORT, DEFAULT_ROBOT_BAUD,
    DEFAULT_TELEOP_SPEED, DEFAULT_TELEOP_TURN,
    N_CIR, N_META_FIELDS
)

# ========================================================================
#  ANCHORS (duoc gan luc chay tu setup.txt, xem set_anchors)
# ========================================================================
ANCHORS = np.zeros((4, 2), dtype=float)


def set_anchors(arr):
    global ANCHORS
    ANCHORS = np.array(arr, dtype=float)


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def wrap_rad(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# Noise parameters (keep realtime and offline synchronized).
SFKF_R_UWB = 75.439
SFKF_R_IMU_V = 18.0189
SFKF_R_IMU_THETA = 6.98898
SFKF_Q_XY = 6.95907
SFKF_Q_V = 10.51466
SFKF_Q_THETA = 0.00321224

UKF_R_UWB_BASE = 20.3799
UKF_R_IMU_V = 12.7412
UKF_R_IMU_THETA = 10.00225
UKF_Q_XY = 0.000426029
UKF_Q_V = 106.11
UKF_Q_THETA = 0.20482

UKF_ALPHA       = 1e-3
UKF_BETA        = 2.0
UKF_KAPPA       = 0.0

SFMCC_KERN_BW = 402.047
SFMCC_R_UWB = 5.3323
SFMCC_R_IMU_V = 20.59448
SFMCC_R_IMU_THETA = 0.2694
SFMCC_LAM_MIN = 0.53961
SFMCC_Q_XY = 0.000158799
SFMCC_Q_V = 0.0242898
SFMCC_Q_THETA = 0.000358905
SFMCC_LAM_MAX = 21.1047
SFMCC_ALPHA     = 1e-3
SFMCC_BETA      = 2.0
SFMCC_KAPPA     = 0.0

MCC_KERN_BW = 256.8
MCC_R_UWB = 25.356
MCC_LAM_MIN = 0.0125305
MCC_Q_XY = 0.0100091
MCC_LAM_MAX = 20.3877
MCC_ALPHA       = 1e-3
MCC_BETA        = 2.0
MCC_KAPPA       = 0.0

GUKF_ALPHA   = 1e-3
GUKF_BETA    = 2.0
GUKF_KAPPA   = 0.0
GUKF_Q_XY = 21.1681
GUKF_Q_V = 3.18574
GUKF_R_UWB = 75.0368
GUKF_GAUSS_SIGMA_SAMPLES = 10
GUKF_GAUSS_WIN_LEN = 3


# ========================================================================
#  TRACKERS (tu mcc_offline.py; innovation theta duoc wrap ve [-pi, pi))
# ========================================================================
from mcc_events import EventTracker

class LSETracker(EventTracker):
    """Linear LSE using anchor 0 as the only reference anchor.

    Uses all four ranges in three difference equations; no all-pairs
    system and no nonlinear refinement. Once all four ranges are known,
    recompute on every event using the latest range from each anchor.
    """
    label = 'LSE'

    def __init__(self):
        super().__init__(ANCHORS, -1, [1., 1.], 1.)

    def step(self, dt, anchor_index, distance, v_mm_s, theta_deg):
        """Wait for all anchors once, then solve for every new range."""
        aid = int(anchor_index)
        self.ranges[aid] = distance
        if np.isfinite(self.ranges).all():
            # Anchor 0 is the reference: only (0,1), (0,2), (0,3).
            # Solve in coordinates relative to anchor 0, then return the
            # position in the original setup/map coordinate system.
            relative = self.anchors[1:] - self.anchors[0]
            A = 2.0 * relative
            b = (self.ranges[0]**2 - self.ranges[1:]**2
                 + np.sum(relative**2, axis=1))
            local_position, *_ = np.linalg.lstsq(A, b, rcond=None)
            pos = local_position + self.anchors[0]
            if np.isfinite(pos).all():
                self.x[:2] = pos
                self.initialized = True
        return self.x[:2].copy() if self.initialized else np.full(2, np.nan)


class SFKFTracker(EventTracker):
    label = 'SF-KF'

    def __init__(self):
        super().__init__(ANCHORS, 0, [SFKF_Q_XY, SFKF_Q_XY, SFKF_Q_V, SFKF_Q_THETA], SFKF_R_UWB, SFKF_R_IMU_V, SFKF_R_IMU_THETA)


class SFUKFTracker(EventTracker):
    label = 'SF-UKF'

    def __init__(self):
        super().__init__(ANCHORS, 1, [UKF_Q_XY, UKF_Q_XY, UKF_Q_V, UKF_Q_THETA], UKF_R_UWB_BASE, UKF_R_IMU_V, UKF_R_IMU_THETA, UKF_ALPHA, UKF_BETA, UKF_KAPPA)


class SFMCCUKFTracker(EventTracker):
    label = 'SF-MCCUKF'

    def __init__(self):
        super().__init__(ANCHORS, 2, [SFMCC_Q_XY, SFMCC_Q_XY, SFMCC_Q_V, SFMCC_Q_THETA], SFMCC_R_UWB, SFMCC_R_IMU_V, SFMCC_R_IMU_THETA, SFMCC_ALPHA, SFMCC_BETA, SFMCC_KAPPA, SFMCC_KERN_BW, (SFMCC_LAM_MIN, SFMCC_LAM_MAX))


class MCCUKFTracker(EventTracker):
    label = 'MCCUKF'

    def __init__(self):
        super().__init__(ANCHORS, 3, [MCC_Q_XY, MCC_Q_XY], MCC_R_UWB, alpha=MCC_ALPHA, beta=MCC_BETA, kappa=MCC_KAPPA, bw=MCC_KERN_BW, limits=(MCC_LAM_MIN, MCC_LAM_MAX))


class GUKFTracker(EventTracker):
    label = 'GUKF'

    def __init__(self):
        super().__init__(ANCHORS, 4, [GUKF_Q_XY, GUKF_Q_XY, GUKF_Q_V, GUKF_Q_V], GUKF_R_UWB, alpha=GUKF_ALPHA, beta=GUKF_BETA, kappa=GUKF_KAPPA, sigma=GUKF_GAUSS_SIGMA_SAMPLES, window=GUKF_GAUSS_WIN_LEN)


ALL_ALGOS = ['LSE', 'SF-KF', 'SF-UKF', 'GUKF', 'MCCUKF', 'SF-MCCUKF']
TRACKERS = {'LSE': LSETracker, 'SF-KF': SFKFTracker, 'SF-UKF': SFUKFTracker,
            'SF-MCCUKF': SFMCCUKFTracker, 'MCCUKF': MCCUKFTracker, 'GUKF': GUKFTracker}
USES_IMU = ('SF-KF', 'SF-UKF', 'SF-MCCUKF')


# ========================================================================
#  WRAPPER REALTIME: chi chay thuat toan duoc chon
# ========================================================================
class RealtimeTracker:
    def __init__(self, algo, anchors, anchor_height=1200.0,
                 theta_sign=-1.0, theta_offset=0.0, v_scale=1.0):
        self.algo = algo
        self.anchors = anchors
        self.anchor_keys = sorted(list(anchors.keys()))
        if len(self.anchor_keys) != 4:
            raise ValueError(f"Can dung dung 4 anchor trong setup, hien co {len(self.anchor_keys)}")
        set_anchors([anchors[k] for k in self.anchor_keys])
        self.h = float(anchor_height)
        self.theta_sign = float(theta_sign)
        self.theta_offset = float(theta_offset)
        self.v_scale = float(v_scale)
        self.core = TRACKERS[algo]()
        self.state = np.full(2, np.nan) if algo == 'LSE' else ANCHORS.mean(axis=0).copy()
        self.last_ts = None

    @property
    def initialized(self):
        return getattr(self.core, 'initialized', True)

    @property
    def lam(self):
        return getattr(self.core, '_adapt_lam', None)

    def project_3d_to_2d(self, r3d: float) -> float:
        r2 = r3d * r3d - self.h * self.h
        return float(np.sqrt(max(10.0, r2)))

    def convert_imu(self, v, deg):
        """(robot_v, robot_deg) -> (v mm/s, theta deg) dua vao bo loc."""
        v_mm_s = float(v if v is not None else 0.0) * self.v_scale
        th = wrap_deg(self.theta_sign * float(deg if deg is not None else 0.0) + self.theta_offset)
        return v_mm_s, th

    def process_measurement(self, timestamp, aid, distance, v, deg):
        dt = timestamp-self.last_ts if self.last_ts is not None else 0.05
        self.last_ts = timestamp
        v_mm_s, theta = self.convert_imu(v, deg)
        pos = self.core.step(
            dt, self.anchor_keys.index(aid), self.project_3d_to_2d(distance),
            v_mm_s, theta)
        if np.isfinite(pos).all():
            self.state = pos.copy()
        ranges_2d = {key: float(self.core.ranges[i]) for i, key in enumerate(self.anchor_keys)
                     if np.isfinite(self.core.ranges[i])}
        return self.state.copy(), pos.copy() if self.algo == 'LSE' else None, ranges_2d


# ========================================================================
#  ROUTE: TCP SERVER -> UI.py  (chi bat khi dung --route)
# ========================================================================
DEFAULT_WAYPOINTS = np.array([[800.0, 400.0], [3200.0, 400.0], [3200.0, 8000.0],
                              [800.0, 8000.0], [800.0, 400.0]], dtype=float)


def parse_waypoints(text: str) -> np.ndarray:
    """'800,400;3000,400;3000,8000' -> array Nx2"""
    pts = []
    for tok in text.replace(' ', '').split(';'):
        if not tok:
            continue
        x, y = tok.split(',')
        pts.append([float(x), float(y)])
    if len(pts) < 2:
        raise ValueError("--waypoints can it nhat 2 diem")
    return np.array(pts, dtype=float)


def short_id(aid: str) -> str:
    return aid.lower().replace("0x", "")


def build_config(algo, anchors, anchor_keys, waypoints, tag) -> dict:
    return {"event": "config", "tag": tag, "algo": algo, "file": "live",
            "anchors": [list(map(float, anchors[k])) for k in anchor_keys],
            "anchor_ids": [short_id(k) for k in anchor_keys],
            "waypoints": waypoints.tolist()}


class RouteServer:
    def __init__(self, host: str, port: int, config: dict):
        self.config = config
        self._clients = []
        self._lock = threading.Lock()
        self.has_client = threading.Event()
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind((host, port))
        self._srv.listen(4)
        self._running = True
        self.host, self.port = host, port

    def start(self):
        threading.Thread(target=self._accept_loop, daemon=True).start()
        print(f"[ROUTE] Đang lắng nghe {self.host}:{self.port}  (UI.py --host <IP_PI> --port {self.port})")

    def _accept_loop(self):
        while self._running:
            try:
                conn, addr = self._srv.accept()
            except OSError:
                break
            try:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                conn.settimeout(2.0)
                conn.sendall((json.dumps(self.config) + "\n").encode())
            except OSError:
                conn.close()
                continue
            with self._lock:
                self._clients.append(conn)
            self.has_client.set()
            print(f"\n[ROUTE] UI kết nối: {addr[0]}:{addr[1]}")

    def broadcast(self, obj: dict):
        data = (json.dumps(obj) + "\n").encode()
        with self._lock:
            alive = []
            for c in self._clients:
                try:
                    c.sendall(data)
                    alive.append(c)
                except OSError:
                    try:
                        c.close()
                    except OSError:
                        pass
            self._clients = alive

    def close(self):
        self._running = False
        with self._lock:
            for c in self._clients:
                try:
                    c.close()
                except OSError:
                    pass
            self._clients = []
        try:
            self._srv.close()
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser(
        description="Dinh vi realtime UWB + Odometry/IMU (chon thuat toan bang --algo)."
    )
    parser.add_argument("--algo", default="SF-MCCUKF", choices=ALL_ALGOS,
                        help="Thuat toan: LSE, SF-KF, SF-UKF, GUKF, MCCUKF, SF-MCCUKF")
    parser.add_argument("--raw", type=str, default=None, metavar="FILE",
                        help="Chi ghi du lieu tung anchor (khong chay algo/route); v theo mm/s")
    parser.add_argument("--cir-port", type=str, default=None, help=f"Cong Serial UWB CIR (mac dinh: {DEFAULT_CIR_PORT})")
    parser.add_argument("--cir-baud", type=int, default=DEFAULT_CIR_BAUD, help=f"Baudrate CIR ({DEFAULT_CIR_BAUD})")
    parser.add_argument("--robot-port", type=str, default=None, help=f"Cong Robot STM32 (mac dinh: {DEFAULT_ROBOT_PORT})")
    parser.add_argument("--robot-baud", type=int, default=DEFAULT_ROBOT_BAUD, help=f"Baudrate Robot ({DEFAULT_ROBOT_BAUD})")
    parser.add_argument("--no-robot", action="store_true", help="Chay UWB doc lap (khong can xe robot, v=0)")
    parser.add_argument("--setup", type=str, default="setup.txt", help="File toa do Anchor (setup.txt)")
    parser.add_argument("--height", "-H", type=float, default=1200.0, help="Do cao anchor so voi Tag (mm, mac dinh 1200)")
    parser.add_argument("-o", "--output", type=str, default=None, help="File CSV ket qua (mac dinh result_<algo>.csv)")
    parser.add_argument("--sim", type=str, default=None, help="File CSV de replay gia lap")
    parser.add_argument("--sim-fps", type=float, default=20.0, help="Toc do replay gia lap (Hz)")
    parser.add_argument("--speed", type=float, default=DEFAULT_TELEOP_SPEED, help=f"Van toc lai xe tien/lui (m/s, mac dinh: {DEFAULT_TELEOP_SPEED})")
    parser.add_argument("--turn", type=float, default=DEFAULT_TELEOP_TURN, help=f"Van toc lai xe xoay (rad/s, mac dinh: {DEFAULT_TELEOP_TURN})")
    parser.add_argument("--no-teleop", action="store_true", help="Tat dieu khien xe bang ban phim")
    parser.add_argument("--theta-sign", type=float, default=-1.0,
                        help="Dau cua robot_deg -> theta (mac dinh -1, giong EKF cu: theta=-deg)")
    parser.add_argument("--theta-offset", type=float, default=0.0,
                        help="(deg) cong them vao theta de 0 deg = truc +X he anchor")
    parser.add_argument("--v-scale", type=float, default=1.0, help="He so doi robot_v sang mm/s")
    # forward realtime sang UI.py (khong bat buoc)
    parser.add_argument("--route", action="store_true", help="Phat realtime sang UI.py qua TCP")
    parser.add_argument("--route-host", default="0.0.0.0", help="Dia chi lang nghe (mac dinh 0.0.0.0)")
    parser.add_argument("--route-port", type=int, default=9001, help="Cong TCP cho UI.py (mac dinh 9001)")
    parser.add_argument("--route-wait", type=float, default=120.0,
                        help="Giay cho UI ket noi truoc khi chay (0 = khong cho)")
    parser.add_argument("--tag", default="TAG1", help="Ten tag hien tren UI")
    parser.add_argument("--waypoints", default=None,
                        help="Lo trinh ve tren UI, vd: '800,400;3200,400;3200,8000;800,8000;800,400'")
    args = parser.parse_args()
    if not math.isfinite(args.v_scale) or args.v_scale <= 0:
        parser.error("--v-scale phai huu han va > 0")

    algo = args.algo
    out_filename = args.output or f"result_{algo}.csv"
    tag = algo.replace("-", "")
    raw_only = bool(args.raw)   # --raw: chi ghi du lieu tho, KHONG chay thuat toan / CSV / route

    print("=" * 72)
    if raw_only:
        print("      🚀 CHẾ ĐỘ GHI DỮ LIỆU THÔ (--raw): không chạy thuật toán")
    else:
        print(f"      🚀 CHƯƠNG TRÌNH ĐỊNH VỊ REALTIME: {algo}")
    print(f"      📐 Độ cao Anchor Tag H : {args.height:.1f} mm | UWB + Odometry/IMU")
    print("=" * 72)

    anchors = load_anchor_setup(args.setup)
    anchor_keys = sorted(list(anchors.keys()))
    print("[*] Tọa độ Anchor hệ quy chiếu:")
    for aid in anchor_keys:
        p = anchors[aid]
        print(f"    • {aid}: X = {p[0]:8.1f} mm ({p[0]/1000:5.2f} m), Y = {p[1]:8.1f} mm ({p[1]/1000:5.2f} m)")

    if raw_only and args.route:
        print("⚠️ --raw: bỏ qua --route (không chạy thuật toán).")
    if not raw_only and algo in USES_IMU and args.no_robot and not args.sim:
        print(f"⚠️ {algo} cần IMU (v, theta) nhưng đang --no-robot → v=0, kết quả sẽ sai.")

    server = None
    if args.route and not raw_only:
        try:
            waypoints = parse_waypoints(args.waypoints) if args.waypoints else DEFAULT_WAYPOINTS
            server = RouteServer(args.route_host, args.route_port,
                                 build_config(algo, anchors, anchor_keys, waypoints, args.tag))
        except (ValueError, OSError) as e:
            print(f"❌ Không bật được --route: {e}")
            sys.exit(1)
        server.start()
        if args.route_wait > 0:
            print(f"[ROUTE] Chờ UI kết nối (tối đa {args.route_wait:.0f}s)...")
            if server.has_client.wait(args.route_wait):
                time.sleep(0.3)
            else:
                print("[ROUTE] Hết thời gian chờ, vẫn chạy (chưa có UI).")

    stop_event = threading.Event()
    cir_queue = Queue()

    sim_reader = None
    robot_reader = None
    cir_reader = None
    kb_teleop = None

    if args.sim:
        print(f"[*] Chế độ GIẢ LẬP: Replay từ {args.sim} ({args.sim_fps} Hz)...")
        sim_reader = SimReaderThread(args.sim, args.sim_fps, cir_queue, stop_event)
        sim_reader.start()
        time.sleep(0.3)
    else:
        if not args.no_robot:
            cir_port, robot_port = auto_detect_ports(args.cir_port, args.robot_port)
        else:
            cir_port = args.cir_port or DEFAULT_CIR_PORT
            robot_port = None

        cir_reader = CirReader(cir_port, args.cir_baud, cir_queue, stop_event)
        cir_reader.start()
        time.sleep(0.3)
        if not cir_reader.connected:
            print(f"❌ Lỗi mở cổng UWB CIR {cir_port}: {cir_reader.last_error}")
            sys.exit(1)
        print(f"✅ Đã kết nối UWB CIR   : {cir_port} @ {args.cir_baud} baud")

        if not args.no_robot and robot_port:
            robot_reader = RobotReader(robot_port, args.robot_baud, stop_event)
            robot_reader.start()
            time.sleep(0.3)
            if robot_reader.connected:
                print(f"✅ Đã kết nối Robot STM32: {robot_port} @ {args.robot_baud} baud")
                if not args.no_teleop:
                    kb_teleop = KeyboardTeleop(robot_reader, stop_event, speed=args.speed, turn=args.turn)
                    robot_reader.kb_listener = kb_teleop
                    kb_teleop.start()
            else:
                print(f"⚠️ Không nhận được phản hồi từ Robot {robot_port}; chạy chế độ UWB độc lập.")
                robot_reader = None

    log_file = None
    raw_file = None
    csv_writer = None
    try:
        if raw_only:
            raise StopIteration
        log_file = open(out_filename, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(log_file)
        # Ten cot X_<TAG>_mm / Y_<TAG>_mm phai khop plot_trajectories_comparison.py
        # (regex X_(\w+?)_mm) nen TAG bo dau '-' (SF-MCCUKF -> SFMCCUKF).
        header = ["timestamp", "elapsed_sec", f"X_{tag}_mm", f"Y_{tag}_mm"]
        header += ["robot_v", "robot_deg", "anchor_id", "range_raw_3d"]
        csv_writer.writerow(header)
        log_file.flush()
        print(f"📁 Tệp CSV kết quả      : {Path(out_filename).resolve()}")
    except StopIteration:
        pass
    except Exception as e:
        print(f"❌ Không thể tạo file CSV: {e}")
        sys.exit(1)

    if args.raw:
        try:
            raw_file = open(args.raw, "w", encoding="utf-8")
            raw_file.write("timestamp,anchor_id,range_raw_3d,robot_v,robot_deg\n")
            raw_file.flush()
            print(f"📁 Tệp dữ liệu thô      : {Path(args.raw).resolve()}")
        except Exception as e:
            print(f"❌ Không thể tạo file raw: {e}")
            sys.exit(1)

    try:
        tracker = RealtimeTracker(
            algo, anchors, anchor_height=args.height,
            theta_sign=args.theta_sign, theta_offset=args.theta_offset,
            v_scale=args.v_scale)
    except ValueError as e:
        print(f"❌ {e}")
        sys.exit(1)

    cur_pos = None
    print("-" * 72)
    print("▶️ BẮT ĐẦU GHI DỮ LIỆU THÔ" if raw_only else f"▶️ BẮT ĐẦU ĐỊNH VỊ REALTIME: {algo}")
    if kb_teleop and kb_teleop.enabled:
        print("🕹️ ĐIỀU KHIỂN XE BẰNG BÀN PHÍM:")
        print(f"   [↑] / [W]: Tiến ({args.speed:.2f} m/s)   | [↓] / [S]: Lùi (-{args.speed:.2f} m/s)")
        print(f"   [←] / [A]: Xoay trái ({args.turn:.2f} rad/s) | [→] / [D]: Xoay phải (-{args.turn:.2f} rad/s)")
        print("   [+] / [-]: Tăng/Giảm tốc độ (±0.04) | [Space]: Phanh dừng khẩn cấp")
        print("   [Q] / [Ctrl+C]: Dừng xe và lưu file")
        print("   * Giữ phím để lái xe; thả phím xe tự hãm dừng sau 0.45s.")
    else:
        print("   Nhấn [Ctrl + C] bất kỳ lúc nào để dừng và lưu dữ liệu.")
    print("-" * 72)

    total_records = 0
    cycle_count = 0
    n_raw = 0
    raw_t0 = None
    start_time = time.time()
    last_print = start_time
    last_uwb_notice = start_time
    received_frames = 0
    rejected_frames = 0
    last_rejection = ''


    try:
        while not stop_event.is_set():
            if robot_reader and robot_reader.check_done():
                print("\n🏁 Tín hiệu từ Robot: Đã hoàn thành lộ trình ($DONE)!")
                break

            try:
                recv_time, raw_line = cir_queue.get(timeout=0.1)
            except Empty:
                now = time.time()
                if now - last_uwb_notice >= 5.0:
                    last_uwb_notice = now
                    byte_count = getattr(cir_reader, 'bytes_received', 0)
                    error = getattr(cir_reader, 'last_error', None)
                    print(f"\n[UWB] Chua co frame moi: bytes={byte_count}, "
                          f"frames={received_frames}, bo_qua={rejected_frames}, "
                          f"ket_qua={total_records}; loi={error or last_rejection or 'khong'}", flush=True)
                continue

            received_frames += 1
            clean_line = raw_line.rstrip("|").strip()
            parts = [p.strip() for p in clean_line.split(",") if p.strip()]
            if len(parts) != N_META_FIELDS + N_CIR:
                rejected_frames += 1
                last_rejection = f'frame co {len(parts)} truong, can {N_META_FIELDS + N_CIR}'
                if rejected_frames <= 3:
                    print(f"\n[UWB] Bo qua: {last_rejection}; dau frame={clean_line[:100]!r}", flush=True)
                continue

            raw_aid = parts[0].strip().lower()
            m = re.search(r"(0x[0-9a-f]{4})$", raw_aid)
            if not m:
                rejected_frames += 1
                last_rejection = f'anchor ID khong hop le: {raw_aid!r}'
                continue
            aid = m.group(1)
            if aid not in anchors:
                rejected_frames += 1
                last_rejection = f'anchor {aid} khong co trong setup'
                continue

            try:
                rng_raw = float(parts[1])
                if not (100.0 <= rng_raw <= 30000.0):
                    rejected_frames += 1
                    last_rejection = f'range ngoai gioi han: {rng_raw}'
                    continue
            except (ValueError, TypeError):
                rejected_frames += 1
                last_rejection = f'range khong phai so: {parts[1]!r}'
                continue

            cur_v, cur_deg = 0.0, 0.0
            if robot_reader:
                cur_v, cur_deg, _ = robot_reader.get_latest()
            elif sim_reader:
                cur_v, cur_deg, _ = sim_reader.get_latest()

            if raw_file:
                raw_file.write(f"{recv_time:.6f},{aid},{rng_raw:.6f},{cur_v:.6f},{cur_deg:.6f}\n")
                n_raw += 1
                if n_raw % 10 == 0:
                    raw_file.flush()
            if raw_only:
                total_records += 1
                continue

            cur_pos, _, cur_r2d = tracker.process_measurement(
                recv_time, aid, rng_raw, cur_v, cur_deg)
            # The first four measurements are startup samples; keep them off the UI.
            if (server and total_records >= 4 and tracker.initialized
                    and np.isfinite(cur_pos).all()):
                v_f, th_f = tracker.convert_imu(cur_v, cur_deg)
                server.broadcast({
                    "tag": args.tag, "algo": algo, "t": recv_time-start_time,
                    "x": float(cur_pos[0]), "y": float(cur_pos[1]),
                    "v": v_f, "theta": th_f, "log": tracker.core.get_log_str(),
                    "anchors": [{"id": short_id(k), "dist": float(cur_r2d.get(k, 0.0)),
                                 "los": 1, "prob_nlos": 0.0, "active": k in cur_r2d}
                                for k in anchor_keys],
                })

            total_records += 1
            now = time.time()
            elapsed_sec = round(now - start_time, 4)

            row = [
                f"{recv_time:.4f}",
                f"{elapsed_sec:.2f}",
                f"{cur_pos[0]:.2f}",
                f"{cur_pos[1]:.2f}",
            ]
            row += [f"{cur_v:.2f}", f"{cur_deg:.2f}", aid, f"{rng_raw:.2f}"]
            csv_writer.writerow(row)

            if total_records % 10 == 0:
                log_file.flush()

            if now - last_print >= 0.2:
                last_print = now
                cycle_count += 1
                fps = total_records / max(1e-3, now - start_time)
                t_str = datetime.fromtimestamp(recv_time).strftime("%H:%M:%S.%f")[:-4]

                x_mm = cur_pos[0]
                y_mm = cur_pos[1]

                teleop_tag = f"[{kb_teleop.get_status_str():^9}] " if kb_teleop and kb_teleop.enabled else ""
                init_tag = "" if tracker.initialized else "[INIT] "

                print(
                    f"\r[{t_str}] [{algo} #{cycle_count:<4} {fps:4.1f}Hz] {teleop_tag}{init_tag}"
                    f"X: {x_mm:7.1f} mm ({x_mm/1000.0:5.2f} m)  |  "
                    f"Y: {y_mm:7.1f} mm ({y_mm/1000.0:5.2f} m)  |  "
                    f"V: {cur_v:4.1f} mm/s  Yaw: {cur_deg:5.1f}°  | Ghi: {total_records} mẫu ",
                    end="",
                    flush=True
                )

    except KeyboardInterrupt:
        print("\n\n⚠️ Đã nhận tín hiệu dừng từ người dùng (Ctrl + C)...")
    except Exception as e:
        print(f"\n\n❌ Lỗi trong quá trình hoạt động: {e}", file=sys.stderr)
    finally:
        stop_event.set()
        if kb_teleop:
            try:
                kb_teleop.stop()
            except Exception:
                pass
        if robot_reader:
            try:
                robot_reader.send_stop()
                robot_reader.join(timeout=0.5)
            except Exception:
                pass
        if cir_reader:
            try:
                cir_reader.join(timeout=0.5)
            except Exception:
                pass
        if sim_reader:
            try:
                sim_reader.join(timeout=0.5)
            except Exception:
                pass

        if log_file:
            log_file.flush()
            log_file.close()
        if raw_file:
            raw_file.flush()
            raw_file.close()
        if server:
            server.close()

        duration = time.time() - start_time
        print("=" * 72)
        print(f"              🎉 ĐÃ HOÀN THÀNH VÀ LƯU DỮ LIỆU {'THÔ' if raw_only else 'ĐỊNH VỊ ' + algo}")
        print("=" * 72)
        if not raw_only:
            print(f"• File CSV kết quả         : {Path(out_filename).resolve()}")
        if args.raw:
            print(f"• File dữ liệu thô         : {Path(args.raw).resolve()} ({n_raw} chu kỳ)")
        print(f"• Chiều cao Anchor Tag H   : {args.height:.1f} mm")
        print(f"• Tổng số mẫu đã lưu      : {total_records} bản ghi")
        print(f"• Tổng thời gian thu thập  : {duration:.2f} giây ({total_records/max(0.1, duration):.1f} Hz)")
        if cur_pos is not None:
            print(f"• Tọa độ {algo} kết thúc   : X = {cur_pos[0]:+.1f} mm ({cur_pos[0]/1000.0:+.3f} m)")
            print(f"                             Y = {cur_pos[1]:+.1f} mm ({cur_pos[1]/1000.0:+.3f} m)")
        print("=" * 72)

    return 0


if __name__ == "__main__":
    sys.exit(main())
