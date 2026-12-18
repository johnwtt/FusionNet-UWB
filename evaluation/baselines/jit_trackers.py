"""Numba replay of the shared per-anchor update used by mcc_offline."""
import math
import time
import numpy as np
from numba import njit
from mcc_events import event_update

_update = njit(cache=True)(event_update)

@njit(cache=True)
def _run(rows, anchors, mode, q, r, rv, rt, alpha, beta, kappa, bw, low, high, sigma, window):
    n = len(q)
    x = np.zeros(n)
    x[0] = anchors[:, 0].mean()
    x[1] = anchors[:, 1].mean()
    P = np.eye(n)*500.**2
    if n == 4:
        P[2, 2] = 200.**2
        P[3, 3] = 200.**2 if mode == 4 else math.radians(45.)**2
    Q = np.diag(q)
    adapt = 1.
    hist = np.zeros((len(anchors), max(3, window)))
    counts = np.zeros(len(anchors), dtype=np.int64)
    out = np.empty((len(rows), 2))
    for i in range(len(rows)):
        ts, ai, distance, v, theta = rows[i]
        aid = int(ai)
        dt = ts-rows[i-1, 0] if i else 0.05
        size = 3 if mode == 3 else window
        count = min(counts[aid]+1, size)
        for j in range(size-1):
            hist[aid, j] = hist[aid, j+1]
        hist[aid, size-1] = distance
        counts[aid] = count
        if mode == 3 or mode == 4:
            total, denom = 0., 0.
            for j in range(count):
                weight = float(j+1) if mode == 3 else math.exp(-(count-1-j)**2/(2*sigma**2))
                total += weight*hist[aid, size-count+j]
                denom += weight
            distance = total/denom
        x, P, adapt = _update(x, P, Q, anchors, aid, distance, dt, v,
                             math.radians(theta), mode, r, rv, rt, alpha, beta,
                             kappa, bw, np.array([low, high]), adapt)
        out[i] = x[:2]
    return out

@njit(cache=True)
def run_sfkf_jit(rows, anchors, R_UWB, R_IMU_V, R_IMU_THETA, Q_XY, Q_V, Q_THETA):
    return _run(rows, anchors, 0, np.array([Q_XY,Q_XY,Q_V,Q_THETA]), R_UWB,R_IMU_V,R_IMU_THETA,1e-3,2.,0.,1.,1.,1.,30.,10)

@njit(cache=True)
def run_sfukf_jit(rows, anchors, R_UWB_BASE, R_IMU_V, R_IMU_THETA, Q_XY, Q_V, Q_THETA, ALPHA, BETA, KAPPA):
    return _run(rows, anchors, 1, np.array([Q_XY,Q_XY,Q_V,Q_THETA]),R_UWB_BASE,R_IMU_V,R_IMU_THETA,ALPHA,BETA,KAPPA,1.,1.,1.,30.,10)

@njit(cache=True)
def run_sfmccukf_jit(rows, anchors, KERN_BW, R_UWB, R_IMU_V, R_IMU_THETA, LAM_MIN, LAM_MAX, Q_XY, Q_V, Q_THETA, ALPHA, BETA, KAPPA):
    return _run(rows, anchors, 2,np.array([Q_XY,Q_XY,Q_V,Q_THETA]),R_UWB,R_IMU_V,R_IMU_THETA,ALPHA,BETA,KAPPA,KERN_BW,LAM_MIN,LAM_MAX,30.,10)

@njit(cache=True)
def run_mccukf_jit(rows, anchors, KERN_BW, R_UWB, LAM_MIN, LAM_MAX, Q_XY, ALPHA, BETA, KAPPA):
    return _run(rows, anchors, 3,np.array([Q_XY,Q_XY]),R_UWB,1.,1.,ALPHA,BETA,KAPPA,KERN_BW,LAM_MIN,LAM_MAX,30.,10)

@njit(cache=True)
def run_gukf_jit(rows, anchors, Q_XY, Q_V, R_UWB, GAUSS_SIGMA_SAMPLES, GAUSS_WIN_LEN, ALPHA, BETA, KAPPA):
    return _run(rows, anchors, 4,np.array([Q_XY,Q_XY,Q_V,Q_V]),R_UWB,1.,1.,ALPHA,BETA,KAPPA,1.,1.,1.,GAUSS_SIGMA_SAMPLES,max(1,int(GAUSS_WIN_LEN)))

def _build_checks(mod, rows_arr):
    ANCHORS = np.ascontiguousarray(mod.ANCHORS, dtype=np.float64)   # dong bo voi mcc_offline
    return [
        ("SF-KF", mod.SFKFTracker,
         lambda: run_sfkf_jit(rows_arr, ANCHORS,
                               mod.SFKF_R_UWB, mod.SFKF_R_IMU_V, mod.SFKF_R_IMU_THETA,
                               mod.SFKF_Q_XY, mod.SFKF_Q_V, mod.SFKF_Q_THETA)),
        ("SF-UKF", mod.SFUKFTracker,
         lambda: run_sfukf_jit(rows_arr, ANCHORS,
                                mod.UKF_R_UWB_BASE, mod.UKF_R_IMU_V, mod.UKF_R_IMU_THETA,
                                mod.UKF_Q_XY, mod.UKF_Q_V, mod.UKF_Q_THETA,
                                mod.UKF_ALPHA, mod.UKF_BETA, mod.UKF_KAPPA)),
        ("SF-MCCUKF", mod.SFMCCUKFTracker,
         lambda: run_sfmccukf_jit(rows_arr, ANCHORS,
                                   mod.SFMCC_KERN_BW, mod.SFMCC_R_UWB, mod.SFMCC_R_IMU_V,
                                   mod.SFMCC_R_IMU_THETA, mod.SFMCC_LAM_MIN, mod.SFMCC_LAM_MAX,
                                   mod.SFMCC_Q_XY, mod.SFMCC_Q_V, mod.SFMCC_Q_THETA,
                                   mod.SFMCC_ALPHA, mod.SFMCC_BETA, mod.SFMCC_KAPPA)),
        ("MCCUKF", mod.MCCUKFTracker,
         lambda: run_mccukf_jit(rows_arr, ANCHORS,
                                 mod.MCC_KERN_BW, mod.MCC_R_UWB, mod.MCC_LAM_MIN, mod.MCC_LAM_MAX,
                                 mod.MCC_Q_XY,
                                 mod.MCC_ALPHA, mod.MCC_BETA, mod.MCC_KAPPA)),
        ("GUKF", mod.GUKFTracker,
         lambda: run_gukf_jit(rows_arr, ANCHORS,
                               mod.GUKF_Q_XY, mod.GUKF_Q_V, mod.GUKF_R_UWB,
                               mod.GUKF_GAUSS_SIGMA_SAMPLES, mod.GUKF_GAUSS_WIN_LEN,
                               mod.GUKF_ALPHA, mod.GUKF_BETA, mod.GUKF_KAPPA)),
    ]


def _run_checks_on_file(mod, filepath, load_data_fn):
    rows_list = load_data_fn(filepath, mod)
    rows_arr = np.array(rows_list, dtype=np.float64)
    print(f"\n{'#'*60}")
    print(f"# FILE: {filepath}  ({len(rows_list)} rows)")
    print(f"{'#'*60}")

    checks = _build_checks(mod, rows_arr)
    results = {}

    for name, cls, jit_fn in checks:
        try:
            tracker = cls()
            prev_ts = None
            positions = []
            t0 = time.time()
            for ts, aid, distance, v, theta in rows_list:
                dt = (ts - prev_ts) if prev_ts is not None else 0.05
                prev_ts = ts
                pos = tracker.step(dt, aid, distance, v, theta)
                if not np.any(np.isnan(pos)):
                    positions.append(pos.copy())
            py_time = time.time() - t0
            py_positions = np.array(positions)

            t0 = time.time()
            jit_positions = jit_fn()
            jit_time_cold = time.time() - t0
            t0 = time.time()
            jit_positions2 = jit_fn()
            jit_time_warm = time.time() - t0

            ok = (py_positions.shape == jit_positions.shape and
                  np.allclose(py_positions, jit_positions, atol=1e-3))
            max_diff = (np.max(np.abs(py_positions - jit_positions))
                        if py_positions.shape == jit_positions.shape else float("nan"))

            print(f"\n[{name}]")
            print(f"  python : {py_time:.4f}s  ({len(py_positions)} positions)")
            print(f"  jit cold(compile) : {jit_time_cold:.4f}s")
            print(f"  jit warm           : {jit_time_warm:.4f}s  "
                  f"({py_time/max(jit_time_warm,1e-9):.1f}x speedup)")
            print(f"  MATCH: {ok}   max_abs_diff={max_diff:.3e}")

            try:
                assert ok, f"{name}: jit output diverges from python reference!"
                results[name] = True
            except AssertionError as e:
                print(f"  [ASSERT FAILED] {e}")
                results[name] = False

        except Exception as e:
            print(f"\n[{name}] [ERROR] unexpected exception during check: {e}")
            results[name] = None

    return results


def _print_summary(title, results):
    print(f"\n{'='*60}")
    print(title)
    print(f"{'='*60}")
    for name, status in results.items():
        tag = {True: "MATCH", False: "MISMATCH (see note above)", None: "ERROR"}[status]
        print(f"  {name:12s} {tag}")
    n_fail = sum(1 for v in results.values() if v is not True)
    if n_fail == 0:
        print("\nAll trackers verified matching (atol=1e-3 mm) between Python and numba.")
    else:
        print(f"\n{n_fail}/{len(results)} tracker(s) did not match -- see per-tracker notes "
              f"above before trusting jit results for those algos on this dataset.")
    return n_fail


if __name__ == "__main__":
    import sys
    import os
    import time
    import argparse
    import importlib.util

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    def _load(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    autotune_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "autotune.py")
    at = _load(autotune_path, "autotune_live")
    mod = at.load_mcc_module()

    parser = argparse.ArgumentParser(
        description="Verify jit_trackers.py output matches the original Python "
        "classes in mcc_offline.py. Same 2 input modes as autotune.py."
    )
    parser.add_argument(
        "data_path",
        help="File .txt de kiem tra (che do 1 file, mac dinh). Neu dung "
        "--data_folder, gia tri nay CHI dung de in nhan, khong doc du lieu.",
    )
    parser.add_argument(
        "--data_folder",
        default=None,
        help="Neu duoc truyen: kiem tra TUNG file *.txt trong thu muc nay "
        "(thay vi data_path), in ket qua rieng cho moi file + 1 bang tong "
        "hop cuoi cung gop tat ca file/tracker.",
    )
    args = parser.parse_args()

    results_by_file = {}

    if args.data_folder is not None:
        data_paths = at.resolve_data_paths(args.data_folder)
        print(f"[DATA_FOLDER] {len(data_paths)} file(s): "
              f"{[os.path.basename(p) for p in data_paths]}")
        for p in data_paths:
            results_by_file[os.path.basename(p)] = _run_checks_on_file(mod, p, at.load_data)
    else:
        results_by_file[os.path.basename(args.data_path)] = _run_checks_on_file(
            mod, args.data_path, at.load_data
        )

    total_fail = 0
    for fname, results in results_by_file.items():
        total_fail += _print_summary(f"SUMMARY -- {fname}", results)

    if args.data_folder is not None:
        print(f"\n{'='*60}")
        print("OVERALL SUMMARY (all files)")
        print(f"{'='*60}")
        by_tracker = {}
        for fname, results in results_by_file.items():
            for name, status in results.items():
                by_tracker.setdefault(name, []).append(status)
        for name, statuses in by_tracker.items():
            n_match = sum(1 for s in statuses if s is True)
            print(f"  {name:12s} {n_match}/{len(statuses)} file(s) matched")

        if total_fail == 0:
            print("\nAll trackers verified matching (atol=1e-3 mm) on every file.")
        else:
            print(f"\n{total_fail} tracker/file combination(s) did not match -- "
                  f"see per-file sections above.")
    sys.exit(1 if total_fail else 0)
