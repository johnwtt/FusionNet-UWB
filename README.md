# FusionNet-UWB — KalmanNet-based UWB + odometry positioning for an AMR

Code, data subset, thesis (LaTeX) and defence slides of the bachelor thesis
"Thiết kế bộ lọc Kalman sử dụng thuật toán học máy tối ưu cho hệ thống định vị sử dụng công nghệ UWB"
(VNU University of Engineering and Technology, 2026).

`presentation/` holds the Beamer defence slides (`tectonic -X compile slides.tex`, then `python3 make_pdfpc.py`; present with `pdfpc slides.pdf`).
`thesis/` holds the thesis LaTeX sources and the compiled `main.pdf`.
Only part of the data is included: the 3 thesis runs (`datasets/robot_runs/room0_g2_1to5nov/`), one 1 Dec run and the training CSVs.
Folders listed below that are not in this repo (`firmware/`, `offline_recordings/`, other rooms) were left out for size.

## FusionNet — current pipeline only

Clean copy of the model that runs on the robot and is reported in the thesis (Chapter V).
Copied on 2026-11-30 from the laptop project `KalmanNetUWB_Distances_rtsfix`; nothing else from the old experiments.
All paths are relative to this folder. Run every command from this folder.

```
fusionnet/
  pipeline/      code that runs on the robot (Raspberry Pi 4)
    uwb_pipeline.py          FusionNet filter: Pipeline.step(t, ranges_mm, v_mm_s, heading_rad) -> (x_mm, y_mm)
    robot_server.py          live robot: reads UWB + car serial ports, runs the filter, web view;
                             --replay LOG: same filter and page fed from a recorded log (laptop, no ports)
    run_device.py            run the filter on lines from stdin / serial / a log file
    kalmannet_c.npz          deployed gain-network weights (NumPy)
    site_robot.json          live site file (room 0, G2 hall; anchor order of the current setup)
    site_thesis_room0.json   site file used for the thesis runs (anchor order of 1-5 Nov)
  training/
    train_knetc_multitraj.py trains the GRU gain network -> models/trained_kalmannet_c_adaptive.pth
                             (re-running it reproduces the deployed weights exactly)
    not_used/train_knetc_adaptive.py  older script, NOT the one that made the deployed weights
    export_weights.py        .pth -> models/kalmannet_c.npz and pipeline/kalmannet_c.npz
  datasets/      see datasets/README.md
    train/                 the 3 training runs of room 315 (rect, square, straight) as cleaned ranges
    robot_runs/<room>/     robot_server logs grouped by environment, each with its site.json
                           (room0_g2_1to5nov holds the 3 thesis runs; room0_g2_1dec = 1 Dec 2026 runs)
    offline_recordings/    older recordings of room 315, room 0 (June-July) and room 2
  firmware/      DWM1001 tag/anchor firmware (CIR_SYSTEM), hex for tag (CIR off / on) and anchors 0x1001-0x1004, see firmware/README.md
  models/        trained_kalmannet_c_adaptive.pth (PyTorch), kalmannet_c.npz (exported)
  evaluation/
    multi_run.py             thesis Chapter V: LSE / KF / UKF / FusionNet on the three runs -> results/
    export_inputs12.py       the 12 network inputs + gamma per frame of a run -> results/inputs12/*.txt
    run_compare.py, multi_load.py   helpers (baseline replay, log reader)
    replay_result.py         RMSE / P50 / P95 / Max table and trajectory plot of one robot_server or replay log
    baselines/               the robot's existing LSE/KF/UKF code (realtime_mccV5.py), unchanged
  results/
    metrics/     multi_run.json (all numbers of Chapter V), multi_run.log
    figures/     trajectory.pdf, cdf.pdf, boxplot.pdf, error_time.pdf (thesis figures)
  FUSIONNET_MODEL_AND_EQUATIONS.txt   model input/output and every thesis equation explained
  docs/FUSIONNET_TRAINING_REPORT.md   how the network was trained, every line of the training script
  docs/FUSIONNET_CODE_REPORT.md       every line of pipeline/, training/ and evaluation/ explained
```

## Steps

1. Train (needs torch, numpy, pandas, scipy): `python3 training/train_knetc_multitraj.py`
   3 runs (rect, square, straight), Adam lr 1.5e-3, 20 epochs, chunks of 100 frames, seed 42;
   loss = mean((position - reference)/1000 m)^2 + 0.15 (gamma - rule target)^2. Details: docs/FUSIONNET_TRAINING_REPORT.md.
2. Export: `python3 training/export_weights.py`
3. Evaluate (numpy, pandas, matplotlib): `cd evaluation && python3 multi_run.py`
   Writes `results/metrics/multi_run.json` and the PDFs in `results/figures/`.
4. Robot: copy `pipeline/` to the Pi, then `python3 robot_server.py` (uses `site_robot.json`).
5. Replay a logged run on the laptop and get its result:
   ```
   R=datasets/robot_runs/room0_g2_1dec
   python3 pipeline/robot_server.py --replay $R/20261201_131016_server_raw.txt --site $R/site_20261201_131016.json --rate 0 --once
   python3 evaluation/replay_result.py pipeline/runs/<time>_replay_raw.txt $R/site_20261201_131016.json --compare $R/20261201_131016_server_raw.txt
   ```
   Drop `--rate 0 --once` to watch it in real time at http://localhost:8080/view.
   `firmware/` and the other datasets folders are only on the build server (`~/kalmannet_training/fusionnet`).

Chapter V result (pooled over the three runs, cross-track error):
FusionNet RMSE 0.058 m, LSE 0.108, KF 0.107, UKF 0.105; FusionNet P95 0.109 m, lag 2 frames, 2.8 ms per step on the Pi.

2026-12-01: pipeline/ updated to the code deployed on the Pi (comparison filters removed from robot_server.py,
pickup/carry detection removed from uwb_pipeline.py). Thesis Chapter V output unchanged (checked on the 3 runs).
