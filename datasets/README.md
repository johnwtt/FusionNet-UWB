# Datasets

## train/  (used by training/train_knetc_multitraj.py)
- `data315_rect_mcc_voted.csv`, `data315_square_mcc_voted.csv`, `data315_straight_mcc_voted.csv`: cleaned ranges d0..d3 and
  is_reliable flags of the 3 room-315 runs (2842, 1570 and 905 frames). This is what the training reads.
- `315G2_forward_6163mm.csv` room 315, straight run of 6163 mm, raw ranges per anchor message (not read by the training).

## robot_runs/  (robot_server logs, one row per 4-anchor frame: timestamp, d0..d3 mm, v_mm_s, theta_deg, x_mm, ...)
Each folder has `site.json` = anchors, tag height, reference route for that environment. Replay any run with
`pipeline/uwb_pipeline.py` and that site file (see evaluation/multi_run.py for the loop).

| Folder | Environment | Runs |
|---|---|---|
| `room0_g2_1to5nov/` | Room 0, G2 hall, 1-5 Nov 2026. Anchors 4000 x 8800 mm, numbering (0,0),(0,8800),(4000,8800),(4000,0); route 2400 x 7600 from (800,400). Includes the 3 thesis runs 20261101_193515, 20261102_201404, 20261102_203930 | 50 |
| `room0_g2_13nov/` | Room 0, G2 hall, 13 Nov evening. Same anchors, new numbering (A1 at 4000,8800), h 1400 | 8 |
| `room0_g2_1dec/` | Room 0, G2 hall, 1 Dec 2026. On this laptop: 20261201_131016 (878 s, last driving run of the day) with `site_20261201_131016.json` = the site file the robot had during that run (replay reproduces the live estimate to 1.2 mm). On the build server also 20261201_094223 / 094305 with `site.json` | 1 here, 2 on the server |
| `room315/` | Room 315, G2, 5-13 Nov. Anchors 10236 x 5909 mm | 17 |
| `unknown_room/` | 20261113_195110: fits none of the known anchor layouts (residual > 2.5 m), kept as is | 1 |

Room assignment: least-squares fit of the logged ranges against each known anchor layout, lowest residual.
Runs with no data rows were left out.

## offline_recordings/  (older recordings, logged directly from the UWB tag / STM32, not by robot_server)
| Folder | Environment |
|---|---|
| `room315_data315/` | Room 315: straight, rectangle 8294 x 3609, square 2400 x 3618, moving board runs + cleaned (MCC-voted) ranges, setup.txt |
| `room0_jun_jul/` | Room 0, June-July 2026 recordings (6_27 .. 7_4, also 7_4 without IMU) |
| `room2_gd2/` | Room 2 (data_gd2): raw ranges data*.txt; anchor layout never confirmed |

`room315_data315/raw_data/` holds the raw per-message logs of the room 315 runs (the CSVs above are built from them).

## team_baseline_logs/  (logs of the robot's existing methods LSE / KF / UKF / IMM / MCC-UKF, written by the team's code)
- `team_logs/` result and live CSVs by session: live, new_1104, imm_1107, imm_1109, cnn_1109, qvu_*, and
  `imm_1118/` = 18 Nov, 5.4 m room (anchors 5400 x 5400, route 4200 x 4200 from 600,600; see its setup.txt). `test_1804_partial.csv` is only a 52 s partial copy.
- `pi_uwb_team_runs/` the team's run folders backed up from the Pi on 13 Nov (new_1118, uwb-newcar, uwb_robot_localization).

## derived/  (older processed datasets made from the recordings above; not used by the current pipeline)
`dataset_v1..v3/`, `processed_xy/`, `test_new1.csv`, `test_new2.csv`.
