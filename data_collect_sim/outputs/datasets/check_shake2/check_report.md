# check_dataset：PASS（动态抖动 ×2）

| 检查 | 结果 |
|---|---|
| 1_recorded | ✔ |
| 2_columns_time_seq_meta | ✔ |
| 3_geometry | ✔ |
| 4_measured | ✔ |
| 5_same_seed_identical | ✔ |

| episode | 行 | 帧 | 列齐全 | t 单调 | 帧-行最大时差 s | seq 连续 | meta | 几何（帧数 / 最大 / 平均 px） | 磁盘 MB（其中帧） |
|---|---|---|---|---|---|---|---|---|---|
| demo_flat_single_flag_s0 | 127 | 64 | True | True | 0.0 | True | True | 16 / 0.25 / 0.18 | 1.08 (0.97) |
| demo_flat_single_flag_s1 | 129 | 65 | True | True | 0.0 | True | True | 20 / 0.34 / 0.17 | 1.09 (0.98) |
| demo_flat_single_flag_s2 | 134 | 67 | True | True | 0.0 | True | True | 25 / 0.30 / 0.15 | 1.12 (1.00) |

## 录制对仿真速度的影响（同一段 vx 0.2 行走，单进程墙钟）

| 情况 | 仿真 s | 墙钟 s | 实时倍率 |
|---|---|---|---|
| no_camera | 10 | 0.30 | x33.1 |
| camera_5hz | 10 | 0.52 | x19.4 |
| recorder | 10 | 0.55 | x18.2 |

每秒数据量：0.084 MB/s（5 Hz 帧、JPEG 质量 90、360×640）。
