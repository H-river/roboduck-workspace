# check_dataset：PASS

| 检查 | 结果 |
|---|---|
| 1_recorded | ✔ |
| 2_columns_time_seq_meta | ✔ |
| 3_geometry | ✔ |
| 4_measured | ✔ |
| 6_decision_stream | ✔ |

| episode | 行 | 帧 | 列齐全 | t 单调 | 帧-行最大时差 s | seq 连续 | meta | 几何（帧数 / 最大 / 平均 px） | 决策帧（数 / 陈旧均值 / 最大 ms） | 磁盘 MB（其中帧） |
|---|---|---|---|---|---|---|---|---|---|---|
| demo_flat_single_flag_s0 | 127 | 64 | True | True | 0.0 | True | True | 17 / 0.23 / 0.18 | 25 / 152 / 285 | 1.73 (0.92) |
| demo_flat_single_flag_s1 | 129 | 65 | True | True | 0.0 | True | True | 19 / 0.28 / 0.15 | 26 / 113 / 290 | 1.74 (0.93) |
| demo_flat_single_flag_s2 | 134 | 67 | True | True | 0.0 | True | True | 24 / 0.38 / 0.16 | 27 / 121 / 290 | 1.78 (0.95) |

## 录制对仿真速度的影响（同一段 vx 0.2 行走，单进程墙钟）

| 情况 | 仿真 s | 墙钟 s | 实时倍率 |
|---|---|---|---|
| no_camera | 10 | 0.28 | x35.2 |
| camera_5hz | 10 | 0.48 | x20.8 |
| recorder | 10 | 0.64 | x15.7 |

每秒数据量：0.134 MB/s（5 Hz 帧、JPEG 质量 90、360×640）。
