# check_dataset：PASS

| 检查 | 结果 |
|---|---|
| 1_recorded | ✔ |
| 2_columns_time_seq_meta | ✔ |
| 3_geometry | ✔ |
| 4_measured | ✔ |

| episode | 行 | 帧 | 列齐全 | t 单调 | 帧-行最大时差 s | seq 连续 | meta | 几何（帧数 / 最大 / 平均 px） | 磁盘 MB（其中帧） |
|---|---|---|---|---|---|---|---|---|---|
| demo_flat_single_flag_s0 | 127 | 64 | True | True | 0.0 | True | True | 17 / 0.23 / 0.18 | 1.02 (0.92) |
| demo_flat_single_flag_s1 | 129 | 65 | True | True | 0.0 | True | True | 17 / 0.23 / 0.14 | 1.03 (0.93) |
| demo_flat_single_flag_s2 | 134 | 67 | True | True | 0.0 | True | True | 21 / 0.38 / 0.16 | 1.06 (0.96) |

## 录制对仿真速度的影响（同一段 vx 0.2 行走，单进程墙钟）

| 情况 | 仿真 s | 墙钟 s | 实时倍率 |
|---|---|---|---|
| no_camera | 10 | 0.29 | x34.8 |
| camera_5hz | 10 | 0.47 | x21.3 |
| recorder | 10 | 0.55 | x18.3 |

每秒数据量：0.080 MB/s（5 Hz 帧、JPEG 质量 90、360×640）。
