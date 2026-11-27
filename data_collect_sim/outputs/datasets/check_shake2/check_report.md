# check_dataset：PASS（动态抖动 ×2）

| 检查 | 结果 |
|---|---|
| 1_recorded | ✔ |
| 2_columns_time_seq_meta | ✔ |
| 3_geometry | ✔ |
| 4_measured | ✔ |
| 5_same_seed_identical | ✔ |
| 6_decision_stream | ✔ |

| episode | 行 | 帧 | 列齐全 | t 单调 | 帧-行最大时差 s | seq 连续 | meta | 几何（帧数 / 最大 / 平均 px） | 决策帧（数 / 陈旧均值 / 最大 ms） | 磁盘 MB（其中帧） |
|---|---|---|---|---|---|---|---|---|---|---|
| demo_flat_single_flag_s0 | 127 | 64 | True | True | 0.0 | True | True | 16 / 0.26 / 0.18 | 25 / 182 / 285 | 1.87 (0.96) |
| demo_flat_single_flag_s1 | 129 | 65 | True | True | 0.0 | True | True | 20 / 0.25 / 0.15 | 26 / 158 / 290 | 1.89 (0.99) |
| demo_flat_single_flag_s2 | 134 | 67 | True | True | 0.0 | True | True | 25 / 0.25 / 0.14 | 27 / 184 / 290 | 1.96 (1.01) |

## 录制对仿真速度的影响（同一段 vx 0.2 行走，单进程墙钟）

| 情况 | 仿真 s | 墙钟 s | 实时倍率 |
|---|---|---|---|
| no_camera | 10 | 0.28 | x35.9 |
| camera_5hz | 10 | 0.46 | x21.7 |
| recorder | 10 | 0.62 | x16.2 |

每秒数据量：0.147 MB/s（5 Hz 帧、JPEG 质量 90、360×640）。
