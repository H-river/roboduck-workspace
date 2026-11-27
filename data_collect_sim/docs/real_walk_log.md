# 真机行走记录（给 `scripts/shake_compare.py`）

**目的**：量真机走路时机身和相机晃得多厉害，和仿真比，定仿真里动态抖动注入的倍数范围（`configs/shake.yaml multiplier_range`，现在 0.5–2.0 是占位值）；顺便确认 vx 0.1 会不会迈步。

## 记录格式
一个 CSV（或 parquet）文件，每行一个采样时刻，**至少 50 Hz**（walk 策略的频率；100 Hz 更好）：

| 列 | 必需 | 说明 |
|---|---|---|
| `t` | 是 | 时间，秒，单调递增（起点随意）。用机器人的系统时钟 |
| `segment` | 是 | 这一行属于哪一段：`stand`、`vx0.2`、`vx0.3`、`turn+0.6`、`turn-0.6`、`vx0.1` |
| `cmd_vx`, `cmd_vy`, `cmd_wz` | 是 | 当时发给 walk 的速度命令（m/s、rad/s） |
| `imu_qw`, `imu_qx`, `imu_qy`, `imu_qz` | 二选一，最好都有 | IMU 原始四元数（SFLP，传感器系，和 robotd 读到的一样，不要先转成机身系） |
| `gyro_x`, `gyro_y`, `gyro_z` | 二选一，最好都有 | 陀螺仪，rad/s，传感器系 |
| 14 个关节名（`left_hip_yaw` … `right_ankle`，同 policy card 的 `joint_names`） | 可选 | 编码器读数，rad。有了才能算相机姿态（头部关节 + IMU 正运动学），没有就只比机身 |

脚本用 `configs/robots/hd1910.yaml` 里的 IMU 安装四元数（contract 里的标定值）把传感器读数转到机身系；如果你们重新标过 IMU，告诉我。

## 录制步骤
1. 平地，电池充满，用供货商 walk 策略（和平时一样的运行配置，不要关滤波）。
2. 按顺序录这几段，每段之间可以停，但段内命令不要变：
   - 零速站立 10 s（`stand`）；
   - vx 0.2 直走 20 s（`vx0.2`）；
   - vx 0.3 直走 20 s（`vx0.3`）；
   - 原地左转 ωz +0.6 10 s（`turn+0.6`）；
   - 原地右转 ωz −0.6 10 s（`turn-0.6`）；
   - vx 0.1 直走 10 s（`vx0.1`）：顺便看它迈不迈步，**也在纸上记一下肉眼看到的**。
3. 每段开头 2 s 会被丢掉（起步过渡），所以段长不要短于上面的值。场地够长的话直走可以分两次录，`segment` 名字一样就行。
4. 跑 `uv run python scripts/shake_compare.py real_walk.csv`，报告在 `outputs/hd1910/shake/compare/report.md`：每段仿真和真机的俯仰 / 横滚步态频段 RMS 并排，以及建议的注入倍数范围。

## 交回来的东西
CSV 文件、当时用的运行配置（是否开了 `deployment-execution.json` 的滤波、电池电压），以及 vx 0.1 是否迈步的肉眼记录。
