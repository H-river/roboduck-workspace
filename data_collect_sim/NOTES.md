# data_collect_sim — NOTES

按时间顺序追加。路径都相对 workspace 根目录 `/home/jiamo/Microduck-build-tutorial-main`（`mjlab_microduck/.venv/...` 里的 mjlab / bam 源码写作 `site-packages/...`）。

---

## 第 0 步：调研（2026-10-24，只读）

主要证据：训练时自动落盘的**已解析配置** `mjlab_microduck/checkpoints/walk_stable_5s/params/env.yaml`（与 `logs/rsl_rl/mjlab_microduck_velocity/2026-10-16_17-43-09/params/env.yaml` 逐字节相同）。下面每一项都和源码交叉核对过。

### 0.1 "已知情况"逐条核实

| # | 说法 | 结论 | 证据 / 说明 |
|---|---|---|---|
| 1a | 能用的模型是 `robot_walk.xml`，14 个关节，名字和顺序与 `MOTOR_TO_ID` / `OBSERVATION_DOF_ORDER` 一致 | ✔ | 编译后关节顺序 = `OBSERVATION_DOF_ORDER`（`microduck/src/constants.py:97-112`）；mjlab 编译出的训练场景关节顺序相同。 |
| 1b | imu site 的朝向与 `IMU_MOUNT_QUAT` 一致 | **数值相同，语义相反** | site quat = (0.7071, 0, 0.7071, 0) = `IMU_MOUNT_QUAT`。但训练观测是 `quat_apply(mount, v_body)`（`mjlab_microduck/src/mjlab_microduck/tasks/mdp.py:142-179`），部署端是 `imu_quat_to_body(q) = q ⊗ mount`（`microduck/src/imu_reader.py:69-73`），所以物理传感器系 = 机身系 ⊗ conj(mount)，**正好是 site 的逆**。直接读 site 上的 `framequat`/`gyro` 传感器会让 gravity / gyro 的 x、z 翻号（站立时 gravity 观测从 (1,0,0) 变成 (−1,0,0)）。策略观测从不读这个 site。→ 我们的后端用 trunk_base 的机身姿态 + mount 四元数构造 IMU，**不用 XML 里的 imu 传感器**。（`~/microduck_ws/rl_fange/NOTES.md:229-236` 也独立得出了同样结论。） |
| 1c | 有 INIT / STAND / SIT / FOLD 四个 keyframe | ✔（位置更正） | keyframe 在 `scene_walk.xml` / `scene.xml` 里，不在 `robot_walk.xml` 里。STAND = "STAND2" 姿态，与训练 HOME_FRAME 相同（见 0.2）。 |
| 1d | 总质量 0.768 kg | ✔ | `body_subtreemass[1]` = 0.7680。 |
| 1e | 带 `head_camera` | ✔ 存在，但**朝向是错的** | 相机挂在 `jaw_soft` 上，`quat="0 0 -1 0"`（由 `config_mjcf_walk.json` 的 post_import sed 生成）。STAND 时它的光轴朝**后**、画面滚转 90°，渲染出来是镜头网格内壁（灰色圆盘）。同位置的 `head_camera` **site** 的 +x 轴朝前，`lens` / `m12_lens_holder` 网格也说明镜头朝 site +x。→ 我们用 site 帧构造相机：光轴 = site +x，画面上方 = site +z（见 0.6、第 2 步）。 |
| 2 | `microduck/src/model/mjcf/robot.xml` 是旧版 19 关节机器人 | ✔ | 加载得 nu=19（手臂、`head`、踝关节拆成 pitch/roll）。 |
| 3a | `scene_walk.xml` 只有脚和地面碰撞 | ✔ | 另有 3 个 contype=2 的几何（`power_support`、两条 `leg`），只做自碰撞。 |
| 3b | `scene.xml`（`robot_allcollisions.xml`）里躯干、髋、腿、下巴都碰地 | ✔，**但它还改了关节限位** | 编译后逐项比较，质量、惯量、site、相机全同，只有关节范围不同：`left_hip_yaw` 下限 −0.4363（walk 版 −0.1745），`right_hip_yaw` 上限 0.4363（walk 版 0.1745），`head_yaw` ±0.35（walk 版 ±0.3491）。walk 策略是在 walk 版限位下训练的。→ **决定**：用 allcollisions 的碰撞几何 + walk 版关节限位（`configs/sim.yaml: robot.joint_ranges_from`，可切回原版）。 |
| 3c | — | 补充 | 训练里的 `FULL_COLLISION`（`robot/microduck_constants.py:41-46`，`disable_other_geoms=True`）只能按名字禁用其他几何；allcollisions 里多出来的碰撞几何**都没有名字**，所以不会被禁用（用 mjlab `CollisionCfg.edit_spec` 实际编译验证）。训练里两只脚：condim 3、priority 1、friction 1.0。我们的场景照搬这三项。 |
| 4 | XML position 执行器（kp=0.55）不是真实动力学；mjlab 和 MuJoCoController 都用 BAM | ✔，**但两者用的是 BAM 里两套不同的实现** | mjlab：`bam.mjlab.BamActuator`，摩擦在 `compute()` 里以力矩形式加入，带 BAM Algorithm-1 静摩擦截断（`site-packages/bam/mjlab.py:429-525`）。MuJoCoController：`bam.mujoco.MujocoController`，每步改写 MuJoCo 的 `dof_frictionloss` / `dof_damping`，由求解器截断（`site-packages/bam/mujoco.py:111-190`）。→ 我们按训练用的 `bam.mjlab` 逐行移植到 numpy（第 1 步）。 |
| 5 | `sim_main.py:34` 写死旧模型路径 | ✔ | 另外两点让它即使换了路径也复现不了训练：IMU 读的是 XML site 传感器（见 1b，帧反了），BAM 用的是 `bam.mujoco` 那一套（见 4）。我们不用 MuJoCoController。 |
| 6 | mjlab venv 有 bam、没有 onnxruntime | ✔ | 新环境 `data_collect_sim/.venv` 装了 onnxruntime 1.23.2，bam 锁到同一 commit `0007411bd82c…`（`mjlab_microduck/uv.lock:111-113`）。 |
| 7 | 现成 walk 策略在 `checkpoints/walk_stable_5s/` | ✔ | 位置：`mjlab_microduck/checkpoints/walk_stable_5s/`，含 `model_1300.pt`、`params/`、`eval.json`（64 个 DR 环境 vx=0.2 走 5 s 全部通过）、一段视频。**没有 ONNX** → 已导出（0.3）。 |

### 0.2 `Mjlab-Velocity-Microduck` 环境（`model_1300.pt` 用的配置）

源码：`mjlab_microduck/src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py`（下称 cfg），`tasks/mdp.py`，`robot/microduck_constants.py`，mjlab 1.3.0。

#### 观测（actor，51 维，按顺序拼接）

| 维度 | 名字 | 定义 | 噪声（仅训练） | 延迟 | 出处 |
|---|---|---|---|---|---|
| 0–2 | `base_ang_vel` | `quat_apply(mount, ω_trunk)`，ω 是 `trunk_base` 机身系角速度，mount = `BNO080_MOUNT_QUAT` (0.7071068, 0, 0.7071068, 0) | U(±0.03) | 0–1 个策略步，每 64 步重采样 | cfg:82, 206-228；mdp.py:164-179；env.yaml:274-350 |
| 3–5 | `projected_gravity` | `quat_apply(mount, −g_trunk)`，是"向上"的单位向量，站立 ≈ (1, 0, 0) | U(±0.01) | 同上 | cfg:207-213, 226-228；mdp.py:142-161；env.yaml:351-427 |
| 6–19 | `joint_pos` | `q − default_q`，`biased=False`（不加 encoder_bias） | U(±0.001) | 无 | cfg:185-191；`site-packages/mjlab/envs/mdp/observations.py:51-61` |
| 20–33 | `joint_vel` | `q̇ − 0` | U(±0.25) | 0–1 个策略步，每步重采样 | cfg:193-199 |
| 34–47 | `actions` | 上一步策略的**原始输出**（缩放前） | 无 | 无 | env.yaml:572-585；observations.py:80-83；`managers/action_manager.py:114-117` |
| 48–50 | `command` | twist 命令 (vx, vy, ωz)，机器人系 | 无 | 无 | env.yaml:586-600 |

- 没有 scale、没有 clip、没有观测历史（`history_length` 0），没有步态相位 / 时钟（ONNX 输入 51 维，`microduck/src/moves/walk.py:50-54` 只有输入 > 51 才加相位）。
- 处理顺序：func → noise → clip → scale → delay（`managers/observation_manager.py:329-350`）。噪声只在 `enable_corruption=True` 时加（训练 True，play False，cfg:456）。
- 归一化在 ONNX 里：`(obs − mean) / (std + 0.01)` 再进 MLP 512-256-128 ELU（已用 checkpoint 权重核对，最大误差 2.4e-6）。

#### 动作
- `JointPositionAction`，`scale = 1.0`（cfg:177），偏移 = `default_joint_pos`（`use_default_offset`，`envs/mdp/actions/actions.py:218-219`），不裁剪（env.yaml:801 `clip: null`）。
- 目标 = `a + default_q − encoder_bias`（actions.py:221-224）；DR 关闭时 encoder_bias = 0。
- `default_q` = `HOME_FRAME`（`robot/microduck_constants.py:21-39`，注释"STAND2 pose"）= `scene*.xml` 的 STAND keyframe：
  `[0, −0.0873, −0.4579, −0.0049, 0.4530, 0.3491, 0.3491, 0, 0, 0, 0.0873, 0.4579, 0.0049, −0.4530]`（`OBSERVATION_DOF_ORDER`）。
  ONNX metadata 里的 `default_joint_pos` 被 mjlab 导出器四舍五入到 3 位小数（`site-packages/mjlab/rl/exporter_utils.py:12-20`），部署端 walk.py 直接用它，所以部署端参考姿态偏 ≤ 5e-4 rad。**policy card 用配置里的全精度值。**

#### 频率与步进
- `timestep = 0.005`（cfg:107-116），`decimation = 4`（env.yaml:1）→ 策略 50 Hz。
- 求解器：implicitfast、newton、pyramidal、iterations 10、ls_iterations 20、ccd_iterations 100、tolerance 1e-8（env.yaml:1253-1270）。
- 每个策略步的顺序（`envs/manager_based_rl_env.py:412-457`）：处理动作 → 4 × [写目标 → 执行器 compute（含延迟）→ `mj_step`] → 终止 / 奖励 → **一次 `mj_forward`** → 命令更新 → 事件 → 观测。所以 4 个子步里只有第 1 个子步 BAM 读到的 `qfrc_bias` 是新鲜的，后 3 个落后一个子步。我们照这个顺序实现。

#### 速度命令（`model_1300.pt` 实际见到的分布）
- 基础范围：vx U(−0.25, 0.25)，vy U(−0.15, 0.15)，ωz U(−0.375, 0.375)（cfg:337-339）。
- 10 % standing 环境：全零（cfg:333）。
- 10 % 原地转向环境：vx = vy = 0，ωz ~ U(−0.75, 0.75) 且 |ωz| ≥ 0.5（cfg:335, 341-342；mdp.py:43-77）。
- 20 % forward-only 环境（mjlab 默认 `rel_forward_envs=0.2`，env.yaml:1794）：vx = max(|vx|, 0.3)，vy = ωz = 0（`tasks/velocity/mdp/velocity_command.py:92-99`）。基础范围上限只有 0.25，所以这些环境的 vx **恰好是 0.3**。
- heading 环境 0 %；每 3–8 s 重采样（env.yaml:1784-1792）。
- 课程（cfg:387-412）在 env step 72000 = 第 3000 次迭代才放宽到 vx ±0.35、ωz ±0.75、原地转 ±1.5。**model_1300 在第 1300 次迭代，没到这一步**。（另外，2026-10-16 检查时发现 `command.build` 的 lambda 抓住的是 deepcopy 前的 cfg，课程放宽可能根本传不到采样器；对 model_1300 无影响。）
- → policy card：`command_range` = vx [−0.25, 0.25]、vy [−0.15, 0.15]、ωz [−0.375, 0.375]；附加规则：vx = vy = 0 时 |ωz| 上限 0.75。

#### BAM 执行器
- 配置：`BamActuatorCfg(motor_name="xl330", model="m6", kp_fw=125, vin_range=(7,8), vin_drop_gain_range=(0,0.2), vin_min=6.0, max_current=1.75, delay_min_lag=3, delay_max_lag=6)`（`robot/microduck_constants.py:50-61`；env.yaml:127-152）。
- 参数文件：`site-packages/bam/params/xl330/m6.json`（kt 0.36601、R 2.81139、armature 1.8077e-3、摩擦项若干）。
- XL330 固件常数：error_gain = 4096/(2π) / (256 × 885) = 2.8774e-3，max_pwm 1.0（`bam/dynamixel/actuator.py:79-101`）。
- 改模型（`bam/mjlab.py:186-235`）：position 执行器改成 motor，forcerange ±(max vin)·kt/R = ±1.042 N·m，关节 armature = 1.8077e-3，damping = frictionloss = 0。
- 每个物理步（`bam/mjlab.py:429-525`）：duty = clip((q* − q)·kp·error_gain, ±1)；τ_m = kt·vin·duty/R − kt²·q̇/R，按 ±max_current·kt 截断；vin 每步减去 `drop_gain·Σ|τ_m(上一步)|`、下限 vin_min；摩擦预算 = m6 模型（Coulomb + Stribeck + 方向性负载摩擦 + 二次项）+ 粘滞；Algorithm-1：τ_stop = (I/dt)·q̇ + τ_m − τ_ext，I = 1/`dof_invweight0`，τ_ext = −`qfrc_bias`；输出 τ_m − sign(τ_stop)·min(|τ_stop|, 预算)。
- 延迟：目标位置经过 mjlab `DelayBuffer`，每个物理步从 {3,4,5,6} 均匀抽一个滞后（15–30 ms），历史用第一个值回填（`site-packages/mjlab/utils/buffers/delay_buffer.py`；`actuator/actuator.py:270-302`）。

#### 训练时的域随机化（本阶段全部关闭，列给第二阶段）

| 项 | 范围 | 时机 | 出处 |
|---|---|---|---|
| 脚底摩擦 | abs U(0.3, 1.2) | startup | env.yaml:915-981 |
| encoder bias（只影响执行目标） | U(±0.015) rad | startup | env.yaml:982-1044 |
| 躯干 CoM 偏移 | ±5 mm / 轴 | startup | cfg:357-362 |
| 关节 armature 缩放 | ×U(0.9, 1.1) | startup | cfg:364-372 |
| 关节 frictionloss 缩放 | ×U(0.5, 2.0) | startup | cfg:374-382 —— **实际无效**：BAM 已把 frictionloss 置 0 |
| 推机器人 | 每 1–3 s，xy 速度 ±0.5 m/s | interval | cfg:347-350 |
| 电池电压 | vin U(7, 8) V | startup | constants:55 |
| 电压跌落增益 | U(0, 0.2) V/N·m | startup | constants:56 |
| 执行器延迟 | 3–6 物理步，每步重采样 | 每步 | constants:59-60 |
| 观测噪声 / 观测延迟 | 见观测表 | — | — |
| 初始状态 | xy ±0.5 m，yaw 任意，z 0.12–0.13，关节 = HOME | reset | env.yaml:811-831 |

**关闭 DR 时的标称值（本项目的取法）**：vin 7.5 V（= 部署端 `BAM_VIN`，`microduck/src/constants.py:56`，也是训练区间中点）；跌落增益 0.1（训练区间中点；部署端 MuJoCoController 用 0.2，记为差异）；vin_min 6.0；max_current 1.75；脚底摩擦 1.0（XML / 训练 CollisionCfg）；其余随机项取 0。执行器延迟不算 DR，它是在模拟真机的通信延迟，默认按训练分布保留（每物理步从 {3..6} 中抽，RNG 可设种子），parity 测试里固定。观测延迟默认 0。

### 0.3 walk 策略 ONNX
- `walk_stable_5s/` 只有 `.pt`，用仓库自带脚本导出（上游文件没改）：
  ```
  cd data_collect_sim/outputs/policies
  ../../../mjlab_microduck/.venv/bin/python ../../../mjlab_microduck/src/mjlab_microduck/scripts/export_onnx.py \
      --checkpoint ../../../mjlab_microduck/checkpoints/walk_stable_5s/model_1300.pt --device cpu
  mv policy.onnx walk_flat_model1300.onnx
  ```
- 结果：`outputs/policies/walk_flat_model1300.onnx`，sha256 `e2677036…690f25d`，输入 `obs`[1,51] → 输出 `actions`[1,14]，metadata 里 `run_path=walk_stable_5s`。
- 核对：64 个随机输入，ONNX 和用 checkpoint 权重手写的前向最大差 2.4e-6。
- 仓库里另外两个 51 维 walk ONNX：`microduck/src/agents/walk.onnx`（上游自带，run `2026-09-04_00-06-48`，不在本机）和训练 run 结束时自动导出的 `logs/.../2026-10-16_17-43-09.onnx`（最后一个 checkpoint，不是 1300）。本项目按要求用 model_1300。

### 0.4 部署代码（`microduck/src`）和训练环境的差异

我们的运行时以后要上真机，所以先把部署端的做法列清楚。冲突处都能判断以哪边为准，不需要停下来问。

| # | 项 | 部署端 | 训练端 | 我们怎么做 |
|---|---|---|---|---|
| D1 | gyro | BNO08x 原始 gyro（传感器系）（`observer.py:78`） | `R_mount · ω_body` | 两边等价（传感器系 = body ⊗ conj(mount)）。仿真里按训练公式算，真机后端读原始 gyro。 |
| D2 | gravity | `quat_apply_inverse(q_sensor, [0,0,1])`（`observer.py:84-85`） | `R_mount · (−g_body)` | 等价；仿真后端先合成 `q_sensor = q_body ⊗ conj(mount)` 再走部署公式，让真机和仿真走同一条代码路径。parity 测试验证。 |
| D3 | default_q | ONNX metadata，3 位小数（`walk.py:39-47`） | 全精度 | 用 card 里的全精度值。 |
| D4 | 启动 | 1.5 s smoothstep 从当前姿态插值到 default，然后 kp 400→125（`walk.py:65-90`） | 直接从 HOME 落地，kp 一直 125 | 仿真直接从 STAND keyframe 起步，kp 125。真机交接流程第二阶段再接。 |
| D5 | 倾倒保护 | 机身重力 z > −0.5（倾角 > 60°）时跳过策略，目标回到 `NEUTRAL_POSE`（`walk.py:101-107`；scheduler 每 tick 新建 `MotorCommand`） | 无（高度 < 0.10 m 终止） | switcher 里的摔倒检测另设阈值（`sim.yaml`），fall_flag 置位后的行为第二阶段定。 |
| D6 | 速度命令上限 | `scale_velocity`：vx 0.7 / −0.5，vy 0.3，ωz 1.5（走）/ 3.0（原地）（`input/input_source.py:19-34`，`constants.py:84-88`） | vx ±0.25（forward-only 0.3），vy ±0.15，ωz ±0.375（原地 0.75） | **部署端上限是训练范围的 2–4 倍**。switcher 按 card 的 `command_range` 裁剪。 |
| D7 | 命令变化 | 无平滑，50 Hz 直通 | 每 3–8 s 跳变一次 | 上层 10 Hz，遥控加变化率限制。 |
| D8 | joint_vel | Dynamixel present_velocity（0.229 rpm 量化） | 仿真真值 | 仿真用真值；量化可作为第二阶段的增强。 |
| D9 | 执行器延迟 / 观测延迟 | 真机自带 | 3–6 物理步；IMU 0–1 步，joint_vel 0–1 步 | 见 0.2 的标称值说明。 |
| D10 | 目标 kp | `sync_write_kp(KP_RL=125)`（`walk.py:85-87`） | kp_fw 125 | 一致。 |
| D11 | 动作裁剪 | 无 | 无 | 一致（不裁剪）。 |
| D12 | 头部关节 | 策略自己输出头部 4 个关节的目标 | 同 | 一致；头部相机因此随策略晃动（第 2 步测）。 |

### 0.5 其他策略

在本 workspace 里没找到 stand / sit / kick / get_up 的任何文件。在 `~/microduck_ws`（另一个 workspace）里找到：

| 策略 | 结论 | 说明 |
|---|---|---|
| **kick** | **找到，可用于本机器人**：`~/microduck_ws/runs/ai_fange_kick/models/2026-10-06_13-14-13_af_kick_stage1/`（`model_3999.pt` + 同名 `.onnx`，16:14 导出，即 model_3999） | 训练配置 `~/microduck_ws/duck_soccer/training/ai_fange_kick/af_kick_cfg.py`，任务 `Mjlab-BallKick-Right-AiFange`，2048 env × 4000 iter。机器人目录和 tasks 与本仓库 `mjlab_microduck` **逐文件相同**（`diff -rq` 验证）；BAM 同一 commit；mujoco 3.15.0（我们 3.16.0）。 |
| kick 观测 | 51 维，和 walk **完全相同的布局**；**观测里没有球**（盲踢），twist 命令训练时保持 ≈0（vx、vy ±0.01，ωz ±0.05，af_kick_cfg.py:211-213） | `joint_pos` 用 `biased=True`（:197），DR 关闭时等价。critic 才有球的位置 / 速度。 |
| kick 球 | 半径 0.035 m，质量 0.015 kg，惯量 1.225e-5，摩擦 (0.5, 0.005, 0.0001)，橙色 | `ball.xml`（af_kick_cfg.py:64；同目录 `ball.xml`） |
| kick 球的初始分布 | 球心在**机器人根节点（trunk_base）的 yaw 坐标系**下 (0.09, −0.042) ± 0.015 m（每轴均匀），z = 半径；右脚踢 | af_kick_cfg.py:65-67, 226-229；`pollen_kick_mdp.py:608-648` |
| kick 起始状态 | 只从站立开始：z 0.11–0.12，倾角 ±5°，关节 HOME ±0.05；回合 5 s；没有"踢完回站立"的显式要求，奖励里有站立姿态 / 高度项 | af_kick_cfg.py:63, 219-225 |
| kick 机器人模型 | `robot_allcollisions.xml`（**hip_yaw 内侧限位 ±0.436**，见 0.1-3b），FULL_COLLISION，BAM 同 walk | af_kick_cfg.py:81, 87-95 |
| kick 状态 | 只训了 stage 1；Pollen 原版 kick 还需要 refine / precise 两个阶段和独立验收，这一版**没有做独立验收** | `~/microduck_ws/duck_soccer/NOTES.md:1163-1185` |
| stand | **无独立策略**。用 walk 零命令代替（第 1 步实测站不站得住） | — |
| sit | **无**。`~/microduck_ws/rl_fange` 计划训练 sit↔stand，只跑过 smoke，没有正式模型（`rl_fange/NOTES.md:255-272`） | — |
| get_up | **对本机器人无**。`~/microduck_ws/runs/standup/*` 是在 Pollen 的 microduck_rl 模型上训练的（61 维观测、kp 200、不同 MJCF），不能直接用 | `duck_soccer/NOTES.md:969-973` |
| 关键帧 | 只有 MJCF 里的 SIT / FOLD keyframe（关节姿态，不是动作序列） | `scene*.xml` |

### 0.6 head_camera

- 挂在 `jaw_soft`（head_roll 关节之后的头部最末端刚体）上，所以随 neck_pitch / head_pitch / head_yaw / head_roll 四个关节运动。walk 策略本身会输出这四个关节的目标。
- 相对 `jaw_soft`：pos (0.0155, −9.14e-5, −0.0733)；site quat (0.7071, 0, 0.7071, 0)；XML 相机 quat (0, 0, −1, 0)（**错**，见 0.1-1e）；`fovy` 没写，用 MuJoCo 默认值 45°（竖直方向）。
- STAND keyframe 落地站稳后（XML 执行器静持 2 s，躯干 z 0.115 m）：镜头离地 **0.242 m**，在躯干前方 6.3 cm；site 帧的光轴几乎水平，**俯仰 +0.4°（微微朝上）**。
- 后果：竖直 FOV 45° 时下视场边缘只到水平线以下 22.5°，离地 0.242 m → **0.58 m 以内的地面看不见**。kick 窗口的球（前方约 9 cm）肯定不在画面里。真机相机是 M12 镜头座，实际 FOV 未知，相机参数先写占位值（第 2 步）。
- （`~/microduck_ws/duck_soccer` 量到的"俯仰 −43.9°"来自他们自己定义的相机，不是这个 XML。）

### 0.7 对实现的决定（小结）
1. 机器人模型：`robot_allcollisions.xml` 的碰撞几何 + `robot_walk.xml` 的关节限位 + 训练 CollisionCfg 的脚底参数；不改上游 XML，用 MjSpec 在加载时改。
2. 执行器：把 `bam/mjlab.py` 的 `BamActuator` 移植成 numpy（含 `edit_spec` 的改模型和 mjlab `DelayBuffer` 语义）。
3. IMU：由 trunk_base 机身姿态和 `BNO080_MOUNT_QUAT` 合成"传感器四元数"和传感器系 gyro，观测按部署公式构造。
4. 步进顺序和 mjlab 一样：4 个子步只在策略步末尾做一次 `mj_forward`。
5. 相机：用 `head_camera` site 帧重建，fovy 等参数放 `configs/camera.yaml`。
6. 有 kick（盲踢、右脚、球在根节点系 (0.09, −0.042)）→ 实现 `KICK`；STAND = walk 零命令；GET_UP / CELEBRATE / WALK_SLOPE / WALK_ROUGH 注册为未实现。
7. 本步没有需要停下来问的情况：walk checkpoint 找到了；训练 / 部署的观测差异都能判断以哪边为准。

---

## 第 1 步：运行时底座（2026-10-24）

### 1.1 做了什么
- 独立环境 `data_collect_sim/.venv`（uv，Python 3.13.5，`uv.lock`）：mujoco 3.16.0（= mjlab venv）、onnxruntime 1.23.2、bam 锁到 `0007411bd82c…`（= mjlab_microduck），numpy 2.3.5（= mjlab venv），pygame 2.6.1、imageio 2.37.0、pyyaml 6.0.3。
- `duckrt/`：`messages.py`、`policy_card.py`、`obs.py`、`policy.py`、`actuation.py`（`bam/mjlab.py` 的 numpy 移植）、`backend_sim.py`、`switcher.py`，另加 `runtime.py`（统一仿真时钟的调度）、`upstream.py`（直接 import 部署端的 `constants.py` / `imu_reader.py`，不复制）、`config.py`、`testing.py`。
- 部署端代码复用方式：`OBSERVATION_DOF_ORDER`、`MOTOR_TO_ID`、`IMU_MOUNT_QUAT`、`quat_apply_inverse`、`imu_quat_to_body` 都从 `microduck/src` import（`upstream.py` 把它追加到 `sys.path` 末尾）。
- policy card：`scripts/make_policy_cards.py` 读 `configs/policy_sources.yaml` 指向的 `params/env.yaml`（用容忍 `!!python` 标签的 loader）、训练源码（ast 解析，不 import）和 ONNX metadata，生成 `configs/policies/{walk_flat,walk_flat_2600,kick}.yaml`，每个值旁边写出处和行号。

### 1.2 parity（`scripts/check_parity.py`，报告 `outputs/parity/report.json`）
方法：`scripts/parity_mjlab_rollout.py` 在 mjlab 自己的 venv 里跑 `Mjlab-Velocity-Microduck`（play 配置、1 个 env、CPU）：删掉所有 DR 事件，观测延迟 0，BAM vin = 7.5、跌落增益 = 0.1、执行器延迟固定 4 步，复位姿态固定（x = y = yaw = 0，z = 0.12），命令直接写进 command term（这个任务的 `command.build` lambda 不认 cfg 修改，见 0.2）。策略用同一个 ONNX（`onnx.reference`）。每个策略步记录 qpos、qvel、观测、动作、BAM 携带力矩。我们这边用**训练模型**（robot_walk.xml，只有脚碰地）对比，再用项目模型（allcollisions 几何）跑一遍闭环。

| 工况 | ① 观测重放：逐项最大误差 | ② 单步动力学：关节位置误差 中位 / p95 / 最大 (rad) | ③ 闭环：观测误差首次 > 1e-5 | 闭环 4 s 位移 mjlab / 我们 (m) |
|---|---|---|---|---|
| vx 0.2 | gyro 6.0e-7，gravity 2.4e-7，q 3.0e-8，q̇ / 动作 / 命令 0 | 1.2e-3 / 4.5e-3 / 7.6e-3 | 第 2 步 | (0.534, 0.096) / (0.500, 0.157) |
| 零命令 | ≤ 2.4e-7 | 8.6e-4 / 1.6e-3 / 2.0e-3 | 第 2 步 | (0.002, −0.001) / (0.001, −0.001) |
| ωz 0.5 | ≤ 7.2e-7 | 1.4e-3 / 6.7e-3 / 8.6e-3 | 第 2 步 | (0.178, 0.091) / (0.166, 0.109) |
| 悬空（重力 0，z 0.5，无接触） | ≤ 2.4e-7 | **3.2e-8 / 5.7e-8 / 8.1e-8** | 第 16 步（第 199 步 2.7e-4） | — |

结论：
- **观测构造 PASS**：四个工况、每项都 < 1e-6（float32 精度），满足 < 1e-5。IMU 用"传感器四元数 = 机身 ⊗ conj(mount)"再走部署公式，和训练的 `mounted_body_*` 一致；`tests/test_runtime.py::test_imu_matches_training_formula` 用随机姿态再验证一遍。
- **执行器 + 关节动力学一致**：悬空工况单步误差 ≤ 8e-8 rad，闭环 15 步内 < 1e-5，之后只是 float32（mjwarp）和 float64 的累积误差。BAM 移植、延迟线、步进顺序、`qfrc_bias` 的新旧都对上了。
- **有地面接触时轨迹会发散**，从第一次脚着地开始。原因已定位，是**接触生成算法不同**，不是参数：同一状态下，mjwarp（训练）在脚底生成 4 个分散约 1 cm、深度各不相同的接触点；MuJoCo C 的 mesh–plane 碰撞把 4 个点都放在最深顶点附近 1.5 mm 以内（等于点接触，脚可以绕着它晃）。两边编译后的模型逐字段比较完全相同（只有 forcerange 因 vin 固定不同，见下）。试过：把脚底凸包 `maxhullvert` 降到 64 / 32 / 16 / 8（更差，改了几何），`multiccd` 在 3.16 默认已开。没有再改几何去凑。统计上两边接近（4 s 位移差 < 7 %，见 1.3 的跟踪表；`walk_stable_5s/eval.json` 在 vx 0.2 下 DR 环境平均 0.141 m/s，我们 0.143）。

排查中找到并修掉的不一致：
1. **mjlab 复位时往延迟线里写的是全 0 目标**：`reset()` 末尾 `scene.write_data_to_sim()` 用初值为 0 的 `joint_pos_target` 跑一次执行器，所以每个训练 episode 开头 3–6 个物理步里所有关节都被命令到 0 rad，这是训练里的一个伪影。现在 `actuator.reset_target` 可选：`zeros`（复现 mjlab，parity 用）或 `hold`（当前姿态，物理上合理，默认）。复位时也像 mjlab 那样跑一次执行器计算，让电压跌落模型的"上一步力矩"状态一致。
2. mjlab 的 `observation_manager.compute()` 会返回缓存，复位后改了命令要用 `compute_group()` 重新算（只影响参考数据的第 0 步）。
3. vin 固定时 mjlab 用这个 vin 算 forcerange（±0.976 N·m）；训练时 vin ∈ [7, 8]，用 8 V（±1.042）。parity 里按 vin 设，默认配置保持训练的 8 V。

另外：项目模型（allcollisions 几何 + walk 版限位）和训练模型在这些 4 s 工况里轨迹逐位相同，多出来的碰撞几何在正常行走时没有碰到任何东西。

### 1.3 walk_test（`outputs/walk_test/<card>/report.md`）
两张卡都跑了（原因见 1.4）。默认配置：执行器延迟按训练分布每物理步从 {3..6} 抽，观测延迟 0，DR 关闭。

| | walk_flat（model_1300，指定的那个） | walk_flat_2600（同一 run 最后一个 checkpoint） |
|---|---|---|
| 20 seed × 60 s 随机命令 | **20/20 不摔** | **20/20 不摔** |
| 分段跟踪增益 vx / vy / ωz | 0.64 / 0.26 / 0.68 | 0.62 / 0.23 / 0.43 |
| vx 0.10 / 0.15 / 0.20 / 0.25 → 实际 | 0.085 / 0.116 / 0.143 / 0.188 | **0.000** / 0.104 / 0.136 / 0.165 |
| vx −0.15 / −0.25 → 实际 | −0.052 / −0.134 | −0.034 / −0.138 |
| vy ±0.15 → 实际 | +0.055 / −0.020 | +0.046 / −0.030 |
| 原地 ωz ±0.375 / ±0.6 → 实际 | +0.19 / −0.27，+0.49 / −0.40 | +0.21 / **−0.01**，+0.28 / **−0.05** |
| 直走 vx 0.2 时的航向漂移 ωz | **+0.13 rad/s（向左）** | −0.003 |
| 边走边转 vx 0.2、ωz ±0.3 → ωz | +0.30 / −0.18 | +0.07 / −0.24 |
| 静止起步零命令 10 s | 站定（抬脚 0，位移 6 mm，偏航 −0.8°） | 站定（位移 3 mm，偏航 −1.7°） |
| 行走后给零命令 | **停不下来**：10/10 次 3 s 内都没站稳，继续以约 0.1 m/s 踏步漂移 | 0.44–0.52 s 站稳 |
| 单核实时倍率（不渲染 / 每 1/15 s 渲染 320×240 头部相机） | ×61 / ×42 | ×62 / ×42 |

（瞬时速度标准差很大，ωz 约 0.4 rad/s、vy 约 0.13 m/s，这是步态里机身的摆动；按 0.5 s 窗口平均后 ωz 只有 0.03–0.1，见报告。）视频：`zero_command.mp4`、`turn_in_place.mp4`、`walk_turn.mp4`（每张卡各一套）。实时倍率测的时候进程固定在 CPU 2，EGL 渲染走 GPU。

### 1.4 ⚠️ model_1300 行走后停不下来；STAND 的处理
- 现象：静止起步给零命令能站住；**走起来以后再给零命令，会一直踏步并以约 0.1 m/s 漂移**。在 mjlab 训练环境里复现了（8 个 env，DR 开着，vx 0.2 走 4 s 后归零，6 s 后速度仍是 0.07–0.19 m/s），所以这是策略本身的行为，不是仿真器差异。
- 原因（推测，和训练配置一致）：`no_stepping` 惩罚权重在课程到第 3000 次迭代之前一直是 0（cfg:290-298, 400-405），model_1300 还在第 1300 次迭代。
- 试过的替代：不用策略、以 kp 400（部署端空闲时的 KP_DEFAULT）或 kp 125 保持 default_q：两种都会在 4 s 内倒下；把命令在 1 s 内渐变到 0：不倒，但也停不下。
- 同一 run 的 model_2600 和上游 `walk.onnx` 都能停住（3 s 后 1–2 mm/s）。
- **决定**：WALK_FLAT 仍用指定的 model_1300（低速跟踪和转向明显更好）；**STAND 用 model_2600 配零命令**（`sim.yaml runtime.policies.stand`）。热切换实测 25/25：5 种行走命令 × 5 个 seed，1300 走 4 s → 切 2600 零命令 → 0.40–0.60 s 站稳、不摔 → 再切回 1300 走 vx 0.2，正常（0.11–0.16 m/s）。两者同一训练 run、同一观测格式，切换时重置动作历史。KICK 的前后站立阶段也用 stand 角色。
- 这条需要 RL 同学确认（见总结）。

### 1.5 switcher 行为（`tests/test_runtime.py`，7 个测试全过）
- WALK_FLAT / STAND / KICK 已实现；WALK_SLOPE / WALK_ROUGH / CELEBRATE / GET_UP 收到时记 warning，模式保持，命令不生效，**也不算看门狗心跳**（否则执行器一直发未实现模式时机器人会按旧命令一直走）。
- 命令按 card 的 `command_range` 裁剪；vx = vy = 0 时 ωz 上限放宽到 0.75（训练里的原地转向环境）。
- 看门狗 200 ms：速度归零、模式保持。seq 不递增的消息丢弃。
- fall_flag：IMU 算出的机身 up 向量 z < 0.5（倾角 > 60°）持续 0.3 s。倾倒保护（同部署端 walk.py:101-107）：倾角 > 60° 时跳过策略、保持 default_q。
- KICK：stand 站 `settle_s` → kick 策略播放 `duration_s` → stand 站 `settle_s` → 回到之前的模式；整个过程中忽略新命令；每次换策略都重置动作历史。kick 的 `duration_s`、`settle_s` 在第 3 步有了球之后实测（见第 3 步之后的 kick 一节）。

### 1.6 调了哪些参数、为什么
- 没有调任何策略相关参数。所有改动都是为了和训练对齐：执行器复位行为（`reset_target`）、forcerange 的 vin 来源、碰撞几何 / 关节限位的组合方式（0.7）。
- `sim.yaml runtime.policies.stand = walk_flat_2600`：见 1.4。
- 注意：shell 里的 `PYTHONPATH=/opt/ros/jazzy/...` 会把 ROS 的 pytest 插件带进来让 pytest 崩，所有命令都建议加 `env -u PYTHONPATH`（README 里写了）。

---

## 第 2 步：头部相机（2026-10-24，`outputs/camera_check/report.md`）

### 2.1 做了什么
- `configs/camera.yaml`：挂载 body `jaw_soft`；位姿取自 `head_camera` **site**（XML 里那个 camera 朝后，见 0.1-1e）；`pos_offset_m`、`pitch_down_deg`、`fovy_deg` 都是 `# 占位，待真机实测`；320×240、15 fps。加载时用 MjSpec 加一个新相机 `head_cam`（光轴 = site +x，画面上方 = site +z），XML 不动。另加俯视相机 `top_cam`（高度按场地尺寸自动算）和测试视频用的跟随相机。
- `duckrt/camera.py`：`intrinsics()`（fovy 是竖直方向，方形像素，像素中心在整数坐标，同 OpenCV）；`HeadCamera.extrinsics()` 给出相机在世界系和机器人系下的位姿（OpenCV 相机系：x 右、y 下、z 前；机器人系原点在躯干投影到地面处，x 为航向）；`pixel_to_ground()` / `ground_to_pixel()`，射线不朝下或点在相机后面时返回 None。`FrameMsg` 带曝光时刻的外参。
- 渲染用单独的 MjData，只算运动学（`mj_kinematics` + `mj_camlight`），所以相机可以在任意物理步曝光，不影响动力学（见 1.2，`qfrc_bias` 的新旧会影响 BAM）。

### 2.2 投影验证：PASS
- 地面放 15 个 1 cm 半径的薄圆片（不参与碰撞），渲染**分割图**（geom id），取每个标记像素质心 → `pixel_to_ground` → 和真值比；再把真值 `ground_to_pixel` 和质心比。
- 结果（4 倍分辨率渲染，K 按比例缩放）：默认相机（标记在 0.7–2.5 m）最大 8.2 mm（远处，约 0.34 像素的质心误差）；下俯 35° 时（0.25–1 m）站立 0.5 mm、**行走中的一帧 1.2 mm**。320×240 原分辨率下近处标记 < 2.4 mm。
- 排查中踩的坑：分割渲染要关 MSAA（`visual.quality.offsamples = 0`），否则小标记边缘的 id 颜色被混合，id 会错；贴着画面边缘的标记质心有偏差，不计。

### 2.3 头部姿态不是 STAND keyframe 那样，而且站和走不一样
| 策略 / 状态 | 相机俯角 | 离地高度 | neck_pitch（默认 0.349） |
|---|---|---|---|
| walk_flat（1300）静止零命令 | 16.5° 向下 | 0.229 m | 0.156 |
| walk_flat（1300）vx 0.2 | 2.5° 向下 | 0.243 m | 0.354 |
| walk_flat_2600 静止零命令 | 20.9° 向下 | 0.224 m | 0.130 |
| walk_flat_2600 vx 0.2 | 6.4° 向下 | 0.241 m | 0.268 |

策略把头当作平衡用的质量在动：**站着时低头约 15–20°，走起来抬回来**。所以起步 / 停下时画面俯角会变约 15°。§0.6 里 STAND keyframe 下"俯仰 +0.4°"只是关键帧姿态，策略运行时不是这样。`FrameMsg` 每帧带外参，投影本身不受影响；但这对 VLA 的输入分布和真机标定有影响，列进给 RL 同学的问题。

### 2.4 可见性（默认相机：fovy 45°、附加俯角 0，站立时实际俯角 ≈ 20°）
| 目标 | 像素宽 | 是否完整可见 |
|---|---|---|
| 40×40 cm 旗垫 @ 0.5 m | 320（超出画面） | 不完整（2/4 角点） |
| 旗垫 @ 1 m / 2 m / 3 m | 157 / 69 / 44 px | 完整 |
| 球 @ kick 窗口 (0.09, −0.042) | — | **不可见** |
| 球 @ 0.15 / 0.3 / 0.5 m | — | 不可见（画面下沿对应地面 0.33 m） |
| 球 @ 1 m | 24 px | 可见 |

**俯角 × fovy 扫描**（附加俯角是在当前 site 帧基础上再往下；站立时实际俯角 ≈ 附加值 + 20°）：
- fovy 45°：附加 ≥ 40° 才能看到 kick 窗口的球，但那时 0.5 m 以外的旗垫一个都不完整。看球和看导航目标不能兼顾。
- fovy 60°：附加 30° 起能看到球（31 px，刚进画面），同样看不到完整的旗垫。
- fovy 75°：附加 30°：球 1612 px + 0.5 m 旗垫完整。
- **fovy 90°（竖直，4:3 时水平约 106°）、附加 20–30°**：球 802–2576 px，0.5–2(3) m 的旗垫全部完整可见。这是扫描里唯一同时满足"踢球距离看得到球"和"0.5–2 m 看得到旗"的区域。

**建议（不改默认值）**：真机若用 M12 镜头，选竖直视场 ≥ 90° 的广角，安装时比 `head_camera` site 再向下 20–30°；或者接受踢球阶段看不到球（盲踢策略本来也不看球），只要求在约 0.3 m 外能看到球并对准。确定后改 `camera.yaml` 的 `fovy_deg` / `pitch_down_deg`，`camera_check.py` 重跑。注意广角镜头有畸变，这里是针孔模型。

### 2.5 步态抖动（walk_flat，相机相对重力，20 s，50 Hz 采样）
| vx 命令 | 俯仰 std / 峰峰 / 主频 | 横滚 std / 峰峰 / 主频 | 高度 std / 峰峰 |
|---|---|---|---|
| 0（stand） | 0.07° / 0.38° / — | 0.25° / 1.45° / 1.9 Hz | 0.1 / 0.5 mm |
| 0.1 | 3.31° / 15.9° / 2.30 Hz | 1.94° / 7.6° / 2.30 Hz | 3.6 / 16.2 mm |
| 0.2 | 1.54° / 6.7° / 2.15 Hz | 2.61° / 8.0° / 2.15 Hz | 2.6 / 10.8 mm |
| 0.25 | 1.26° / 6.7° / 2.15 Hz | 2.82° / 8.7° / 2.15 Hz | 2.6 / 11.7 mm |

主频约 2.15–2.3 Hz（= 步频）。vx 0.1 的俯仰抖动最大（峰峰 16°），低速时步态最不稳。这组数要和真机对比，用来设训练增强（旋转 ±3–8°、平移 ±1 cm 量级）。

### 2.6 调了哪些参数、为什么
- 没改相机默认值（都是占位）。`offsamples = 0` 只在 camera_check 的场景里设，正常 RGB 渲染保留抗锯齿。

---

## 第 3 步：模块化场景（2026-10-24，`outputs/scenes/`）

### 3.1 做了什么
- `duckrt/scene/modules.py`：7 种模块（arena / flag / forbidden_zone / obstacle / ramp / ball / goal）的 schema（必填、类型、取值范围），加载时校验，未知参数、缺必填项、越界、未知颜色都会报错并指出是哪个布局的哪个模块。每个模块生成一个 body `mod_<id>`，geom 命名为 `mod_<id>_<部件>`。碰撞按表格要求：旗杆、围挡、障碍、坡道、球门、球碰撞；旗垫、禁区不碰撞（contype = conaffinity = 0）。预留 `texture` 字段（arena / flag / zone / obstacle / ramp），本阶段为空。
- 颜色统一来自 `configs/palette.yaml`（也接受显式 RGBA）。球的半径、质量、摩擦、惯量默认取 kick card（= 训练用的 ball.xml）。
- `assets/modules/*.yaml`：命名参数集（`flag_red`、`ramp_up_down`、`goal_small` ……）。`assets/layouts/*.yaml`：用 60 cm 网格（`cell`，原点在场地西南角，可加 `offset_m`）或精确坐标（`pos`）放模块，带 `yaw_deg` 和逐实例参数覆盖；命令行 `--set ramp.angle_deg=7` 也能覆盖。
- `duckrt/scene/builder.py`：MjSpec 上依次加机器人（allcollisions 几何 + walk 限位）、灯光、arena 地面（`floor` 平面）和模块、相机（`head_cam`、`top_cam`）；构建时检查：模块都在场地内、两两不重叠（有向矩形分离轴判定）、不压机器人起点（12 cm 圆；布局可以用 `on_modules` 声明起点就在某个模块上，比如坡顶平台）。机器人起点高度 = 关键帧躯干高度 + 起点下方静态场景的高度（射线只打 group 0 的场景几何）。
- 特权查询：`SimBackend.module_states()` / `module_state(id)` 返回每个模块的 id、类型、定义名、当前世界位姿（球取自由关节）、尺寸参数、颜色和命名 site（旗中心、坡顶中心、球门线）。
- 布局：`flat_single_flag`（红旗在起点前 1.5 m）、`ramp_test`（坡底在起点前 0.5 m，坡长 0.8 m，平台 0.6 m）、`ramp_test_down`（同一坡道镜像，起点在平台上）、`demo_v1`（3.6 × 2.4 m：起点 → 上坡 / 平台 / 下坡 → 旗 A → 中间禁区 + 障碍 → 旗 B → 球 → 球门；软垫位置 cell (5, 1) 留空并注释）、`kick_test`（空场 + 球）。

### 3.2 检查结果（`scripts/build_scene.py --all`）
5 个布局全部通过：站立 5 s 无 NaN，最大穿透 1.7 mm（就是脚底正常接触），最大自由度速度 1.37 rad/s，不摔，球 5 s 漂移 0.4 mm。每个布局输出俯视图、起点头部相机图、站立 5 s 后的头部相机图。

### 3.3 发现 / 修掉的问题
- **MjSpec 的 `body.ipos` 默认值是 `[nan, 0, 0]`**（"未设置"的标记），只设 `explicitinertial = True` + mass / inertia 时，球的质心被编译到了世界原点，于是球自己滚走（5 s 0.73 m）。必须显式设 `ipos`、`iquat`。
- 俯视图偏亮，把 headlight 漫反射从 0.6 降到 0.4、环境光 0.3 → 0.25，方向光 0.55。

## KICK（第 1 步的 KICK 模式，用第 3 步的球做验证；`scripts/kick_test.py`，`outputs/kick_test/report.md`）
- 流程走 switcher 的真实 KICK 序列：stand（model_2600 零命令）站 0.5 s → kick 播放 → stand 站 0.5 s → 回到原模式。球在 kick 开始播放时按训练方式瞬移到窗口里（trunk 根节点 yaw 系下的偏移）。
- **窗口**（站立起步，每格 4 次；成功 = 球峰值速度 ≥ 0.3 m/s 且方向偏差 ≤ 30°）：x 0.060–0.090 基本 100 %，x 0.105 时 y 两端开始失败，x 0.120 全部失败；y −0.072 到 −0.027 可靠，−0.012 不行。也就是**球要在根节点前 6–10 cm、右脚中线 ±3 cm 内**。训练里只覆盖了 (0.09, −0.042) ± 0.015。
- 窗口中心：球峰值速度 1.14–1.17 m/s（训练目标 1.0），滚出 2.2–2.5 m；**方向比机身朝向偏右 6–8°**（峰值速度方向）。在 kick 训练用的 allcollisions 关节范围下偏右约 −14°～−22°（看位移方向），说明偏差是策略本身的，不是我们的关节限位造成的。
- 踢的时候 hip_yaw 会顶到 walk 模型的限位（余量 0）；换成 kick 训练的 ±0.436 范围也会顶到另一端（余量 0.001），球速 1.30 vs 1.17 m/s，成功率相同。保留 walk 限位。
- **duration_s = 1.1 s**：关节最大速度回到 < 0.5 rad/s 的时刻 p95 = 0.86 s，加 0.2 s 余量。用 1.1 s 重新验证：站立起步 10/10，走 3 s 后直接 KICK 10/10（stand 0.5 s 后机身都已静止），无摔倒。已写回 `configs/policies/kick.yaml` 的 `duration_s` 和 `validated_on`。
- 视频：`kick_centre.mp4`、`kick_after_walk.mp4`。

---

## 第 4 步：坡道测试（2026-10-24，`outputs/ramp_test/report.md`，更陡的补充在 `outputs/ramp_test/extra_steep/`）

### 4.1 设置
- 只用平地步态 walk_flat（model_1300），不训练任何东西。坡道：水平坡长 0.8 m，平台 0.6 m，宽 0.4 m，两侧 4 cm 护栏，摩擦 1.0。上坡从坡底前 0.5 m 起步，到平台中心算成功；下坡从平台起步，越过坡底 0.25 m 算成功。每个角度、每个方向 10 次（起点 ±2 cm / ±3° 扰动，执行器延迟按训练分布随机），vx = 0.6 × 0.25 = 0.15 m/s，另加 1 次 vx 0.25。
- **两个变体**：A = 题目要求的固定前进命令；B = 同样的 vx，加执行器式的 10 Hz 航向 / 中线保持（用真值位姿，ωz 限在 ±0.375）。原因：A 的失败**几乎全是航向漂移把机器人带出 0.4 m 宽的坡道**（摔倒点都在 |y| ≈ 0.21–0.29 m，也就是护栏上），**连 0° 的平坦"坡道"上坡也只有 5/10**，所以 A 测的主要是航向漂移，不是爬坡能力。

### 4.2 结果
| 坡角（坡高） | A 上坡 | A 下坡 | **B 上坡** | **B 下坡** | B 上坡时坡面水平速度 | B 上坡 / 下坡通过时间 |
|---|---|---|---|---|---|---|
| 0°（0） | 5/10 | 9/10 | **10/10** | **10/10** | 0.116 m/s | 14.1 / 11.4 s |
| 3°（4.2 cm） | 9/10 | 1/10 | **10/10** | **10/10** | 0.076 m/s | 17.8 / 9.6 s |
| 5°（7.0 cm） | 8/10 | 1/10 | **10/10** | **10/10** | 0.057 m/s | 21.3 / 8.3 s |
| 7°（9.8 cm） | 9/10 | 9/10 | **10/10** | **10/10** | 0.044 m/s | 25.4 / 7.5 s |
| 上限速度 vx 0.25 那一次 | 0–7° 上坡全失败，下坡只有 7° 成功 | | 0–7° 全成功 | 0–7° 全成功 | | |

补充（只跑了 5 次 + 1 次上限速度，`extra_steep/`）：
- **10° / 12° / 15° 上坡：vx 0.15 时 0/5**，A、B 都一样。不是摔倒，是**卡在坡底**：躯干停在 u ≈ 0.02–0.04 m，原地踏步、没有前进，电流也没饱和。10° 时用 vx 0.25 的那一次（B）能上去；12° 用 0.25 也不行。
- 下坡：10° 5/5，12° 4/5，15° B 4/5、A 1/5（A 摔 5 次）。

其他观察：
- 机身俯仰（`pitch.png`，变体 B）：坡上平均 +0.2°～+1.4°（略低头），步态内 −1°～+3° 波动。下坡 7° 时波动最大（到 +3°）。机身保持接近竖直，没有顺着坡面倾斜。
- 关节力矩：变体 B 峰值髋俯仰 0.25–0.77 N·m（下坡最大）、膝 0.57、踝 0.55–0.61；**电流限幅（0.64 N·m）占比都是 0 %**。峰值超过 0.64 是因为 BAM 的输出力矩里含摩擦项。A 变体里撞护栏、绊倒时会有 1–3 % 的步数在电流限幅上。这一版的 XL330 在 ≤ 7° 时没有过载迹象。
- 上坡越陡越慢：坡面水平速度 0.116 → 0.044 m/s（7° 只剩平地的 38 %），10° 附近降到 0。

### 4.3 给 RL 同学的结论（这份表会直接交过去）
- **≤ 7° 的坡，平地步态够用**：只要上层做航向保持，上下坡 10/10、不摔、不过载；代价是上坡很慢（7° 时 0.044 m/s）。
- **≥ 10° 上坡需要单独处理**：低速命令下卡在坡底；要么训练坡道 / 地形课程，要么让执行器在坡底给更大的 vx（10° 时 0.25 能上，12° 不行）。
- 下坡到 10° 都还好，12–15° 开始摔。
- 仅凭固定命令走窄坡道不可靠，**根源是 walk_flat 的航向漂移**（walk_test 里直走 vx 0.2 时 ωz ≈ +0.13 rad/s），和坡度本身无关。

---

## 第 5 步：遥控查看器（2026-10-24，`scripts/teleop.py`）

### 5.1 做了什么
- 一个 pygame 窗口：主画面是头部相机 320×240 放大 3 倍，右上角小窗是 `top_cam`，底部 5 行 HUD：模式、当前策略、档位、fall_flag、看门狗、发出 / 裁剪后的命令、实际机身速度、位姿、相机俯角、仿真时间、实时倍率，外加按键提示。不用 `mujoco.viewer`。
- 按键用 `pygame.key.get_pressed()` 读状态，可以同时按。W/S、A/D、Q/E 按住生效、松开归零，变化率限制为 0.3 s 从 0 到满速（上层 10 Hz 时每 tick 最多变满速的 1/3）。Shift 切低 / 高档（card `command_range` 的 50 % / 100 %），1 = WALK_FLAT，0 = STAND，J = KICK（单次），R 重置布局，Esc 退出。`--layout`、`--set`（模块参数覆盖）、`--seed`。
- 调度：上层 10 Hz 发 CommandMsg，相机 15 fps（`SimRuntime` 在物理步级别按时刻曝光），策略按 card 的频率；全部在同一个仿真时钟下推进，按墙钟节拍跑；仿真落后墙钟超过 0.1 s 时打印 warning，并重设节拍基准（不会无限追赶）。
- `on_tick(state, frame, command)`：每个控制 tick 调用一次，参数类型就是 `messages.py` 里的 `StateMsg` / `FrameMsg`（这一 tick 内没曝光就是 None）/ `CommandMsg`。现在是空函数，第二阶段的记录器挂在这里。
- 启动直接进 WALK_FLAT（按 W 就走）。走过之后松开按键，walk_flat 会继续踏步（见 1.4），HUD 会提示"按 0 停下"。

### 5.2 自测
- `--smoke 4`（无窗口驱动跑真实节拍的主循环）：墙钟 4.0 s → 仿真 4.00 s，实时倍率 0.98，60 帧头部画面（15 fps）。
- `--autopilot`（无窗口，按人会按的虚拟键：朝旗 A 的方位角 > 5° 就按 Q/E，方位角 < 90° 时一直按 W，低档）：demo_v1 从起点 → 上坡 → 平台 → 下坡 → 旗 A，**9 个 seed 里 8 个到达**（27.9–29.4 s），1 个在下坡段摔倒。截图在 `outputs/teleop/`。
- 试过的失败版本也说明了操作上的问题：
  1. 方位角 > 35° 就停下原地右转：坡顶平台上命令 ωz −0.75，机器人反而向左转并往后滑。walk_flat 的原地右转本来就弱（平地 −0.6 → −0.40），在坡上会失效。
  2. 高档（vx 0.25）：向左的航向漂移（约 +0.2 rad/s）和按住 E 能得到的右转（约 −0.18 rad/s）差不多大，从下坡侧面掉下去。
  → 在 demo_v1 里遥控：**用低档，边走边转**。

### 5.3 没法在这里做的
- 真窗口（X11）里的手动操作需要你来试；窗口代码路径和无头 smoke 是同一套，只是 SDL 驱动不同。

---
---

# 第三阶段：供货商鸭子（HD1910）+ 真机相机 + 录制器 + 场景随机化（2026-11-27 起，分支 `feat/hd1910-vla-data`）

路径约定：`V/` = `third_party/Microduck-kissqy/microduck-hd1910/`（供货商 @97170fa），`RL/` = `third_party/microduck_rl/src/mjlab_microduck/`（官方训练仓库 @8d0db74），`O/` = `third_party/microduck/`（官方运行时 daemon-v0.15.1 @1fa84386），`BAM/` = `third_party/bam/bam/`（Rhoban/bam @62bd8ce，官方训练仓库 uv.lock 锁定的版本）。四个仓库都由 `data_collect_sim/scripts/fetch_third_party.sh` 按固定提交 sparse 拉取，不进 git。

## 第 0 步：调研（2026-11-27，只读）

### 0.0 第三方来源
| 名字 | URL | 提交 | 取了什么 |
|---|---|---|---|
| Microduck-kissqy | github.com/kissqy/Microduck-kissqy | `97170fab7b9fb6570bedac6de0569c04c3eb43bf`（= 题目里的 97170fa，main 当前 HEAD） | `microduck-hd1910/` 下的 policies、kinematics、console、packaging/models、mediad、duck-control、robotd、docs、training-console/{training,docs}（约 170 MB） |
| microduck_rl | github.com/pollen-robotics/microduck_rl | `8d0db74916a4f833d1d9b95d6a1d7f4d13b9d5ec` | `src/`（含 54 个 STL）、pyproject、uv.lock、docs |
| microduck（运行时） | github.com/pollen-robotics/microduck | `1fa84386f07884e27866411bc1ba166977bced95`（tag `daemon-v0.15.1`） | duck-control、robotd、kinematics、mediad、docs |
| bam | github.com/Rhoban/bam | `62bd8ce12154340be97e06f7f41a0ca8f116d967`（branch mjlab_frictionloss，见 `third_party/microduck_rl/uv.lock:104-106`） | `bam/` |

关键文件 sha256 共 75 个，在 `data_collect_sim/scripts/third_party.sha256`，fetch 脚本拉完自动校验。最关键的几个：
- `V/firmware/policies/walk/policy.onnx` `1cbf8730eadd75a5…1795f`（= `deployment-runtime.json` 的 `model_sha256`）
- `V/firmware/policies/kick_left/policy.onnx` `ee0376c927044cde…9a6d`（= `V/firmware/packaging/models/ee0376c9…/` 目录名）
- `V/training-console/training/hd1910_m6.json` `ef2d51adfb1cc083…fceb`（= walk contract `model.actuators[0].parameter_file.sha256`）
- `RL/robot/microduck/robot_allcollisions_backlash.xml` `ccee92e4…a9e6`；`RL/robot/microduck/robot_groundcontact_backlash.xml` `8ddae05f…7d59`

### 0.1 "已知情况"逐条核实

**A. 供货商鸭子**

| # | 说法 | 结论 | 证据 / 说明 |
|---|---|---|---|
| A1 | 基于官方 0.15.1；Radxa ZERO 3W + 15 个 HD1910，策略控 14 个，顺序同 policy card | ✔ | `third_party/Microduck-kissqy/README.md:19,23`；contract `runtime_joint_order`、ONNX metadata `joint_names` 与我们的 `OBSERVATION_DOF_ORDER` 逐个相同；第 15 个是嘴（`O/duck-control/src/obs.rs:6-20` "mouth excluded"）。 |
| A2 | policies 下有 walk / kick_left / sitstand / ground_pick / roulade / stand，各有 onnx + contract + training-config | ✔（小出入） | `sitstand/` 没有 `training-config.json`（有 `training-request.json`）。`stand` 的任务是 `Mjlab-StandUp-Rough-Backlash-MicroDuck`（**倒地起身**的教师），`teacher_only: true` ✔。 |
| A3 | kick_right 权重不在源码树，只有来源记录 | ✔ | `V/firmware/packaging/models/67ad09d82f4865d222a7ae06f250cf9f/` 只有 manifest / contract / 配置，没有 onnx。补充：它的任务是 `Mjlab-BallKick-Flat-MicroDuck`，**不带齿隙**（contract `gear_backlash.enabled false`，执行器 `Hd1910ActuatorCfg`），独立训练、不是 kick_left 的镜像（manifest:14），窗口同样 0.5 s。 |
| A4 | walk：任务名、61→14、50 Hz、归一化在 ONNX 里 | ✔ | contract `task`、`input_dim`、`output_dim`、`control_hz`、`obs_normalizer: baked_in_onnx`；ONNX 实测输入 `obs[1,61]`、输出 `actions[1,14]`。 |
| A5 | 观测顺序 base_ang_vel(3), projected_gravity(3), joint_pos(14), joint_vel(14), actions(14), command(3), head_command(4), body_command(6) | ✔ | contract `observations.terms`、ONNX metadata `observation_names`；运行时布局 `O/duck-control/src/obs.rs:12-31`。 |
| A6 | 速度命令 vx ±0.4、vy ±0.3、wz ±1.0 | ✔ | contract `commands.twist.ranges`。采样规则见 0.2。 |
| A7 | head_pose 范围 ±0.05/±0.05/±0.07/±0.015 | **✘ 这是配置初值，不是实际训练用的范围** | velstand 是热启动，所有课程在第 0 步就塌到最后一档（`RL/tasks/microduck_velstand_env_cfg.py:10-17`），contract `training_physics.curricula.head_pose_range` 只有一档 `step 0: [[-1.1,1.1],[-1.1,1.1],[-1.4,1.4],[-0.31,0.31]]`；`walk/deployment-runtime.json` 的 `commands.head_pose` 也是这组。body_pose 范围 ✔（课程只有一档，和初值相同）。 |
| A8 | home 姿态 | ✔ | contract `runtime_home_rad` = `RL/robot/microduck_constants.py:120-140` HOME_FRAME。ONNX metadata 是 3 位小数的版本。 |
| A9 | 动作映射 `home + 1.0 × 原始输出`，无额外滤波 | **训练端 ✔；真机部署 ✘** | 训练：contract `action_mapping`、`action_filter.enabled false`、`action_filter_note`"训练未加额外头腿EMA"。但 walk 目录里有 `deployment-execution.json`（`mode uniform, action_scale 1.0, head_lowpass 0.5, legs_lowpass 0.7`），供货商运行时加载它（`V/duck-control/src/deployment.rs:169-179`），对 walk 网络的关节目标做一阶低通 `y = α·target + (1−α)·y_prev`，头 α=0.5、腿 α=0.7，上一次输出作状态（`V/robotd/src/control.rs:620-771`）；`V/docs/design/r17-settings-design.md:43` 写明"当前沿用 v153 的基础 1.0、头部 0.5、腿部 0.7。原始导出中的 1／1／1 仍是训练来源"。**真机上跑的 walk 带滤波，训练时不带。** kick 走 `target_filter_passthrough`（不滤波）。处理见 0.10。 |
| A10 | walk 同时负责零速保持和倒地恢复 | ✔ | 任务 VelStand（walk + 保护性摔倒 + 起身，`RL/tasks/microduck_velstand_env_cfg.py:1-8`）；standing 环境 25 %（课程 `standing_envs`）。 |
| A11 | kick_left 同为 61 维、观测无球、官方一次动作窗口 | ✔ | 窗口细节见 0.5。 |
| A12 | timestep 0.005、decimation 4、implicitfast；walk iterations 30 / ls 50，kick 10 / 20 | ✔（补充） | contract `training_physics.simulation.mujoco`。另：两者 `ccd_iterations` 都是 **50**（XL330 那套是 100），`nconmax` walk 200 / kick 50，`njmax 1500`，mujoco 3.10.0 + mujoco-warp（`third_party/microduck_rl/uv.lock:907-908`）。 |
| A13 | 训练模型是 `V/firmware/console/verification/reference_training_8d0db749.xml` | **✘（对 walk 不对）** | 这个文件和 `RL/robot/microduck/robot_groundcontact_backlash.xml` 逐字节相同（去掉行尾空白），是 **kick_left** 的模型（81 个 geom、只有两只脚命名）。walk 的任务 `Mjlab-VelStand-Rough-Backlash-MicroDuck` 用 `robot_allcollisions_backlash.xml`（`RL/tasks/__init__.py:252-260`），再经 `name_servo_collision_geoms` 把舵机壳碰撞几何命名为 `<body>_<k>_servo_collision`（`RL/robot/microduck_constants.py:62-85`）：编译后 140 个 geom、17 个命名碰撞几何，和 walk contract `model.collision_geoms` 的 17 个名字逐个相同。两个模型的刚体、关节完全一样，差别只在碰撞几何（allcollisions 70 个可碰撞 geom，groundcontact 11 个）和一条 `neck_pitch`/`jaw_soft` 接触排除。 |
| A14 | 含 14 个被动齿隙关节（±1°），总质量 0.82 kg | ✔，**但 0.82 kg 不是 XML 里的值** | 齿隙关节 ✔（contract `gear_backlash`，±0.017453 rad）。官方 XML 编译后总质量 **0.7372 kg**；0.82 kg 来自供货商训练中控的"增重配方" `hd1910_820g_v1`（`V/training-console/training/recipe.py:12-28`）：10 个装舵机的刚体每个舵机壳 +5 g（HD1910 23 g vs XL330 18 g，trunk_base ×2、yaw2roll、upper_leg ×2×2、leg、neck ×2、yaw_roll_motion、jaw_soft ×2、bearing_roll、leg_2），再 jaw_soft +3 g、trunk_base +4.75682 g；主惯量按质量比放大，质心不变。最终值在 contract `model.bodies`（每个刚体的 mass / ipos / iquat / 主惯量）。 |
| A15 | mesh 来自官方训练仓库 @8d0db74 | ✔ | `RL/robot/microduck/assets/*.stl`，54 个。 |
| A16 | 执行器 `hd1910_actuator.py` + `hd1910_m6.json`；kp_fw 5.0、vin (7.4, 8.0)、掉压增益 (0, 0.2)、vin_min 7.0、延迟 3–6 步 | ✔ 参数；**两处更正** | ① `hd1910_m6.json` 的 `"actuator": "sts3215"`：BAM 用的是**飞特 STS3215 的控制律**（`BAM/feetech/actuator.py:22-94`：error_gain 0.166、max_pwm 0.97、乘 JSON 里的 `error_gain_ratio` 1.3217、目标经 `max_velocity`（JSON 里 100 rad/s → 每物理步最多 0.5 rad）限速平滑），不是 XL330 的。② 复位时 `q_target_smooth` 设成的是 `cmd.pos`，即**当前编码器读数**（电机 + 齿隙），不是当前命令（`hd1910_actuator.py:28-32`）。另：训练用的 BAM 是 @62bd8ce，摩擦实现和我们 XL330 移植的 @0007411 不同（见 0.6）。 |
| A17 | 编码器位置 = 电机 + 被动齿隙，速度是电机侧 | ✔（补充） | BAM 控制律和摩擦用电机侧速度（`RL/actuator/friction_dr_bam.py:58-112`）；**策略观测的关节速度也是电机 + 齿隙**（contract `gear_backlash.policy_joint_velocity`；`RL/tasks/mdp.py:6407` joint_vel_rel_backlash）。 |
| A18 | `robot_walk.xml` 的 head_camera site `(0.01175, 0, -0.0735)`、quat `(0.707107, 0, 0.707107, 0)` | ✔ | `V/firmware/kinematics/assets/alpha/robot_walk.xml:66`，在 `bottom_head_shell` 上；这个刚体和训练模型里的 `jaw_soft` 是同一个坐标系（同 pos `-0.0179 0 0.0145`、同 quat）。训练 XML 里的 site 仍是 `(0.0155, -9.14e-5, -0.0733)`（`reference_training_8d0db749.xml:276`），和 XL330 版相同。两者差 3.75 mm（主要沿光轴）。 |
| A19 | IMU 观测项是 `*_imu_misaligned` | ✔ | 公式见 0.4。 |
| A20 | 授权：自训模型个人非商业 | ✔ | `V/firmware/policies/LICENSE:12-18`；`third_party/Microduck-kissqy/README.md:259`。官方 mesh 是 CC BY-NC-SA（见 workspace README）。都只放 `third_party/`。 |

**B. 真机相机**

| # | 说法 | 结论 | 证据 |
|---|---|---|---|
| B1 | IMX219 固定 1920×1080 模式，输出 1280×720 | ✔ | `V/firmware/mediad/src/pipeline.rs:1621-1633`（`fmt:SRGGB10_1X10/1920x1080`）、`:252`（720p30）、`:1481`（UYVY）。`V/firmware/mediad/src/camera.rs:72` 给这个模式写的视场是 62°。 |
| B2 | 相机转了 90°，管线不旋转，使用方自己转 | ✔ | `pipeline.rs:28-33,117-119`；`main.rs:109-114`（`--rotate` 默认 90："How far the camera is mounted from upright, clockwise"）。 |
| B3 | 内参数值、存疑两处 | **无法核实** | `configs/calib/` 下的两份 JSON 不在本机（全盘搜索也没有）。题目里给的数值先抄下，第 2 步要用 JSON 生成 `camera_real.yaml`。 |
| B4 | 视场：水平约 57°（左 22° / 右 35°）、垂直约 96° | 待第 2 步用配置算 | |
| B5 | 外参临时，不用于仿真 | ✔ | 不使用。 |

**C. 现有仓库**：逐条核对无出入（`configs/sim.yaml`、`duckrt/actuation.py` 只支持 XL330；`ObsBuilder` 的 7 个项；`CommandMsg` 4 个字段；`camera.py` 的 `intrinsics()` / `ground_to_pixel` / `pixel_to_ground`；`SimRuntime.on_tick`；`teleop.py:40` 空的 `on_tick`；`load_layout` / `apply_layout` / `LayoutError` / `texture` 字段；光照写死在 `builder.add_sky_and_light`；`module_state`、`render(segmentation=True)`；`course_video.py` 的 `Course.goto` / `kick_at_goal`）。`accept.py --walk walk_flat --stand walk_flat_2600 --kick kick --quick` 开工前重跑：除"名称 / 时间"一行外和 `outputs/acceptance/baseline_quick/report.md` 逐行相同。

### 0.2 walk 与 kick_left 的训练定义（出处都是各自的 `deployment-contract.json`，下称 contract；必要处对照 RL 源码）

#### 观测（两者相同，`observations.terms`，`enable_corruption true`，无历史）
| 维度 | 项 | 定义 | 训练噪声 | 训练延迟（策略步） |
|---|---|---|---|---|
| 0–2 | base_ang_vel | `quat_apply(q_mis, ω_trunk_body)`，q_mis 是每个环境固定的随机安装误差（随机轴、角度 U(0, 6°)） | U(±0.03) | 0–1，每 64 步重采样 |
| 3–5 | projected_gravity | `quat_apply(q_mis, g_b)`，g_b = 机身系下的重力方向，**直立时 (0, 0, −1)** | U(±0.01) | 0–1，每 64 步 |
| 6–19 | joint_pos | (电机 + 齿隙) − home，`biased: true`（编码器偏置 DR，±0.015） | U(±0.001) | 0 |
| 20–33 | joint_vel | 电机 + 齿隙的速度 | U(±0.25) | **固定 1 步**（`delay_min_lag 1, delay_max_lag 1`） |
| 34–47 | actions | 上一步原始输出 | 无 | 0 |
| 48–50 | command | twist (vx, vy, wz) | 无 | 0 |
| 51–54 | head_command | walk：head_pose 命令；kick：`zero_command_padding`（恒 0） | 无 | 0 |
| 55–60 | body_command | walk：body_pose 命令；kick：恒 0 | 无 | 0 |

源码：`RL/tasks/mdp.py:3760-3803`（IMU 两项）、`:6387-6436`（齿隙编码器）、`:5318-5329`（零填充）。

#### 动作
`JointPositionAction`，scale 1.0，`use_default_offset`，不裁剪（contract `actions.joint_pos`）；`q_target = home + a`。部署滤波见 0.1-A9。

#### 命令采样
- walk twist（contract `commands.twist`；`RL/tasks/mdp.py:4708-4776`；mjlab 1.3.0 `velocity_command.py:91-99`）：每 3–8 s 重采样；均匀 vx ±0.4、vy ±0.3、wz ±1.0；20 % forward-only（vx = max(|vx|, 0.3)，vy = wz = 0）；25 % standing（全零，课程最终档）；15 % 原地转（vx = vy = 0，|wz| ∈ [0.4, 1.0]，覆盖 standing）。heading 环境 0 %。
- walk head_pose：每 2–5 s，各维独立 U(±1.10, ±1.10, ±1.40, ±0.31)；body_pose：每 2–5 s，U(±0.005 m ×3, ±0.05 rad ×3)。两者都不清零（`zero_command_prob 0`）。
- kick twist：vx、vy U(±0.01)、wz U(±0.05)，每 5–10 s（一个 5 s 回合基本只采一次）；继承的 `rel_forward_envs 0.2` 让约 20 % 回合的命令是 (0.3, 0, 0)（mjlab 1.3.0 的行为；供货商训练机上的 mjlab 版本没有记录）。部署时 twist 恒为 0。

#### 域随机化（本阶段全部取名义值，列给后面用）
| 项 | walk | kick_left |
|---|---|---|
| 复位 | xy ±0.5、yaw ±π、z 0.12–0.13，关节 = HOME；倒地起始概率按课程（最终 crouch 0.2 等） | 站立：z 0.11–0.12、倾角 ±5°、关节 HOME ±0.05 rad；球见 0.5 |
| 推 | push ±0.3 m/s 每 3–6 s；topple_push 按课程到 ±1.2 m/s 每 4–8 s | push 按课程到 ±0.3 m/s 每 3–6 s |
| 脚底摩擦 | abs U(0.7, 1.3) | 同 |
| 编码器偏置 | ±0.015 rad | 同 |
| 质心 | 躯干 ±0.015 m、头 ±0.01 m（reset）；`base_com` startup ±25/25/30 mm（`body_names` 为空，可能不起作用） | 躯干 / 头按课程到 ±0.015 / ±0.01 |
| 质量 / 惯量 | pseudo_inertia α [−0.0256, 0.0244]（质量 ×0.95–1.05） | 同（躯干） |
| BAM 摩擦倍率 | U(0.9, 1.1) | 同 |
| armature 倍率 | U(0.9, 1.1) | 同 |
| 电池 / 掉压 / 延迟 | vin U(7.4, 8.0)、掉压增益 U(0, 0.2) V/N·m、vin_min 7.0、命令延迟每物理步 U{3..6} | 同 |
| IMU 安装误差 | ≤ 6°（每环境固定） | 同 |

#### 碰撞
- walk：`robot_allcollisions_backlash.xml` + 舵机壳命名 + `FULL_COLLISION`（contract `model.collision_overrides`：所有 `.*_collision` 的 contype = conaffinity = 1，condim 1；两只脚 condim 3、priority 1、摩擦 1.0；未命名的碰撞几何保持 XML 默认）。
- kick_left：`robot_groundcontact_backlash.xml` + 同一 `FULL_COLLISION`（只有两只脚命名）。

#### 地形
- walk：rough 生成器（contract `training_physics.terrain`）：flat 25 %、金字塔台阶（台阶高 0–1.5 cm）25 %、随机格子（0–1 cm）30 %、金字塔坡（`slope_range` 0.03–0.1，约 1.7°–5.7°）20 %；无课程（`curriculum false`）。
- kick_left：平地。

### 0.3 `head_pose`（4 维）与 `body_pose`（6 维）—— 已查清，不需要停
- **head_pose**：4 个头部关节相对 HOME 的**角度偏移**，单位 rad，关节空间，顺序 `[neck_pitch, head_pitch, head_yaw, head_roll]`。奖励比较的是"输出端"角度（电机 + 齿隙）减去 default（`RL/tasks/mdp.py:5331-5398` head_pose_tracking 的 docstring 与实现；`RL/tasks/microduck_velocity_env_cfg.py:656-676`）。walk 里是主要目标之一（`head_pose_tracking` 权重 2.0、std 0.5；`head_pose_bias` 1 s EMA 的 L1，权重 3.0，contract `rewards`）。**零命令 = HOME 头姿**：neck_pitch 0.3491、head_pitch 0.3491、head_yaw 0、head_roll 0。运行时直接把这 4 个数放进观测，不在输出上叠加（`O/duck-control/src/obs.rs:36-47`）。
- **body_pose**：`[x, y, z, roll, pitch, yaw]` 相对名义站姿的偏移（m、rad；xy 相对出生点，z 相对名义高度 0.095 m，角度相对直立，ZYX 欧拉），`RL/tasks/mdp.py:5523-5537`。walk 里**不跟踪**（`body_pose_tracking` 权重 0，contract `rewards`），只为观测形状对齐而采样（±0.005 m、±0.05 rad）。运行时 x、y、yaw 恒 0，z / roll / pitch 可设但"slice 2 不可命令"（`O/duck-control/src/obs.rs:21-47,64-90`）。**中性值 = 全 0。**
- 结论：`CommandMsg` 新增 `head_cmd`（4，默认 0）和 `body_cmd`（6，默认 0）。kick 期间两者强制 0（训练是零填充）。

### 0.4 IMU 两项：训练定义、部署公式、`imu_mount_quat`
- **训练**：机身（trunk_base）系的量，没有安装四元数。gravity = `projected_gravity_b`（直立 (0,0,−1)），gyro = `root_link_ang_vel_b`，两者再乘同一个每环境固定的随机误差 q_mis（≤ 6°）（`RL/tasks/mdp.py:3760-3803`）。和 XL330 那套（`quat_apply(mount, ·)`、直立 gravity = (1,0,0)）**不同**。
- **部署（官方 0.15.1，供货商的 `imu.rs` 只多一个常量名）**：`O/duck-control/src/imu.rs:107-156`。`gyro_trunk = rotate(mount, gyro_sensor)`；`q_trunk = q_sensor ⊗ conj(mount)`；`gravity = normalise(rotate_inverse(q_trunk, (0,0,−1)))`；然后对 gyro、gravity 各做逐分量的 3 点中值（去尖峰）。mount 的定义是"sensor→trunk"（`imu.rs:83-90`）。供货商用 `SflpDecoder::new(calibration.imu_mount_quat)`（`V/firmware/duck-control/src/feetech.rs:1199`）。
- **`imu_mount_quat` [0.037577263, 0.701353391, −0.035866967, 0.710918372]**：是**真机标定值**，不是训练参数。出处 contract `hardware_calibration.data`（`imu_mount_verified: true`，`source: radxa@192.168.6.151:/etc/robot/feetech-ft5/hd1910-calibration.toml`，"只保存到训练台；不写入实机"）；训练观测根本不用安装四元数，只用 ≤ 6° 的随机误差模拟标定误差。
- **ObsBuilder 用哪个公式**：部署公式（传感器四元数 + gyro → 机身系），仿真后端按同一个 mount 合成传感器读数（`q_sensor = q_trunk ⊗ mount`、`gyro_sensor = R(mount)ᵀ ω_trunk`），名义误差 0 时和训练的定义逐项相等。mount 取标定值，这样录下来的 `imu_quat` 和真机的传感器读数是同一个坐标系。3 点中值滤波是部署端独有的（训练没有），默认不加，记为差异。

### 0.5 kick 的一次动作窗口
- **时长 0.5 s = 25 个策略步**：`V/firmware/policies/kick_left/deployment-profile.toml:11-19`（`duration = 0.5, command = [0,0,0], unwind_s = 0.0, chain = false`）；`manifest.json` `duration_s 0.5`；`V/training-console/training/deployment.py:32`；供货商运行时只接受 0.5 s（`V/firmware/duck-control/src/deployment.rs:324-333`）。到期判断在每步开头、计时在推理之后减 dt（`O/robotd/src/control.rs:441-473,637-640`），0.5 / 0.02 正好 25 步。训练回合 5 s 不是触发窗口（README.en.md:24）。
- **触发前**：运行时**不要求**站稳、零速或等待（只要求策略已启用、已 HOME、没有别的一次动作在跑，`O/robotd/src/control.rs:357-382`）。训练从加噪的 HOME 站姿开始（关节 ±0.05 rad，z 0.11–0.12，倾角 ±5°），球已经在脚前。
- **窗口内**：13 个命令槽全 0（`O/robotd/src/control.rs:483-503` "Head and body are zeroed whatever the phase"），供货商另外调用 `with_body_padding()`。**动作历史不清零**：第一帧 kick 观测里的 `actions` 是 walk 最后一次的原始输出（`control.rs:211-214`；`V/firmware/robotd/src/unfiltered_skill_tests.rs:139-146`）。kick 不做目标滤波（passthrough）。窗口内摔倒反射关闭。
- **窗口结束**：同一步直接回到正常选择（|twist| ≤ 0.05 且有 stand 网络则 stand，否则 walk；供货商只有一个联合 walk），用当前用户命令；不复位、不插值，kick 的最后动作进入 walk 的观测，walk 的低通从 kick 的最后目标开始。
- **球**：训练时在根节点 yaw 系 (0.09, **+0.042**) ± 0.015 m（每轴均匀），z = 半径 0.035，质量 0.015 kg，摩擦 (0.5, 0.005, 0.0001)（`RL/tasks/mdp.py:5913-5961`；`RL/tasks/microduck_ball_kick_env_cfg.py:454`；`RL/robot/microduck/ball.xml`）。目标球速 1.0 m/s，方向 = 复位时的机身朝向。

### 0.6 执行器：官方 / 供货商实现 vs 我们的 `duckrt/actuation.py`
| 项 | `duckrt/actuation.py`（XL330，移植自 bam@0007411 `bam/mjlab.py`） | HD1910 训练（bam@62bd8ce + `RL/actuator/friction_dr_bam.py` + `V/training-console/training/hd1910_actuator.py`） |
|---|---|---|
| 控制律 | XL330：duty = clip(Δq·kp·2.8774e-3, ±1)；电流限 1.75 A 截断力矩 | STS3215：先把目标限速平滑 `q_s = clamp(q*, q_s ± v_max·dt)`（v_max 100 rad/s），duty = clip((q_s − q_enc)·kp·0.166·1.3217, ±0.97)；**没有电流限**（`BAM/feetech/actuator.py:71-94`） |
| 位置反馈 | 电机关节 | **编码器 = 电机 + 被动齿隙**（BacklashEncoderBamActuator.get_command） |
| 电机力矩 | kt·V/R − kt²·q̇/R（q̇ 电机侧） | 同（`BAM/actuator.py:271-292`），q̇ 电机侧 |
| 摩擦实现 | 在力矩里减去 BAM Algorithm-1 截断的摩擦（`τ_stop = I/dt·q̇ + τ_m − τ_ext`） | **写进 MuJoCo 的 `dof_frictionloss`（库仑 + Stribeck + 载荷项）和 `dof_damping`（粘滞），由约束求解器截断**；摩擦约束加硬：`solref_friction (−5e4, −2e2)`、`solimp_friction (0.99, 0.9999, 0.001, 0.5, 2.0)`（`BAM/mjlab.py:145-152,418-447,580-595`） |
| 摩擦预算的载荷输入 | 电机侧用本步算出的 τ_m；外部 τ_ext = −qfrc_bias | 电机侧用**上一次求解的 `qfrc_actuator`**；外部 = −qfrc_bias + qfrc_constraint − (本关节摩擦约束力)（`BAM/mjlab.py:556-569`） |
| 摩擦 DR | 无 | 预算 × friction_scale（名义 1.0，训练 U(0.9, 1.1)） |
| 复位 | 清延迟线、清上一步力矩，再用 hold / zeros 目标跑一次 | 清上一步力矩；下一次 compute 时 `q_s := 当前编码器读数`（goal reset） |
| 延迟线 | mjlab DelayBuffer，每物理步 U{3..6} | 同（3–6） |
| 掉压 | vin − gain·Σ|τ_m(上一步)|，下限 vin_min | 同；vin U(7.4, 8.0)、vin_min 7.0 |
| forcerange | ±8.0·kt/R | ±max(vin_range)·kt/R = ±8.0·0.62376/4.91019 = ±1.016 N·m |
| 电机参数 | `bam/params/xl330/m6.json` | `hd1910_m6.json`：kt 0.6238、R 4.910、armature 1.782e-3、m6 摩擦参数；`q_offset`、`command_delay` 两个字段只被 BAM 的拟合 / 测试台代码用，mjlab 路径不读 |
| 被动齿隙关节 | — | 14 个，±1°，damping 0.01、armature 0.001、frictionloss 0（contract `entity_compiled.joints`） |

→ 不能复用 XL330 的移植，新写 `duckrt/actuation_hd1910.py`，按 bam@62bd8ce 的 mjlab 路径 + STS3215 控制律 + 齿隙编码器 + goal reset 逐行移植。

### 0.7 模型对比（HOME 姿态、脚底贴地，纯运动学；策略站立 / 行走时的实测在 1.5）
| 项 | XL330（AI-FanGe，`mjlab_microduck` allcollisions + walk 限位） | HD1910（`RL` allcollisions_backlash + contract 质量） |
|---|---|---|
| 总质量 | 0.768 kg（含躯干后方 60.8 g 的 `pizero_open_payload`） | 0.820 kg（无 payload 刚体） |
| 躯干 / 头（jaw_soft） | 199.2 g / 158.8 g | 214.0 g / 201.8 g |
| 大腿 / 小腿（每侧） | 48.2 / 21.6 g | 58.2 / 26.6 g |
| 整机质心（HOME，机身系） | x −4.7 mm，z 0.133 m | x +0.4 mm，z 0.138 m |
| 连杆长度（body pos） | — | 与 XL330 逐项相同（同一 Onshape 骨架） |
| 关节数 | 14 | 14 + 14 个被动齿隙 |
| hip_yaw 限位 | 左 [−0.175, 0.524]、右 [−0.524, 0.175]（walk 版） | 左 [−0.436, 0.524]、右 [−0.524, 0.436] |
| neck_pitch / head_pitch | [0.10, 0.60] / [0.10, 0.60] | [−1.571, 1.047] / [−1.571, 1.571] |
| head_yaw / head_roll | ±0.349 / ±0.25 | ±2.967 / ±0.436 |
| 其余腿关节 | 同 | 同 |
| HOME 躯干高度 | 0.117 m | 0.117 m |
| 相机离地 / 前伸 / 俯角（HOME，训练 XML 的 site） | 0.245 m / 0.064 m / 0° | 0.245 m / 0.064 m / 0°（用 kinematics 版 site 时前伸少约 3.7 mm） |
| IMU site | `(0.7071, 0, 0.7071, 0)`（BNO080） | 单位四元数（训练不用；真机用标定的 mount） |

### 0.8 MuJoCo 相机字段
仓库锁的是 mujoco **3.16.0**（`data_collect_sim/pyproject.toml`）。`MjsCamera` 有 `focal_pixel`、`principal_pixel`、`resolution`、`sensor_size`（以及 `focal_length`、`principal_length`、`intrinsic`），**必须同时给非零的 `sensor_size`**，否则编译报错 "focal/principal require sensorsize"。用分割渲染实测了约定：在 resolution = 渲染尺寸 W×H 时，`principal_pixel = ((W−1)/2 − cx, (H−1)/2 − cy)`（cx、cy 是 OpenCV 约定的主点），三组偏移的标记质心误差都在像素量化以内。→ 直接用不对称内参渲染，不需要"大视锥再裁剪"。

### 0.9 相机旋转方向：两个证据一致，不需要停
- 证据 1（外参）：相机 +x（原图向右）→ 机身 −Z，+y（原图向下）→ 机身 +Y。顺时针转 90° 后原图的右边变成下边：新图向下 = 机身 −Z ✔，新图向右 = 原图 −y = 机身 −Y（鸭子右侧）✔。和题目给的 `u' = H−1−v, v' = u` 一致。
- 证据 2（供货商软件）：网页端默认按 `rotate = 90`（"degrees clockwise the camera is mounted from upright"）给 `<video>` 加 CSS `rotate(90deg)`（屏幕上顺时针）（`V/firmware/mediad/webclient/index.html:144-163,1608-1615`；`V/firmware/mediad/src/main.rs:109-114,229`）；`pipeline.rs:127` "A quarter turn clockwise: what this robot's mount needs"（`videoflip 90r`）；`/frame` 的 PNG 转正测试按顺时针映射（`V/firmware/mediad/src/web.rs:144,210-211`）；文档给的 ffmpeg 示例是 `transpose=1`（顺时针，`V/firmware/docs/project/npu-bringup.md:149-153`）。例外都不矛盾：供货商中控的手动旋转下拉框默认 0°（`V/firmware/console/static/index.html:58`）；`turn270` 只给"反着装的头"用；`media-bringup.md:472` 的 180° 是老原型。
- 另：`V/firmware/mediad/src/camera.rs:94-97` 说内参对应的是未旋转的帧，转正后 fx/fy、cx/cy 要互换——和我们的 `raw → upright` 做法一致。

### 0.10 对实现的决定（小结）
1. 机器人模型：`RL/robot/microduck/robot_allcollisions_backlash.xml`（walk 的模型）+ 舵机壳命名 + FULL_COLLISION + contract 的刚体质量 / 惯量。kick_left 是在 groundcontact 模型上训的，碰撞几何更少；仿真里一个场景只能有一个模型，取 walk 的（真机所有部件都会碰），kick 的差异记在报告里。头部相机 site 用 kinematics 版 `(0.01175, 0, -0.0735)`。
2. 执行器：新写 `duckrt/actuation_hd1910.py`（0.6）；随机量取训练区间中点：vin 7.7 V、掉压增益 0.1、friction_scale 1.0、armature 不缩放；延迟保留训练分布（每物理步 U{3..6}）。
3. IMU：官方 SFLP 解码约定 + 标定 mount（0.4）；不加 3 点中值。
4. 观测延迟：joint_vel 固定 1 个策略步（训练里不是 DR，是固定的），IMU 名义 0。
5. 求解器：按策略切换（walk 30 / 50，kick 10 / 20），`ccd_iterations` 50。
6. 动作映射：加一个开关 `target_filter: deploy | training`。**默认 deploy**（walk 头 α 0.5、腿 α 0.7，和真机一致，因为 VLA 数据的相机运动要和真机相同）；training（无滤波）作对照。1.5 两种都测，差别写进报告——这一条需要你确认取哪个作为数据采集的默认。
7. 倾倒保护：XL330 那套的"倾角 > 60° 跳过策略"会挡住 walk 的起身行为，hd1910 关掉；官方运行时的跌倒限力（limp）训练里没有建模（`RL/tasks/microduck_velstand_env_cfg.py` "NOT modelled on purpose: the daemon limp"），仿真也不做。
8. kick：窗口 0.5 s、命令全 0、动作历史不清零、结束后直接回到 walk；STAND 就是 walk 零命令，用同一个策略实例（不在 walk / stand 之间清历史）。
9. 本步没有需要停下来问的情况：head / body 含义、相机旋转、kick 窗口、IMU 公式都有明确结论。唯一缺的是 `configs/calib/` 的两份 JSON（第 2 步需要）。

---

## 第 1 步：接入供货商鸭子（2026-11-27）

### 1.1 做了什么
- **配置拆分**：`configs/sim.yaml` 只留与机器人无关的运行时设置（上层频率、看门狗、摔倒判定等）和 `default_robot: xl330`；`configs/robots/xl330.yaml`（原样搬过去的 robot / physics / actuator / observation / 角色 / 头部接管）和 `configs/robots/hd1910.yaml`。`duckrt.config.load_sim_cfg()` 把机器人配置深度合并到 sim.yaml 上；脚本统一加 `--robot`（`set_robot()` 写环境变量 `DUCKRT_ROBOT`，所以 `accept.py` 的子进程也继承）。合并后的 XL330 配置和拆分前的 sim.yaml **逐项相等**（`tests/test_hd1910.py::test_xl330_default_unchanged` 只查关键项；拆分时用 `git show HEAD:…/sim.yaml` 全量比较过）。新增可选键全部在 XL330 配置里缺省，XL330 走原来的代码路径。
- **模型**（`duckrt/scene/builder.py`）：`robot_allcollisions_backlash.xml` + 舵机壳命名 + mjlab `CollisionCfg` 语义的碰撞设置（`apply_collision_cfg`）+ contract 的刚体质量 / 质心 / 主惯量（`apply_body_inertials`）。`scripts/check_hd1910_model.py`：15 个刚体、29 个关节（含 14 个齿隙）、140 个几何（逐个比 contype / conaffinity / condim / 摩擦 / solref / solimp）与 walk contract 的 `model.entity_compiled` **全部一致**，总质量 0.8200 kg；kick_left contract 的刚体差 < 1e-7。
- **执行器**：`duckrt/actuation_hd1910.py`（见 §0.6 的移植要点）；`make_actuator()` 按 `actuator.type` 选 XL330 或 HD1910。随机量取训练区间中点：vin 7.7 V、掉压增益 0.1、friction_scale 1.0；延迟保留训练分布（每物理步 U{3..6}）。
- **IMU**：`duckrt/imu.py` 两种约定（XL330 `bno080_af`，HD1910 `sflp_pollen` + 标定 mount）；后端用它合成传感器读数，ObsBuilder 用它解码，switcher 用它算倾角。XL330 的算式逐字搬进 `Bno080AF`，结果按位不变。
- **编码器**：后端 `joint_pos / joint_vel / head_q` 在有齿隙关节时读"电机 + 齿隙"。
- **观测 / 命令**：ObsBuilder 加 `head_command(4)`、`body_command(6)`；`CommandMsg` 加 `head_cmd`、`body_cmd`（None = 中性 0）、`kick_foot`。joint_vel 观测延迟固定 1 个策略步（`observation.delay_steps.joint_vel: 1`，训练值）。
- **policy card**：`scripts/make_policy_cards_hd1910.py` 从 contract / `deployment-execution.json` / `deployment-profile.toml` / ONNX 生成 `configs/policies/hd1910_walk.yaml`、`hd1910_kick_left.yaml`，每项注明 JSON 键路径，并检查 ONNX 61→14、关节顺序、home、观测函数名。**kick_right 没有权重，不生成 card**（§0.1-A3）。
- **切换器**（`duckrt/switcher.py`，新行为都由 hd1910 配置打开）：
  - 角色 `walk_flat = stand = hd1910_walk`（同一个策略实例，walk ↔ stand 不算换策略）；`kick = kick_left = hd1910_kick_left`；`CommandMsg.kick_foot` 选 `kick_<foot>`，没有对应策略就记警告、忽略（kick_right 留了位）。
  - `action_history: shared`：换策略时把上一步原始动作带过去（部署端只有一个缓冲）。
  - kick：card `handoff.settle_s: 0`、`task.window_ticks: 25` → 收到 KICK 下一步就开始踢，正好 25 步，结束那一步直接回到 walk；窗口内 13 个命令槽全 0。
  - `target_filter: deploy`：按 card 的 `deploy_target_filter`（walk 头 0.5 / 腿 0.7，kick 直通）做一阶低通，状态是上一步任何策略的输出目标（同供货商 `control.rs`）。
  - `tilt_guard_up_z: null`（walk 自己会起身）。
  - 头部接管：`head_pitch_down_deg` → head_command（neck −x/2、head +x/2，上限 126° = 2 × 1.10 rad 训练范围），不直接改关节目标。符号运动学验证：俯角 = −Δneck_pitch + Δhead_pitch。
- **求解器**：`runtime.solver_from_card` → 当前策略换了就把 `model.opt.iterations / ls_iterations` 设成 card 里的训练值（walk 30 / 50，kick 10 / 20）；`ccd_iterations` 两者都是 50。
- **测试脚本**：`walk_test / stop_test / symmetry_test / ramp_test / kick_test / handoff_test / camera_check / teleop / build_scene` 都加了 `--robot`，hd1910 的输出写到 `outputs/hd1910/<test>/`（XL330 路径不变）。kick_test 对"窗口式"kick（card 有 `window_ticks`）不再推导时长，交回 walk 后继续跟踪球 1.5 s（`tests.yaml kick_test.windowed_follow_s`）；ramp_test 的力矩上限在没有电流限时用 forcerange。
- `scripts/hd1910_skills.py` 汇总各测试结果并测相机位姿、头部命令两端、滤波对照 → `outputs/hd1910/SKILLS_REPORT.md`。

### 1.2 发现了什么
- **供货商 walk 在仿真里站得住、走得动、停得下**：20 seed × 60 s 随机命令 0 次摔倒；零命令站定（10 s 位移 0.3 mm）；走 → 零命令中位 0.52 s 站稳。kick_left 窗口中心 14/14 踢出（1.36 m/s），走后直接踢 20/20；走 → 停 → 踢 → 停 → 走 20 个循环 0 摔。3° / 5° 坡在航向保持下上下 10/10。数字全在 `outputs/hd1910/SKILLS_REPORT.md`。
- **持续的右偏航**：直走 vx 0.2 时 ωz ≈ −0.14 rad/s（5 seed 都在 −0.13～−0.17），速度越大越明显（vx 0.25：−0.27），后退和侧移也向右转；原地右转 −0.6 → −0.50，左转 +0.6 → +0.28。不是滤波（deploy / training 两种都是 −0.140），不是 kick 模型的碰撞几何，也不是那个被禁用的右脚壳（只有两只脚底在碰地）。
- **parity（1.6）显示官方训练环境里也有右偏，但只有一半**：同一 ONNX、DR 全关、平地：vx 0.2 mjlab −0.045 / 我们 −0.117；vx 0.3 −0.185 / −0.385；原地 −0.6 mjlab −0.29 / 我们 −0.67；原地 +0.6 两边都是 +0.33。
- **死区**：vx 0.1 不迈步（实际 0.000）；原地 |ωz| ≤ 0.375 不转（训练的原地转范围是 |ωz| ∈ [0.4, 1.0]）。下一阶段 Oracle 的速度命令要避开这两个区。
- **相机**：站立时离地 0.225 m、俯角 17°（策略站着时低头：neck_pitch 实测比 HOME 低 0.22 rad）；走起来 0.242 m、俯角 4–6°、横滚 std 约 5°。站 / 走之间俯角差约 12°。
- **头部命令可用**：头部命令是 walk 的主要训练目标，站着给 head_pitch +1.10 rad 实际到 +1.08，俯角 68°；接管下压 90° 实际 73°，126° 实际 78°（机身随之下蹲，相机离地降到 0.13 m）；边走边低头 20° / 40° 能跟住（俯角 22.5° / 40.4°，不摔）。
- **训练里的一个不对称伪影**：mjlab `CollisionCfg(disable_other_geoms=True)` 在 mujoco 3.10 下把 `spec.geom("")` 解析成最后一个未命名几何，于是**右脚壳（不是脚底）在训练里不碰撞**、左脚壳碰撞（contract `entity_compiled.geoms[139]`）。mujoco 3.16 的 `spec.geom("")` 返回第一个几何，所以要显式禁用才能复现：`hd1910.yaml collision_cfg.extra_disabled_geoms`。
- mjlab 复位时把 0 rad 目标写进延迟线（XL330 那次已发现）；加上 HD1910 的 goal reset，复位后前 3–6 个物理步所有关节被命令到 0。默认配置仍用 `reset_target: hold`（物理上合理），parity 用 `zeros`。

### 1.3 parity（`scripts/check_parity_hd1910.py`，报告 `outputs/hd1910/parity/report.md`）
官方训练环境 = `third_party/microduck_rl`@8d0db74 的 `Mjlab-VelStand-Rough-Backlash-MicroDuck`（play cfg）+ 供货商 `hd1910_actuator.py` + bam@62bd8ce，在 `mjlab_microduck/.venv` 里跑（mjlab 1.3.0、mujoco-warp、CPU；用 PYTHONPATH 把 `third_party/` 的三个包放在前面，不改任何文件）。改成可比：平地、去掉所有 DR 事件和课程、只留 time_out、IMU 误差 0 / 延迟 0、lag 固定 4、vin 7.7、掉压 0.1、contract 质量、同样禁用右脚壳。
| 工况 | 观测重放最大误差 | 闭环关节误差（第 1 / 10 / 50 步） | ωz mjlab / 我们 |
|---|---|---|---|
| 悬空（无重力、无接触） | 1.2e-7 | 3.1e-7 / 1.8e-7 / 8.9e-6 rad | +0.007 / +0.007 |
| vx 0.2 | 3.6e-7 | 3.4e-7 / 7.2e-2 / 1.3e-1 | −0.045 / −0.117 |
| 零命令 | 1.2e-7 | 3.4e-7 / 1.2e-2 / 5.5e-3 | −0.001 / −0.001 |
| 原地 ±0.6 | ≤ 7.2e-7 | 第 10 步起 2–3e-2 | +0.328 / +0.325；−0.293 / −0.673 |
- **观测构造 PASS**（< 1e-6）：SFLP 约定、编码器（电机 + 齿隙）、joint_vel 延迟 1、head / body 命令槽都对。
- **执行器 + 关节动力学 PASS**：悬空 50 步关节误差 < 1e-5 rad（STS3215 控制律、goal reset、齿隙编码器、`dof_frictionloss` 约束摩擦、加硬的摩擦 solref 都对上）。
- **接触后发散**，从第一次落脚开始；和 XL330 那次一样是 mjwarp 与 MuJoCo C 的 mesh–plane 接触生成不同（不是参数）。统计上前进速度、停住、左转一致；**右转和前进时的右偏在我们这边约大一倍**。没有为此改几何或物理参数。
- 1.5 的行为测试覆盖：站、走、停、转、坡、踢、交接在我们这套物理下的表现。不能覆盖：接触模型导致的偏差（偏航率约 2 倍）、训练 DR 分布下的鲁棒性（全部取名义值）、真机的低通 / 电压补偿 / limp。

### 1.4 调了哪些参数、为什么
- 没有调任何策略或物理参数去凑结果。所有值来自 contract / 训练源码 / 部署配置，见 `configs/robots/hd1910.yaml` 的注释。取舍：
  - 一个场景只能一个机器人模型：用 walk 的 allcollisions（kick 是在 groundcontact 上训的；只碰撞几何不同，kick 测试结果见报告）。
  - `target_filter: deploy` 作默认（和供货商真机一致）；训练映射作对照（10 seed：两者都不摔，偏航相同，training 停得快一些：中位 0.50 vs 0.74 s）。**这条需要你确认数据采集用哪个。**
  - 相机 site 用供货商运行时 kinematics 版（比训练 XML 前 3.75 mm）。
- walk_test 回写了 `hd1910_walk.yaml` 的 `validated_on` 和 `handoff.settle_s: 1.1`（实测最长站稳时间，供参考；hd1910 的 switcher 不用它）。

---

## 第 2 步：相机对齐与共享预处理（2026-11-27）

### 2.1 做了什么
- **标定文件不在仓库里**：`configs/calib/` 下的两份 JSON 到写这一节时都没有（全盘也搜不到）。`configs/camera_real.yaml` 先按题目 B 节的数值**手工转录**（文件头和 `source.status: transcribed_from_task_text` 都写明了）；`scripts/make_camera_real.py` 在 JSON 放进 `configs/calib/` 后重新生成它（读内参、照录外参并标"未用于仿真"、记 sha256，保留预处理设置）。JSON 的键名未知，脚本接受几种常见写法，找不到就报错，不猜。代码里没有写死任何相机数值，全部从这个 yaml 读。
- **`duckrt/preprocess.py`**（`Preprocess` 类 + 模块级 `raw_to_model(img)` / `upright_to_model(img)`）：四个坐标系 raw / undist / upright / model；各坐标系的 K（`K_raw`、`K_undist`、`K_upright`、`K_upright_at(width)`、`K_model`，以及 `model_K_from_upright()` 给扰动后的仿真相机用）；点变换 `<a>_to_<b>_px` 双向（model↔upright↔undist↔raw，undist↔raw 用 OpenCV 模型，去畸变是 OpenCV 的不动点迭代 + 牛顿精化——opencv 5.1 去掉了 `undistortPointsIter`）；patch 工具；有效区域掩码。
  - `raw_to_model(img)`：一张预计算映射表一次 remap 完成去畸变 + 旋转 + 截取（到 720×720），然后 `INTER_AREA` 缩到 224。**和题目的"一次 remap 完成"差一步**：cv2.remap 没有面积插值，缩放没法并进映射表；最后一步和 `upright_to_model()` 是同一个调用，所以仿真和真机的 model 图像走同一段缩放代码。
- **单元测试**（`tests/test_preprocess.py`，8 个全过）：K_model 和参考值一致；model↔upright、upright↔undist、undist↔raw、model↔raw 往返误差都 < 0.01 px；加畸变和 `cv2.projectPoints` 差 < 1e-6 px；patch 正反变换；合成棋盘（在 upright 坐标里解析定义、按标定畸变生成 raw 帧）经 `raw_to_model()` 后用 cornerSubPix 找角点，和逐点变换的预测位置中位差 < 0.1 px、最大 < 0.35 px；360×640 渲染和全分辨率得到同样的 model 图像。
- **仿真相机**（`duckrt/camera.py`，`configs/robots/hd1910.yaml camera.head_camera`）：`intrinsics_from: configs/camera_real.yaml` 时直接渲染 **upright** 针孔图像（无畸变），默认 360×640，K = `K_upright` 按 0.5 缩放；用 MjSpec 的 `resolution / sensor_size / focal_pixel / principal_pixel`（§0.8），主点不在中心照样渲染。安装位姿名义值 = 供货商 kinematics 的 head_camera site，加 `pos_offset_m`、`pitch_down_deg`、`roll_deg`、`yaw_deg`（都标"待真机实测"）。`HeadCamera.set_perturbation()`：俯仰 / 横滚 / 偏航 / 高度（沿 site +z）/ 焦距比例 / 主点偏移（全分辨率像素），运行时直接改编译后模型的 `cam_pos / cam_quat / cam_intrinsic`，不用重新编译。`FrameMsg.meta` 带 `K`（渲染分辨率）、`K_model`、`perturbation`、`image_frame: upright`。XL330 仍走原来的 fovy 相机，代码路径不变。
- **camera_check**（`scripts/camera_check.py --robot hd1910` → `duckrt/camcheck_real.py`，参数 `tests.yaml camera_check_real`，报告 `outputs/hd1910/camera_check/report.md`）四项都跑了。
- **真机工具**：`scripts/real_ground_check.py`（一张 raw 帧 + 标记 + 关节读数 + IMU → 正运动学 + `preprocess` → 误差表 + 让误差最小的俯仰 / 横滚 / 高度修正，高斯-牛顿；`--self-test` 用仿真合成一张 raw 帧验证工具本身：误差 ≤ 0.4 cm，修正量 +0.03° / 0.00° / −0.02 cm）。`data_collect_sim/docs/real_camera_check.md` 是给做实验的人的一页纸（workspace 根目录的 `docs/` 是上游教程且被 gitignore，所以放在 data_collect_sim 下）。
- 依赖：`opencv-python-headless==5.1.0.95`、`pyarrow==26.0.1`（uv 锁定）。

### 2.2 发现了什么
- **K 和视场**：`K_model` = (216.32, 215.47, 85.36, 19.03)，和题目参考值一致。畸变在未畸变半径 1.546 / 畸变半径 **1.0696** 处停止单调（题目说约 1.07 ✔）。**model 有效区域覆盖率 100 %**：桶形畸变下 undist 帧（同一个 K）整体落在 raw 画面内，不可逆的 raw 两角在 undist 帧之外。视场（upright，度）：raw 帧边缘 左 22.2 / 右 34.6 / 上 46.9 / 下 49.1（和题目一致）；undist 帧 左 21.6 / 右 32.5 / 上 41.9 / 下 43.5（同 K 去畸变会丢掉 raw 边上约 5° 的内容）；model 图像 左 21.6 / 右 32.6 / 上 5.2（光轴上方）/ 下 43.5。
- **全链路投影 PASS**：站立、行走、低头 30° 三种姿态，1 m 内最大地面误差 0.15 / 0.03 / 0.04 cm；1–1.5 m 0.35 cm。
- **站立时 model 图像只看得到约 1.06 m 以内的地面**：策略站着时相机俯角 17°，默认 r0 = 560 让上沿只在光轴上方 5°，于是上沿视线在水平线下 12°，离地 0.225 m → 最远 1.06 m。结果：**站立时 2 m / 3 m 的旗垫完全不在画面里**，1 m 的只有 2/4 角；走起来（俯角 6.5°）1 / 2 / 3 m 都完整。0.5 m 的旗垫任何姿态都不完整：左侧视场只有 21.6°，0.5 m 处左边只能看到 0.2 m 宽。→ r0 要按真机站立俯角重新定（或者站立时用头部命令抬头，walk 能跟踪头部命令），这条留给你决定。
- **kick 窗口的球**（根节点前 0.09 m、左 0.042 m）：正常站立 / 行走 / 低头 20° 都看不到；接管低头 40° 刚进画面边缘（76 px，在左下角），60° 时完整（5402 px）；`head_cmd = [−0.55, +0.55, 0, 0]`（俯角 51.5°）能看到球且画面里没有自己的脚。
- **自身入画**：正常姿态 0 %；head_pitch 用到 +1.10 rad（俯角 67°）时脚占 7.9 %（画面下沿）；头部命令两端都用满（俯角 78°）时 57 % 是自己的腿和脚。
- **步态抖动**（vx 0.15 / 0.2 / 0.3）：俯仰 std 1.7–2.1°（峰峰 8–9°），**横滚 std 4.6–5.3°（峰峰 14–16°）**，主频 1.7–1.75 Hz（步频），高度 std 3 mm。横滚比 XL330 那套大一倍左右，训练增强的旋转范围要按这个定。
- 全链路误差主要来自渲染的像素量化，不是投影公式：在 360×640 原分辨率下，小圆片的分割质心和投影中心差 0.15–0.4 px，4 倍分辨率渲染后误差降到上表的量级。

### 2.3 调了哪些参数、为什么
- 没调。r0 保持默认 560（上面的发现建议重定，等真机实测）；渲染分辨率 360×640（配置项）；`sensor_pixel_pitch_m` 只影响 MuJoCo 的长度单位换算，不影响图像。

---

## 第 3 步：技能表（2026-11-27）
- `configs/skills.yaml`：id 0–7（go_to、turn_left、turn_right、stand、approach_kick_left、approach_kick_right、celebrate、reserved），顺序冻结、只能追加；每项写了运行时 Mode（kick 两项是 `WALK_FLAT` → `then_mode: KICK`）、策略角色、是否需要目标点和参数。目标点约定：model 图像（224×224）上目标的**触地点**。
- `duckrt/skills.py`：`load_skills()` = 结构校验（id 连续、冻结前缀 `FROZEN` 写在代码里、名字唯一、Mode 合法、需要目标点的有说明、kick 技能的踢球脚和角色一致）+ 机器人校验（默认按表里的 `robot: hd1910`：角色在 `runtime.policies` 里，缺的标 `available: false`；速度参数在 walk card 的命令范围内，原地转 |ωz| 不低于训练下限 0.4）。`tests/test_skills.py` 4 个全过。
- 参数的取法：原地转 ±0.6 rad/s（训练原地转范围 [0.4, 1.0]；1.5 测得 ≤ 0.375 不转）；go_to 的 vx 包络 [0.15, 0.3]（0.1 不迈步）；kick 站位取 kick card 的 `spawn.offset_xy`（左脚 (0.09, +0.042)），容差 0.015 m（训练噪声）。
- 发现：hd1910 上 `approach_kick_right` 不可用（没有 kick_right 权重，§0.1-A3）；表里保留它，执行器读 `available` 决定。
- 没调参数。

---

## 第 4 步：录制器（2026-11-27）

### 4.1 做了什么
- `duckrt/recorder.py`（`Recorder`）：挂在 `SimRuntime.on_tick` 上（链上原来的回调），运行时主循环没改。`start(source, episode_id, scene)` / `annotate(skill_id, subinstr_text, subinstr_id)` / `stop(success, failure_reason)` / `discard()`。参数在 `configs/recorder.yaml`：表格 10 Hz（= 上层频率）、图像 5 Hz（开始录制时把运行时相机时钟设成 5 Hz）、JPEG 质量 90。
- **时间对齐**：`on_tick` 在本 tick 物理步之后调用，但 `state` 和帧都取自 tick 开始；所以特权状态在每个 tick 结束时快照、给下一行用，同一行的机器人侧、特权、相机全是同一时刻（行时间 = `state.t` = 帧曝光时刻）。有帧的行，相机外参取该帧自己的外参。
- **每行**（`ROW_SCHEMA`，31 列）：索引（episode_id、step、t、image_file、image_t）；机器人侧（imu_quat、gyro、IMU 算的 pitch / roll、14 个关节位置 / 速度（编码器）、头部 4 关节）；命令（cmd_mode、(vx, vy, wz)、head_cmd、body_cmd、cmd_seq、skill_id、subinstr_text / id）；运行时（切换器阶段 `MODE[:kick phase]`、fall_flag、events：kick_start / kick_end / fall）；相机（T_world_cam、T_robot_cam，4×4 展平）；特权（躯干位置 / 姿态 / 偏航 / 线速度、球位置 / 速度）。**不存 model 图像**。
- **meta.json**：布局完整 dict、场景 seed、随机化参数、各模块的 id / 类型 / 位姿 / 尺寸参数 / 颜色 / site / 足迹；相机（upright 渲染 K、model K、截取参数、扰动、camera_real.yaml 的 sha256）；机器人配置名、各角色的 card 名和 ONNX sha256；来源、成功、失败原因、时长；仓库提交号（含 dirty 标志）、`schema_version`；`labels_planned`（下一阶段写进 `labels.parquet` 的列：target_uv、target_valid、skill_gt）。
- **格式**：`<root>/<episode_id>/{meta.json, steps.parquet, frames/*.jpg}`，失败的在 `<root>/failed/<episode_id>/`，根目录 `index.parquet`（每条 episode 一行，含 status / 路径）。先写进 `<root>/_incoming/`，结束时整体移动，中途崩溃不会留下半条 episode。没有换别的格式。
- `duckrt/dataset.py`：`Dataset(root).index() / episode_ids() / episode(id)`；`Episode.column(name)`（数值 → float 数组，定长列表 → (n, k) 数组）、`row(i)`、`image_rows()`、`upright_image(i)`、`model_image(i)`（用**当前** camera_real.yaml 的截取现算）、`K_model()`、`T_world_cam(i)`。
- `scripts/teleop.py --record [ROOT]`：Enter 开始 / 结束并保存，Backspace 丢弃，R 重置时丢弃当前这条；HUD 显示录制状态；录制期间摔倒过则存到 `failed/`。窗口大小改为按运行时相机算（hd1910 的 upright 360×640 用 1 倍，最小宽 960，`configs/teleop.yaml`）。`--smoke N --record` 可以无窗口自测录制路径（已测）。
- `scripts/record_demo.py`：flat_single_flag 上 3 条（起点 ±10 cm / ±20° 扰动），站 0.5 s → 特权位姿 P 控制走到旗（和 `Course.goto` 同一律，参数在 recorder.yaml；vx 下限 0.15、原地转 |ωz| ≥ 0.45，避开 1.5 测到的死区）→ 站 1 s。`course_video.py` 没改。
- `--debug-seg`（`debug_segmentation_types`）：每帧同时渲染分割图，存旗垫在 model 图像里的质心，供几何检查用。

### 4.2 自测（`scripts/check_dataset.py`，报告 `outputs/datasets/check/check_report.md`）：**全部通过**
| 检查 | 结果 |
|---|---|
| 录 3 条 | 3/3 成功（127 / 129 / 134 行，64–67 帧） |
| 列齐全、t 严格递增、帧与行时差、命令序号连续、meta 齐全 | 全部满足；帧与行时差 0 s（≤ 0.2 s） |
| 端到端几何：旗垫 4 个角用存下的 T_world_cam 和读取器的 K_model 投影 → 四边形面积质心，对比同一曝光的分割质心 | 55 帧（旗垫完整可见的），最大 0.38 px，平均 0.14–0.18 px（门槛 2 px） |
| 磁盘 / 速度 | 每条约 1.0 MB（帧占 0.93 MB），0.08 MB/s；单进程实时倍率：无相机 ×34.8、相机 5 Hz ×21.3、加录制 ×18.3 |
- 几何检查用投影四边形的面积质心，不用旗垫中心的投影（透视下正方形中心的投影不是面积质心，近处会差好几个像素）。
- `tests/test_recorder.py`：2 s 往返（列、10 Hz / 5 Hz、seq、注释、model 图像）。

### 4.3 调了哪些参数、为什么
- 没调。record_demo 的 vx 下限和原地转下限来自 1.5 的死区测量，不是为了让自测通过。

---

## 第 5 步：场景随机生成器（2026-11-27）

### 5.1 做了什么
- `duckrt/scene/randomize.py` + `configs/randomize.yaml`：`generate(seed, template=None) -> Scene`。`Scene.layout` 和手写布局同一 schema（`name / grid_m / arena / robot_start / modules[{id, module, pos, yaw_deg, params}]`），另带 `appearance`（给 `build_world`）、`camera_perturbation`（给 `HeadCamera.set_perturbation`）、`stages`（每个子任务的技能、目标模块、子指令）、`reachability`（栅格 + 路径）、`samples`（所有采样值和重采原因）；`Scene.meta()` 可以整个写进 episode 的 meta。每个 seed 三条独立随机流（布局 / 外观 / 相机和子指令），**同一 seed 两次生成逐字节相同**（200/200）。
- `builder.py` 只加了两个可选入口，默认行为不变：`build_world(..., appearance=None)`（光照方向 / 强度、头灯、天空颜色）；布局可带 `arena_params`（场地尺寸、地面两色、棋盘格、墙色、贴图）。`SimRuntime` / `SimBackend` 透传 `appearance`。
- **模板**：`single_flag`、`two_flags`（两面不同颜色依次到达）、`flag_then_kick`（旗 → 球进门）、`course`（1–2 面旗 + 禁区 + 1–2 个障碍 + 球门和球，50 % 概率加坡道）。干扰物：其他颜色的旗（50 %，1–2 面）、第二个球（30 %，颜色和目标球不同）。每个阶段一条子指令，取自固定词表（每类 5–6 个英文模板；有第二个球时用带颜色的说法，如 "kick the orange ball into the goal"）。
- **几何**：场地 4 种尺寸；模块位置 / 朝向、旗的颜色分配、起点位姿随机；球门贴墙、口朝场内（背面离墙 2–10 cm），球在门口前 0.45–0.9 m、横向 ±0.15 m。约束：任意两个模块之间留 0.30 m 通道（有向矩形间距），模块离墙 0.10 m（球门除外），球离墙 ≥ 0.30 m，起点离模块 ≥ 机器人半径 + 半个通道；最后再用 builder 自己的 `apply_layout`（空 MjSpec）校验，`LayoutError` 就重采。
- **可达性**：障碍、禁区、球门、坡道（规划时当作不可通行，保证有绕行路径）、旗杆（旗垫本身可走）、球、墙按机器人半径 0.12 m 膨胀后栅格化（5 cm），8 邻接 A*（不切角）从起点依次到每个目标（旗垫中心；踢球阶段是球后 0.35 m、在射门线上的预踢点）。占据栅格（按行的 0/1 字符串）、每段路径、每段目标点都存进 `reachability`，下一阶段的 Oracle 可直接用。
- **坡道**：只在 course 模板里，坡角 3–5°。依据是 1.5 的坡道测试：航向保持下 3° / 5° 上下坡都是 10/10（固定命令变体的失败来自右偏航漂移，不是爬坡能力），没超过测试通过的最大值。
- **外观**：光照方位 0–360°、仰角 45–90°、强度、头灯环境光；地面配色（4 套训练 / 2 套留出）+ 亮度抖动、棋盘格尺寸、`assets/textures/` 里的贴图（目前目录是空的，所以没有贴图；有了以后按文件序号分训练 / 留出）；墙和天空颜色；模块颜色在 HSV 里小幅抖动（色相 ±0.02、饱和度 / 明度 ±0.10），抖动后最近的调色板颜色类别必须不变（红旗还是红的，`tests/test_randomize.py` 每种颜色测 50 次）。相机扰动按题目给的初始范围（俯仰 ±5°、横滚 ±3°、偏航 ±3°、高度 ±1.5 cm、焦距 ±3 %、主点 ±10 px）。全部写进 meta。
- **留出集**（`splits`）：训练 [0, 1e6)；布局留出 [1e6, 1.1e6)；外观留出 [2e6, 2.1e6)，而且只从留出那一组地面 / 墙 / 天空配色、棋盘格尺寸和贴图里取，训练里不会出现。
- `scripts/gen_scenes.py --n 200 --seed 0 --check`：逐个生成 → 构建 hd1910 场景（带外观、相机扰动）→ 站立 2 s（NaN、穿透 ≤ 5 mm、|qvel| ≤ 50）→ 渲染俯视图和起点处的 model 图像 → 拼图；同时把每个 seed 生成两次比较。8 个进程并行。

### 5.2 结果（`outputs/gen_scenes/report.md`、`mosaic.jpg`）
- **200/200 通过**（最大穿透 1.74 mm，就是脚底正常接触；最大 |qvel| 1.8）；同一 seed 两次相同 200/200。
- 模板：flag_then_kick 56、two_flags 44、single_flag 49、course 51。重采：平均 1.61 次尝试，25 % 的场景至少重采一次（最多 10 次）；原因是放不下（101 次）和不可达（21 次），没有 builder 的 LayoutError（自己的约束比它严）。
- 耗时：生成 36–49 ms / 场景（含 A*）；**构建 + 编译 0.48 s / 场景**（p95 0.64 s，8 进程同时跑时测的），站立 2 s 仿真 0.08 s；200 个场景 8 进程墙钟 38 s。单独测：机器人网格编译 0.11 s，整个 `build_world` 0.22 s，其中 **约 0.1 s 是 `read_keyframe()` 每次都把官方 scene XML 重新编译一遍只为读 STAND 关键帧**；两个 ONNX 会话 13 ms；其余是后端初始化和 EGL 渲染器创建。
- **优化建议（没有改 builder.py）**：① `read_keyframe` 结果按文件缓存（每个场景省约 0.1 s）；② 一个进程里复用渲染器 / EGL 上下文和 ONNX 会话，只换场景；③ 机器人部分只编译一次，场景用 `MjSpec.attach` 拼接，或者预先把机器人存成 `.mjb`；④ 几千个场景时按进程分片（8 进程已经是约 5 个场景 / s）。按现在的速度生成几千个场景是几分钟的事，不是瓶颈。

### 5.3 调了哪些参数、为什么
- 没为通过检查调参数。通道 0.30 m、离墙 0.10 m、球离墙 0.30 m、机器人半径 0.12 m（= builder 的起点保留圆）、栅格 5 cm 都是第一次设的值，写在 `configs/randomize.yaml`。

---

## 第三阶段小结（2026-11-27）

**怎么跑**：见 README 的第三阶段表。顺序：`fetch_third_party.sh` → `check_hd1910_model.py` → 各测试 `--robot hd1910` → `hd1910_skills.py`；相机 `camera_check.py --robot hd1910`；数据 `check_dataset.py`；场景 `gen_scenes.py --n 200 --check`。全部单元测试 `env -u PYTHONPATH uv run --group dev pytest -q`（53 个，约 10 s）。XL330 基线：`accept.py --walk walk_flat --stand walk_flat_2600 --kick kick --quick` 的报告在每一步结束时都和 `baseline_quick/report.md` 逐行相同（只差名称 / 时间那一行）。

**供货商鸭子和 XL330 版在仿真里差在哪**
- 模型：同一骨架，HD1910 重 52 g（头重 43 g，没有躯干后的 61 g 负载），关节限位宽很多，带 14 个 ±1° 齿隙；执行器是飞特 STS3215 控制律（kp 5，无电流限），摩擦交给 MuJoCo 约束；IMU 是机身系（直立重力 (0, 0, −1)）。
- 行为：供货商 walk 能站、能走、能停（中位 0.52 s）、能自己起身；kick_left 是 0.5 s 的一次动作，不需要先站稳。XL330 的 walk_flat 停不下来、需要另一个 checkpoint 来站。供货商 walk 有明显的右偏航（vx 0.2 时 −0.14 rad/s；官方训练环境里也有，约 −0.05），vx 0.1 和原地 |ωz| ≤ 0.375 是死区；XL330 那版是左偏（+0.13）。
- 相机：HD1910 站立时策略低头约 17°（XL330 约 20°），走起来抬到 4–6°；横滚抖动 std 约 5°（XL330 约 2.5°）。真机相机（1280×720 转正后竖屏，水平视场只有约 54°）和 XL330 的占位相机（45° 竖直视场）完全不同。

**下一阶段（Oracle、标注）最可能出问题的 3 个点**
1. **底层技能不对称、有死区**：右偏航（我们的仿真比训练物理还大一倍）、小速度不迈步、原地小角速度不转。Oracle 必须是闭环航向控制，而且速度命令要绕开死区；否则"技能真值"会标出执行器执行不出来的动作。真机偏航率没量过，仿真和真机在这一点上可能差得最多。
2. **目标点经常不在画面里**：默认 r0 = 560 下，站立时只看得到约 1 m 以内的地面，2–3 m 的旗不在 model 图像里；kick 窗口的球（脚前 9 cm）在正常头姿下看不到，低头 ≥ 40° 才出现；走 / 站切换时俯角跳 12°。`target_valid` 会大量为假，标注规则（看不见时的技能 / 点怎么标）、r0 和踢球前的低头策略要先定。
3. **踢球的最后一段是盲的、精度要求高**：有效窗口 x 0.06–0.105 m、y ±3 cm，站立起步方向偏右约 9°；目标点（球触地点）在最后接近时出画面，VLA 的点 → 站位要靠之前的估计。另外没有 kick_right。

**需要真机侧提供的数据**
1. `configs/calib/microduck_intrinsics.json`、`microduck_extrinsics_provisional.json`（这次没收到，`camera_real.yaml` 是按题目转录的），然后跑 `make_camera_real.py`。
2. 按 `docs/real_camera_check.md` 拍 3 组（原始帧 + 14 个关节读数 + IMU 四元数 + 标记实测位置），用来定相机安装俯仰 / 横滚 / 高度和站立俯角（进而定 r0）。
3. walk 零命令站立 10 s、vx 0.2 / 0.3 直走各 5 s × 3 次的 IMU 记录（偏航率、相机俯仰 / 横滚抖动），原地 ±0.6 转速，vx 0.1 是否迈步。
4. kick_left：窗口中心和 ±2 cm 各踢几次的成功率和出球方向。
5. 真机实际用的运行配置：`deployment-execution.json` 的滤波 / 缩放是否生效（头 0.5、腿 0.7）、电压补偿和增益倍率（站立时的 kp 比例）、电池电压范围、IMU 安装四元数是否还是 contract 里的标定值。
6. 相机帧时间戳和 IMU / 关节读数的对齐方式（录真机数据时要用）。

**需要你决定的事**
- 数据采集默认用 `target_filter: deploy`（和真机一致）还是 `training`（和训练一致）。现在是 deploy。
- r0（站立时看远处 vs 看脚前），以及踢球前是否用头部命令低头。

---
---

# 第三阶段补充：截取位置 + 抖动覆盖 + 模糊与时间对齐 + 挑帧（2026-11-27）

依据 Mo 2026-11-27 的四个决定：相机完全交给策略（主线不发头部命令），保留步态抖动，单独处理模糊 / 卷帘 / 时间对齐，加挑帧（默认关，两路都录）。`V/` = `third_party/Microduck-kissqy/microduck-hd1910/`。

## 第 0 步：准备

### 0.1 标定文件与相机配置
- 两份 JSON 由用户粘贴，原样存为 `configs/calib/microduck_intrinsics.json`（sha256 `86e6ef34…3da4c`）和 `microduck_extrinsics_provisional.json`（`1e97b707…62de4`）。
- `scripts/make_camera_real.py` 改了两处：认 `image_width / image_height`、`reprojection_rms_px`；JSON 没有日期时从逐图文件名取（2026-11-26）；外参 JSON **整体照录**进 `extrinsics_provisional.json`（标 `used_for_simulation: false`）；输出带注释的 YAML（模板在脚本里），重新生成时保留 `model` 段（截取设置和它的来源 `crop_r0_source`）。
- **和上一轮手工转录版的差异**（转录值是 JSON 的四舍五入）：fx +0.00044、fy −0.00005、cx +0.00006、cy −0.00020 px；畸变系数差 < 4e-6；RMS 0.28 → 0.2832。model 图像 K 只在第 4 位小数变（fy 215.4693 → 215.4695）；在 model 网格上 model → raw 的像素映射最大差 0.005 px；畸变可逆极限 1.0696 → 1.0695。对上一轮所有结论没有影响。
- 外参 JSON 的量级核对（不用于仿真）：相机在临时底座原点上方 0.2463 m、前 2.2 cm、右 1.3 cm，光轴向上 0.28°。仿真 HOME 头姿、脚底贴地时相机离地 0.244 m、光轴水平（§0.7），量级一致。

### 0.2 供货商 mediad：曝光、逐行读出、时间戳
- **曝光**（`V/firmware/mediad/src/exposure.rs:1-140`，`main.rs:97-130`）：mediad 自己跑**软件自动曝光**，因为 Rockchip 的 3A 引擎只在开流时收敛一次就不动了。每 0.5 s 计一次亮度（tee 原始分支的 UYVY 亮度均值，gamma 之后），目标 90、死区 ±12 %，乘性阻尼步长（ratio^0.6），每 10 s 重写一次防止被别的进程改掉。亮度按噪声从低到高分配：**快门先到软上限 600 行（≈ 11.4 ms，注释写"短到行走时画面不糊"）→ 模拟增益到 11× → 快门到硬上限 1200 行（≈ 22.9 ms）→ ISP 数字增益到 16×**。快门超过帧长（1766 行）驱动会拉长帧时间而不是截断（3500 行时降到 15 fps）。启动值 `--exposure 600 --analogue-gain 1024`（4×）；`--no-auto-exposure` 关掉自动曝光，停在启动值。
- **逐行读出**：IMX219 在 1920×1080 模式下一行 ≈ **19.05 µs**（`exposure.rs:71`），1080 行有效区读出 ≈ **20.6 ms**；帧长 1766 行 ≈ 33.6 ms（29.96 fps）。ISP 再缩到 1280×720，所以原始帧一行约对应 28.6 µs。读出方向（从传感器哪一边开始）代码里没有写。
- **帧时间戳**（`pipeline.rs:233-245, 1165-1172`；`frame.rs:210-221`）：原始分支（`/frame`、检测器、`get_frame` 用的那一路）的每帧带 `captured_at = SystemTime::now()`，在 appsink 回调里打，即**缓冲区到达原始分支的时刻**（ISP 之后），不是曝光时刻；时钟是系统墙钟（CLOCK_REALTIME），帧头里给 `captured_at_unix_us`。注释说它是"给要把帧和单独采样的机器人状态对齐的使用方"用的。曝光到回调之间的流水线延迟代码里没有量。WebRTC 那一路只有 GStreamer / RTP 时间戳，和 unix 时间没有固定关系。robotd 的一些统计也用 `SystemTime`（`robotd/src/communication_stats.rs:31`），IMU 记录用哪个时钟要在真机上确认。→ 3.3 的工具用 mediad 原始分支的帧 + `captured_at_unix_us`，IMU 记录用同一台机器的系统时钟，估计出来的时间差 = 流水线延迟 + 两个时间戳的时钟差。
- 这三个文件上一轮的 sparse checkout 里已经有（整个 `firmware/mediad/`），`fetch_third_party.sh` 不用改。

### 0.3 现有接口（后面几步在它上面扩展）
- 相机扰动：`HeadCamera.set_perturbation({pitch_deg, roll_deg, yaw_deg, height_m, focal_scale, principal_px})`，是相对安装位姿的固定偏差（偏航 → 俯仰 → 绕光轴横滚，高度沿 site +z，主点偏移以全分辨率 upright 像素计），每条 episode 设一次，直接改编译后模型的 `cam_pos / cam_quat / cam_intrinsic`。
- 录制器的相机位姿：`T_world_cam` / `T_robot_cam` = **实际渲染那台相机**（含安装扰动）的 4×4 位姿，OpenCV 系（x 右、y 下、z 前，upright 图像），有帧的行取该帧曝光时刻的位姿，没帧的行取行时刻的位姿；`T_robot_cam` 相对机器人系（躯干投影到地面、x = 航向）。meta 里的 `camera.perturbation` 是这条 episode 的安装扰动。

## 第 1 步：按规则确定截取位置（2026-11-27）

### 做了什么
- 规则写进 `duckrt/preprocess.py`：`Preprocess.r0_for_pitch(站立俯角, 余量)` = round(cy_up − fy_up·tan(俯角 + 余量))，夹在 [0, 560]；`K_model_for_r0(r0)`。参数在新的 `configs/crop.yaml`（`horizon_margin_deg: 5`，以及对照用的 3 / 5 / 8°）。
- `scripts/choose_crop.py`：hd1910 walk 零命令站稳后（3 s）测相机俯角（相机名义安装，无扰动），3 seed × 10 s 取中位；按规则算 r0；再对站立和 vx 0.15 / 0.2 / 0.3 / 0.4 行走（各 3 seed × 10 s，每个策略步一个相机位姿）算 1.2 要的表，三种余量各一张。`--write` 把 r0 和出处（`crop_r0_source`：规则、余量、站立俯角、怎么测的、日期、"等真机站立俯角替换"）写进 `configs/camera_real.yaml`；`make_camera_real.py` 重新生成时保留这两项。报告 `outputs/hd1910/crop/report.md`。
- 连带更新：`test_preprocess.py` 的 K 期望值改成从配置算（fx / fy / cx 不随 r0 变，cy_model = (cy_up − r0 + 0.5)·224/720 − 0.5），加了规则本身的测试；`dataset.py` 读取时默认用当前配置，episode 元数据里记录的截取参数（`meta.camera.crop`，上一轮已有）和当前不一致就 `warnings.warn`，并给 `Episode.crop_mismatch / crop_recorded`；`real_ground_check.py` 多输出一行"按这张图测到的站立俯角，用同一规则算出的 r0"（自测图：17.35° → 338）。
- 主线不发头部命令：上一轮的主线代码里本来就没有默认抬头 / 低头（只在显式给 `head_pitch_down_deg` / `head_cmd` 时才动头，XL330 验收的头部接管测试还用它）；加了两个测试：技能表的主线技能参数里没有任何头部字段；按技能表的 mode / cmd 执行时 walk 观测的 head_command、body_command 槽恒为 0。

### 发现了什么
- 仿真站立俯角 **16.87°**（p5 / p95 16.5 / 17.3），余量 5° → **r0 = 344**（题目估计 340，差 4 行）。model K：fx 216.32、fy 215.47、cx 85.36、**cy 86.23**。
- r0 = 344 时（余量 5°）：
  | 情况 | 俯角 p5 / p50 / p95 | 水平线在图内 | 水平线行 p5 / p95 | 最近可见地面 m p50 / p95 | 旗垫完整 0.5 / 1 / 2 / 3 m | 水平线以上行 |
  |---|---|---|---|---|---|---|
  | 站立 | 16.5 / 16.9 / 17.3 | 100 % | 20 / 23 | 0.28 / 0.28 | 0 / 100 / 100 / 100 % | 10 % |
  | vx 0.15 | 3.0 / 6.0 / 9.3 | 100 % | 50 / 77 | 0.38 / 0.42 | 0 / 100 / 100 / 100 % | 29 % |
  | vx 0.2 | 1.3 / 3.3 / 7.5 | 100 % | 57 / 84 | 0.41 / 0.45 | 0 / 100 / 100 / 100 % | 32 % |
  | vx 0.3 | 2.5 / 4.8 / 7.9 | 100 % | 55 / 80 | 0.39 / 0.44 | 0 / 98 / 100 / 100 % | 31 % |
  | vx 0.4 | 0.6 / 4.8 / 7.3 | 100 % | 58 / 87 | 0.39 / 0.46 | 0 / 77 / 100 / 100 % | 31 % |
  旗杆顶（0.25 / 0.30 m 高，1 / 2 / 3 m）除站立时 1 m 处 0.30 m 高的顶只有 90 % 外全部可见。
- **"停下来问"的两条都没触发**：行走时最近可见地面 p95 也只有 0.42–0.46 m（全部帧都看得到 0.5 m 以内的地面）；站立时 2 m 的旗垫 100 % 完整可见。
- 0.5 m 的旗垫任何 r0 下都不完整：左侧视场只有 21.6°，0.3 m 处左边只能看到 0.12 m 宽，是横向视场问题，不是 r0 的问题。
- 代价：行走时画面上方约 30 % 的行在水平线以上（上一版 r0 = 560 时行走水平线在图外、站立看不到 1 m 外）。余量 3° → r0 372（浪费 25–28 %，站立 1 m 处旗杆顶 0.30 m 高的看不到），8° → r0 301（浪费 35–38 %，最近可见地面 p95 到 0.50 m）。
- 新 r0 下 `camera_check` 全链路投影 PASS（1 m 内最大 0.25 cm），站立时 1 / 2 / 3 m 旗垫都完整；`check_dataset` PASS（几何最大 0.38 px）；单元测试 56 个全过。已录的 demo 数据（r0 = 560）读取时会提示不一致，图像是 upright 帧，不用重录。
- 单元测试里合成棋盘的角点网格原来写成了从 r0 起算的 48 px 间隔，而图案的角点在绝对坐标的 48 倍数上，换 r0 后就错位了（测试本身的错，已改）。

### 调了哪些参数、为什么
- `crop_r0` 560 → 344（规则算出，没有手调）。站立俯角是仿真值，标注"等真机站立俯角替换"。

## 第 2 步：抖动的量化、注入和对比（2026-11-27）

### 做了什么
- `duckrt/shake.py`：`ShakeInjector`（动态抖动）和共用的统计函数（主频、步态频段 RMS = FFT 取 [0.67, 1.5] × f0、角速度 RMS / p95 / max、合成测试用的频段缩放）。参数在新的 `configs/shake.yaml`。
- `HeadCamera`：相机本地位姿 = 名义安装 + 安装偏差（`set_perturbation`，上一轮已有，每条 episode 一次）+ **动态抖动**（`enable_shake(injector)`；运行时每个策略步结束、`mj_forward` 之后调 `update_shake`，所以下一 tick 曝光的帧和录制器在本 tick 末的快照用的是同一个位姿）。新增 `native_attitude()`（不含动态抖动）、`measurable_attitude()`（机身位姿 × 头部正运动学 × **名义**安装 + 动态抖动，不含安装偏差）、`angular_velocity()`（相机系真值：挂载刚体的角速度 + 动态抖动的角速度）。渲染和录下来的外参都是叠加后的位姿。
- **动态抖动的做法**（和题目说法的一处偏差，见"发现"）：注入信号 = 原生相机俯仰 / 横滚 / 高度经 f0 处的谐振带通（中心频率零相位）后，用正交分量（导数 / ω0）转一个随机相位 φ（每条 episode 采一次，再加一个缓慢的均值回复漂移 = 少量频率抖动），乘以 a = −cos φ + √(cos²φ + m² − 1)。这样"原生 + 注入"的步态频段 RMS 恰好是 m 倍，与 φ 无关。m < 1 时 φ = 0、a = m − 1，只缩放俯仰 / 横滚的步态频段分量，低频姿态、偏航、高度不动。m > 1 时偏航按横滚的 0.3 倍、高度按同比例加。倍数 m 每条 episode 采一次，范围 0.5–2.0（占位）。f0 = 1.73 Hz（`shake_stats.py` 测得的行走横滚主频中位）。
- `scripts/shake_stats.py`：零速站立、vx 0.15 / 0.2 / 0.3 / 0.4、原地 ±0.6 / ±1.0、随机命令（死区内的不测），3 seed × 15 s，策略频率记录相机俯仰 / 横滚（相对重力）、相机角速度、高度，以及机身 IMU 的俯仰 / 横滚 / 角速度（给真机对比用）。输出 `outputs/hd1910/shake/sim.json`、`sim.md`、时间序列图。`--verify`：m = 0.5 / 1 / 2 下测得的相机步态频段 RMS 比例。
- `scripts/shake_compare.py` + `configs/shake_compare.yaml` + `docs/real_walk_log.md`：真机记录格式（CSV / parquet：t、segment、命令、IMU 原始四元数和 / 或陀螺、可选 14 个关节读数）和录制步骤（零速 10 s、vx 0.2 / 0.3 各 20 s、原地 ±0.6 各 10 s、vx 0.1 10 s）。脚本算同一组统计量，和 sim.json 并排，给出建议的注入倍数范围（行走段真机 / 仿真躯干步态 RMS 比的最小 / 1.2 到最大 × 1.2），并判 vx 0.1 是否迈步。有关节列时用正运动学算相机姿态。`--self-test`：用仿真生成一份"真机"记录（躯干俯仰 / 横滚和陀螺 x、y 的步态频段 ×1.5，加 0.05° / 0.01 rad/s 噪声）。
- **录制器 schema 2**：`imu_pitch / imu_roll` 合成一列 `imu_pitch_roll`（躯干 IMU 真值，不受相机扰动影响）；新增 `cam_att_meas`（相机相对重力的俯仰 / 横滚，机器人自己能算的值：含动态抖动、不含安装偏差，加 `sensing` 的噪声和延迟，默认 0 / 0，占位）、`gyro_body_meas`（躯干陀螺，机身系，默认加上注入抖动的角速度——那段运动真机 IMU 会测到，可配置）、`cam_ang_vel`（相机系角速度真值，含动态抖动）、`cam_dyn_offset`（当时的动态抖动量）。meta 里记 `shake`（倍数、seed、初始相位、f0、配置）和 `sensing`。
- `record_demo.py --shake {倍数|random}`、`check_dataset.py --shake 倍数`（多一项：同一 seed 录两次逐帧比较）。
- 测试：`tests/test_shake.py`（安装偏差不进 `cam_att_meas`、动态抖动进；注入可复现且真的在动；倍数采样在范围内且可复现）。

### 发现了什么
- **仿真原生抖动**（`outputs/hd1910/shake/sim.md`）：行走时相机横滚 std 3.9–6.0°（峰峰 13–19°），俯仰 std 1.7–2.5°，主频 1.71–1.87 Hz，**相机角速度 RMS 1.2–1.6 rad/s、p95 1.9–2.8、最大 2.2–3.8 rad/s**；高度 std 3 mm。零速站立几乎不动（角速度 0.01 rad/s）。随机命令的俯仰 std 3.8°（主要是走 / 停切换时的低频俯仰，不是步态）。躯干横滚步态 RMS 约 2.5°，相机横滚约 5°——头把机身的横滚放大了一倍左右。
- **按题目原话"独立的窄带信号"做，倍数对不上**：先实现的是频率在 f0 附近、随机相位的独立正弦，按"不相关叠加"定幅度（√(m² − 1) × 原生 RMS）。15 s 窗口里它和原生步态时而同相时而反相，m = 2 时测得 1.39–2.21，过不了 10 %。改成上面的"原生步态频段的相移副本"：仍然是 f0 附近的窄带信号，有随机幅度（m）、随机相位（φ）和频率漂移，但和步态锁相（物理上，真机多出来的晃动也是跟着步伐的），总幅度恰好 m 倍。另：第一版 m = 0.5 时横滚反而变成 1.5 倍——动态偏移用的是安装角的横滚方向，和"相对重力的横滚"正好相反，已数值确认并在 `update_shake` 里换号。
- **自测**：
  - 注入：m = 0.5 / 1 / 2 时测得 0.50–0.51 / 1.00 / 1.91–1.92（vx 0.2、0.3，俯仰和横滚），都在 10 % 内（`outputs/hd1910/shake/verify.md`）。
  - `check_dataset --shake 2.0`：PASS，端到端几何最大 0.34 px；同一 seed 录两次，T_world_cam、cam_att_meas、cam_dyn_offset 逐帧完全相同。
  - `shake_compare --self-test`：找回的比例 1.37–1.56（设定 1.5），PASS；vx 0.1 判为不迈步。

### 调了哪些参数、为什么
- 新参数都在 `configs/shake.yaml`；占位的：`multiplier_range`（等真机行走记录）、`phase_max_deg`（注入相位范围）、`sensing` 的噪声和延迟（等真机 IMU / 编码器的噪声和延迟）。f0 = 1.73 Hz 是仿真实测值。

## 第 3 步：模糊、卷帘、压缩和时间对齐（2026-11-27）

### 做了什么
- `duckrt/augment.py` + `configs/augment.yaml`：在竖直图上做的在线增强。每个增强返回 `(图像, map_points, 参数)`；`map_points` 把输入图的像素坐标映到增强后的图，标签点跟着图走。每个增强有独立开关和概率；`Augmenter` 按 运动 → 光度 → JPEG 的顺序做，参数全记下来，同一个 rng 结果完全一样。
  - **运动**（模糊 + 卷帘）：用相机角速度 ω（相机系；录制器的 `cam_ang_vel`），按纯旋转处理。
    - 卷帘：传感器逐行读出，转正后是逐列，列 x 的曝光时刻是 t(x)。总读出 20.6 ms；哪一边先读是配置项，默认 `upright_right`，**假设**：传感器从上往下读，原始第 0 行 → 竖直图最右一列。
    - 模糊：每列在 [t(x) − e/2, t(x) + e/2] 上平均，逐列用 K R(t) K⁻¹ 重映射；采样数自适应，每像素模糊至少一个样本，否则会出重影。
    - 渲染的位姿当作中间那一列的曝光中心。
    - `map_points` 用不动点迭代解 K exp(−[ω] t(x_out)) K⁻¹ p，因为列时间取决于点落在哪一列。
  - **JPEG**：质量 35–90，色度 4:2:0 / 4:2:2。
  - **光度**：亮度、对比度、红蓝增益（色温）。
  - 这些范围都是占位值。
- `scripts/augment_demo.py`：棋盘格自测 + 对比图，输出在 `outputs/hd1910/augment/`。
  - 5 组 ω × 曝光 0 / 5 / 11.4 / 22.9 ms。
  - 每个内角点在增强后的图里做亚像素细化，从**原位置**出发，和 `map_points` 的预测比。
  - 再拿一帧仿真行走画面做对比。
- `tests/test_augment.py`：ω = 0 时图像完全不变、`map_points` 是恒等；高斯点质心和棋盘格角点都跟着 `map_points` 走（< 0.5 px）；同一 rng 结果相同。
- `scripts/timing_sensitivity.py` + `configs/timing.yaml`：图像在 t 曝光，反投影用 t + δ 的位姿。
  - 地面点：相机水平正前方 0.3 / 0.5 / 1 / 2 m，以及左右 ±0.25 m。
  - δ = 0、±10、±20、±33、±50、±100 ms，另在 1 ms 细网格上找阈值。
  - 命令 9 种，动态抖动 ×1、×2，各 2 seed × 10 s。
  - 两种情况：**attitude** 只有俯仰 / 横滚 / 高度错时，这是图像 / IMU 对齐的问题；**full** 整个位姿错时，还包括机器人自身移动。
  - 策略步之间的位姿：旋转用 slerp，位置线性插值。
  - 挑帧（`--frame-select`）等第 4 步。
- `scripts/real_sync_check.py` + `configs/sync_check.yaml`：从一段行走或手持录像，估计图像时间戳相对 IMU 时钟的偏移。
  - 图像侧：特征跟踪（Shi-Tomasi + 金字塔 LK + 前后向检查）→ 方位向量 → 2 点 RANSAC + Kabsch 求帧间旋转 → 相机系 ω。
  - 陀螺侧：机身陀螺按头部正运动学（编码器列）转到相机系，加上头部关节自己的转速。
  - 每个滞后量下，把陀螺在每对帧的区间上精确平均（用累积积分），两边去掉 1 s 滑动平均，三轴合起来做归一化相关，抛物线插值找峰。
  - 不确定度：8 s 窗口的离散度。
  - `--raw`：读 1280×720 原始帧，这里做去畸变和转正，并屏蔽去畸变后的黑边。
- `docs/real_camera_check.md`：新增两节。
  - "图像 / IMU 时间对齐"：要记哪个时钟（帧用 mediad 的 `captured_at_unix_us`，即 CLOCK_REALTIME；IMU / 关节用同一块板子的同一个时钟，每个读数用自己的时间戳；录制期间不要让 NTP 跳时）、两种录法（手持转动、行走）、文件格式、怎么读结果。
  - "曝光"：怎么锁短曝光、教室光线下能做到多短怎么算、50 Hz 灯光频闪、要记哪些设置。只写文档。

### 发现了什么
- **增强的映射**：120 个角点，最大位移 3.9–8.4 px，映射误差最大 0.32 px（ω = [1.2, −0.8, 1.5]、曝光 22.9 ms），其余 ≤ 0.12 px；ω = 0 时逐像素不变。仿真 vx 0.3 行走里 |ω| 最大的一帧是 2.3 rad/s，11.4 ms 曝光下模糊约 3.6 个模型像素。
- **时间对齐要求很严**（`outputs/hd1910/timing/report.md`）：要 1 m 处 p95 < 5 cm，attitude 错位只能有
  - 原生抖动：**±9 ms**（最差是 vx 0.4 和原地右转 −1.0；慢走 / 左转 ±12–13 ms）；
  - 抖动 ×2：**±5 ms**；
  - 站立：100 ms 都没问题。
  - ±33 ms（一帧）时，1 m p95 是 13–19 cm（×1）、18–33 cm（×2）。
  - 手算对得上：相机高 0.25 m，1 m 处地面距离对俯仰的灵敏度约 4.2 m/rad；5 cm 对应 0.68°；俯仰角速度 p95 约 1.3 rad/s → 9 ms。
  - 结论：帧时间戳必须按实测偏移校正，而且流水线延迟的抖动也要在这个预算里。挑帧（第 4 步）专挑角速度小的时刻，应该能放宽，第 4 步量化。
- **同步自测踩到的坑也是真机要注意的**：第一版自测估出 55 ms（设定 40 ms）。原因是生成数据时，陀螺取在控制周期开始，关节编码器取在周期结束，差了 20 ms；头部自己的转动占相机转动的一半左右，估计值就被拉偏了 15 ms。改成同一时刻取之后，估计 41.2 ms（误差 +1.2 ms，8 s 窗口标准差 1.0 ms，三轴相关 0.97–0.98）。所以真机记录里，陀螺和编码器要各有时间戳，或者确认是同一时刻读的。文档里写了。
- 行走时 0.3 m 的地面点在模型视野里只占 2–31 %（截取下沿约 0.4 m）；0.5 m 时两侧 ±0.25 m 的点在视野外（左视场 21.6°），所以只有 67 %。

### 调了哪些参数、为什么
- 新参数在 `configs/augment.yaml`、`timing.yaml`、`sync_check.yaml`。占位值和它们等的真机数据：
  - 曝光范围 2–22.9 ms：等锁定的曝光值，见文档"曝光"；
  - 卷帘读出方向 `upright_right`：等一张真机快速转头的照片，看斜的方向；
  - 光度和 JPEG 的范围：等实拍帧。
- 读出时间 20.6 ms 来自 mediad 代码（1080 行 × 19.05 µs）。如果传感器模式或 ISP 缩放不同，按真机设置改。

## 第 4 步：挑帧（2026-11-27）

### 做了什么
- `duckrt/frame_select.py`
  - 纯函数部分：`decision_times`、`metric`、`select_frame`。在 (t_决策 − 窗口, t_决策] 里，从 30 fps 候选帧中挑度量最小的；差距在 `tie_tol_rad_s` = 0.05 rad/s 以内算并列，取最新的一帧。输出包含陈旧时间，也就是"不挑"时会用的最新帧下标。
  - 度量 `metric.source`：
    - `trunk_gyro`（默认，按题目）：实测躯干陀螺的俯仰 + 横滚角速度；可选再加头部关节角速度。
    - `camera_fk`（新增选项）：躯干陀螺 + 头部关节角速度经头部运动学算出的相机角速度，按轴加权，默认取俯仰 + 平摆。
  - 仿真部分 `SimCandidates`：通过 `SimRuntime.on_substep` 钩子，在 30 fps 候选时刻做运动学快照（不渲染），只渲染被要的那一帧。相机相位随机，所以决策时最新帧的陈旧是 0–33 ms。测试确认：快照之后再渲染的图，和运行时当场拍的帧逐像素一致（含 ×2 动态抖动）。
- 录制器：固定间隔帧照旧，另存 2 Hz 决策流（`decisions.parquet` + `decision_frames/`）。每条决策有：
  - 挑中的帧及其曝光时刻、陈旧时间、曝光时的相机角速度真值、度量值、cam_att_meas、位姿；
  - 窗口内每个候选的时刻、度量、|ω|；
  - 不挑时会用的那一帧（同样渲染，带位姿）。
- `configs/frame_select.yaml`：`enabled: false`，只决定 `Dataset` 默认读哪一路；`Dataset(stream=...)` 可覆盖；新增 `frame_items()` / `frame_model_image()`。
- `check_dataset` 新增第 6 项检查决策流；`timing_sensitivity --frame-select`；`scripts/frame_select_report.py`。
- **修了第 2 步的动态抖动**：原来每个策略步（20 ms）更新一次、步内不变，位姿在步与步之间是跳变的。挑帧的时间敏感度分析插值时会跨过这些跳变，结果 ×2 时挑帧反而更差。现在偏移在每个物理子步线性插值，注入器提前一个策略步预测来补偿相位。倍数自测重跑通过（0.49–0.50 / 1.00 / 1.91–1.94）。

### 发现了什么（`outputs/hd1910/frame_select/report.md`，3 seed × 20 s）
- **按题目的默认度量（躯干俯仰 + 横滚）效果很小**：
  - 相机 |ω| p95 从 2.57 降到 1.98 rad/s，但画面中心模糊基本不变（p95 4.9 → 4.8 px）；
  - 时间错位容忍度 ±9 → ±9 ms（×1），±6 → ±8 ms（×2）；
  - 代价：陈旧均值 131 ms、最大 298 ms；1 m 外的目标在机器人系里平均挪 6.4 cm、最大 18.6 cm。
  - 原因：头部相对躯干晃得很厉害（头部偏航 / 横滚关节角速度 RMS 0.5–0.8 rad/s），躯干陀螺和相机角速度只是中等相关（r 0.64–0.76，加头部关节后 0.80–0.90）。
- **`camera_fk`（相机俯仰 + 平摆）明显好**：
  - 0.3 s 窗口：模糊 p95 4.9 → 2.1 px（×1）、5.7 → 1.8 px（×2）；
  - 0.5 s 窗口：1.1 / 1.3 px，时间容忍度 ±16 / ±10 ms，但陈旧均值 240 ms、目标偏移平均 12 cm、最大 33 cm。
- 时间错位：挑帧放宽得很有限（最多 ±9 → ±16 ms）。图像 / IMU 对齐还是要靠实测偏移校正（`real_sync_check`），挑帧代替不了。
- 重跑的 `timing_sensitivity`（抖动插值修好后）：±9 ms（×1）、±6 ms（×2）。

### 调了哪些参数、为什么
- `tie_tol_rad_s: 0.05`：站着不动时所有候选的度量都约等于 0，严格取最小会挑到任意一张旧帧。0.05 rad/s 对应的模糊约 0.1 px。
- 默认仍是 `trunk_gyro`、0.3 s、`enabled: false`。建议改成 `camera_fk` 俯仰 + 平摆，等 Mo 决定。
- 报告里的曝光时间 11.4 ms 是占位值。

---
---

# 第四阶段：Oracle 数据采集 + 格式契约 + VLA 训练（2026-11-28 通宵，无人值守）

依据通宵任务说明（Mo 2026-11-28 的决定：真值格式和输出头逐项对应；搜索默认右转；约一成 episode 插原地等待；踢球过不了门槛照常采集但不进训练；三路帧都录、训练默认最新帧；坡道必须走、分段子指令、模板比例 course 50 / 旗加射门 20 / 两面旗 15 / 单面旗 15、course 坡道 100 %）。过程和数字的完整记录在 `OVERNIGHT_REPORT.md`，这里记设计、决定和要真机数据的地方。

## 链路
理想 VLA（纯函数）→ 格式契约编码再解码 → 每条 episode 一个推理延迟（80–250 ms，占位）→ 执行器（10 Hz，所有状态）→ 仿真。每 0.5 s 在决策帧（最新帧）上决策一次；执行器用里程计把曝光时刻的点搬到现在。
- **理想 VLA**（`duckrt/ideal_vla.py`）：输入只有这一帧的分割可见集合、可通行地面掩码、当前子指令、路径（`duckrt/nav.py`，每阶段一张距离场，任意起点都能取路径）。等待阶段 → stand；去旗 / 过坡道目标可见 → go_to + 路径前视点；射门：球可见且触地点在有效区 → approach_kick_left + 球触地点，否则路径前视点；目标不在画面里 → turn_right（固定约定）。前视点：剩余路径 ≤ 0.8 m 时取终点，否则取直线距离 0.70–0.80 m 的最远路径点；看不见就沿路径往回收（≥ 0.15 m）。非终点要求从机器人到该点的直线在按半身宽 0.08 m 膨胀的网格上不碰障碍；终点要求完整规划间隙。
- **执行器**（`duckrt/executor.py`）：settle（阶段切换后 0.5 s）、跟随（IMU 航向闭环）、按标签原地转（不记方向）、stand / 等待计时、锁定（< 0.6 m 且**静止**：连续两次输出是同一个世界点而机器人走动了）→ 里程计走完 → 到达确认（还有 ≥ 0.3 m 的点就解锁）；坡道额外：确认时原地转一整圈、必须见过 IMU 上坡；踢球：停在球前 0.3 m → 低头（head_cmd）→ 检测（特权球 + 1 cm 噪声，只在低头画面里看得见球时）→ 转向使球在左脚线上（+8.8° 偏差补偿）→ 直走到 x ≤ 0.10 → 站 0.6 s → 站立起踢。前进不低于 0.15、原地转 0.8（实测 −0.67 rad/s）、不用侧移。
- **标签**（`labels.parquet`）：每一帧（固定 5 Hz 帧、最新决策帧、两种挑帧度量各自挑中的帧）都用该帧曝光时刻的状态算，字段即契约（`configs/vla_io.yaml`）+ phase（vla / committed / look_down / kick / settle）+ train_mask（phase = vla）+ stage_ok（该阶段真值成功）+ 两组姿态（弧度）。`visible.parquet`：每帧各物体是否在图内、包围框、遮挡比例。

## 决定（详细理由见 OVERNIGHT_REPORT.md）
- D2 视场窄（左 21.6° / 右 32.6°）+ "看不见就右转、不记方向" → 绕路时目标会出画面然后整圈搜索。场景生成器拒绝路径前视方向和目标方向偏差超过 左 18° / 右 28° 的布局（`randomize.yaml view_*`），并在重采前尝试其他阶段顺序。
- D3 射门进场锥 25°（球可见就直奔球，出球方向 = 进场方向）。
- D4 前视 0.70–0.80 m（题目 0.5–0.8），锁定 0.6 m。
- D5–D7 回收、直线检查、踢球细节；D8 坡道护栏 / 场地墙接触只记事件；D9 搜索转速；D10 坡道俯仰状态。
- D11 采集必须从冻结的 git worktree 跑（第一次批量采集被运行中改代码打断，109 条作废）。
- **D12 course 不采**：过坡道 4 批测下来 62–78 %，没到 80 %，1 小时修复时限用完，按规则不采含坡道的模板；数据集只有单面旗 / 两面旗 / 旗加射门。
- 发现的两个旧问题：hd1910 头部相机以前会渲染 site（旗中心小球、球门线方框），之前的 sample / demo 数据里都有；`SimBackend.ground_height` 把旗面布 / 旗杆当地面（旗附近"摔倒"全是误判），oracle 改用只认可通行几何的地面高度。

## 占位值（等真机）
推理延迟 80–250 ms；里程计误差模型（平移比例 5 %、偏航漂移 0.01 rad/s、随机游走）；相机标定残差（俯仰 0.5°、横滚 0.3°、高度 5 mm）；球检测噪声 1 cm；坡道俯仰阈值（仿真测得 3°/5° 坡上坡 −0.84/−1.37°、下坡 +1.35/+1.54°）；踢球偏差补偿 8.8°（SKILLS_REPORT 站立起踢）；以及第三阶段已有的抖动倍数、相机安装扰动、曝光等。

## 结果（2026-11-28 下午收尾）
- 数据集 `outputs/datasets/vla_v1`：3200 条（训练 3000、布局留出 100、外观留出 100），143 万帧标签，18.7 GB；oracle 真值成功率：旗 96.6 %、射门 69.3 %（过 60 % 门槛，射门帧进训练）、等待 100 %；审计 A1–A6 全过；导出 `export/`（默认过滤 44.8 万行）。
- 模型 `vla_train/runs/final`：35 分钟 12114 步。两个留出集离线：±1 patch 0.941、像素中位 5.9 px、0.5–1 m 地面误差中位 3.4 cm、技能准确率 0.973；ONNX CPU 29 ms。
- 闭环 120 个留出场景：模型 98/120，理想 VLA 100/120；旗阶段 95 % vs 97 %，射门阶段两者都是 62 %。
- 消融（等步数 4000）：姿态输入（相机 / IMU / 不给）没有差别；增强在干净的仿真帧上只损失 0.01（为真机保留）；挑帧流在自己的（更清晰的）帧上高 0.01；训练集 25 % / 50 % / 100 % 在 4000 步时一样（受算力限制，不是数据量）；训练步数是主要因素（878 步 0.75 → 12114 步 0.94）。
- 07:06 夜里中断：我在训练旁边又起了一个 6 GB 的内存测试，systemd-oomd 因内存压力 > 50 % 关掉了整个桌面会话，终端里的所有进程（含 `setsid nohup` 起的）一起被杀。以后长任务用 `systemd-run --user -p MemoryMax=...` 跑。
- 射门是弱项：只在低头时检测一次球，之后靠里程计；偏弱的射门都是触发时球还在 ≥ 0.115 m 外。下一步：kick_stop 时再检测一次。

## 下午追加（2026-11-28，用户说"继续"）
- **射门踢前复检**：站定后再低头检测一次，只在新检测落在窗口内时起踢，否则退到 0.30 m 重新接近。同 60 个旗加射门种子 A/B：不复检 64 %、复检 61 %；停止点改 0.085 m 两组都更差（53 % / 36 %）。复检本身很准（约 1 cm），但偏弱的射门是走近时脚把球推走了，退开重来推得更远。代码保留，`executor.kick.recheck: false`。射门真正的问题：走近会碰球、出球方向偏（需要执行器知道球门方向），都还没做。
- **坡道修好**：夜里 course 门槛里过坡道的失败全部是机器人站在坡道一端侧面，坡道在相机下方 / 身后，而去对齐点的路径在画面里——理想 VLA（无记忆）看不到坡道就右转，转一圈没有输出 → 搜索超时。场景生成器的视野过滤对离坡道任一角 0.6 m 内的点免检，正好漏掉这里。现在坡道只用离机器人 ≥ 0.45 m 的轮廓 / 轴线点算"看得见"，只免检对齐点周围 0.3 m（`randomize.yaml view_ramp_*`）；`max_attempts` 1000 → 3000。
- **视线检查忽略机器人脚下**：过坡后的下一个阶段常失败——机器人在坡道端部旁边，目标在画面里、路径通，但坡道侧边阻挡带的角在离机器人 0.07–0.15 m 处（就在它身体下面），所有路径点都被拒。`ideal_vla.los_start_skip_m: 0.16`。同 40 个种子：course 过坡道 81 → 92 %、旗 82 → 85 %、射门 44 → 63 %（三个门槛都过）；两面旗 92 → 95 %；旗加射门完全不变。
- 试过又撤回：更严的"静止点"锁定判据，误判到达少了，但终点 / 球来不及锁就出画面（旗加射门的旗 98 → 88 %）。
- **course 采集**：`outputs/datasets/vla_v1_course`（单独的数据集，不动 vla_v1），用户服务 `roboduck-course`（内存上限 10 GB），从冻结 worktree 跑；course 每条 4–5 个阶段，整条成功约 30–40 %，所以失败报警改成看最近 60 个**阶段**。第一次（旧代码）采的 122 条留档在 `_course_try1_old_code`，不用于训练。
- 零样本基线：现有最终模型没见过坡道，course 留出 20 个场景过坡道 0/19；理想 VLA 18/19。
- 长任务一律 `systemd-run --user -p MemoryMax=...` 起（07:06 那次是桌面会话被 systemd-oomd 关掉，终端里的进程全死）。
