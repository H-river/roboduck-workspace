# RoboDuck VLA 系统验收说明（2026-11-29 10:00）

范围：HD1910 鸭子在 MuJoCo 仿真里的 VLA 全链路。包括场景生成、oracle 数据、格式契约、模型训练、ONNX 推理，以及模型 + 执行器 + RL 技能的闭环。没有涉及真机。

## 1. 结论

| 项目 | 结果 | 位置 |
|---|---|---|
| 可用的闭环系统 | 一条命令就能跑完整闭环：VLA 模型（ONNX，CPU）→ 契约解码 → 执行器 → HD1910 的 walk / kick 策略 → MuJoCo。<br>演示覆盖 4 个模板，每个 episode 一个视频（头部相机 + 模型热图 + 俯视图） | `scripts/vla_demo.py`，第 2 节 |
| 发布模型 | `vla_train/runs/release` 链接到 **v3_final**：vla_v1 和 vla_v1_course 合并训练 35 分钟，149 万个样本。<br>`vla.onnx` 98.5 MB，CPU 推理 27 ms；`text_table.npz` 和它放在一起 | `vla_train/runs/v3_final/` |
| 离线指标（4 个留出集，16000 帧） | • 误差在 1 个 patch 内：**0.879**<br>• patch 命中：0.435<br>• 像素误差 p50 / p95：7.0 / 40 px<br>• 0.5–1 m 处的地面误差 p50：**4.2 cm**<br>• 技能准确率：**0.939** | `vla_train/runs/v3_final/eval_holdout.json` |
| **闭环：160 个留出场景，模型 vs 理想 VLA** | 总计 **107/160（67 %）vs 115/160（72 %）**：<br>• single_flag：40/40 vs 39/40<br>• two_flags：36/40 vs 36/40<br>• flag_then_kick：26/40 vs 24/40<br>• course：5/40 vs 16/40<br><br>非 course 模板上模型与理想 VLA 持平（102/120 vs 99/120）。course 差在射门（28 % vs 67 %）和过坡（76 % vs 94 %） | `outputs/vla_eval/accept_v3_final_{layout,appearance}_holdout/`<br>理想 VLA 的结果在 `accept_v4_ft_*` 里（同样的种子和执行器） |
| 数据集 | 共 6400 条 oracle episode，两个数据集都已审计：<br>• vla_v1：3200 条，143 万帧，A1–A6 全部通过<br>• vla_v1_course：3200 条，362 万帧，A1、A3、A4、A6 通过；**A2、A5 没通过**，原因见第 6 节第 9 条 | `outputs/datasets/vla_v1*/audit/audit.md` |
| 测试和回归 | • `data_collect_sim` 85 个测试通过<br>• `vla_train` 3 个测试通过<br>• XL330 quick 验收：与 baseline_quick 一致。这个基线本身就有 5 项不合格，因为它是旧 XL330 机器人的策略；这里只用它检查没有退步（`outputs/overnight/xl330_final.diff` 为空） | 第 3 节 |
| 一夜的改进 | 1. 采完 course 数据：3200 条<br>2. 用全部数据训练最终模型<br>3. 执行器加了 walk-out：模型在 course 上的过坡成功率从 44 % 提到 76 %，oracle 的门槛不受影响<br>4. 导出脚本改为分块，审计脚本改为有界内存，修掉了两处内存溢出<br>5. 写了一条命令的演示脚本和评估汇总表 | `OVERNIGHT_REPORT.md` 中 "Night 2" 那几节 |

## 2. 一条命令验收

```bash
cd ~/Microduck-build-tutorial-main/data_collect_sim
env -u PYTHONPATH uv run python scripts/vla_demo.py
```

- 这条命令用发布模型（`../vla_train/runs/release` → v3_final），在 4 个模板（single_flag、two_flags、flag_then_kick、course）的布局留出场景上各跑 2 个场景，共 8 次闭环。
- 每个场景出一个视频：`outputs/vla_demo/v3_final/videos/<模板>_s<种子>_{OK|FAIL}.mp4`，汇总在 `outputs/vla_demo/v3_final/README.md`。在这台机器上（4 个仿真进程）约 2 分钟。
- 视频每帧有三个面板：
  - 左：头部相机，即模型输入的 224×224 图像；
  - 中：模型的位置热图，红色十字是模型选的点，绿色圆圈是理想 VLA 的点，只用来对照；
  - 右：俯视图，含场地、模块和已走过的轨迹，颜色表示执行器阶段。
- 视频上方三行文字：子指令、模型输出的技能和置信度、理想 VLA 的技能、执行器阶段。结尾卡片列出每个阶段的成败。
- 常用参数：`--templates course`、`--n 5`、`--split appearance_holdout`、`--seed-offset 10`、`--onnx <其他模型>`。`--videos-only` 只用已录的 episode 重新渲染视频。
- 已经跑好的一份在 `outputs/vla_demo/v3_final/`。

## 3. 复现表中的数字

```bash
cd ~/Microduck-build-tutorial-main/data_collect_sim
# 闭环：模型 + 理想 VLA，4 个模板，两个留出集，每个模板 20 个场景
RUN=v3_final outputs/final_eval.sh     # -> outputs/vla_eval/accept_v3_final_{layout,appearance}_holdout/report.md
# 离线指标（vla_train 环境）
cd ../vla_train && env -u PYTHONPATH uv run python evaluate.py --ckpt runs/v3_final/model.pt \
    --data ../data_collect_sim/outputs/datasets/vla_v1 ../data_collect_sim/outputs/datasets/vla_v1_course --max-n 16000
# 测试
cd ../data_collect_sim && env -u PYTHONPATH uv run pytest -q tests          # 85 个
cd ../vla_train && env -u PYTHONPATH uv run pytest -q tests                  # 3 个
# XL330 回归基线：quick 验收结果必须与 baseline_quick 一致
cd ../data_collect_sim && bash outputs/overnight/xl330_baseline.sh final
```

长任务请用 `systemd-run --user -p MemoryMax=11G ...` 启动。这台机器内存 15 GB 且没有 swap，内存压力一大，systemd-oomd 会把整个桌面会话杀掉。

## 4. 系统组成（仿真里完整跑通的一条链）

```
场景生成器 ──> 理想 VLA（标注器，特权信息）──> 格式契约 vla_io ──> 数据集（oracle 录制，4 种帧流）
                                                                        │
                                                                        v
MuJoCo HD1910 <── 技能策略 walk / kick_left (厂商 RL ONNX) <── 执行器（状态机）<── 契约解码 <── VLA 模型 (ONNX, CPU)
     │                                                                                            ^
     └── 头部相机 → 预处理（裁剪、缩放到 224）──────────────────────────────────────────────────────┘
```

| 部件 | 内容 | 代码 |
|---|---|---|
| 场景生成器 | 4 个模板：single_flag、two_flags、flag_then_kick、course（必走坡道 + 旗子 + 射门）。随机生成布局和外观；任务被拆成分段子指令（固定词表 66 条，比如 "cross the ramp"、"get to the green flag"）；约 10 % 的场景插入等待段 | `data_collect_sim/duckrt/scene/`, `configs/randomize.yaml` |
| 理想 VLA | 纯函数，只用于造标签。用特权的可见性和路径信息，输出技能 + 图像点（前视 0.70–0.80 m，带视线检查）。看不到目标时输出 turn_right | `duckrt/ideal_vla.py`, `duckrt/nav.py`, `duckrt/visibility.py` |
| 格式契约 | 16×16 个 14 px 的 patch，输出 patch 序号 + patch 内偏移 + 技能 id，加上训练掩码。编码和解码只在这一个地方实现 | `configs/vla_io.yaml`, `duckrt/vla_io.py` |
| 数据集 | `vla_v1`：3200 条，不含 course 模板；`vla_v1_course`：3200 条 course。训练集之外各有 100 条布局留出和 100 条外观留出。都经过审计 | `outputs/datasets/vla_v1*`（不进 git） |
| VLA 模型 | 冻结的 DINOv2-S/14 + CLIP 文本表 + FiLM + 2 层融合 Transformer，可训练参数 2.49 M；输出位置热图、偏移和技能。ONNX 约 98 MB，CPU 推理约 27 ms | `vla_train/`（`vla/model.py`, `train.py`, `export_onnx.py`） |
| 运行时 VLA | 在 CPU 上跑 ONNX，用 `text_table.npz` 把子指令查成文本向量，再按契约解码 | `duckrt/vla_policy.py` |
| 执行器 | 有状态，把 VLA 的点变成速度指令，负责：<br>• 跟随（用 IMU 偏航闭环）和搜索转向<br>• 近处锁定 + 里程计、到达确认<br>• 坡道状态（IMU 俯仰）和过坡完成判定<br>• 低头找球后射门<br>• 等待段 | `duckrt/executor.py`, `configs/oracle.yaml executor:` |
| 技能策略 | HD1910 厂商的 walk（VelStand）和 kick_left 两个 RL 策略（ONNX，50 Hz） | `configs/policies/hd1910_*.yaml`, `third_party/` |
| 闭环 | 模型替换理想 VLA，执行器、决策节奏和推理延迟（80–250 ms）与采集时相同；成败由仿真真值判定 | `duckrt/oracle_episode.py`, `scripts/run_vla.py` |

## 5. 结果

### 5.1 闭环详细结果

闭环设置：
- 每个模板在每个留出集上取前 20 个种子，和数据集的留出场景是同一批。
- 执行器用最终版（commit 0a81647，带 walk-out）。
- 成败按仿真真值判定，门槛在 `configs/oracle.yaml gates`。
- "理想 VLA" 是同样的场景和执行器，只是用理想 VLA 代替模型，可以看作这套执行器能达到的上限。

| 模板 | 留出集 | 模型 (v3_final) | 理想 VLA | v4_ft | 各阶段成功率：模型 / 理想 / v4_ft |
|---|---|---|---|---|---|
| single_flag | 布局 | 20/20 (100%) | 19/20 (95%) | 20/20 (100%) | flag 20/20 (100%) / 19/20 (95%) / 20/20 (100%); wait 1/1 (100%) / 1/1 (100%) / 1/1 (100%) |
| single_flag | 外观 | 20/20 (100%) | 20/20 (100%) | 19/20 (95%) | flag 20/20 (100%) / 20/20 (100%) / 19/20 (95%); wait 2/2 (100%) / 2/2 (100%) / 2/2 (100%) |
| single_flag | 合计 | 40/40 (100%) | 39/40 (98%) | 39/40 (98%) | flag 40/40 (100%) / 39/40 (98%) / 39/40 (98%); wait 3/3 (100%) / 3/3 (100%) / 3/3 (100%) |
| two_flags | 布局 | 18/20 (90%) | 19/20 (95%) | 18/20 (90%) | flag 37/39 (95%) / 38/39 (97%) / 37/39 (95%); wait 2/2 (100%) / 2/2 (100%) / 2/2 (100%) |
| two_flags | 外观 | 18/20 (90%) | 17/20 (85%) | 17/20 (85%) | flag 37/39 (95%) / 37/40 (92%) / 35/38 (92%); wait 3/3 (100%) / 3/3 (100%) / 3/3 (100%) |
| two_flags | 合计 | 36/40 (90%) | 36/40 (90%) | 35/40 (88%) | flag 74/78 (95%) / 75/79 (95%) / 72/77 (94%); wait 5/5 (100%) / 5/5 (100%) / 5/5 (100%) |
| flag_then_kick | 布局 | 12/20 (60%) | 11/20 (55%) | 13/20 (65%) | flag 20/20 (100%) / 20/20 (100%) / 20/20 (100%); kick 12/20 (60%) / 11/20 (55%) / 13/20 (65%); wait 2/2 (100%) / 2/2 (100%) / 2/2 (100%) |
| flag_then_kick | 外观 | 14/20 (70%) | 13/20 (65%) | 9/20 (45%) | flag 18/20 (90%) / 19/20 (95%) / 16/20 (80%); kick 14/18 (78%) / 13/19 (68%) / 9/16 (56%); wait 1/1 (100%) / 1/1 (100%) / 1/1 (100%) |
| flag_then_kick | 合计 | 26/40 (65%) | 24/40 (60%) | 22/40 (55%) | flag 38/40 (95%) / 39/40 (98%) / 36/40 (90%); kick 26/38 (68%) / 24/39 (62%) / 22/36 (61%); wait 3/3 (100%) / 3/3 (100%) / 3/3 (100%) |
| course | 布局 | 2/20 (10%) | 6/20 (30%) | 4/20 (20%) | flag 20/24 (83%) / 19/26 (73%) / 19/23 (83%); cross_ramp 13/19 (68%) / 18/19 (95%) / 16/20 (80%); kick 2/10 (20%) / 6/12 (50%) / 4/12 (33%); wait 1/1 (100%) / 1/1 (100%) / 1/1 (100%) |
| course | 外观 | 3/20 (15%) | 10/20 (50%) | 2/20 (10%) | flag 14/24 (58%) / 20/27 (74%) / 16/25 (64%); cross_ramp 13/15 (87%) / 16/17 (94%) / 11/15 (73%); kick 3/8 (38%) / 10/12 (83%) / 2/7 (29%) |
| course | 合计 | 5/40 (12%) | 16/40 (40%) | 6/40 (15%) | flag 34/48 (71%) / 39/53 (74%) / 35/48 (73%); cross_ramp 26/34 (76%) / 34/36 (94%) / 27/35 (77%); kick 5/18 (28%) / 16/24 (67%) / 6/19 (32%); wait 1/1 (100%) / 1/1 (100%) / 1/1 (100%) |
| **总计** | 合计 | **107/160 (67%)** | **115/160 (72%)** | **102/160 (64%)** | |

几点说明：
- 每格 20 个场景，波动大约 ±10 %。
- 同一个种子重跑基本可以复现；推理线程的时序会带来少量差异，比如 v3_final 的 two_flags 外观留出集两次分别是 19/20 和 18/20。
- 模型在驱动帧上的技能和理想 VLA 一致的比例为 88–91 %。

### 5.2 发布模型的选择：v3_final 还是 v4_ft

| | v3_final（已发布） | v4_ft（v3_final 再训 60 分钟） |
|---|---|---|
| 离线：1 patch 内 / 技能准确率（16000 帧） | 0.879 / 0.939 | **0.899 / 0.946** |
| 离线：布局 / 外观留出集，1 patch 内 | 0.884 / 0.874 | 0.902 / 0.897 |
| 闭环：160 个场景 | **107/160** | 102/160 |
| 闭环：非 course / course | **102/120** / 5/40 | 96/120 / **6/40** |

v4_ft 的离线指标在所有切分和模板上都更好，但在闭环里差 5 个场景，主要是外观留出集上的 flag_then_kick（9/20 vs 14/20，其中 4 次是找不到旗子而超时）。验收看的是闭环，所以发布 v3_final。v4_ft 留在 `vla_train/runs/v4_ft`，要换用的话把 `runs/release` 的链接改过去即可。

### 5.3 course 一夜的进展（同样的 40 个 course 留出场景）

| 阶段 | 过坡（模型） | course 完整成功（模型） |
|---|---|---|
| v2_course_n1000（1000 条 course 数据），执行器在修坡道完成判定之前 | 0/32 | 0/40 |
| v2_course_n1000 + 执行器加爬坡记忆和回头点过滤（33fd57a） | 17/33 | 8/40 |
| v3_final（全部 course 数据），执行器同上 | 15/34 | 4/40 |
| v3_final + walk-out v2（075f2ec） | 24/34 | 6/40 |
| **v3_final + walk-out v3（0a81647，最终）** | **26/34** | **5/40** |

过坡已经接近理想 VLA（94 %）。course 剩下的差距在后面几段：射门、坡道边上摔倒、搜索超时，见 5.5。

### 5.4 oracle（理想 VLA + 执行器）门槛，即数据质量

| 数据集 | 旗子 | 过坡 | 射门 | 结论 |
|---|---|---|---|---|
| vla_v1（3200 条） | 96.6 % | - | 69.3 % | 全部过门槛，射门帧用于训练 |
| vla_v1_course（3200 条） | 86 % | 92 % | 54.8 % | 射门没过 60 % 的门槛，按 Mo 的规则这些射门帧不训练 |
| 最终执行器，course 门槛（40 个种子） | 85 % | 92 % | 63 % | 通过；改执行器之前是 85 / 89 / 66 %，没有退步 |

门槛（旗子 85 %、过坡 80 %、射门 60 %）一次都没改过。

### 5.5 发布模型的失败原因（160 个场景里失败的 53 个）

| 模板 | 失败原因（次数） |
|---|---|
| two_flags（4） | 搜索超时 3，误判到达 1 |
| flag_then_kick（14） | 球踢得太轻 6，射门方向偏 5，没对准 1，搜索超时 2 |
| course（35） | 搜索超时 10，射门方向偏 7，摔倒 6（坡道侧边或坡面上原地转身），障碍接触 4，球踢得太轻 2，阶段超时 2，误入禁区 2，误判到达 2 |

### 5.6 演示

`outputs/demo_run.sh` 已经在 06:26–06:33 跑过一遍，用的是发布模型：

| 目录 | 内容 | 结果 |
|---|---|---|
| `outputs/vla_demo/v3_final/` | 一条命令的默认运行：4 个模板，每个 2 个布局留出场景（种子 1000000、1000001），8 次闭环加 8 个视频共 125 s | single_flag 2/2，two_flags 2/2，flag_then_kick 1/2（1 次射门方向偏），course 0/2（两次都在过坡段搜索超时） |
| `outputs/vla_demo/v3_final_course_layout_s1000002/` | course 布局留出 s1000002 | **完整成功**：旗子 → 过坡 → 旗子 → 射门 |
| `outputs/vla_demo/v3_final_course_appearance_s2000004/` | course 外观留出 s2000004 | **完整成功**：过坡 → 旗子 → 射门 |

这两个 course 场景是从验收评估里模型成功的场景中挑的，用来展示完整的 course。course 的真实成功率是 5/40，见 5.1。

每个视频都把模型在记录下来的决策帧上重新推理了一遍，以此画出热图。重新推理得到的技能和闭环当时记录的完全一致：一条命令的运行共 657 个决策，两个 course 场景各 351 和 313 个，全部一致。

## 6. 已知限制和占位

1. **只在仿真里验证过**。真机上还没跑。下面这些参数是占位值，要等真机实测后替换：
   - 推理延迟：80–250 ms；
   - 里程计误差模型；
   - 相机标定残差；
   - 射门时球检测的噪声；
   - 坡道俯仰阈值；
   - 射门偏差补偿；
   - 曝光、抖动和增强的范围。

   它们在 `configs/*.yaml` 里都标了 `PLACEHOLDER`，共 18 处。真机相机的检查步骤见 `../docs/real_camera_check.md`。
2. **射门前低头找球用的是特权替身**：仿真真值位置加噪声，并且只在球出现在低头画面里时才返回。它不是视觉检测器，上真机前必须换成真实检测。见 `duckrt/oracle_episode.py detector()`。
3. **任务分解是预先给定的**。场景生成器把整句任务拆成子指令序列，词表固定 66 条。VLA 每次只看当前那条子指令，什么时候换到下一条由执行器判定。系统里没有语言模型做开放式任务分解，词表外的指令不能用。
4. **射门是最弱的阶段**：oracle 和模型都在 60–65 % 左右。主要原因是只检测一次球，之后靠里程计；球离得稍远时会踢得太轻。射门前再检测一次的方案试过，结果更差，所以关掉了。course 数据的射门门槛没过（54.8 % < 60 %），这部分射门帧没有用于训练，射门只靠 vla_v1 的数据学。
5. **course 是最难的模板**。四段任务的失败会累积，理想 VLA 自己也只有 40 %（16/40） 的成功率。模型的主要失败有三类：
   - 走下一段时，模型给的点贴着坡道侧边，机器人踩到坡沿摔倒；
   - 找不到目标，搜索超时；
   - 碰到障碍物。
6. **过坡道的完成判定依赖执行器的状态**。坡道两端长得一样，没有记忆的 VLA 分不清自己在坡前还是坡后。所以执行器记住爬坡的位置，过滤指回坡道方向的点，并在过坡后用里程计判定完成（walk-out）。这些逻辑都在执行器里，不在模型里。
7. **模型受训练算力限制**。发布模型 v3_final 只训了 35 分钟，消融实验显示训练步数才是主要杠杆，再加数据不提高指标。在它基础上再训 60 分钟得到 v4_ft，离线更好，但闭环没有更好，见 5.2。
8. 理想 VLA 用了特权信息（路径和可见性），只用来做标签和闭环对照，不在推理链里。
9. **course 数据集的审计有两项没通过**（`outputs/datasets/vla_v1_course/audit/audit.md`）：
   - **A2：362 万帧里有 1 帧不一致。**存成 float32 的 target_uv 恰好落在 patch 边界上（v = 195.5）。存的是第 13 行、偏移 0.9999998，重新编码得到第 14 行、偏移 0，其实是同一个像素（差 3e-6 px），对训练没有影响。
   - **A5：按标准抽样 192 帧重新渲染分割图，其中 5 帧标签像素既不是地面也不是球**（2.6 %，门槛 2 %；vla_v1 是 2/196）。4 帧在坡道护栏上，1 帧在球门背板上，全部靠近画面边缘。
     - 其中 4 帧的相机滚转有 5–17°。审计的重渲染相机不带滚转，离画面中心约 100 px 处会偏 8–30 px，所以这 4 帧主要是审计方法本身的限制，不是标签错。
     - 剩下 1 帧滚转只有 0.15°，是紧贴护栏的真实边缘情况。
     - 录制时每个标签都用真实分割图检查过（3×3 窗口内多数是可走地面）。
     - 门槛和判定逻辑都没改。建议之后让 A5 的重渲染相机带上完整姿态，再重新审计。

## 7. 文件位置

| 内容 | 位置（相对 `~/Microduck-build-tutorial-main`） | 进 git |
|---|---|---|
| 发布模型 | `vla_train/runs/release/` 链接到 `v3_final`：<br>• `model.pt`（只含头部权重和元数据）<br>• `vla.onnx`（98.5 MB，冻结编码器也在里面）<br>• `text_table.npz`（66 条子指令的 CLIP 向量 + 技能掩码） | 否 |
| 其他模型 | `vla_train/runs/{final, v2_course_n1000, v3_final, v4_ft, ablations_eq}` | 否 |
| 数据集：非 course | `data_collect_sim/outputs/datasets/vla_v1`（3200 条，21 GB）：<br>• `export/`：训练表、`contract.json`、`stats.json`<br>• `audit/audit.md` | 否 |
| 数据集：course | `data_collect_sim/outputs/datasets/vla_v1_course`（3200 条，54 GB）：<br>• `export/`<br>• `audit/audit.md` | 否 |
| 闭环结果 | `data_collect_sim/outputs/vla_eval/accept_<run>_<split>/`（`report.md`、`report.json`、每个 episode 的录制） | 否 |
| 演示 | `data_collect_sim/outputs/vla_demo/<run>/`（`README.md`、`videos/*.mp4`） | 否 |
| 报告 | 都在 `data_collect_sim/` 下：<br>• `ACCEPTANCE.md`（本文）<br>• `OVERNIGHT_REPORT.md`（两晚的过程记录）<br>• `NOTES.md` | 是 |
| 代码 | • 运行时：`data_collect_sim/duckrt/`<br>• 脚本：`data_collect_sim/scripts/`<br>• 配置：`data_collect_sim/configs/`<br>• 模型：`vla_train/` | 是 |
