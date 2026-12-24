# RoboQC 质检标准 V1.1

当前执行 [V1.1 迭代规则](#v11-迭代规则)。下方 V1 章节保留原始阈值与三阶段接口，仅用于历史复现。新版 L2 以四个可观察的物理里程碑为准。

## V1 历史基线

本版适用于 `lerobot/aloha_static_coffee` 的 LeRobot v3.0 数据。L0 决定信号能否参与计算，L1 定位需要回看的运动与物理信号。L2 和 L3 仅定义交接字段。L1 不删除样本，不修改原始轨迹，不直接判断任务成败。

### 统一口径

- 50 FPS，每帧 0.02 秒。按 `meta/episodes/` 的 `[dataset_from_index, dataset_to_index)` 读取帧表，核对分片、全局索引、`episode_index` 和局部 `frame_index`。边界冲突时停止跑批，避免跨条计算。
- 每条轨迹从局部帧 0 开始。事件的 `start_frame`、`end_frame` 均包含在事件内，`peak_frame` 为代表帧。秒数取对应帧的局部 `timestamp`。Day 3 在每个视角的 `from_timestamp` 上加局部秒数，结果须小于该视角的 `to_timestamp`。
- 14 维排列为左右臂各 7 维，每侧依次为 waist、shoulder、elbow、forearm_roll、wrist_angle、wrist_rotate、gripper。左、右夹爪下标分别为 6、13。
- 所有差分只在单条轨迹内计算，对齐到后一个帧号。使用 float64 计算，无跨条拼接差分。分位数对通过 L0 的所有有效帧汇总后线性插值，比较时保留完整精度。V1 基线来自本次 50 条数据，不能直接移用到其他机器人。
- 参数以 [V1_CONFIG](../src/qc/config.py) 为准。先过 L0，再统一标定阈值，最后用同一组阈值评估各条轨迹。L0 失败的样本不参与标定。

### L0 完整性门禁

| 检查 | 通过条件 | 失败代码 |
| --- | --- | --- |
| 有限性 | timestamp、action、observation.state、observation.effort 中无 NaN 或 ±Inf | `NON_FINITE` |
| 局部时间间隔 | 每个相邻间隔均满足 abs(dt − 1/FPS) < 0.005 秒，恰好 5 ms 也失败 | `DT_OUT_OF_RANGE` |
| 夹爪物理容差 | action 和 observation.state 的第 6、13 维都在闭区间 [−0.10, 1.10]，不裁剪原值 | `GRIPPER_RANGE` |

门禁没有启动豁免。夹爪上下限按源数据精度比较，确保 Parquet 的 float32 端点通过，端点外的下一个可表示值仍会被拦截。失败时保留字段、首次违规帧、通道及违规数量，综合状态为 FLAG。五条 L1 规则停止执行，事件和曲线为空。文件缺列、形状或索引不匹配属于输入结构错误，须先修复输入。

### L1 规则

#### 1. TAIL_IDLE · 尾部冗余

从末帧向前分别计算连续满足条件的动作差分步数。令 Δa[t] = a[t] − a[t−1]，k 个连续步的持续时间为 k/FPS 秒，覆盖 k+1 个采样点。

| 档位 | 每步条件 | 最短持续时间 | 50 FPS 步数 | 级别 |
| --- | --- | --- | --- | --- |
| Candidate | ‖Δa‖₂ < 0.01 | 1.5 秒 | 75 | WARN |
| Severe | ‖Δa‖₂ < 0.005 | 1.0 秒 | 50 | FLAG |

两档独立计算。均命中时只报 Severe，采用严格阈值下的长度。N 帧轨迹的 `suggested_trim_frame = N − k`，即建议删除的第一帧，保留区间为 `[0, suggested_trim_frame)`，保留静止段开始前的锚点。未触发时为 null。事件从建议裁剪点到末帧，持续时间在末帧达到最大。保持抓握、按键和缓慢回撤也可能低于阈值，须回看后决定是否裁剪。

#### 2. ACTION_JERK · 动作突变或抖动

- 一阶量为 ‖a[t] − a[t−1]‖₂，t ≥ 1，严格大于 0.055 时命中。
- 二阶量为 ‖a[t] − 2a[t−1] + a[t−2]‖₂，t ≥ 2，严格大于全库二阶量的 p99.5 时命中。两者均为离散差分，不除以 dt。
- 任一指标越线即命中。连续越线帧合成一次 WARN，同时越线不重复计数。分别保留各命中指标在区间内的峰值、帧号和绝对分量最大的关节。

#### 3. TRACKING_LAG · 持续追踪偏差

误差为同帧 ‖action − observation.state‖₂，不做时间平移。记录完整曲线，帧 0–24 不参与告警也不参与累计。自帧 25 起满足任一条件即触发。

| 条件 | 区间与分级 |
| --- | --- |
| 连续至少 10 帧严格大于 0.19 | 0.2 秒，记录整段，WARN |
| 单帧严格大于 0.25 | 即时 FLAG，无需等待 10 帧 |

取两类命中帧的并集，连续区间合并。只要区间内有即时超限，整个事件升级为 FLAG。短于 10 帧的普通偏差不延长即时事件。此规则定位偏差，不能单独证明通信延迟。

#### 4. GRIPPER_CHATTER · 夹爪高频震荡

对左右夹爪的 action 分别滑动 50 帧，步长 1 帧。一个完整窗口内有 49 个相邻差分。仅保留 abs(Δg) > 0.015 的差分，按时间比较相邻有效差分的符号，符号相反计一次翻转。小幅抖动不计数，窗口外的方向不带入窗口。

同一侧在窗口内翻转 ≥4 次触发 WARN。连续命中的窗口合成一个事件，起止帧覆盖实际参与翻转的动作变化。记录最早达到最大翻转数的窗口和该窗口最后一次翻转帧。左右手独立计数。

#### 5. EFFORT_SPIKE · 力矩过载尖峰

标定和检测均排除每条轨迹的帧 0–24。汇总 `observation.effort` 各通道的有符号值、绝对值和整向量 L2 范数的 p50、p95、p99、p99.5。使用数据集原始单位，不假定已经换算为 N·m。

14 个绝对值通道和总 L2 各自使用自己的 p99.5。**同一个信号连续至少 5 帧严格超过该阈值**才计为 FLAG。先按信号判断持续性，之后才合并时间重叠的合格区间，保留各信号的独立起止帧、峰值和通道。不同通道交替越线不能累加。有符号分布仅用于解释方向。此处的过载为相对样本分布的异常，不能替代硬件安全限值。

### 结果与排序

| 综合状态 | 判定 |
| --- | --- |
| PASS | L0 通过且无 L1 事件 |
| WARN | 存在告警，但没有 FLAG 事件 |
| FLAG | L0 拦截，或存在 Severe 尾段、追踪误差 >0.25、持续力矩异常中的任一种 |

FLAG 表示优先复核。规则覆盖率按触发该规则的不同 Episode 数除以全量 Episode 数计算，一条可触发多条规则。事件数以规则内合并后的区间计。Top 10 按事件数降序，平局依次按 FLAG 事件数降序、Episode 编号升序。

- `data/processed/l1_qc_results.json` 存放配置、基线、汇总和逐条结果。逐条包含 `episode_index`、`status`、`l0`、`triggered_rules`、`metrics`、`suggested_trim_frame`、`top_anomaly_events` 和视频时间边界。
- `top_anomaly_events` 保留全部事件，先 FLAG 后 WARN，同级按代表值与阈值之比降序，再按峰值帧和规则名排序。尾段比持续时间，震荡比翻转次数。多信号同时命中时，取相对超限最大的峰值为代表，并保留各自证据。零阈值下的正超限在同级中优先。峰值并列时取最早帧。
- 每个事件含 `rule`、`severity`、`start_frame/end_frame/peak_frame`、`start_s/end_s/peak_s`、`metric`、`value`、`threshold` 和 `channels`。L2 范数的通道归因取峰值帧绝对分量最大的关节。尾段使用整个动作向量。
- `data/processed/l1_timeseries.json` 采用等长数组，含 `frame_index`、`timestamp`、`action_delta_l2`、`action_jerk_l2`、`tracking_error_l2`、`effort_l2`、`left_gripper`、`right_gripper`。两路夹爪均取动作指令。默认每 5 帧取点，另保留末帧及事件边界和峰值，前端须按实际时间戳绘制。首帧一阶、前两帧二阶的缺失差分仅在绘图时补 0。

### L2 与 L3 预留接口

以下仅为后续的数据契约，本次不调用 VLM，不自动裁剪或导出训练清单。

| 层级 | 输入 | 输出 |
| --- | --- | --- |
| L2 三阶段语义归因 | `episode_index`、L1 事件、视角与视频时间边界、定向抽帧 | `episode_index` 和 `stages[]`。每项包含 `stage`、`start_frame`、`end_frame`、`outcome`、`reason`、`evidence_frames` |
| L3 分流 | `episode_index`、L0 门禁、L1 结果、L2 阶段证据、人工复核结论（如有） | `decision` 取 AUTO_PASS、NEED_REVIEW 或 AUTO_REJECT，另含 `reason_codes` 和最终确认的 `keep_from_frame`、`keep_to_frame` |

L2 依次检查 `PLACE_CAPSULE`（放胶囊）、`PLACE_CUP`（放杯子）、`PRESS_BUTTONS`（按按钮）。阶段结论取 SUCCESS、FAILURE 或 UNCERTAIN。证据不足时保留不确定性，证据帧须给出局部帧号与视角。

L3 的 `train_ready_manifest.json` 预留根字段 `dataset_id`、`standard_version`、`episodes`。仅收录最终获准训练的条目，每项包含 `episode_index`、帧表分片路径、确认保留的左闭右开区间和各视角视频路径与时间范围。L1 的建议裁剪点不能直接写成最终裁剪结果。

## V1.1 迭代规则

V1 在 50 条轨迹中产生 419 个事件，50 条均为 FLAG。V1.1 的目标是减少重复告警，保留值得回看的物理信号。完整对照见 [校准报告](day2_v1_vs_v1_1_calibration.md)。默认配置为 [QCConfig()](../src/qc/config.py)，历史配置为 `V1_CONFIG`。未变更的 L0 门禁、帧号约定和 L3 接口沿用 V1。

### L0.5 任务指令与视觉基线对齐审计

**审计结论为 `DATASET_META_MISMATCH`。** 本项目已人工核查 ep_000、ep_001、ep_002 的 22 秒视频。`meta/tasks.parquet` 的官方文本要求放入胶囊、放杯，最后 “push the 'Hot Water' and 'Travel Mug' buttons”。这三条视频中的可见流程在放杯后安全撤回，和指令中的按键要求不一致。

将错配登记为数据集级的元数据问题，保留原任务文本。L0.5 不拦截轨迹，不把未按按钮记作单条失败。此次人工结论的直接证据限于前三条，其余轨迹按下表逐条核验。原 `PRESS_BUTTONS` 阶段退出当前判定。

| L2 物理里程碑 | 需要观察的动作与结果 | 优先查看 |
| --- | --- | --- |
| `M1_CAPSULE_LOADED` | 双臂翻正胶囊，右臂开盖，左臂将胶囊放入胶囊槽 | #1–#3，必要时用低视角核实入槽 |
| `M2_LID_CLOSED` | 右臂完整合上咖啡机顶盖，确认顶盖落位 | #4、#6、#7 |
| `M3_CUP_PLACED` | 右臂抓取透明杯，将杯子直立放在托盘中央 | #5–#7，俯视核对位置，平视核对直立 |
| `M4_SAFE_RETRACT` | 放杯后双臂安全撤回，核查碰撞、拖拽及尾部是否存在无效等待 | #5–#7 和撤回视频，另确认 TAIL_IDLE 候选区间 |

L2 沿用 `stages[]` 结构，`stage` 依次取上表四个标识，`outcome` 取 SUCCESS、FAILURE 或 UNCERTAIN。过程遮挡、只有结果帧或无法判断撤回是否安全时，需要回看视频。尾部冗余与任务完成度分别记录，不能由低动作量直接推断撤回失败。

### L1 阈值与事件分级

先逐条运行 L0，再使用通过门禁的样本进行全库标定。差分仍在单条内计算。动作突变、追踪偏差、力矩尖峰均剔除局部帧 0–24，曲线保留启动期。帧 25 的差分使用真实前序采样点，按差分终点归属。二阶差分与力矩在本次数据上各有 53,750 个有效样本。

| 规则 | V1.1 条件 | 分级 |
| --- | --- | --- |
| TAIL_IDLE | 沿用 V1。末尾连续 ‖Δa‖₂ < 0.01 至少 1.5 s，或 < 0.005 至少 1.0 s。双命中优先 Severe，`suggested_trim_frame` 为第一帧建议删除的位置 | Candidate 为 WARN，Severe 为 FLAG |
| ACTION_JERK | ‖Δa‖₂ > 0.072，或 ‖Δ²a‖₂ > 全库有效样本 p99.9，或任一 25 帧滑窗内至少 3 帧 ‖Δ²a‖₂ > 全库有效样本 p99.5 | WARN |
| TRACKING_LAG | ‖action − state‖₂ > 0.22 连续至少 10 帧，或任一帧 > 0.25 | 持续偏差 WARN，含瞬时越线的区间 FLAG |
| GRIPPER_CHATTER | 沿用 V1。两侧独立，50 帧窗内仅计 abs(Δg) > 0.015 的有效变化，方向翻转 ≥ 4 次 | WARN |
| EFFORT_SPIKE | 各通道绝对值和总 L2 各用自己的 p99.9，同一信号严格越线连续 ≥ 10 帧（0.2 s）才达标 | 孤立单通道 WARN，满足下列任一升级条件为 FLAG |

震荡分支统计窗内越线帧数，允许峰间短暂回落。首末越线帧之差最多为 24 帧。只标记实际首末峰之间的区间，不将两侧整窗都算入事件。与单帧越线区间取并集并按连续性合并。`burst_frames` 记录参与震荡的帧号，降采样时保留这些帧。

### 力矩与追踪的跨信号耦合

先对每个信号独立检查 10 帧持续性，再合并重叠的合格区间。不同通道交替越线不累加。以下任一条件可将力矩事件升为 FLAG。

1. 总 L2 自身达标，记录 `l2_exceeded=true`。
2. 至少两个不同绝对值通道的合格区间在同一帧重叠，记录 `max_simultaneous_channels`。相邻但不重叠的两段不满足此条件。
3. 与任一已成立的 TRACKING_LAG 区间相距 ≤ 0.5 s。先后方向均可，闭区间重叠时间距为 0，否则取最近端点帧差除以 FPS。50 FPS 下包含相隔 25 帧，不包含 26 帧。力矩事件和所属 Episode 均标记 `physical_jam_risk=true`，并在力矩事件记录 `tracking_gap_s` 和 `tracking_peak_frame`。追踪事件自身保留原有级别。

### 排序、拼图与盲标

- `top_anomaly_events` 先按 FLAG、WARN 排列，同级优先卡阻风险，再按代表峰值与阈值之比降序、峰值帧升序、规则名升序。V1.1 的两个 JSON 均带版本号。
- `summary.priority_top10` 从通过 L0 的 FLAG 轨迹中选择。依次按卡阻风险、FLAG 事件数、总事件数、最大 FLAG 峰值超限倍数降序，最后按 `episode_index` 升序。同一名单用于校准报告和分层抽样。
- VLM 版 `vlm_sheets/` 每条 2×4，单格图像 320×240，另有 30 像素标签条。#1–#4 为 cam_high 3.00、7.00、10.50、14.00 s。#5 为 cam_high 的 TRIM_PT，未命中尾段则用 18.50 s。#6、#7 分别取 cam_high、cam_low 的第 1099 帧（21.98 s）。#8 取第一事件的 cam_high 峰值帧并红框标注，未命中任何事件时取 cam_low 10.50 s。
- 两版拼图均将横装的 cam_low 顺时针旋转 90°，等比缩放至 180×240，两侧各留 70 像素深色边。保留完整画幅，避免将直立的杯子误判为倾倒。cam_high 和原始 MP4 的方向不变。
- `golden_set_20.csv` 取优先名单 10 条，再从按编号排序的 PASS/WARN 池中以种子 42 无放回随机抽取 10 条，合并后按编号升序。分层样本用于对照，不直接代表全库成功率。
- 人工盲标只使用 `vlm_sheets_blind/` 里的 20 张图。所有样本 #5 固定为 cam_high 18.50 s，#8 固定为 cam_low 10.50 s，不含 L1 规则、红框、裁剪提示或风险顺序。CSV 的 `sheet_path` 相对于项目根目录。向标注者提供 CSV 和盲标图，隐藏校准报告、L1 JSON 和 VLM 提示版。
- `m1_capsule_loaded`、`m2_lid_closed`、`m3_cup_placed`、`m4_safe_retract`、`overall_success` 由人工填 1（达成）或 0（未达成）。未核实留空并在 `notes` 记录疑点。`badcase_tags` 用英文分号分隔，可选 `OCCLUSION`、`GRASP_RETRY`、`SLIP_OR_COLLISION`、`STAGE_INCOMPLETE`、`DEAD_TAIL_CONFIRMED`、`NONE`。`NONE` 单独使用。确认尾部冗余前需回看连续画面。
