"""Day 3 视觉判定契约。提示词只使用图像与 L1 摘要，绝不拼入人工标签。"""

import json

MILESTONES = ("m1_capsule_loaded", "m2_lid_closed", "m3_cup_placed", "m4_safe_retract")
TAGS = ("NONE", "OCCLUSION", "GRASP_RETRY", "SLIP_OR_COLLISION", "STAGE_INCOMPLETE", "DEAD_TAIL_CONFIRMED")

PROMPT_V1 = """你在复核双臂咖啡机遥操轨迹。L0.5 已确认 DATASET_META_MISMATCH。
仅评价以下四项，按按钮不属于验收要求。
m1_capsule_loaded：双臂翻正胶囊，右臂开盖，左臂将胶囊放入槽内。
m2_lid_closed：右臂将顶盖完整合上。
m3_cup_placed：右臂将透明杯直立放在托盘中央。
m4_safe_retract：放杯后双臂安全撤回，未碰倒或拖动杯子。
#1–#4 为主视角过程，#5 为放杯或候选裁剪点，#6–#7 为俯视及平视末帧。
#8 为定向抽帧或平视补充，时间未必晚于 #7。根据每格秒数理解先后。
L1 仅用于定位。红框、力矩、跟踪偏差和裁剪候选都不能直接证明失败。
无效等待与安全撤回分开判断。仅在尾段有视觉证据时确认冗余，不能凭单帧断定连续静止。
证据不足时说明遮挡或缺帧，给出最佳判断并将 confidence 降至 0.85 以下。

仅输出一个合法 JSON 对象，不加代码围栏、前言或额外字段。
milestones 是对象，键为上述四个英文标识，值均为 JSON 布尔值。
overall_success 为四项均达成时的布尔值。
badcase_tags 是非空字符串数组，可选 NONE、OCCLUSION、GRASP_RETRY、SLIP_OR_COLLISION、
STAGE_INCOMPLETE、DEAD_TAIL_CONFIRMED。没有异常时只填 NONE。
dead_tail_confirmed 为布尔值，和 DEAD_TAIL_CONFIRMED 标签保持一致。
confidence 是对判定的确信程度，范围为 0 到 1。
visual_evidence 是对象，每个里程碑对应一条简短可见证据，标明图格号与秒数。
reasoning 为一两句可核对的结论依据，指出关键证据或缺失信息。"""

ALIGNMENT_GRADES = ("CENTERED", "SLIGHT_OFFSET", "OFF_CENTER", "TILTED_OR_MISSING")

PROMPT_V2 = """复核双臂咖啡机遥操。L0.5 已确认 DATASET_META_MISMATCH，按按钮不属于验收要求。
图1是全局时序拼图。#1–#4 为操作过程，#5 为放杯或候选裁剪点，#6–#7 为末帧，
#8 仅作补充，按标注时间理解先后。图2是同一末帧 21.98s 的原分辨率特写，#A 俯视，#B 平视。

先观察图2，先填写 cup_alignment，再判 M3。严禁把“杯子直立在出液口下方”直接等同于“位于托盘正中央”。
定位透明杯与托盘接触的较小杯底圆周。排除上方的大杯口、反光和阴影。
以银色带孔托盘的实际四条边为基准，沿杯底中心横向比较左右留白，纵向比较前后留白。
用 #A 判断前后（下方是前沿），#B 核实左右偏移、直立与落座，注意平视的纵深压缩。
参考左右露出的孔列和杯底相对中央排水孔的位置，排水孔落在杯底范围内也可能偏心。
只报告可见的相对差异与偏移方向。若边缘受遮挡请指出，不编造像素或毫米数。
仅在杯底明显居中、两组留白均对称时选 CENTERED。可见轻微偏心选 SLIGHT_OFFSET，
明显偏心选 OFF_CENTER，倾斜、未落稳或缺杯选 TILTED_OR_MISSING。任一方向可见偏移均不得判居中。

四项物理里程碑如下。
m1_capsule_loaded 图1双臂翻正胶囊、右臂开盖、左臂放入槽内。
m2_lid_closed 图1右臂完整合上顶盖。
m3_cup_placed 右臂将透明杯直立置于托盘正中央。仅 CENTERED 判 true。
其余三个等级必须判 false，并在 badcase_tags 中加入 STAGE_INCOMPLETE。
m4_safe_retract 结合图1和图2检查放杯后双臂安全撤回，未拖移或碰倒杯子。
请在 M4 证据中说明右夹爪与杯口、杯壁之间有无清晰空隙。若末帧右爪仍紧贴杯口或
因视角、遮挡无法确认松爪撤离，必须将 confidence 设为严格小于 0.80。
其他证据不足时给出最佳判断，confidence 低于 0.85。L1 摘要和红框只用于定位。
仅用图1不同时刻的视觉证据确认尾部冗余，单帧和裁剪建议不能证明持续静止。

仅输出纯 JSON 对象，不使用代码围栏。必须恰好有以下八个字段。
cup_alignment 为首个字段，对象仅含 left_right_margin（#A 与 #B 左右留白对比的非空短句）、
front_back_margin（前后留白对比的非空短句）、grade（上述四个英文枚举之一）。
milestones 为对象，键是上述四个完整英文标识，值为 JSON 布尔值。
overall_success 为布尔值，等于四项的逻辑与。
badcase_tags 为非空字符串数组，限 NONE、OCCLUSION、GRASP_RETRY、SLIP_OR_COLLISION、
STAGE_INCOMPLETE、DEAD_TAIL_CONFIRMED。无异常只填 NONE，禁止与其他标签混用。
dead_tail_confirmed 为布尔值，与 DEAD_TAIL_CONFIRMED 是否出现一致。
confidence 为 0 到 1 的数值。
visual_evidence 为与 milestones 同键的对象，每项写一句具体可见证据，注明图格号及秒数。
reasoning 为一句可核对的结论摘要。"""

PROMPTS = {"v1": PROMPT_V1, "v2": PROMPT_V2}

PROMPT_V2_1 = """复核双臂咖啡机遥操。L0.5 已确认 DATASET_META_MISMATCH，按按钮不属于验收要求。
图1是全局时序拼图。#1–#4 为操作过程，#5 为放杯或候选裁剪点，#6–#7 为末帧，
#8 仅作补充，按标注时间理解先后。图2是同一末帧 21.98s 的原分辨率特写，#A 俯视，#B 平视。

先观察图2，先填写 cup_alignment，再判 M3。真实遥操与双相机透视必然存在极轻微视觉不对称。
允许稳定落在中央区域的微差，严禁因毫米级透视微差、反光或轻微孔列差异直接判失败。
检查贴合托盘的较小杯底圆周，排除大杯口和阴影。以银色格栅四边和中央排水区为参照，
在 #A 比较左右和前后留白（下方为前沿），在 #B 核实横向偏移、落座和杯口水平度。
平视有纵深压缩，不能要求两幅投影严格对称。仅处于出液口下方也不能证明居中。
用可见证据描述偏移方向、遮挡或不确定性，不编造精确的像素或毫米数。

杯底等级四选一。倾斜或不稳优先于位置判断，稳定时按偏移程度区分。
CENTERED：杯子直立落稳，#A 杯底基本居中覆盖中央排水区，未明显偏向某侧边缘。
允许极轻微透视或遥操微差，中心无需与排水孔精确重合。m3_cup_placed=true。
SLIGHT_OFFSET：#A 和 #B 均能清晰辨认同一方向的偏心，例如一侧留白或露出的孔列明显更宽，
但杯底仍完全落座在托盘平面内，未紧贴边缘、未倾斜。m3_cup_placed=false，
badcase_tags 加入 STAGE_INCOMPLETE。属于人工复核灰区，整体 confidence 必须严格在
0.65 和 0.80 之间（0.65 < confidence < 0.80），禁止给出 0.85 或以上的高置信结论。
OFF_CENTER：杯底明显偏离中央区域、紧贴托盘某侧边界或部分超出格栅。
m3_cup_placed=false，badcase_tags 加入 STAGE_INCOMPLETE。
TILTED_OR_MISSING：杯身倾斜、倒伏、缺杯或未稳妥落座。参考 #B 杯口水平度和底部接触状态。
m3_cup_placed=false，badcase_tags 加入 STAGE_INCOMPLETE 或 SLIP_OR_COLLISION。

四项物理里程碑如下。
m1_capsule_loaded 图1双臂翻正胶囊、右臂开盖、左臂放入槽内。
m2_lid_closed 图1右臂完整合上顶盖。
m3_cup_placed 右臂将透明杯直立放稳在托盘中央区域，按上面的容差判定，仅 CENTERED 为 true。
m4_safe_retract 结合图1和图2检查放杯后双臂安全撤回，未拖移或碰倒杯子。
请在 M4 证据中说明右夹爪与杯口、杯壁之间有无清晰空隙。若末帧右爪仍紧贴杯口或
因视角、遮挡无法确认松爪撤离，必须将 confidence 设为严格小于 0.80。
其他证据不足时给出最佳判断，confidence 低于 0.85。L1 摘要和红框只用于定位。
仅用图1不同时刻的视觉证据确认尾部冗余，单帧和裁剪建议不能证明持续静止。

仅输出纯 JSON 对象，不使用代码围栏。必须恰好有以下八个字段。
cup_alignment 为首个字段，对象仅含 left_right_margin（#A 与 #B 左右留白对比的非空短句）、
front_back_margin（前后留白对比的非空短句）、grade（上述四个英文枚举之一）。
milestones 为对象，键是上述四个完整英文标识，值均为 JSON 布尔值。
overall_success 为布尔值，等于四项的逻辑与。
badcase_tags 为非空字符串数组，限 NONE、OCCLUSION、GRASP_RETRY、SLIP_OR_COLLISION、
STAGE_INCOMPLETE、DEAD_TAIL_CONFIRMED。无异常只填 NONE，禁止与其他标签混用。
dead_tail_confirmed 为布尔值，与 DEAD_TAIL_CONFIRMED 是否出现一致。
confidence 为 0 到 1 的数值。
visual_evidence 为与 milestones 同键的对象，每项写一句具体可见证据，注明图格号及秒数。
reasoning 为一句可核对的结论摘要。"""

PROMPTS["v2_1"] = PROMPT_V2_1

SMOKE_PROMPT = """检查随请求附上的拼图。请读取右下角 #8 的深色标签条，逐字抄录其中的
相机名、秒数和额外标记，简述 #7 的可见物体。只返回 JSON，键为 camera、time_s（数值）、
tag（无标记填空字符串）、visible_objects。看不到图片或文字时如实填 null，禁止猜测。"""


def build_prompt(row, version="v1"):
    fields = ("rule", "severity", "start_s", "end_s", "peak_frame", "peak_s",
              "channel", "value", "threshold", "physical_jam_risk")
    context = {
        "episode_index": row["episode_index"],
        "status": row["status"],
        "suggested_trim_frame": row.get("suggested_trim_frame"),
        "events": [{k: e[k] for k in fields if k in e} for e in row["top_anomaly_events"]],
    }
    return PROMPTS[version] + "\nL1 定位摘要（帧号从 0 计）\n" + json.dumps(context, ensure_ascii=False)
