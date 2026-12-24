# 遥操数据集候选对比

## 规模与文件组织

数据集名称链接到 `main` 的 `meta/info.json` 快照。文件数来自仓库清单，未下载任何 Parquet 或视频。

| 数据集 | `codebase_version` | Episode 数 | 总帧数 | FPS | 任务数 | `data/` 下的 Parquet 数 | `videos/` 下的 MP4 数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [lerobot/aloha_static_coffee](https://huggingface.co/datasets/lerobot/aloha_static_coffee/blob/b144896feb1f37398a862927b22cd3abdf005a6b/meta/info.json) | v3.0 | 50 | 55,000 | 50 | 1 | 1 | 4 |
| [lerobot/aloha_mobile_cabinet](https://huggingface.co/datasets/lerobot/aloha_mobile_cabinet/blob/7a752b39f7e69de7e38aee485a6bab07528a061a/meta/info.json) | v3.0 | 85 | 127,500 | 50 | 1 | 1 | 6 |
| [lerobot/berkeley_autolab_ur5](https://huggingface.co/datasets/lerobot/berkeley_autolab_ur5/blob/c4e26a697fc4c04776b0558f83e563d14be0109f/meta/info.json) | v3.0 | 1,000 | 97,939 | 5 | 5 | 1 | 31 |

| 路径模板 | 清单中的文件示例 |
| --- | --- |
| `data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet` | `data/chunk-000/file-000.parquet` |
| `videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4` | `videos/observation.images.cam_high/chunk-000/file-000.mp4` |

三个仓库共用上述命名规则。`{video_key}` 是完整的图像字段名。文件按分块和分片编号，一个文件可包含多个 Episode。

## 任务描述

来源为 `v2.1` 表示该仓库的 `main` 没有任务 JSONL。任务和 Episode 元数据存放在 `meta/tasks.parquet` 和 `meta/episodes/` 下的 Parquet 分片中。历史任务文本未经当前版核对。

来源列链接到 `meta/tasks.jsonl`，末列链接到 `meta/episodes.jsonl`。每份文件最多读取前三条记录。

| 数据集 | 来源 | 任务编号与原文 | 前 3 个 Episode 的任务编号（按顺序） |
| --- | --- | --- | --- |
| aloha_static_coffee | [v2.1](https://huggingface.co/datasets/lerobot/aloha_static_coffee/blob/7da22eb685a613a28bcc58aa0bf7d1094578234a/meta/tasks.jsonl) | `0` Place the coffee capsule inside the capsule container, then place the cup onto the center of the cup tray, then push the 'Hot Water' and 'Travel Mug' buttons. | [0 / 0 / 0](https://huggingface.co/datasets/lerobot/aloha_static_coffee/blob/7da22eb685a613a28bcc58aa0bf7d1094578234a/meta/episodes.jsonl) |
| aloha_mobile_cabinet | [v2.1](https://huggingface.co/datasets/lerobot/aloha_mobile_cabinet/blob/d91337fadf5f9692ead0c89b638cacc4fa29792b/meta/tasks.jsonl) | `0` Open the top cabinet, store the pot inside it then close the cabinet. | [0 / 0 / 0](https://huggingface.co/datasets/lerobot/aloha_mobile_cabinet/blob/d91337fadf5f9692ead0c89b638cacc4fa29792b/meta/episodes.jsonl) |
| berkeley_autolab_ur5 | [v2.1](https://huggingface.co/datasets/lerobot/berkeley_autolab_ur5/blob/6306aa91c00b9b0de28831b7fceaa42b8096bb4f/meta/tasks.jsonl) | `0` sweep the green cloth to the left side of the table<br>`1` put the ranch bottle into the pot<br>`2` pick up the blue cup and put it into the brown cup. | [0 / 0 / 1](https://huggingface.co/datasets/lerobot/berkeley_autolab_ur5/blob/6306aa91c00b9b0de28831b7fceaa42b8096bb4f/meta/episodes.jsonl) |

## 动作与观测状态

字段名按 `names.motors` 中的原始顺序排列，夹爪下标从 0 开始。仅合并维度和字段名完全相同的项。

| 数据集 | 特征 | `shape` | `names.motors` | 夹爪通道（下标） |
| --- | --- | --- | --- | --- |
| aloha_static_coffee<br>aloha_mobile_cabinet | `action`、`observation.state` | `[14]` | `left_waist`、`left_shoulder`、`left_elbow`、`left_forearm_roll`、`left_wrist_angle`、`left_wrist_rotate`、`left_gripper`、`right_waist`、`right_shoulder`、`right_elbow`、`right_forearm_roll`、`right_wrist_angle`、`right_wrist_rotate`、`right_gripper` | `left_gripper`（6）<br>`right_gripper`（13） |
| berkeley_autolab_ur5 | `action` | `[7]` | `motor_0`、`motor_1`、`motor_2`、`motor_3`、`motor_4`、`motor_5`、`motor_6` | 未明确标注 |
| berkeley_autolab_ur5 | `observation.state` | `[8]` | `motor_0`、`motor_1`、`motor_2`、`motor_3`、`motor_4`、`motor_5`、`motor_6`、`motor_7` | 未明确标注 |

## 相机视角

按 `observation.images.*` 字段计数。分辨率以像素表示，文件数按各视角的 MP4 路径统计。

| 数据集 | 视角数 | 图像字段 · 宽 × 高 · MP4 分片数 |
| --- | --- | --- |
| aloha_static_coffee | 4 | `observation.images.cam_high` · 640 × 480 · 1 个文件<br>`observation.images.cam_left_wrist` · 640 × 480 · 1 个文件<br>`observation.images.cam_low` · 640 × 480 · 1 个文件<br>`observation.images.cam_right_wrist` · 640 × 480 · 1 个文件 |
| aloha_mobile_cabinet | 3 | `observation.images.cam_high` · 640 × 480 · 2 个文件<br>`observation.images.cam_left_wrist` · 640 × 480 · 2 个文件<br>`observation.images.cam_right_wrist` · 640 × 480 · 2 个文件 |
| berkeley_autolab_ur5 | 3 | `observation.images.image_with_depth` · 640 × 480 · 26 个文件<br>`observation.images.image` · 640 × 480 · 4 个文件<br>`observation.images.hand_image` · 640 × 480 · 1 个文件 |
