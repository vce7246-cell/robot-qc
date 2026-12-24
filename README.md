<p align="center">
  <img src="web/public/roboqc.svg" width="68" alt="RoboQC">
</p>

# RoboQC · 具身遥操数据质检工作台

**用运动信号定位异常，用双视角证据核验任务结果，让审核员把可追溯的示范片段交给训练团队。**

[Live Demo](待替换Vercel链接) · [产品需求 PRD](docs/PRD_RoboQC.md) · [Badcase 与评测复盘](docs/Badcase_and_Eval_Report.md) · [实机验收](docs/day4_acceptance.md) · [本地运行与部署](web/README.md)

> 在线演示链接待发布。仓库已包含可独立运行的 50 条真实轨迹快照，浏览工作台无需模型密钥或原始数据。

![RoboQC 工作台实机截图，EP_004 视频、动作波形、裁剪区间和人工仲裁](docs/day4_screenshots/workbench.jpg)

*EP_004 的右腕在 10.84 秒出现追踪偏差，20.32 秒之后有 84 帧可裁。工作台可以分别处理“是否保留这条示范”和“保留到哪一帧”。*

## 从一杯咖啡开始

[EP_016](web/public/assets/vlm_roi_v2/ep_016.jpg) 动作顺畅，L1 检查为 PASS。放大平视图，托盘中央的排水孔却露在杯底左边。RoboQC 把这条明显偏心的轨迹拦在训练清单之外。

这套 MVP 在 [LeRobot ALOHA Static Coffee](https://huggingface.co/datasets/lerobot/aloha_static_coffee/tree/b144896feb1f37398a862927b22cd3abdf005a6b) 上完成了从 v3.0 分片读取、信号筛查、视觉归因，到人工复核和训练清单导出的完整流程。

| 实测范围 | 关键结果 | 证据 |
| --- | --- | --- |
| 50 条 · 55,000 帧 · 四路相机 | L0 全部通过。抽查发现“按按钮”指令与录像终点错配 | [数据画像](docs/day1_data_profile.md) · [质检标准](docs/qc_standard_v1.md) |
| L1 · V1 → V1.1 | FLAG **100% → 26%**，事件 **419 → 85**，减少 79.7% | [规则校准](docs/day2_v1_vs_v1_1_calibration.md) |
| L2 · 同一组 20 条人工盲标 | Accuracy **45% → 65% → 90%**，M3 **35% → 60% → 85%** | [三代评测](docs/day3_v1_v2_v2_1_evolution.md) |
| L3 · Golden Set 严格策略 | 自动误放行 **0**、误拒绝 **0**。2 条自动通过、18 条送审、0 条自动拒绝 | [逐条错题](docs/day3_vlm_eval_v2_1.md) |
| 全量 V2.1 | **167,482 Token**，5 条确认可裁 **463 帧**，即 9.26 秒 | [全量报告](docs/day3_full_50_report.md) |
| 回归与交付 | **145** 项 Python 测试、**6** 项前端测试通过。50 个视频、100 张图、3 份 JSON，共 **33.94 MB** | [验收清单](docs/day4_acceptance.md) |

### 两种训练目标，两种分流结果

| 全量 50 条 · 无人工覆盖 | 自动通过 | 待复核 | 自动拒绝 | 入库率 | 复核压缩率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **A · Strict Geometric** 默认要求杯底居中 | 8 | 41 | 1 | 16% | 18% |
| **B · Functional Pass** 有条件容许轻微偏心 | 26 | 23 | 1 | 52% | 54% |

模式 B 只放宽 L0 通过、无 L1 FLAG、无尾段候选且 M1/M2/M4 通过的轻微偏心。新增放行的 18 条中，5 条有严格人工标签，均未通过该标准。其余 13 条尚无人工真值。功能可用性仍需接液实验验证。

**数据边界**　20 条 Golden Set 是高风险分层校准集，30 条 Holdout 只报告预测分布。压缩率为无需继续复核的条数占比，尚未测量人工工时或下游训练收益。

## 本地一键运行

从仓库根目录使用 Node.js 24，在 PowerShell 7 或常用 Unix Shell 执行以下命令。Windows PowerShell 5.1 可将 `&&` 两侧命令分开执行。

```sh
npm --prefix web ci && npm --prefix web run dev
```

在终端提示的地址打开工作台。先点 **EP_004** 查看裁剪区间，再切换 **EP_024** 和两种策略，最后用 **EP_015** 检查右爪间隙。点击波形可跳转，点击异常卡片可从峰值前 0.5 秒回放。

人工通过或驳回优先于策略。裁决、标签和备注只保存在当前站点的浏览器 `localStorage`。导出 `train_ready_manifest.json` 会保存所有最终通过样本的编号、帧区间、裁剪量、来源、质量分和备注。筛选队列不会缩小导出范围。

## 五级质检如何分工

```mermaid
flowchart LR
    A["L0 · 完整性<br/>边界、时间、夹爪"] --> B["L0.5 · 任务审计<br/>指令与录像对齐"]
    B --> C["L1 · 五条规则<br/>异常帧与尾段"]
    C --> D["L2 · 双图归因<br/>四里程碑与杯底"]
    D --> E["L3 · 分流<br/>策略与人工裁决"]
    E --> F["训练清单<br/>有效帧区间"]
```

L0 拦截不合格数据。L1 通过的轨迹也进入 L2。全局拼图检查过程，末帧原像素 ROI 检查杯底与夹爪。L3 只将通过样本写入清单，原始视频保持不变。

| 可直接查看的证据 | 适合验证的问题 |
| --- | --- |
| [EP_016 双视角](web/public/assets/vlm_roi_v2/ep_016.jpg) · [EP_024 双视角](web/public/assets/vlm_roi_v2/ep_024.jpg) | 杯底贴边和轻微偏心怎样区分？ |
| [EP_015 工作台特写](docs/day4_screenshots/roi.jpg) | 为什么需要原像素平视图？ |
| [EP_004 全局拼图](web/public/assets/vlm_sheets/ep_004.jpg) | 如何核对尾段低动作与任务完成状态？ |
| [Holdout 和双策略](docs/day4_screenshots/cases.jpg) · [机器可读摘要](web/public/assets/eval_summary.json) | 入库率变化来自哪些样本？ |

![校准看板实机截图，L1 阈值、三代 Prompt、留出组和策略对照](docs/day4_screenshots/evaluation.jpg)

## 构建与复现

静态工作台使用 React、TypeScript、Vite、Tailwind CSS、Recharts 和 Lucide。以下命令检查快照、测试两种策略并预览生产版本。

```sh
npm --prefix web test
npm --prefix web run build
npm --prefix web run preview
```

在 Vercel 中以 `web` 为根目录，选择 Vite，构建命令为 `npm run build`，产物目录为 `dist`。独立交付 `web/` 时使用其自身作为根目录。详见[部署说明](web/README.md)。

<details>
<summary>Python 回归与原始数据复跑</summary>

在仓库根目录使用 PowerShell。回归测试无需下载原片或调用模型。项目直接依赖见 [requirements.txt](requirements.txt)，不需要安装 PyTorch 或完整 LeRobot。

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

若需要从原始数据重建，请在单独的工作副本中执行以下步骤。`02` 的授权参数会允许下载约 1.56 GB 的原始视频。`01` 会缓存元数据，`02` 读取固定提交 `b144896feb1f37398a862927b22cd3abdf005a6b` 的 `meta/info.json`。若上游主分支已变更，需先将该提交的元数据缓存到本机。

```powershell
.\.venv\Scripts\python.exe scripts/01_probe_candidates.py
.\.venv\Scripts\python.exe scripts/02_sample_inspect.py --allow-large-videos
.\.venv\Scripts\python.exe scripts/03_run_l1_qc.py
.\.venv\Scripts\python.exe scripts/04_build_vlm_sheets.py
.\.venv\Scripts\python.exe scripts/04b_build_roi_crops.py
.\.venv\Scripts\python.exe scripts/05_run_l2_and_triage.py --scope golden --prompt-version v2_1 --dry-run
```

ROI 生成使用 Windows 微软雅黑字体与 OpenCV 5 的字体接口。最后一行只验证离线流程，模拟输出不能用于评测。原始人工盲标表和模型缓存不公开。需要独立评测时，使用[盲标与推理说明](docs/day3_usage.md)完成自己的标注，在本机按 [.env.example](.env.example) 配置，显式启动真实请求。真实推理可能产生费用。

[打包脚本](scripts/06_prepare_web_assets.py)需要三代评测、V2.1 真实全量结果、原片与支持 libx264 的 FFmpeg。仅查看和复算已发布的工作台快照可以跳过以上步骤。

</details>

---

[规则实现](src/qc/kinematics_qc.py) · [语义判据](src/qc/prompts.py) · [分流状态机](src/qc/triage.py) · [前端源码](web/src/) · [数据集来源](https://huggingface.co/datasets/lerobot/aloha_static_coffee)
