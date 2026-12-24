# RoboQC Day 3 · 盲标与评测

以下 PowerShell 命令在项目根目录运行。盲标网页和推理程序都使用 Python 标准库，不需要安装新包。

## 人工盲标

先关闭 WPS 或 Excel 里打开的 `golden_set_20.csv`。如果本地服务尚未运行，执行

```powershell
.\.venv\Scripts\python.exe scripts\blind_label_server.py
```

打开 [本地盲标台](http://127.0.0.1:8765/)。只向标注人员提供盲标页面。图片来自 `vlm_sheets_blind/`，服务端拒绝其他路径。点击图片放大，移动鼠标查看细节，再点一次还原。

| 按键 | 操作 |
| --- | --- |
| 1 / 2 / 3 / 4 | 切换胶囊入槽、顶盖闭合、杯子就位、安全撤回。勾选为 1，未勾选为 0 |
| Q / W / E / R / T | 切换遮挡、重复抓取、滑落或碰撞、步骤未完成、确认尾部冗余 |
| A | 四项全通过，标签重置为 NONE，保留备注，保存并前进 |
| Enter | 保存当前判断并前进，四项均通过时整体为 1 |
| ← / → | 切换样本，不将草稿计作完成 |
| Esc | 退出备注输入或还原放大画面 |

备注框内暂停标注快捷键。多选标签以英文分号连接，未选异常时自动保存 NONE。新记录的修改自动保存为草稿，`overall_success` 留空。Enter 或 A 提交后才计入进度。修改已完成记录会自动更新结论。重新打开时定位到第一条未完成记录。文件被占用时页面会提示保留当前选择，关闭占用表格后重试。遇到证据不足请先留备注，核对原视频之后再提交。

## 离线验证

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\05_run_l2_and_triage.py --scope golden --dry-run
```

离线模式跳过凭据和反代，结果只进入 `data/processed/dry_run/`。模拟分流仅用于检查流程，不能用于训练或评估真实质量。`vlm_eval.md` 的实测指标排除 mock 和未完成人工判定的记录。

## 正式推理与缓存评测

**以下带图片的真实调用需要单独启动。** 按 `.env.example` 在本机 `.env` 填写 `VLM_BASE_URL`、`VLM_MODEL` 及反代要求的 `VLM_API_KEY`。支持本机回环地址，使用兼容的 `/v1/chat/completions` 接口。

| 传给 `scripts/05_run_l2_and_triage.py` 的参数 | 行为 |
| --- | --- |
| `--smoke-test` | 单次提交 EP 000 的 VLM 图，无缓存、无重试。打印 HTTP、耗时、Token 与完整 JSON，并核对模型读出的第 8 格相机名、秒数和标记 |
| `--scope golden --prompt-version v1` | 依照盲标表中的编号串行处理，提示词不读取人工答案 |
| `--scope golden --prompt-version v1 --eval-golden` | 先独立确认冒烟测试通过，再运行此命令。模型请求发生超时、HTTP 状态非 200 或结果校验失败时立即停止，不重试。成功后另存完整报告到 `docs/day3_vlm_eval_v1.md` |
| `--scope all --eval-golden` | 处理全库，并对 Golden Set 评测 |
| `--eval-golden` | 仅核对现有真实缓存并重新评测，无需凭据，不调用模型，不改写训练清单 |
| `--eval-golden --video-tokens video_tokens.json` | 提供原视频实测输入 Token 映射，如 `{"1":12000,"2":11800}`，同编号配对后计算实测节省率 |

正式缓存为 `data/processed/vlm_cache/{prompt_version}/ep_XXX.json`。重跑时检查模型、反代、提示词及图像是否匹配。批处理请求间隔 1.5 秒，超时 90 秒。除上述失败即停的 Golden Set 评测外，其他批处理遇到暂时性错误或无效模型 JSON 最多额外重试 3 次。

V1 正式导出位于 `data/processed/`，V2 位于 `data/processed/v2/`。`workbench_bundle.json` 包含当前范围的全部记录，`train_ready_manifest.json` 仅包含 AUTO_PASS。`usable_frame_range` 为局部闭区间，`keep_to_frame` 和 `dataset_to_index` 为不包含的右端点。确认尾段后仍需复核。L0 失败或高置信失败优先拒绝，分数只排序，不改变分流。`vlm_eval.json` 和 `vlm_eval.md` 分开报告实测 Token 节省率与四路每秒一帧的等像素密度估算。

## V2 双图评测

1. 执行 `.\.venv\Scripts\python.exe scripts\04b_build_roi_crops.py`。脚本使用当前 Windows 环境的 OpenCV 5 和微软雅黑，在本地生成 50 张末帧特写，无模型调用。检查 `data/processed/vlm_roi_v2/_sanity_check.jpg` 的 EP 000、006、010、011。
2. 执行 `.\.venv\Scripts\python.exe scripts\05_run_l2_and_triage.py --scope golden --prompt-version v2 --eval-golden`。每条先传全局拼图，再传特写。两图共同参与缓存校验，任一缺失即停止。真实缓存独立写入 `data/processed/vlm_cache/v2/`，报告写入 `docs/day3_vlm_eval_v2.md`。
3. 仅从缓存重算指标时去掉 `--scope golden`。模型给出非 CENTERED 等级却判整体成功时，L3 加入 `cup_alignment_not_centered` 并送人工复核。L0 失败仍优先拦截。
