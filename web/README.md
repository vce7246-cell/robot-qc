# RoboQC · 具身遥操数据质检工作台

单页静态应用，使用 React、TypeScript、Vite、Tailwind CSS 和 Recharts。页面在浏览器内完成分流、仲裁和清单导出。无需 Python 服务、模型密钥或数据库。

## 本地运行

推荐 Node.js 24。首次使用时从仓库根目录运行以下命令。

```powershell
cd web
npm ci
npm run dev
```

以终端显示的 URL 打开，建议使用宽度至少 1280 px 的桌面窗口。需要复现生产版本时，在 `web/` 中执行以下命令。

```powershell
npm run build
npm test
npm run preview -- --host 127.0.0.1 --port 4173
```

预览地址为 [http://127.0.0.1:4173/](http://127.0.0.1:4173/)。请通过 HTTP 访问，页面从同一站点的 `/assets/` 加载资源。

## 资源与部署

`npm run dev` 和 `npm run build` 会先执行 `npm run sync:assets`。完整仓库优先从 `../data/processed/web_assets/` 读取 Day 3 资产，核对轨迹、波形、评测摘要和媒体路径，再同步到 `public/assets/`。只规范化副本中的路径，不写回源数据。

也可以独立交付 `web/`。请保留 `package-lock.json`、`public/roboqc.svg` 和 `public/assets/` 下的 3 份 JSON、50 个 MP4、100 张 JPG。缺少上游目录时，构建会检查并使用这份快照。`node_modules/`、`dist/`、原始视频、模型缓存与 `.env` 均无需提交。

| Vercel 设置 | 值 |
| --- | --- |
| Root Directory | 完整仓库选 `web`，独立前端仓库选 `.` |
| Framework Preset | Vite |
| Node.js | 24.x |
| Install Command | `npm ci` |
| Build Command | `npm run build` |
| Output Directory | `dist` |

按 [Vercel 的 Vite 指南](https://vercel.com/docs/frameworks/frontend/vite) 导入项目，并核对[构建目录设置](https://vercel.com/docs/builds/configure-a-build)。两个视图共用根路径，无需路由重写。发布后，能访问该站点的人也可以读取其中的预览媒体和诊断 JSON。

## 复核与导出

- 初次进入默认打开模式 A 的 EP_004，视频停在 10.50 秒。四个快捷案例会清除筛选并定位到样本。点击波形可跳转到指定时刻，点击 L1 事件会提前 0.5 秒开始回放。
- 预览视频为 20 FPS。界面按 50 FPS 的原始时间轴换算帧号，末帧为第 1099 帧、21.98 秒。原分辨率 ROI 和时序拼图可放大核对。
- 模式 A 沿用严格分流。模式 B 仅额外通过 L0 合格、无 L1 FLAG、无 TAIL_IDLE、M1/M2/M4 通过的 SLIGHT_OFFSET。评测看板展示离线基线，顶部统计跟随当前策略与裁决。
- 人工通过或驳回优先于策略。单独编辑标签、备注或裁剪不锁定策略。恢复 AI 判定会撤销当前条的全部人工修改，清空仲裁会在确认后撤销本数据集的全部人工修改。
- 仲裁、策略和当前样本自动保存在当前浏览器、当前站点的 `localStorage`。更换域名、端口、设备或清空浏览器数据后不会同步。
- 顶部有效总帧数统计全量轨迹扣除确认裁剪的帧。复核压缩率为当前通过和驳回条数之和除以全量条数。
- `train_ready_manifest.json` 导出当前策略下全部通过的样本，队列筛选不限制导出范围。`summary.accepted_frames` 只统计入库帧数。`episodes` 中的 `usable_frame_range` 是从 0 开始的闭区间。`decision_source` 标识 AI 或 HUMAN，`quality_score` 保留原始模型质量分。裁剪仅改变可用帧区间，视频文件保持不变。
