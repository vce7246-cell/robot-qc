"""检查 LeRobot v3.0 静态咖啡数据集，复用 01_probe_candidates 缓存的 meta/info.json。"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
REPO = "lerobot/aloha_static_coffee"
REVISION = "b144896feb1f37398a862927b22cd3abdf005a6b"
RAW = ROOT / "data/raw/aloha_static_coffee"
PREVIEWS = ROOT / "data/processed/sample_previews"
CLIPS = ROOT / "data/processed/sample_clips"
REPORT = ROOT / "docs/day1_data_profile.md"
TASKS = "meta/tasks.parquet"
DATA = "data/chunk-000/file-000.parquet"
CAMERAS = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")
VIDEOS = {
    cam: f"videos/observation.images.{cam}/chunk-000/file-000.mp4"
    for cam in CAMERAS
}
VIDEO_LIMIT = 500_000_000
FPS = 50


def check(condition, message):
    if not np.all(condition):
        raise ValueError(message)


def inventory():
    snapshot = HfApi(token=False).dataset_info(REPO, revision=REVISION, files_metadata=True)
    entries = {file.rfilename: file for file in snapshot.siblings}
    episodes = sorted(
        name for name in entries
        if name.startswith("meta/episodes/") and name.endswith(".parquet")
    )
    if not episodes:
        raise ValueError("没有找到 v3.0 Episode 元数据分片")
    files = [TASKS, *episodes, DATA, *VIDEOS.values()]
    sizes = {name: entries[name].size for name in files}
    print(f"{REPO} @ {snapshot.sha}")
    for name, size in sizes.items():
        print(f"{name:<62} {size:>13,} bytes  {size / 1e6:>11.6f} MB")
    video_bytes = sum(sizes[name] for name in VIDEOS.values())
    print(f"4 MP4: {video_bytes:,} bytes ({video_bytes / 1e6:.6f} MB)")
    print(f"Total: {sum(sizes.values()):,} bytes", flush=True)
    return [entries[name] for name in files], video_bytes


def fetch(entry):
    name = entry.rfilename
    path = RAW / name
    if not path.exists() or path.stat().st_size != entry.size:
        print(f"Downloading {name}", flush=True)
        hf_hub_download(
            REPO, name, repo_type="dataset", revision=REVISION, local_dir=RAW, token=False
        )
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if path.stat().st_size != entry.size or digest.hexdigest() != entry.lfs.sha256:
        raise ValueError(f"File verification failed: {name}")
    print(f"Verified {name}", flush=True)


def read_tables(files):
    # 复用 01_probe_candidates.py 已缓存的同一提交，避免另行拉取文件。
    info_path = hf_hub_download(
        REPO, "meta/info.json", repo_type="dataset", revision=REVISION, local_files_only=True
    )
    info = json.loads(Path(info_path).read_text(encoding="utf-8"))
    check(info["codebase_version"] == "v3.0" and info["fps"] == FPS, "Unexpected dataset spec")
    features = info["features"]
    names = features["action"]["names"]["motors"]
    check(names == features["observation.state"]["names"]["motors"], "Motor order mismatch")
    check(len(names) == 14 and names[6::7] == ["left_gripper", "right_gripper"], "Gripper order")
    pieces = [pq.read_table(RAW / f.rfilename) for f in files if f.rfilename.startswith("meta/episodes/")]
    tasks = pq.read_table(RAW / TASKS)
    episodes = pa.concat_tables(pieces).sort_by("episode_index")
    frames = pq.read_table(RAW / DATA)
    for table in (tasks, episodes, frames):
        for name, values in zip(table.column_names, table.columns):
            while pa.types.is_list(values.type):
                check(values.null_count == 0, f"Null list: {name}")
                values = pc.list_flatten(values)
            check(values.null_count == 0, f"Null value: {name}")
            if pa.types.is_floating(values.type):
                check(pc.all(pc.is_finite(values)).as_py(), f"NaN/Inf: {name}")
    check(len(episodes) == info["total_episodes"] == 50, "Episode count")
    check(len(frames) == info["total_frames"] == 55000, "Frame count")
    for key in ("action", "observation.state", "observation.effort"):
        check(pc.list_value_length(frames[key]).to_numpy() == len(names), key)
    return names, tasks, episodes, frames


def validate_slices(tasks, episodes, frames):
    ep = episodes.to_pandas()
    start = ep.dataset_from_index.to_numpy()
    stop = ep.dataset_to_index.to_numpy()
    lengths = stop - start
    check(ep.episode_index.to_numpy() == np.arange(len(ep)), "Episode IDs")
    check(start[0] == 0 and stop[-1] == len(frames), "Dataset endpoints")
    check(start[1:] == stop[:-1], "Episode overlap or gap")
    check((lengths == ep.length.to_numpy()) & (lengths > 0), "Episode lengths")
    check(ep[["data/chunk_index", "data/file_index"]].to_numpy() == 0, "Unexpected data shard")

    ids = frames["episode_index"].to_numpy()
    index = frames["index"].to_numpy()
    local = frames["frame_index"].to_numpy()
    check(index == np.arange(len(frames)), "Global frame index")
    check(ids == np.repeat(np.arange(len(ep)), lengths), "Episode slice mismatch")
    check(np.bincount(ids) == 1100, "Expected 1100 frames per episode")
    check(local == index - start[ids], "Local frame index")
    check(frames["next.done"].to_numpy() == (index == stop[ids] - 1), "Done markers")
    check(len(tasks) == 1 and tasks["task_index"][0].as_py() == 0, "Task index")
    check(frames["task_index"].to_numpy() == 0, "Frame task index")
    text = tasks["__index_level_0__"][0].as_py()
    check(all(t == [text] for t in episodes["tasks"].to_pylist()), "Episode tasks")

    # 独立读取各视角的秒级边界，再映射为左闭右开的整数视频帧区间。
    spans = {}
    for cam in CAMERAS:
        prefix = f"videos/observation.images.{cam}/"
        check(ep[[prefix + "chunk_index", prefix + "file_index"]].to_numpy() == 0, cam)
        seconds = ep[[prefix + "from_timestamp", prefix + "to_timestamp"]].to_numpy()
        bounds = np.rint(seconds * FPS).astype(np.int64)
        check(np.abs(seconds * FPS - bounds) < 1e-6, f"Off-grid timestamp: {cam}")
        check(bounds[:, 1] - bounds[:, 0] == lengths, f"Video duration: {cam}")
        check(bounds == np.column_stack((start, stop)), f"Video alignment: {cam}")
        spans[cam] = bounds
    return list(zip(start, stop)), spans


def table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in lines)


def percentiles(values, digits=6):
    return [f"{x:.{digits}f}" for x in np.percentile(values, [10, 50, 90, 95, 99])]


def schema_summary(tasks, episodes, frames):
    rows = []
    for label, data in (("任务", tasks), ("Episode", episodes), ("帧", frames)):
        groups = {}
        for field in data.schema:
            if field.name.startswith("stats/"):
                continue
            name = field.name
            for cam in CAMERAS:
                name = name.replace(f"observation.images.{cam}/", "observation.images.{cam}/")
            dtype = str(field.type).replace("element: ", "").replace("float", "float32").replace("double", "float64")
            groups.setdefault(dtype, {})[name] = None
        for dtype, keys in groups.items():
            rows.append([label, "、".join(f"`{name}`" for name in keys), f"`{dtype}`", 0])
    return "\n\n".join([
        "## Parquet 结构与完整性",
        f"任务表 {tasks.num_rows} × {tasks.num_columns}，Episode 表 {episodes.num_rows} × "
        f"{episodes.num_columns}，帧表 {frames.num_rows:,} × {frames.num_columns}。"
        "逐列检查至列表内部，空值、NaN 和无穷值均为 0。帧表三个列表字段每行均有 14 项。",
        table(["表", "实际列名（同类型合并）", "Arrow 类型", "空值"], rows),
        "`{cam}` 分别展开为 " + "、".join(f"`{c}`" for c in CAMERAS) + "。"
        "Episode 表另有 65 列 `stats/{key}/{stat}`，覆盖帧表的 9 个字段和 4 个 `observation.images.{cam}`。"
        "`count` 为 `list<int64>`。图像的 `min/max/mean/std` 为三层 float64 列表。"
        "其余统计为 `list<float64>`，其中整数、布尔字段的 `min/max` 保留 int64、bool 元素类型。",
    ])


def timing_summary(frames, ranges):
    lengths = np.bincount(frames["episode_index"].to_numpy())
    time = frames["timestamp"].to_numpy().astype(np.float64)
    local = frames["frame_index"].to_numpy()
    grid = local / FPS
    dt = np.concatenate([np.diff(time[a:b]) for a, b in ranges])
    check(time == grid.astype(np.float32), "Timestamp differs from the float32 grid")
    check(np.rint(dt * FPS) == 1, "Missing or repeated step")
    return (
        f"实测每条帧数 min / max / unique 为 **{lengths.min()} / {lengths.max()} / "
        f"{np.unique(lengths).tolist()}**。{len(ranges)} 条均为 {lengths[0] / FPS:.2f} 秒，"
        f"局部帧号 0–{lengths[0] - 1}，时间戳 0.00–{time.max():.2f} 秒。\n\n"
        f"排除跨条重置后共 {dt.size:,} 个 dt。间隔并非逐位等于 0.02 秒，"
        f"但全部时间戳均与 `float32(frame_index / {FPS})` 一致。"
        "按帧号和时间网格检查，未发现回退、重复时间戳、跳变或缺帧。\n\n"
        + table(
            ["dt 最小值 (s)", "均值 (s)", "最大值 (s)", "标准差 (μs)", "最大绝对偏差 (μs)"],
            [[f"{dt.min():.10f}", f"{dt.mean():.10f}", f"{dt.max():.10f}",
              f"{dt.std() * 1e6:.4f}", f"{np.max(np.abs(dt - 1 / FPS)) * 1e6:.4f}"]],
        )
    )


def channel_summary(names, action, state, changes):
    per_episode = np.array([np.abs(x).max(axis=0) for x in changes])
    rows, grips = [], []
    for i, name in enumerate(names):
        row = [f"{i} `{name}`"]
        for key, values in (("action", action[:, i]), ("state", state[:, i])):
            row.extend([f"{values.min():.5f} / {values.max():.5f}",
                        f"{values.mean():.5f} / {values.std():.5f}"])
            if i in (6, 13):
                quantiles = np.percentile(values, [0, 5, 25, 50, 75, 95, 100])
                shares = [np.mean(values <= .2), np.mean((values > .2) & (values < .8)),
                          np.mean(values >= .8)]
                grips.append([f"{key}[{i}]", *(f"{q:.5f}" for q in quantiles),
                              " / ".join(f"{p:.2%}" for p in shares)])
        row.append(f"{per_episode[:, i].max():.6f}")
        rows.append(row)
    return "\n\n".join([
        "## 动作和状态的 14 维分布",
        f"使用全部 {len(action):,} 帧，state 指 `observation.state`。按原始数值统计，"
        "标准差采用总体口径（ddof=0）。末列为该维在同一 Episode 内相邻帧之间的最大绝对动作变化。",
        table(["下标与通道", "action 最小 / 最大", "action 均值 / 标准差",
               "state 最小 / 最大", "state 均值 / 标准差", "最大绝对变化"], rows),
        "### 各通道的单条峰值",
        "每条 Episode 先对每个通道取最大绝对变化，再对 50 个峰值求分位数。",
        table(
            ["通道", "p10", "p50", "p90", "p95", "p99"],
            [[f"`{name}`", *percentiles(values)] for name, values in zip(names, per_episode.T)],
        ),
        "## 夹爪开合",
        "下标 6 为左夹爪，13 为右夹爪。参考 [ALOHA 的归一化定义]"
        "(https://github.com/tonyzhaozh/aloha/blob/main/aloha_scripts/constants.py)，数值越大通常开度越大。"
        "探索性地将 ≤0.2、(0.2, 0.8)、≥0.8 分为近闭、中间、近全开三档。分档不代表是否抓到物体。",
        table(["通道", "min", "p05", "p25", "p50", "p75", "p95", "max", "近闭 / 中间 / 近全开"], grips),
        f"左爪实测开度以中间档为主，近全开占 {np.mean(state[:, 6] >= .8):.2%}。"
        f"右爪实测近闭占 {np.mean(state[:, 13] <= .2):.2%}，也有中等开度。"
        f"右爪指令和实测值分别有 {(action[:, 13] < 0).sum():,}、{(state[:, 13] < 0).sum():,} 帧小于 0，"
        "统计保留原值，不宜直接把所有负值判作故障。",
    ])


def motion_summary(changes, error, ranges):
    norms = [np.linalg.norm(x, axis=1) for x in changes]
    peaks = [np.abs(x).max(axis=1) for x in changes]
    tracking = [error[a:b] for a, b in ranges]
    metrics = [
        ("动作变化 L2", norms, 1),
        ("单步最大绝对变化", peaks, 1),
        ("同帧追踪误差 L2", tracking, 0),
    ]
    rows = []
    for label, series, offset in metrics:
        maxima = np.array([x.max() for x in series])
        ep = maxima.argmax()
        frame = series[ep].argmax() + offset
        rows.append([label, *percentiles(np.concatenate(series)),
                     f"{maxima[ep]:.6f} · {ep}/{frame}"])
        rows.append([f"{label}（每条峰值）", *percentiles(maxima), "同上"])

    edges, ratios = [], []
    for threshold in (.005, .01):
        masks = [v < threshold for v in norms]
        first = np.array([np.logical_and.accumulate(m).sum() for m in masks])
        last = np.array([np.logical_and.accumulate(m[::-1]).sum() for m in masks])
        for side, count in (("首部", first), ("尾部", last)):
            covered = np.where(count > 0, count + 1, 0)
            edges.append([threshold, side, *percentiles(covered, 2),
                          f"{np.count_nonzero(count)}/{len(count)}",
                          f"{np.sum(count >= FPS)}/{len(count)}", f"{count.max() / FPS:.2f} s"])
        windows = (slice(None), slice(0, FPS), slice(FPS, -FPS), slice(-FPS, None))
        shares = [np.concatenate([m[window] for m in masks]).mean() for window in windows]
        ratios.append([threshold, *(f"{p:.2%}" for p in shares),
                       f"{last.sum() / FPS:.2f} s", f"{last.sum() / sum(map(len, masks)):.2%}"])
        if threshold == .005:
            review = [
                f"Ep {i}（帧 {len(norms[i]) - n}–{len(norms[i])}，{n / FPS:.2f} s）"
                for i, n in enumerate(last) if n >= FPS
            ]
    final_second = np.array([(x[-FPS:] < .01).sum() for x in norms])
    q = ["p10", "p50", "p90", "p95", "p99"]
    return "\n\n".join([
        "## 运动学基线",
        f"动作差分 Δa 仅在每条内部计算，共 {sum(map(len, norms)):,} 步。"
        "动作变化为 ‖Δa‖₂，单步最大绝对变化为 maxᵢ |Δaᵢ|。"
        f"追踪误差为 {len(error):,} 帧同帧的 ‖action − state‖₂，未做时延校正或量纲加权。"
        "每条峰值行只对 50 个最大值取分位数。差分位置标记后一帧，下标均从 0 开始。",
        table(["指标", *q, "最大值 · Episode/帧"], rows),
        f"{sum(x.argmax() == 0 for x in tracking)}/50 条的追踪误差峰值出现在首帧。"
        f"首帧误差中位数为 {np.median([x[0] for x in tracking]):.6f}，"
        f"其他帧为 {np.median(np.concatenate([x[1:] for x in tracking])):.6f}。"
        "建议将启动瞬间与操作中的持续偏差分开复核。",
        "### 首尾低动作段",
        "以 ‖Δa‖₂ 严格小于阈值作为静止候选。低动作占比按相邻步计算，中段去掉首尾各 1 秒。"
        "尾部总时长只累加从末尾向前连续满足阈值的部分。",
        table(["阈值", "全程", "首秒", "中段", "末秒", "尾部总时长", "连续尾段占全部步数"], ratios),
        "连续 k 个低动作步覆盖 k+1 帧，持续 k/50 秒。若边界第一步就超出条件，记 0 帧。"
        "下表按 50 条的覆盖帧数做线性插值，分位数可以是小数。",
        table(["阈值", "位置", *q, "非零条数", "≥1 s 条数", "最长"], edges),
        "两档阈值均未检出连续静止的开头。严格阈值下，尾部持续至少 1 秒的有 "
        + "、".join(review) + "。定长录制可能保留了操作后的停顿，"
        "但维持抓握、按键或缓慢回撤也可能产生小步长。",
        f"按 0.01 阈值，末秒全部 50 步均低于阈值的有 {(final_second == FPS).sum()} 条，"
        f"没有一步低于阈值的有 {(final_second == 0).sum()} 条。"
        f"可对照短片 Ep 1（{final_second[1]}/50 步）和 Ep 2（{final_second[2]}/50 步）。"
        "不建议统一裁掉最后一秒。",
    ])


def sample_indices(start, stop):
    # 在 [from_timestamp, to_timestamp) 上按时长取点，末列不能取下一条的首帧。
    targets = np.rint(np.linspace(start, stop, 6)).astype(int)
    targets[-1] = stop - 1
    return targets


def save_sheet(ep, samples, bounds):
    h, w = samples[CAMERAS[0]][0][1].shape[:2]
    gap, pad, bar, top = 10, 20, 48, 82
    width = 6 * w + 5 * gap + 2 * pad
    sheet = np.full((top + 4 * (h + bar) + 3 * gap + pad, width, 3), (21, 17, 14), np.uint8)
    light, muted = (248, 248, 242), (190, 177, 161)
    palette = [(183, 222, 87), (117, 198, 251), (248, 184, 132), (224, 159, 226)]

    def label(text, x, y, color, scale=.94):
        cv2.putText(sheet, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)

    label(f"EP {ep:03d}", pad, 54, light, 1.35)
    label("ALOHA   /   STATIC COFFEE", 225, 52, muted, 1.08)
    source = f"SOURCE   {bounds[0] / FPS:.2f} - {bounds[1] / FPS:.2f} s    /    {FPS} FPS"
    text_width = cv2.getTextSize(source, cv2.FONT_HERSHEY_SIMPLEX, .98, 2)[0][0]
    label(source, width - pad - text_width, 51, muted, .98)
    for row, cam in enumerate(CAMERAS):
        y = top + row * (h + bar + gap)
        check(len(samples[cam]) == 6, f"Missing samples: {cam} ep {ep}")
        short = ("HIGH", "LOW", "L-WRIST", "R-WRIST")[row]
        for col, (frame, image) in enumerate(samples[cam]):
            x = pad + col * (w + gap)
            sheet[y:y+bar, x:x+w] = (42, 35, 29)
            sheet[y:y+bar, x:x+6] = palette[row]
            sheet[y+bar:y+bar+h, x:x+w] = image
            label(short, x+20, y+33, palette[row])
            label(f"{frame / FPS:05.2f} s", x+188, y+33, light)
            label(f"F{frame:04d}", x+352, y+33, light)
            label(f"{col * 20:3d}%", x+531, y+33, muted)
    path = PREVIEWS / f"ep_{ep:03d}.jpg"
    check(cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94]), path)


def open_clip(ep, size):
    path = str(CLIPS / f"ep_{ep:03d}_cam_high.mp4")
    writer = cv2.VideoWriter(path, cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), FPS, size)
    if not writer.isOpened():
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
    check(writer.isOpened(), f"Cannot open clip: {path}")
    return writer


def inspect_videos(spans):
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    CLIPS.mkdir(parents=True, exist_ok=True)
    sheets = [{cam: [] for cam in CAMERAS} for _ in range(10)]

    def scan_camera(cam):
        bounds = spans[cam]
        cap = cv2.VideoCapture(str(RAW / VIDEOS[cam]), cv2.CAP_FFMPEG)
        times = np.empty(bounds[-1, 1])
        try:
            check(cap.isOpened() and cap.get(cv2.CAP_PROP_FPS) == FPS, f"FPS: {cam}")
            check(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(times), f"Frame count: {cam}")
            size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            check(size == (640, 480), f"Resolution: {cam}")
            for ep, (start, stop) in enumerate(bounds):
                targets = set(sample_indices(start, stop)) if ep < 10 else set()
                clip = open_clip(ep, size) if cam == "cam_high" and ep < 3 else None
                try:
                    for pos in range(start, stop):
                        if not cap.grab():
                            raise ValueError(f"Decode failed: {cam} frame {pos}")
                        times[pos] = cap.get(cv2.CAP_PROP_POS_MSEC)
                        if clip is not None or pos in targets:
                            ok, image = cap.retrieve()
                            check(ok, f"Cannot retrieve {cam} frame {pos}")
                            if clip is not None:
                                clip.write(image)
                            if pos in targets:
                                sheets[ep][cam].append((pos - start, image))
                finally:
                    if clip is not None:
                        clip.release()
                if (ep + 1) % 10 == 0:
                    print(f"{cam}: {ep + 1} episodes decoded", flush=True)
            check(not cap.grab(), f"Extra frames: {cam}")
        finally:
            cap.release()
        skew = np.max(np.abs(times - np.arange(len(times)) * (1000 / FPS)))
        check(skew < 1000 / FPS / 2, f"Video timestamp mismatch: {cam}, {skew} ms")
        return [f"`{cam}`", len(bounds), f"{len(times):,}", FPS, f"{skew:.6f}"]

    # 每路单独顺序解码，避免跨 Episode 随机跳转落在相邻关键帧上。
    with ThreadPoolExecutor(max_workers=len(CAMERAS)) as pool:
        results = list(pool.map(scan_camera, CAMERAS))
    for ep, samples in enumerate(sheets):
        save_sheet(ep, samples, spans["cam_high"][ep])
    for ep, (start, stop) in enumerate(spans["cam_high"][:3]):
        cap = cv2.VideoCapture(str(CLIPS / f"ep_{ep:03d}_cam_high.mp4"))
        try:
            check(cap.isOpened() and cap.get(cv2.CAP_PROP_FPS) == FPS, f"Clip FPS: {ep}")
            decoded = 0
            while cap.grab():
                decoded += 1
            check(decoded == stop - start, f"Clip length: {ep}")
        finally:
            cap.release()
    return results


def slice_summary(frames, ranges, spans):
    examples = []
    for i in (0, 1, 9, len(ranges) - 1):
        start, stop = ranges[i]
        left, right = spans["cam_high"][i] / FPS
        examples.append([i, f"`[{start}, {stop})`", f"{start}–{stop - 1}", f"`[{left:g}, {right:g})`"])
    return "\n\n".join([
        "## Episode 切片与时序",
        "按 `episode_index` 逐条校验，50 个帧表切片与 200 个视频区间均连续、无重叠。"
        "帧表、各路视频的 chunk 和 file 编号均为 0。全局 `index` 连续，"
        "`frame_index` 每条从 0 开始，`next.done` 只在各条末帧为真。任务编号均为 0，任务文本一致。",
        "对每个 e = 0…49，`[dataset_from_index, dataset_to_index)` 均为 `[1100e, 1100(e+1))`。"
        "四个视角各自的 `[from_timestamp, to_timestamp)` 均为 `[22e, 22(e+1))` 秒。"
        "以下为边界样例，右端点不计入当前 Episode。",
        table(["Episode", "全局索引区间", "实际首帧–末帧", "四路视频时间区间 (s)"], examples),
        timing_summary(frames, ranges),
    ])


def build_report(files, names, tasks, episodes, frames, ranges, spans, video_rows):
    action = np.stack(frames["action"].to_numpy()).astype(np.float64)
    state = np.stack(frames["observation.state"].to_numpy()).astype(np.float64)
    changes = [np.diff(action[a:b], axis=0) for a, b in ranges]
    error = np.linalg.norm(action - state, axis=1)
    file_rows = [[f"`{f.rfilename}`", f"{f.size:,}", f"{f.size / 1e6:.6f}"] for f in files]
    video_bytes = sum(f.size for f in files if f.rfilename.endswith(".mp4"))
    total = sum(f.size for f in files)
    targets = sample_indices(*spans["cam_high"][0])
    step0, dim0 = np.unravel_index(np.abs(changes[0]).argmax(), changes[0].shape)
    step1 = np.linalg.norm(changes[1], axis=1).argmax()
    dim1 = np.abs(changes[1][step1]).argmax()
    quiet2 = np.linalg.norm(changes[2], axis=1) < .01
    tail2 = np.logical_and.accumulate(quiet2[::-1]).sum()
    end2 = len(quiet2) / FPS
    return "\n\n".join([
        "# Day 1 · ALOHA 静态咖啡遥操数据画像",
        f"数据源为 [{REPO}](https://huggingface.co/datasets/{REPO}/tree/{REVISION})，"
        f"提交 `{REVISION[:12]}`。采用 [LeRobot v3.0](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) "
        "的共享分片布局。唯一任务是放入咖啡胶囊、将杯子放到托盘中央，再按下 Hot Water 和 Travel Mug 按钮。",
        "## 原始文件",
        table(["相对路径", "字节", "MB"], file_rows),
        f"四路视频共 {video_bytes / 1e6:,.6f} MB，经确认后下载。全部 {len(files)} 个文件共 "
        f"{total / 1e6:,.6f} MB，实际字节数和 SHA-256 均与仓库一致。1 MB = 1,000,000 字节。",
        schema_summary(tasks, episodes, frames),
        slice_summary(frames, ranges, spans),
        table(["视角", "已核对区间数", "顺序解码帧数", "FPS", "最大时间偏差 (ms)"], video_rows),
        "各路视频均按解码顺序核对时间位置与 50 FPS 网格。该检查可发现时间轴缺口，"
        "无法排除采集端以重复画面补帧，也无法单独证明四台相机曝光时刻完全一致。",
        channel_summary(names, action, state, changes),
        motion_summary(changes, error, ranges),
        "## 预览与复核位置",
        "Episode 0–9 各生成一张 4×6 预览，行顺序为高位、低位、左腕、右腕。"
        "按各路视频的实际时间区间取 0%、20%、40%、60%、80%、100%，末列使用区间内最后一帧。"
        f"局部帧号为 {', '.join(map(str, targets))}，"
        f"对应 {', '.join(f'{t / FPS:.2f}' for t in targets)} 秒。",
        "本地预览目录 `data/processed/sample_previews/` 包含 `ep_000.jpg` 至 `ep_009.jpg`，每张 3930 × 2244。"
        "本机 `cam_high` 短片每段 640 × 480、50 FPS、"
        "1,100 帧、22 秒。表内链接提供对应的 480 × 360、20 FPS 公开预览。回看位置是统计线索，尚不能认定为操作失败。",
        table(["短片", "相对时间", "复核线索"], [
            ["[EP_000 预览](../web/public/assets/videos/ep_000.mp4)", f"{(step0 + 1) / FPS:.2f} s",
             f"帧 {step0}→{step0 + 1}，`{names[dim0]}` 指令出现全库最大的单维变化。"],
            ["[EP_001 预览](../web/public/assets/videos/ep_001.mp4)", f"{(step1 + 1) / FPS:.2f} s",
             f"帧 {step1}→{step1 + 1}，动作变化 L2 达全库峰值，其中 `{names[dim1]}` 变化最大。"],
            ["[EP_002 预览](../web/public/assets/videos/ep_002.mp4)", f"{end2 - tail2 / FPS:.2f}–{end2:.2f} s",
             f"按 0.01 阈值，结尾连续 {tail2 / FPS:.2f} 秒低动作，适合检查是否仍在执行任务。"],
        ]),
    ]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-large-videos", action="store_true", help="确认下载超过 500 MB 的视频")
    args = parser.parse_args()
    files, video_bytes = inventory()
    need_video = any(
        not (RAW / f.rfilename).exists() or (RAW / f.rfilename).stat().st_size != f.size
        for f in files if f.rfilename.endswith(".mp4")
    )
    if video_bytes > VIDEO_LIMIT and need_video and not args.allow_large_videos:
        print("Paused: video total exceeds 500 MB. Confirm with --allow-large-videos.")
        return
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, files))
    names, tasks, episodes, frames = read_tables(files)
    ranges, spans = validate_slices(tasks, episodes, frames)
    print("Verified 50 episodes and 200 camera intervals.", flush=True)
    video_rows = inspect_videos(spans)
    report = build_report(files, names, tasks, episodes, frames, ranges, spans, video_rows)
    REPORT.write_text(report, encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
