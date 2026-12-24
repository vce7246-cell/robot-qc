"""仅读取三个候选仓库的文件清单和 JSON / JSONL 元数据。"""

import json
from itertools import islice
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPOS = (
    "lerobot/aloha_static_coffee",
    "lerobot/aloha_mobile_cabinet",
    "lerobot/berkeley_autolab_ur5",
)
INFO = "meta/info.json"
TASKS = "meta/tasks.jsonl"
EPISODES = "meta/episodes.jsonl"
REPORT = Path(__file__).resolve().parents[1] / "docs" / "dataset_candidates.md"


def metadata(repo, revision, filename):
    if repo not in REPOS or filename not in (INFO, TASKS, EPISODES):
        raise ValueError(f"禁止下载 {repo}/{filename}")
    path = hf_hub_download(
        repo, filename, repo_type="dataset", revision=revision, token=False
    )
    with open(path, encoding="utf-8") as file:
        if filename == INFO:
            return json.load(file)
        return [json.loads(line) for line in islice(file, 3)]


def task_sample(api, repo, revision, paths):
    source = "main"
    if TASKS not in paths and EPISODES not in paths:
        # v3 的任务表是 Parquet。只向同仓库的 v2.1 标签查找 JSONL。
        tags = api.list_repo_refs(repo, repo_type="dataset").tags
        source = "v2.1"
        revision = next((t.target_commit for t in tags if t.name == source), None)
        if not revision:
            return "—", "未找到任务 JSONL", "—"
        files = api.list_repo_tree(repo, "meta", revision=revision, repo_type="dataset")
        paths = {f.path for f in files}

    tasks = metadata(repo, revision, TASKS) if TASKS in paths else []
    episodes = metadata(repo, revision, EPISODES) if EPISODES in paths else []
    indices = {row["task"].strip(): str(row["task_index"]) for row in tasks}
    texts = [f"`{row['task_index']}` {row['task'].strip()}" for row in tasks]
    samples = [
        "、".join(indices.get(t.strip(), t.strip()) for t in ep["tasks"])
        for ep in episodes
    ]
    base = f"https://huggingface.co/datasets/{repo}/blob/{revision}/"
    task_link = f"[{source}]({base}{TASKS})" if tasks else source
    ep_link = f"[{' / '.join(samples)}]({base}{EPISODES})" if samples else "—"
    return task_link, "<br>".join(texts) or "—", ep_link


def table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join(
        "| " + " | ".join(str(cell).replace("|", r"\|") for cell in row) + " |"
        for row in lines
    )


def main():
    api = HfApi(token=False)
    overview, tasks, cameras = [], [], []
    templates, channels = {}, {}
    for repo in REPOS:
        snapshot = api.dataset_info(repo, revision="main", expand=["sha", "siblings"])
        paths = sorted(item.rfilename for item in snapshot.siblings)
        info = metadata(repo, snapshot.sha, INFO)
        name = repo.split("/")[-1]
        link = f"https://huggingface.co/datasets/{repo}/blob/{snapshot.sha}/{INFO}"
        data = [p for p in paths if p.startswith("data/") and p.endswith(".parquet")]
        videos = [p for p in paths if p.startswith("videos/") and p.endswith(".mp4")]
        overview.append((
            f"[{repo}]({link})", info["codebase_version"],
            f"{info['total_episodes']:,}", f"{info['total_frames']:,}",
            info["fps"], info["total_tasks"], len(data), len(videos),
        ))
        templates.setdefault(info["data_path"], data[0])
        templates.setdefault(info["video_path"], videos[0])
        tasks.append((name, *task_sample(api, repo, snapshot.sha, paths)))

        features = info["features"]
        fields = {}
        for key in ("action", "observation.state"):
            field = features[key]
            signature = (str(field["shape"]), tuple(field["names"]["motors"]))
            fields.setdefault(signature, []).append(f"`{key}`")
        for (shape, names), keys in fields.items():
            channels.setdefault(("、".join(keys), shape, names), []).append(name)

        views = []
        for key, field in features.items():
            if key.startswith("observation.images."):
                dims = dict(zip(field["names"], field["shape"]))
                count = sum(p.startswith(f"videos/{key}/") for p in videos)
                views.append(f"`{key}` · {dims['width']} × {dims['height']} · {count} 个文件")
        cameras.append((name, len(views), "<br>".join(views)))

    signals = []
    for (keys, shape, names), datasets in channels.items():
        grippers = [f"`{n}`（{i}）" for i, n in enumerate(names) if "gripper" in n.lower()]
        signals.append((
            "<br>".join(datasets), keys, f"`{shape}`", "、".join(f"`{n}`" for n in names),
            "<br>".join(grippers) or "未明确标注",
        ))

    sections = [
        "# 遥操数据集候选对比",
        "## 规模与文件组织",
        "数据集名称链接到 `main` 的 `meta/info.json` 快照。文件数来自仓库清单，未下载任何 Parquet 或视频。",
        table(
            ["数据集", "`codebase_version`", "Episode 数", "总帧数", "FPS", "任务数",
             "`data/` 下的 Parquet 数", "`videos/` 下的 MP4 数"],
            overview,
        ),
        table(
            ["路径模板", "清单中的文件示例"],
            [(f"`{k}`", f"`{v}`") for k, v in templates.items()],
        ),
        "三个仓库共用上述命名规则。`{video_key}` 是完整的图像字段名。文件按分块和分片编号，一个文件可包含多个 Episode。",
        "## 任务描述",
        "来源为 `v2.1` 表示该仓库的 `main` 没有任务 JSONL。任务和 Episode 元数据存放在 "
        "`meta/tasks.parquet` 和 `meta/episodes/` 下的 Parquet 分片中。历史任务文本未经当前版核对。",
        "来源列链接到 `meta/tasks.jsonl`，末列链接到 `meta/episodes.jsonl`。每份文件最多读取前三条记录。",
        table(["数据集", "来源", "任务编号与原文", "前 3 个 Episode 的任务编号（按顺序）"], tasks),
        "## 动作与观测状态",
        "字段名按 `names.motors` 中的原始顺序排列，夹爪下标从 0 开始。仅合并维度和字段名完全相同的项。",
        table(["数据集", "特征", "`shape`", "`names.motors`", "夹爪通道（下标）"], signals),
        "## 相机视角",
        "按 `observation.images.*` 字段计数。分辨率以像素表示，文件数按各视角的 MP4 路径统计。",
        table(["数据集", "视角数", "图像字段 · 宽 × 高 · MP4 分片数"], cameras),
    ]
    REPORT.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
