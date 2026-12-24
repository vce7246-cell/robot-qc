"""离线准备 RoboQC Day 4 静态包。需已完成 V2.1 全量推理，并提供带 libx264 的 FFmpeg。"""

import csv
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qc.prompts import ALIGNMENT_GRADES, MILESTONES

DATA = ROOT / "data/processed"
RAW = ROOT / "data/raw/aloha_static_coffee"
CAM_HIGH = RAW / "videos/observation.images.cam_high/chunk-000/file-000.mp4"
WEB = DATA / "web_assets"
DECISIONS = ("AUTO_PASS", "NEED_REVIEW", "AUTO_REJECT")
VIDEO_FPS = 20
VIDEO_BUDGET = 35_000_000


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                    encoding="utf-8")


def functional_decision(row):
    """模式 B 只解除单纯轻微偏心的复核要求。尾段候选始终沿用模式 A。"""
    l1, l2 = row["l1"], row["l2"]
    if (row["decision"] == "NEED_REVIEW" and l1["l0"]["passed"] and l1["status"] != "FLAG"
            and "TAIL_IDLE" not in l1["triggered_rules"]
            and l2["cup_alignment"]["grade"] == "SLIGHT_OFFSET"
            and all(l2["milestones"][k] for k in ("m1_capsule_loaded", "m2_lid_closed", "m4_safe_retract"))):
        return "AUTO_PASS"
    return row["decision"]


def policy_counts(decisions):
    counts = Counter(decisions)
    n = sum(counts.values())
    return {"counts": {k: counts[k] for k in DECISIONS},
            "auto_pass_rate": counts["AUTO_PASS"] / n,
            "review_reduction_rate": (n - counts["NEED_REVIEW"]) / n}


def cohort_summary(rows):
    grades = Counter(r["l2"]["cup_alignment"]["grade"] for r in rows)
    passed = {k: sum(r["l2"]["milestones"][k] for r in rows) for k in MILESTONES}
    tails = [r for r in rows if "TAIL_IDLE" in r["l1"]["triggered_rules"]]
    confirmed = [r for r in tails if r["l2"]["dead_tail_confirmed"]]
    trimmed = sum(r["l1"]["frame_count"] - r["l1"]["suggested_trim_frame"] for r in confirmed)
    return {
        "episodes": len(rows), "l1_flags": sum(r["l1"]["status"] == "FLAG" for r in rows),
        "cup_alignment": {k: grades[k] for k in ALIGNMENT_GRADES},
        "milestone_passed": passed, "milestone_pass_rates": {k: v / len(rows) for k, v in passed.items()},
        "tail_idle": {"candidates": len(tails), "confirmed": len(confirmed), "trimmable_frames": trimmed},
        "policies": {"strict_geometric": policy_counts(r["decision"] for r in rows),
                     "functional_pass": policy_counts(functional_decision(r) for r in rows)},
    }


def evolution(bundle, labels):
    """只在同一批人工标注上比较三代，避免将 30 条未标注轨迹混入 V2.1 评测。"""
    history = {}
    for version, folder in (("v1", DATA), ("v2", DATA / "v2"), ("v2_1", DATA / "v2_1")):
        metrics = read_json(folder / "vlm_eval.json")
        source = bundle if version == "v2_1" else read_json(folder / "workbench_bundle.json")
        decisions = {r["episode_index"]: r["decision"] for r in source["episodes"] if r["episode_index"] in labels}
        if (source["mock"] or metrics["mock"] or metrics["evaluated"] != len(labels)
                or decisions.keys() != labels.keys() or metrics["prompt_version"] != version):
            raise ValueError(f"{version} 的评测与 Golden Set 不一致")
        history[version] = {k: metrics[k] for k in (
            "evaluated", "accuracy", "precision", "recall", "f1", "confusion_matrix", "milestone_accuracy", "tokens")}
        history[version]["l3"] = {
            **policy_counts(decisions.values()),
            "false_auto_pass": sum(d == "AUTO_PASS" and not labels[i] for i, d in decisions.items()),
            "false_auto_reject": sum(d == "AUTO_REJECT" and labels[i] for i, d in decisions.items()),
        }
    return history


def evaluation_summary(bundle, labels):
    # V1 未单独保存结构化 L1 汇总，复用 Day 2 的纯计算函数，不执行其写入入口。
    day2 = run_path(str(ROOT / "scripts/03_run_l1_qc.py"))
    cfg = day2["V1_CONFIG"]
    episodes, _ = day2["load_episodes"](RAW, cfg.fps)
    v1, _ = day2["run_qc"](episodes, cfg)
    rows = bundle["episodes"]
    golden = [r for r in rows if r["episode_index"] in labels]
    holdout = [r for r in rows if r["episode_index"] not in labels]
    return {
        "dataset_id": bundle["dataset_id"], "prompt_version": "v2_1", "default_policy": "strict_geometric",
        "l0_5": {"code": "DATASET_META_MISMATCH", "audited_episodes": [0, 1, 2],
                 "instruction": "push the 'Hot Water' and 'Travel Mug' buttons",
                 "finding": "抽查的三条视频在放杯后安全撤回，未见按键步骤。验收仅使用四个物理里程碑。",
                 "milestones": MILESTONES, "requires_button_press": False},
        "l1_calibration": {"v1": day2["summarize"](v1["episodes"]), "v1_1": day2["summarize"]([r["l1"] for r in rows])},
        "l2_evolution": evolution(bundle, labels),
        "cohorts": {"all": cohort_summary(rows), "golden": cohort_summary(golden), "holdout": cohort_summary(holdout)},
        "policy_rules": {
            "strict_geometric": "沿用 V2.1 原始分流。轻微偏心交人工，其他阶段的高置信度硬失败仍拒绝。",
            "functional_pass": "仅额外放行 L0 通过、无 FLAG、无 TAIL_IDLE 且 M1/M2/M4 通过的 SLIGHT_OFFSET。"},
    }


def web_episode(row, golden_ids):
    idx = row["episode_index"]
    name = f"ep_{idx:03d}"
    # 波形按 episode_index 关联，避免重复嵌入。原有 decision、reason_codes、quality_score 均属于默认策略。
    return {
        **{k: v for k, v in row.items() if k != "timeseries"},
        "video_path": f"videos/{name}.mp4", "sheet_path": f"vlm_sheets/{name}.jpg",
        "roi_path": f"vlm_roi_v2/{name}.jpg", "cohort": "golden" if idx in golden_ids else "holdout",
        "policy_decisions": {"strict_geometric": row["decision"], "functional_pass": functional_decision(row)},
    }


def validate_inputs(bundle, curves, labels):
    if bundle["mock"] or bundle["scope"] != "all" or bundle["prompt_version"] != "v2_1":
        raise ValueError("请先运行全量真实 V2.1 推理")
    rows = bundle["episodes"]
    ids = set(range(50))
    series = {r["episode_index"]: r for r in curves["episodes"]}
    if (len(rows) != 50 or {r["episode_index"] for r in rows} != ids or len(labels) != 20
            or not labels.keys() <= ids or len(curves["episodes"]) != 50 or series.keys() != ids):
        raise ValueError("需要 EP_000 至 EP_049 的完整诊断和波形，以及 20 条 Golden Set")
    for r in rows:
        if r["timeseries"] != series[r["episode_index"]]:
            raise ValueError(f"EP {r['episode_index']} 的波形与诊断包不一致")


def encode_video(ffmpeg, source, span, target):
    """从 v3.0 的独立相机区间截取完整片段。两遍限码率，每秒一个关键帧。"""
    start = span["from_timestamp"]
    duration = span["to_timestamp"] - start
    with TemporaryDirectory(dir=target.parent) as tmp:
        clip = Path(tmp) / target.name
        args = [
            str(ffmpeg), "-nostdin", "-v", "error", "-xerror", "-y",
            "-ss", str(start), "-t", str(duration), "-i", str(source), "-an",
            "-vf", f"fps={VIDEO_FPS}:round=up,scale=480:360:flags=lanczos,setsar=1",
            "-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv420p",
            "-b:v", "142k", "-g", str(VIDEO_FPS), "-sc_threshold", "0",
            "-passlogfile", str(Path(tmp) / "stats"),
        ]
        subprocess.run([*args, "-pass", "1", "-f", "null", "-"], check=True)
        subprocess.run([*args, "-pass", "2", "-movflags", "+faststart", str(clip)], check=True)
        check_video(clip, duration)
        clip.replace(target)


def check_video(path, duration):
    """检查 H.264 / MP4 快启、真实解码帧数、分辨率、帧率和末帧跳转。"""
    data = path.read_bytes()
    if not (350_000 <= len(data) <= 700_000 and 0 < data.find(b"moov") < data.find(b"mdat")
            and b"avc1" in data and b"avcC" in data):
        raise ValueError(f"{path.name} 体积或 H.264 faststart 格式不合规")
    expected = round(duration * VIDEO_FPS)
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - VIDEO_FPS) > 1e-6:
            raise ValueError(f"{path.name} 无法打开或帧率错误")
        for i in range(expected):
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (360, 480):
                raise ValueError(f"{path.name} 第 {i} 帧解码或尺寸异常")
        if cap.read()[0]:
            raise ValueError(f"{path.name} 超出 Episode 边界")
        cap.set(cv2.CAP_PROP_POS_FRAMES, expected - 1)
        ok, last = cap.read()
        if not ok or cv2.norm(frame, last, cv2.NORM_INF) != 0:
            raise ValueError(f"{path.name} 末帧跳转失败")
    finally:
        cap.release()


def main():
    ffmpeg = shutil.which("ffmpeg") or Path(sys.executable).with_name("ffmpeg.exe")
    if not Path(ffmpeg).is_file():
        raise FileNotFoundError("请将支持 libx264 的 FFmpeg 放在 PATH 或虚拟环境的 Scripts 目录")
    bundle = read_json(DATA / "v2_1/workbench_bundle.json")
    curves = read_json(DATA / "l1_timeseries.json")
    with (DATA / "golden_set_20.csv").open(encoding="utf-8-sig", newline="") as f:
        labels = {int(r["episode_index"]): int(r["overall_success"]) for r in csv.DictReader(f)}
    validate_inputs(bundle, curves, labels)
    summary = evaluation_summary(bundle, labels)
    rows = [web_episode(row, labels) for row in bundle["episodes"]]
    for folder in ("videos", "vlm_sheets", "vlm_roi_v2"):
        (WEB / folder).mkdir(parents=True, exist_ok=True)
    sizes = []
    for row in rows:
        video = WEB / row["video_path"]
        encode_video(ffmpeg, CAM_HIGH, row["l1"]["video_ranges"]["cam_high"], video)
        sizes.append(video.stat().st_size)
        print(f"[{len(sizes)}/50] {video.name}  {sizes[-1]:,} bytes", flush=True)
        for key in ("sheet_path", "roi_path"):
            shutil.copyfile(DATA / row[key], WEB / row[key])
    if sum(sizes) >= VIDEO_BUDGET:
        raise ValueError("视频总量须小于 35 MB")
    summary["video"] = {"camera": "cam_high", "codec": "H.264", "width": 480, "height": 360,
                        "fps": VIDEO_FPS, "faststart": True, "count": len(sizes), "bytes": sum(sizes)}
    shutil.copyfile(DATA / "l1_timeseries.json", WEB / "l1_timeseries.json")
    write_json(WEB / "workbench_bundle.json", {
        **bundle, "episodes": rows, "timeseries_path": "l1_timeseries.json",
        "source_fps": curves["fps"], "video_fps": VIDEO_FPS, "default_policy": "strict_geometric",
    })
    write_json(WEB / "eval_summary.json", summary)
    total = sum(p.stat().st_size for p in WEB.rglob("*") if p.is_file())
    print(f"MP4 {sum(sizes):,} bytes · web_assets {total:,} bytes")


if __name__ == "__main__":
    main()
