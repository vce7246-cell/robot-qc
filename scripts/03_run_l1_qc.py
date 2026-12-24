"""同一份本地 ALOHA v3.0 数据上对照 V1 / V1.1，发布 V1.1 诊断、波形及报告。"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qc.config import CHANNELS, QCConfig, V1_CONFIG
from qc.kinematics_qc import RULES, Episode, run_qc

DATASET = "lerobot/aloha_static_coffee"
RAW = ROOT / "data/raw/aloha_static_coffee"
PROCESSED = ROOT / "data/processed"
REPORT = ROOT / "docs/day2_v1_vs_v1_1_calibration.md"
CAMERAS = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")


def load_episodes(root: Path, fps: int):
    meta = pq.read_table(root / "meta/episodes").sort_by("episode_index")
    table = pq.read_table(root / "data/chunk-000/file-000.parquet")
    if len(meta) != 50 or not np.array_equal(table["index"].to_numpy(), np.arange(len(table))):
        raise ValueError("Expected 50 episodes and consecutive global indices")
    ids = table["episode_index"].to_numpy()
    local = table["frame_index"].to_numpy()
    timestamp = table["timestamp"].to_numpy()
    vectors = [np.stack(table[k].to_numpy()) for k in ("action", "observation.state", "observation.effort")]
    episodes, ranges = [], []
    cursor = 0
    for i, row in enumerate(meta.to_pylist()):
        a, b = row["dataset_from_index"], row["dataset_to_index"]
        if (row["episode_index"] != i or row["data/chunk_index"] != 0 or row["data/file_index"] != 0
                or a != cursor or not a < b <= len(table) or b - a != row["length"]
                or not np.all(ids[a:b] == i) or not np.array_equal(local[a:b], np.arange(b - a))):
            raise ValueError(f"Episode {i}: inconsistent v3.0 frame boundaries")
        videos = {}
        for cam in CAMERAS:
            prefix = f"videos/observation.images.{cam}/"
            start, stop = row[prefix + "from_timestamp"], row[prefix + "to_timestamp"]
            if (row[prefix + "chunk_index"] != 0 or row[prefix + "file_index"] != 0
                    or not np.allclose([start * fps, stop * fps], [a, b], rtol=0, atol=1e-6)):
                raise ValueError(f"Episode {i}: inconsistent video boundaries for {cam}")
            videos[cam] = {"from_timestamp": start, "to_timestamp": stop}
        episodes.append(Episode(i, timestamp[a:b], *(v[a:b] for v in vectors)))
        ranges.append({"dataset_from_index": a, "dataset_to_index": b, "video_ranges": videos})
        cursor = b
    if cursor != len(table):
        raise ValueError("Frame table not fully covered by metadata")
    return episodes, ranges


def summarize(rows):
    statuses = Counter(r["status"] for r in rows)
    events = [e for r in rows for e in r["top_anomaly_events"]]
    rules = {}
    for rule in RULES:
        count = sum(rule in r["triggered_rules"] for r in rows)
        hits = [e for e in events if e["rule"] == rule]
        rules[rule] = {"episodes": count, "rate": count / len(rows), "events": len(hits),
                       "flag_events": sum(e["severity"] == "FLAG" for e in hits)}
    return {
        "episodes": len(rows), "frames": sum(r["frame_count"] for r in rows),
        "l0_passed": sum(r["l0"]["passed"] for r in rows),
        "statuses": {key: statuses[key] for key in ("PASS", "WARN", "FLAG")},
        "rules": rules, "events": len(events), "flag_events": sum(r["flag_event_count"] for r in rows),
    }


def rank_key(row):
    flags = [e for e in row["top_anomaly_events"] if e["severity"] == "FLAG"]
    multiple = max((e["value"] / e["threshold"] if e["threshold"] else float("inf")
                    for e in flags), default=0)
    return (not row["physical_jam_risk"], -row["flag_event_count"], -row["event_count"],
            -multiple, row["episode_index"])


def render_report(old, new):
    before, after = old["summary"], new["summary"]
    b0, b1 = old["baselines"], new["baselines"]
    cfg = new["config"]
    rows = {r["episode_index"]: r for r in new["episodes"]}
    n = len(rows)
    events = [e for r in rows.values() for e in r["top_anomaly_events"]]
    effort = [e for e in events if e["rule"] == "EFFORT_SPIKE"]
    bursts = [e for e in events if "burst_frames" in e]
    lines = [
        "# RoboQC Day 2 · V1 与 V1.1 规则校准", "",
        f"`{DATASET}` · {n} 条 Episode · {after['frames']:,} 帧 · {cfg['fps']} FPS。"
        f"两版对同一批原始 Parquet 独立标定，L0 均通过 {after['l0_passed']} 条。"
        "参见 [V1 原始报告](day2_l1_report.md) 和 [质检规范](qc_standard_v1.md)。",
        "", "## 综合状态", "",
        "| 状态 | V1 条数（占比） | V1.1 条数（占比） | 变化（百分点） |",
        "| --- | ---: | ---: | ---: |",
    ]
    for status, old_count in before["statuses"].items():
        count = after["statuses"][status]
        lines.append(f"| {status} | {old_count}（{old_count/n:.1%}） | {count}（{count/n:.1%}） | "
                     f"{100*(count-old_count)/n:+.1f} |")
    if not after["l0_passed"]:
        return "\n".join(lines + ["", "全部轨迹被 L0 拦截，无有效样本用于 L1 校准。", ""])
    lines += [
        "", f"合并后事件从 {before['events']} 个降至 {after['events']} 个，"
        f"其中 FLAG 事件从 {before['flag_events']} 个降至 {after['flag_events']} 个。"
        "人工盲标前，告警数量的下降不能证明误报率下降，也不能据此判断任务成功率。",
        "", "## 按规则对比", "",
        "| 规则 | V1 条数（占比） | V1.1 条数（占比） | 变化（百分点） | 事件 V1 → V1.1 | FLAG 事件 V1 → V1.1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in RULES:
        a, b = before["rules"][name], after["rules"][name]
        lines.append(f"| {name} | {a['episodes']}（{a['rate']:.1%}） | {b['episodes']}（{b['rate']:.1%}） | "
                     f"{100*(b['rate']-a['rate']):+.1f} | {a['events']} → {b['events']} | "
                     f"{a['flag_events']} → {b['flag_events']} |")
    lines += [
        "", "同一条可命中多条规则。触发率以全部 Episode 为分母，事件数按规则内部合并后的区间计。", "",
        f"- ACTION_JERK 从 {b0['jerk_samples']:,} 个二阶差分样本（p99.5 为 "
        f"{b0['jerk_threshold']:.8f}）改为跳过每条前 {cfg['startup_frames']} 帧，使用 "
        f"{b1['jerk_samples']:,} 个有效样本。一阶阈值从 0.055 调至 {cfg['action_delta_threshold']}。"
        f"二阶 p99.9 为 **{b1['jerk_threshold']:.8f}**，滑窗分支 p99.5 为 "
        f"**{b1['jerk_window_threshold']:.8f}**。{len(bursts)} 个事件包含 "
        f"{cfg['jerk_window_frames']} 帧内至少 {cfg['jerk_window_min_hits']} 帧越线的震荡。",
        f"- TRACKING_LAG 持续阈值从 0.19 调至 {cfg['tracking_threshold']}，"
        f"连续至少 {cfg['tracking_min_frames']} 帧。单帧 > {cfg['tracking_peak_threshold']} 仍为 FLAG。",
        "- TAIL_IDLE 和 GRIPPER_CHATTER 的阈值与分级保持不变。",
        "", "## 力矩标定与耦合", "",
        f"两版均排除每条前 {cfg['startup_frames']} 帧，使用 {b1['effort_samples']:,} 帧。"
        f"各信号严格越线的最短持续时间从 5 帧改为 {cfg['effort_min_frames']} 帧。"
        "以下为各通道绝对值及总 L2 的阈值，采用数据集原始单位。", "",
        "| 信号 | V1 p99.5 | V1.1 p99.9 | V1.1 合并前段数 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key in (*CHANNELS, "effort_l2"):
        x, y = (b["effort_l2"][-1] if key == "effort_l2" else b["effort_abs"][key][-1]
                for b in (b0, b1))
        runs = sum(r["metrics"]["EFFORT_SPIKE"][key]["runs"] for r in rows.values() if r["l0"]["passed"])
        lines.append(f"| {key} | {x:.4f} | {y:.4f} | {runs} |")
    lines += [
        "", f"合并后 {len(effort)} 个力矩事件中，孤立单通道 WARN 有 "
        f"{sum(e['severity']=='WARN' for e in effort)} 个。升级条件可重叠，总 L2 达标 "
        f"{sum(e['l2_exceeded'] for e in effort)} 个，多通道同时达标 "
        f"{sum(e['max_simultaneous_channels'] >= cfg['effort_multi_channels'] for e in effort)} 个，"
        f"距追踪偏差事件 ≤ {cfg['jam_window_s']} 秒的 `physical_jam_risk` 有 "
        f"{sum(e['physical_jam_risk'] for e in effort)} 个。",
    ]
    for r in rows.values():
        for e in r["top_anomaly_events"]:
            if e["rule"] == "EFFORT_SPIKE" and e["severity"] == "FLAG":
                lines.append(f"- EP {r['episode_index']:03d} 在 {e['start_s']:.2f}–{e['end_s']:.2f} s "
                             f"命中力矩 FLAG，峰值 {e['peak_s']:.2f} s，涉及 {'、'.join(e['channels'])}。")
    lines += [
        "", "## V1.1 优先复核 Top 10", "",
        "从 FLAG 中选取。先看物理卡阻风险，再依次按 FLAG 事件数、总事件数、最大 FLAG 峰值与阈值之比降序，"
        "同分按编号升序。秒数为局部时间，帧号从 0 开始。尾段的代表峰值在末帧，另列建议裁剪点。", "",
        "| 排名 | EP | FLAG / 全部 | 卡阻风险 | 首要事件 | 区间 s | 峰值帧 / s | 建议裁剪帧 |",
        "| ---: | --- | ---: | --- | --- | --- | --- | ---: |",
    ]
    other_flags = []
    for rank, idx in enumerate(after["priority_top10"], 1):
        row = rows[idx]
        e = row["top_anomaly_events"][0]
        lines.append(f"| {rank} | {idx:03d} | {row['flag_event_count']} / {row['event_count']} | "
                     f"{'是' if row['physical_jam_risk'] else '否'} | {e['rule']} | "
                     f"{e['start_s']:.2f}–{e['end_s']:.2f} | {e['peak_frame']} / {e['peak_s']:.2f} | "
                     f"{row['suggested_trim_frame'] or '—'} |")
        for extra in row["top_anomaly_events"][1:]:
            if extra["severity"] == "FLAG":
                other_flags.append(f"- EP {idx:03d} 还需复核 {extra['rule']}，峰值位于局部第 "
                                   f"{extra['peak_frame']} 帧（{extra['peak_s']:.2f} s）。")
    if other_flags:
        lines += ["", "第 8 格只显示首要事件。以下 FLAG 请回看原视频。", "", *other_flags]
    lines += ["", "该名单用于优先复核和分层抽样，不能作为人工成功标签。盲标时仅向标注者提供 CSV 和无提示拼图。"]
    return "\n".join(lines) + "\n"


def main():
    cfg = QCConfig()
    episodes, ranges = load_episodes(RAW, cfg.fps)
    old, _ = run_qc(episodes, V1_CONFIG)
    old["summary"] = summarize(old["episodes"])
    results, curves = run_qc(episodes, cfg)
    results["dataset_id"] = curves["dataset_id"] = DATASET
    for row, bounds in zip(results["episodes"], ranges):
        row.update(bounds)
    results["summary"] = summarize(results["episodes"])
    flags = [r for r in results["episodes"] if r["status"] == "FLAG" and r["l0"]["passed"]]
    results["summary"]["priority_top10"] = [r["episode_index"] for r in sorted(flags, key=rank_key)[:10]]
    report = render_report(old, results)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for name, obj in (("l1_qc_results", results), ("l1_timeseries", curves)):
        path = PROCESSED / f"{name}.json"
        path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                        encoding="utf-8")
        print(f"{path.relative_to(ROOT)}  {path.stat().st_size:,} bytes")
    REPORT.write_text(report, encoding="utf-8")
    print(f"{REPORT.relative_to(ROOT)}  {REPORT.stat().st_size:,} bytes")
    print("V1", old["summary"])
    print("V1.1", results["summary"])


if __name__ == "__main__":
    main()
