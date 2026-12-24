"""L3 确定性分流。usable_frame_range 两端均包含，quality_score 只参与排序。"""

CONFIDENCE = 0.85


def triage_episode(l1, l2, version="v1"):
    stop = l1.get("frame_count", 1100)
    tail = "TAIL_IDLE" in l1["triggered_rules"]
    reasons = []
    if not l1["l0"]["passed"]:
        decision, score = "AUTO_REJECT", 0
        reasons.append("L0_FAILED")
    else:
        confidence, success = l2["confidence"], l2["overall_success"]
        reject = not success and confidence >= CONFIDENCE
        if version == "v2_1":
            grade = l2["cup_alignment"]["grade"]
            other_failed = not all(l2["milestones"][k] for k in
                                   ("m1_capsule_loaded", "m2_lid_closed", "m4_safe_retract"))
            hard_failure = other_failed or grade in ("OFF_CENTER", "TILTED_OR_MISSING")
            reject = confidence >= CONFIDENCE and (hard_failure or (not success and grade != "SLIGHT_OFFSET"))
            if grade == "SLIGHT_OFFSET" and not reject:
                reasons.append("cup_alignment_borderline")
            elif grade != "CENTERED":
                reasons.append("cup_alignment_not_centered")
        elif "cup_alignment" in l2 and l2["cup_alignment"]["grade"] != "CENTERED":
            reasons.append("cup_alignment_not_centered")
        if tail and l2["dead_tail_confirmed"]:
            stop = l1["suggested_trim_frame"]
            if not isinstance(stop, int) or not 0 < stop < l1.get("frame_count", 1100):
                raise ValueError("确认尾段时需要合法的 suggested_trim_frame")
        if reject:
            decision, score = "AUTO_REJECT", 0
            reasons.append("HIGH_CONFIDENCE_FAILURE")
        else:
            if l1["status"] == "FLAG":
                reasons.append("L1_FLAG")
            if confidence < CONFIDENCE:
                reasons.append("LOW_CONFIDENCE")
            if tail:
                reasons.append("TAIL_IDLE")
            if success and set(l2["badcase_tags"]) - {"NONE", "DEAD_TAIL_CONFIRMED"}:
                reasons.append("SUCCESS_WITH_BADCASE")
            decision = "NEED_REVIEW" if reasons else "AUTO_PASS"
            score = min(84 if reasons else 100, round(100 * (confidence if success else 1-confidence), 2))
    return {"decision": decision, "reason_codes": reasons, "quality_score": score,
            "usable_frame_range": [0, stop - 1]}


def build_exports(l1_data, curves, rows, audits, version, mock):
    common = {"dataset_id": l1_data["dataset_id"], "standard_version": l1_data["standard_version"],
              "prompt_version": version, "mock": mock}
    manifest = {**common, "episodes": []}
    bundle = {**common, "episodes": [], "summary": dict.fromkeys(("AUTO_PASS", "NEED_REVIEW", "AUTO_REJECT"), 0)}
    series = {r["episode_index"]: r for r in curves["episodes"]}
    for row in rows:
        idx = row["episode_index"]
        record = audits.get(idx)
        result = record["result"] if record else None
        triage = triage_episode(row, result, version)
        bundle["summary"][triage["decision"]] += 1
        bundle["episodes"].append({
            "episode_index": idx, "sheet_path": f"data/processed/vlm_sheets/ep_{idx:03d}.jpg",
            "l1": row, "l2": result, "usage": record["usage"] if record else None,
            "elapsed_s": record["elapsed_s"] if record else None, "timeseries": series[idx], **triage,
        })
        if version in ("v2", "v2_1"):
            bundle["episodes"][-1]["roi_path"] = f"data/processed/vlm_roi_v2/ep_{idx:03d}.jpg"
        if triage["decision"] != "AUTO_PASS":
            continue
        start, end = triage["usable_frame_range"]
        manifest["episodes"].append({
            "episode_index": idx, "quality_score": triage["quality_score"],
            "usable_frame_range": [start, end], "keep_from_frame": start, "keep_to_frame": end + 1,
            "data_path": "data/chunk-000/file-000.parquet",
            "dataset_from_index": row["dataset_from_index"] + start,
            "dataset_to_index": row["dataset_from_index"] + end + 1,
            "videos": {cam: {"path": f"videos/observation.images.{cam}/chunk-000/file-000.mp4", **span}
                       for cam, span in row["video_ranges"].items()},
        })
    return manifest, bundle
