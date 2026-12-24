"""Day 4 离线策略、静态路径与转码约束。单元测试不需要原视频或模型服务。"""

from pathlib import Path
from runpy import run_path
from unittest.mock import Mock

import numpy as np
import pytest

web = run_path(str(Path(__file__).resolve().parents[1] / "scripts/06_prepare_web_assets.py"))


def sample(grade="SLIGHT_OFFSET", decision="NEED_REVIEW", tail=False, confirmed=False):
    stages = dict.fromkeys(web["MILESTONES"], True)
    stages["m3_cup_placed"] = grade == "CENTERED"
    return {
        "episode_index": 7, "timeseries": {"episode_index": 7}, "decision": decision,
        "l1": {"status": "WARN", "l0": {"passed": True}, "frame_count": 1100,
               "triggered_rules": ["TAIL_IDLE"] if tail else [], "suggested_trim_frame": 990 if tail else None},
        "l2": {"cup_alignment": {"grade": grade}, "milestones": stages, "confidence": 0.74,
               "overall_success": grade == "CENTERED", "dead_tail_confirmed": confirmed},
    }


def test_functional_policy_only_relaxes_m3_and_preserves_strict_row():
    row = sample()
    packed = web["web_episode"](row, {7})
    assert packed["decision"] == row["decision"] == "NEED_REVIEW"
    assert packed["policy_decisions"] == {"strict_geometric": "NEED_REVIEW", "functional_pass": "AUTO_PASS"}
    assert packed["l1"] == row["l1"] and packed["l2"] == row["l2"]
    assert "timeseries" not in packed and row["timeseries"]["episode_index"] == 7
    assert packed["cohort"] == "golden"
    assert web["web_episode"](row, set())["cohort"] == "holdout"
    assert packed["video_path"] == "videos/ep_007.mp4"
    assert packed["sheet_path"] == "vlm_sheets/ep_007.jpg"
    assert packed["roi_path"] == "vlm_roi_v2/ep_007.jpg"


@pytest.mark.parametrize("block", ["l0", "FLAG", "m1_capsule_loaded", "m2_lid_closed", "m4_safe_retract"])
def test_functional_blocks_other_failures(block):
    row = sample()
    if block == "l0":
        row["l1"]["l0"]["passed"] = False
    elif block == "FLAG":
        row["l1"]["status"] = "FLAG"
    else:
        row["l2"]["milestones"][block] = False
    assert web["functional_decision"](row) == "NEED_REVIEW"


@pytest.mark.parametrize("confirmed", [False, True])
def test_tail_is_excluded_even_when_confirmed(confirmed):
    assert web["functional_decision"](sample(tail=True, confirmed=confirmed)) == "NEED_REVIEW"


@pytest.mark.parametrize("grade", ["CENTERED", "OFF_CENTER", "TILTED_OR_MISSING"])
def test_other_grades_never_change(grade):
    for decision in web["DECISIONS"]:
        assert web["functional_decision"](sample(grade, decision)) == decision


def test_summary_counts_only_confirmed_trim_and_includes_reject_in_review_reduction():
    rows = [sample("CENTERED", "AUTO_PASS"), sample(), sample(tail=True), sample(tail=True, confirmed=True),
            sample("OFF_CENTER", "AUTO_REJECT")]
    summary = web["cohort_summary"](rows)
    assert summary["tail_idle"] == {"candidates": 2, "confirmed": 1, "trimmable_frames": 110}
    assert summary["cup_alignment"]["TILTED_OR_MISSING"] == 0
    assert summary["milestone_pass_rates"]["m3_cup_placed"] == 0.2
    strict, functional = (summary["policies"][v] for v in ("strict_geometric", "functional_pass"))
    assert strict["counts"] == {"AUTO_PASS": 1, "NEED_REVIEW": 3, "AUTO_REJECT": 1}
    assert strict["review_reduction_rate"] == 0.4
    assert functional["counts"] == {"AUTO_PASS": 2, "NEED_REVIEW": 2, "AUTO_REJECT": 1}
    assert functional["review_reduction_rate"] == 0.6


def test_validate_full_real_set_and_matching_waveforms():
    curves = {"episodes": [{"episode_index": i} for i in range(50)]}
    bundle = {"scope": "all", "prompt_version": "v2_1", "mock": False,
              "episodes": [{"episode_index": i, "timeseries": {"episode_index": i}} for i in range(50)]}
    labels = dict.fromkeys(range(20), 1)
    validate = web["validate_inputs"]
    validate(bundle, curves, labels)
    for change in ({"scope": "golden"}, {"mock": True}, {"prompt_version": "v2"},
                   {"episodes": bundle["episodes"][:-1] + [bundle["episodes"][0]]}):
        with pytest.raises(ValueError):
            validate({**bundle, **change}, curves, labels)
    curves["episodes"][9]["timestamp"] = [0.5]
    with pytest.raises(ValueError, match="波形"):
        validate(bundle, curves, labels)


def test_video_uses_camera_bounds_two_pass_and_faststart(tmp_path, monkeypatch):
    encode = web["encode_video"]
    commands = []

    def run(args, check):
        assert check
        commands.append(args)
        if args[args.index("-pass") + 1] == "2":
            Path(args[-1]).write_bytes(b"test clip")

    verify = Mock()
    monkeypatch.setattr(web["subprocess"], "run", run)
    monkeypatch.setitem(encode.__globals__, "check_video", verify)
    target = tmp_path / "ep_007.mp4"
    encode("ffmpeg", "input.mp4", {"from_timestamp": 154.0, "to_timestamp": 176.0}, target)
    assert target.read_bytes() == b"test clip" and len(commands) == 2
    for i, args in enumerate(commands, 1):
        assert args[args.index("-pass") + 1] == str(i)
        assert args[args.index("-ss") + 1] == "154.0"
        assert args[args.index("-t") + 1] == "22.0"
        assert "libx264" in args and "yuv420p" in args
        filters = args[args.index("-vf") + 1]
        assert "fps=20" in filters and "scale=480:360" in filters
    assert "+faststart" in commands[-1]
    verify.assert_called_once_with(Path(commands[-1][-1]), 22.0)


@pytest.mark.parametrize("header,size", [(b"ftypmoovavc1avcCmdat", 20), (b"ftypmdatmoovavc1avcC", 400_000),
                                         (b"ftypmoovavc1avcCmdat", 700_001)])
def test_bad_size_or_late_index_is_rejected(tmp_path, header, size):
    clip = tmp_path / "bad.mp4"
    clip.write_bytes(header.ljust(size, b'\0'))
    with pytest.raises(ValueError, match="faststart"):
        web["check_video"](clip, 22)


@pytest.mark.parametrize("fault", [None, "short", "extra", "seek"])
def test_check_video_requires_every_frame_and_correct_seek(tmp_path, monkeypatch, fault):
    clip = tmp_path / "sample.mp4"
    clip.write_bytes(b"ftypmoovavc1avcCmdat".ljust(400_000, b"\0"))
    cap = Mock()
    cap.get.return_value = 20
    frame = np.zeros((360, 480, 3), dtype=np.uint8)
    count = {"short": 439, "extra": 441}.get(fault, 440)
    last = frame + 1 if fault == "seek" else frame
    cap.read.side_effect = [(True, frame)] * count + [(False, None), (True, last)]
    monkeypatch.setattr(web["cv2"], "VideoCapture", Mock(return_value=cap))
    if fault:
        with pytest.raises(ValueError):
            web["check_video"](clip, 22)
    else:
        web["check_video"](clip, 22)
        cap.set.assert_called_once_with(web["cv2"].CAP_PROP_POS_FRAMES, 439)
    cap.release.assert_called_once()


def test_evolution_excludes_holdout_from_golden_metrics(monkeypatch):
    evolution = web["evolution"]
    golden = {"episode_index": 7, "decision": "AUTO_PASS"}
    holdout = {"episode_index": 8, "decision": "AUTO_REJECT"}

    def read(path):
        if path.name == "workbench_bundle.json":
            return {"mock": False, "episodes": [golden]}
        result = dict.fromkeys(("accuracy", "precision", "recall", "f1", "confusion_matrix",
                                "milestone_accuracy", "tokens"))
        return {**result, "prompt_version": "v1" if path.parent == web["DATA"] else path.parent.name,
                "evaluated": 1, "mock": False}

    monkeypatch.setitem(evolution.__globals__, "read_json", read)
    history = evolution({"mock": False, "episodes": [golden, holdout]}, {7: 0})
    assert list(history) == ["v1", "v2", "v2_1"]
    assert history["v2_1"]["l3"]["counts"] == {"AUTO_PASS": 1, "NEED_REVIEW": 0, "AUTO_REJECT": 0}
    assert history["v2_1"]["l3"]["false_auto_pass"] == 1
