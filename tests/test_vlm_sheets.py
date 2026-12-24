"""固定采样、告警选帧和人工盲标隔离，均无需原始视频。"""

from pathlib import Path
from runpy import run_path
from unittest.mock import Mock

import cv2
import numpy as np

script = run_path(str(Path(__file__).resolve().parents[1] / "scripts/04_build_vlm_sheets.py"))


def test_blind_plan_is_identical_for_flagged_and_clean_episodes():
    flagged = {"frame_count": 1100, "suggested_trim_frame": 971,
               "top_anomaly_events": [{"rule": "TRACKING_LAG", "peak_frame": 533}]}
    clean = {"frame_count": 1100, "suggested_trim_frame": None, "top_anomaly_events": []}
    plan = script["plan"]
    guided = plan(flagged, 50)
    assert guided[4] == ("cam_high", 971, "TRIM_PT")
    assert guided[7] == ("cam_high", 533, "TRACKING_LAG")
    fixed = [("cam_high", f, "") for f in [150, 350, 525, 700, 925, 1099]]
    fixed.extend([("cam_low", 1099, ""), ("cam_low", 525, "")])
    assert plan(clean, 50) == plan(flagged, 50, blind=True) == plan(clean, 50, blind=True) == fixed


def test_red_border_cannot_leak_into_blind_sheet():
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    render = script["draw_tile"]
    peak = render(image, 8, "cam_high", 533, 50, "TRACKING_LAG")
    blind = render(image, 8, "cam_low", 525, 50, "")
    assert peak.shape == blind.shape == (270, 320, 3)
    assert peak[60, 1, 2] > 200
    assert not image.any() and not blind[30:].any()


def test_golden_sample_is_reproducible_sorted_and_stratified():
    rows = [{"episode_index": i, "status": "FLAG" if i < 13 else "PASS" if i < 22 else "WARN"}
            for i in range(50)]
    top = list(range(12, 2, -1))
    results = {"episodes": rows, "summary": {"priority_top10": top}}
    selected = script["select_golden"](results)
    rows.reverse()
    assert script["select_golden"](results) == selected == sorted(set(selected))
    assert len(selected) == 20
    assert [i for i in selected if i < 13] == sorted(top)


def test_v2_uses_per_camera_end_exclusive_frame_and_native_pixels():
    roi = run_path(str(Path(__file__).resolve().parents[1] / "scripts/04b_build_roi_crops.py"))
    frame = np.random.default_rng(7).integers(256, size=(480, 640, 3), dtype=np.uint8)
    row = {"frame_count": 1100, "video_ranges": {
        "cam_high": {"from_timestamp": 22, "to_timestamp": 44},
        "cam_low": {"from_timestamp": 44, "to_timestamp": 66},
    }}
    for cam, last, expected in (("cam_high", 2199, frame[:448, 160:]),
                                ("cam_low", 3299, np.rot90(frame, -1)[112:560, 48:])):
        cap = Mock()
        cap.get.return_value = last * 20
        cap.read.return_value = (True, frame)
        actual = roi["last_frame"](cap, cam, row, 50)
        cap.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, last)
        np.testing.assert_array_equal(actual, expected)
