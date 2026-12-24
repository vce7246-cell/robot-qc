"""RoboQC V1.1 与 V1 历史对照测试。所有轨迹均在内存中合成。"""

import json

import numpy as np
import pytest

from qc.config import QCConfig, V1_CONFIG
from qc.kinematics_qc import Episode, run_qc


def trajectory(n=120, index=0):
    action = np.zeros((n, 14))
    action[:, 0] = np.arange(n) / 64
    return Episode(index, np.arange(n) / 50, action, action.copy(), np.ones_like(action))


def inspect(ep, cfg=QCConfig()):
    results, series = run_qc([ep], cfg)
    json.dumps([results, series], allow_nan=False)
    return results["episodes"][0]


def events(result, rule):
    return [e for e in result["top_anomaly_events"] if e["rule"] == rule]


def test_normal_trajectory_passes():
    row = inspect(trajectory())
    assert row["l0"] == {"passed": True, "violations": []}
    assert row["status"] == "PASS"
    assert row["suggested_trim_frame"] is None
    assert row["triggered_rules"] == row["top_anomaly_events"] == []


@pytest.mark.parametrize("value", [-0.10, -0.05, 1.10])
def test_legal_gripper_values(value):
    ep = trajectory()
    ep.action[:, 13] = ep.state[:, 13] = value
    assert inspect(ep)["status"] == "PASS"


@pytest.mark.parametrize("endpoint,direction", [(-0.10, -1), (1.10, 1)])
def test_parquet_float32_gripper_limits_are_inclusive(endpoint, direction):
    sample = trajectory()
    action = sample.action.astype(np.float32)
    limit = np.float32(endpoint)
    action[:, 13] = limit
    ep = Episode(0, sample.timestamp, action, action.copy(), sample.effort)
    assert inspect(ep)["status"] == "PASS"
    ep.state[7, 13] = np.nextafter(limit, np.float32(direction * np.inf))
    assert inspect(ep)["l0"]["violations"][0]["first_frame"] == 7


@pytest.mark.parametrize("field,index,value", [("state", 13, -0.5), ("action", 6, 1.11)])
def test_gripper_gate(field, index, value):
    ep = trajectory()
    getattr(ep, field)[0, index] = value
    row = inspect(ep)
    assert row["status"] == "FLAG" and not row["l0"]["passed"]
    violation, = row["l0"]["violations"]
    assert (violation["code"], violation["first_frame"]) == ("GRIPPER_RANGE", 0)
    assert violation["channel"] == ("right_gripper" if index == 13 else "left_gripper")
    assert row["metrics"] == {} and not row["triggered_rules"]


@pytest.mark.parametrize("field,value", [("timestamp", np.inf), ("action", np.nan),
                                          ("state", -np.inf), ("effort", np.nan)])
def test_nonfinite_is_blocked_and_excluded_from_calibration(field, value):
    bad = trajectory(index=1)
    getattr(bad, field)[34] = value
    result, series = run_qc([trajectory(), bad])
    assert result["episodes"][1]["l0"]["violations"][0]["code"] == "NON_FINITE"
    assert result["baselines"]["jerk_samples"] == 95
    assert result["baselines"]["effort_samples"] == 95
    assert series["episodes"][1] == {"episode_index": 1}
    json.dumps([result, series], allow_nan=False)


@pytest.mark.parametrize("offset,passed", [(-0.005, False), (0.005, False), (0.00499, True)])
def test_dt_limit_is_strict(offset, passed):
    ep = trajectory()
    ep.timestamp[52:] += offset
    gate = inspect(ep)["l0"]
    assert gate["passed"] is passed
    if not passed:
        assert gate["violations"][0]["first_frame"] == 52


def test_tracking_startup_and_twelve_consecutive_frames():
    ep = trajectory()
    ep.state[:25, 2] = 1
    assert inspect(ep)["status"] == "PASS"
    ep.state[57:69, 2] = 0.2
    assert inspect(ep, V1_CONFIG)["status"] == "WARN"
    assert inspect(ep)["status"] == "PASS"
    ep.state[57:69, 2] = 0.23
    result = inspect(ep)
    event, = events(result, "TRACKING_LAG")
    assert (event["start_frame"], event["end_frame"]) == (57, 68)
    assert (event["start_s"], event["end_s"]) == (1.14, 1.36)
    assert result["status"] == "WARN" and event["channels"] == ["left_elbow"]


def test_tracking_short_run_and_instant_peak():
    ep = trajectory()
    ep.state[20:34, 3] = 0.25  # 豁免后只有 9 帧。
    ep.state[50:80, 3] = 0.22
    assert inspect(ep)["status"] == "PASS"
    ep.state[25, 3] = 0.251
    row = inspect(ep)
    event, = events(row, "TRACKING_LAG")
    assert event["start_frame"] == event["end_frame"] == 25
    assert row["status"] == "FLAG"
    assert inspect(ep, QCConfig(startup_frames=26))["status"] == "PASS"


@pytest.mark.parametrize("steps,speed,tier", [(49, 0, None), (50, 0, "Severe"),
                                             (74, 1/128, None), (75, 1/128, "Candidate"),
                                             (80, 0, "Severe")])
def test_tail_keeps_anchor_and_reports_first_removed_frame(steps, speed, tier):
    ep = trajectory()
    start = len(ep.timestamp) - steps
    ep.action[start:, 0] = ep.action[start - 1, 0] + speed * np.arange(1, steps + 1)
    ep.state[:] = ep.action
    row = inspect(ep)
    assert row["suggested_trim_frame"] == (start if tier else None)
    if tier:
        event, = events(row, "TAIL_IDLE")
        assert (event["tier"], event["start_frame"], event["end_frame"]) == (tier, start, 119)
        assert event["severity"] == ("FLAG" if tier == "Severe" else "WARN")
    else:
        assert not events(row, "TAIL_IDLE")


def test_chatter_counts_only_significant_moves_inside_one_window():
    ep = trajectory()
    changes = np.zeros(len(ep.timestamp))
    changes[[1, 7, 16, 20, 49]] = [0.02, -0.02, 0.02, -0.02, 0.02]
    changes[3] = -0.002
    ep.action[:, 13] = changes.cumsum()
    event, = events(inspect(ep), "GRIPPER_CHATTER")
    assert (event["channel"], event["value"], event["peak_frame"]) == ("right_gripper", 4, 49)
    assert (event["window_start_frame"], event["window_end_frame"]) == (0, 49)
    changes[49], changes[50] = 0, 0.02
    ep.action[:, 13] = changes.cumsum()
    assert not events(inspect(ep), "GRIPPER_CHATTER")


def test_action_differences_are_local_and_peak_channels_are_preserved():
    ep = trajectory(1200)
    ep.action[77:, 9] = 0.1
    ep.state[:] = ep.action
    other = trajectory(1200, 1)
    other.action[:, 2] = other.state[:, 2] = 50
    result, _ = run_qc([ep, other])
    assert result["baselines"]["jerk_samples"] == 2350
    assert result["baselines"]["jerk_threshold"] == 0
    event, = events(result["episodes"][0], "ACTION_JERK")
    assert (event["start_frame"], event["end_frame"]) == (77, 78)
    assert {p["metric"] for p in event["peaks"]} == {"action_delta_l2", "action_jerk_l2"}
    assert event["channels"] == ["right_elbow"]
    assert result["episodes"][1]["status"] == "PASS"


def test_v1_effort_negative_spike_and_overlapping_signals():
    ep = trajectory(2000)
    ep.effort[:25] = 1000
    ep.effort[50:54, 1] = 4  # 只有 4 帧，不能触发。
    assert inspect(ep, V1_CONFIG)["status"] == "PASS"
    ep.effort[50:54, 1] = 1
    ep.effort[55:60, 2] = -9
    ep.effort[58:63, 9] = 5
    result, _ = run_qc([ep], V1_CONFIG)
    assert result["baselines"]["effort_abs"]["left_elbow"][-1] == 1
    event, = events(result["episodes"][0], "EFFORT_SPIKE")
    assert (event["start_frame"], event["end_frame"], event["severity"]) == (55, 62, "FLAG")
    assert event["signed_value"] == -9 and event["value"] == 9
    assert {(p["start_frame"], p["end_frame"]) for p in event["peaks"]} == {
        (55, 59), (58, 62), (55, 62)
    }


def test_v1_effort_different_channels_cannot_pool_short_runs_but_l2_can_trigger():
    ep = trajectory(2000)
    ep.effort[50:56] = 0
    ep.effort[50:53, 1] = 3
    ep.effort[53:56, 2] = 3
    assert inspect(ep, V1_CONFIG)["status"] == "PASS"
    ep.effort[50:56] *= 2
    event, = events(inspect(ep, V1_CONFIG), "EFFORT_SPIKE")
    assert event["metric"] == "effort_l2" and len(event["peaks"]) == 1


def test_series_preserves_boundaries_and_ordered_events():
    ep = trajectory()
    ep.state[30:40, 4] = 0.23
    ep.state[63, 4], ep.state[83, 4] = 0.3, 0.4
    results, curves = run_qc([ep], QCConfig(sample_stride=7))
    row, curve = results["episodes"][0], curves["episodes"][0]
    assert [e["peak_frame"] for e in row["top_anomaly_events"]] == [83, 63, 30]
    indices = curve["frame_index"]
    assert indices == sorted(set(range(0, 120, 7)) | {119, 30, 39, 63, 83})
    assert curve["tracking_error_l2"][indices.index(83)] == 0.4
    assert all(len(v) == len(indices) for k, v in curve.items() if k != "episode_index")


def test_jerk_startup_excludes_both_detection_and_calibration():
    ep = trajectory()
    ep.action[2:23:2, 1] = 0.5
    ep.state[:] = ep.action
    v1, _ = run_qc([ep], V1_CONFIG)
    current, curves = run_qc([ep])
    assert v1["baselines"]["jerk_threshold"] > 0
    assert events(v1["episodes"][0], "ACTION_JERK")
    assert current["standard_version"] == curves["standard_version"] == "V1.1"
    assert current["baselines"]["jerk_threshold"] == current["baselines"]["jerk_window_threshold"] == 0
    assert current["episodes"][0]["status"] == "PASS"
    ep.action[25:, 1] = 0.125
    ep.state[:] = ep.action
    event, = events(inspect(ep), "ACTION_JERK")
    assert event["start_frame"] == 25


@pytest.mark.parametrize("size,trigger", [(0.072, False), (0.0721, True)])
def test_jerk_delta_threshold_is_strict(size, trigger):
    ep = trajectory()
    ep.action[:] = 0
    ep.action[50:, 0] = size
    ep.state[:] = ep.action
    assert bool(events(inspect(ep), "ACTION_JERK")) is trigger


@pytest.mark.parametrize("last,trigger", [(54, True), (55, False)])
def test_jerk_three_nonadjacent_peaks_in_25_frame_window(last, trigger):
    ep = trajectory(1200)
    accel = np.zeros(1200)
    accel[[30, 42, last]] = [1/64, -1/64, 1/64]
    ep.action[:, 2] = accel.cumsum().cumsum()
    ep.state[:] = ep.action
    result, curves = run_qc([ep])
    row = result["episodes"][0]
    assert result["baselines"]["jerk_threshold"] == 1/64
    assert row["metrics"]["ACTION_JERK"]["jerk_frames"] == 0
    assert bool(events(row, "ACTION_JERK")) is trigger
    if trigger:
        event, = events(row, "ACTION_JERK")
        assert (event["severity"], event["start_frame"], event["end_frame"]) == ("WARN", 30, 54)
        assert event["burst_frames"] == [30, 42, 54]
        assert set(event["burst_frames"]) <= set(curves["episodes"][0]["frame_index"])


def single_channel_effort():
    # 12,000 个有效样本保证 10 帧尖峰在真实 p99.9 以上。其余通道为零，L2 未越线。
    ep = trajectory(12025)
    ep.effort[:25] = 100
    ep.effort[60:80] = 0
    ep.effort[60:70, 0] = -2
    return ep


def test_effort_single_channel_downgrade_and_minimum_duration():
    ep = single_channel_effort()
    row = inspect(ep)
    event, = events(row, "EFFORT_SPIKE")
    assert row["status"] == event["severity"] == "WARN"
    assert not event["l2_exceeded"] and not event["physical_jam_risk"]
    assert (event["start_frame"], event["end_frame"], event["signed_value"]) == (60, 69, -2)
    ep.effort[69, 0] = -1
    assert inspect(ep)["status"] == "PASS"


@pytest.mark.parametrize("second_start,expected", [(69, ["FLAG"]), (70, ["WARN", "WARN"])])
def test_effort_distinct_channels_must_overlap(second_start, expected):
    ep = single_channel_effort()
    ep.effort[second_start:second_start+10, 3] = 2
    hits = events(inspect(ep), "EFFORT_SPIKE")
    assert [e["severity"] for e in hits] == expected
    assert hits[0]["max_simultaneous_channels"] == (2 if second_start == 69 else 1)
    assert not any(e["l2_exceeded"] for e in hits)


def test_effort_l2_alone_is_flag():
    ep = single_channel_effort()
    ep.effort[60:70, 0] = 0
    ep.effort[60:65, 1] = 4
    ep.effort[65:70, 2] = 4
    event, = events(inspect(ep), "EFFORT_SPIKE")
    assert event["l2_exceeded"] and event["severity"] == "FLAG"
    assert event["metric"] == "effort_l2" and event["max_simultaneous_channels"] == 0


@pytest.mark.parametrize("lag_start,jam", [(25, False), (26, True), (65, True), (94, True), (95, False)])
def test_effort_couples_with_tracking_on_either_side_at_most_half_second(lag_start, jam):
    ep = single_channel_effort()
    ep.state[lag_start:lag_start+10, 4] = 0.23
    row = inspect(ep)
    event, = events(row, "EFFORT_SPIKE")
    assert events(row, "TRACKING_LAG")[0]["severity"] == "WARN"
    assert event["physical_jam_risk"] is row["physical_jam_risk"] is jam
    assert row["status"] == event["severity"] == ("FLAG" if jam else "WARN")
    if jam:
        assert event["tracking_gap_s"] == (0 if lag_start == 65 else 0.5)
        assert event["tracking_peak_frame"] == lag_start
    ep.state[lag_start, 4] = 0  # 只有 9 帧普通偏差，不能升级力矩事件。
    assert inspect(ep)["status"] == "WARN"
