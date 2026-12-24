"""RoboQC V1.1。事件对外使用局部帧闭区间，内部切片统一左闭右开。"""

from dataclasses import asdict, dataclass

import numpy as np

from .config import CHANNELS, QCConfig

RULES = ("TAIL_IDLE", "ACTION_JERK", "TRACKING_LAG", "GRIPPER_CHATTER", "EFFORT_SPIKE")


@dataclass
class Episode:
    episode_index: int
    timestamp: np.ndarray
    action: np.ndarray
    state: np.ndarray
    effort: np.ndarray

    def __post_init__(self):
        self.timestamp = np.asarray(self.timestamp, dtype=np.float64)
        if self.timestamp.ndim != 1 or not self.timestamp.size:
            raise ValueError("Expected a nonempty timestamp vector")
        for field in ("action", "state", "effort"):
            values = np.asarray(getattr(self, field))
            if values.shape != (len(self.timestamp), len(CHANNELS)):
                raise ValueError(f"Invalid {field} shape: {values.shape}")
            setattr(self, field, values)


def check_l0(ep: Episode, cfg: QCConfig) -> dict:
    violations = []

    def record(code, field, mask, offset=0, channels=CHANNELS):
        where = np.nonzero(mask)
        if where[0].size:
            violations.append({
                "code": code, "field": field, "count": int(where[0].size),
                "first_frame": int(where[0][0]) + offset,
                "channel": channels[where[1][0]] if mask.ndim == 2 else None,
            })

    for field, values in (("timestamp", ep.timestamp), ("action", ep.action),
                          ("observation.state", ep.state), ("observation.effort", ep.effort)):
        record("NON_FINITE", field, ~np.isfinite(values))
    with np.errstate(invalid="ignore"):  # 相邻非有限值已由 NON_FINITE 记录。
        dt = np.diff(ep.timestamp)
    error = np.abs(dt - 1 / cfg.fps)
    # 等于 5 ms 时也拦截，规避浮点减法让边界略偏小。
    bad = (error > cfg.dt_tolerance_s) | np.isclose(error, cfg.dt_tolerance_s, rtol=0, atol=1e-12)
    record("DT_OUT_OF_RANGE", "timestamp", np.isfinite(dt) & bad, offset=1)
    for field, values in (("action", ep.action), ("observation.state", ep.state)):
        g = values[:, cfg.gripper_indices]
        # 闭区间按源数据精度比较，避免 float32 的 1.10 提升到 float64 后越界。
        low, high = np.asarray([cfg.gripper_min, cfg.gripper_max], dtype=np.result_type(g.dtype, np.float32))
        outside = (g < low) | (g > high)
        record("GRIPPER_RANGE", field, np.isfinite(g) & outside,
               channels=[CHANNELS[i] for i in cfg.gripper_indices])
    return {"passed": not violations, "violations": violations}


def _norm(x):
    return np.linalg.norm(x, axis=1)


def _calibrate(valid, cfg):
    """按差分终点的局部帧号排除启动窗，保留第 25 帧的真实差分。"""
    if not valid:
        return None
    offset = 0 if cfg.standard_version == "V1" else max(cfg.startup_frames - 2, 0)
    jerk = np.concatenate([
        _norm(np.diff(np.asarray(ep.action, dtype=float), n=2, axis=0))[offset:] for ep in valid
    ])
    effort = np.concatenate([ep.effort[cfg.startup_frames:] for ep in valid], dtype=float)
    levels = [50, 95, 99, 99.5]
    if cfg.effort_percentile != levels[-1]:
        levels.append(cfg.effort_percentile)
    baseline = {
        "episode_count": len(valid), "jerk_samples": len(jerk),
        "jerk_threshold": float(np.percentile(jerk, cfg.jerk_percentile)) if len(jerk) else None,
        "effort_samples": len(effort), "effort_percentiles": levels,
        "effort_signed": {}, "effort_abs": {}, "effort_l2": [],
    }
    if cfg.standard_version != "V1":
        baseline["jerk_window_threshold"] = (
            float(np.percentile(jerk, cfg.jerk_window_percentile)) if len(jerk) else None
        )
    if len(effort):
        for key, values in (("effort_signed", effort), ("effort_abs", np.abs(effort))):
            quantiles = np.percentile(values, levels, axis=0).T
            baseline[key] = dict(zip(CHANNELS, quantiles.tolist()))
        baseline["effort_l2"] = np.percentile(_norm(effort), levels).tolist()
    return baseline


def _runs(mask, minimum=1):
    """返回长度至少为 minimum 的连续 True 区间。"""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).tolist()
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= minimum]


def _peak(metric, value, threshold, frame, channel=None):
    return {"metric": metric, "value": float(value), "threshold": float(threshold),
            "peak_frame": int(frame), "channel": channel}


def _norm_peak(metric, values, vectors, threshold, start, stop):
    frame = start + int(np.argmax(values[start:stop]))
    channel = CHANNELS[np.argmax(np.abs(vectors[frame]))]
    return _peak(metric, values[frame], threshold, frame, channel)


def _ratio(peak):
    return peak["value"] / peak["threshold"] if peak["threshold"] else float("inf")


def _event(rule, severity, start, stop, peaks, **extra):
    best = max(peaks, key=lambda p: (_ratio(p), -p["peak_frame"]))
    channels = list(dict.fromkeys(p["channel"] for p in peaks if p["channel"]))
    return {
        "rule": rule, "severity": severity, **best,
        "start_frame": start, "end_frame": stop - 1, "channels": channels or list(CHANNELS), **extra,
        **({"peaks": peaks} if len(peaks) > 1 or rule == "EFFORT_SPIKE" else {}),
    }


def _tail_idle(delta, cfg):
    metrics, events = {}, []
    for tier, limit, duration, level in (
        ("Severe", cfg.tail_severe_delta, cfg.tail_severe_s, "FLAG"),
        ("Candidate", cfg.tail_candidate_delta, cfg.tail_candidate_s, "WARN"),
    ):
        # 第 0 帧没有前驱，不参与连续差分计数。
        count = int(np.logical_and.accumulate(delta[1:][::-1] < limit).sum())
        metrics[tier] = {"steps": count, "duration_s": count / cfg.fps}
        if not events and count / cfg.fps >= duration:
            peak = _peak("duration_s", count / cfg.fps, duration, len(delta) - 1)
            events.append(_event("TAIL_IDLE", level, len(delta) - count, len(delta),
                                 [peak], tier=tier, delta_limit=limit))
    return metrics, events


def _jerk_bursts(hits, cfg):
    """同窗内达标的尖峰不要求相邻，区间只覆盖首末尖峰之间的帧。"""
    burst = np.zeros_like(hits)
    frames = np.flatnonzero(hits)
    for first, last in zip(frames, frames[cfg.jerk_window_min_hits - 1:]):
        if last - first < cfg.jerk_window_frames:
            burst[first:last + 1] = True
    return burst


def _action_jerk(delta, jerk, d1, d2, baseline, cfg):
    threshold = baseline["jerk_threshold"]
    start = 0 if cfg.standard_version == "V1" else cfg.startup_frames
    active = np.arange(len(delta)) >= start
    fast = active & (delta > cfg.action_delta_threshold)
    abrupt = active & (jerk > threshold) if threshold is not None else np.zeros_like(active)
    lower = baseline.get("jerk_window_threshold")
    hits = active & (jerk > lower) if lower is not None else np.zeros_like(active)
    burst = _jerk_bursts(hits, cfg)
    metrics = {
        "max_delta_l2": float(delta[start:].max(initial=0)),
        "max_jerk_l2": float(jerk[start:].max(initial=0)),
        "delta_frames": int(fast.sum()), "jerk_frames": int(abrupt.sum()),
        "overlap_frames": int((fast & abrupt).sum()),
    }
    if cfg.standard_version != "V1":
        metrics.update(window_exceedance_frames=int(hits.sum()), burst_hits=int((burst & hits).sum()))
    events = []
    for a, b in _runs(fast | abrupt | burst):
        peaks = []
        if fast[a:b].any():
            peaks.append(_norm_peak("action_delta_l2", delta, d1, cfg.action_delta_threshold, a, b))
        instant = abrupt[a:b].any()
        if instant or burst[a:b].any():
            limit = threshold if instant else lower
            peaks.append(_norm_peak("action_jerk_l2", jerk, d2, limit, a, b))
        event = _event("ACTION_JERK", "WARN", a, b, peaks)
        if burst[a:b].any():
            event["burst_frames"] = (a + np.flatnonzero(hits[a:b] & burst[a:b])).tolist()
        events.append(event)
    return metrics, events


def _tracking_lag(error, residual, cfg):
    active = np.arange(len(error)) >= cfg.startup_frames
    spikes = active & (error > cfg.tracking_peak_threshold)
    runs = _runs(active & (error > cfg.tracking_threshold))
    hit = spikes.copy()
    for a, b in runs:
        if b - a >= cfg.tracking_min_frames:
            hit[a:b] = True
    metrics = {
        "max_error_l2": float(error[active].max()) if active.any() else None,
        "longest_run_frames": max((b - a for a, b in runs), default=0),
        "spike_frames": int(spikes.sum()), "affected_frames": int(hit.sum()),
    }
    events = []
    for a, b in _runs(hit):
        strong = spikes[a:b].any()
        threshold = cfg.tracking_peak_threshold if strong else cfg.tracking_threshold
        peak = _norm_peak("tracking_error_l2", error, residual, threshold, a, b)
        events.append(_event("TRACKING_LAG", "FLAG" if strong else "WARN", a, b, [peak]))
    return metrics, events


def _gripper_chatter(d1, cfg):
    window = cfg.chatter_window_frames
    starts = np.arange(len(d1) - window + 1)
    metrics, events = {}, []
    for i in cfg.gripper_indices:
        delta = d1[:, i]
        moves = np.flatnonzero(np.abs(delta) > cfg.chatter_delta)
        flips = np.diff(np.sign(delta[moves])) != 0
        prev, curr = moves[:-1][flips], moves[1:][flips]
        # 窗口 [s,s+W) 只包含终点在 [s+1,s+W) 的差分，翻转两端都须落在窗内。
        left = np.searchsorted(prev, starts + 1)
        right = np.searchsorted(curr, starts + window)
        counts = np.maximum(0, right - left)
        metrics[CHANNELS[i]] = {"max_flips": int(counts.max(initial=0))}
        for a, b in _runs(counts >= cfg.chatter_min_flips):
            best = a + int(np.argmax(counts[a:b]))
            peak = _peak("flips", counts[best], cfg.chatter_min_flips,
                         curr[right[best] - 1], CHANNELS[i])
            events.append(_event(
                "GRIPPER_CHATTER", "WARN", int(prev[left[a]]), int(curr[right[b - 1] - 1]) + 1,
                [peak], window_start_frame=best, window_end_frame=best + window - 1,
            ))
    return metrics, events


def _effort_spike(effort, l2, tracking, baseline, cfg):
    if len(effort) <= cfg.startup_frames:
        return {}, []
    values = np.column_stack((np.abs(effort), l2))
    limits = [baseline["effort_abs"][c][-1] for c in CHANNELS] + [baseline["effort_l2"][-1]]
    metrics, peaks = {}, []
    simultaneous = np.zeros(len(effort), dtype=int)
    for i, limit in enumerate(limits):
        signal = values[:, i]
        key = CHANNELS[i] if i < len(CHANNELS) else "effort_l2"
        hit = signal > limit
        hit[:cfg.startup_frames] = False
        runs = _runs(hit, cfg.effort_min_frames)
        metrics[key] = {"max": float(signal[cfg.startup_frames:].max()),
                        "exceedance_frames": int(hit.sum()), "runs": len(runs)}
        for a, b in runs:
            if key == "effort_l2":
                peak = _norm_peak(key, l2, effort, limit, a, b)
            else:
                simultaneous[a:b] += 1
                frame = a + int(np.argmax(signal[a:b]))
                peak = _peak("effort_abs", signal[frame], limit, frame, key)
                peak["signed_value"] = float(effort[frame, i])
            peaks.append(dict(peak, start_frame=a, end_frame=b - 1))

    # 必须先由同一信号独立达标，之后相互重叠的合格区间才合并。
    groups, end = [], -1
    for peak in sorted(peaks, key=lambda p: p["start_frame"]):
        if peak["start_frame"] > end:
            groups.append([])
        groups[-1].append(peak)
        end = max(end, peak["end_frame"])
    events = []
    for group in groups:
        a = group[0]["start_frame"]
        b = max(p["end_frame"] for p in group) + 1
        if cfg.standard_version == "V1":
            events.append(_event("EFFORT_SPIKE", "FLAG", a, b, group))
            continue

        # 闭区间最近端点的距离，重叠为 0。只使用已触发的追踪事件。
        nearest = min((
            (max(a - t["end_frame"], t["start_frame"] - (b - 1), 0), t["peak_frame"])
            for t in tracking
        ), default=None)
        jam = nearest is not None and nearest[0] / cfg.fps <= cfg.jam_window_s
        total = any(p["metric"] == "effort_l2" for p in group)
        concurrent = int(simultaneous[a:b].max())
        level = "FLAG" if total or concurrent >= cfg.effort_multi_channels or jam else "WARN"
        event = _event("EFFORT_SPIKE", level, a, b, group, l2_exceeded=total,
                       max_simultaneous_channels=concurrent, physical_jam_risk=jam)
        if jam:
            event.update(tracking_gap_s=nearest[0] / cfg.fps, tracking_peak_frame=nearest[1])
        events.append(event)
    return metrics, events


def _evaluate(ep, cfg, baseline):
    n = len(ep.timestamp)
    action, state, effort = (np.asarray(x, dtype=float) for x in (ep.action, ep.state, ep.effort))
    d1, d2 = np.zeros_like(action), np.zeros_like(action)
    d1[1:] = np.diff(action, axis=0)
    d2[2:] = np.diff(d1[1:], axis=0)
    residual = action - state
    delta, jerk, error, l2 = map(_norm, (d1, d2, residual, effort))
    tracking = _tracking_lag(error, residual, cfg)
    checks = {
        "TAIL_IDLE": _tail_idle(delta, cfg),
        "ACTION_JERK": _action_jerk(delta, jerk, d1, d2, baseline, cfg),
        "TRACKING_LAG": tracking,
        "GRIPPER_CHATTER": _gripper_chatter(d1, cfg),
        "EFFORT_SPIKE": _effort_spike(effort, l2, tracking[1], baseline, cfg),
    }
    metrics = {name: pair[0] for name, pair in checks.items()}
    events = [event for _, hits in checks.values() for event in hits]
    events.sort(key=lambda e: (e["severity"] != "FLAG", not e.get("physical_jam_risk"),
                               -_ratio(e), e["peak_frame"], e["rule"]))
    frames = set(range(0, n, cfg.sample_stride)) | {n - 1}
    for event in events:
        frames.update(event.get("burst_frames", []))
        for item in [event, *event.get("peaks", [])]:
            for point in ("start", "end", "peak"):
                if f"{point}_frame" in item:
                    frame = item[f"{point}_frame"]
                    frames.add(frame)
                    item[f"{point}_s"] = round(float(ep.timestamp[frame]), 5)
    indices = sorted(frames)
    left, right = cfg.gripper_indices
    series = {"frame_index": indices, "timestamp": ep.timestamp[indices].round(5).tolist()}
    for name, values in (
        ("action_delta_l2", delta), ("action_jerk_l2", jerk), ("tracking_error_l2", error),
        ("effort_l2", l2), ("left_gripper", action[:, left]), ("right_gripper", action[:, right]),
    ):
        series[name] = values[indices].round(6).tolist()
    return metrics, events, series


def run_qc(episodes: list[Episode], cfg: QCConfig = QCConfig()) -> tuple[dict, dict]:
    """先做门禁和全库标定，再输出可直接 JSON 序列化的诊断与降采样曲线。"""
    gates = [check_l0(ep, cfg) for ep in episodes]
    valid = [ep for ep, gate in zip(episodes, gates) if gate["passed"]]
    baseline = _calibrate(valid, cfg)
    results = {"standard_version": cfg.standard_version, "config": asdict(cfg), "channels": list(CHANNELS),
               "baselines": baseline, "episodes": []}
    curves = {"standard_version": cfg.standard_version, "fps": cfg.fps,
              "sample_stride": cfg.sample_stride, "episodes": []}
    for ep, gate in zip(episodes, gates):
        metrics, events, series = {}, [], {}
        status = "FLAG"
        if gate["passed"]:
            metrics, events, series = _evaluate(ep, cfg, baseline)
            status = events[0]["severity"] if events else "PASS"
        results["episodes"].append({
            "episode_index": ep.episode_index, "frame_count": len(ep.timestamp), "l0": gate,
            "status": status, "triggered_rules": [r for r in RULES if any(e["rule"] == r for e in events)],
            "metrics": metrics, "event_count": len(events),
            "flag_event_count": sum(e["severity"] == "FLAG" for e in events),
            "physical_jam_risk": any(e.get("physical_jam_risk", False) for e in events),
            "suggested_trim_frame": next((e["start_frame"] for e in events if e["rule"] == "TAIL_IDLE"), None),
            "top_anomaly_events": events,
        })
        curves["episodes"].append({"episode_index": ep.episode_index, **series})
    return results, curves
