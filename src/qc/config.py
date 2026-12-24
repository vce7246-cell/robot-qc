"""RoboQC V1.1 参数、历史 V1 对照和 ALOHA 通道顺序。"""

from dataclasses import dataclass


CHANNELS = tuple(
    f"{side}_{joint}"
    for side in ("left", "right")
    for joint in ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate", "gripper")
)


@dataclass(frozen=True)
class QCConfig:
    standard_version: str = "V1.1"
    fps: int = 50
    dt_tolerance_s: float = 0.005
    gripper_indices: tuple[int, int] = (6, 13)
    gripper_min: float = -0.10
    gripper_max: float = 1.10

    tail_candidate_delta: float = 0.01
    tail_candidate_s: float = 1.5
    tail_severe_delta: float = 0.005
    tail_severe_s: float = 1.0
    action_delta_threshold: float = 0.072
    jerk_percentile: float = 99.9
    jerk_window_percentile: float = 99.5
    jerk_window_frames: int = 25
    jerk_window_min_hits: int = 3

    startup_frames: int = 25
    tracking_threshold: float = 0.22
    tracking_min_frames: int = 10
    tracking_peak_threshold: float = 0.25
    chatter_window_frames: int = 50
    chatter_delta: float = 0.015
    chatter_min_flips: int = 4
    effort_percentile: float = 99.9
    effort_min_frames: int = 10
    effort_multi_channels: int = 2
    jam_window_s: float = 0.5

    sample_stride: int = 5


V1_CONFIG = QCConfig(
    standard_version="V1",
    action_delta_threshold=0.055,
    jerk_percentile=99.5,
    tracking_threshold=0.19,
    effort_percentile=99.5,
    effort_min_frames=5,
)
