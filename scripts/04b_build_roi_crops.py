"""从两路原始长视频截取 21.98 秒末帧，按原像素拼接 V2 托盘特写。"""

import json
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/aloha_static_coffee"
PROCESSED = ROOT / "data/processed"
OUT = PROCESSED / "vlm_roi_v2"
# EP 000、006、010、011 定框。坐标为旋正后的 [x0, y0, x1, y1)，保留最右侧夹爪。
BOXES = {"cam_high": (160, 0, 640, 448), "cam_low": (48, 112, 480, 560)}
CHECK_IDS = (0, 6, 10, 11)
BAR, GAP = 36, 8
DARK = (34, 25, 18)


def last_frame(cap, cam, row, fps):
    span = row["video_ranges"][cam]
    start = round(span["from_timestamp"] * fps)
    stop = round(span["to_timestamp"] * fps)
    if stop - start != row["frame_count"] or row["frame_count"] != 1100:
        raise ValueError(f"Invalid {cam} episode range {start}:{stop}")
    # v3.0 的 to_timestamp 是开区间右端点，最后一帧为局部帧 1099。
    if not cap.set(cv2.CAP_PROP_POS_FRAMES, stop - 1):
        raise ValueError(f"Cannot seek {cam} to {stop - 1}")
    ok, image = cap.read()
    actual = cap.get(cv2.CAP_PROP_POS_MSEC) * fps / 1000
    if not ok or image.shape[:2] != (480, 640) or not np.isclose(actual, stop - 1, atol=1e-3, rtol=0):
        raise ValueError(f"Unexpected {cam} frame at {actual}, expected {stop - 1}")
    if cam == "cam_low":
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    x0, y0, x1, y1 = BOXES[cam]
    return image[y0:y1, x0:x1]


def label_bar(font):
    bar = np.full((BAR, 480 + GAP + 432, 3), DARK, np.uint8)
    for x, label in ((14, "#A  cam_high  21.98s   托盘原分辨率特写"),
                     (480 + GAP + 14, "#B  cam_low  21.98s   平视原分辨率特写")):
        cv2.putText(bar, label, (x, 25), (255, 255, 255), font, 18)
    return bar


def save(name, image):
    if not cv2.imwrite(str(OUT / name), image, [cv2.IMWRITE_JPEG_QUALITY, 96]):
        raise OSError(f"Cannot write {name}")


def main():
    results = json.loads((PROCESSED / "l1_qc_results.json").read_text(encoding="utf-8"))
    fps = results["config"]["fps"]
    rows = results["episodes"]
    if fps != 50 or sorted(r["episode_index"] for r in rows) != list(range(50)):
        raise ValueError("Expected 50 ALOHA coffee episodes at 50 FPS")
    font_path = Path(os.environ.get("WINDIR", "")) / "Fonts/msyhbd.ttc"
    if not font_path.is_file():
        raise FileNotFoundError("生成中文标签需要 Windows 字体目录中的 msyhbd.ttc")
    font = cv2.FontFace(str(font_path))
    bar = label_bar(font)
    gap = np.full((448, GAP, 3), DARK, np.uint8)
    OUT.mkdir(parents=True, exist_ok=True)
    check, videos = {}, {}
    try:
        for cam in BOXES:
            path = RAW / f"videos/observation.images.{cam}/chunk-000/file-000.mp4"
            cap = videos[cam] = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
            if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS) != fps:
                raise ValueError(f"Cannot open {path} at {fps} FPS")
        for row in rows:
            idx = row["episode_index"]
            high, low = (last_frame(videos[cam], cam, row, fps) for cam in BOXES)
            sheet = np.vstack((bar, np.hstack((high, gap, low))))
            save(f"ep_{idx:03d}.jpg", sheet)
            if idx in CHECK_IDS:
                heading = np.full_like(bar, (51, 42, 29))
                cv2.putText(heading, f"EP_{idx:03d}", (14, 25), (255, 255, 255), font, 19)
                check[idx] = np.vstack((heading, sheet))
    finally:
        for cap in videos.values():
            cap.release()
    a, b, c, d = (check[i] for i in CHECK_IDS)
    save("_sanity_check.jpg", np.vstack((np.hstack((a, b)), np.hstack((c, d)))))
    print(f"{len(rows)} native ROI pairs, 21.98 s, {sheet.shape[1]}x{sheet.shape[0]}, check {CHECK_IDS}")


if __name__ == "__main__":
    main()
