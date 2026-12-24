"""从 LeRobot v3.0 原始视频生成 VLM 拼图及无 L1 提示的盲标材料。"""

import csv
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/aloha_static_coffee"
OUT = ROOT / "data/processed"
SHEETS = OUT / "vlm_sheets"
BLIND = OUT / "vlm_sheets_blind"
CSV_PATH = OUT / "golden_set_20.csv"
FIELDS = ("episode_index", "sheet_path", "m1_capsule_loaded", "m2_lid_closed", "m3_cup_placed",
          "m4_safe_retract", "overall_success", "badcase_tags", "notes")
SEED = 42
WIDTH, HEIGHT, BAR = 320, 240, 30


def select_golden(results):
    pool = sorted(r["episode_index"] for r in results["episodes"] if r["status"] in ("PASS", "WARN"))
    high = results["summary"]["priority_top10"]
    selected = sorted(high + random.Random(SEED).sample(pool, 10))
    if len(selected) != len(set(selected)) or len(selected) != 20:
        raise ValueError("Expected ten priority episodes and ten distinct controls")
    return selected


def plan(row, fps, blind=False):
    """每格为（相机名，局部帧号，附加标记）。盲标版对所有样本使用相同的固定时间点。"""
    last = row["frame_count"] - 1
    trim = None if blind else row["suggested_trim_frame"]
    events = [] if blind else row["top_anomaly_events"]
    tiles = [("cam_high", round(t * fps), "") for t in (3, 7, 10.5, 14)]
    tiles.append(("cam_high", trim, "TRIM_PT") if trim is not None else ("cam_high", round(18.5 * fps), ""))
    tiles.extend([("cam_high", last, ""), ("cam_low", last, "")])
    if events:
        top = events[0]
        tiles.append(("cam_high", top["peak_frame"], top["rule"]))
    else:
        tiles.append(("cam_low", round(10.5 * fps), ""))
    return tiles


def read_frame(cap, camera, span, frame, fps):
    start = round(span["from_timestamp"] * fps)
    stop = round(span["to_timestamp"] * fps)
    absolute = start + frame
    if not start <= absolute < stop or not cap.set(cv2.CAP_PROP_POS_FRAMES, absolute):
        raise ValueError(f"Invalid seek to {absolute} in [{start}, {stop})")
    ok, image = cap.read()
    actual = cap.get(cv2.CAP_PROP_POS_MSEC) * fps / 1000
    if not ok or not np.isclose(actual, absolute, rtol=0, atol=1e-3):
        raise ValueError(f"Requested frame {absolute}, decoded {actual}")
    if camera == "cam_low":
        # 原始平视相机横装，顺时针旋正后保留完整画幅，不拉伸杯子或裁掉顶盖。
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        w = round(HEIGHT * image.shape[1] / image.shape[0])
        left = (WIDTH - w) // 2
        frame_area = np.full((HEIGHT, WIDTH, 3), (27, 21, 15), dtype=np.uint8)
        frame_area[:, left:left+w] = cv2.resize(image, (w, HEIGHT), interpolation=cv2.INTER_AREA)
        return frame_area
    return cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


def draw_tile(image, number, camera, frame, fps, tag):
    tile = np.full((HEIGHT + BAR, WIDTH, 3), (39, 29, 20), dtype=np.uint8)
    tile[BAR:] = image
    font = cv2.FONT_HERSHEY_DUPLEX
    for x, text in ((9, f"#{number}"), (42, camera), (127, f"{frame/fps:.2f}s")):
        cv2.putText(tile, text, (x, 20), font, 0.47, (255, 255, 255), 1, cv2.LINE_AA)
    if tag:
        scale = min(0.44, 120 / cv2.getTextSize(tag, font, 1, 1)[0][0])
        width = cv2.getTextSize(tag, font, scale, 1)[0][0]
        cv2.putText(tile, tag, (WIDTH - width - 9, 20), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
        if number == 8:
            cv2.rectangle(tile, (1, 1), (WIDTH - 2, HEIGHT + BAR - 2), (35, 44, 242), 3)
    return tile


def write_sheet(path, tiles, frames, fps):
    cells = [draw_tile(frames[cam, f], i, cam, f, fps, tag)
             for i, (cam, f, tag) in enumerate(tiles, start=1)]
    sheet = np.vstack((np.hstack(cells[:4]), np.hstack(cells[4:])))
    if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError(f"Failed to save {path}")


def main():
    results = json.loads((OUT / "l1_qc_results.json").read_text(encoding="utf-8"))
    if results["standard_version"] != "V1.1" or len(results["episodes"]) != 50:
        raise ValueError("Run 03_run_l1_qc.py on the 50-episode dataset first")
    fps = results["config"]["fps"]
    selected = select_golden(results)
    if CSV_PATH.exists():
        with CSV_PATH.open(encoding="utf-8-sig", newline="") as stream:
            if any(row.get(key) for row in csv.DictReader(stream) for key in FIELDS[2:]):
                raise FileExistsError(f"Preserving existing human annotations in {CSV_PATH}")

    SHEETS.mkdir(parents=True, exist_ok=True)
    BLIND.mkdir(parents=True, exist_ok=True)
    videos = {}
    try:
        for cam in ("cam_high", "cam_low"):
            path = RAW / f"videos/observation.images.{cam}/chunk-000/file-000.mp4"
            cap = videos[cam] = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
            if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS) != fps:
                raise ValueError(f"Cannot open {path} at {fps} FPS")
        for n, row in enumerate(results["episodes"], 1):
            idx = row["episode_index"]
            name = f"ep_{idx:03d}.jpg"
            variants = {SHEETS: plan(row, fps)}
            if idx in selected:
                variants[BLIND] = plan(row, fps, blind=True)
            # 共享帧只解码一次，红框和标签绘制在独立的图块上。
            keys = sorted({(cam, f) for tiles in variants.values() for cam, f, _ in tiles})
            frames = {(cam, f): read_frame(videos[cam], cam, row["video_ranges"][cam], f, fps)
                      for cam, f in keys}
            for folder, tiles in variants.items():
                write_sheet(folder / name, tiles, frames, fps)
            if n % 10 == 0:
                print(f"VLM sheets: {n}/50", flush=True)
    finally:
        for cap in videos.values():
            cap.release()

    with CSV_PATH.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for idx in selected:
            path = BLIND / f"ep_{idx:03d}.jpg"
            writer.writerow({"episode_index": idx, "sheet_path": path.relative_to(ROOT).as_posix()})
    print(f"Blind sheets: {len(selected)}, CSV: {CSV_PATH.relative_to(ROOT)}")
    print("Sample counts:", Counter(r["status"] for r in results["episodes"] if r["episode_index"] in selected))


if __name__ == "__main__":
    main()
