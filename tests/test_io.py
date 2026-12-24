import cv2
import numpy as np
import pandas as pd


def test_parquet_roundtrip(tmp_path):
    path = tmp_path / "episode.parquet"
    samples = pd.DataFrame({"frame_index": [0, 1], "timestamp": [0.0, 0.05]})
    samples.to_parquet(path, engine="pyarrow", index=False)

    pd.testing.assert_frame_equal(pd.read_parquet(path, engine="pyarrow"), samples)


def test_mp4_roundtrip(tmp_path):
    path = str(tmp_path / "camera.mp4")
    frame = np.full((48, 64, 3), 128, dtype=np.uint8)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 20, (64, 48))
    assert writer.isOpened()
    writer.write(frame)
    writer.release()

    video = cv2.VideoCapture(path)
    ok, decoded = video.read()
    video.release()
    assert ok
    assert decoded.shape == frame.shape
