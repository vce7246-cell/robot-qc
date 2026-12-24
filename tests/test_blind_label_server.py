"""只在临时目录验证读写与 HTTP 边界。"""

import csv
import json
import os
from http.client import HTTPConnection
from pathlib import Path
from runpy import run_path
from threading import Thread

import pytest

app = run_path(str(Path(__file__).resolve().parents[1] / "scripts/blind_label_server.py"))
fields = app["FIELDS"]


@pytest.fixture
def golden(tmp_path):
    path = tmp_path / "golden_set_20.csv"
    folder = tmp_path / "vlm_sheets_blind"
    folder.mkdir()
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for i in (1, 7, 32):
            photo = f"ep_{i:03d}.jpg"
            (folder / photo).write_bytes(b"blind image")
            cells = ["1", "1", "1", "1", "1", "NONE", "原备注"] if i == 7 else [""] * 7
            writer.writerow([i, f"data/processed/vlm_sheets_blind/{photo}", *cells])
    return path


def change(row, **patch):
    return {**app["public_row"](row), **dict.fromkeys(fields[2:6], "1"), "finalize": True, **patch}


def test_csv_round_trip_preserves_rows_header_notes_and_tags(golden):
    before = app["read_rows"](golden)
    note = '有遮挡, 请复核\n"透明杯"'
    payload = change(before[0], badcase_tags=["NONE", "GRASP_RETRY", "OCCLUSION", "GRASP_RETRY"],
                     m3_cup_placed="0", notes=note, sheet_path="../other.jpg", overall_success="1")
    app["save_row"](golden, payload)
    with golden.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == fields
        after = list(reader)
    assert after[1:] == before[1:]
    assert after[0]["sheet_path"] == before[0]["sheet_path"]
    assert after[0]["overall_success"] == "0"
    assert after[0]["badcase_tags"] == "OCCLUSION;GRASP_RETRY"
    assert after[0]["notes"] == note


def test_autosave_and_finalize_with_none(golden):
    raw = app["read_rows"](golden)
    app["save_row"](golden, change(raw[0], finalize=False, notes="先记下"))
    draft = app["read_rows"](golden)[0]
    assert draft["notes"] == "先记下" and draft["overall_success"] == ""
    app["save_row"](golden, change(draft, badcase_tags=[]))
    app["save_row"](golden, change(raw[1], finalize=False, m4_safe_retract=0))
    rows = app["read_rows"](golden)
    assert rows[0]["overall_success"] == "1" and rows[0]["badcase_tags"] == "NONE"
    assert rows[1]["overall_success"] == "0" and rows[2] == raw[2]
    with pytest.raises(app["ConflictError"]):
        app["save_row"](golden, change(raw[0]))
    assert app["read_rows"](golden) == rows


def test_refused_atomic_replace_preserves_original(golden, monkeypatch):
    old = golden.read_bytes()

    def blocked(src, dest):
        assert Path(src).parent == dest.parent
        raise PermissionError

    monkeypatch.setattr(os, "replace", blocked)
    with pytest.raises(PermissionError):
        app["save_row"](golden, change(app["read_rows"](golden)[0]))
    assert old == golden.read_bytes()
    assert not list(golden.parent.glob("*.tmp"))


@pytest.mark.parametrize("patch", [dict(m2_lid_closed=2), dict(badcase_tags=["OTHER"]), dict(episode_index=9)])
def test_invalid_input_never_changes_file(golden, patch):
    old = golden.read_bytes()
    with pytest.raises(ValueError):
        app["save_row"](golden, change(app["read_rows"](golden)[0], **patch))
    assert golden.read_bytes() == old


def test_reject_nonblind_path(golden):
    golden.write_bytes(golden.read_bytes().replace(b"vlm_sheets_blind", b"vlm_sheets"))
    with pytest.raises(ValueError):
        app["read_rows"](golden)


def test_loopback_routes_and_save(golden):
    with app["make_server"](golden, 0) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            conn = HTTPConnection(*server.server_address, timeout=3)
            for route, code in [("/", 200), ("/sheet/1.jpg", 200), ("/sheet/2.jpg", 404),
                                ("/.env", 404), ("/../vlm_sheets/ep_001.jpg", 404),
                                ("/data/processed/l1_qc_results.json", 404), ("/api/rows", 200)]:
                conn.request("GET", route)
                res = conn.getresponse()
                assert res.status == code
                body = res.read()
                assert all(word not in body for word in (b"FLAG", b"WARN", b"TRIM_PT", b"l1_qc"))
            rows = json.loads(body)
            assert "sheet_path" not in rows[0]
            payload = json.dumps(change(app["read_rows"](golden)[0]))
            for origin, code in [("https://other.invalid", 403), (f"http://127.0.0.1:{server.server_port}", 200)]:
                conn.request("POST", "/api/save", payload, {"Content-Type": "application/json", "Origin": origin})
                res = conn.getresponse()
                assert res.status == code
                res.read()
            assert app["read_rows"](golden)[0]["overall_success"] == "1"
            conn.close()
        finally:
            server.shutdown()
            thread.join()
