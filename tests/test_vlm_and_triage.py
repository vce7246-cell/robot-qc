"""L2 / L3 离线回归。HTTP 传输被替换，不调用任何真实模型。"""

import base64
import csv
import hashlib
import json
from pathlib import Path
from runpy import run_path
from unittest.mock import Mock

import pytest

from qc import vlm_audit as vlm
from qc.eval_vlm import evaluate, markdown
from qc.prompts import MILESTONES, PROMPT_V1, build_prompt
from qc.triage import triage_episode

cli = run_path(str(Path(__file__).resolve().parents[1] / "scripts/05_run_l2_and_triage.py"))["main"]
CONFIG = vlm.VLMConfig("http://127.0.0.1/v1", "test-model", "<test-only>")


def signal(idx=0, status="PASS", tail=False, gate=True):
    return {
        "episode_index": idx, "status": status, "l0": {"passed": gate},
        "triggered_rules": ["TAIL_IDLE"] if tail else [], "suggested_trim_frame": 987 if tail else None,
        "top_anomaly_events": [{"rule": "TAIL_IDLE", "peak_s": 21.98, "peak_frame": 1099}] if tail else [],
        "dataset_from_index": 1100 * idx, "frame_count": 1100, "video_ranges": {},
    }


def prediction(success=True, confidence=0.91, tags=None, tail=False):
    milestones = dict.fromkeys(MILESTONES, True)
    milestones["m3_cup_placed"] = success
    return {"milestones": milestones, "overall_success": success, "confidence": confidence,
            "badcase_tags": tags or (["DEAD_TAIL_CONFIRMED"] if tail else ["NONE"]),
            "dead_tail_confirmed": tail, "visual_evidence": dict.fromkeys(MILESTONES, "#6 21.98s 样例"),
            "reasoning": "测试数据"}


def v2_prediction(grade="CENTERED"):
    ok = grade == "CENTERED"
    return {**prediction(ok, tags=["NONE"] if ok else ["STAGE_INCOMPLETE"]),
            "cup_alignment": {"left_right_margin": "左右对比", "front_back_margin": "前后对比", "grade": grade}}


def response(data):
    return {"choices": [{"message": {"content": json.dumps(data)}}],
            "usage": {"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250}}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("测试禁止真实网络连接")
    monkeypatch.setattr(vlm.http.client, "HTTPConnection", unexpected)
    monkeypatch.setattr(vlm.http.client, "HTTPSConnection", unexpected)
    for name in ("VLM_BASE_URL", "VLM_MODEL", "VLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def fixture_project(tmp_path):
    data = tmp_path / "data/processed"
    sheets = data / "vlm_sheets"
    sheets.mkdir(parents=True)
    crops = data / "vlm_roi_v2"
    crops.mkdir()
    rows = [signal(0), signal(1, "FLAG"), signal(2, tail=True), signal(5), signal(7, gate=False)]
    for row in rows:
        idx = row["episode_index"]
        (sheets / f"ep_{idx:03d}.jpg").write_bytes(b"jpeg" + bytes([idx]))
        (crops / f"ep_{idx:03d}.jpg").write_bytes(b"crop" + bytes([idx]))
    vlm.write_json(data / "l1_qc_results.json", {"dataset_id": "fixture", "standard_version": "V1.1",
                                                "episodes": rows})
    vlm.write_json(data / "l1_timeseries.json", {"episodes": [{"episode_index": r["episode_index"]} for r in rows]})
    with (data / "golden_set_20.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["episode_index", "sheet_path", *MILESTONES, "overall_success", "badcase_tags", "notes"])
        for idx in (1, 2, 5, 7):
            writer.writerow([idx, f"blind/{idx}.jpg", "", "", "", "", "", "", ""])
    return data


def test_config_and_prompt_contract(tmp_path):
    env = tmp_path / ".env"
    env.write_text(f"# local\nVLM_BASE_URL={CONFIG.base_url}/\nVLM_MODEL='test-model'\n"
                   f"VLM_API_KEY={CONFIG.api_key}\n", encoding="utf-8-sig")
    assert vlm.VLMConfig.from_env(env) == CONFIG
    assert CONFIG.api_key not in repr(CONFIG)
    text = build_prompt(signal(1, "FLAG", tail=True))
    assert all(k in text for k in MILESTONES)
    assert all(x in text for x in ("DATASET_META_MISMATCH", "TAIL_IDLE", "987", "21.98", "FLAG"))
    assert "badcase_tags" in text and "visual_evidence" in text


def test_v2_image_order_hash_and_v1_isolation(fixture_project, monkeypatch):
    assert hashlib.sha256(PROMPT_V1.encode()).hexdigest() == "14160a8490ef0be9cf1f5c3f8db6a66e5978a224da947d7afa03e1f4411d8ecd"
    path = fixture_project
    monkeypatch.setattr(vlm, "INTERVAL", 0)
    post = Mock(side_effect=[(200, response(prediction())), (200, response(v2_prediction())),
                             (200, response(v2_prediction("OFF_CENTER")))])
    monkeypatch.setattr(vlm, "post_chat", post)
    old = vlm.Auditor(path, path, "v1", CONFIG)
    v1 = old.audit(signal())
    assert v1["input_hash"] == hashlib.sha256(build_prompt(signal()).encode() + b"jpeg\x00").hexdigest()
    assert len(post.call_args.args[1]["messages"][0]["content"]) == 2
    before = (old.cache / "ep_000.json").read_bytes()
    new = vlm.Auditor(path, path, "v2", CONFIG)
    first = new.audit(signal())
    parts = post.call_args.args[1]["messages"][0]["content"]
    assert [x["type"] for x in parts] == ["text", "image_url", "image_url"]
    assert all(s in parts[0]["text"] for s in ("#A", "#B", "cup_alignment", "SLIGHT_OFFSET", "0.80"))
    assert [base64.b64decode(x["image_url"]["url"].split(",")[1]) for x in parts[1:]] == [b"jpeg\x00", b"crop\x00"]
    assert new.audit(signal()) == first and post.call_count == 2
    (path / "vlm_roi_v2/ep_000.jpg").write_bytes(b"changed")
    assert new.audit(signal())["input_hash"] != first["input_hash"]
    assert old.audit(signal()) == v1 and (old.cache / "ep_000.json").read_bytes() == before
    assert post.call_count == 3


def test_v2_1_uses_both_images_and_isolated_cache_and_exports(fixture_project, tmp_path, monkeypatch):
    p = fixture_project
    for folder in (p, p / "v2", p / "vlm_cache/v1", p / "vlm_cache/v2", tmp_path / "docs"):
        folder.mkdir(exist_ok=True, parents=True)
    legacy = [folder / name for folder in (p, p / "v2") for name in
              ("train_ready_manifest.json", "workbench_bundle.json", "vlm_eval.json", "vlm_eval.md")]
    for v in ("v1", "v2"):
        legacy.extend([p / "vlm_cache" / v / "ep_001.json", tmp_path / "docs" / f"day3_vlm_eval_{v}.md"])
    for path in legacy:
        path.write_bytes(b"historical")
    before = (p / "golden_set_20.csv").read_bytes()
    post = Mock(return_value=(200, response({**v2_prediction("SLIGHT_OFFSET"), "confidence": 0.93})))
    monkeypatch.setattr(vlm, "post_chat", post)
    monkeypatch.setattr(vlm, "INTERVAL", 0)
    monkeypatch.setattr(vlm.VLMConfig, "from_env", lambda path: CONFIG)
    args = ["--scope", "golden", "--prompt-version", "v2_1", "--eval-golden"]
    assert cli(args, root=tmp_path) == 0
    assert post.call_count == 3
    parts = post.call_args_list[0].args[1]["messages"][0]["content"]
    assert [part["type"] for part in parts] == ["text", "image_url", "image_url"]
    assert [base64.b64decode(part["image_url"]["url"].split(",")[1]) for part in parts[1:]] == [b"jpeg\x01", b"crop\x01"]
    assert all(s in parts[0]["text"] for s in ("0.65", "0.80", "毫米级", "SLIGHT_OFFSET", "STAGE_INCOMPLETE"))
    assert len(list((p / "vlm_cache/v2_1").glob("*.json"))) == 3
    bundle = json.loads((p / "v2_1/workbench_bundle.json").read_text(encoding="utf-8"))
    assert bundle["summary"] == {"AUTO_PASS": 0, "NEED_REVIEW": 3, "AUTO_REJECT": 1}
    assert bundle["episodes"][0]["roi_path"] == "data/processed/vlm_roi_v2/ep_001.jpg"
    assert all("cup_alignment_borderline" in row["reason_codes"] for row in bundle["episodes"][:3])
    assert json.loads((p / "v2_1/train_ready_manifest.json").read_text(encoding="utf-8"))["episodes"] == []
    report = (tmp_path / "docs/day3_vlm_eval_v2_1.md").read_text(encoding="utf-8")
    assert "Prompt V2.1" in report and "920×484" in report
    assert cli(args[2:], root=tmp_path) == 0 and post.call_count == 3
    (p / "vlm_roi_v2/ep_001.jpg").write_bytes(b"changed")
    with pytest.raises(ValueError, match="缓存"):
        cli(args[2:], root=tmp_path)
    assert post.call_count == 3 and all(f.read_bytes() == b"historical" for f in legacy)
    assert (p / "golden_set_20.csv").read_bytes() == before


@pytest.mark.parametrize("success", [True, False])
@pytest.mark.parametrize("confidence", [0.72, 0.85, 0.93, 1.0])
def test_v2_1_borderline_never_auto_passes_or_rejects(success, confidence):
    sample = {**v2_prediction("SLIGHT_OFFSET"), "overall_success": success, "confidence": confidence}
    original = json.dumps(sample)
    result = triage_episode(signal(), vlm.validate_result(sample, "v2_1"), version="v2_1")
    assert result["decision"] == "NEED_REVIEW" and result["quality_score"] <= 84
    assert "cup_alignment_borderline" in result["reason_codes"]
    assert "HIGH_CONFIDENCE_FAILURE" not in result["reason_codes"]
    assert json.dumps(sample) == original
    if not success and confidence >= 0.85:
        assert triage_episode(signal(), sample, "v2")["decision"] == "AUTO_REJECT"


@pytest.mark.parametrize("key", ("m1_capsule_loaded", "m2_lid_closed", "m4_safe_retract"))
def test_v2_1_other_hard_failure_overrides_borderline(key):
    sample = {**v2_prediction("SLIGHT_OFFSET"), "confidence": 0.85}
    sample["milestones"][key] = False
    result = triage_episode(signal(), sample, "v2_1")
    assert result["decision"] == "AUTO_REJECT" and result["quality_score"] == 0
    assert "cup_alignment_borderline" not in result["reason_codes"]
    sample["confidence"] = 0.79
    assert triage_episode(signal(), sample, "v2_1")["decision"] == "NEED_REVIEW"


@pytest.mark.parametrize("grade", ["OFF_CENTER", "TILTED_OR_MISSING"])
def test_v2_1_hard_grade_and_gates(grade):
    sample = v2_prediction(grade)
    if grade == "TILTED_OR_MISSING":
        sample["badcase_tags"] = ["SLIP_OR_COLLISION"]
        with pytest.raises(ValueError):
            vlm.validate_result(sample, "v2")
    assert vlm.validate_result(sample, "v2_1") == sample
    assert triage_episode(signal(), sample, "v2_1")["decision"] == "AUTO_REJECT"
    sample["overall_success"] = True
    assert triage_episode(signal(), sample, "v2_1")["decision"] == "AUTO_REJECT"
    assert triage_episode(signal(), v2_prediction(), "v2_1")["decision"] == "AUTO_PASS"
    assert triage_episode(signal(gate=False), None, "v2_1")["reason_codes"] == ["L0_FAILED"]


def test_missing_roi_never_sends_a_single_image_for_v2(fixture_project, monkeypatch):
    post = Mock()
    monkeypatch.setattr(vlm, "post_chat", post)
    (fixture_project / "vlm_roi_v2/ep_000.jpg").unlink()
    with pytest.raises(FileNotFoundError):
        vlm.Auditor(fixture_project, fixture_project, "v2", CONFIG).audit(signal())
    post.assert_not_called()


@pytest.mark.parametrize("bad", [None, {}, {"grade": "CENTERED"}, {"grade": "UNKNOWN", "left_right_margin": "x",
                                "front_back_margin": "y"}, {"grade": "CENTERED", "left_right_margin": " ",
                                "front_back_margin": "y"}, {**v2_prediction()["cup_alignment"], "extra": 1}])
def test_cup_alignment_schema(bad):
    with pytest.raises(ValueError, match="cup_alignment"):
        vlm.validate_result({**v2_prediction(), "cup_alignment": bad}, "v2")


def test_alignment_required_only_in_v2():
    assert vlm.validate_result(v2_prediction(), "v2") == v2_prediction()
    with pytest.raises(ValueError):
        vlm.validate_result(v2_prediction(), "v1")
    with pytest.raises(ValueError):
        vlm.validate_result(prediction(), "v2")
    with pytest.raises(ValueError, match="STAGE_INCOMPLETE"):
        vlm.validate_result({**v2_prediction("SLIGHT_OFFSET"), "badcase_tags": ["NONE"]}, "v2")
    with pytest.raises(ValueError, match="M3"):
        vlm.validate_result({**prediction(False), "cup_alignment": v2_prediction()["cup_alignment"]}, "v2")


@pytest.mark.parametrize("grade", ["SLIGHT_OFFSET", "OFF_CENTER", "TILTED_OR_MISSING"])
def test_l3_blocks_even_incorrectly_successful_noncentered_output(grade):
    data = v2_prediction(grade)
    assert vlm.validate_result(data, "v2") == data
    assert triage_episode(signal(), data)["decision"] == "AUTO_REJECT"
    inconsistent = {**prediction(True, .99), "cup_alignment": data["cup_alignment"]}
    review = triage_episode(signal(), vlm.validate_result(inconsistent, "v2"))
    assert review["decision"] == "NEED_REVIEW" and review["quality_score"] == 84
    assert "cup_alignment_not_centered" in review["reason_codes"]
    assert triage_episode(signal(), v2_prediction())["decision"] == "AUTO_PASS"
    assert triage_episode(signal(gate=False), inconsistent)["decision"] == "AUTO_REJECT"


@pytest.mark.parametrize("key,bad", [
    ("overall_success", "true"), ("milestones", {}), ("confidence", 1.01), ("confidence", True),
    ("badcase_tags", ["NONE", "OCCLUSION"]), ("badcase_tags", ["BOGUS"]), ("dead_tail_confirmed", True),
    ("visual_evidence", {}), ("reasoning", ""),
])
def test_untrusted_model_output_is_validated(key, bad):
    with pytest.raises(ValueError):
        vlm.validate_result({**prediction(), key: bad})


def test_smoke_uses_exactly_one_image_and_no_cached_answer(fixture_project, monkeypatch, capsys):
    row = signal(0, "WARN", tail=True)
    reply = response({"camera": "cam_high", "time_s": 21.98, "tag": "TAIL_IDLE", "visible_objects": "cup"})
    post = Mock(return_value=(200, reply))
    monkeypatch.setattr(vlm, "post_chat", post)
    audit = vlm.Auditor(fixture_project, fixture_project, config=CONFIG)
    assert audit.smoke(row)
    assert post.call_count == 1
    items = post.call_args.args[1]["messages"][0]["content"]
    assert [x["type"] for x in items] == ["text", "image_url"]
    assert "TAIL_IDLE" not in items[0]["text"] and "21.98" not in items[0]["text"]
    url = items[1]["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,") and base64.b64decode(url.split(",")[1]) == b"jpeg\x00"
    printed = capsys.readouterr().out
    assert all(x in printed for x in ("HTTP 200", "250", "choices", "cup", "匹配"))
    assert not audit.cache.exists()


@pytest.mark.parametrize("status", [200, 429, 500])
def test_smoke_does_not_retry_or_accept_text_only(fixture_project, monkeypatch, status):
    post = Mock(return_value=(status, response({"camera": None, "time_s": None})))
    monkeypatch.setattr(vlm, "post_chat", post)
    assert not vlm.Auditor(fixture_project, fixture_project, config=CONFIG).smoke(signal())
    assert post.call_count == 1


@pytest.mark.parametrize("status,second", [(201, 21.98), (200, 21.981)])
def test_smoke_requires_http_200_and_exact_timestamp(fixture_project, monkeypatch, status, second):
    body = response({"camera": "cam_high", "time_s": second, "tag": "TAIL_IDLE"})
    post = Mock(return_value=(status, body))
    monkeypatch.setattr(vlm, "post_chat", post)
    assert not vlm.Auditor(fixture_project, fixture_project, config=CONFIG).smoke(signal(tail=True))
    assert post.call_count == 1


def test_batch_serial_retry_and_cache_invalidation(fixture_project, monkeypatch):
    post = Mock(side_effect=[(429, {}), (503, {}), (200, response({"wrong": "schema"})),
                             (200, response(prediction())), (200, response(prediction()))])
    sleep = Mock()
    monkeypatch.setattr(vlm, "post_chat", post)
    monkeypatch.setattr(vlm.time, "sleep", sleep)
    client = vlm.Auditor(fixture_project, fixture_project, config=CONFIG)
    result = client.audit(signal())
    assert result["attempts"] == 4 and result["usage"]["total_tokens"] == 250
    assert result["elapsed_s"] >= 0 and not result["mock"]
    assert client.audit(signal()) == result and post.call_count == 4
    assert (client.cache / "ep_000.json").is_file()
    client.audit(signal(0, tail=True))
    assert post.call_count == 5 and sleep.call_count == 4
    assert vlm.TIMEOUT == 90 and vlm.INTERVAL == 1.5
    assert all(0 < call.args[0] <= 1.5 for call in sleep.call_args_list)
    assert CONFIG.api_key not in (client.cache / "ep_000.json").read_text(encoding="utf-8")


@pytest.mark.parametrize("status,attempts", [(401, 1), (429, 4), (500, 4)])
def test_failed_call_is_not_cached(fixture_project, monkeypatch, status, attempts):
    post = Mock(return_value=(status, {}))
    monkeypatch.setattr(vlm, "post_chat", post)
    monkeypatch.setattr(vlm.time, "sleep", Mock())
    client = vlm.Auditor(fixture_project, fixture_project, config=CONFIG)
    with pytest.raises(RuntimeError):
        client.audit(signal())
    assert post.call_count == attempts and not client.cache.exists()


@pytest.mark.parametrize("reply", [(429, {}), (500, {}), (200, response({})), (201, response(prediction())),
                                   TimeoutError("mock timeout")])
def test_golden_eval_stops_at_first_error(fixture_project, tmp_path, monkeypatch, reply):
    post = Mock(side_effect=[reply])
    monkeypatch.setattr(vlm, "post_chat", post)
    monkeypatch.setattr(vlm, "INTERVAL", 0)
    monkeypatch.setattr(vlm.VLMConfig, "from_env", lambda path: CONFIG)
    with pytest.raises(RuntimeError, match="EP 001"):
        cli(["--scope", "golden", "--prompt-version", "v1", "--eval-golden"], root=tmp_path)
    assert post.call_count == 1
    assert not (fixture_project / "vlm_cache").exists()
    assert not (tmp_path / "docs/day3_vlm_eval_v1.md").exists()


@pytest.mark.parametrize("l1,l2,decision,score", [
    (signal(gate=False), None, "AUTO_REJECT", 0),
    (signal(status="FLAG"), prediction(False, .85), "AUTO_REJECT", 0),
    (signal(), prediction(False, .8), "NEED_REVIEW", 20),
    (signal(), prediction(True, .8), "NEED_REVIEW", 80),
    (signal(status="FLAG"), prediction(True, .99), "NEED_REVIEW", 84),
    (signal(tail=True), prediction(tail=True), "NEED_REVIEW", 84),
    (signal(), prediction(tags=["GRASP_RETRY"]), "NEED_REVIEW", 84),
    (signal(status="WARN"), prediction(True, .85), "AUTO_PASS", 85),
    (signal(), prediction(True, .98, tail=True), "AUTO_PASS", 98),
])
def test_priority_and_scores(l1, l2, decision, score):
    out = triage_episode(l1, l2)
    assert (out["decision"], out["quality_score"]) == (decision, score)
    assert out["usable_frame_range"] == [0, 986 if l1["suggested_trim_frame"] and l2["dead_tail_confirmed"] else 1099]


def test_unconfirmed_tail_still_requires_review():
    out = triage_episode(signal(tail=True), prediction())
    assert out["reason_codes"] == ["TAIL_IDLE"] and out["usable_frame_range"] == [0, 1099]


def test_golden_metrics_include_only_real_labeled_pairs():
    gold, audits = [], {}
    for i, (truth, guess) in enumerate([(1, 1), (1, 0), (0, 0), (0, 1), (0, 1), (1, 1)]):
        human = prediction(bool(truth))
        gold.append({"episode_index": str(i), "overall_success": str(truth) if i != 4 else "",
                     **{k: str(int(v)) for k, v in human["milestones"].items()}})
        audits[i] = {"result": prediction(bool(guess)), "mock": i == 5, "usage": {"prompt_tokens": 100}}
    result = evaluate(gold, audits, {"0": 1000, "1": 1000, "5": 100000})
    assert result["evaluated"] == 4 and result["mock_excluded"] == 1 and result["pending"] == 1
    assert result["confusion_matrix"] == {"TP": 1, "FP": 1, "TN": 1, "FN": 1}
    assert [result[k] for k in ("accuracy", "precision", "recall", "f1")] == [0.5]*4
    assert list(result["milestone_accuracy"].values()) == [1.0, 1.0, 0.5, 1.0]
    assert [e["episode_index"] for e in result["errors"]] == [1, 3]
    assert "M3 1→0" in markdown(result) and "M3 0→1" in markdown(result)
    assert markdown(result).count("#6 21.98s 样例") == 8
    assert result["tokens"]["measured_saving_rate"] == .9
    assert result["tokens"]["input"] == 500 and result["tokens"]["output"] is None
    assert "97.44%" in markdown(result)
    assert evaluate(gold, {})["accuracy"] is None


def test_cli_offline_scope_and_manifest(fixture_project, tmp_path):
    path = fixture_project
    before = (path / "golden_set_20.csv").read_bytes()
    assert cli(["--scope", "golden", "--dry-run"], root=tmp_path) == 0
    output = path / "dry_run"
    bundle = json.loads((output / "workbench_bundle.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "train_ready_manifest.json").read_text(encoding="utf-8"))
    assert manifest["mock"] and bundle["mock"] and not (path / "train_ready_manifest.json").exists()
    assert bundle["summary"] == {"AUTO_PASS": 1, "AUTO_REJECT": 2, "NEED_REVIEW": 1}
    item, = manifest["episodes"]
    assert (item["episode_index"], item["keep_to_frame"], item["usable_frame_range"]) == (5, 1100, [0, 1099])
    assert len(list((output / "vlm_cache/v1").glob("*.json"))) == 3
    assert not (path / "vlm_cache").exists()
    assert (path / "golden_set_20.csv").read_bytes() == before
    assert cli(["--scope", "all", "--prompt-version", "v2", "--eval-golden", "--dry-run"], root=tmp_path) == 0
    assert not (tmp_path / "docs/day3_vlm_eval_v2.md").exists()
    assert len(list((output / "vlm_cache/v2").glob("*.json"))) == 4
    assert cli(["--smoke-test", "--dry-run"], root=tmp_path) == 0


def test_v2_golden_exports_and_conflicting_success(fixture_project, tmp_path, monkeypatch):
    p = fixture_project
    before = ["train_ready_manifest.json", "workbench_bundle.json", "vlm_eval.json", "vlm_eval.md"]
    for name in before:
        (p / name).write_bytes(b"v1")
    gold = p / "golden_set_20.csv"
    with gold.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    for row in rows[1:]:
        row[2:8] = ["1", "1", "1", "1", "1", "NONE"]
    with gold.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    conflict = {**v2_prediction(), "cup_alignment": v2_prediction("OFF_CENTER")["cup_alignment"]}
    post = Mock(side_effect=[(200, response(item)) for item in [v2_prediction("SLIGHT_OFFSET"),
                                                               v2_prediction(), conflict]])
    monkeypatch.setattr(vlm, "post_chat", post)
    monkeypatch.setattr(vlm, "INTERVAL", 0)
    monkeypatch.setattr(vlm.VLMConfig, "from_env", lambda path: CONFIG)
    assert cli(["--scope", "golden", "--prompt-version", "v2", "--eval-golden"], root=tmp_path) == 0
    assert post.call_count == 3 and len(list((p / "vlm_cache/v2").glob("*.json"))) == 3
    assert all((p / name).read_bytes() == b"v1" for name in before)
    assert not (p / "vlm_cache/v1").exists()
    bundle = json.loads((p / "v2/workbench_bundle.json").read_text(encoding="utf-8"))
    assert bundle["summary"]["AUTO_PASS"] == 0
    assert bundle["episodes"][2]["reason_codes"] == ["cup_alignment_not_centered"]
    assert bundle["episodes"][2]["roi_path"].endswith("vlm_roi_v2/ep_005.jpg")
    report = (tmp_path / "docs/day3_vlm_eval_v2.md").read_text(encoding="utf-8")
    assert "SLIGHT_OFFSET" in report and "左右对比" in report and "920×484" in report
    assert cli(["--prompt-version", "v2", "--eval-golden"], root=tmp_path) == 0
    assert post.call_count == 3


def test_http_envelope_and_timeout_without_network(monkeypatch):
    fake = Mock()
    monkeypatch.setattr(vlm.http.client, "HTTPConnection", fake)
    res = fake.return_value.getresponse.return_value
    res.status = 200
    res.read.return_value = b'{"usage":{"prompt_tokens":71}}'
    payload = vlm.vision_payload("fixture", "check", b"jpg")
    assert vlm.post_chat(CONFIG, payload) == (200, {"usage": {"prompt_tokens": 71}})
    fake.assert_called_once_with("127.0.0.1", None, timeout=90)
    method, route, body, headers = fake.return_value.request.call_args.args
    assert method == "POST" and route == "/v1/chat/completions"
    assert json.loads(body) == payload and headers["Authorization"] == "Bearer " + CONFIG.api_key
    fake.return_value.close.assert_called_once()
    with pytest.raises(ValueError):
        vlm.post_chat(vlm.VLMConfig("https://example.invalid/v1", "test"), payload)


def test_cache_only_eval_without_credentials_or_network(fixture_project, tmp_path, monkeypatch):
    data = fixture_project
    post = Mock(return_value=(200, response(prediction())))
    monkeypatch.setattr(vlm, "post_chat", post)
    monkeypatch.setattr(vlm.time, "sleep", Mock())
    client = vlm.Auditor(data, data, config=CONFIG)
    source = json.loads((data / "l1_qc_results.json").read_text(encoding="utf-8"))
    for r in source["episodes"]:
        if r["episode_index"] in (1, 2, 5):
            client.audit(r)
    post.reset_mock()
    assert cli(["--eval-golden"], root=tmp_path) == 0
    post.assert_not_called()
    assert (data / "vlm_eval.md").is_file() and not (data / "train_ready_manifest.json").exists()
    assert (tmp_path / "docs/day3_vlm_eval_v1.md").read_bytes() == (data / "vlm_eval.md").read_bytes()
    (data / "vlm_sheets/ep_001.jpg").write_bytes(b"new sheet")
    with pytest.raises(ValueError, match="缓存"):
        cli(["--eval-golden"], root=tmp_path)
    post.assert_not_called()


def test_smoke_network_error_no_retry_or_cache(fixture_project, monkeypatch, capsys):
    post = Mock(side_effect=TimeoutError("mock timeout"))
    monkeypatch.setattr(vlm, "post_chat", post)
    client = vlm.Auditor(fixture_project, fixture_project, config=CONFIG)
    assert not client.smoke(signal())
    assert post.call_count == 1 and "HTTP N/A" in capsys.readouterr().out
    assert not client.cache.exists()


def test_dry_run_ignores_live_settings_and_preserves_real_outputs(fixture_project, tmp_path, monkeypatch):
    path = fixture_project
    monkeypatch.setattr(vlm, "post_chat", Mock(side_effect=AssertionError("dry run called transport")))
    (tmp_path / ".env").write_bytes(b"\xff")  # dry-run 不读取这个文件
    for name in ("train_ready_manifest.json", "workbench_bundle.json", "vlm_eval.json"):
        (path / name).write_bytes(b"sentinel")
    assert cli(["--scope", "golden", "--dry-run"], root=tmp_path) == 0
    for name in ("train_ready_manifest.json", "workbench_bundle.json", "vlm_eval.json"):
        assert (path / name).read_bytes() == b"sentinel"
