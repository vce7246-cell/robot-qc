"""串行调用本地 OpenAI 兼容多模态接口。mock 分支不读取密钥或发起网络请求。"""

import base64
import hashlib
import http.client
import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from .prompts import ALIGNMENT_GRADES, MILESTONES, TAGS, SMOKE_PROMPT, build_prompt

INTERVAL = 1.5
TIMEOUT = 90
MAX_RETRIES = 3


@dataclass(frozen=True)
class VLMConfig:
    base_url: str
    model: str
    api_key: str = field(default="", repr=False)

    @classmethod
    def from_env(cls, path):
        values = {}
        if path.is_file():
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                key, sep, value = line.strip().removeprefix("export ").partition("=")
                if sep and key.strip() in ("VLM_BASE_URL", "VLM_MODEL", "VLM_API_KEY"):
                    values[key.strip()] = value.strip().strip("'\"")
        url, model, key = (os.environ.get(k, values.get(k, "")).strip()
                           for k in ("VLM_BASE_URL", "VLM_MODEL", "VLM_API_KEY"))
        if not url or not model:
            raise ValueError("请在 .env 配置 VLM_BASE_URL 和 VLM_MODEL，离线测试可用 --dry-run")
        return cls(url.rstrip("/"), model, key)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with tmp:
            json.dump(data, tmp, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def vision_payload(model, prompt, image, roi=None):
    content = [{"type": "text", "text": prompt}]
    for jpeg in (image, roi):
        if jpeg is not None:
            url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": url}})
    return {"model": model, "stream": False, "messages": [{"role": "user", "content": content}]}


def post_chat(config, payload):
    # 使用直连，不跟随重定向，不读取系统代理配置。
    target = urlsplit(config.base_url)
    if (target.scheme not in ("http", "https") or target.hostname not in ("127.0.0.1", "localhost", "::1")
            or target.username or target.query or target.fragment):
        raise ValueError("VLM_BASE_URL 应为本机回环地址，不含用户信息、查询参数或片段")
    route = target.path.rstrip("/") or "/v1"
    if not route.endswith("/chat/completions"):
        route += "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if config.api_key:
        headers["Authorization"] = "Bearer " + config.api_key
    connection = http.client.HTTPSConnection if target.scheme == "https" else http.client.HTTPConnection
    conn = connection(target.hostname, target.port, timeout=TIMEOUT)
    try:
        conn.request("POST", route, json.dumps(payload, ensure_ascii=False).encode(), headers)
        response = conn.getresponse()
        raw = response.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"raw_response": raw}
        return response.status, body
    finally:
        conn.close()


def validate_result(data, version="v1"):
    keys = {"milestones", "overall_success", "badcase_tags", "dead_tail_confirmed",
            "confidence", "visual_evidence", "reasoning"}
    if version in ("v2", "v2_1"):
        keys.add("cup_alignment")
    if not isinstance(data, dict) or set(data) != keys:
        raise ValueError("L2 JSON 缺少必要字段或包含多余字段")
    milestones, evidence = data["milestones"], data["visual_evidence"]
    for obj in (milestones, evidence):
        if not isinstance(obj, dict) or set(obj) != set(MILESTONES):
            raise ValueError("需要四项里程碑及对应证据")
    if any(type(x) is not bool for x in [*milestones.values(), data["overall_success"], data["dead_tail_confirmed"]]):
        raise ValueError("里程碑与结论必须为 JSON 布尔值")
    if not all(isinstance(v, str) and v.strip() for v in [*evidence.values(), data["reasoning"]]):
        raise ValueError("缺少可核对的判定依据")
    c = data["confidence"]
    if type(c) not in (int, float) or not 0 <= c <= 1:
        raise ValueError("confidence 必须是 [0, 1] 内的数")
    tags = data["badcase_tags"]
    if (not isinstance(tags, list) or not tags or any(t not in TAGS for t in tags)
            or ("NONE" in tags and len(tags) != 1) or len(set(tags)) != len(tags)
            or data["dead_tail_confirmed"] != ("DEAD_TAIL_CONFIRMED" in tags)):
        raise ValueError("异常标签不合法或与尾段判定冲突")
    if version in ("v2", "v2_1"):
        cup = data["cup_alignment"]
        margins = ("left_right_margin", "front_back_margin")
        if (not isinstance(cup, dict) or set(cup) != {*margins, "grade"}
                or cup["grade"] not in ALIGNMENT_GRADES
                or not all(isinstance(cup[k], str) and cup[k].strip() for k in margins)):
            raise ValueError("cup_alignment 需要合法等级和两组非空的留白描述")
        centered = cup["grade"] == "CENTERED"
        if not centered and data["overall_success"]:
            # 保留原始矛盾结论供评测，交由 L3 硬拦截，禁止自动放行。
            return data
        tilted_slip = (version == "v2_1" and cup["grade"] == "TILTED_OR_MISSING"
                       and "SLIP_OR_COLLISION" in tags)
        if milestones["m3_cup_placed"] != centered or (not centered and "STAGE_INCOMPLETE" not in tags and not tilted_slip):
            raise ValueError("cup_alignment 与 M3 或 STAGE_INCOMPLETE 不一致")
    if data["overall_success"] != all(milestones.values()):
        raise ValueError("整体判定与里程碑不一致")
    return data


def mock_result(row, version="v1"):
    """确定性合成数据覆盖分流分支，不使用人工答案或伪造视觉描述。"""
    idx = row["episode_index"]
    milestones = dict.fromkeys(MILESTONES, True)
    milestones[MILESTONES[2]] = idx % 5 != 2
    tail = row.get("suggested_trim_frame") is not None
    tags = [] if all(milestones.values()) else ["STAGE_INCOMPLETE"]
    if tail:
        tags.append("DEAD_TAIL_CONFIRMED")
    result = {
        "milestones": milestones, "overall_success": all(milestones.values()),
        "badcase_tags": tags or ["NONE"], "dead_tail_confirmed": tail,
        "confidence": 0.55 if idx % 5 == 3 else 0.93,
        "visual_evidence": dict.fromkeys(MILESTONES, "MOCK · 未做视觉识别"),
        "reasoning": "MOCK · 仅验证数据流与分支，不代表样本质量。",
    }
    if version in ("v2", "v2_1"):
        result["cup_alignment"] = {"left_right_margin": "MOCK", "front_back_margin": "MOCK",
                                   "grade": "CENTERED" if milestones["m3_cup_placed"] else "SLIGHT_OFFSET"}
        if version == "v2_1" and not milestones["m3_cup_placed"]:
            result["confidence"] = 0.72
    return result


def content_json(body):
    try:
        return json.loads(body["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("响应中没有符合约定的纯 JSON 内容") from exc


class Auditor:
    def __init__(self, processed, output, version="v1", config=None):
        self.processed = Path(processed)
        self.config = config
        self.version = version
        self.cache = Path(output) / "vlm_cache" / version
        self.last_end = None
        self.calls = []

    def image(self, idx):
        return (self.processed / "vlm_sheets" / f"ep_{idx:03d}.jpg").read_bytes()

    def roi(self, idx):
        if self.version in ("v2", "v2_1"):
            path = self.processed / "vlm_roi_v2" / f"ep_{idx:03d}.jpg"
            data = path.read_bytes()
            if not data:
                raise ValueError(f"空的 ROI 图片 {path}")
            return data
        return None

    def request(self, payload):
        if self.last_end is not None:
            delay = INTERVAL - (time.monotonic() - self.last_end)
            if delay > 0:
                time.sleep(delay)
        start = time.monotonic()
        status, body = None, None
        try:
            status, body = post_chat(self.config, payload)
            return status, body
        finally:
            self.last_end = time.monotonic()
            self.calls.append({"http_status": status, "elapsed_s": round(self.last_end - start, 4),
                               "usage": body.get("usage") if isinstance(body, dict) else None})

    def smoke(self, row):
        """不走缓存、重试或批处理。#8 的正确答案只在本地比较，绝不发给模型。"""
        if row["episode_index"] != 0:
            raise ValueError("冒烟测试仅允许 EP 000")
        image = self.image(0)
        payload = vision_payload(self.config.model if self.config else "mock", SMOKE_PROMPT, image, self.roi(0))
        start = time.monotonic()
        if self.config is None:
            status, body = None, {"mock": True, "image_bytes": len(image)}
        else:
            try:
                status, body = self.request(payload)
            except (OSError, http.client.HTTPException) as error:
                print(f"EP 000 · HTTP N/A · {time.monotonic()-start:.3f} s · Token N/A · {error}")
                return False
        elapsed = time.monotonic() - start
        print(f"EP 000 · HTTP {status if status is not None else 'N/A (mock)'} · {elapsed:.3f} s")
        usage = body.get("usage") if isinstance(body, dict) else None
        print("Token", json.dumps(usage, ensure_ascii=False) if usage else "N/A")
        print(json.dumps(body, ensure_ascii=False, indent=2))
        if status is None:
            return True
        if status != 200:
            return False
        top = row["top_anomaly_events"]
        cam, sec, tag = ("cam_high", top[0]["peak_s"], top[0]["rule"]) if top else ("cam_low", 10.5, "")
        try:
            answer = content_json(body)
            matched = (answer["camera"] == cam and answer["time_s"] == sec
                       and answer["tag"] == tag)
        except (ValueError, TypeError, KeyError):
            matched = False
        print("Vision #8 标签核对", "匹配" if matched else "未匹配，无法确认图片已被读取")
        return matched

    def audit(self, row, cache_only=False, *, fail_fast=False):
        idx = row["episode_index"]
        prompt = build_prompt(row, self.version)
        image = self.image(idx)
        roi = self.roi(idx)
        mock = self.config is None and not cache_only
        model = self.config.model if self.config else "mock"
        endpoint = hashlib.sha256(self.config.base_url.encode()).hexdigest() if self.config else None
        signature = hashlib.sha256(prompt.encode() + image + (roi or b"")).hexdigest()
        path = self.cache / f"ep_{idx:03d}.json"
        if path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            # 独立评测只读取真实缓存，不需要 .env 或调用权限。
            same_model = cached.get("model") == model and cached.get("endpoint_hash") == endpoint
            if (cached.get("input_hash") == signature and cached.get("mock") is mock
                    and cached.get("episode_index") == idx and cached.get("prompt_version") == self.version
                    and (cache_only or same_model)):
                validate_result(cached["result"], self.version)
                return cached
        if cache_only:
            raise ValueError(f"EP {idx:03d} 没有匹配的缓存，请先运行 --scope golden")
        status, attempts, usage = None, 0, None
        self.calls = []
        start = time.monotonic()
        payload = vision_payload(model, prompt, image, roi)
        if mock:
            result = validate_result(mock_result(row, self.version), self.version)
        else:
            retries = 0 if fail_fast else MAX_RETRIES
            for attempts in range(1, retries + 2):
                try:
                    status, body = self.request(payload)
                    if fail_fast and status != 200:
                        raise RuntimeError(f"EP {idx:03d} HTTP {status}，停止评测")
                    if not 200 <= status < 300:
                        if status in (408, 429) or status >= 500:
                            raise OSError(f"暂时性 HTTP {status}")
                        raise RuntimeError(f"EP {idx:03d} HTTP {status}，请检查配置")
                    result = validate_result(content_json(body), self.version)
                    usage = body.get("usage")
                    break
                except (OSError, http.client.HTTPException, ValueError) as error:
                    if attempts > retries:
                        raise RuntimeError(f"EP {idx:03d} 共 {attempts} 次尝试仍失败，{error}") from error
        record = {
            "episode_index": idx, "mock": mock, "prompt_version": self.version, "model": model,
            "input_hash": signature, "endpoint_hash": endpoint, "http_status": status,
            "attempts": attempts, "calls": self.calls,
            "elapsed_s": round(time.monotonic() - start, 4), "usage": usage, "result": result,
        }
        write_json(path, record)
        return record
