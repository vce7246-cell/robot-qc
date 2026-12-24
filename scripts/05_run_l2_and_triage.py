"""RoboQC Day 3：单次 Vision 验证、串行 L2 归因、Golden Set 评测与 L3 分流。"""

import argparse
import http.client
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qc.eval_vlm import evaluate, markdown, read_golden
from qc.prompts import PROMPTS
from qc.triage import build_exports
from qc.vlm_audit import Auditor, VLMConfig, write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main(argv=None, root=ROOT):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help="仅 EP 000，一次请求，跳过缓存与重试")
    parser.add_argument("--scope", choices=("golden", "all"), help="Golden Set 或全部样本")
    parser.add_argument("--prompt-version", choices=PROMPTS, default="v1", help="v1 单图，v2 和 v2_1 全局拼图加末帧特写")
    parser.add_argument("--dry-run", action="store_true", help="离线 mock，输出到独立的 dry_run 目录")
    parser.add_argument("--eval-golden", action="store_true", help="评测人工标签。单独使用时只读缓存，搭配 --scope golden 时失败即停")
    parser.add_argument("--video-tokens", type=Path, help="原视频输入 Token 的 JSON 映射，键为十进制 Episode 编号")
    args = parser.parse_args(argv)
    if args.smoke_test and (args.scope or args.eval_golden or args.video_tokens):
        parser.error("--smoke-test 不能与跑批或评测参数同时使用")
    if not (args.smoke_test or args.scope or args.eval_golden or args.dry_run):
        parser.print_help()
        return 0

    processed = root / "data/processed"
    output = processed / "dry_run" if args.dry_run else processed
    exports = output / "v2" if args.prompt_version == "v2" else output
    if args.prompt_version == "v2_1":
        exports = output / "v2_1"
    only_eval = args.eval_golden and args.scope is None and not args.dry_run
    config = None if args.dry_run or only_eval else VLMConfig.from_env(root / ".env")
    auditor = Auditor(processed, output, args.prompt_version, config)
    l1 = read_json(processed / "l1_qc_results.json")
    by_id = {r["episode_index"]: r for r in l1["episodes"]}
    if args.smoke_test:
        return 0 if auditor.smoke(by_id[0]) else 1

    if args.dry_run:
        print("MOCK · 不调用模型，不作真实评测或训练放行。")
    scope = args.scope or "golden"
    do_eval = args.eval_golden or scope == "golden" or args.video_tokens is not None
    golden = read_golden(processed / "golden_set_20.csv") if do_eval else []
    ids = [int(row["episode_index"]) for row in golden] if scope == "golden" else sorted(by_id)
    if not ids or not set(ids) <= by_id.keys():
        raise ValueError("Golden Set 为空或含有不存在的 Episode")
    selected = [by_id[i] for i in ids]
    audits = {}
    for n, row in enumerate(selected, 1):
        idx = row["episode_index"]
        if row["l0"]["passed"]:
            audits[idx] = auditor.audit(row, cache_only=only_eval,
                                        fail_fast=args.eval_golden and scope == "golden")
        print(f"[{n}/{len(ids)}] EP {idx:03d}", flush=True)

    if not only_eval:
        manifest, bundle = build_exports(l1, read_json(processed / "l1_timeseries.json"), selected,
                                         audits, args.prompt_version, args.dry_run)
        for item in (manifest, bundle):
            item["scope"] = scope
        write_json(exports / "train_ready_manifest.json", manifest)
        write_json(exports / "workbench_bundle.json", bundle)
        print("L3", bundle["summary"])
    if do_eval:
        video_tokens = read_json(args.video_tokens) if args.video_tokens else None
        metrics = evaluate(golden, audits, video_tokens, prompt_version=args.prompt_version)
        metrics["mock"] = args.dry_run
        write_json(exports / "vlm_eval.json", metrics)
        report = markdown(metrics)
        (exports / "vlm_eval.md").write_text(report, encoding="utf-8")
        if args.eval_golden and not args.dry_run:
            docs = root / "docs"
            docs.mkdir(exist_ok=True)
            (docs / f"day3_vlm_eval_{args.prompt_version}.md").write_text(report, encoding="utf-8")
        print(f"Golden Set · 已标 {metrics['labeled']}，实际评测 {metrics['evaluated']} 条")
    print("输出目录", exports)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, http.client.HTTPException, RuntimeError, ValueError) as exc:
        sys.exit(f"执行失败 · {exc}")
