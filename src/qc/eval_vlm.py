"""只对已完成人工盲标且有真实推理的样本计分。"""

import csv

from .prompts import MILESTONES


def read_golden(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len({int(row["episode_index"]) for row in rows}):
        raise ValueError("Golden Set 有重复编号")
    return rows


def ratio(a, b):
    return a / b if b else None


def evaluate(golden, audits, video_tokens=None, *, prompt_version="v1"):
    matrix = dict.fromkeys(("TP", "FP", "TN", "FN"), 0)
    correct = dict.fromkeys(MILESTONES, 0)
    human_yes = dict.fromkeys(MILESTONES, 0)
    model_yes = dict.fromkeys(MILESTONES, 0)
    labeled = pending = mock_count = 0
    errors, pairs, usage = [], [], []
    for row in golden:
        idx = int(row["episode_index"])
        record = audits.get(idx)
        if record and record["mock"]:
            mock_count += 1
        if record and not record["mock"]:
            # 若重试也有计费记录，把各次实测输入相加。
            bills = [call["usage"] for call in record.get("calls", []) if call.get("usage")]
            if not bills and record.get("usage"):
                bills.append(record["usage"])
            usage.extend(bills)
            sheet = sum((u.get("prompt_tokens") or u.get("input_tokens") or 0) for u in bills)
            video = (video_tokens or {}).get(str(idx))
            if isinstance(video, int) and video > 0 and isinstance(sheet, int) and sheet > 0:
                pairs.append((sheet, video))
        if row["overall_success"] == "":
            pending += 1
            continue
        if any(row[key] not in ("0", "1") for key in (*MILESTONES, "overall_success")):
            raise ValueError(f"EP {idx:03d} 已提交的人工标签必须是 0 或 1")
        labeled += 1
        if not record or record["mock"]:
            continue
        actual, result = row["overall_success"] == "1", record["result"]
        predicted = result["overall_success"]
        category = ("T" if actual == predicted else "F") + ("P" if predicted else "N")
        matrix[category] += 1
        wrong = []
        for key in MILESTONES:
            human_yes[key] += row[key] == "1"
            model_yes[key] += result["milestones"][key]
            if (row[key] == "1") == result["milestones"][key]:
                correct[key] += 1
            else:
                wrong.append(key)
        if wrong or actual != predicted:
            errors.append({"episode_index": idx, "truth": actual, "predicted": predicted,
                           "category": category, "wrong_milestones": wrong, "confidence": result["confidence"],
                           "truth_milestones": {k: row[k] == "1" for k in MILESTONES},
                           "predicted_milestones": result["milestones"], "notes": row.get("notes", ""),
                           "visual_evidence": result["visual_evidence"]})
            if prompt_version in ("v2", "v2_1"):
                errors[-1]["cup_alignment"] = result["cup_alignment"]
    total = sum(matrix.values())
    tp, fp, tn, fn = (matrix[k] for k in ("TP", "FP", "TN", "FN"))
    real_saving = 1 - sum(s for s, v in pairs)/sum(v for s, v in pairs) if pairs else None
    def token_sum(key, alternate):
        values = [u.get(key, u.get(alternate)) for u in usage]
        return sum(values) if values and all(type(v) is int for v in values) else None

    # V2 额外计入 04b 的原像素特写和标签条，仅为同像素密度下的估算。
    pixels = 1280 * 540 + (920 * 484 if prompt_version in ("v2", "v2_1") else 0)
    return {
        "prompt_version": prompt_version,
        "golden_size": len(golden), "labeled": labeled, "pending": pending, "mock_excluded": mock_count,
        "evaluated": total, "confusion_matrix": matrix, "accuracy": ratio(tp+tn, total),
        "precision": ratio(tp, tp+fp), "recall": ratio(tp, tp+fn), "f1": ratio(2*tp, 2*tp+fp+fn),
        "milestone_accuracy": {k: ratio(v, total) for k, v in correct.items()}, "errors": errors,
        "milestone_correct": correct, "human_passed": human_yes, "model_passed": model_yes,
        "tokens": {"bills": len(usage), "input": token_sum("prompt_tokens", "input_tokens"),
                   "output": token_sum("completion_tokens", "output_tokens"),
                   "paired_episodes": len(pairs), "measured_saving_rate": real_saving,
                   "pixel_estimated_saving_rate": 1 - pixels/(4*22*640*480)},
    }


def markdown(metrics):
    def pct(value):
        return "N/A" if value is None else f"{value:.2%}"

    m, t = metrics["confusion_matrix"], metrics["tokens"]
    version = metrics.get("prompt_version", "v1").upper().replace("_", ".")
    title = f"# RoboQC Day 3 · Prompt {version} Golden Set 评测" + ("（离线模拟）" if metrics.get("mock") else "")
    lines = [title, "",
             f"共 {metrics['golden_size']} 条，人工已完成 {metrics['labeled']} 条，待标 {metrics['pending']} 条。"
             f"排除 {metrics['mock_excluded']} 条模拟结果，参与评测 {metrics['evaluated']} 条。", "",
             "## 整体成败与混淆矩阵", "",
             "以整体成功为正类。仅统计人工已提交且有真实预测的样本，分母为零的指标显示 N/A。", "",
             "| Accuracy | Precision | Recall | F1 |", "| ---: | ---: | ---: | ---: |",
             "| " + " | ".join(pct(metrics[k]) for k in ("accuracy", "precision", "recall", "f1")) + " |", "",
             "| 人工 / 预测 | 成功 | 失败 |", "| --- | ---: | ---: |",
             f"| 成功 | TP {m['TP']} | FN {m['FN']} |", f"| 失败 | FP {m['FP']} | TN {m['TN']} |", "",
             "## 里程碑准确率", "",
             "| 里程碑 | 人工通过 | 模型通过 | 一致数 | 准确率 |", "| --- | ---: | ---: | ---: | ---: |"]
    for k, value in metrics["milestone_accuracy"].items():
        lines.append(f"| {k} | {metrics['human_passed'][k]} | {metrics['model_passed'][k]} | "
                     f"{metrics['milestone_correct'][k]}/{metrics['evaluated']} | {pct(value)} |")
    lines += ["", "## 错题明细", "",
              f"整体成败误判 {m['FP'] + m['FN']} 条。计入整体一致、里程碑不一致的样本后，"
              f"共 {len(metrics['errors'])} 条。1 表示通过，0 表示未通过，箭头从人工指向模型。", "",
              "| EP | 人工 | 预测 | 分类 | 不一致的里程碑 | 置信度 |",
              "| --- | ---: | ---: | --- | --- | ---: |"]
    for e in metrics["errors"]:
        differences = "、".join(f"{k[:2].upper()} {int(e['truth_milestones'][k])}→{int(e['predicted_milestones'][k])}"
                               for k in e["wrong_milestones"])
        lines.append(f"| {e['episode_index']:03d} | {int(e['truth'])} | {int(e['predicted'])} | "
                     f"{e['category']} | {differences or '—'} | {e['confidence']} |")
    if not metrics["errors"]:
        lines.append("| 暂无可列出的错题 | — | — | — | — | — |")
    else:
        lines += ["", "## 错题视觉证据", "", "下列 visual_evidence 为模型原文，人工备注另列。"]
        for e in metrics["errors"]:
            lines += ["", f"### EP {e['episode_index']:03d} · {e['category']}", ""]
            if e["notes"]:
                lines += [f"人工备注　{e['notes']}", ""]
            if "cup_alignment" in e:
                cup = e["cup_alignment"]
                lines += [f"**{cup['grade']}**", "", f"- **左右**　{cup['left_right_margin']}",
                          f"- **前后**　{cup['front_back_margin']}"]
            for k in MILESTONES:
                lines.append(f"- **{k[:2].upper()}**　{e['visual_evidence'][k]}")
    lines += ["", "## Token 用量与节省率", ""]
    if t["input"] is not None and t["output"] is not None:
        lines += [f"Golden Set 共收到 {t['bills']} 份用量记录，输入 {t['input']:,}、输出 {t['output']:,}，"
                  f"合计 {t['input'] + t['output']:,} Token，不含冒烟测试。", ""]
    images = "一张 1280×540 拼图" + ("及一张 920×484 特写" if version in ("V2", "V2.1") else "")
    lines += [f"原视频与拼图有 {t['paired_episodes']} 组配对输入账单。实测节省率为 "
              f"**{pct(t['measured_saving_rate'])}**，缺少配对账单时无法计算。", "",
              f"假设每像素 Token 密度相同，4 路 640×480、22 秒、各 1 FPS 的视频与{images}相比，"
              f"估算节省 **{pct(t['pixel_estimated_saving_rate'])}**。该估算不包含模型缩放、分块和文本开销。"]
    return "\n".join(lines) + "\n"
