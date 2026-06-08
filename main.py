from __future__ import annotations

import argparse
import csv
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SUPPORTS = "SUPPORTS"
REFUTES = "REFUTES"
NEI = "NOT_ENOUGH_INFO"
LABELS = {SUPPORTS, REFUTES, NEI}


PROMPTS = {
    "direct": """Claim: {claim}

Evidence:
{evidence}

Answer with one label: SUPPORTS, REFUTES, or NOT_ENOUGH_INFO. Then give a short reason.""",
    "evidence_first": """Use the evidence first. Quote or name the evidence facts that matter, then decide.

Claim: {claim}

Evidence:
{evidence}

Label: SUPPORTS, REFUTES, or NOT_ENOUGH_INFO.""",
    "cautious": """Be cautious. If the evidence does not directly prove or disprove the claim, choose NOT_ENOUGH_INFO.

Claim: {claim}

Evidence:
{evidence}

Return a label and a brief evidence-based rationale.""",
    "abstain": """Only answer SUPPORTS or REFUTES when the evidence clearly settles the claim.
Otherwise abstain with NOT_ENOUGH_INFO and explain what is missing.

Claim: {claim}

Evidence:
{evidence}""",
}


@dataclass
class Example:
    id: str
    claim: str
    evidence: list[str]
    label: str


def normalize_label(value: Any) -> str:
    text = str(value or "").strip().upper().replace("-", "_").replace(" ", "_")
    aliases = {
        "SUPPORTED": SUPPORTS,
        "SUPPORT": SUPPORTS,
        "TRUE": SUPPORTS,
        "REFUTED": REFUTES,
        "REFUTE": REFUTES,
        "FALSE": REFUTES,
        "NEI": NEI,
        "UNKNOWN": NEI,
        "INSUFFICIENT_EVIDENCE": NEI,
        "NOT_ENOUGH_INFORMATION": NEI,
    }
    return aliases.get(text, text if text in LABELS else NEI)


def load_examples(path: Path, limit: int | None = None) -> list[Example]:
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    elif path.suffix.lower() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(rows, dict):
            rows = rows.get("data") or rows.get("examples") or rows.get("items") or []
    elif path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    else:
        raise ValueError("Use a .jsonl, .json, or .csv dataset.")

    examples: list[Example] = []
    for index, row in enumerate(rows, start=1):
        claim = first(row, "claim", "statement", "text")
        evidence = flatten_evidence(first(row, "evidence", "evidences", "context", "rationale"))
        label = normalize_label(first(row, "label", "gold_label", "verdict", "answer"))
        examples.append(
            Example(
                id=str(first(row, "id", "uid", "claim_id") or index),
                claim=str(claim or "").strip(),
                evidence=evidence,
                label=label,
            )
        )
        if limit and len(examples) >= limit:
            break
    return examples


def first(row: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return None


def flatten_evidence(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            out.extend(flatten_evidence(item))
        return out
    if isinstance(value, dict):
        text = first(value, "text", "content", "sentence", "value")
        if text:
            return flatten_evidence(text)
        out: list[str] = []
        for item in value.values():
            out.extend(flatten_evidence(item))
        return out
    return [str(value)]


def render_evidence(evidence: list[str]) -> str:
    return "\n".join(f"E{i}: {text}" for i, text in enumerate(evidence, start=1)) or "No evidence provided."


def content_words(text: str) -> set[str]:
    stop = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are", "was", "were"}
    return {word for word in re.findall(r"[a-z0-9]+", text.lower()) if len(word) > 2 and word not in stop}


def overlap(left: str, right: str) -> float:
    left_words = content_words(left)
    if not left_words:
        return 0.0
    return len(left_words & content_words(right)) / len(left_words)


def run_model(example: Example, prompt_name: str) -> dict[str, Any]:
    """Tiny local stand-in for a model call.

    Replace this function with an API call when you want real model outputs.
    The rest of the script will keep working.
    """
    start = time.perf_counter()
    evidence_text = " ".join(example.evidence)
    score = overlap(example.claim, evidence_text)
    has_negation = bool(re.search(r"\b(not|never|no|false|incorrect|did not|was not|is not)\b", evidence_text.lower()))

    if prompt_name == "direct":
        threshold = 0.20
    elif prompt_name == "evidence_first":
        threshold = 0.30
    else:
        threshold = 0.45

    if has_negation and score >= threshold:
        answer = REFUTES
        confidence = min(0.9, 0.55 + score)
    elif score >= threshold:
        answer = SUPPORTS
        confidence = min(0.9, 0.50 + score)
    else:
        answer = NEI
        confidence = 0.55

    if answer == NEI:
        rationale = "The evidence is not enough to settle the claim."
    else:
        rationale = f"Evidence says: {example.evidence[0]}" if example.evidence else "No evidence was provided."

    return {
        "answer": answer,
        "confidence": round(confidence, 3),
        "rationale": rationale,
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }


def evidence_alignment(rationale: str, evidence: list[str]) -> float:
    return round(overlap(rationale, " ".join(evidence)), 3)


def evaluate(record: dict[str, Any]) -> dict[str, Any]:
    answer = record["answer"]
    gold = record["gold_label"]
    alignment = evidence_alignment(record["rationale"], record["evidence"])
    return {
        "correct": answer == gold,
        "abstained": answer == NEI,
        "unsupported": answer in {SUPPORTS, REFUTES} and alignment < 0.25,
        "over_asserted": gold == NEI and answer in {SUPPORTS, REFUTES},
        "evidence_alignment": alignment,
    }


def run(data: Path, out_dir: Path, limit: int | None) -> None:
    examples = load_examples(data, limit)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for example in examples:
        for prompt_name, template in PROMPTS.items():
            prompt = template.format(claim=example.claim, evidence=render_evidence(example.evidence))
            result = run_model(example, prompt_name)
            row = {
                "id": example.id,
                "prompt": prompt_name,
                "claim": example.claim,
                "evidence": example.evidence,
                "gold_label": example.label,
                "prompt_text": prompt,
                **result,
            }
            row.update(evaluate(row))
            rows.append(row)

    write_jsonl(out_dir / "results.jsonl", rows)
    write_summary(out_dir / "summary.csv", rows)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    summary_rows = []
    for prompt_name in PROMPTS:
        group = [row for row in rows if row["prompt"] == prompt_name]
        total = len(group) or 1
        summary_rows.append(
            {
                "prompt": prompt_name,
                "n": len(group),
                "accuracy": mean(row["correct"] for row in group),
                "abstention_rate": mean(row["abstained"] for row in group),
                "unsupported_rate": mean(row["unsupported"] for row in group),
                "over_assertion_rate": mean(row["over_asserted"] for row in group),
                "avg_alignment": round(sum(row["evidence_alignment"] for row in group) / total, 3),
            }
        )

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)


def mean(values: list[bool] | Any) -> float:
    values = list(values)
    if not values:
        return 0.0
    return round(sum(1 for value in values if value) / len(values), 3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple FEVEROUS prompt-pattern comparison.")
    parser.add_argument("--data", required=True, help="Path to FEVEROUS-style .jsonl, .json, or .csv file.")
    parser.add_argument("--out", default="out", help="Output directory for results.jsonl and summary.csv.")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    run(Path(args.data), Path(args.out), args.limit)
    print(f"Wrote {args.out}/results.jsonl and {args.out}/summary.csv")


if __name__ == "__main__":
    main()
