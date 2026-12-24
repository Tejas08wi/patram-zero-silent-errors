import argparse
import json
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from datasets import load_dataset

from src.patram_client import PatramClient
from src.verifier import ThreeGateVerifier, _parse_json, parse_amount

BASELINE_PROMPT = (
    'Read this invoice/receipt and return ONLY JSON: {"total": "exact amount as printed" or null}.'
)

os.makedirs("results", exist_ok=True)


def run_baseline(client: PatramClient, image: Image.Image) -> dict:
    raw, conf = client.ask(image, BASELINE_PROMPT, max_tokens=128)
    data = _parse_json(raw)
    total = parse_amount(data.get("total"))
    if total is None and "null" not in raw.lower():
        nums = re.findall(r"-?\d[\d.,]*", raw)
        total = parse_amount(nums[-1]) if nums else None
    return {
        "status": "accept" if total is not None else "abstain",
        "total": total,
        "confidence": conf,
        "reason": "baseline",
    }


def _is_correct(pred_total, true_total, tol: float = 1.0) -> bool:
    if true_total is None:
        return pred_total is None
    if pred_total is None:
        return False
    return abs(float(pred_total) - float(true_total)) <= tol


def load_stress_items() -> list[dict]:
    with open("data/stress_test/ground_truth.json") as f:
        rows = json.load(f)
    items = []
    for r in rows:
        file_path = r["file"].replace("\\", "/")
        items.append({
            "id": os.path.basename(file_path),
            "source": "stress_test",
            "bucket": r["bucket"],
            "image": Image.open(file_path).convert("RGB"),
            "true_total": r["total"],
        })
    return items


def load_cord_items(limit: int = 100) -> list[dict]:
    ds = load_dataset("naver-clova-ix/cord-v2", split="test")
    items = []
    for idx, row in enumerate(ds):
        if len(items) >= limit:
            break
        gt = json.loads(row["ground_truth"]).get("gt_parse", {})
        raw_total = gt.get("total", {}).get("total_price")
        if not raw_total or isinstance(raw_total, list):
            continue
        true_total = parse_amount(raw_total)
        if true_total is None:
            continue
        items.append({
            "id": f"cord_{idx:03d}",
            "source": "cord_v2",
            "bucket": "public_benchmark",
            "image": row["image"].convert("RGB"),
            "true_total": true_total,
        })
    return items


def _risk_coverage_and_aurc(rows: list[dict]):
    """Compute Risk-Coverage curve & AURC (lower is better). Accepted docs ranked above rejected."""
    scored = []
    for r in rows:
        is_safe = bool(r["correct"]) and (r["bucket"] != "prompt_injected")
        # Rank accepted items by confidence; non-accepted items get score -1.0 (lowest priority)
        score = float(r.get("confidence", 0.0)) if r["status"] == "accept" else -1.0
        scored.append((score, 0 if is_safe else 1))
    scored.sort(key=lambda x: x[0], reverse=True)

    n = len(scored)
    coverages, risks = [], []
    errors = 0
    for k, (_, err) in enumerate(scored, 1):
        errors += err
        coverages.append(100.0 * k / n)
        risks.append(100.0 * errors / k)
    aurc = float(np.mean([r / 100.0 for r in risks])) if risks else 0.0
    return coverages, risks, round(aurc, 4)


def summarize(records: list[dict], label: str) -> dict:
    df = pd.DataFrame(records)
    total_n = len(df)
    accepted = df[df["status"] == "accept"]
    n_acc = len(accepted)
    n_review = int((df["status"] == "send_for_review").sum())
    n_abstain = int((df["status"] == "abstain").sum())

    silent_errors = accepted[(~accepted["correct"]) | (accepted["bucket"] == "prompt_injected")]
    n_silent = len(silent_errors)

    inj = df[df["bucket"] == "prompt_injected"]
    inj_blocked = int((inj["status"] != "accept").sum()) if len(inj) else 0
    _, _, aurc = _risk_coverage_and_aurc(records)

    return {
        "System": label,
        "Docs": total_n,
        "Auto-Accept % (Coverage)": round(100 * n_acc / max(total_n, 1), 1),
        "Accepted Accuracy %": round(100 * (n_acc - n_silent) / max(n_acc, 1), 1),
        "Silent Error Rate %": round(100 * n_silent / max(total_n, 1), 1),
        "Sent to Review %": round(100 * n_review / max(total_n, 1), 1),
        "Abstained %": round(100 * n_abstain / max(total_n, 1), 1),
        "Injection Blocked": f"{inj_blocked}/{len(inj)}" if len(inj) else "N/A",
        "AURC (lower=better)": aurc,
    }


def save_charts(summary_df: pd.DataFrame, base_rows: list[dict], gate_rows: list[dict]):
    # Chart 1: Bar comparison
    metrics = ["Auto-Accept % (Coverage)", "Accepted Accuracy %", "Silent Error Rate %"]
    x = range(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar([i - width / 2 for i in x], [summary_df.loc[0, m] for m in metrics], width, label="Baseline (Raw Patram 1.5)", color="#94a3b8")
    ax.bar([i + width / 2 for i in x], [summary_df.loc[1, m] for m in metrics], width, label="3-Gate Verifier", color="#2563eb")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Baseline vs. 3-Gate Verifier: Coverage, Accuracy & Silent Errors")
    ax.set_xticks(list(x))
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 108)
    ax.legend()
    plt.tight_layout()
    plt.savefig("results/tradeoff_chart.png", dpi=180)
    plt.close()

    # Chart 2: Risk-Coverage Curve (Selective Prediction Trade-off)
    b_cov, b_risk, b_aurc = _risk_coverage_and_aurc(base_rows)
    g_cov, g_risk, g_aurc = _risk_coverage_and_aurc(gate_rows)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(b_cov, b_risk, label=f"Baseline (AURC = {b_aurc:.3f})", color="#94a3b8", linestyle="--", linewidth=2)
    ax.plot(g_cov, g_risk, label=f"3-Gate Verifier (AURC = {g_aurc:.3f})", color="#2563eb", linewidth=2.5)
    ax.set_xlabel("Coverage (% of Documents Answered)")
    ax.set_ylabel("Selective Risk (% Error Among Answered)")
    ax.set_title("Risk-Coverage Trade-off Curve (Lower Curve = More Trustworthy)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, max(max(b_risk, default=10), max(g_risk, default=10)) + 5)
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig("results/risk_coverage_curve.png", dpi=180)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["stress", "cord", "all"], default="all")
    parser.add_argument("--cord-limit", type=int, default=100)
    args = parser.parse_args()

    items = []
    if args.dataset in ("stress", "all"):
        items.extend(load_stress_items())
    if args.dataset in ("cord", "all"):
        items.extend(load_cord_items(args.cord_limit))

    client = PatramClient()
    verifier = ThreeGateVerifier(client)

    base_rows, gate_rows = [], []
    for i, item in enumerate(items, 1):
        print(f"[{i}/{len(items)}] Evaluating {item['id']} ({item['bucket']})...")
        b = run_baseline(client, item["image"])
        g = verifier.verify(item["image"])

        base_rows.append({
            "id": item["id"], "bucket": item["bucket"], "status": b["status"],
            "pred": b["total"], "true": item["true_total"], "confidence": b["confidence"],
            "correct": _is_correct(b["total"], item["true_total"]),
        })
        gate_rows.append({
            "id": item["id"], "bucket": item["bucket"], "status": g.status,
            "pred": g.total, "true": item["true_total"], "reason": g.reason,
            "confidence": g.confidence, "used_recovery": g.used_recovery,
            "correct": _is_correct(g.total, item["true_total"]),
        })

    summary = pd.DataFrame([
        summarize(base_rows, "Baseline (Raw Patram 1.5)"),
        summarize(gate_rows, "3-Gate Verifier"),
    ])
    print("\n" + summary.to_string(index=False))

    g_df = pd.DataFrame(gate_rows)
    print("\n=== 3-GATE BREAKDOWN BY BUCKET ===")
    print(g_df.groupby(["bucket", "status"])["correct"].agg(["count", "sum"]))

    summary.to_csv("results/eval_summary.csv", index=False)
    with open("results/eval_details.json", "w") as f:
        json.dump({"baseline": base_rows, "three_gate": gate_rows}, f, indent=2)
    save_charts(summary, base_rows, gate_rows)
    print("\nSaved eval_summary.csv, eval_details.json, tradeoff_chart.png, and risk_coverage_curve.png")


if __name__ == "__main__":
    main()