"""Save final best.pt evaluation results without adding reporting code to training."""
import hashlib
import json

REPORT_NOTES = [
    "",
    "Scores are fractions, not image classification accuracy. Precision/recall/F1 use "
    "the evaluator's confidence operating point, not a fixed confidence of 0.5.",
    "",
    "Checkpoint selection uses validation mAP50-95. Test evaluation happens after training. "
    "Inspect evaluation_val/ and evaluation_test/ for plots, and results.csv for epoch metrics.",
    "",
    "The dataset uses heuristic visual grouping; complete source-video independence is not established. "
    "Desktop evaluation timings do not establish webcam or Jetson FPS.",
    "",
]


def extract_aggregate_metrics(result):
    """Lấy các chỉ số trung bình trên toàn bộ các lớp từ kết quả đánh giá Ultralytics."""
    return {
        "precision": float(result.box.mp),
        "recall": float(result.box.mr),
        "f1": float(result.box.f1.mean()),
        "map50": float(result.box.map50),
        "map50_95": float(result.box.map),
    }


def format_table_row(split, label, precision, recall, f1, map50, map50_95):
    return (
        f"| {split} | {label} | {precision:.4f} | {recall:.4f} | "
        f"{f1:.4f} | {map50:.4f} | {map50_95:.4f} |"
    )


def save_metrics(evaluations, best_path):
    """Lưu chỉ số JSON cho từng tập (val/test) và tổng hợp bảng Markdown vào REPORT.md."""
    output_dir = best_path.parent.parent
    checksum = hashlib.sha256(best_path.read_bytes()).hexdigest()
    lines = [
        "# Best checkpoint results",
        "",
        f"Model: `{best_path}`",
        "",
        f"SHA256: `{checksum}`",
        "",
        "| Split | Class | Precision | Recall | F1 | mAP50 | mAP50-95 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for split, result in evaluations.items():
        aggregate = extract_aggregate_metrics(result)
        per_class = result.summary(decimals=6)
        payload = {
            "aggregate": aggregate,
            "per_class": per_class,
            "speed_ms_per_image": result.speed,
        }
        (output_dir / f"metrics_{split}.json").write_text(
            json.dumps(payload, indent=2, default=lambda v: v.item(), allow_nan=False)
        )

        lines.append(format_table_row(
            split,
            "all (class means)",
            aggregate["precision"],
            aggregate["recall"],
            aggregate["f1"],
            aggregate["map50"],
            aggregate["map50_95"],
        ))
        for row in per_class:
            lines.append(format_table_row(
                split,
                row["Class"],
                row["Box-P"],
                row["Box-R"],
                row["Box-F1"],
                row["mAP50"],
                row["mAP50-95"],
            ))

    lines.extend(REPORT_NOTES)
    (output_dir / "REPORT.md").write_text("\n".join(lines))
