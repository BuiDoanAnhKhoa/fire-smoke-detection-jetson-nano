"""Audit HomeFire without changing images, labels, or splits."""
import collections
import hashlib
import json
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
CLASS_NAMES = {0: "fire", 1: "smoke"}
SAMPLE_SEED = 42


def compute_dhash(image):
    """Tính dHash 64-bit để phát hiện ảnh giống nhau về mặt thị giác."""
    pixels = list(image.convert("L").resize((9, 8)).get_flattened_data())
    bits = 0
    for y in range(8):
        for x in range(8):
            if pixels[y * 9 + x] > pixels[y * 9 + x + 1]:
                bits |= 1 << (y * 8 + x)
    return bits


def validate_label_file(label_path):
    """Kiểm tra định dạng YOLO của một file nhãn; trả về số box từng lớp, cờ rỗng và số cảnh báo biên."""
    rows = [row for row in label_path.read_text().splitlines() if row.strip()]
    counts = collections.Counter()
    boundary_warnings = 0

    for line in rows:
        values = list(map(float, line.split()))
        valid = (
            len(values) == 5
            and all(math.isfinite(x) for x in values)
            and values[0] in CLASS_NAMES
            and all(0 <= x <= 1 for x in values[1:])
            and values[3] > 0
            and values[4] > 0
        )
        if not valid:
            raise ValueError(f"invalid box: {line}")

        class_id, cx, cy, width, height = values
        counts[int(class_id)] += 1
        if min(cx - width / 2, cy - height / 2) < -1e-5 or max(cx + width / 2, cy + height / 2) > 1 + 1e-5:
            boundary_warnings += 1

    return counts, (not rows), boundary_warnings


def find_cross_split_groups(hash_groups):
    """Lọc ra các nhóm ảnh trùng xuất hiện ở nhiều hơn một tập (train/val/test)."""
    return [
        paths for paths in hash_groups.values()
        if len({Path(path).parts[1] for path in paths}) > 1
    ]


def save_label_review_sheet(samples, output_path):
    """Vẽ lưới ảnh mẫu kèm khung nhãn để kiểm tra trực quan bằng mắt."""
    sheet = Image.new("RGB", (1200, 4 * 250), "#202020")
    sheet_draw = ImageDraw.Draw(sheet)

    for index, image_path in enumerate(samples):
        with Image.open(image_path) as original:
            image = original.convert("RGB")
        draw = ImageDraw.Draw(image)
        label_path = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"

        for row in label_path.read_text().splitlines():
            if not row.strip():
                continue
            class_id, cx, cy, width, height = map(float, row.split())
            color = "#ff4040" if class_id == 0 else "#40ffff"
            box = [
                (cx - width / 2) * image.width,
                (cy - height / 2) * image.height,
                (cx + width / 2) * image.width,
                (cy + height / 2) * image.height,
            ]
            draw.rectangle(box, outline=color, width=max(3, image.width // 250))
            draw.text((box[0] + 4, box[1] + 4), CLASS_NAMES[int(class_id)], fill=color)

        thumb = ImageOps.contain(image, (400, 220))
        x = (index % 3) * 400
        y = (index // 3) * 250
        sheet.paste(thumb, (x, y + 25))
        sheet_draw.text((x + 5, y + 5), f"{image_path.parts[-3]}/{image_path.name}", fill="white")

    sheet.save(output_path)


def audit(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)

    summary = {"splits": {}, "errors": [], "boundary_warnings": []}
    exact_hashes = collections.defaultdict(list)
    visual_hashes = collections.defaultdict(list)
    manifest = []
    review_samples = []

    for split in SPLITS:
        images = sorted((ROOT / "HomeFire" / split / "images").glob("*.jpg"))
        labels = sorted((ROOT / "HomeFire" / split / "labels").glob("*.txt"))
        split_counts = collections.Counter()
        empty_labels = 0

        if {p.stem for p in images} != {p.stem for p in labels}:
            summary["errors"].append(f"{split}: image/label stems differ")

        for image_path in images:
            label_path = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
            rel_image = str(image_path.relative_to(ROOT))
            rel_label = str(label_path.relative_to(ROOT))
            try:
                image_digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
                exact_hashes[image_digest].append(rel_image)

                with Image.open(image_path) as image:
                    image.load()  # Giải mã toàn bộ ảnh để phát hiện file hỏng.
                    visual_hashes[compute_dhash(image)].append(rel_image)

                counts, is_empty, warnings = validate_label_file(label_path)
                split_counts.update(counts)
                empty_labels += int(is_empty)
                summary["boundary_warnings"].extend([rel_label] * warnings)

                manifest.append({
                    "image": rel_image,
                    "sha256": image_digest,
                    "label_sha256": hashlib.sha256(label_path.read_bytes()).hexdigest(),
                })
            except Exception as exc:
                summary["errors"].append(f"{image_path}: {exc}")

        summary["splits"][split] = {
            "images": len(images),
            "labels": len(labels),
            "boxes": dict(split_counts),
            "empty_labels": empty_labels,
        }
        review_samples.extend(random.Random(SAMPLE_SEED).sample(images, min(4, len(images))))

    summary["cross_split_exact_duplicates"] = find_cross_split_groups(exact_hashes)
    summary["cross_split_identical_dhash_candidates"] = find_cross_split_groups(visual_hashes)
    summary["limitations"] = (
        "Identical dHash values are review candidates, not proof of duplication. "
        "This does not establish video/source independence or annotation completeness."
    )

    (destination / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    (destination / "dataset_audit.json").write_text(json.dumps(summary, indent=2))
    save_label_review_sheet(review_samples, destination / "label_review.jpg")

    printed = {
        **summary,
        "boundary_warnings": len(summary["boundary_warnings"]),
        "cross_split_identical_dhash_candidates": len(summary["cross_split_identical_dhash_candidates"]),
    }
    print(json.dumps(printed, indent=2))

    if summary["errors"] or summary["cross_split_exact_duplicates"]:
        raise RuntimeError("Dataset audit failed; inspect dataset_audit.json")
    return summary


if __name__ == "__main__":
    audit(ROOT / "support/reports" / "preflight")
