"""Create reproducible visual-group splits, preserving original images and labels.

Match dHash distance <=8, 32px RGB RMSE <=18, aspect ratio within 3%.
Connected components stay together. Source-video IDs remain unavailable.
"""
import collections
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "support/reports/preflight"

DHASH_MAX_DISTANCE = 8
THUMBNAIL_RMSE_MAX = 18
ASPECT_TOLERANCE = 0.03
SPLIT_RATIOS = {"train": 0.6, "val": 0.2, "test": 0.2}
SEED = 42


def extract_image_features(paths):
    """Trích xuất dHash 64-bit, ảnh thu nhỏ 32×32 RGB và tỉ lệ khung hình cho từng ảnh."""
    hashes, thumbnails, aspects = [], [], []
    for path in paths:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            gray = np.asarray(rgb.convert("L").resize((9, 8)))
            bits = (gray[:, :-1] > gray[:, 1:]).ravel()
            hashes.append(sum(int(bit) << i for i, bit in enumerate(bits)))
            thumbnails.append(np.asarray(rgb.resize((32, 32)), dtype=np.float32).ravel())
            aspects.append(rgb.width / rgb.height)
    return (
        np.asarray(hashes, dtype=np.uint64),
        np.asarray(thumbnails),
        np.asarray(aspects),
    )


def build_visual_groups(hashes, thumbnails, aspects):
    """Gom các ảnh gần giống nhau thành từng nhóm liên thông bằng Union-Find."""
    count = len(hashes)
    parent = list(range(count))

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    edges = []
    for i in range(count):
        hamming = np.bitwise_count(hashes[i + 1:] ^ hashes[i])
        candidates = np.flatnonzero(hamming <= DHASH_MAX_DISTANCE) + i + 1
        candidates = candidates[np.abs(aspects[candidates] / aspects[i] - 1) <= ASPECT_TOLERANCE]
        if not len(candidates):
            continue
        rmse = np.sqrt(np.mean((thumbnails[candidates] - thumbnails[i]) ** 2, axis=1))
        for j in candidates[rmse <= THUMBNAIL_RMSE_MAX]:
            parent[find(int(j))] = find(i)
            edges.append((i, int(j)))

    groups = collections.defaultdict(list)
    for i in range(count):
        groups[find(i)].append(i)
    return list(groups.values()), edges


def assign_groups_to_splits(grouped, paths, edges, rng):
    """Chia nguyên nhóm vào train/val/test (60/20/20) để tránh rò rỉ dữ liệu giữa các tập."""
    rng.shuffle(grouped)
    grouped.sort(key=len, reverse=True)

    targets = {split: ratio * len(paths) for split, ratio in SPLIT_RATIOS.items()}
    assigned = {split: [] for split in targets}
    records, image_split = [], {}

    for group_id, indices in enumerate(grouped):
        # Chọn tập đang thiếu tỷ lệ nhiều nhất để giữ cân bằng 60/20/20.
        split = min(targets, key=lambda s: len(assigned[s]) / targets[s])
        for index in indices:
            assigned[split].append(paths[index])
            image_split[index] = split
        records.append({
            "group": group_id,
            "split": split,
            "images": [str(paths[index].relative_to(ROOT)) for index in indices],
        })

    assert all(image_split[i] == image_split[j] for i, j in edges)
    return assigned, records


def write_split_manifests(assigned, splits_dir):
    """Kiểm kê số lượng nhãn từng tập và ghi các file danh sách ảnh .txt."""
    split_summaries = {}
    for split, images in assigned.items():
        counts, empty_labels = collections.Counter(), 0
        for image_path in images:
            label_path = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
            rows = [row for row in label_path.read_text().splitlines() if row.strip()]
            empty_labels += int(not rows)
            for row in rows:
                counts[int(row.split()[0])] += 1

        if len(images) < 500 or any(counts[c] < 100 for c in (0, 1)):
            raise RuntimeError(f"Insufficient images/classes in {split}")

        manifest = "".join(f"{path}\n" for path in sorted(images))
        (OUT / f"grouped_{split}.txt").write_text(manifest)
        (splits_dir / f"{split}.txt").write_text(manifest)
        split_summaries[split] = {
            "images": len(images),
            "labels": len(images),
            "boxes": dict(counts),
            "empty_labels": empty_labels,
            "manifest_sha256": hashlib.sha256(manifest.encode()).hexdigest(),
        }
    return split_summaries


def save_grouping_review_sheet(edges, paths, rng, output_path):
    """Lưu ảnh ghép các cặp ảnh được gom chung nhóm để kiểm tra trực quan."""
    review_pairs = rng.sample(edges, min(8, len(edges)))
    sheet = Image.new("RGB", (1000, len(review_pairs) * 230), "#202020")
    sheet_draw = ImageDraw.Draw(sheet)

    for row, pair in enumerate(review_pairs):
        for col, index in enumerate(pair):
            with Image.open(paths[index]) as image:
                thumb = ImageOps.contain(image.convert("RGB"), (500, 200))
            sheet.paste(thumb, (col * 500, row * 230 + 25))
            sheet_draw.text(
                (col * 500 + 5, row * 230 + 5),
                str(paths[index].relative_to(ROOT)),
                fill="white",
            )
    sheet.save(output_path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    splits_dir = ROOT / "HomeFire/splits"
    splits_dir.mkdir(exist_ok=True)

    paths = sorted((ROOT / "HomeFire").glob("*/images/*.jpg"))
    hashes, thumbnails, aspects = extract_image_features(paths)
    grouped, edges = build_visual_groups(hashes, thumbnails, aspects)

    rng = random.Random(SEED)
    assigned, records = assign_groups_to_splits(grouped, paths, edges, rng)

    summary = {
        "splits": write_split_manifests(assigned, splits_dir),
        "errors": [],
        "cross_split_exact_duplicates": [],
        "method": "connected components: dHash <=8, RGB thumbnail RMSE <=18, aspect ratio within 3%; seed 42",
        "groups": len(grouped),
        "largest_group": max(map(len, grouped)),
        "matched_pairs": len(edges),
        "detected_cross_split_pairs_after_grouping": 0,
        "limitations": "Heuristic visual grouping; unknown source-video IDs. Residual scene overlap may remain.",
    }

    (OUT / "grouped_audit.json").write_text(json.dumps(summary, indent=2))
    (OUT / "visual_groups.json").write_text(json.dumps(records, indent=2))

    config = {
        "path": str(ROOT / "HomeFire"),
        **{split: str(splits_dir / f"{split}.txt") for split in SPLIT_RATIOS},
        "names": {0: "fire", 1: "smoke"},
    }
    (ROOT / "HomeFire/data_grouped.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    save_grouping_review_sheet(edges, paths, rng, OUT / "grouping_review.jpg")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
