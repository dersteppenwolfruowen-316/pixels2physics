"""Canonical records for every MPMWorlds scene in the full archive, so scripts/build_sft_data.py can build the
full-data run. Only the fields build_sft_data.py reads are written.

The validation and test sets are kept identical to SFT-2000 (same 200 + 200 scenes, checked by file hash), so the
full-data model is scored on exactly the same test scenes. Every other parent family goes to train; families that
SFT-2000 put in validation or test never appear in train.

    python scripts/make_full_records.py --archive-root data/sft_full_raw --out data/sft_full_src
    python scripts/build_sft_data.py --data-root data/sft_full_src --out data/sft_full --configs c4_scaffold --no-controls
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_sft_data import extract_scene, physics_target, scaffold  # noqa: E402

SCENE = re.compile(r"^scene_(\d{6})_(base|modification_\d+|perturbation_\d+)$")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frame_count(video: Path) -> int:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=nb_read_packets", "-of", "csv=p=0", str(video)], capture_output=True, text=True)
    return int(out.stdout.strip() or 0)


def check(scene_dir: Path) -> tuple[str, int]:
    """'ok' or the reason the scene is dropped, and its frame count."""
    if not all((scene_dir / f).is_file() for f in ("program.py", "scene.yaml", "video.mp4")):
        return "missing file", 0
    try:
        config = yaml.safe_load((scene_dir / "scene.yaml").read_text(encoding="utf-8"))
        _, objects, _ = extract_scene(config)
        physics_target(objects)
    except Exception as exc:  # noqa: BLE001 - any unparsable scene is dropped and counted
        return f"yaml: {type(exc).__name__}", 0
    if scaffold((scene_dir / "program.py").read_text(encoding="utf-8")) is None:
        return "no scaffold", 0
    total = frame_count(scene_dir / "video.mp4")
    return ("ok" if total >= 30 else "short video"), total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive-root", type=Path, default=Path("data/sft_full_raw"))
    parser.add_argument("--subset", type=Path, default=Path("data/SFT-2000/canonical_records.jsonl"))
    parser.add_argument("--subset-raw", type=Path, default=Path("data/SFT-2000/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/sft_full_src"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    subset = [json.loads(line) for line in args.subset.read_text().splitlines() if line]
    held = {r["scene_id"]: r for r in subset if r["split"] in ("validation", "test")}
    held_parents = {r["parent_id"]: r["split"] for r in held.values()}

    dirs = sorted(p for p in args.archive_root.glob("*/instances/*") if p.is_dir() and SCENE.match(p.name))
    by_id = {p.name: p for p in dirs}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = dict(zip((p.name for p in dirs), pool.map(check, dirs)))

    records, dropped = [], Counter()
    for scene_id, scene_dir in by_id.items():
        parent, variant = SCENE.match(scene_id).groups()
        if parent in held_parents and scene_id not in held:
            dropped["held-out family, not in SFT-2000"] += 1
            continue
        status, total = results[scene_id]
        if status != "ok":
            dropped[status] += 1
            continue
        records.append({
            "scene_id": scene_id, "parent_id": parent, "variant": variant,
            "split": held_parents.get(parent, "train"),
            "program_path": str(scene_dir.relative_to(args.archive_root) / "program.py"),
            "observation": {"video_metadata": {"frame_count": total}},
        })

    # validation and test must be the SFT-2000 scenes, byte for byte
    missing = sorted(set(held) - {r["scene_id"] for r in records})
    if missing:
        raise SystemExit(f"{len(missing)} SFT-2000 validation/test scenes missing or dropped, e.g. {missing[:5]}")
    for scene_id, r in held.items():
        ours, theirs = by_id[scene_id], args.subset_raw / Path(r["program_path"]).parent
        for name in ("program.py", "scene.yaml"):
            if sha256(ours / name) != sha256(theirs / name):
                raise SystemExit(f"{scene_id}/{name} differs from SFT-2000")

    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.out / "raw"
    if not raw.exists():
        raw.symlink_to(args.archive_root.resolve(), target_is_directory=True)
    with (args.out / "canonical_records.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    report = {
        "scenes_found": len(dirs),
        "records": len(records),
        "split_counts": dict(Counter(r["split"] for r in records)),
        "train_parents": len({r["parent_id"] for r in records if r["split"] == "train"}),
        "frame_counts": dict(Counter(r["observation"]["video_metadata"]["frame_count"] for r in records)),
        "dropped": dict(dropped),
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
