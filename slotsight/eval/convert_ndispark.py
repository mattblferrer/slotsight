"""Turn NDISPark into SlotSight evaluation datasets, one per camera (night evidence for R-05).

NDISPark (Night and Day Instance Segmented Park) has about 250 images from 7 fixed
fisheye cameras over parking areas in Italy, with every car outlined by hand
(COCO instance masks) in its train and validation splits. Licence: Open Data
Commons Attribution License (ODC-BY) v1.0. Credit: L. Ciampi, C. Santiago,
J. P. Costeira, C. Gennaro and G. Amato, NDISPark dataset (Zenodo,
doi:10.5281/zenodo.6560823), and "Domain Adaptation for Traffic Density
Estimation", VISAPP 2021. Decided 2026-12-08 (docs/PLAN.md): the converted labels
and the bay outlines stay local with the dataset; only results are committed.

NDISPark marks cars, not parking bays, so this needs a bays file: a JSON object
mapping each camera id ("60", "62", ...) to its slot list in slots.json form
(normalised 0-100). Each slot is labeled from the dataset's own masks, never
from a model:

- each car mask belongs to the slot it overlaps most (intersection over union),
  if that overlap is at least MATCH_IOU: the slot is "occupied";
- an unmatched slot at least TAKEN_COVER covered by cars (a car across two bays)
  is "occupied" too;
- an unmatched slot less than FREE_COVER covered is "vacant";
- anything in between is left unlabeled and counted as ambiguous.

Input: the extracted ndis_park.zip (train/imgs, train/train_coco_annotations.json,
validation/imgs, validation/val_coco_annotations.json). The test split has
counts only and is not used.

Output, one folder per camera, the layout evaluate.py --dataset and
train_classifier.py --dataset use:

    <out>/camera-<id>/slots.json
    <out>/camera-<id>/labels.csv     frame, slot_id, true_status, condition, occluded
    <out>/camera-<id>/frames/<tune|test>/<date>-camera<id>/<file>.jpg
    <out>/camera-<id>/dataset.json   source, licence, credit, split and counts (no local paths)

- The file names hold the capture time (Unix seconds). NDISPark's split names
  don't follow the light: its "train" split has night images and its
  "validation" split daytime ones, so the condition comes from the capture time:
  "evening" when the sun is below --evening-below degrees (default 0, "dusk or
  dark" as in docs/recording-guide.md) at --position, else "daytime". The
  dataset gives no location; the default is an approximate point in northern
  Italy, which can shift a twilight image's condition by minutes, not a night's.
- A session is one camera on one local (Italian) day, never split. Every session
  holding an evening image is "test", so the classifier is never tuned on night.
  Daytime-only sessions go to "tune" in seeded order until about a third of the
  camera's daytime images are there.
- occluded: NDISPark doesn't mark partly hidden cars. A bay marked
  "partly_hidden": true in the bays file (a permanent obstruction in front, such
  as a tree) keeps the flag in slots.json and is labeled occluded in every frame,
  as convert_cnrext.py --occluded-slot does; other bays stay blank.

Usage (from the repository root):

    python slotsight/eval/convert_ndispark.py <extracted> --bays <bays.json> --out <folder>
    python slotsight/eval/evaluate.py --dataset <folder>/camera-60 --dataset <folder>/camera-62 ... --exclude "tune/*"
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import app as slotsight  # noqa: E402
import convert_cnrext as cnr  # noqa: E402

SPLITS = (("train", "train_coco_annotations.json"), ("validation", "val_coco_annotations.json"))
DEFAULT_POSITION = (45.6, 10.6)  # approximate: the dataset gives no location
MATCH_IOU = 0.3
TAKEN_COVER = 0.5
FREE_COVER = 0.15
TUNE_SHARE = 1 / 3
RASTER_SCALE = 4  # masks and slots are compared at a quarter of the image size
CREDIT = (
    "NDISPark: L. Ciampi, C. Santiago, J. P. Costeira, C. Gennaro and G. Amato, Night and Day "
    "Instance Segmented Park (NDISPark) Dataset, Zenodo, doi:10.5281/zenodo.6560823; and "
    '"Domain Adaptation for Traffic Density Estimation", VISAPP 2021'
)
LICENCE = "Open Data Commons Attribution License (ODC-BY) v1.0"


class ConversionError(ValueError):
    """The input can't be converted as it is."""


def utc_to_italian_time(when_utc: datetime) -> datetime:
    """Italian local time (CET/CEST) for a naive UTC time."""
    summer = when_utc + timedelta(hours=2)
    # italian_time_to_utc returns an aware time; compare it as naive UTC.
    return summer if cnr.italian_time_to_utc(summer).replace(tzinfo=None) == when_utc else when_utc + timedelta(hours=1)


def capture_time(file_name: str) -> tuple[str, datetime]:
    """(camera id, naive UTC capture time) from a name like 60_1537648298.jpg."""
    camera, _, stamp = Path(file_name).stem.partition("_")
    try:
        return camera, datetime.fromtimestamp(int(stamp), timezone.utc).replace(tzinfo=None)
    except ValueError as error:
        raise ConversionError(f"{file_name}: expected <camera>_<unix seconds>.jpg") from error


def raster(polygons: list[np.ndarray], size: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(size, np.uint8)
    for polygon in polygons:
        cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 1)
    return mask.astype(bool)


def label_slots(slot_masks: dict[str, np.ndarray], car_masks: list[np.ndarray]) -> dict[str, str | None]:
    """Each slot's status from the cars' masks (see the module docstring); None = ambiguous."""
    occupied: set[str] = set()
    for car in car_masks:
        best, best_iou = None, 0.0
        for slot_id, slot in slot_masks.items():
            union = np.logical_or(slot, car).sum()
            iou = np.logical_and(slot, car).sum() / union if union else 0.0
            if iou > best_iou:
                best, best_iou = slot_id, iou
        if best is not None and best_iou >= MATCH_IOU:
            occupied.add(best)
    cars = np.logical_or.reduce(car_masks) if car_masks else None
    statuses: dict[str, str | None] = {}
    for slot_id, slot in slot_masks.items():
        if slot_id in occupied:
            statuses[slot_id] = "occupied"
            continue
        cover = np.logical_and(slot, cars).sum() / max(1, slot.sum()) if cars is not None else 0.0
        statuses[slot_id] = "occupied" if cover >= TAKEN_COVER else "vacant" if cover < FREE_COVER else None
    return statuses


def read_bays(path: Path) -> dict[str, list[dict]]:
    try:
        bays = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ConversionError(f"Could not read the bays file {path}: {error}") from error
    if not isinstance(bays, dict) or not bays:
        raise ConversionError("The bays file must map camera ids to slot lists.")
    for camera, slots in bays.items():
        problem = slotsight.slot_config_problem(slots) if isinstance(slots, list) and slots else "no slots"
        if problem:
            raise ConversionError(f"Camera {camera}: {problem}")
    return bays


def read_images(source: Path) -> dict[str, list[dict]]:
    """Every annotated image, grouped by camera: split, file, size, capture time, car polygons."""
    by_camera: dict[str, list[dict]] = defaultdict(list)
    for split, annotations in SPLITS:
        path = source / split / annotations
        if not path.is_file():
            raise ConversionError(f"{path} not found: extract ndis_park.zip into {source}")
        coco = json.loads(path.read_text(encoding="utf-8"))
        cars = defaultdict(list)
        for annotation in coco["annotations"]:
            cars[annotation["image_id"]].extend(np.array(part, np.float32).reshape(-1, 2) for part in annotation["segmentation"])
        for image in coco["images"]:
            camera, when = capture_time(image["file_name"])
            by_camera[camera].append(
                {"split": split, "file": image["file_name"], "size": (image["width"], image["height"]), "utc": when, "cars": cars[image["id"]]}
            )
    return by_camera


def convert(
    source: Path,
    out: Path,
    bays: dict[str, list[dict]],
    *,
    seed: int = 0,
    evening_below: float = cnr.DEFAULT_EVENING_BELOW,
    position: tuple[float, float] = DEFAULT_POSITION,
) -> dict:
    images = read_images(source)
    missing = sorted(set(bays) - set(images))
    if missing:
        raise ConversionError(f"No annotated images for camera(s) {', '.join(missing)}; cameras: {', '.join(sorted(images))}")
    summary: dict = {"cameras": {}}
    for camera in sorted(bays):
        folder = out / f"camera-{camera}"
        if (folder / "labels.csv").exists():
            raise ConversionError(f"{folder} already holds labels.csv; choose a new --out folder.")
        slots = bays[camera]
        hidden = {str(slot["id"]) for slot in slots if slot.get("partly_hidden") is True}
        rows, counts, ambiguous = [], Counter(), 0
        sessions: dict[str, list[dict]] = defaultdict(list)
        for image in sorted(images[camera], key=lambda item: item["utc"]):
            local = utc_to_italian_time(image["utc"])
            image["condition"] = cnr.condition_for("S", cnr.sun_elevation(image["utc"], *position), evening_below)
            image["session"] = f"{local:%Y-%m-%d}-camera{camera}"
            sessions[image["session"]].append(image)

        # Night never goes to tune; daytime-only sessions fill tune up to TUNE_SHARE of the daytime images.
        day_total = sum(image["condition"] == "daytime" for image in images[camera])
        candidates = sorted(name for name, items in sessions.items() if all(item["condition"] == "daytime" for item in items))
        random.Random(f"{seed}-{camera}").shuffle(candidates)
        tune: set[str] = set()
        for name in candidates:
            if sum(len(sessions[t]) for t in tune) >= TUNE_SHARE * day_total:
                break
            tune.add(name)

        for name, items in sorted(sessions.items()):
            split = "tune" if name in tune else "test"
            for image in items:
                width, height = image["size"]
                size = (height // RASTER_SCALE, width // RASTER_SCALE)
                scale = np.float32([width / 100 / RASTER_SCALE, height / 100 / RASTER_SCALE])
                slot_masks = {str(slot["id"]): raster([np.array(slot["points"], np.float32) * scale], size) for slot in slots}
                car_masks = [raster([polygon / RASTER_SCALE], size) for polygon in image["cars"]]
                frame = f"{split}/{name}/{image['file']}"
                for slot_id, status in label_slots(slot_masks, car_masks).items():
                    if status is None:
                        ambiguous += 1
                        continue
                    rows.append({"frame": frame, "slot_id": slot_id, "true_status": status, "condition": image["condition"], "occluded": "1" if slot_id in hidden else ""})
                target = folder / "frames" / frame
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / image["split"] / "imgs" / image["file"], target)
                counts[(split, image["condition"], "frames")] += 1
        for row in rows:
            counts[(row["frame"].split("/")[0], row["condition"], "labels")] += 1

        folder.mkdir(parents=True, exist_ok=True)
        (folder / "slots.json").write_text(json.dumps(slots, indent=2), encoding="utf-8")
        with (folder / "labels.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["frame", "slot_id", "true_status", "condition", "occluded"])
            writer.writeheader()
            writer.writerows(rows)
        camera_summary = {
            "slots": len(slots),
            "partly_hidden": sorted(hidden),
            "tune_sessions": sorted(tune),
            "ambiguous_slot_readings": ambiguous,
            "counts": {
                split: {condition: {"frames": counts[(split, condition, "frames")], "labels": counts[(split, condition, "labels")]} for condition in ("daytime", "evening")}
                for split in ("tune", "test")
            },
        }
        (folder / "dataset.json").write_text(
            json.dumps(
                {
                    "source": f"NDISPark camera {camera}",
                    "licence": LICENCE,
                    "credit": CREDIT,
                    "labels_from": "the dataset's hand-drawn car masks (eval/convert_ndispark.py rules)",
                    "evening_below_degrees": evening_below,
                    "position": list(position),
                    "seed": seed,
                    **camera_summary,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        summary["cameras"][camera] = camera_summary
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="the extracted ndis_park.zip")
    parser.add_argument("--bays", type=Path, required=True, help="JSON: camera id -> slot list (normalised 0-100)")
    parser.add_argument("--out", type=Path, required=True, help="output folder (one camera-<id> folder per camera)")
    parser.add_argument("--seed", type=int, default=0, help="seed for the tune sessions")
    parser.add_argument("--evening-below", type=float, default=cnr.DEFAULT_EVENING_BELOW, help="sun elevation (degrees) below which a frame is 'evening'")
    parser.add_argument("--position", type=float, nargs=2, default=DEFAULT_POSITION, metavar=("LAT", "LON"), help="where the sun is computed for")
    args = parser.parse_args()
    try:
        summary = convert(args.source, args.out, read_bays(args.bays), seed=args.seed, evening_below=args.evening_below, position=tuple(args.position))
    except ConversionError as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
