"""Turn one CNR-EXT camera into a SlotSight evaluation dataset (the public reference lot).

CNR-EXT is the full-image part of CNRPark+EXT: 9 fixed cameras over one lot at the
CNR Research Area in Pisa, Nov 2015 to Feb 2016, in SUNNY, OVERCAST and RAINY
folders, with every slot labeled in (almost) every frame. Licence: Open Data
Commons Open Database License (ODbL) v1.0. Credit: G. Amato, F. Carrara,
F. Falchi, C. Gennaro, C. Meghini and C. Vairo, "Deep learning for decentralized
parking lot occupancy detection", Expert Systems with Applications 72 (2017);
http://cnrpark.it/. Decided 2026-12-08 (docs/PLAN.md): the converted labels are a
derived database, so they stay local with the dataset; only results are committed.

Input (download both from http://cnrpark.it/ and put them in one folder):

    <source>/CNRPark+EXT.csv                  per-slot labels for every patch
    <source>/FULL_IMAGE_1000x750/...          from CNR-EXT_FULL_IMAGE_1000x750.tar
    <source>/camera1.csv ... camera9.csv      slot boxes, also from the tar

Output, the folder layout train_classifier.py --dataset and evaluate.py use:

    <out>/slots.json        the camera's slot boxes as polygons, normalised 0-100
    <out>/labels.csv        frame, slot_id, true_status, condition, occluded
    <out>/frames/<set>/<session>/<date>_<HHMM>.jpg
    <out>/dataset.json      source, licence, credit, split and counts (no local paths)

- A session is one capture day (<date>-<weather>), so it is never split between
  tune and test. One day per weather is put in "tune" (seeded, or --tune-day).
- condition follows docs/recording-guide.md: "rain" for the RAINY folders (rain
  wins over evening); otherwise "evening" when the sun is below --evening-below
  degrees (default 0: after sunset or before sunrise, "dusk or dark"), computed
  from the capture time (Italian local time) at the lot's position; else "daytime".
- occluded: CNR-EXT doesn't mark partly hidden slots. --occluded-slot marks a slot
  partly hidden in every frame, for a permanent obstruction such as a tree in
  front of it (camera 3: 188, 191 and 297, decided 2026-12-08); others stay blank.
- The slot boxes are the squares the dataset's patches were cut from, not the
  painted bays.

Usage (from the repository root):

    python slotsight/eval/convert_cnrext.py <source> --camera 3 --out <folder>
    python slotsight/eval/evaluate.py --labels <folder>/labels.csv --frames-dir <folder>/frames --slots <folder>/slots.json --exclude "tune/*"
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app as slotsight  # noqa: E402
import labeling  # noqa: E402

CAMERAS = range(1, 10)
SOURCE_SIZE = (2592, 1944)  # the slot boxes' pixel coordinates refer to the original frames
FRAMES_FOLDER = "FULL_IMAGE_1000x750"
WEATHER_FOLDERS = {"S": "SUNNY", "O": "OVERCAST", "R": "RAINY"}
LOT_POSITION = (43.7196, 10.4236)  # CNR Research Area, Pisa (latitude, longitude)
DEFAULT_EVENING_BELOW = 0.0
CREDIT = (
    'CNRPark+EXT: G. Amato, F. Carrara, F. Falchi, C. Gennaro, C. Meghini and C. Vairo, '
    '"Deep learning for decentralized parking lot occupancy detection", Expert Systems '
    "with Applications 72 (2017); http://cnrpark.it/"
)
LICENCE = "Open Data Commons Open Database License (ODbL) v1.0"


class ConversionError(ValueError):
    """The source folder can't be converted as it is."""


# --- Time and light ------------------------------------------------------------------

def _last_sunday(year: int, month: int) -> date:
    day = date(year, month + 1, 1) - timedelta(days=1) if month < 12 else date(year, 12, 31)
    return day - timedelta(days=(day.weekday() + 1) % 7)


def italian_time_to_utc(local: datetime) -> datetime:
    """CET (UTC+1), or CEST (UTC+2) from the last Sunday of March to the last Sunday
    of October (EU rule, switching at 01:00 UTC). CNR-EXT falls entirely in CET."""
    year = local.year
    summer_start = datetime.combine(_last_sunday(year, 3), datetime.min.time()) + timedelta(hours=2)
    summer_end = datetime.combine(_last_sunday(year, 10), datetime.min.time()) + timedelta(hours=3)
    offset = 2 if summer_start <= local < summer_end else 1
    return (local - timedelta(hours=offset)).replace(tzinfo=timezone.utc)


def sun_elevation(when_utc: datetime, latitude: float, longitude: float) -> float:
    """Solar elevation in degrees (NOAA general solar position formulas, about 0.5°)."""
    day_of_year = when_utc.timetuple().tm_yday
    hours = when_utc.hour + when_utc.minute / 60 + when_utc.second / 3600
    days_in_year = 366 if (when_utc.year % 4 == 0 and when_utc.year % 100 != 0) or when_utc.year % 400 == 0 else 365
    gamma = 2 * math.pi / days_in_year * (day_of_year - 1 + (hours - 12) / 24)
    equation_of_time = 229.18 * (
        0.000075 + 0.001868 * math.cos(gamma) - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma) - 0.040849 * math.sin(2 * gamma)
    )
    declination = (
        0.006918 - 0.399912 * math.cos(gamma) + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma) + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma) + 0.00148 * math.sin(3 * gamma)
    )
    true_solar_minutes = hours * 60 + equation_of_time + 4 * longitude
    hour_angle = math.radians(true_solar_minutes / 4 - 180)
    lat = math.radians(latitude)
    cos_zenith = math.sin(lat) * math.sin(declination) + math.cos(lat) * math.cos(declination) * math.cos(hour_angle)
    return 90 - math.degrees(math.acos(max(-1.0, min(1.0, cos_zenith))))


def condition_for(weather: str, elevation: float, evening_below: float = DEFAULT_EVENING_BELOW) -> str:
    """The recording guide's rule: rain wins over evening; evening is dusk or dark."""
    if weather == "R":
        return "rain"
    if elevation < evening_below:
        return "evening"
    return "daytime"


# --- Reading the dataset -------------------------------------------------------------

def read_slots(path: Path) -> list[dict]:
    """A camera's slot boxes (SlotId, X, Y, W, H in original pixels) as slot polygons,
    normalised 0-100 and clipped to the frame, corners clockwise from the top-left."""
    width, height = SOURCE_SIZE
    slots = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            slot_id = row["SlotId"].strip()
            x, y, w, h = (int(row[key]) for key in ("X", "Y", "W", "H"))
            left, right = (max(0.0, min(100.0, round(v / width * 100, 3))) for v in (x, x + w))
            top, bottom = (max(0.0, min(100.0, round(v / height * 100, 3))) for v in (y, y + h))
            slots.append({"id": slot_id, "points": [[left, top], [right, top], [right, bottom], [left, bottom]]})
    problem = slotsight.slot_config_problem(slots)
    if problem:
        raise ConversionError(f"{path.name}: {problem}")
    return slots


def read_labels(path: Path, camera: int) -> dict[tuple[str, str], dict]:
    """CNRPark+EXT.csv rows for one CNR-EXT camera, grouped by frame:
    (date, HHMM) -> {"weather": S/O/R, "slots": {slot_id: occupied/vacant}}."""
    frames: dict[tuple[str, str], dict] = {}
    camera_code = f"{camera:02d}"
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["camera"].strip() != camera_code:
                continue
            stamp = row["datetime"].strip()  # e.g. 2015-11-12_07.09
            day, _, clock = stamp.partition("_")
            hhmm = clock.replace(".", "")
            weather = row["weather"].strip().upper()
            if weather not in WEATHER_FOLDERS or len(hhmm) != 4 or not hhmm.isdigit():
                raise ConversionError(f"unexpected label row: {stamp!r}, weather {weather!r}")
            status = {"1": "occupied", "0": "vacant"}.get(row["occupancy"].strip())
            if status is None:
                raise ConversionError(f"unexpected occupancy {row['occupancy']!r} at {stamp}")
            entry = frames.setdefault((day, hhmm), {"weather": weather, "slots": {}})
            if entry["weather"] != weather:
                raise ConversionError(f"{stamp}: labeled both {entry['weather']} and {weather}")
            entry["slots"][row["slot_id"].strip()] = status
    return frames


def choose_tune_days(days_by_weather: dict[str, list[str]], seed: int, chosen: list[str] | None = None) -> set[str]:
    """One whole capture day per weather for tuning, unless days are given."""
    if chosen:
        return set(chosen)
    rng = random.Random(seed)
    return {rng.choice(sorted(days)) for days in days_by_weather.values() if days}


# --- Conversion ----------------------------------------------------------------------

def convert(
    source: Path,
    out: Path,
    camera: int,
    *,
    seed: int = 0,
    evening_below: float = DEFAULT_EVENING_BELOW,
    tune_days: list[str] | None = None,
    labels_csv: Path | None = None,
    occluded_slots: list[str] | None = None,
) -> dict:
    if camera not in CAMERAS:
        raise ConversionError(f"camera must be 1 to 9, not {camera}")
    if (out / "labels.csv").exists():
        raise ConversionError(f"{out} already holds a converted dataset; choose an empty folder")
    slots = read_slots(source / f"camera{camera}.csv")
    slot_ids = {slot["id"] for slot in slots}
    occluded = set(occluded_slots or [])
    if occluded - slot_ids:
        raise ConversionError(f"--occluded-slot not in camera {camera}: {', '.join(sorted(occluded - slot_ids))}")
    frames = read_labels(labels_csv or source / "CNRPark+EXT.csv", camera)

    found: dict[tuple[str, str], Path] = {}
    missing_frames = 0
    for key, entry in frames.items():
        day, hhmm = key
        image = source / FRAMES_FOLDER / WEATHER_FOLDERS[entry["weather"]] / day / f"camera{camera}" / f"{day}_{hhmm}.jpg"
        if image.is_file():
            found[key] = image
        else:
            missing_frames += 1
    if not found:
        raise ConversionError(f"no labeled frames of camera {camera} found under {FRAMES_FOLDER}/")

    days_by_weather: dict[str, set[str]] = defaultdict(set)
    for day, hhmm in found:
        days_by_weather[frames[(day, hhmm)]["weather"]].add(day)
    unknown_days = set(tune_days or []) - {day for day, _ in found}
    if unknown_days:
        raise ConversionError(f"--tune-day not in this camera's data: {', '.join(sorted(unknown_days))}")
    tune = choose_tune_days({w: sorted(d) for w, d in days_by_weather.items()}, seed, tune_days)

    rows = []
    counts: Counter = Counter()
    unknown_slots = 0
    for (day, hhmm), image in sorted(found.items()):
        entry = frames[(day, hhmm)]
        local = datetime.strptime(f"{day} {hhmm}", "%Y-%m-%d %H%M")
        elevation = sun_elevation(italian_time_to_utc(local), *LOT_POSITION)
        condition = condition_for(entry["weather"], elevation, evening_below)
        split = "tune" if day in tune else "test"
        session = f"{day}-{WEATHER_FOLDERS[entry['weather']].lower()}"
        frame = f"{split}/{session}/{image.name}"
        target = out / "frames" / frame
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image, target)
        labeled = {slot_id: status for slot_id, status in entry["slots"].items() if slot_id in slot_ids}
        unknown_slots += len(entry["slots"]) - len(labeled)
        for slot_id in sorted(labeled):
            rows.append({"frame": frame, "slot_id": slot_id, "true_status": labeled[slot_id], "condition": condition, "occluded": "1" if slot_id in occluded else ""})
        counts[(split, condition, "frames")] += 1
        counts[(split, condition, "labels")] += len(labeled)
        counts[(split, condition, "full_frames")] += int(len(labeled) == len(slot_ids))

    out.mkdir(parents=True, exist_ok=True)
    slotsight.write_atomic(out / "slots.json", json.dumps(slots, indent=2) + "\n")
    with (out / "labels.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=labeling.LABEL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "source": "CNR-EXT full images (CNRPark+EXT), 1000x750",
        "licence": LICENCE,
        "credit": CREDIT,
        "camera": camera,
        "slots": len(slots),
        "tune_days": sorted(tune),
        "seed": None if tune_days else seed,
        "evening_rule": f"sun below {evening_below} degrees at {LOT_POSITION} (Italian local time); rain wins over evening",
        "occluded": f"slots {', '.join(sorted(occluded))} marked partly hidden in every frame" if occluded else "not labeled in CNR-EXT",
        "converted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "missing_frames": missing_frames,
        "labels_for_unknown_slots": unknown_slots,
        "counts": {
            split: {
                condition: {kind: counts[(split, condition, kind)] for kind in ("frames", "labels", "full_frames")}
                for condition in ("daytime", "evening", "rain")
                if counts[(split, condition, "frames")]
            }
            for split in ("tune", "test")
        },
    }
    slotsight.write_atomic(out / "dataset.json", json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", type=Path, help="folder with CNRPark+EXT.csv, FULL_IMAGE_1000x750/ and camera*.csv")
    parser.add_argument("--camera", type=int, required=True, help="CNR-EXT camera, 1 to 9")
    parser.add_argument("--out", type=Path, required=True, help="empty output folder (keep it outside the repository)")
    parser.add_argument("--labels-csv", type=Path, help="CNRPark+EXT.csv, if not in the source folder")
    parser.add_argument("--seed", type=int, default=0, help="picks the tune day for each weather (default 0)")
    parser.add_argument("--tune-day", action="append", default=[], metavar="YYYY-MM-DD", help="use these days for tuning instead (repeatable)")
    parser.add_argument("--occluded-slot", action="append", default=[], metavar="ID", help="mark this slot partly hidden in every frame, e.g. one behind a tree (repeatable)")
    parser.add_argument("--evening-below", type=float, default=DEFAULT_EVENING_BELOW, help="sun elevation in degrees under which a frame is 'evening' (default 0)")
    args = parser.parse_args()
    try:
        summary = convert(
            args.source, args.out, args.camera,
            seed=args.seed, evening_below=args.evening_below,
            tune_days=args.tune_day or None, labels_csv=args.labels_csv,
            occluded_slots=args.occluded_slot,
        )
    except ConversionError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps({key: summary[key] for key in ("camera", "slots", "tune_days", "counts", "missing_frames", "labels_for_unknown_slots")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
