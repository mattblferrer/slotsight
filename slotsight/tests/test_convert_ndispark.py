"""The NDISPark converter (eval/convert_ndispark.py) for the night reference (decision 2026-12-08)."""

import csv
import json
import sys
from datetime import datetime, timezone

import cv2
import numpy as np
import pytest
from conftest import TWO_SLOTS, blank_frame

import convert_ndispark as nd
import evaluate

WIDTH, HEIGHT = 200, 100
# Two bays side by side, normalised 0-100: A is x 10-40, B is x 60-90.
BAYS = {
    "60": [
        {"id": "A", "points": [[10, 10], [40, 10], [40, 90], [10, 90]]},
        {"id": "B", "points": [[60, 10], [90, 10], [90, 90], [60, 90]]},
    ]
}
NOON = int(datetime(2018, 9, 23, 10, 0, tzinfo=timezone.utc).timestamp())  # 12:00 in Italy
MIDNIGHT = int(datetime(2018, 9, 23, 22, 0, tzinfo=timezone.utc).timestamp())  # 00:00 on the 24th in Italy
NEXT_NOON = NOON + 2 * 86400


def car(x0, x1, y0=12, y1=88):
    """A car mask polygon in pixels, from normalised x and y ranges."""
    left, right, top, bottom = x0 * WIDTH / 100, x1 * WIDTH / 100, y0 * HEIGHT / 100, y1 * HEIGHT / 100
    return [[left, top, right, top, right, bottom, left, bottom]]


def make_source(root, images):
    """images: {split: [(unix time, [car(...), ...])]} for camera 60."""
    for split, annotations in nd.SPLITS:
        (root / split / "imgs").mkdir(parents=True)
        coco = {"images": [], "annotations": [], "categories": [{"id": 3, "name": "car"}]}
        for index, (stamp, cars) in enumerate(images.get(split, [])):
            name = f"60_{stamp}.jpg"
            cv2.imwrite(str(root / split / "imgs" / name), np.full((HEIGHT, WIDTH, 3), 90, np.uint8))
            coco["images"].append({"id": index, "file_name": name, "width": WIDTH, "height": HEIGHT})
            for segmentation in cars:
                coco["annotations"].append({"id": len(coco["annotations"]), "image_id": index, "category_id": 3, "segmentation": segmentation})
        (root / split / annotations).write_text(json.dumps(coco), encoding="utf-8")
    return root


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_slots_are_labeled_from_the_car_masks():
    size = (HEIGHT, WIDTH)
    scale = np.float32([WIDTH / 100, HEIGHT / 100])
    slots = {slot["id"]: nd.raster([np.array(slot["points"], np.float32) * scale], size) for slot in BAYS["60"]}

    def masks(*polygons):
        return [nd.raster([np.array(polygon, np.float32).reshape(-1, 2)], size) for polygon in polygons]

    assert nd.label_slots(slots, masks(car(11, 39)[0])) == {"A": "occupied", "B": "vacant"}
    assert nd.label_slots(slots, []) == {"A": "vacant", "B": "vacant"}
    # A car over A's edge, covering a fifth of it: neither clearly free nor taken.
    assert nd.label_slots(slots, masks(car(0, 16)[0]))["A"] is None
    # One car across both bays takes the one it overlaps most; the other, half covered, is taken too.
    straddling = nd.label_slots(slots, masks(car(15, 85)[0]))
    assert straddling == {"A": "occupied", "B": "occupied"}


def test_converts_each_camera_with_conditions_from_the_capture_time(tmp_path):
    source = make_source(
        tmp_path / "src",
        {
            # NDISPark's split names don't follow the light: a night image in "train".
            "train": [(NOON, [car(11, 39)]), (MIDNIGHT, [car(61, 89)])],
            "validation": [(NEXT_NOON, [])],
        },
    )
    out = tmp_path / "out"
    summary = nd.convert(source, out, BAYS)
    folder = out / "camera-60"
    rows = read_rows(folder / "labels.csv")
    by_key = {(row["frame"], row["slot_id"]): row for row in rows}

    night = f"test/2018-09-24-camera60/60_{MIDNIGHT}.jpg"
    assert by_key[(night, "B")]["true_status"] == "occupied"
    assert by_key[(night, "B")]["condition"] == "evening"
    assert by_key[(night, "A")]["true_status"] == "vacant"
    assert all(row["condition"] == "daytime" for row in rows if row["frame"] != night)
    # Night is never tuned on: its session is always "test".
    assert all(row["frame"].startswith("test/") for row in rows if row["condition"] == "evening")
    assert all((folder / "frames" / row["frame"]).is_file() for row in rows)
    assert json.loads((folder / "slots.json").read_text(encoding="utf-8")) == BAYS["60"]

    # The harness accepts the labels as written.
    assert len(evaluate.read_labels(folder / "labels.csv", ["A", "B"])) == len(rows) == 6
    written = (folder / "dataset.json").read_text(encoding="utf-8")
    assert json.loads(written)["licence"].startswith("Open Data Commons Attribution")
    assert str(tmp_path) not in written  # no local paths
    assert summary["cameras"]["60"]["counts"]["test"]["evening"] == {"frames": 1, "labels": 2}


def test_a_bay_marked_partly_hidden_is_labeled_occluded_in_every_frame(tmp_path):
    source = make_source(tmp_path / "src", {"train": [(NOON, [car(11, 39)]), (MIDNIGHT, [])]})
    bays = {"60": [BAYS["60"][0], {**BAYS["60"][1], "partly_hidden": True}]}  # a tree in front of B
    summary = nd.convert(source, tmp_path / "out", bays)
    folder = tmp_path / "out" / "camera-60"
    rows = read_rows(folder / "labels.csv")
    assert {row["occluded"] for row in rows if row["slot_id"] == "B"} == {"1"}
    assert {row["occluded"] for row in rows if row["slot_id"] == "A"} == {""}
    assert json.loads((folder / "slots.json").read_text(encoding="utf-8"))[1]["partly_hidden"] is True
    assert summary["cameras"]["60"]["partly_hidden"] == ["B"]


def test_refuses_to_overwrite_and_reports_bad_input(tmp_path):
    source = make_source(tmp_path / "src", {"train": [(NOON, [])]})
    nd.convert(source, tmp_path / "out", BAYS)
    with pytest.raises(nd.ConversionError, match="already holds"):
        nd.convert(source, tmp_path / "out", BAYS)
    with pytest.raises(nd.ConversionError, match="No annotated images for camera"):
        nd.convert(source, tmp_path / "other", {"99": BAYS["60"]})
    bays = tmp_path / "bays.json"
    bays.write_text(json.dumps({"60": [{"id": "A", "points": [[0, 0], [1, 1], [2, 2]]}]}), encoding="utf-8")
    with pytest.raises(nd.ConversionError, match="no area"):
        nd.read_bays(bays)


def test_italian_local_day_and_capture_time():
    assert nd.capture_time("64_1537648298.jpg") == ("64", datetime(2018, 9, 22, 20, 31, 38))
    assert nd.utc_to_italian_time(datetime(2018, 9, 22, 22, 30)) == datetime(2018, 9, 23, 0, 30)  # CEST
    assert nd.utc_to_italian_time(datetime(2018, 12, 22, 22, 30)) == datetime(2018, 12, 22, 23, 30)  # CET
    with pytest.raises(nd.ConversionError):
        nd.capture_time("no-time.jpg")


# --- evaluate.py --dataset: several layouts in one run ------------------------------------


def make_dataset(folder, slots, rows):
    (folder / "frames").mkdir(parents=True)
    (folder / "slots.json").write_text(json.dumps(slots), encoding="utf-8")
    for frame in {row[0] for row in rows}:
        cv2.imwrite(str(folder / "frames" / frame), blank_frame())
    with (folder / "labels.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(evaluate.LABEL_COLUMNS)
        writer.writerows(rows)
    return folder


def test_several_datasets_are_scored_together_with_their_own_layouts(app, fake_detector, tmp_path, monkeypatch, capsys):
    one = make_dataset(tmp_path / "one", TWO_SLOTS, [["a.png", "L", "vacant", "daytime", ""], ["a.png", "R", "vacant", "daytime", ""]])
    other_slots = [{"id": "L", "points": [[0, 0], [100, 0], [100, 100], [0, 100]]}]  # same id, another layout
    two = make_dataset(tmp_path / "two", other_slots, [["a.png", "L", "vacant", "evening", ""]])
    predictions = tmp_path / "pred.csv"
    monkeypatch.setattr(evaluate, "DEFAULT_CACHE", tmp_path / "cache.json")
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--dataset", str(one), "--dataset", str(two), "--predictions", str(predictions)])
    assert evaluate.main() == 0
    with predictions.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert sorted(row["slot_id"] for row in rows) == ["one/L", "one/R", "two/L"]
    assert {row["frame"] for row in rows} == {"one/a.png", "two/a.png"}
    report = capsys.readouterr().out
    assert "3 configured slots" in report
    assert "R-02 | Free count within +-1 slots of the truth | 100.0% (2/2 frames)" in report  # each frame complete for its own layout

    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--dataset", str(one), "--slots", str(one / "slots.json")])
    assert evaluate.main() == 1
    assert "--dataset replaces" in capsys.readouterr().err
