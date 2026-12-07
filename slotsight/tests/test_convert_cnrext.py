"""The CNR-EXT converter (eval/convert_cnrext.py) for the public reference lot (decision 2026-12-08)."""

import csv
import json
from datetime import datetime

import cv2
import pytest
from conftest import blank_frame

import convert_cnrext as cnr
import evaluate

LABEL_HEADER = ["camera", "datetime", "day", "hour", "image_url", "minute", "month", "occupancy", "slot_id", "weather", "year", "occupant_changed"]


def make_source(root, frames):
    """A tiny CNR-EXT folder for camera 3 with two slots. `frames` maps
    (day, "HH.MM", weather) to {slot_id: occupancy}."""
    root.mkdir()
    with (root / "camera3.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["SlotId", "X", "Y", "W", "H"])
        writer.writerow(["101", 259, 194, 518, 389])  # 10-30 % across, 10-30 % down
        writer.writerow(["102", 2400, 1800, 300, 300])  # runs off the frame: clipped to 100
    with (root / "CNRPark+EXT.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(LABEL_HEADER)
        writer.writerow(["A", "20150703_0805", 3, 8, "CNRPark/A/free/x.jpg", 5, 7, 0, 1, "S", 2015, ""])  # other subset
        for (day, clock, weather), slots in frames.items():
            folder = root / cnr.FRAMES_FOLDER / cnr.WEATHER_FOLDERS[weather] / day / "camera3"
            folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder / f"{day}_{clock.replace('.', '')}.jpg"), blank_frame())
            for slot_id, occupancy in slots.items():
                writer.writerow(["03", f"{day}_{clock}", 1, 1, "x.jpg", 0, 1, occupancy, slot_id, weather, 2016, ""])
    return root


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_sun_elevation_matches_known_times_in_pisa():
    def elevation(stamp):
        return cnr.sun_elevation(cnr.italian_time_to_utc(datetime.strptime(stamp, "%Y-%m-%d %H:%M")), *cnr.LOT_POSITION)

    # Sunset in Pisa on 12 January 2016 is about 16:57 CET; winter noon is about 24-25 degrees up.
    assert elevation("2016-01-12 16:45") > 0 > elevation("2016-01-12 17:10")
    assert 23 < elevation("2016-01-12 12:20") < 26
    # Midsummer noon (CEST) is about 69.7 degrees: checks the summer-time switch.
    assert 68.5 < elevation("2016-06-21 13:20") < 70.5
    assert cnr.italian_time_to_utc(datetime(2016, 1, 12, 12)).hour == 11
    assert cnr.italian_time_to_utc(datetime(2016, 6, 21, 12)).hour == 10


def test_rain_wins_over_evening():
    assert cnr.condition_for("R", -10) == "rain"
    assert cnr.condition_for("S", -1) == "evening"
    assert cnr.condition_for("O", 5) == "daytime"
    assert cnr.condition_for("O", 5, evening_below=6) == "evening"


def test_converts_one_camera_into_a_dataset_the_harness_reads(tmp_path):
    source = make_source(
        tmp_path / "src",
        {
            ("2016-01-12", "12.00", "S"): {"101": 1, "102": 0},
            ("2016-01-12", "17.30", "S"): {"101": 0, "102": 0},  # after sunset
            ("2016-01-14", "12.00", "R"): {"101": 1},  # one slot unlabeled
            ("2015-12-03", "11.00", "O"): {"101": 0, "102": 1, "999": 1},  # 999 isn't a slot
        },
    )
    out = tmp_path / "out"
    summary = cnr.convert(source, out, 3, tune_days=["2015-12-03"])

    slots = json.loads((out / "slots.json").read_text(encoding="utf-8"))
    assert slots[0] == {"id": "101", "points": [[9.992, 9.979], [29.977, 9.979], [29.977, 29.99], [9.992, 29.99]]}
    assert max(x for x, _ in slots[1]["points"]) == 100.0

    rows = read_rows(out / "labels.csv")
    by_frame = {(row["frame"], row["slot_id"]): row for row in rows}
    assert by_frame[("test/2016-01-12-sunny/2016-01-12_1200.jpg", "101")]["true_status"] == "occupied"
    assert by_frame[("test/2016-01-12-sunny/2016-01-12_1730.jpg", "101")]["condition"] == "evening"
    assert by_frame[("test/2016-01-14-rainy/2016-01-14_1200.jpg", "101")]["condition"] == "rain"
    assert by_frame[("tune/2015-12-03-overcast/2015-12-03_1100.jpg", "102")]["true_status"] == "occupied"
    assert all(row["occluded"] == "" for row in rows)
    assert not any(row["slot_id"] == "999" for row in rows)
    assert all((out / "frames" / row["frame"]).is_file() for row in rows)

    # The harness accepts the labels as written.
    assert len(evaluate.read_labels(out / "labels.csv", [slot["id"] for slot in slots])) == len(rows) == 7

    assert summary["labels_for_unknown_slots"] == 1
    assert summary["counts"]["test"]["rain"] == {"frames": 1, "labels": 1, "full_frames": 0}
    written = json.loads((out / "dataset.json").read_text(encoding="utf-8"))
    assert written["licence"].startswith("Open Data Commons Open Database License")
    assert str(tmp_path) not in (out / "dataset.json").read_text(encoding="utf-8")  # no local paths


def test_a_capture_day_is_never_split_and_each_weather_gets_one_tune_day(tmp_path):
    frames = {}
    for day, weather in [("2016-01-12", "S"), ("2016-01-13", "S"), ("2016-01-14", "R"), ("2016-01-15", "O")]:
        for clock in ("10.00", "11.00", "12.00"):
            frames[(day, clock, weather)] = {"101": 1, "102": 0}
    out = tmp_path / "out"
    summary = cnr.convert(make_source(tmp_path / "src", frames), out, 3, seed=1)

    assert len(summary["tune_days"]) == 3  # one per weather
    sets_per_day = {}
    for row in read_rows(out / "labels.csv"):
        split, session, _ = row["frame"].split("/")
        sets_per_day.setdefault(session[:10], set()).add(split)
    assert all(len(sets) == 1 for sets in sets_per_day.values())
    assert {day for day, sets in sets_per_day.items() if sets == {"tune"}} == set(summary["tune_days"])


def test_refuses_to_overwrite_and_reports_bad_input(tmp_path):
    source = make_source(tmp_path / "src", {("2016-01-12", "12.00", "S"): {"101": 1, "102": 0}})
    out = tmp_path / "out"
    cnr.convert(source, out, 3)
    with pytest.raises(cnr.ConversionError, match="already holds"):
        cnr.convert(source, out, 3)
    with pytest.raises(cnr.ConversionError, match="camera must be"):
        cnr.convert(source, tmp_path / "other", 10)
    with pytest.raises(cnr.ConversionError, match="not in this camera"):
        cnr.convert(source, tmp_path / "other", 3, tune_days=["2020-01-01"])


def test_occluded_slots_are_marked_in_every_frame(tmp_path):
    source = make_source(tmp_path / "src", {("2016-01-12", "12.00", "S"): {"101": 1, "102": 0}, ("2016-01-13", "12.00", "S"): {"101": 0, "102": 0}})
    out = tmp_path / "out"
    summary = cnr.convert(source, out, 3, occluded_slots=["102"])
    rows = read_rows(out / "labels.csv")
    assert {row["occluded"] for row in rows if row["slot_id"] == "102"} == {"1"}
    assert {row["occluded"] for row in rows if row["slot_id"] == "101"} == {""}
    assert "102" in summary["occluded"]
    with pytest.raises(cnr.ConversionError, match="occluded-slot not in camera"):
        cnr.convert(source, tmp_path / "other", 3, occluded_slots=["999"])
