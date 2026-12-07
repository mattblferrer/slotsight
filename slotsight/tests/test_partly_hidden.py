"""Slots marked partly hidden are never shown as free (R-07, decided 2026-12-08).

A tree or pillar permanently in front of a slot can hide a car from both the
classifier and the detector at once, so such a slot shows occupied or unknown only.
"""

import csv
import sys

import cv2
import pytest
from conftest import TWO_SLOTS, blank_frame, history_rows, png_upload

import classifier
import evaluate

HIDDEN_R = [TWO_SLOTS[0], {**TWO_SLOTS[1], "partly_hidden": True}]


def detector(status, confidence, slot_id):
    return {"id": slot_id, "status": status, "confidence": confidence}


def test_a_partly_hidden_slot_is_never_shown_free_by_the_classifier_path():
    both_free = [detector("vacant", 1.0, "L"), detector("vacant", 1.0, "R")]
    results = classifier.combine(both_free, [(0.99, 0.01), (0.99, 0.01)], 0.7, {"R"})
    left, right = results
    assert left["status"] == "vacant"  # unmarked slots are unchanged
    assert right["status"] == "unknown" and right["reason"] == classifier.PARTLY_HIDDEN_REASON
    assert right["confidence"] < 0.7  # every unknown stays below the review threshold

    taken = classifier.combine([detector("occupied", 0.9, "R")], [(0.02, 0.98)], 0.7, {"R"})[0]
    assert taken["status"] == "occupied" and "reason" not in taken  # it can still show taken


def test_a_partly_hidden_slot_is_never_shown_free_without_the_classifier():
    results = classifier.combine([detector("vacant", 0.95, "L"), detector("vacant", 0.95, "R")], None, 0.7, {"R"})
    assert [r["status"] for r in results] == ["vacant", "unknown"]
    assert results[1]["reason"] == classifier.PARTLY_HIDDEN_REASON


def test_the_flag_must_be_true_or_false(client, app):
    response = client.post("/api/config", json={"slots": [{**TWO_SLOTS[0], "partly_hidden": "yes"}]})
    assert response.status_code == 400
    assert "partly_hidden must be true or false" in response.get_json()["error"]


def test_a_blank_frame_leaves_a_marked_slot_unknown_and_uncounted(client, fake_detector, app):
    assert client.post("/api/config", json={"slots": HIDDEN_R}).status_code == 200
    assert app.load_slots()[1]["partly_hidden"] is True  # saved in slots.json

    data = client.post("/api/process", data=png_upload(blank_frame()), content_type="multipart/form-data").get_json()
    by_id = {slot["id"]: slot for slot in data["slots"]}
    assert by_id["L"]["status"] == "vacant" and by_id["L"]["partly_hidden"] is False
    assert by_id["R"]["status"] == "unknown" and by_id["R"]["partly_hidden"] is True
    assert by_id["R"]["reason"] == classifier.PARTLY_HIDDEN_REASON
    assert data["free"] == 1
    assert {row["slot_id"]: row["status"] for row in history_rows(app)} == {"L": "vacant", "R": "unknown"}

    status = client.get("/api/status").get_json()
    assert {slot["id"]: slot["partly_hidden"] for slot in status["slots"]} == {"L": False, "R": True}


def test_demo_data_never_shows_a_marked_slot_free(client, app):
    app.save_slots([{**slot, "partly_hidden": True} for slot in TWO_SLOTS])
    for _ in range(3):
        status = client.get("/api/status").get_json()
        assert status["source"] == "demo"
        assert "vacant" not in {slot["status"] for slot in status["slots"]}


def test_evaluation_reports_readings_held_by_the_rule(app, fake_detector, tmp_path, monkeypatch):
    app.save_slots(HIDDEN_R)
    frames = tmp_path / "frames"
    frames.mkdir()
    cv2.imwrite(str(frames / "a.png"), blank_frame())
    labels = tmp_path / "labels.csv"
    with labels.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(evaluate.LABEL_COLUMNS)
        writer.writerows([["a.png", "L", "vacant", "daytime", "0"], ["a.png", "R", "occupied", "daytime", "1"]])
    fake_detector.boxes = []  # the detector misses the car behind the tree
    predictions = tmp_path / "pred.csv"
    monkeypatch.setattr(evaluate, "DEFAULT_CACHE", tmp_path / "cache.json")
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--labels", str(labels), "--frames-dir", str(frames), "--predictions", str(predictions)])
    evaluate.main()  # no --write: evaluation.md is untouched

    with predictions.open(newline="", encoding="utf-8") as file:
        rows = {row["slot_id"]: row for row in csv.DictReader(file)}
    assert rows["R"]["shown_status"] == "unknown" and rows["R"]["partly_hidden_held"] == "1"
    assert rows["L"]["partly_hidden_held"] == "0"

    labels_read = evaluate.read_labels(labels, ["L", "R"])
    outcomes = evaluate.run_pipeline(labels_read, HIDDEN_R, frames, 0.4, 0.7, None)
    results = evaluate.score(outcomes, ["L", "R"])
    assert results["partly_hidden"] == {"held": 1, "prevented": 1, "cost": 0}
    assert results["low_confidence"]["n"] == 0  # not counted as the review threshold's doing
    assert results["occluded"]["false_free"] == 0
    report = evaluate.render_report(
        results,
        {"labels": "labels.csv", "note": "", "slot_ids": ["L", "R"], "model": "m", "overlap": 0.4, "review": 0.7, "partly_hidden": ["R"]},
    )
    assert "Slots marked partly hidden in the layout (R), never shown free: 1 readings held as unknown, 1 of them truly occupied" in report


@pytest.mark.parametrize("flag", [False, True])
def test_saving_a_layout_keeps_or_clears_the_flag(client, app, flag):
    slots = [TWO_SLOTS[0], {**TWO_SLOTS[1], "partly_hidden": flag}]
    assert client.post("/api/config", json={"slots": slots}).status_code == 200
    assert app.partly_hidden_ids(app.load_slots()) == ({"R"} if flag else set())
