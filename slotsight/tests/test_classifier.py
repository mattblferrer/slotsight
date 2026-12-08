"""The per-slot classifier (classifier.py), its combination with the detector, and training."""

import csv
import json
import sys

import cv2
import numpy as np
import pytest
from conftest import TWO_SLOTS, blank_frame, png_upload

import classifier
import train_classifier

BASE = classifier.BASE_WEIGHTS


def detector_result(status, confidence=0.9, slot_id="L"):
    return {"id": slot_id, "status": status, "confidence": confidence}


@pytest.mark.parametrize(
    ("p_occupied", "detector", "expected", "reason"),
    [
        (0.95, ("vacant", 1.0), "occupied", None),  # the classifier sees a car the detector missed
        (0.05, ("vacant", 1.0), "vacant", None),  # both agree it's free
        (0.05, ("occupied", 0.9), "unknown", "detector sees a vehicle"),  # disagree: never free
        (0.1, ("vacant", 0.5), "unknown", "detector sees a vehicle"),  # detector unsure: free only if the classifier is very sure
        (0.02, ("vacant", 0.5), "vacant", None),  # a very sure classifier outvotes an unsure detector...
        (0.02, ("occupied", 0.6), "unknown", "detector sees a vehicle"),  # ...never one that sees a vehicle
        (0.55, ("vacant", 1.0), "unknown", "classifier unsure"),  # below the review threshold
    ],
)
def test_classifier_decides_and_the_detector_votes_for_vacant(p_occupied, detector, expected, reason):
    result = classifier.combine([detector_result(*detector)], [(1 - p_occupied, p_occupied)], 0.7)[0]
    assert result["status"] == expected and result.get("reason") == reason
    assert result["method"] == "classifier"


def test_an_overruled_detector_does_not_lift_the_confidence_above_the_classifier():
    result = classifier.combine([detector_result("vacant", 0.5)], [(0.98, 0.02)], 0.7)[0]
    assert result["status"] == "vacant" and result["confidence"] == 0.98
    # A review threshold above the override level still applies.
    assert classifier.combine([detector_result("vacant", 0.5)], [(0.98, 0.02)], 0.99)[0]["status"] == "unknown"


@pytest.mark.parametrize(
    ("p_occupied", "expected", "reason"),
    [
        (0.99, "occupied", None),
        (0.85, "unknown", classifier.PARTLY_HIDDEN_UNSURE_REASON),  # sure enough elsewhere, not behind a tree
        (0.02, "unknown", classifier.PARTLY_HIDDEN_REASON),  # never free
    ],
)
def test_a_partly_hidden_slot_shows_taken_only_when_the_classifier_is_very_sure(p_occupied, expected, reason):
    result = classifier.combine([detector_result("vacant", 1.0)], [(1 - p_occupied, p_occupied)], 0.7, {"L"})[0]
    assert result["status"] == expected and result.get("reason") == reason
    assert result["status"] != "unknown" or result["confidence"] < 0.7


def test_without_a_classifier_the_detector_decides():
    results = classifier.combine([detector_result("occupied", 0.9), detector_result("vacant", 0.4, "R")], None, 0.7)
    assert [r["status"] for r in results] == ["occupied", "unknown"]
    assert {r["method"] for r in results} == {"detector"}


def test_warp_straightens_a_slot_to_a_square_patch():
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[:, :320] = 200  # slot L is bright, slot R dark
    left = classifier.warp_slot(frame, TWO_SLOTS[0]["points"])
    assert left.shape == (classifier.PATCH, classifier.PATCH, 3) and left.mean() > 150
    assert classifier.warp_slot(frame, TWO_SLOTS[1]["points"]).mean() < 50
    triangle = classifier.warp_slot(frame, [[10, 10], [40, 10], [25, 60]])
    assert triangle.shape == (classifier.PATCH, classifier.PATCH, 3)


def test_a_slot_drawn_to_the_frame_edge_has_no_black_border():
    frame = np.full((480, 640, 3), 200, np.uint8)  # an evenly lit frame
    for points in ([[60, 70], [100, 70], [100, 100], [60, 100]], [[0, 0], [30, 0], [30, 20], [0, 20]]):
        patch = classifier.warp_slot(frame, points)
        assert patch.min() == 200, points


def test_a_context_margin_widens_the_patch_around_the_slot():
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[120:361, 160:481] = 200  # a bright slot (corners included) on dark ground
    points = [[25, 25], [75, 25], [75, 75], [25, 75]]
    assert classifier.warp_slot(frame, points).min() == 200  # the slot alone
    with_context = classifier.warp_slot(frame, points, 0.15)
    assert with_context.shape == (classifier.PATCH, classifier.PATCH, 3)
    assert with_context[0].max() == 0 and with_context[classifier.PATCH // 2, classifier.PATCH // 2].min() == 200


@pytest.mark.parametrize(("info", "margin"), [({}, 0.0), ({"margin": 0.15}, 0.15), ({"margin": 0}, 0.0)])
def test_the_margin_comes_from_the_weights_metadata(info, margin):
    assert classifier.weights_margin(info) == margin


@pytest.mark.parametrize("bad", [-0.1, 2, "0.15", True, None])
def test_an_invalid_margin_is_refused(bad):
    with pytest.raises(ValueError):
        classifier.weights_margin({"margin": bad})


def test_the_classifier_warps_with_its_weights_margin(tmp_path, monkeypatch):
    save_random_weights(tmp_path)
    (tmp_path / BASE).with_suffix(".json").write_text(json.dumps({"margin": 0.2}), encoding="utf-8")
    seen = []
    real = classifier.warp_slot
    monkeypatch.setattr(classifier, "warp_slot", lambda frame, points, margin=0.0: seen.append(margin) or real(frame, points, margin))
    assert classifier.SlotClassifier(tmp_path).predict(blank_frame(), TWO_SLOTS) is not None
    assert seen == [0.2, 0.2]
    (tmp_path / BASE).with_suffix(".json").write_text(json.dumps({"margin": -1}), encoding="utf-8")
    broken = classifier.SlotClassifier(tmp_path)
    assert broken.predict(blank_frame(), TWO_SLOTS) is None and "invalid margin" in broken.status()["message"]


def test_missing_weights_mean_no_classifier(tmp_path):
    slot_classifier = classifier.SlotClassifier(tmp_path)
    assert slot_classifier.predict(blank_frame(), TWO_SLOTS) is None
    assert slot_classifier.status()["state"] == "missing"


def test_the_committed_base_weights_load_and_predict():
    from pathlib import Path

    models = Path(classifier.__file__).resolve().parent / "models"
    assert (models / BASE).exists(), "the base weights are tracked in git"
    slot_classifier = classifier.SlotClassifier(models)
    probabilities = slot_classifier.predict(blank_frame(), TWO_SLOTS)
    assert len(probabilities) == 2 and all(abs(sum(p) - 1) < 1e-4 for p in probabilities)
    info = json.loads((models / "slot_classifier_base.json").read_text(encoding="utf-8"))
    import re

    assert "PKLot" in info["dataset"]
    # No local paths (drive letters, backslashes or user folders) in the committed metadata.
    assert not re.search(r"[A-Za-z]:[\/]|\|Users", json.dumps(info))


def test_a_corrupt_weights_file_falls_back_with_an_error(tmp_path):
    (tmp_path / BASE).write_bytes(b"not a model")
    slot_classifier = classifier.SlotClassifier(tmp_path)
    assert slot_classifier.predict(blank_frame(), TWO_SLOTS) is None
    assert slot_classifier.status()["state"] == "error"


def save_random_weights(folder):
    import torch

    torch.manual_seed(1)
    torch.save(classifier.build_network().state_dict(), folder / BASE)


def test_the_dashboard_uses_the_classifier_when_weights_exist(client, fake_detector, two_slots, app, monkeypatch):
    app.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_random_weights(app.MODELS_DIR)
    monkeypatch.setattr(app.slot_classifier, "predict", lambda frame, slots: [(0.05, 0.95), (0.98, 0.02)])
    data = client.post("/api/process", data=png_upload(blank_frame()), content_type="multipart/form-data").get_json()
    assert {s["id"]: s["status"] for s in data["slots"]} == {"L": "occupied", "R": "vacant"}
    assert data["classifier"]["enabled"] and data["classifier"]["state"] == "ready"
    assert all(s["method"] == "classifier" for s in data["slots"])


def test_the_classifier_can_be_switched_off(client, fake_detector, two_slots, app, monkeypatch):
    monkeypatch.setattr(app.slot_classifier, "predict", lambda frame, slots: pytest.fail("classifier used while switched off"))
    payload = {"slots": two_slots, "lot_name": "Lot", "review_threshold": 0.7, "slot_classifier": False}
    assert client.post("/api/config", json=payload).status_code == 200
    data = client.post("/api/process", data=png_upload(blank_frame()), content_type="multipart/form-data").get_json()
    assert all(s["method"] == "detector" for s in data["slots"])
    assert client.post("/api/config", json={**payload, "slot_classifier": "yes"}).status_code == 400


def make_dataset(folder, frames=8):
    """Slot L holds a bright 'car' in half the frames; R is always empty asphalt."""
    (folder / "frames").mkdir(parents=True)
    (folder / "slots.json").write_text(json.dumps(TWO_SLOTS), encoding="utf-8")
    rows = []
    for index in range(frames):
        image = np.full((480, 640, 3), 90, np.uint8)
        occupied = index % 2 == 0
        if occupied:
            cv2.rectangle(image, (60, 80), (260, 400), (220, 220, 230), -1)
        name = f"{index:03d}.png"
        cv2.imwrite(str(folder / "frames" / name), image)
        rows += [[name, "L", "occupied" if occupied else "vacant", "daytime", "0"], [name, "R", "vacant", "daytime", "0"]]
    with (folder / "labels.csv").open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows([["frame", "slot_id", "true_status", "condition", "occluded"]] + rows)


def test_training_from_a_dataset_writes_weights_and_metadata(tmp_path, monkeypatch):
    make_dataset(tmp_path / "lotA")
    out = tmp_path / "out" / "weights.pt"
    monkeypatch.setattr(sys, "argv", ["train_classifier.py", "--from-scratch", "--dataset", str(tmp_path / "lotA"), "--epochs", "2", "--out", str(out)])
    assert train_classifier.main() == 0
    info = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert info["sources"] == ["lotA"] and info["frames"] + info["validation_frames"] == 8
    assert classifier.SlotClassifier(out.parent).weights_path() is None  # custom name: not picked up by the app
    assert out.exists() and info["margin"] == 0.0


def test_training_records_the_context_margin(tmp_path, monkeypatch):
    make_dataset(tmp_path / "lotA")
    out = tmp_path / "out" / "weights.pt"
    monkeypatch.setattr(sys, "argv", ["train_classifier.py", "--from-scratch", "--dataset", str(tmp_path / "lotA"), "--epochs", "1", "--margin", "0.15", "--out", str(out)])
    assert train_classifier.main() == 0
    assert json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))["margin"] == 0.15


def test_fine_tuning_uses_only_tune_sessions(app, tmp_path, monkeypatch):
    app.save_slots(TWO_SLOTS)
    image = np.full((480, 640, 3), 90, np.uint8)
    for frame in ("tune/s1/000.png", "test/s2/000.png"):
        path = app.EVAL_FRAMES_DIR / frame
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), image)
    app.LABELS_PATH.parent.mkdir(parents=True)
    with app.LABELS_PATH.open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows([
            ["frame", "slot_id", "true_status", "condition", "occluded"],
            ["tune/s1/000.png", "L", "vacant", "daytime", "0"],
            ["test/s2/000.png", "L", "vacant", "daytime", "0"],
        ])
    frames = train_classifier.load_set(app.load_slots(), app.LABELS_PATH, app.EVAL_FRAMES_DIR, ["tune/*"], [])
    assert len(frames) == 1  # the test session is never trained on


# --- Pinned weights for a reference lot (evaluate.py --classifier-weights, decision 2026-12-08) ---


def test_pinned_weights_never_fall_back_to_the_models_folder(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    save_random_weights(models)  # base weights present, but not the pinned file
    missing = classifier.SlotClassifier(models, weights=tmp_path / "ref" / "camera3.pt")
    assert missing.weights_path() is None
    assert missing.predict(blank_frame(), TWO_SLOTS) is None
    assert missing.status()["state"] == "missing"

    (tmp_path / "ref").mkdir()
    (models / BASE).rename(tmp_path / "ref" / "camera3.pt")
    pinned = classifier.SlotClassifier(models, weights=tmp_path / "ref" / "camera3.pt")
    assert len(pinned.predict(blank_frame(), TWO_SLOTS)) == 2
    status = pinned.status()
    assert status["state"] == "ready" and status["weights"] == "camera3.pt" and "chosen file" in status["kind"]


def test_a_dataset_with_a_tune_split_trains_on_tune_frames_only(tmp_path, monkeypatch):
    folder = tmp_path / "ref"
    make_dataset(folder, frames=8)
    rows = list(csv.reader((folder / "labels.csv").open(encoding="utf-8")))
    for row in rows[1:]:  # frames 000-003 become tune, 004-007 test
        split = "tune" if int(row[0][:3]) < 4 else "test"
        target = folder / "frames" / split / "day1" / row[0]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            (folder / "frames" / row[0]).rename(target)
        row[0] = f"{split}/day1/{row[0]}"
    with (folder / "labels.csv").open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows(rows)
    out = tmp_path / "out" / "camera.pt"
    monkeypatch.setattr(sys, "argv", ["train_classifier.py", "--from-scratch", "--dataset", str(folder), "--epochs", "1", "--out", str(out)])
    assert train_classifier.main() == 0
    info = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert info["sources"] == ["ref (tune/*)"]
    assert info["frames"] + info["validation_frames"] == 4  # the 4 test frames were never trained on
