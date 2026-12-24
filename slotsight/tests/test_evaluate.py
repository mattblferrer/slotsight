"""The accuracy harness (eval/evaluate.py): label checks, scoring rules, reports, caching."""

import csv
import json
import sys

import cv2
import pytest
from conftest import TWO_SLOTS, blank_frame

import evaluate

L, O = evaluate.Label, evaluate.Outcome


def write_labels(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(evaluate.LABEL_COLUMNS)
        writer.writerows(rows)
    return path


# --- Label validation -----------------------------------------------------------


def test_bad_labels_are_reported_with_line_numbers(tmp_path):
    path = write_labels(
        tmp_path / "labels.csv",
        [
            ["a.png", "L", "busy", "daytime", "0"],
            ["a.png", "X", "vacant", "night", "2"],
            ["a.png", "L", "vacant", "evening", ""],
        ],
    )
    with pytest.raises(evaluate.LabelError) as error:
        evaluate.read_labels(path, ["L", "R"])
    message = str(error.value)
    for expected in ["line 2", "line 3", "line 4", "labeled twice", "both 'daytime' and 'evening'", "not in the slot config"]:
        assert expected in message


def test_empty_labels_file_is_reported(tmp_path):
    with pytest.raises(evaluate.LabelError, match="no labeled rows"):
        evaluate.read_labels(write_labels(tmp_path / "labels.csv", []), ["L"])


def test_missing_columns_are_reported(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("frame,slot_id\n", encoding="utf-8")
    with pytest.raises(evaluate.LabelError, match="missing columns"):
        evaluate.read_labels(path, ["L"])


def test_the_tracked_labels_template_has_the_right_header():
    with evaluate.DEFAULT_LABELS.open(newline="", encoding="utf-8") as file:
        assert next(csv.reader(file)) == evaluate.LABEL_COLUMNS


# --- Scoring rules (decided 2026-11-17) ---------------------------------------------

OUTCOMES = [
    O(L("f1", "L", "occupied", "daytime", False), "occupied", "occupied", 0.9),
    O(L("f1", "R", "vacant", "daytime", False), "vacant", "vacant", 0.95),
    O(L("f2", "L", "occupied", "daytime", True), "occupied", "occupied", 0.8),
    O(L("f2", "R", "vacant", "daytime", False), "unknown", "vacant", 0.5),
    O(L("f3", "L", "occupied", "evening", True), "vacant", "vacant", 0.9),
    O(L("f3", "R", "vacant", "evening", False), "vacant", "vacant", 0.99),
    O(L("f4", "L", "occupied", "rain", True), "unknown", "vacant", 0.4),
]


def test_unknown_counts_as_wrong_and_coverage_is_reported():
    overall = evaluate.score(OUTCOMES, ["L", "R"])["overall"]
    assert overall["accuracy"] == pytest.approx(4 / 7)
    assert overall["coverage"] == pytest.approx(5 / 7)
    assert overall["committed_accuracy"] == pytest.approx(4 / 5)
    assert overall["false_free"] == 1


def test_free_count_uses_only_fully_labeled_frames():
    free = evaluate.score(OUTCOMES, ["L", "R"])["free_count"]
    assert (free["frames"], free["skipped_frames"], free["exact_matches"], free["matches"], free["over_reported"]) == (3, 1, 1, 3, 1)  # 2 slots: +-1


def test_free_count_allows_five_percent_of_the_counted_slots_rounded_up():
    assert [evaluate.count_tolerance(n) for n in (1, 18, 20, 21, 40, 60)] == [1, 1, 1, 2, 2, 3]
    ids = [f"S{i}" for i in range(21)]

    def frame(name, shown_free, true_free):
        return [O(L(name, slot_id, "vacant" if i < true_free else "occupied", "daytime", False), "vacant" if i < shown_free else "occupied", "occupied", 0.9) for i, slot_id in enumerate(ids)]

    free = evaluate.score(frame("a", 5, 8) + frame("b", 5, 3) + frame("c", 5, 5), ids)["free_count"]
    assert (free["matches"], free["exact_matches"], free["tolerances"]) == (2, 1, [2])  # 21 slots: +-2


def test_partly_hidden_slots_are_left_out_of_the_free_count():
    rows = [
        O(L("f", "L", "vacant", "daytime", False), "vacant", "vacant", 0.9),
        O(L("f", "R", "vacant", "daytime", False), "unknown", "vacant", 0.5, held=True),  # behind a tree, never free
    ]
    assert evaluate.score(rows, ["L", "R"])["free_count"]["exact_matches"] == 0
    free = evaluate.score(rows, ["L", "R"], partly_hidden={"R"})["free_count"]
    assert (free["frames"], free["exact_matches"]) == (1, 1)
    # A frame needs every counted slot labeled, not the partly hidden one.
    assert evaluate.score(rows[:1], ["L", "R"], partly_hidden={"R"})["free_count"]["frames"] == 1


def test_condition_ratios_and_r05_verdicts():
    results = evaluate.score(OUTCOMES, ["L", "R"])
    assert results["condition_ratios"]["evening"]["ratio"] == pytest.approx(0.5 / 0.75)
    assert results["r05"] == "FAIL"
    assert evaluate.score(OUTCOMES[:2], ["L", "R"])["r05"] == "NO DATA"
    day_and_evening = OUTCOMES[:2] + [O(L("f9", "L", "occupied", "evening", False), "occupied", "occupied", 0.9)]
    assert evaluate.score(day_and_evening, ["L", "R"])["r05"] == "INCOMPLETE"


def occluded_rows(correct, false_free=0, wrong_taken=0, slot_id="L"):
    kinds = [("occupied", "occupied")] * correct + [("occupied", "vacant")] * false_free + [("vacant", "occupied")] * wrong_taken
    return [O(L(f"o{i}", slot_id, true, "daytime", True), shown, shown, 0.9) for i, (true, shown) in enumerate(kinds)]


def test_r07_fails_on_any_occluded_slot_shown_free_while_occupied():
    results = evaluate.score(OUTCOMES, ["L", "R"])
    counts = {"n": 3, "false_free": 1, "wrong_taken": 0}
    assert results["occluded"] == {**counts, "correct": 1, "unknown": 1, "unmarked": counts, "verdict": "FAIL"}
    safe = [o for o in OUTCOMES if o.label.frame != "f3"]
    assert evaluate.score(safe, ["L", "R"])["r07"] == "PASS"
    assert evaluate.score(occluded_rows(999, false_free=1), ["L"])["r07"] == "FAIL"
    assert evaluate.score(OUTCOMES[:2], ["L", "R"])["r07"] == "NO DATA"


def test_r07_allows_five_percent_of_occluded_readings_shown_taken_while_free():
    assert evaluate.score(occluded_rows(95, wrong_taken=5), ["L"])["r07"] == "PASS"
    assert evaluate.score(occluded_rows(94, wrong_taken=6), ["L"])["r07"] == "FAIL"
    assert evaluate.score(occluded_rows(18, wrong_taken=1), ["L"])["r07"] == "FAIL"  # 1 of 19 is over 5 %


def test_r07_counts_occluded_readings_on_unmarked_slots_separately():
    rows = occluded_rows(3, wrong_taken=1) + occluded_rows(2, slot_id="R")
    results = evaluate.score(rows, ["L", "R"], partly_hidden={"L"})
    assert results["occluded"]["n"] == 6
    assert results["occluded"]["unmarked"] == {"n": 2, "false_free": 0, "wrong_taken": 0}
    report = evaluate.render_report(results, {"labels": "labels.csv", "note": "", "slot_ids": ["L", "R"], "model": "m", "overlap": 0.4, "review": 0.6})
    assert "| R-07 | Occluded, shown taken while free | 1 of 6 (16.7%) | <= 5% | |" in report
    assert "| R-07 | Overall | | | **FAIL** (small sample: 6 rows) |" in report
    assert "(marked ones are never shown free): 2 readings, 0 shown free while occupied" in report


def test_review_threshold_effect_is_reported():
    assert evaluate.score(OUTCOMES, ["L", "R"])["low_confidence"] == {"n": 2, "raw_wrong": 1, "raw_false_free": 1}


def test_report_renders_the_verdict_table():
    report = evaluate.render_report(
        evaluate.score(OUTCOMES, ["L", "R"]),
        {"labels": "labels.csv", "note": "", "slot_ids": ["L", "R"], "model": "m", "overlap": 0.4, "review": 0.7},
    )
    assert "| R-01 | Per-slot accuracy | 57.1% (4/7) | >= 90% | **FAIL** (small sample: 7 rows) |" in report


def test_runs_are_added_to_the_accuracy_section_before_r04(tmp_path):
    doc = tmp_path / "evaluation.md"
    doc.write_text("# SlotSight Evaluation\n\n## R-04: Update interval\n\n### R-04 timing run\n", encoding="utf-8")
    evaluate.append_to_evaluation("\n### Accuracy run: A\n", doc)
    evaluate.append_to_evaluation("\n### Accuracy run: B\n", doc)
    text = doc.read_text(encoding="utf-8")
    assert text.index(evaluate.ACCURACY_SECTION) < text.index("run: A") < text.index("run: B") < text.index("## R-04")


# --- End to end with a fake detector ---------------------------------------------------


def test_end_to_end_run_scores_writes_predictions_and_caches(app, fake_detector, tmp_path, monkeypatch):
    app.save_slots(TWO_SLOTS)
    frames = tmp_path / "frames"
    frames.mkdir()
    cv2.imwrite(str(frames / "car.png"), blank_frame())
    cv2.imwrite(str(frames / "empty.png"), blank_frame(90))
    labels = write_labels(
        tmp_path / "labels.csv",
        [
            ["car.png", "L", "occupied", "daytime", "0"],
            ["car.png", "R", "vacant", "daytime", "0"],
            ["empty.png", "L", "vacant", "evening", "0"],
            ["empty.png", "R", "vacant", "evening", "1"],
        ],
    )
    boxes = {128: [(20, 20, 300, 460, 0.9)], 90: []}
    fake_detector.detect = lambda frame, **kwargs: boxes[int(frame[0, 0, 0])]
    cache, predictions = tmp_path / "cache.json", tmp_path / "pred.csv"
    monkeypatch.setattr(evaluate, "DEFAULT_CACHE", cache)
    args = ["evaluate.py", "--labels", str(labels), "--frames-dir", str(frames), "--predictions", str(predictions)]
    monkeypatch.setattr(sys, "argv", args)
    assert evaluate.main() == 0
    with predictions.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 4 and all(row["correct"] == "1" for row in rows)
    assert len(json.loads(cache.read_text(encoding="utf-8"))) == 2

    # A second run with another threshold reuses cached detections: no inference at all.
    fake_detector.detect = lambda frame, **kwargs: pytest.fail("detector called despite the cache")
    monkeypatch.setattr(sys, "argv", args + ["--review-threshold", "0.95"])
    assert evaluate.main() == 2  # R-01 now fails: the 0.9 detection shows as unknown


def test_a_missing_slots_file_is_refused_not_created(app, fake_detector, tmp_path, monkeypatch, capsys):
    labels = write_labels(tmp_path / "labels.csv", [["a.png", "A01", "vacant", "daytime", "0"]])
    typo = tmp_path / "slot.json"
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--labels", str(labels), "--frames-dir", str(tmp_path), "--slots", str(typo)])
    assert evaluate.main() == 1
    assert "not found" in capsys.readouterr().err
    assert not typo.exists()  # not silently filled with the sample layout


def test_missing_frames_are_reported(app, fake_detector, tmp_path, monkeypatch, capsys):
    app.save_slots(TWO_SLOTS)
    labels = write_labels(tmp_path / "labels.csv", [["gone.png", "L", "vacant", "daytime", "0"]])
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--labels", str(labels), "--frames-dir", str(tmp_path)])
    assert evaluate.main() == 1
    assert "not found" in capsys.readouterr().err


# --- Chosen classifier weights (--classifier-weights, decision 2026-12-08) -----------------


def test_chosen_classifier_weights_are_scored_or_the_run_fails(app, fake_detector, tmp_path, monkeypatch, capsys):
    import classifier
    import torch

    app.save_slots(TWO_SLOTS)
    frames = tmp_path / "frames"
    frames.mkdir()
    cv2.imwrite(str(frames / "a.png"), blank_frame())
    labels = write_labels(tmp_path / "labels.csv", [["a.png", "L", "vacant", "daytime", "0"], ["a.png", "R", "vacant", "daytime", "0"]])
    fake_detector.detect = lambda frame, **kwargs: []
    monkeypatch.setattr(evaluate, "DEFAULT_CACHE", tmp_path / "cache.json")
    base_args = ["evaluate.py", "--labels", str(labels), "--frames-dir", str(frames), "--predictions", str(tmp_path / "pred.csv")]

    # A missing file is refused before anything runs.
    monkeypatch.setattr(sys, "argv", base_args + ["--classifier-weights", str(tmp_path / "nope.pt")])
    assert evaluate.main() == 1
    assert "is not a file" in capsys.readouterr().err

    # A file that can't be loaded fails the run instead of falling back to other weights.
    (tmp_path / "broken.pt").write_bytes(b"not a model")
    monkeypatch.setattr(sys, "argv", base_args + ["--classifier-weights", str(tmp_path / "broken.pt")])
    assert evaluate.main() == 1
    assert "could not load broken.pt" in capsys.readouterr().err
    assert not (tmp_path / "pred.csv").exists()

    # Good weights are used, and the report names them (file name only).
    torch.manual_seed(1)
    torch.save(classifier.build_network().state_dict(), tmp_path / "camera3.pt")
    monkeypatch.setattr(sys, "argv", base_args + ["--classifier-weights", str(tmp_path / "camera3.pt")])
    assert evaluate.main() in (0, 2)
    assert app.slot_classifier.pinned == tmp_path / "camera3.pt"
    out = capsys.readouterr().out
    assert "slot classifier (camera3.pt)" in out and str(tmp_path) not in out.split("Per-row results")[0]
