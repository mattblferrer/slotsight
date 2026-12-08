"""Per-slot occupancy classifier: a tiny CNN that looks at each slot's own image.

Decided 2026-11-17 (docs/PLAN.md): the classifier is the primary decision and the
vehicle detector a safety vote: a slot reads "vacant" only if both agree.

Why: on PKLot (public data, proxy evidence) a COCO vehicle detector plus polygon
overlap reached about 50 % per-slot accuracy, missing densely parked and distant
cars. This classifier, trained on two PKLot views and tested on an unseen third,
reached 97-99 %, at about 0.16 ms per slot on 4 CPU threads. This is the
patch-classification approach of the PKLot/CNRPark literature (mAlexNet,
MobileNetV3 variants).

- Each slot's 4-corner polygon is warped to an upright 48x48 colour patch (a slot
  with more corners uses its minimum-area rectangle).
- The network (about 61k parameters) outputs P(vacant), P(occupied).
- Weights: models/slot_classifier.pt (fine-tuned on this lot by
  eval/train_classifier.py) if present, otherwise the committed base weights
  models/slot_classifier_base.pt (trained on a PKLot subset; CC BY 4.0, see
  models/README.md). Neither present, or torch missing: the app falls back to
  detector-only classification.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

log = logging.getLogger("slotsight.classifier")

PATCH = 48
BASE_WEIGHTS = "slot_classifier_base.pt"
LOCAL_WEIGHTS = "slot_classifier.pt"


def canonical_quad(quad: np.ndarray) -> np.ndarray:
    """Four corners in a fixed order whatever order they were entered in: clockwise
    on screen, starting from the corner nearest the top-left. Anything that isn't a
    convex quadrilateral uses its minimum-area rectangle."""
    hull = cv2.convexHull(quad.astype(np.float32)).reshape(-1, 2)
    if len(hull) != 4:
        hull = cv2.boxPoints(cv2.minAreaRect(quad.astype(np.float32))).astype(np.float32)
    centre = hull.mean(axis=0)
    ordered = hull[np.argsort(np.arctan2(hull[:, 1] - centre[1], hull[:, 0] - centre[0]))]  # clockwise (y points down)
    start = int(np.argmin(ordered.sum(axis=1)))
    return np.roll(ordered, -start, axis=0).astype(np.float32)


def warp_slot(frame: np.ndarray, points: list[list[float]], margin: float = 0.0) -> np.ndarray:
    """The slot's image, straightened to an upright PATCH x PATCH colour patch.

    `margin` widens the slot about its centre by that share on every side, so the patch
    also shows the bay's surroundings (0.15: 15 %). It belongs to the weights: they are
    trained and used with the same margin (weights_margin)."""
    height, width = frame.shape[:2]
    quad = canonical_quad(np.array(points, dtype=np.float32) * np.float32([width / 100, height / 100]))
    if margin:
        centre = quad.mean(axis=0)
        quad = (centre + (quad - centre) * (1 + margin)).astype(np.float32)
    target = np.float32([[0, 0], [PATCH - 1, 0], [PATCH - 1, PATCH - 1], [0, PATCH - 1]])
    # A bay drawn to the frame edge (x or y = 100) samples just past the last pixel;
    # repeating the edge keeps a black strip out of the patch (+0.9 points R-01 on the
    # CNR-EXT reference lot with unchanged weights, 2026-12-08).
    return cv2.warpPerspective(frame, cv2.getPerspectiveTransform(quad, target), (PATCH, PATCH), borderMode=cv2.BORDER_REPLICATE)


def build_network():
    from torch import nn

    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 2),
    )


def patches_tensor(patches: np.ndarray):
    """uint8 BGR patches (n, PATCH, PATCH, 3) -> float tensor (n, 3, PATCH, PATCH) in 0-1."""
    import torch

    return torch.from_numpy(np.ascontiguousarray(patches, dtype=np.float32) / 255.0).permute(0, 3, 1, 2).contiguous()


def weights_info(path: Path) -> dict[str, Any]:
    """Metadata saved beside the weights (what it was trained on), if any."""
    try:
        return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def weights_margin(info: dict[str, Any]) -> float:
    """The context margin weights were trained with ("margin" in their metadata; 0 for
    weights saved before it existed, such as the PKLot base). Raises ValueError if invalid."""
    margin = info.get("margin", 0.0)
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not 0.0 <= margin <= 1.0:
        raise ValueError(f"invalid margin {margin!r} in the weights metadata")
    return float(margin)


class SlotClassifier:
    """Loads the weights once and classifies every slot of a frame. Thread-safe."""

    def __init__(self, models_dir: Path, weights: Path | None = None) -> None:
        """`weights` pins one file (evaluate.py --classifier-weights): no fallback to the
        fine-tuned or base weights in `models_dir`, so a run never measures other weights."""
        self.models_dir = models_dir
        self.pinned = weights
        self._lock = threading.Lock()
        self._net = None
        self._margin = 0.0  # the loaded weights' context margin (weights_margin)
        self._loaded: tuple[Path, int] | None = None  # (path, mtime_ns) of the loaded weights
        self._error: str | None = None
        self._failed: dict[Path, tuple[int, str]] = {}  # weights that failed to load: (mtime_ns, error)

    def _candidates(self) -> list[Path]:
        if self.pinned is not None:
            return [self.pinned] if self.pinned.is_file() else []
        return [self.models_dir / name for name in (LOCAL_WEIGHTS, BASE_WEIGHTS) if (self.models_dir / name).is_file()]

    def weights_path(self) -> Path | None:
        """The weights in use: fine-tuned if they load, otherwise the base weights."""
        for path in self._candidates():
            failed = self._failed.get(path)
            if failed is None or failed[0] != path.stat().st_mtime_ns:
                return path
        return None

    def status(self) -> dict[str, Any]:
        path = self.weights_path()
        problems = "; ".join(error for _, error in self._failed.values())
        if path is None:
            if problems:
                return {"state": "error", "weights": None, "message": problems}
            return {"state": "missing", "weights": None, "message": "No slot classifier weights; using the detector alone."}
        info = weights_info(path)
        if self.pinned is not None:
            kind = "base (PKLot)" if path.name == BASE_WEIGHTS else f"chosen file {path.name}"
        else:
            kind = "fine-tuned on this lot" if path.name == LOCAL_WEIGHTS else "base (PKLot)"
        state = "error" if self._error else "ready"
        message = self._error or f"Slot classifier: {kind}" + (f" ({problems})" if problems else "")
        return {"state": state, "weights": path.name, "kind": kind, "trained": info, "message": message}

    def _network(self):
        # Fine-tuned weights that fail to load fall back to the base weights.
        while (path := self.weights_path()) is not None:
            key = (path, path.stat().st_mtime_ns)
            if self._loaded == key and self._net is not None:
                return self._net
            try:
                import torch

                margin = weights_margin(weights_info(path))
                net = build_network()
                net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                self._net, self._margin, self._loaded, self._error = net.eval(), margin, key, None
                self._failed.pop(path, None)
                log.info("Loaded slot classifier %s", path.name)
                return self._net
            except Exception as error:  # reported through status(); try the next weights
                self._failed[path] = (key[1], f"could not load {path.name}: {error}")
                self._net, self._loaded = None, None
                log.error("Could not load %s: %s", path.name, error)
        return None

    def predict(self, frame: np.ndarray, slots: list[dict[str, Any]]) -> list[tuple[float, float]] | None:
        """(P(vacant), P(occupied)) per slot, or None when no classifier can be used."""
        if not slots:
            return []
        with self._lock:
            net = self._network()
            if net is None:
                return None
            import torch

            try:
                patches = np.stack([warp_slot(frame, slot["points"], self._margin) for slot in slots])
                with torch.inference_mode():
                    probabilities = torch.softmax(net(patches_tensor(patches)), dim=1).numpy()
            except Exception as error:  # never crash a frame: fall back to the detector and say so
                self._error = f"Slot classifier failed: {error}"
                log.error(self._error)
                return None
            self._error = None
        return [(float(p_vacant), float(p_occupied)) for p_vacant, p_occupied in probabilities]


# A slot the operator marked partly hidden (a tree, pillar or sign permanently in front of
# it) is never shown as free: a car behind the obstruction can fool both models at once
# (R-07, decided 2026-12-08). It can still show occupied, or unknown.
PARTLY_HIDDEN_REASON = "partly hidden: never shown as free"
# ...and is shown taken only when the classifier is at least this sure; otherwise
# unknown (R-07, decided 2026-12-08: 0.95 cut occluded readings shown wrong on the
# public reference lot from 24 to 2; lowered to 0.90 the same day by cross-validation
# on its tune days, which gave no extra errors there and +0.8 points R-01).
PARTLY_HIDDEN_OCCUPIED_MIN = 0.90
PARTLY_HIDDEN_UNSURE_REASON = "partly hidden: not sure it is taken"
# A classifier at least this sure of "vacant" outvotes a detector that is merely
# unsure about the slot (decided 2026-12-08), never one that sees a vehicle on it
# (+1.1 points R-01 on the night reference, no occupied slot shown free on either).
CLASSIFIER_OVERRULES_UNSURE_DETECTOR = 0.95


def hold_partly_hidden(entry: dict[str, Any], review_threshold: float) -> dict[str, Any]:
    """A "vacant" reading of a partly hidden slot becomes unknown, with its confidence
    kept below the review threshold like every other unknown."""
    if entry["status"] != "vacant":
        return entry
    confidence = min(entry["confidence"], max(0.0, round(review_threshold - 0.01, 2)))
    return {**entry, "status": "unknown", "reason": PARTLY_HIDDEN_REASON, "confidence": confidence}


def combine(
    detector_results: list[dict[str, Any]],
    probabilities: list[tuple[float, float]] | None,
    review_threshold: float,
    partly_hidden: set[str] | frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """The classifier decides; the detector is a safety vote for "vacant".

    detector_results: classify_frame output (raw statuses and confidences).
    Returns results with status after the review threshold:
    - classifier unsure (top probability below review_threshold) -> unknown
    - classifier says occupied                                   -> occupied
    - classifier says vacant, detector confidently vacant too    -> vacant
    - classifier very sure of vacant (CLASSIFIER_OVERRULES_UNSURE_DETECTOR),
      detector leans vacant but below the threshold             -> vacant
    - classifier says vacant, detector sees a vehicle or is unsure -> unknown
    Without probabilities (no classifier), the detector's own results are used.
    Slots in `partly_hidden` are never shown vacant (hold_partly_hidden), on either path,
    and with the classifier they show occupied only from PARTLY_HIDDEN_OCCUPIED_MIN.
    """
    if probabilities is None:
        results = [{**result, "status": result["status"] if result["confidence"] >= review_threshold else "unknown", "method": "detector"} for result in detector_results]
        return [hold_partly_hidden(result, review_threshold) if result["id"] in partly_hidden else result for result in results]
    combined = []
    for result, (p_vacant, p_occupied) in zip(detector_results, probabilities):
        # How sure the detector is that the slot is empty.
        detector_vacant_confidence = result["confidence"] if result["status"] == "vacant" else 1.0 - result["confidence"]
        classifier_confidence = max(p_vacant, p_occupied)
        # `confidence` always describes the status shown: "vacant" needs both models,
        # so it is the weaker of the two, and any "unknown" stays below the threshold.
        if classifier_confidence < review_threshold:
            status, reason, confidence = "unknown", "classifier unsure", classifier_confidence
        elif p_occupied >= p_vacant:
            status, reason, confidence = "occupied", None, p_occupied
        elif detector_vacant_confidence >= review_threshold:
            status, reason, confidence = "vacant", None, min(p_vacant, detector_vacant_confidence)
        elif result["status"] == "vacant" and p_vacant >= max(CLASSIFIER_OVERRULES_UNSURE_DETECTOR, review_threshold):
            # The detector leans vacant too, only below the threshold.
            status, reason, confidence = "vacant", None, p_vacant
        else:
            status, reason, confidence = "unknown", "detector sees a vehicle", min(p_vacant, detector_vacant_confidence)
        entry = {
            "id": result["id"],
            "status": status,
            "confidence": round(confidence, 2),
            "method": "classifier",
            "p_occupied": round(p_occupied, 3),
            "detector_status": result["status"],
        }
        if reason:
            entry["reason"] = reason
        if result["id"] in partly_hidden:
            entry = hold_partly_hidden(entry, review_threshold)
            if entry["status"] == "occupied" and p_occupied < PARTLY_HIDDEN_OCCUPIED_MIN:
                entry.update(status="unknown", reason=PARTLY_HIDDEN_UNSURE_REASON, confidence=min(entry["confidence"], max(0.0, round(review_threshold - 0.01, 2))))
        combined.append(entry)
    return combined
