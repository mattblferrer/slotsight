# SlotSight Evaluation

Measured evidence for the requirements in `requirements.md`.

## R-01, R-02, R-05, R-07: Accuracy

Runs of `slotsight/eval/evaluate.py` against hand-labeled frames of the target lot.

No reference set has been labeled yet (2026-11-17), so there is no accuracy evidence. The harness itself was checked on hand-built cases and a two-frame synthetic set, which is not evidence for any requirement.

### PKLot proxy run: 2026-11-17 15:21

Public dataset, not the target lot: proxy evidence only (decided 2026-11-17). PKLot is daylight-only and has no partly-hidden labels, so it says nothing about evening (R-05) or R-07.

- Data: PKLot (CC BY 4.0, UFPR) via https://huggingface.co/datasets/Voxel51/PKLot; seeded subset of 603 frames, 32831 slot labels across 3 views
- Model: YOLO11 small; overlap threshold 0.4; review threshold 0.7 (not tuned)

| Measure | Pooled | PUCPR (100 slots) | UFPR04 (28) | UFPR05 (40) |
| --- | --- | --- | --- | --- |
| Per-slot accuracy (R-01 proxy) | 52.7% | 48.3% | 65.3% | 54.4% |
| Coverage (not unknown) | 80.7% | 89.3% | 68.8% | 68.4% |
| Accuracy where not unknown | 65.4% | 54.2% | 94.9% | 79.6% |
| Free-count exact match (R-02 proxy) | 43.7% (243/556) | 25.4% | 65.4% | 39.8% |
| Free count mean abs. error (slots) | | 40.8 | 1.0 | 5.8 |
| Occupied shown as free | 9167 | 7860 | 192 | 1115 |

| Condition | Labels | Accuracy | Coverage | Ratio to daytime (R-05 proxy) |
| --- | --- | --- | --- | --- |
| cloudy | 11251 | 61.8% | 83.1% | 120.4% |
| daytime | 10358 | 51.4% | 79.9% | 100.0% |
| rain | 11222 | 44.9% | 78.9% | 87.4% |

| True \ shown | occupied | vacant | unknown |
| --- | --- | --- | --- |
| occupied | 1718 | 9167 | 6300 |
| vacant | 6 | 15593 | 47 |

Threshold check (pooled per-slot accuracy / occupied shown as free; untuned defaults in bold):

| overlap \ review | 0.5 | 0.6 | 0.7 |
| --- | --- | --- | --- |
| 0.3 | 56.4% / 9103 | 54.5% / 9103 | 52.5% / 9100 |
| 0.4 | 56.5% / 9173 | 54.7% / 9172 | **52.7% / 9167** |
| 0.5 | 56.5% / 9201 | 54.7% / 9200 | 52.8% / 9195 |

#### Why the PKLot proxy scores are low (diagnosis, 2026-11-17)

- **Missed cars, not false alarms.** Of 17,185 occupied slot labels, 9,167 were shown as free and 6,300 as unknown. Of 15,646 vacant labels, only 53 were wrong. A car the detector misses leaves its slot looking confidently empty.
- **PUCPR (high, wide view of tightly packed rows):** the COCO-trained detectors find only about a quarter of the parked cars, so accuracy stays at 46-47 % for every model.
- **UFPR04/UFPR05 (closer, angled views):** most cars are found, but axis-aligned boxes over rotated slots, with modest confidence, push many occupied slots to unknown (coverage 68-69 %).
- **Inference size helps the closer views.** On a 63-frame sample (21 per view), running yolo11s at 1280 px instead of 640 raised UFPR05 from 48.8 % to 69.3 % and UFPR04 from 63.4 % to 73.4 %, and cut occupied-shown-free from 154 to 42. PUCPR stayed at 46.9 %, though its occupied-shown-free fell from 865 to 537.
- **No installed model does much better** (same sample, default thresholds):

| Model | PUCPR | UFPR04 | UFPR05 | Pooled | Occupied shown free | s/frame |
| --- | --- | --- | --- | --- | --- | --- |
| YOLO11 nano | 46.6 % | 57.8 % | 43.8 % | 47.8 % | 1,098 | 0.03 |
| YOLO11 small (default) | 46.7 % | 63.4 % | 48.8 % | 50.1 % | 1,019 | 0.06 |
| YOLO11 medium | 46.8 % | 62.0 % | 47.0 % | 49.5 % | 1,131 | 0.15 |
| YOLO26 nano | 46.7 % | 52.0 % | 37.8 % | 45.4 % | 1,101 | 0.03 |
| YOLO26 small | 46.7 % | 57.9 % | 42.9 % | 47.7 % | 1,091 | 0.06 |
| RT-DETRv2 R18 | 29.1 % | 30.3 % | 39.4 % | 31.8 % | 968 | 0.31 |
| RF-DETR nano | 46.2 % | 56.9 % | 42.1 % | 47.0 % | 137 | 0.17 |
| RF-DETR small | 46.0 % | 58.1 % | 43.5 % | 47.4 % | 137 | 0.32 |
| YOLOX-S (OpenCV) | 46.5 % | 56.2 % | 42.3 % | 47.2 % | 1,205 | 0.44 |

  RF-DETR shows 7-8x fewer occupied slots as free (it finds more cars but with low confidence, so they become unknown), which is safer for R-07, but it isn't more accurate.
- **What this means.** A general-purpose vehicle detector plus polygon overlap, as it stands, is far from 90 % on views like PKLot's. Published 95 %+ PKLot results use classifiers trained on per-slot image crops. Whether the target lot behaves like this depends on its view: a closer, lower camera with fewer, larger slots is the favourable case. The first labeled session from the target lot should be evaluated before anything else is tuned.

#### "Doesn't look empty" safeguard on the PKLot frames (one-off measurement, 2026-11-17)

The safeguard (`appearance.py`) turns a vacant reading into unknown when the slot looks too different from its learned empty appearance. It was run on the same 603 PKLot frames, in time order per view, with the default model and thresholds:

| Check threshold | Occupied shown as free | Missed cars caught | Truly empty slots turned unknown | Per-slot accuracy |
| --- | --- | --- | --- | --- |
| off | 9,167 | 0 | 0 of 15,646 | 52.7 % |
| **0.8 (default)** | **3,604 (-61 %)** | **5,563** | **628 (4.0 %)** | 50.8 % |
| 0.6 | 1,634 (-82 %) | 7,533 | 2,053 (13.1 %) | 46.5 % |

It improves safety (R-07), not accuracy: caught cars become unknown, which still counts as wrong for R-01. By view at 0.8, occupied shown as free drops from 7,860 to 2,666 (PUCPR), 192 to 104 (UFPR04), and 1,115 to 834 (UFPR05), at a cost of 449, 51 and 128 truly empty slots shown unknown. PKLot frames are hours apart; live sampling every 2 s gives the learned references far fresher lighting. Proxy evidence only.

#### Improving accuracy cheaply: what was tried on PKLot (one-off research, 2026-11-17)

Proxy evidence only (public data, not the target lot). Detector variants were scored on a 63-frame sample (21 per view) with yolo11s and the default thresholds:

| Approach | Pooled accuracy | Occupied shown as free | CPU per frame | Notes |
| --- | --- | --- | --- | --- |
| Detector, full frame, 640 px (before) | 50.1 % | 1,019 | 0.06 s | |
| Car matched to slot by box centre or ground-contact point instead of overlap | 49.7-50.1 % | 1,030-1,062 | 0.06 s | no gain |
| Crop to the slot area, 640 / 960 px | 50.5 % / 55.0 % | 1,152 / 918 | 0.04 / 0.08 s | small gain at 960 |
| Full frame, 1280 px | 56.9 % | 579 | 0.13 s | helps the closer views only |
| Slot area in 2×2 tiles (SAHI-style) | 57.1 % | 836 | 0.16 s | UFPR04 80 %, UFPR05 67 %; PUCPR unchanged |
| **Per-slot classifier (61k-parameter CNN)** | **97-99 %** on an unseen view | **-99 %** | **+0.016 s per 100 slots** | adopted |

The per-slot classifier is the approach of the PKLot/CNRPark literature: mAlexNet (Amato et al., 2017), 90-98 %; MobileNetV3 ([Yuldashev et al., Sensors 2023](https://www.mdpi.com/1424-8220/23/17/7642)), 98 %; and compressed MobileNet variants at 0.75 ms per slot on a Raspberry Pi 5. Cross-lot accuracy is known to vary: one distilled lightweight model reached 80.9 % on unseen datasets ([arXiv 2410.14705](https://arxiv.org/html/2410.14705v1)).

**The pipeline as built, leave-one-view-out.** For each view, the classifier was trained from scratch on the other two views, then the full dashboard pipeline (classifier, detector vote for "vacant", review threshold 0.7, optionally the "doesn't look empty" check) was scored on the unseen view. PUCPR is a different lot from UFPR04/UFPR05.

| Test view | Empty check | Per-slot accuracy | Coverage | Occupied shown as free |
| --- | --- | --- | --- | --- |
| PUCPR (unseen lot) | off | 97.5 % | 98.8 % | 27 of 9,332 |
| PUCPR (unseen lot) | 0.8 | 97.1 % | 98.3 % | 4 |
| UFPR04 | off | 98.2 % | 98.5 % | 1 |
| UFPR04 | 0.8 | 97.5 % | 97.7 % | 0 |
| UFPR05 | off | 97.3 % | 98.2 % | 20 |
| UFPR05 | 0.8 | 96.9 % | 97.7 % | 17 |
| **Pooled** | off | **97.6 %** | | 48 of 17,185 |
| **Pooled** | **0.8 (default)** | **97.1 %** | | **21** |

With the classifier in place, the empty check catches 27 more missed cars at a cost of 158 empty slots shown as unknown. It stays on by default (safety first, R-07); revisit with the target lot's data. With 10 labeled frames from the target view added to training, classifier accuracy rose by a further 0.4-1.2 points. Base weights for the app were then trained on all three views (`models/slot_classifier_base.pt`). PKLot is daylight-only, and its three views are elevated cameras over university lots, so the target lot's evening and rain frames and its own camera angle remain untested.

#### Re-measured after the 2026-11-18 review fixes

Slot patches are now cut with a fixed corner order (clockwise from the top-left) and the classifier is trained with quarter-turn augmentation; the base weights were retrained. Same leave-one-view-out protocol as above:

| Test view | Empty check | Per-slot accuracy | Coverage | Occupied shown as free |
| --- | --- | --- | --- | --- |
| PUCPR (unseen lot) | off / 0.8 | 98.2 % / 97.7 % | 99.0 % / 98.4 % | 26 / 4 |
| UFPR04 | off / 0.8 | 98.6 % / 97.9 % | 99.0 % / 98.3 % | 0 / 0 |
| UFPR05 | off / 0.8 | 96.4 % / 96.0 % | 97.8 % / 97.4 % | 17 / 14 |
| **Pooled** | **off / 0.8 (default)** | **97.8 % / 97.4 %** | | **43 / 18** of 17,185 |

At 0.8 the empty check caught 25 missed cars and turned 151 truly empty slots unknown.

#### R-02 proxy with the slot classifier (2026-11-18)

Same leave-one-view-out protocol; frames where every slot is labeled. Exact match is what R-02 asks for; "within 1" is context. Unknown slots count as not free.

| Test view (slots) | Frames | Exact match, check off / 0.8 | Within 1 slot | Mean abs. error (slots) | Frames showing too many free |
| --- | --- | --- | --- | --- | --- |
| PUCPR (100) | 189 | 47.6 % / 36.0 % | 67.7 % / 61.4 % | 1.66 / 1.99 | 6 / 2 |
| UFPR04 (28) | 191 | 80.1 % / 74.9 % | 93.7 % / 90.6 % | 0.35 / 0.54 | 0 / 0 |
| UFPR05 (40) | 176 | 71.0 % / 67.6 % | 86.4 % / 83.0 % | 1.23 / 1.38 | 10 / 8 |
| **Pooled** | 556 | **66.2 % / 59.4 %** | **82.6 % / 78.2 %** | | 16 / 10 |

With the detector alone the pooled exact match was 43.7 %. R-02 is far stricter than R-01: one wrong or unknown slot anywhere breaks the match, so the exact-match rate is roughly the per-slot accuracy raised to the number of slots. Reaching 90 % exact needs per-slot errors (wrong or unknown) of about 1 % for 10 slots, 0.5 % for 20 and 0.35 % for 30, against about 2.2 % here. The empty check lowers R-02 (more unknowns) while improving R-07 (fewer false "free" readings). Smoothing across frames, which this single-frame scoring leaves out, should help R-02 on live footage.

#### Low light: synthetic dusk and night (2026-11-18, weak evidence)

PKLot has no evening frames, so the unseen view's test patches were darkened: dusk at 45 % brightness with gamma 1.3 and mild noise; night at 20 % with gamma 1.6, more noise and an orange street-lamp tint. Classifier only (no detector vote), leave-one-view-out, review threshold 0.7. Real night footage (headlights, glare, pools of lamp light) is harder to model than this.

| Classifier training | Daylight | Dusk | Night |
| --- | --- | --- | --- |
| Before: brightness jitter only | 98.0 %, 44 occupied shown free | 89.0 %, 1,293 | **48.1 %, 16,501** (confidently wrong: coverage 99 %) |
| **Now: plus low-light augmentation** | **98.3 %, 41** | **94.4 %, 18** | 63.3 %, 238 (doubt shows as unknown: coverage 63 %) |

The earlier classifier called nearly every occupied slot "free" at night, the worst error for R-07. Training on darkened, noisy, tinted patches (half of each batch) costs nothing in daylight, makes dusk much better, and fails safe at night. Night accuracy still needs real night footage (R-05). The base weights were retrained this way. The full pipeline, leave-one-view-out in daylight: **97.8 % per-slot (97.4 % with the empty check), occupied shown as free 29 (13 with the empty check) of 17,185**.

### Accuracy run: 2026-12-08 01:42

- Labels: labels.csv --exclude tune/* - Public reference lot: CNR-EXT camera 3 (CNRPark+EXT, ODbL 1.0), test days only (20 days, 394 frames). Base weights, no fine-tuning: baseline
- 394 frames, 8274 labeled slot readings, 21 configured slots
- Model: YOLO11 small + slot classifier (slot_classifier_base.pt); inference size 640; overlap threshold 0.4; review threshold 0.7
- Scoring: unknown counts as wrong for R-01, R-02 and R-05; R-07 allows correct or unknown on occluded slots

| Requirement | Measure | Result | Target | Verdict |
| --- | --- | --- | --- | --- |
| R-01 | Per-slot accuracy | 70.4% (5822/8274) | >= 90% | **FAIL** |
| R-02 | Free-count match rate | 12.7% (50/394 frames) | >= 90% | **FAIL** |
| R-05 | Evening / daytime accuracy | 124.9% | >= 90% | PASS |
| R-05 | Rain / daytime accuracy | 115.7% | >= 90% | PASS |
| R-05 | Overall | | | **PASS** |
| R-07 | Occluded slots shown wrong (not unknown) | 0 of 0 | 0 | **NO DATA** |

- Coverage (slots not shown as unknown): 75.3%; accuracy on those: 93.4%
- Occupied slots shown as free (the costly error): 365
- Free count: mean absolute error 2.04 slots; over-reported in 174 frames; 0 frames skipped (not every slot labeled)
- Occluded slots: 0 correct, 0 unknown, 0 wrong (0 shown free while occupied)
- "Doesn't look empty" check (threshold 0.8): changed 425 vacant readings to unknown, 94 of them occupied (missed cars caught) and 331 truly vacant. Without it: accuracy 74.4%, occupied shown as free 459
- Shown as unknown by the review threshold: 2042; of those, the raw guess would have been wrong 1241 times (1213 false free)

| Condition | Rows | Accuracy | Coverage | False free |
| --- | --- | --- | --- | --- |
| daytime | 5649 | 66.6% | 72.3% | 294 |
| evening | 567 | 83.2% | 88.4% | 11 |
| rain | 2058 | 77.1% | 80.1% | 60 |

| True \ shown | occupied | vacant | unknown |
| --- | --- | --- | --- |
| occupied | 3159 | 365 | 1492 |
| vacant | 45 | 2663 | 550 |

| Slot | Rows | Accuracy | Unknown | False free |
| --- | --- | --- | --- | --- |
| 604 | 394 | 67.0% | 129 | 0 |
| 605 | 394 | 69.5% | 117 | 0 |
| 606 | 394 | 61.9% | 150 | 0 |
| 187 | 394 | 50.8% | 183 | 0 |
| 188 | 394 | 43.1% | 177 | 47 |
| 189 | 394 | 82.5% | 67 | 0 |
| 190 | 394 | 77.4% | 85 | 0 |
| 191 | 394 | 42.1% | 87 | 141 |
| 192 | 394 | 79.9% | 76 | 2 |
| 193 | 394 | 86.3% | 49 | 0 |
| 221 | 394 | 88.8% | 41 | 0 |
| 222 | 394 | 88.8% | 43 | 0 |
| 223 | 394 | 82.0% | 71 | 0 |
| 224 | 394 | 73.6% | 103 | 0 |
| 225 | 394 | 70.3% | 114 | 0 |
| 262 | 394 | 81.5% | 72 | 0 |
| 263 | 394 | 71.8% | 111 | 0 |
| 297 | 394 | 37.6% | 69 | 174 |
| 298 | 394 | 73.9% | 101 | 1 |
| 299 | 394 | 72.1% | 107 | 0 |
| 300 | 394 | 76.6% | 90 | 0 |

### Accuracy run: 2026-12-08 01:43

- Labels: labels.csv --exclude tune/* - Public reference lot: CNR-EXT camera 3 (CNRPark+EXT, ODbL 1.0), test days only (20 days, 394 frames). Classifier fine-tuned on the 3 tune days; dashboard default thresholds. This is the reference-lot verdict
- 394 frames, 8274 labeled slot readings, 21 configured slots
- Model: YOLO11 small + slot classifier (classifier-camera3.pt); inference size 640; overlap threshold 0.4; review threshold 0.7
- Scoring: unknown counts as wrong for R-01, R-02 and R-05; R-07 allows correct or unknown on occluded slots

| Requirement | Measure | Result | Target | Verdict |
| --- | --- | --- | --- | --- |
| R-01 | Per-slot accuracy | 81.9% (6778/8274) | >= 90% | **FAIL** |
| R-02 | Free-count match rate | 37.1% (146/394 frames) | >= 90% | **FAIL** |
| R-05 | Evening / daytime accuracy | 89.1% | >= 90% | FAIL |
| R-05 | Rain / daytime accuracy | 112.7% | >= 90% | PASS |
| R-05 | Overall | | | **FAIL** |
| R-07 | Occluded slots shown wrong (not unknown) | 0 of 0 | 0 | **NO DATA** |

- Coverage (slots not shown as unknown): 90.7%; accuracy on those: 90.3%
- Occupied slots shown as free (the costly error): 15
- Free count: mean absolute error 3.62 slots; over-reported in 7 frames; 0 frames skipped (not every slot labeled)
- Occluded slots: 0 correct, 0 unknown, 0 wrong (0 shown free while occupied)
- "Doesn't look empty" check (threshold 0.8): changed 134 vacant readings to unknown, 0 of them occupied (missed cars caught) and 134 truly vacant. Without it: accuracy 83.5%, occupied shown as free 15
- Shown as unknown by the review threshold: 766; of those, the raw guess would have been wrong 267 times (22 false free)

| Condition | Rows | Accuracy | Coverage | False free |
| --- | --- | --- | --- | --- |
| daytime | 5649 | 80.0% | 89.5% | 8 |
| evening | 567 | 71.3% | 89.8% | 1 |
| rain | 2058 | 90.1% | 94.4% | 6 |

| True \ shown | occupied | vacant | unknown |
| --- | --- | --- | --- |
| occupied | 4949 | 15 | 52 |
| vacant | 715 | 1829 | 714 |

| Slot | Rows | Accuracy | Unknown | False free |
| --- | --- | --- | --- | --- |
| 604 | 394 | 89.3% | 26 | 0 |
| 605 | 394 | 86.5% | 23 | 0 |
| 606 | 394 | 73.4% | 94 | 0 |
| 187 | 394 | 60.7% | 34 | 0 |
| 188 | 394 | 67.5% | 73 | 0 |
| 189 | 394 | 87.8% | 20 | 0 |
| 190 | 394 | 86.3% | 30 | 0 |
| 191 | 394 | 75.4% | 38 | 4 |
| 192 | 394 | 85.0% | 37 | 0 |
| 193 | 394 | 81.5% | 31 | 0 |
| 221 | 394 | 93.7% | 11 | 0 |
| 222 | 394 | 82.5% | 41 | 0 |
| 223 | 394 | 86.3% | 32 | 0 |
| 224 | 394 | 86.8% | 23 | 0 |
| 225 | 394 | 82.2% | 46 | 0 |
| 262 | 394 | 86.0% | 26 | 0 |
| 263 | 394 | 86.5% | 29 | 0 |
| 297 | 394 | 75.4% | 39 | 11 |
| 298 | 394 | 82.7% | 43 | 0 |
| 299 | 394 | 82.2% | 35 | 0 |
| 300 | 394 | 82.5% | 35 | 0 |

#### Reading the two reference-lot runs (2026-12-08)

The public reference lot is camera 3 of CNR-EXT ([CNRPark+EXT](http://cnrpark.it/), G. Amato et al., *Expert Systems with Applications* 72, 2017; ODbL 1.0), converted with `eval/convert_cnrext.py`: 21 slots, one session per capture day, 3 tune days (one per weather) and 20 test days. The labels are the dataset's own and stay local; only these results are published. The first run above is the base weights; the second is the classifier fine-tuned on the tune days (`train_classifier.py --dataset ... --out`, scored with `evaluate.py --classifier-weights`), with the dashboard's default thresholds. The second run is the reference-lot verdict.

- **Fine-tuning helps a lot:** per-slot accuracy 70.4 % → 81.9 %, free count exactly right 12.7 % → 37.1 % of frames, occupied shown as free 365 → 15 (of 8,274 readings).
- **The remaining errors are mostly on the safe side:** truly vacant slots shown as occupied or unknown. A few slots cause most of them, seen by looking at the frames: slot 187's square box reaches into a van parked beside it, so the detector blocks "free"; trees stand in slots 188 and 191; a wet patch lies in 189; 606's box is mostly grass and road edge. The boxes are the dataset's square crop areas, not bay-shaped outlines like those drawn for a real lot.
- **Thresholds, measured on the tune days and checked on the test days:** a review threshold of 0.5 instead of 0.7 raises test accuracy to 85.5 % (free count 39.3 %, evening ratio 90.6 %) but lets more occupied slots show as free (15 → 22). The dashboard default is unchanged; this is a safety trade-off for the user to decide.
- **Evening** here is twilight (the cameras record about 07:00-18:00): 27 test frames, half after sunset and half before sunrise. **R-07** can't be judged from this set: CNR-EXT doesn't mark partly hidden slots.

### Accuracy run: 2026-12-08 01:54

- Labels: labels.csv --exclude tune/* - Public reference lot: CNR-EXT camera 3, test days only, with bay outlines drawn along the painted lines for the middle row (187-193) and bottom row (604-606) instead of the dataset's square boxes. Classifier fine-tuned on the 3 tune days with these outlines; dashboard default thresholds
- 394 frames, 8274 labeled slot readings, 21 configured slots
- Model: YOLO11 small + slot classifier (classifier-camera3-bays.pt); inference size 640; overlap threshold 0.4; review threshold 0.7
- Scoring: unknown counts as wrong for R-01, R-02 and R-05; R-07 allows correct or unknown on occluded slots

| Requirement | Measure | Result | Target | Verdict |
| --- | --- | --- | --- | --- |
| R-01 | Per-slot accuracy | 84.0% (6954/8274) | >= 90% | **FAIL** |
| R-02 | Free-count match rate | 35.5% (140/394 frames) | >= 90% | **FAIL** |
| R-05 | Evening / daytime accuracy | 92.1% | >= 90% | PASS |
| R-05 | Rain / daytime accuracy | 110.4% | >= 90% | PASS |
| R-05 | Overall | | | **PASS** |
| R-07 | Occluded slots shown wrong (not unknown) | 0 of 0 | 0 | **NO DATA** |

- Coverage (slots not shown as unknown): 92.2%; accuracy on those: 91.2%
- Occupied slots shown as free (the costly error): 27
- Free count: mean absolute error 3.20 slots; over-reported in 17 frames; 0 frames skipped (not every slot labeled)
- Occluded slots: 0 correct, 0 unknown, 0 wrong (0 shown free while occupied)
- "Doesn't look empty" check (threshold 0.8): changed 177 vacant readings to unknown, 0 of them occupied (missed cars caught) and 177 truly vacant. Without it: accuracy 86.2%, occupied shown as free 27
- Shown as unknown by the review threshold: 646; of those, the raw guess would have been wrong 221 times (19 false free)

| Condition | Rows | Accuracy | Coverage | False free |
| --- | --- | --- | --- | --- |
| daytime | 5649 | 82.4% | 90.8% | 17 |
| evening | 567 | 75.8% | 93.8% | 1 |
| rain | 2058 | 90.9% | 95.7% | 9 |

| True \ shown | occupied | vacant | unknown |
| --- | --- | --- | --- |
| occupied | 4949 | 27 | 40 |
| vacant | 647 | 2005 | 606 |

| Slot | Rows | Accuracy | Unknown | False free |
| --- | --- | --- | --- | --- |
| 604 | 394 | 90.1% | 28 | 0 |
| 605 | 394 | 80.7% | 26 | 0 |
| 606 | 394 | 70.8% | 35 | 0 |
| 187 | 394 | 71.8% | 31 | 0 |
| 188 | 394 | 68.0% | 65 | 0 |
| 189 | 394 | 88.1% | 22 | 0 |
| 190 | 394 | 88.8% | 25 | 0 |
| 191 | 394 | 74.9% | 35 | 4 |
| 192 | 394 | 88.3% | 31 | 0 |
| 193 | 394 | 87.3% | 19 | 0 |
| 221 | 394 | 95.2% | 10 | 0 |
| 222 | 394 | 87.3% | 35 | 0 |
| 223 | 394 | 90.9% | 24 | 0 |
| 224 | 394 | 89.3% | 23 | 0 |
| 225 | 394 | 85.5% | 41 | 0 |
| 262 | 394 | 90.1% | 18 | 0 |
| 263 | 394 | 89.3% | 28 | 0 |
| 297 | 394 | 76.6% | 29 | 23 |
| 298 | 394 | 85.3% | 40 | 0 |
| 299 | 394 | 82.7% | 41 | 0 |
| 300 | 394 | 83.8% | 40 | 0 |

#### Bay outlines instead of the dataset's boxes (2026-12-08)

The run above repeats the reference-lot verdict with bay outlines: for the middle row, quadrilaterals between the painted dividers (measured on an empty weekend frame, extended slightly upwards to take in car roofs); for the bottom row, three parallel spaces along the road. The top rows kept the dataset's boxes, which already fit their bays. The labels are unchanged (same slot ids). The classifier was fine-tuned again on the same 3 tune days with these outlines.

| Fine-tuned, default thresholds, test days | Square boxes | Bay outlines |
| --- | --- | --- |
| R-01 per-slot accuracy | 81.9 % | 84.0 % |
| R-02 free count exactly right | 37.1 % | 35.5 % |
| R-05 evening / daytime | 89.1 % | 92.1 % |
| R-05 rain / daytime | 112.7 % | 110.4 % |
| Occupied shown as free (of 8,274) | 15 | 27 |

- Base weights with bay outlines: 71.0 % per slot, 18.5 % free count (70.4 % and 12.7 % with boxes). Review threshold 0.5 with bay outlines: 86.6 %, 38.6 %, 29 occupied shown as free.
- The outlines helped most of the redrawn and top-row slots by a few points. Slot 187 improved most (60.7 % → 71.8 %) now that its outline stays clear of the van beside it. Slots 605 and 606 got worse (86.5 % → 80.7 %, 73.4 % → 70.8 %), and occupied shown as free rose mostly on slot 297 (11 → 23), whose box didn't change, so part of every difference here is the retrained classifier, not the outline. Each layout was trained once (seeded); differences of a point or two are within that variation.
- **The dominant error now is the classifier calling free slots taken** (on every slot, 9 to 80 test readings each). That points to the small tune set (49 training frames from 3 days, two of them weekends with a nearly empty lot) more than to the outlines.

### Accuracy run: 2026-12-08 01:58

- Labels: labels.csv --exclude tune/* - Public reference lot: CNR-EXT camera 3 with bay outlines, 6 tune days (the original one per weather plus the earliest weekday per weather), so 17 test days. Classifier fine-tuned on the 6 tune days; dashboard default thresholds. Experiment, not yet adopted as the verdict
- 336 frames, 7056 labeled slot readings, 21 configured slots
- Model: YOLO11 small + slot classifier (classifier-camera3-6tune.pt); inference size 640; overlap threshold 0.4; review threshold 0.7
- Scoring: unknown counts as wrong for R-01, R-02 and R-05; R-07 allows correct or unknown on occluded slots

| Requirement | Measure | Result | Target | Verdict |
| --- | --- | --- | --- | --- |
| R-01 | Per-slot accuracy | 85.8% (6054/7056) | >= 90% | **FAIL** |
| R-02 | Free-count match rate | 41.1% (138/336 frames) | >= 90% | **FAIL** |
| R-05 | Evening / daytime accuracy | 100.3% | >= 90% | PASS |
| R-05 | Rain / daytime accuracy | 108.5% | >= 90% | PASS |
| R-05 | Overall | | | **PASS** |
| R-07 | Occluded slots shown wrong (not unknown) | 0 of 0 | 0 | **NO DATA** |

- Coverage (slots not shown as unknown): 88.6%; accuracy on those: 96.8%
- Occupied slots shown as free (the costly error): 48
- Free count: mean absolute error 2.25 slots; over-reported in 31 frames; 0 frames skipped (not every slot labeled)
- Occluded slots: 0 correct, 0 unknown, 0 wrong (0 shown free while occupied)
- "Doesn't look empty" check (threshold 0.8): changed 263 vacant readings to unknown, 4 of them occupied (missed cars caught) and 259 truly vacant. Without it: accuracy 89.5%, occupied shown as free 52
- Shown as unknown by the review threshold: 801; of those, the raw guess would have been wrong 241 times (109 false free)

| Condition | Rows | Accuracy | Coverage | False free |
| --- | --- | --- | --- | --- |
| daytime | 4872 | 84.1% | 87.0% | 32 |
| evening | 525 | 84.4% | 90.3% | 2 |
| rain | 1659 | 91.3% | 92.8% | 14 |

| True \ shown | occupied | vacant | unknown |
| --- | --- | --- | --- |
| occupied | 3838 | 48 | 227 |
| vacant | 153 | 2216 | 574 |

| Slot | Rows | Accuracy | Unknown | False free |
| --- | --- | --- | --- | --- |
| 604 | 336 | 95.5% | 14 | 0 |
| 605 | 336 | 86.6% | 26 | 0 |
| 606 | 336 | 72.0% | 66 | 0 |
| 187 | 336 | 81.8% | 45 | 0 |
| 188 | 336 | 75.0% | 72 | 0 |
| 189 | 336 | 93.5% | 18 | 0 |
| 190 | 336 | 94.3% | 10 | 0 |
| 191 | 336 | 70.2% | 82 | 17 |
| 192 | 336 | 96.4% | 10 | 0 |
| 193 | 336 | 91.7% | 24 | 0 |
| 221 | 336 | 97.0% | 9 | 0 |
| 222 | 336 | 89.0% | 35 | 0 |
| 223 | 336 | 92.6% | 22 | 0 |
| 224 | 336 | 88.7% | 32 | 0 |
| 225 | 336 | 85.7% | 43 | 0 |
| 262 | 336 | 91.7% | 24 | 0 |
| 263 | 336 | 87.5% | 42 | 0 |
| 297 | 336 | 61.9% | 89 | 30 |
| 298 | 336 | 85.4% | 44 | 1 |
| 299 | 336 | 83.0% | 44 | 0 |
| 300 | 336 | 82.1% | 50 | 0 |

#### Six tune days instead of three (2026-12-08; adopted as the verdict, see the next run)

The run above adds one tune day per weather (the earliest weekday, chosen by that rule before any test result was seen: 2015-11-12 sunny, 2015-11-16 overcast, 2015-12-22 rainy), giving 115 tune frames instead of 57 and leaving 17 test days. To compare like with like, the three-day weights were also scored on the same 17 test days (not added above):

| Bay outlines, default thresholds, 17 test days | 3 tune days | 6 tune days |
| --- | --- | --- |
| R-01 per-slot accuracy | 82.8 % | 85.8 % |
| R-02 free count exactly right | 33.0 % | 41.1 % |
| R-05 evening / daytime | 94.0 % | 100.3 % |
| R-05 rain / daytime | 111.4 % | 108.5 % |
| Free slots shown as taken | 575 | 153 |
| Occupied shown as free (of 7,056) | 25 | 48 |

- More tune data fixed most of the "free shown as taken" errors, the main error before.
- The cost is on the safety side: occupied shown as free nearly doubled. Almost all of it is two slots with trees in front: 191 (a dark car behind branches, 17) and 297 (a far slot behind a tree and its shadow, 30). Those are partly hidden cases; CNR-EXT doesn't mark them, so R-07's occluded-case check doesn't see them.
- With review threshold 0.5: 89.5 % per slot and 44.9 % free count, but 83 occupied shown as free.

### Accuracy run: 2026-12-08 02:03

- Labels: labels.csv --exclude tune/* - Public reference lot VERDICT: CNR-EXT camera 3, bay outlines, 6 tune days / 17 test days, slots 188, 191 and 297 (trees in front) marked partly hidden in every frame. Classifier fine-tuned on the tune days; dashboard default thresholds
- 336 frames, 7056 labeled slot readings, 21 configured slots
- Model: YOLO11 small + slot classifier (classifier-camera3-6tune.pt); inference size 640; overlap threshold 0.4; review threshold 0.7
- Scoring: unknown counts as wrong for R-01, R-02 and R-05; R-07 allows correct or unknown on occluded slots

| Requirement | Measure | Result | Target | Verdict |
| --- | --- | --- | --- | --- |
| R-01 | Per-slot accuracy | 85.8% (6054/7056) | >= 90% | **FAIL** |
| R-02 | Free-count match rate | 41.1% (138/336 frames) | >= 90% | **FAIL** |
| R-05 | Evening / daytime accuracy | 100.3% | >= 90% | PASS |
| R-05 | Rain / daytime accuracy | 108.5% | >= 90% | PASS |
| R-05 | Overall | | | **PASS** |
| R-07 | Occluded slots shown wrong (not unknown) | 69 of 1008 | 0 | **FAIL** |

- Coverage (slots not shown as unknown): 88.6%; accuracy on those: 96.8%
- Occupied slots shown as free (the costly error): 48
- Free count: mean absolute error 2.25 slots; over-reported in 31 frames; 0 frames skipped (not every slot labeled)
- Occluded slots: 696 correct, 243 unknown, 69 wrong (47 shown free while occupied)
- "Doesn't look empty" check (threshold 0.8): changed 263 vacant readings to unknown, 4 of them occupied (missed cars caught) and 259 truly vacant. Without it: accuracy 89.5%, occupied shown as free 52
- Shown as unknown by the review threshold: 801; of those, the raw guess would have been wrong 241 times (109 false free)

| Condition | Rows | Accuracy | Coverage | False free |
| --- | --- | --- | --- | --- |
| daytime | 4872 | 84.1% | 87.0% | 32 |
| evening | 525 | 84.4% | 90.3% | 2 |
| rain | 1659 | 91.3% | 92.8% | 14 |

| True \ shown | occupied | vacant | unknown |
| --- | --- | --- | --- |
| occupied | 3838 | 48 | 227 |
| vacant | 153 | 2216 | 574 |

| Slot | Rows | Accuracy | Unknown | False free |
| --- | --- | --- | --- | --- |
| 604 | 336 | 95.5% | 14 | 0 |
| 605 | 336 | 86.6% | 26 | 0 |
| 606 | 336 | 72.0% | 66 | 0 |
| 187 | 336 | 81.8% | 45 | 0 |
| 188 | 336 | 75.0% | 72 | 0 |
| 189 | 336 | 93.5% | 18 | 0 |
| 190 | 336 | 94.3% | 10 | 0 |
| 191 | 336 | 70.2% | 82 | 17 |
| 192 | 336 | 96.4% | 10 | 0 |
| 193 | 336 | 91.7% | 24 | 0 |
| 221 | 336 | 97.0% | 9 | 0 |
| 222 | 336 | 89.0% | 35 | 0 |
| 223 | 336 | 92.6% | 22 | 0 |
| 224 | 336 | 88.7% | 32 | 0 |
| 225 | 336 | 85.7% | 43 | 0 |
| 262 | 336 | 91.7% | 24 | 0 |
| 263 | 336 | 87.5% | 42 | 0 |
| 297 | 336 | 61.9% | 89 | 30 |
| 298 | 336 | 85.4% | 44 | 1 |
| 299 | 336 | 83.0% | 44 | 0 |
| 300 | 336 | 82.1% | 50 | 0 |

#### The reference-lot verdict (2026-12-08)

The run above is the verdict for the public reference lot: camera 3 with bay outlines, the 6-day tune split (17 test days), the classifier fine-tuned on the tune days and the dashboard's default thresholds. It is the six-day run again with one change: slots 188, 191 and 297, which have a tree in front of them in every frame, are marked partly hidden (`convert_cnrext.py --occluded-slot`), so R-07's check covers them. The predictions are identical; only R-07 changes.

- **R-01 fails (85.8 %) and R-02 fails (41.1 %).** The remaining errors are mostly slots shown as unknown (11.4 % of readings); when it does decide, the classifier is right 96.8 % of the time.
- **R-05 passes:** evening 100.3 % and rain 108.5 % of daytime. Evening here is twilight (25 test frames, just after sunset or before sunrise); there is no night footage.
- **R-07 fails:** of 1,008 partly hidden readings, 696 are correct and 243 unknown, but 69 are wrong with confidence, 47 of them an occupied slot shown as free (slot 297 behind a tree, and a dark car behind branches in 191). Outside these three slots, only 1 occupied slot in 6,048 readings was shown as free.

### Accuracy run: 2026-12-08 02:34

- Labels: labels.csv --exclude tune/* - Public reference lot: the verdict setup with the partly hidden rule on (slots 188, 191 and 297 marked partly_hidden in the layout, so they are never shown free)
- 336 frames, 7056 labeled slot readings, 21 configured slots
- Model: YOLO11 small + slot classifier (classifier-camera3-6tune.pt); inference size 640; overlap threshold 0.4; review threshold 0.7
- Scoring: unknown counts as wrong for R-01, R-02 and R-05; R-07 allows correct or unknown on occluded slots

| Requirement | Measure | Result | Target | Verdict |
| --- | --- | --- | --- | --- |
| R-01 | Per-slot accuracy | 82.1% (5790/7056) | >= 90% | **FAIL** |
| R-02 | Free-count match rate | 35.7% (120/336 frames) | >= 90% | **FAIL** |
| R-05 | Evening / daytime accuracy | 97.7% | >= 90% | PASS |
| R-05 | Rain / daytime accuracy | 105.8% | >= 90% | PASS |
| R-05 | Overall | | | **PASS** |
| R-07 | Occluded slots shown wrong (not unknown) | 22 of 1008 | 0 | **FAIL** |

- Coverage (slots not shown as unknown): 84.2%; accuracy on those: 97.4%
- Occupied slots shown as free (the costly error): 1
- Free count: mean absolute error 2.95 slots; over-reported in 1 frames; 0 frames skipped (not every slot labeled)
- Occluded slots: 432 correct, 554 unknown, 22 wrong (0 shown free while occupied, 22 shown taken while free)
- "Doesn't look empty" check (threshold 0.8): changed 241 vacant readings to unknown, 2 of them occupied (missed cars caught) and 239 truly vacant. Without it: accuracy 85.4%, occupied shown as free 3
- Slots marked partly hidden in the layout (188, 191, 297), never shown free: 333 readings held as unknown, 49 of them truly occupied (false free prevented) and 284 truly vacant
- Shown as unknown by the review threshold: 779; of those, the raw guess would have been wrong 239 times (107 false free)

| Condition | Rows | Accuracy | Coverage | False free |
| --- | --- | --- | --- | --- |
| daytime | 4872 | 81.1% | 83.4% | 1 |
| evening | 525 | 79.2% | 84.8% | 0 |
| rain | 1659 | 85.8% | 86.5% | 0 |

| True \ shown | occupied | vacant | unknown |
| --- | --- | --- | --- |
| occupied | 3838 | 1 | 274 |
| vacant | 153 | 1952 | 838 |

| Slot | Rows | Accuracy | Unknown | False free |
| --- | --- | --- | --- | --- |
| 604 | 336 | 95.5% | 14 | 0 |
| 605 | 336 | 86.6% | 26 | 0 |
| 606 | 336 | 72.0% | 66 | 0 |
| 187 | 336 | 81.8% | 45 | 0 |
| 188 | 336 | 47.6% | 164 | 0 |
| 189 | 336 | 93.5% | 18 | 0 |
| 190 | 336 | 94.3% | 10 | 0 |
| 191 | 336 | 49.7% | 168 | 0 |
| 192 | 336 | 96.4% | 10 | 0 |
| 193 | 336 | 91.7% | 24 | 0 |
| 221 | 336 | 97.0% | 9 | 0 |
| 222 | 336 | 89.0% | 35 | 0 |
| 223 | 336 | 92.6% | 22 | 0 |
| 224 | 336 | 88.7% | 32 | 0 |
| 225 | 336 | 85.7% | 43 | 0 |
| 262 | 336 | 91.7% | 24 | 0 |
| 263 | 336 | 87.5% | 42 | 0 |
| 297 | 336 | 31.2% | 222 | 0 |
| 298 | 336 | 85.4% | 44 | 1 |
| 299 | 336 | 83.0% | 44 | 0 |
| 300 | 336 | 82.1% | 50 | 0 |

#### The partly hidden rule (2026-12-08)

The run above is the verdict setup with one change in the dashboard's behaviour: a slot marked `"partly_hidden": true` in the layout is never shown as free (it shows taken or not sure), because a car behind a permanent obstruction can fool the classifier and the detector at once. Slots 188, 191 and 297 are marked in a copy of the bay layout. The rule reads the layout, never the labels' "partly hidden" column, so it is scored independently. Before choosing it, the alternatives were replayed on the same frames: a stricter review threshold of 0.95 on those slots alone still left 12 occupied readings shown as free, and showing them always as unknown left them unmonitored.

- **The costly error is gone on the tree slots:** occupied shown as free 47 → 0 there (48 → 1 overall; the remaining one is slot 298). The rule held 333 readings as unknown: 49 were truly occupied (false free prevented) and 284 truly vacant (the cost).
- **R-07 still fails under its strict scoring** (decided 2026-12-08: a wrong confident reading in either direction counts): 22 of 1,008 partly hidden readings are wrong, all of them free slots shown as taken, the safe direction. That is down from 69.
- **The cost lands on R-01 and R-02:** R-01 85.8 → 82.1 %, R-02 41.1 → 35.7 %, since a held slot is never counted as free. R-05 still passes (evening 97.7 %, rain 105.8 % of daytime).
- On the tree slots themselves accuracy drops to 31-50 %, almost all of it unknown: SlotSight now says it can't tell rather than guessing.

## R-04: Update interval

### R-04 timing run: 2026-11-17 04:03

- Source: footage_1080p.mp4 (file, played at recorded speed) - synthetic 1080p30 footage (ultralytics bus.jpg sample), not lot footage; re-run with real lot footage
- Machine: AMD64 Family 26 Model 36 Stepping 0, AuthenticAMD / CPU only / Python 3.14.7
- Model: yolo11s.pt; frame size 1920x1080; 9 slots
- Sample interval 2 s; dashboard poll 2 s; 31 readings over 60 s

| Measure | Mean | p95 | Max |
| --- | --- | --- | --- |
| Processing time per frame (s) | 0.091 | 0.104 | 0.106 |
| Interval between readings (s) | 1.999 | 2.012 | 2.051 |

- Worst-case gap between dashboard updates: 4.05 s (target <= 5 s): **PASS**
- Worst-case age of the displayed reading: 4.16 s

### R-04 timing run: 2026-11-17 13:56

- Source: footage_1080p.mp4 (file, played at recorded speed) - synthetic 1080p30 footage (bus.jpg sample, static); model comparison on the target laptop, not lot evidence
- Machine: AMD64 Family 26 Model 36 Stepping 0, AuthenticAMD / CPU only / Python 3.14.7
- Model: YOLO11 nano (ultralytics/yolo11n); frame size 1920x1080; 6 slots
- Sample interval 2 s; dashboard poll 2 s; 31 readings over 60 s

| Measure | Mean | p95 | Max |
| --- | --- | --- | --- |
| Processing time per frame (s) | 0.051 | 0.065 | 0.112 |
| Interval between readings (s) | 1.997 | 2.013 | 2.019 |

- Worst-case gap between dashboard updates: 4.02 s (target <= 5 s): **PASS**
- Worst-case age of the displayed reading: 4.13 s

### R-04 timing run: 2026-11-17 13:57

- Source: footage_1080p.mp4 (file, played at recorded speed) - synthetic 1080p30 footage (bus.jpg sample, static); model comparison on the target laptop, not lot evidence
- Machine: AMD64 Family 26 Model 36 Stepping 0, AuthenticAMD / CPU only / Python 3.14.7
- Model: YOLO11 medium (ultralytics/yolo11m); frame size 1920x1080; 6 slots
- Sample interval 2 s; dashboard poll 2 s; 31 readings over 60 s

| Measure | Mean | p95 | Max |
| --- | --- | --- | --- |
| Processing time per frame (s) | 0.191 | 0.208 | 0.227 |
| Interval between readings (s) | 1.998 | 2.02 | 2.135 |

- Worst-case gap between dashboard updates: 4.13 s (target <= 5 s): **PASS**
- Worst-case age of the displayed reading: 4.36 s

### R-04 timing run: 2026-11-17 13:58

- Source: footage_1080p.mp4 (file, played at recorded speed) - synthetic 1080p30 footage (bus.jpg sample, static); model comparison on the target laptop, not lot evidence
- Machine: AMD64 Family 26 Model 36 Stepping 0, AuthenticAMD / CPU only / Python 3.14.7
- Model: YOLO26 nano (ultralytics/yolo26n); frame size 1920x1080; 6 slots
- Sample interval 2 s; dashboard poll 2 s; 31 readings over 60 s

| Measure | Mean | p95 | Max |
| --- | --- | --- | --- |
| Processing time per frame (s) | 0.059 | 0.061 | 0.103 |
| Interval between readings (s) | 1.998 | 2.01 | 2.016 |

- Worst-case gap between dashboard updates: 4.02 s (target <= 5 s): **PASS**
- Worst-case age of the displayed reading: 4.12 s

### R-04 timing run: 2026-11-17 14:00

- Source: footage_1080p.mp4 (file, played at recorded speed) - synthetic 1080p30 footage (bus.jpg sample, static); model comparison on the target laptop, not lot evidence
- Machine: AMD64 Family 26 Model 36 Stepping 0, AuthenticAMD / CPU only / Python 3.14.7
- Model: YOLO26 small (ultralytics/yolo26s); frame size 1920x1080; 6 slots
- Sample interval 2 s; dashboard poll 2 s; 31 readings over 60 s

| Measure | Mean | p95 | Max |
| --- | --- | --- | --- |
| Processing time per frame (s) | 0.095 | 0.1 | 0.137 |
| Interval between readings (s) | 1.997 | 2.014 | 2.016 |

- Worst-case gap between dashboard updates: 4.02 s (target <= 5 s): **PASS**
- Worst-case age of the displayed reading: 4.15 s

### R-04 timing run: 2026-11-17 14:01

- Source: footage_1080p.mp4 (file, played at recorded speed) - synthetic 1080p30 footage (bus.jpg sample, static); model comparison on the target laptop, not lot evidence
- Machine: AMD64 Family 26 Model 36 Stepping 0, AuthenticAMD / CPU only / Python 3.14.7
- Model: RT-DETRv2 R18 (huggingface/rtdetr-v2-r18); frame size 1920x1080; 6 slots
- Sample interval 2 s; dashboard poll 2 s; 31 readings over 60 s

| Measure | Mean | p95 | Max |
| --- | --- | --- | --- |
| Processing time per frame (s) | 1.185 | 1.227 | 1.991 |
| Interval between readings (s) | 1.994 | 2.084 | 2.715 |

- Worst-case gap between dashboard updates: 4.71 s (target <= 5 s): **PASS**
- Worst-case age of the displayed reading: 6.71 s

### R-04 timing run: 2026-11-17 14:02

- Source: footage_1080p.mp4 (file, played at recorded speed) - synthetic 1080p30 footage (bus.jpg sample, static); model comparison on the target laptop, not lot evidence
- Machine: AMD64 Family 26 Model 36 Stepping 0, AuthenticAMD / CPU only / Python 3.14.7
- Model: RF-DETR nano (rfdetr/nano); frame size 1920x1080; 6 slots
- Sample interval 2 s; dashboard poll 2 s; 31 readings over 60 s

| Measure | Mean | p95 | Max |
| --- | --- | --- | --- |
| Processing time per frame (s) | 0.595 | 0.608 | 0.926 |
| Interval between readings (s) | 1.987 | 2.054 | 2.253 |

- Worst-case gap between dashboard updates: 4.25 s (target <= 5 s): **PASS**
- Worst-case age of the displayed reading: 5.18 s

### R-04 timing run: 2026-11-17 14:03

- Source: footage_1080p.mp4 (file, played at recorded speed) - synthetic 1080p30 footage (bus.jpg sample, static); model comparison on the target laptop, not lot evidence
- Machine: AMD64 Family 26 Model 36 Stepping 0, AuthenticAMD / CPU only / Python 3.14.7
- Model: RF-DETR small (rfdetr/small); frame size 1920x1080; 6 slots
- Sample interval 2 s; dashboard poll 2 s; 31 readings over 60 s

| Measure | Mean | p95 | Max |
| --- | --- | --- | --- |
| Processing time per frame (s) | 1.064 | 1.106 | 1.37 |
| Interval between readings (s) | 1.988 | 2.035 | 2.103 |

- Worst-case gap between dashboard updates: 4.10 s (target <= 5 s): **PASS**
- Worst-case age of the displayed reading: 5.47 s

### R-04 timing run: 2026-11-17 14:05

- Source: footage_1080p.mp4 (file, played at recorded speed) - synthetic 1080p30 footage (bus.jpg sample, static); model comparison on the target laptop, not lot evidence
- Machine: AMD64 Family 26 Model 36 Stepping 0, AuthenticAMD / CPU only / Python 3.14.7
- Model: YOLOX-S (OpenCV zoo) (opencv/yolox-s); frame size 1920x1080; 6 slots
- Sample interval 2 s; dashboard poll 2 s; 31 readings over 60 s

| Measure | Mean | p95 | Max |
| --- | --- | --- | --- |
| Processing time per frame (s) | 0.104 | 0.142 | 0.249 |
| Interval between readings (s) | 1.995 | 2.039 | 2.046 |

- Worst-case gap between dashboard updates: 4.05 s (target <= 5 s): **PASS**
- Worst-case age of the displayed reading: 4.29 s

### R-04 timing run: 2026-11-17 19:31

- Source: footage_1080p.mp4 (file, played at recorded speed) - synthetic 1080p30 footage (bus.jpg sample, static); yolo11s + slot classifier (base) + doesn't-look-empty check, not lot evidence
- Machine: AMD64 Family 26 Model 36 Stepping 0, AuthenticAMD / CPU only / Python 3.14.7
- Model: YOLO11 small (ultralytics/yolo11s); inference size 640; frame size 1920x1080; 6 slots
- Sample interval 2 s; dashboard poll 2 s; 31 readings over 60 s

| Measure | Mean | p95 | Max |
| --- | --- | --- | --- |
| Processing time per frame (s) | 0.12 | 0.203 | 0.427 |
| Interval between readings (s) | 1.995 | 2.126 | 2.2 |

- Worst-case gap between dashboard updates: 4.20 s (target <= 5 s): **PASS**
- Worst-case age of the displayed reading: 4.63 s

### R-04 timing run: 2026-11-18 02:27

- Source: footage_1080p.mp4 (file, played at recorded speed) - synthetic 1080p30 footage (bus.jpg sample, static); yolo11s + slot classifier (base, after the 2026-11-18 review fixes) + doesn't-look-empty check, not lot evidence
- Machine: AMD64 Family 26 Model 36 Stepping 0, AuthenticAMD / CPU only / Python 3.14.7
- Model: YOLO11 small (ultralytics/yolo11s); inference size 640; frame size 1920x1080; 6 slots
- Sample interval 2 s; dashboard poll 2 s; 31 readings over 60 s

| Measure | Mean | p95 | Max |
| --- | --- | --- | --- |
| Processing time per frame (s) | 0.108 | 0.179 | 0.383 |
| Interval between readings (s) | 1.995 | 2.087 | 2.163 |

- Worst-case gap between dashboard updates: 4.16 s (target <= 5 s): **PASS**
- Worst-case age of the displayed reading: 4.55 s
