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

#### Smoothing and the review threshold on the reference lot (2026-12-08)

Two follow-ups to the partly hidden run, measured on the same 17 test days and not recorded as runs (no behaviour changed).

**Smoothing over sequences does not fit this footage.** The dashboard's tracker (to taken after 2 agreeing frames, to free after 3, to not sure at once) was replayed over the saved per-frame readings, one capture day at a time:

| | R-01 | R-02 | Occupied shown free | R-07 wrong |
| --- | --- | --- | --- | --- |
| Single frames (the run above) | 82.1 % | 35.7 % | 1 | 22 |
| Smoothed | 64.8 % | 25.0 % | 153 | 1 |
| Smoothed, first 2 frames of each day left out | 71.9 % | 27.8 % | 153 | 1 |

CNR-EXT frames are 30 minutes apart, so the tracker's one-frame wait before "taken" leaves a newly parked car shown free for half an hour. The tracker is built for the dashboard's 2 s sampling (at most 60 s), where that wait is a few seconds. Measuring smoothing needs dense sequences such as a recording of the user's own lot; the harness keeps scoring single frames.

**A lower review threshold no longer costs safety, but doesn't reach the targets.** With the partly hidden rule on:

| Review threshold | R-01 | R-02 | Occupied shown free | R-07 wrong (all free shown taken) |
| --- | --- | --- | --- | --- |
| 0.7 (default) | 82.1 % | 35.7 % | 1 | 22 |
| 0.6 | 83.6 % | 36.9 % | 1 | 38 |
| 0.5 | 84.9 % | 37.8 % | 1 | 66 |

Before the rule, 0.5 raised the occupied-shown-free count; now the rule absorbs that on the tree slots, and the cost moves to R-07's safe-side errors. These are test-day numbers, shown for information: a threshold change would be chosen on the tune days.

### Accuracy run: 2026-12-08 03:15

- Labels: camera-60/labels.csv, camera-62/labels.csv, camera-64/labels.csv, camera-69/labels.csv, camera-73/labels.csv, camera-78/labels.csv, camera-83/labels.csv --exclude tune/* - Public night reference: NDISPark, 7 cameras, 92 bays, labels from the dataset's car masks; base weights (no fine-tuning on these lots)
- 113 frames, 1571 labeled slot readings, 92 configured slots
- Model: YOLO11 small + slot classifier (slot_classifier_base.pt); inference size 640; overlap threshold 0.4; review threshold 0.7
- Scoring: unknown counts as wrong for R-01, R-02 and R-05; R-07 allows correct or unknown on occluded slots

| Requirement | Measure | Result | Target | Verdict |
| --- | --- | --- | --- | --- |
| R-01 | Per-slot accuracy | 78.4% (1232/1571) | >= 90% | **FAIL** |
| R-02 | Free-count match rate | 48.4% (31/64 frames) | >= 90% | **FAIL** |
| R-05 | Evening / daytime accuracy | 110.7% | >= 90% | PASS |
| R-05 | Rain / daytime accuracy | -- | >= 90% | NO DATA |
| R-05 | Overall | | | **INCOMPLETE** |
| R-07 | Occluded slots shown wrong (not unknown) | 0 of 0 | 0 | **NO DATA** |

- Coverage (slots not shown as unknown): 80.0%; accuracy on those: 98.0%
- Occupied slots shown as free (the costly error): 8
- Free count: mean absolute error 2.42 slots; over-reported in 1 frames; 49 frames skipped (not every slot labeled)
- Occluded slots: 0 correct, 0 unknown, 0 wrong (0 shown free while occupied, 0 shown taken while free)
- "Doesn't look empty" check (threshold 0.8): changed 192 vacant readings to unknown, 1 of them occupied (missed cars caught) and 191 truly vacant. Without it: accuracy 90.6%, occupied shown as free 9
- Shown as unknown by the review threshold: 314; of those, the raw guess would have been wrong 54 times (50 false free)

| Condition | Rows | Accuracy | Coverage | False free |
| --- | --- | --- | --- | --- |
| daytime | 989 | 75.4% | 77.7% | 8 |
| evening | 582 | 83.5% | 84.0% | 0 |

| True \ shown | occupied | vacant | unknown |
| --- | --- | --- | --- |
| occupied | 683 | 8 | 74 |
| vacant | 17 | 549 | 240 |

| Slot | Rows | Accuracy | Unknown | False free |
| --- | --- | --- | --- | --- |
| camera-60/60-01 | 23 | 82.6% | 4 | 0 |
| camera-60/60-02 | 27 | 66.7% | 9 | 0 |
| camera-60/60-03 | 25 | 80.0% | 5 | 0 |
| camera-60/60-04 | 25 | 100.0% | 0 | 0 |
| camera-60/60-05 | 27 | 44.4% | 15 | 0 |
| camera-60/60-06 | 27 | 70.4% | 8 | 0 |
| camera-60/60-07 | 21 | 71.4% | 6 | 0 |
| camera-60/60-08 | 24 | 91.7% | 2 | 0 |
| camera-60/60-09 | 26 | 92.3% | 2 | 0 |
| camera-60/60-10 | 27 | 92.6% | 2 | 0 |
| camera-60/60-11 | 21 | 90.5% | 2 | 0 |
| camera-60/60-12 | 27 | 92.6% | 2 | 0 |
| camera-60/60-13 | 26 | 100.0% | 0 | 0 |
| camera-60/60-14 | 27 | 100.0% | 0 | 0 |
| camera-60/60-15 | 27 | 77.8% | 6 | 0 |
| camera-60/60-16 | 27 | 100.0% | 0 | 0 |
| camera-60/60-17 | 26 | 88.5% | 3 | 0 |
| camera-62/62-01 | 12 | 83.3% | 0 | 0 |
| camera-62/62-02 | 12 | 91.7% | 1 | 0 |
| camera-62/62-03 | 13 | 76.9% | 2 | 0 |
| camera-62/62-04 | 13 | 69.2% | 4 | 0 |
| camera-62/62-05 | 13 | 84.6% | 2 | 0 |
| camera-62/62-06 | 13 | 100.0% | 0 | 0 |
| camera-62/62-07 | 13 | 30.8% | 9 | 0 |
| camera-62/62-08 | 13 | 46.2% | 7 | 0 |
| camera-62/62-09 | 12 | 58.3% | 5 | 0 |
| camera-62/62-10 | 5 | 80.0% | 1 | 0 |
| camera-62/62-11 | 13 | 92.3% | 1 | 0 |
| camera-62/62-12 | 12 | 91.7% | 1 | 0 |
| camera-62/62-13 | 13 | 46.2% | 7 | 0 |
| camera-62/62-14 | 10 | 100.0% | 0 | 0 |
| camera-62/62-15 | 6 | 66.7% | 2 | 0 |
| camera-62/62-16 | 12 | 66.7% | 4 | 0 |
| camera-62/62-17 | 13 | 84.6% | 2 | 0 |
| camera-62/62-18 | 13 | 92.3% | 0 | 0 |
| camera-62/62-19 | 13 | 61.5% | 5 | 0 |
| camera-62/62-20 | 13 | 92.3% | 1 | 0 |
| camera-62/62-21 | 13 | 100.0% | 0 | 0 |
| camera-64/64-01 | 23 | 73.9% | 6 | 0 |
| camera-64/64-02 | 24 | 79.2% | 5 | 0 |
| camera-64/64-03 | 22 | 81.8% | 4 | 0 |
| camera-64/64-04 | 24 | 87.5% | 2 | 0 |
| camera-64/64-05 | 24 | 75.0% | 6 | 0 |
| camera-64/64-06 | 25 | 72.0% | 7 | 0 |
| camera-64/64-07 | 22 | 63.6% | 7 | 0 |
| camera-64/64-08 | 26 | 80.8% | 5 | 0 |
| camera-64/64-09 | 23 | 78.3% | 5 | 0 |
| camera-64/64-10 | 22 | 86.4% | 3 | 0 |
| camera-64/64-11 | 22 | 95.5% | 1 | 0 |
| camera-64/64-12 | 25 | 100.0% | 0 | 0 |
| camera-64/64-13 | 25 | 96.0% | 1 | 0 |
| camera-64/64-14 | 24 | 100.0% | 0 | 0 |
| camera-64/64-16 | 26 | 100.0% | 0 | 0 |
| camera-64/64-17 | 25 | 80.0% | 3 | 0 |
| camera-64/64-18 | 26 | 73.1% | 7 | 0 |
| camera-64/64-19 | 26 | 76.9% | 6 | 0 |
| camera-64/64-20 | 26 | 69.2% | 8 | 0 |
| camera-69/69-01 | 13 | 53.8% | 5 | 1 |
| camera-69/69-02 | 12 | 33.3% | 4 | 1 |
| camera-69/69-03 | 11 | 63.6% | 4 | 0 |
| camera-69/69-04 | 12 | 83.3% | 2 | 0 |
| camera-69/69-05 | 13 | 53.8% | 5 | 1 |
| camera-69/69-06 | 13 | 76.9% | 3 | 0 |
| camera-69/69-07 | 13 | 61.5% | 4 | 0 |
| camera-69/69-08 | 13 | 53.8% | 5 | 1 |
| camera-69/69-09 | 13 | 53.8% | 4 | 2 |
| camera-69/69-10 | 13 | 61.5% | 4 | 0 |
| camera-69/69-11 | 13 | 38.5% | 5 | 1 |
| camera-69/69-12 | 13 | 69.2% | 4 | 0 |
| camera-69/69-13 | 13 | 76.9% | 3 | 0 |
| camera-69/69-14 | 13 | 92.3% | 1 | 0 |
| camera-69/69-15 | 13 | 100.0% | 0 | 0 |
| camera-69/69-16 | 13 | 100.0% | 0 | 0 |
| camera-69/69-17 | 13 | 61.5% | 4 | 1 |
| camera-73/73-01 | 9 | 77.8% | 2 | 0 |
| camera-73/73-02 | 14 | 85.7% | 2 | 0 |
| camera-73/73-03 | 14 | 78.6% | 2 | 0 |
| camera-73/73-04 | 14 | 78.6% | 3 | 0 |
| camera-73/73-05 | 14 | 57.1% | 6 | 0 |
| camera-73/73-06 | 14 | 85.7% | 2 | 0 |
| camera-73/73-07 | 14 | 64.3% | 5 | 0 |
| camera-78/78-01 | 11 | 45.5% | 5 | 0 |
| camera-78/78-02 | 12 | 58.3% | 5 | 0 |
| camera-78/78-03 | 12 | 91.7% | 1 | 0 |
| camera-78/78-04 | 12 | 58.3% | 5 | 0 |
| camera-78/78-05 | 12 | 50.0% | 6 | 0 |
| camera-78/78-06 | 12 | 83.3% | 2 | 0 |
| camera-78/78-07 | 12 | 66.7% | 4 | 0 |
| camera-78/78-08 | 12 | 58.3% | 5 | 0 |
| camera-83/83-01 | 8 | 50.0% | 4 | 0 |
| camera-83/83-02 | 8 | 75.0% | 2 | 0 |
| camera-83/83-03 | 7 | 100.0% | 0 | 0 |

### Accuracy run: 2026-12-08 03:15

- Labels: camera-60/labels.csv, camera-62/labels.csv, camera-64/labels.csv, camera-69/labels.csv, camera-73/labels.csv, camera-78/labels.csv, camera-83/labels.csv --exclude tune/* - Public night reference VERDICT: NDISPark, 7 cameras, 92 bays, labels from the dataset's car masks; classifier fine-tuned on daytime tune sessions only
- 113 frames, 1571 labeled slot readings, 92 configured slots
- Model: YOLO11 small + slot classifier (classifier-ndispark.pt); inference size 640; overlap threshold 0.4; review threshold 0.7
- Scoring: unknown counts as wrong for R-01, R-02 and R-05; R-07 allows correct or unknown on occluded slots

| Requirement | Measure | Result | Target | Verdict |
| --- | --- | --- | --- | --- |
| R-01 | Per-slot accuracy | 79.9% (1256/1571) | >= 90% | **FAIL** |
| R-02 | Free-count match rate | 43.8% (28/64 frames) | >= 90% | **FAIL** |
| R-05 | Evening / daytime accuracy | 106.5% | >= 90% | PASS |
| R-05 | Rain / daytime accuracy | -- | >= 90% | NO DATA |
| R-05 | Overall | | | **INCOMPLETE** |
| R-07 | Occluded slots shown wrong (not unknown) | 0 of 0 | 0 | **NO DATA** |

- Coverage (slots not shown as unknown): 82.9%; accuracy on those: 96.4%
- Occupied slots shown as free (the costly error): 6
- Free count: mean absolute error 2.62 slots; over-reported in 1 frames; 49 frames skipped (not every slot labeled)
- Occluded slots: 0 correct, 0 unknown, 0 wrong (0 shown free while occupied, 0 shown taken while free)
- "Doesn't look empty" check (threshold 0.8): changed 170 vacant readings to unknown, 0 of them occupied (missed cars caught) and 170 truly vacant. Without it: accuracy 90.8%, occupied shown as free 6
- Shown as unknown by the review threshold: 268; of those, the raw guess would have been wrong 40 times (19 false free)

| Condition | Rows | Accuracy | Coverage | False free |
| --- | --- | --- | --- | --- |
| daytime | 989 | 78.1% | 82.2% | 6 |
| evening | 582 | 83.2% | 84.2% | 0 |

| True \ shown | occupied | vacant | unknown |
| --- | --- | --- | --- |
| occupied | 735 | 6 | 24 |
| vacant | 41 | 521 | 244 |

| Slot | Rows | Accuracy | Unknown | False free |
| --- | --- | --- | --- | --- |
| camera-60/60-01 | 23 | 82.6% | 4 | 0 |
| camera-60/60-02 | 27 | 70.4% | 8 | 0 |
| camera-60/60-03 | 25 | 88.0% | 3 | 0 |
| camera-60/60-04 | 25 | 100.0% | 0 | 0 |
| camera-60/60-05 | 27 | 63.0% | 9 | 0 |
| camera-60/60-06 | 27 | 70.4% | 8 | 0 |
| camera-60/60-07 | 21 | 90.5% | 2 | 0 |
| camera-60/60-08 | 24 | 91.7% | 2 | 0 |
| camera-60/60-09 | 26 | 96.2% | 1 | 0 |
| camera-60/60-10 | 27 | 92.6% | 2 | 0 |
| camera-60/60-11 | 21 | 100.0% | 0 | 0 |
| camera-60/60-12 | 27 | 92.6% | 2 | 0 |
| camera-60/60-13 | 26 | 96.2% | 1 | 0 |
| camera-60/60-14 | 27 | 92.6% | 1 | 0 |
| camera-60/60-15 | 27 | 70.4% | 8 | 0 |
| camera-60/60-16 | 27 | 96.3% | 1 | 0 |
| camera-60/60-17 | 26 | 84.6% | 3 | 0 |
| camera-62/62-01 | 12 | 58.3% | 2 | 0 |
| camera-62/62-02 | 12 | 91.7% | 1 | 0 |
| camera-62/62-03 | 13 | 76.9% | 2 | 0 |
| camera-62/62-04 | 13 | 69.2% | 3 | 0 |
| camera-62/62-05 | 13 | 84.6% | 2 | 0 |
| camera-62/62-06 | 13 | 100.0% | 0 | 0 |
| camera-62/62-07 | 13 | 46.2% | 7 | 0 |
| camera-62/62-08 | 13 | 46.2% | 7 | 0 |
| camera-62/62-09 | 12 | 58.3% | 5 | 0 |
| camera-62/62-10 | 5 | 80.0% | 1 | 0 |
| camera-62/62-11 | 13 | 92.3% | 1 | 0 |
| camera-62/62-12 | 12 | 91.7% | 1 | 0 |
| camera-62/62-13 | 13 | 46.2% | 7 | 0 |
| camera-62/62-14 | 10 | 100.0% | 0 | 0 |
| camera-62/62-15 | 6 | 66.7% | 1 | 0 |
| camera-62/62-16 | 12 | 66.7% | 4 | 0 |
| camera-62/62-17 | 13 | 84.6% | 2 | 0 |
| camera-62/62-18 | 13 | 76.9% | 2 | 0 |
| camera-62/62-19 | 13 | 61.5% | 5 | 0 |
| camera-62/62-20 | 13 | 84.6% | 1 | 0 |
| camera-62/62-21 | 13 | 69.2% | 4 | 0 |
| camera-64/64-01 | 23 | 82.6% | 4 | 0 |
| camera-64/64-02 | 24 | 79.2% | 4 | 0 |
| camera-64/64-03 | 22 | 81.8% | 4 | 0 |
| camera-64/64-04 | 24 | 87.5% | 2 | 0 |
| camera-64/64-05 | 24 | 75.0% | 6 | 0 |
| camera-64/64-06 | 25 | 80.0% | 5 | 0 |
| camera-64/64-07 | 22 | 68.2% | 6 | 0 |
| camera-64/64-08 | 26 | 69.2% | 8 | 0 |
| camera-64/64-09 | 23 | 78.3% | 3 | 0 |
| camera-64/64-10 | 22 | 68.2% | 6 | 0 |
| camera-64/64-11 | 22 | 95.5% | 1 | 0 |
| camera-64/64-12 | 25 | 100.0% | 0 | 0 |
| camera-64/64-13 | 25 | 96.0% | 1 | 0 |
| camera-64/64-14 | 24 | 100.0% | 0 | 0 |
| camera-64/64-16 | 26 | 100.0% | 0 | 0 |
| camera-64/64-17 | 25 | 84.0% | 0 | 0 |
| camera-64/64-18 | 26 | 80.8% | 4 | 0 |
| camera-64/64-19 | 26 | 84.6% | 4 | 0 |
| camera-64/64-20 | 26 | 76.9% | 5 | 0 |
| camera-69/69-01 | 13 | 53.8% | 5 | 1 |
| camera-69/69-02 | 12 | 25.0% | 3 | 1 |
| camera-69/69-03 | 11 | 63.6% | 3 | 0 |
| camera-69/69-04 | 12 | 66.7% | 4 | 0 |
| camera-69/69-05 | 13 | 84.6% | 2 | 0 |
| camera-69/69-06 | 13 | 76.9% | 3 | 0 |
| camera-69/69-07 | 13 | 61.5% | 4 | 0 |
| camera-69/69-08 | 13 | 53.8% | 4 | 1 |
| camera-69/69-09 | 13 | 53.8% | 3 | 2 |
| camera-69/69-10 | 13 | 61.5% | 4 | 0 |
| camera-69/69-11 | 13 | 38.5% | 3 | 1 |
| camera-69/69-12 | 13 | 76.9% | 3 | 0 |
| camera-69/69-13 | 13 | 69.2% | 3 | 0 |
| camera-69/69-14 | 13 | 92.3% | 1 | 0 |
| camera-69/69-15 | 13 | 100.0% | 0 | 0 |
| camera-69/69-16 | 13 | 100.0% | 0 | 0 |
| camera-69/69-17 | 13 | 92.3% | 1 | 0 |
| camera-73/73-01 | 9 | 66.7% | 2 | 0 |
| camera-73/73-02 | 14 | 85.7% | 2 | 0 |
| camera-73/73-03 | 14 | 78.6% | 2 | 0 |
| camera-73/73-04 | 14 | 71.4% | 4 | 0 |
| camera-73/73-05 | 14 | 71.4% | 4 | 0 |
| camera-73/73-06 | 14 | 85.7% | 2 | 0 |
| camera-73/73-07 | 14 | 71.4% | 4 | 0 |
| camera-78/78-01 | 11 | 63.6% | 3 | 0 |
| camera-78/78-02 | 12 | 66.7% | 4 | 0 |
| camera-78/78-03 | 12 | 91.7% | 1 | 0 |
| camera-78/78-04 | 12 | 75.0% | 3 | 0 |
| camera-78/78-05 | 12 | 75.0% | 3 | 0 |
| camera-78/78-06 | 12 | 91.7% | 1 | 0 |
| camera-78/78-07 | 12 | 66.7% | 4 | 0 |
| camera-78/78-08 | 12 | 66.7% | 4 | 0 |
| camera-83/83-01 | 8 | 75.0% | 2 | 0 |
| camera-83/83-02 | 8 | 87.5% | 1 | 0 |
| camera-83/83-03 | 7 | 100.0% | 0 | 0 |

#### The night reference: NDISPark (2026-12-08)

The two runs above are the night evidence for R-05 (a first conversion put three frames on the wrong local day, which moved 10 camera-78 frames between tune and test; it was fixed and both runs redone before recording). NDISPark ([Zenodo record 6560823](https://zenodo.org/records/6560823); L. Ciampi, C. Santiago, J. P. Costeira, C. Gennaro and G. Amato; ODC-BY 1.0) has 7 fixed fisheye cameras over lit parking areas in Italy, with every car outlined by hand. It was converted with `eval/convert_ndispark.py`; the bay outlines, labels and weights stay local with the dataset, like CNR-EXT's.

- **Conditions come from the capture time, not the split names.** The file names hold the capture time; NDISPark's "train" split (called daytime) has 34 images taken after sunset and its "validation" split (called night) 23 taken in daylight. The 41 night test frames (582 labels, just under the recording guide's 600) are 36 taken after civil dusk (sun more than 6 degrees down) and 5 in twilight. The dataset gives no location, so the sun is computed for an approximate point in northern Italy; that can move a twilight frame, not a dark one.
- **Bays and labels.** NDISPark marks cars, not bays. Bays were proposed from where annotated cars recur (the same position in at least 3 images), overlapping and tiny proposals suppressed, and 7 that were not bays (driving lane, cut off at the frame edge) removed by eye: 92 bays. Each slot's label comes from that image's car masks (a car belongs to the bay it overlaps most, intersection over union at least 0.3; an unmatched bay is free when less than 15 % covered, taken when at least half covered), never from a model. The 112 in-between readings (a car over a bay edge) are left unlabeled, which leaves 49 of the 113 test frames out of R-02. One night frame per camera was checked by eye against the image.
- **Split.** A session is one camera on one local day. Every session holding a night image is a test session, so the classifier was never tuned on night; the fine-tuned weights saw 25 daytime frames (310 slot patches).

| Weights | R-01 | R-02 | Night / day | Occupied shown free (night) |
| --- | --- | --- | --- | --- |
| Base (PKLot) | 78.4 % | 48.4 % | 83.5 / 75.4 % = **110.7 %** | 8 (0) |
| Fine-tuned on daytime tune sessions | 79.9 % | 43.8 % | 83.2 / 78.1 % = **106.5 %** | 6 (0) |

- **R-05 at night passes on this reference** with either weights: streetlit night is not harder than daytime here, and no occupied slot was shown free at night. It says nothing about unlit lots.
- **The "doesn't look empty" check costs about 11 points here** (fine-tuned: 79.9 % with it, 90.8 % without; it turned 170 truly vacant readings to unknown and caught no car). The check learns each slot's empty look from consecutive frames of one source, and NDISPark has 1 to 4 frames per camera per day, so its references are rarely ready. Like smoothing on CNR-EXT, this is footage the safeguard wasn't built for; R-01 here is pessimistic for the dashboard but not a measurement of it on video.
- No rain and no partly hidden labels in NDISPark: R-05's rain ratio and R-07 come from CNR-EXT only.

### Accuracy run: 2026-12-08 03:19

- Labels: labels.csv --exclude tune/* - Public reference lot VERDICT (decision 2026-12-08): CNR-EXT camera 3, bay outlines, 6 tune days / 17 test days, partly hidden rule on (188, 191, 297), "doesn't look empty" check off (a video-only safeguard; these frames are 30 min apart)
- 336 frames, 7056 labeled slot readings, 21 configured slots
- Model: YOLO11 small + slot classifier (classifier-camera3-6tune.pt); inference size 640; overlap threshold 0.4; review threshold 0.7
- Scoring: unknown counts as wrong for R-01, R-02 and R-05; R-07 allows correct or unknown on occluded slots

| Requirement | Measure | Result | Target | Verdict |
| --- | --- | --- | --- | --- |
| R-01 | Per-slot accuracy | 85.4% (6029/7056) | >= 90% | **FAIL** |
| R-02 | Free-count match rate | 38.1% (128/336 frames) | >= 90% | **FAIL** |
| R-05 | Evening / daytime accuracy | 93.9% | >= 90% | PASS |
| R-05 | Rain / daytime accuracy | 103.1% | >= 90% | PASS |
| R-05 | Overall | | | **PASS** |
| R-07 | Occluded slots shown wrong (not unknown) | 22 of 1008 | 0 | **FAIL** |

- Coverage (slots not shown as unknown): 87.7%; accuracy on those: 97.5%
- Occupied slots shown as free (the costly error): 3
- Free count: mean absolute error 2.24 slots; over-reported in 1 frames; 0 frames skipped (not every slot labeled)
- Occluded slots: 432 correct, 554 unknown, 22 wrong (0 shown free while occupied, 22 shown taken while free)
- "Doesn't look empty" check (threshold 0): changed 0 vacant readings to unknown, 0 of them occupied (missed cars caught) and 0 truly vacant. Without it: accuracy 85.4%, occupied shown as free 3
- Slots marked partly hidden in the layout (188, 191, 297), never shown free: 333 readings held as unknown, 49 of them truly occupied (false free prevented) and 284 truly vacant
- Shown as unknown by the review threshold: 538; of those, the raw guess would have been wrong 237 times (105 false free)

| Condition | Rows | Accuracy | Coverage | False free |
| --- | --- | --- | --- | --- |
| daytime | 4872 | 85.2% | 87.5% | 2 |
| evening | 525 | 80.0% | 85.5% | 0 |
| rain | 1659 | 87.9% | 88.7% | 1 |

| True \ shown | occupied | vacant | unknown |
| --- | --- | --- | --- |
| occupied | 3838 | 3 | 272 |
| vacant | 153 | 2191 | 599 |

| Slot | Rows | Accuracy | Unknown | False free |
| --- | --- | --- | --- | --- |
| 604 | 336 | 96.1% | 12 | 0 |
| 605 | 336 | 87.8% | 22 | 0 |
| 606 | 336 | 73.8% | 59 | 1 |
| 187 | 336 | 83.3% | 40 | 0 |
| 188 | 336 | 47.6% | 164 | 0 |
| 189 | 336 | 96.1% | 9 | 0 |
| 190 | 336 | 96.1% | 4 | 0 |
| 191 | 336 | 49.7% | 168 | 0 |
| 192 | 336 | 97.3% | 7 | 0 |
| 193 | 336 | 92.3% | 22 | 0 |
| 221 | 336 | 97.9% | 6 | 0 |
| 222 | 336 | 97.0% | 8 | 0 |
| 223 | 336 | 97.3% | 6 | 0 |
| 224 | 336 | 92.9% | 18 | 0 |
| 225 | 336 | 93.8% | 16 | 0 |
| 262 | 336 | 95.5% | 11 | 0 |
| 263 | 336 | 93.8% | 21 | 0 |
| 297 | 336 | 31.2% | 222 | 0 |
| 298 | 336 | 94.9% | 12 | 1 |
| 299 | 336 | 89.9% | 20 | 1 |
| 300 | 336 | 89.9% | 24 | 0 |

### Accuracy run: 2026-12-08 03:19

- Labels: camera-60/labels.csv, camera-62/labels.csv, camera-64/labels.csv, camera-69/labels.csv, camera-73/labels.csv, camera-78/labels.csv, camera-83/labels.csv --exclude tune/* - Public night reference VERDICT (decision 2026-12-08): NDISPark, 7 cameras, 92 bays, labels from the dataset's car masks, fine-tuned on daytime tune sessions, "doesn't look empty" check off (a video-only safeguard; 1 to 4 frames per camera per day)
- 113 frames, 1571 labeled slot readings, 92 configured slots
- Model: YOLO11 small + slot classifier (classifier-ndispark.pt); inference size 640; overlap threshold 0.4; review threshold 0.7
- Scoring: unknown counts as wrong for R-01, R-02 and R-05; R-07 allows correct or unknown on occluded slots

| Requirement | Measure | Result | Target | Verdict |
| --- | --- | --- | --- | --- |
| R-01 | Per-slot accuracy | 90.8% (1426/1571) | >= 90% | **PASS** |
| R-02 | Free-count match rate | 59.4% (38/64 frames) | >= 90% | **FAIL** |
| R-05 | Evening / daytime accuracy | 102.0% | >= 90% | PASS |
| R-05 | Rain / daytime accuracy | -- | >= 90% | NO DATA |
| R-05 | Overall | | | **INCOMPLETE** |
| R-07 | Occluded slots shown wrong (not unknown) | 0 of 0 | 0 | **NO DATA** |

- Coverage (slots not shown as unknown): 93.8%; accuracy on those: 96.8%
- Occupied slots shown as free (the costly error): 6
- Free count: mean absolute error 0.94 slots; over-reported in 1 frames; 49 frames skipped (not every slot labeled)
- Occluded slots: 0 correct, 0 unknown, 0 wrong (0 shown free while occupied, 0 shown taken while free)
- "Doesn't look empty" check (threshold 0): changed 0 vacant readings to unknown, 0 of them occupied (missed cars caught) and 0 truly vacant. Without it: accuracy 90.8%, occupied shown as free 6
- Shown as unknown by the review threshold: 98; of those, the raw guess would have been wrong 40 times (19 false free)

| Condition | Rows | Accuracy | Coverage | False free |
| --- | --- | --- | --- | --- |
| daytime | 989 | 90.1% | 94.2% | 6 |
| evening | 582 | 91.9% | 93.0% | 0 |

| True \ shown | occupied | vacant | unknown |
| --- | --- | --- | --- |
| occupied | 735 | 6 | 24 |
| vacant | 41 | 691 | 74 |

| Slot | Rows | Accuracy | Unknown | False free |
| --- | --- | --- | --- | --- |
| camera-60/60-01 | 23 | 100.0% | 0 | 0 |
| camera-60/60-02 | 27 | 70.4% | 8 | 0 |
| camera-60/60-03 | 25 | 96.0% | 1 | 0 |
| camera-60/60-04 | 25 | 100.0% | 0 | 0 |
| camera-60/60-05 | 27 | 77.8% | 5 | 0 |
| camera-60/60-06 | 27 | 100.0% | 0 | 0 |
| camera-60/60-07 | 21 | 100.0% | 0 | 0 |
| camera-60/60-08 | 24 | 100.0% | 0 | 0 |
| camera-60/60-09 | 26 | 100.0% | 0 | 0 |
| camera-60/60-10 | 27 | 96.3% | 1 | 0 |
| camera-60/60-11 | 21 | 100.0% | 0 | 0 |
| camera-60/60-12 | 27 | 100.0% | 0 | 0 |
| camera-60/60-13 | 26 | 96.2% | 1 | 0 |
| camera-60/60-14 | 27 | 92.6% | 1 | 0 |
| camera-60/60-15 | 27 | 74.1% | 7 | 0 |
| camera-60/60-16 | 27 | 96.3% | 1 | 0 |
| camera-60/60-17 | 26 | 84.6% | 3 | 0 |
| camera-62/62-01 | 12 | 58.3% | 2 | 0 |
| camera-62/62-02 | 12 | 91.7% | 1 | 0 |
| camera-62/62-03 | 13 | 92.3% | 0 | 0 |
| camera-62/62-04 | 13 | 92.3% | 0 | 0 |
| camera-62/62-05 | 13 | 100.0% | 0 | 0 |
| camera-62/62-06 | 13 | 100.0% | 0 | 0 |
| camera-62/62-07 | 13 | 100.0% | 0 | 0 |
| camera-62/62-08 | 13 | 92.3% | 1 | 0 |
| camera-62/62-09 | 12 | 100.0% | 0 | 0 |
| camera-62/62-10 | 5 | 100.0% | 0 | 0 |
| camera-62/62-11 | 13 | 92.3% | 1 | 0 |
| camera-62/62-12 | 12 | 91.7% | 1 | 0 |
| camera-62/62-13 | 13 | 100.0% | 0 | 0 |
| camera-62/62-14 | 10 | 100.0% | 0 | 0 |
| camera-62/62-15 | 6 | 83.3% | 0 | 0 |
| camera-62/62-16 | 12 | 83.3% | 2 | 0 |
| camera-62/62-17 | 13 | 100.0% | 0 | 0 |
| camera-62/62-18 | 13 | 84.6% | 1 | 0 |
| camera-62/62-19 | 13 | 84.6% | 2 | 0 |
| camera-62/62-20 | 13 | 84.6% | 1 | 0 |
| camera-62/62-21 | 13 | 69.2% | 4 | 0 |
| camera-64/64-01 | 23 | 95.7% | 1 | 0 |
| camera-64/64-02 | 24 | 91.7% | 1 | 0 |
| camera-64/64-03 | 22 | 81.8% | 4 | 0 |
| camera-64/64-04 | 24 | 87.5% | 2 | 0 |
| camera-64/64-05 | 24 | 95.8% | 1 | 0 |
| camera-64/64-06 | 25 | 100.0% | 0 | 0 |
| camera-64/64-07 | 22 | 90.9% | 1 | 0 |
| camera-64/64-08 | 26 | 96.2% | 1 | 0 |
| camera-64/64-09 | 23 | 87.0% | 1 | 0 |
| camera-64/64-10 | 22 | 77.3% | 4 | 0 |
| camera-64/64-11 | 22 | 100.0% | 0 | 0 |
| camera-64/64-12 | 25 | 100.0% | 0 | 0 |
| camera-64/64-13 | 25 | 96.0% | 1 | 0 |
| camera-64/64-14 | 24 | 100.0% | 0 | 0 |
| camera-64/64-16 | 26 | 100.0% | 0 | 0 |
| camera-64/64-17 | 25 | 84.0% | 0 | 0 |
| camera-64/64-18 | 26 | 96.2% | 0 | 0 |
| camera-64/64-19 | 26 | 100.0% | 0 | 0 |
| camera-64/64-20 | 26 | 96.2% | 0 | 0 |
| camera-69/69-01 | 13 | 84.6% | 1 | 1 |
| camera-69/69-02 | 12 | 33.3% | 2 | 1 |
| camera-69/69-03 | 11 | 90.9% | 0 | 0 |
| camera-69/69-04 | 12 | 91.7% | 1 | 0 |
| camera-69/69-05 | 13 | 92.3% | 1 | 0 |
| camera-69/69-06 | 13 | 100.0% | 0 | 0 |
| camera-69/69-07 | 13 | 84.6% | 1 | 0 |
| camera-69/69-08 | 13 | 76.9% | 1 | 1 |
| camera-69/69-09 | 13 | 69.2% | 1 | 2 |
| camera-69/69-10 | 13 | 69.2% | 3 | 0 |
| camera-69/69-11 | 13 | 61.5% | 0 | 1 |
| camera-69/69-12 | 13 | 92.3% | 1 | 0 |
| camera-69/69-13 | 13 | 76.9% | 2 | 0 |
| camera-69/69-14 | 13 | 100.0% | 0 | 0 |
| camera-69/69-15 | 13 | 100.0% | 0 | 0 |
| camera-69/69-16 | 13 | 100.0% | 0 | 0 |
| camera-69/69-17 | 13 | 100.0% | 0 | 0 |
| camera-73/73-01 | 9 | 88.9% | 0 | 0 |
| camera-73/73-02 | 14 | 92.9% | 1 | 0 |
| camera-73/73-03 | 14 | 92.9% | 0 | 0 |
| camera-73/73-04 | 14 | 85.7% | 2 | 0 |
| camera-73/73-05 | 14 | 92.9% | 1 | 0 |
| camera-73/73-06 | 14 | 100.0% | 0 | 0 |
| camera-73/73-07 | 14 | 100.0% | 0 | 0 |
| camera-78/78-01 | 11 | 63.6% | 3 | 0 |
| camera-78/78-02 | 12 | 66.7% | 4 | 0 |
| camera-78/78-03 | 12 | 91.7% | 1 | 0 |
| camera-78/78-04 | 12 | 91.7% | 1 | 0 |
| camera-78/78-05 | 12 | 83.3% | 2 | 0 |
| camera-78/78-06 | 12 | 91.7% | 1 | 0 |
| camera-78/78-07 | 12 | 83.3% | 2 | 0 |
| camera-78/78-08 | 12 | 83.3% | 2 | 0 |
| camera-83/83-01 | 8 | 75.0% | 2 | 0 |
| camera-83/83-02 | 8 | 87.5% | 1 | 0 |
| camera-83/83-03 | 7 | 100.0% | 0 | 0 |

#### Verdicts on both public references (2026-12-08)

The two runs above are the verdicts. Sparse public references are scored with the "doesn't look empty" check off (decision 2026-12-08), as smoothing already is: both are safeguards for continuous video, and on frames 30 minutes apart (CNR-EXT) or a few per day (NDISPark) the check mostly turns free slots into unknown. The dashboard keeps it on, and the user's own recordings will be scored with it on.

| | CNR-EXT camera 3 (day, twilight, rain) | NDISPark (day, night) |
| --- | --- | --- |
| R-01 per-slot accuracy | 85.4 % **FAIL** | 90.8 % **PASS** |
| R-02 free count exactly right | 38.1 % **FAIL** | 59.4 % **FAIL** |
| R-05 vs daytime | twilight 93.9 %, rain 103.1 % **PASS** | night 102.0 % **PASS** |
| R-07 partly hidden readings wrong | 22 of 1,008, none shown free **FAIL** | no labels |
| Occupied shown as free | 3 of 7,056 | 6 of 1,571 (none at night) |

Turning the check off costs safety on CNR-EXT: 2 occupied slots it had caught are now shown free (1 → 3). On NDISPark it caught none.

### Overnight experiments: more training data, rules and new test sets (2026-12-08)

Exploratory runs, not verdicts. On 2026-12-08 the user adopted weights C, the partly hidden 0.95 rule, the detector-doubt rule and an R-02 tolerance; the verdicts with them follow this section. They used a local harness outside the repository that scores with the repository's own `classifier.combine()` and `evaluate.score()`; before any change it reproduced both verdict runs exactly (85.4 % / 38.1 % / 22 and 90.8 % / 59.4 %). Detection model, overlap 0.4, review 0.7 and the "doesn't look empty" check off, as in the verdicts. Each configuration was trained once (one seed); two seeds of similar setups differed by about 1 point on CNR-EXT, so smaller differences are noise.

**Patch border (code fix, committed).** Bays drawn to the frame edge (x or y = 100; camera 3's bottom row) made `warp_slot` sample one pixel past the image, and the default black border put a dark strip into the patch. Repeating the edge pixels instead: CNR-EXT 85.4 → 86.3 %, R-02 38.1 → 40.2 % with the verdict weights unchanged; NDISPark unchanged. All runs below use it.

**More training data (tune data only).** The verdict weights fine-tune the PKLot base on camera 3's 6 tune days (2,415 patches). The candidates train a fresh network (same 61k-parameter architecture, 48 px) on PKLot (the 603-frame subset), **all 9 CNR-EXT cameras on camera 3's 6 tune days only** (the other 8 cameras converted with `convert_cnrext.py --tune-day ...`, about 38k patches) and NDISPark's tune sessions, then fine-tune on each reference's own tune data. No test day of either reference is trained on.

| Weights | CNR-EXT R-01 | R-02 | Occupied shown free | R-07 wrong | Twilight / rain | NDISPark R-01 | R-02 | Night |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Verdict weights (with the border fix) | 86.3 % | 40.2 % | 3 | 22 | 95.6 / 103.6 % | 90.8 % | 59.4 % | 102.0 % |
| A: same recipe, retrained | 86.2 % | 39.3 % | 3 | 24 | 95.6 / 104.8 % | 91.6 % | 54.7 % | 103.3 % |
| B: base + camera 3 and the 8 other cameras' tune days | 87.7 % | 40.5 % | 0 | 21 | 93.1 / 101.0 % | 88.9 % (no NDISPark fine-tune) | 37.5 % | 95.9 % |
| **C: all tune data from scratch, then fine-tuned** | **90.0 %** | 41.1 % | **0** | 24 | 95.9 / 103.1 % | **91.7 %** | 50.0 % | 98.4 % |
| G: C plus ACPDS train/valid | 89.0 % | 41.4 % | 0 | 29 | 97.8 / 102.4 % | 92.6 % | 50.0 % | 98.1 % |

C is the first configuration to reach R-01's 90 % on CNR-EXT camera 3, with no occupied bay shown free; coverage 91.3 %, 98.6 % right when it decides. It sits on the target, inside the seed noise.

**New test sets.**

- *The 8 other CNR-EXT cameras on camera 3's test days* (2,699 frames, 100,738 readings, the dataset's square boxes, no per-camera fine-tune): C 93.4 % (cameras 83.7-96.6 %), G 93.3 %, the shipped PKLot base 75.2 %, the detector alone 60.3 %. But C still shows 787 occupied readings as free (0.8 %), mostly on distant bays of cameras 1 and 9; the shipped base shows 7,002.
- *ACPDS* ([martin-marek/parking-space-occupancy](https://github.com/martin-marek/parking-space-occupancy), MIT; 293 GoPro images from about 10 m, each its own viewpoint, bay quadrilaterals with occupancy; archive SHA-256 `0feab04781949d2d10ec3466d3fb69788fa25485a456c37d804365a6626d3c12`, kept locally). Its test split (27 images, 1,490 bays) is unseen viewpoints with no fine-tune: shipped base 79.3 %, camera 3 verdict weights 76.9 %, C 79.0 %, G (trained on ACPDS train/valid) 79.9 % with 95.7 % right when it decides but 83.6 % coverage; the detector alone 60.9 %. With 55 tightly packed bays per image, the detector's vote and low confidence turn many bays unknown. Every model shows 14-19 occupied bays free here.

**R-02 on CNR-EXT camera 3 has a ceiling of 49.4 % under the current rules.** 170 of the 336 test frames have a free bay behind one of the three trees, and the partly hidden rule never shows those as free, so those frames can never match exactly, whatever the classifier does. R-02 under other readings (C weights; NDISPark: the 64 fully labeled frames):

| R-02 reading | CNR-EXT | NDISPark |
| --- | --- | --- |
| Exact free count (current) | 41.1 % | 50.0 % |
| Exact, partly hidden bays left out of the count | 76.5 % | 50.0 % (none marked) |
| True count within the shown range (free to free + not sure) | 86.3 % | 81.2 % |
| Within 1 of the true count | 56.0 % | 71.9 % |

Exact matching of 13-21 bays on single frames needs per-bay error well under 1 %; at 98.6 % right when deciding and 91 % coverage, no single-frame variant here gets near 90 %.

**Decision-rule variants** (on C's output; chosen while looking at the test days, so exploratory only):

| Variant | CNR-EXT R-01 | R-07 wrong | NDISPark R-01 | R-02 | Occupied shown free |
| --- | --- | --- | --- | --- | --- |
| Current rule | 90.0 % | 24 | 91.7 % | 50.0 % | 0 / 4 |
| Review threshold 0.6 | 91.2 % | 33 | 93.5 % | 57.8 % | 0 / 4 |
| Review threshold 0.5 | 91.9 % | 41 | 94.9 % | 62.5 % | 3 / 4 |
| Partly hidden bay shows "taken" only at P(occupied) ≥ 0.95 | 88.2 % | **2** | 91.7 % | 50.0 % | 0 / 4 |
| Same at ≥ 0.98 | 87.2 % | 1 | 91.7 % | 50.0 % | 0 / 4 |
| Classifier P(vacant) ≥ 0.95 outvotes a detector that only doubts (partial overlap, no car on the bay) | 90.1 % | 24 | 92.8 % | 57.8 % | 0 / 4 |

- R-07's 22-24 remaining errors (free bays behind trees shown taken) almost vanish when a partly hidden bay needs P(occupied) ≥ 0.95 to show taken, for about 2 points of R-01 on CNR-EXT; on CNR-EXT the two can't both reach their target with one model yet.
- Letting a very confident classifier outvote a detector that only doubts (never one that sees a car on the bay) helped NDISPark's fisheye views (+1.1 R-01, +7.8 R-02) without one more occupied bay shown free on either reference.
- Averaging C and G gave CNR-EXT 89.6 %, NDISPark 92.0 %: no gain from two models.

**Not run** (the training batch was stopped by the system for low memory): a wider network, 64 px patches, a context margin around the bay, more seeds, and leave-one-tune-day-out cross-validation for choosing rules and thresholds without the test days.

### Accuracy run: 2026-12-08 11:52

- Labels: labels.csv --exclude tune/* - Public reference lot VERDICT (decisions 2026-12-08): CNR-EXT camera 3, 6 tune / 17 test days; classifier trained on tune data only (PKLot, CNR-EXT cameras 1-9 on the tune days, NDISPark tune), fine-tuned on camera 3's tune days; partly hidden slots (188, 191, 297) taken only from P(occupied) 0.95; R-02 within 5% of the counted slots; empty check off
- 336 frames, 7056 labeled slot readings, 21 configured slots
- Model: YOLO11 small + slot classifier (classifier-all-tune.pt); inference size 640; overlap threshold 0.4; review threshold 0.7
- Scoring: unknown counts as wrong for R-01, R-02 and R-05; R-07 allows correct or unknown on occluded slots

| Requirement | Measure | Result | Target | Verdict |
| --- | --- | --- | --- | --- |
| R-01 | Per-slot accuracy | 88.3% (6228/7056) | >= 90% | **FAIL** |
| R-02 | Free count within +-1 slots of the truth | 87.5% (294/336 frames) | >= 90% | **FAIL** |
| R-05 | Evening / daytime accuracy | 97.5% | >= 90% | PASS |
| R-05 | Rain / daytime accuracy | 104.2% | >= 90% | PASS |
| R-05 | Overall | | | **PASS** |
| R-07 | Occluded slots shown wrong (not unknown) | 2 of 1008 | 0 | **FAIL** |

- Coverage (slots not shown as unknown): 89.2%; accuracy on those: 98.9%
- Occupied slots shown as free (the costly error): 0
- Free count: exact in 77.7% of frames (261/336); tolerance 5% of the counted slots, rounded up; partly hidden slots not counted; mean absolute error 0.58 slots; over-reported in 0 frames; 0 frames skipped (not every counted slot labeled)
- Occluded slots: 408 correct, 598 unknown, 2 wrong (0 shown free while occupied, 2 shown taken while free)
- "Doesn't look empty" check (threshold 0): changed 0 vacant readings to unknown, 0 of them occupied (missed cars caught) and 0 truly vacant. Without it: accuracy 88.3%, occupied shown as free 0
- Slots marked partly hidden in the layout (188, 191, 297), never shown free: 358 readings held as unknown, 13 of them truly occupied (false free prevented) and 345 truly vacant
- Shown as unknown by the review threshold: 403; of those, the raw guess would have been wrong 120 times (38 false free)

| Condition | Rows | Accuracy | Coverage | False free |
| --- | --- | --- | --- | --- |
| daytime | 4872 | 87.6% | 88.6% | 0 |
| evening | 525 | 85.3% | 87.0% | 0 |
| rain | 1659 | 91.3% | 91.6% | 0 |

| True \ shown | occupied | vacant | unknown |
| --- | --- | --- | --- |
| occupied | 3890 | 0 | 223 |
| vacant | 67 | 2338 | 538 |

| Slot | Rows | Accuracy | Unknown | False free |
| --- | --- | --- | --- | --- |
| 604 | 336 | 96.7% | 8 | 0 |
| 605 | 336 | 98.5% | 1 | 0 |
| 606 | 336 | 92.9% | 23 | 0 |
| 187 | 336 | 88.7% | 22 | 0 |
| 188 | 336 | 43.5% | 189 | 0 |
| 189 | 336 | 97.6% | 4 | 0 |
| 190 | 336 | 95.2% | 8 | 0 |
| 191 | 336 | 43.8% | 189 | 0 |
| 192 | 336 | 98.8% | 4 | 0 |
| 193 | 336 | 98.8% | 2 | 0 |
| 221 | 336 | 97.9% | 6 | 0 |
| 222 | 336 | 94.9% | 13 | 0 |
| 223 | 336 | 94.0% | 11 | 0 |
| 224 | 336 | 94.6% | 15 | 0 |
| 225 | 336 | 96.7% | 10 | 0 |
| 262 | 336 | 98.5% | 5 | 0 |
| 263 | 336 | 98.5% | 5 | 0 |
| 297 | 336 | 34.2% | 220 | 0 |
| 298 | 336 | 95.5% | 13 | 0 |
| 299 | 336 | 98.5% | 4 | 0 |
| 300 | 336 | 95.5% | 9 | 0 |

### Accuracy run: 2026-12-08 11:52

- Labels: camera-60/labels.csv, camera-62/labels.csv, camera-64/labels.csv, camera-69/labels.csv, camera-73/labels.csv, camera-78/labels.csv, camera-83/labels.csv --exclude tune/* - Public night reference VERDICT (decisions 2026-12-08): NDISPark, 7 cameras, 92 bays; same classifier, fine-tuned on NDISPark's tune sessions; R-02 within 5% of the counted slots; empty check off
- 113 frames, 1571 labeled slot readings, 92 configured slots
- Model: YOLO11 small + slot classifier (classifier-all-tune.pt); inference size 640; overlap threshold 0.4; review threshold 0.7
- Scoring: unknown counts as wrong for R-01, R-02 and R-05; R-07 allows correct or unknown on occluded slots

| Requirement | Measure | Result | Target | Verdict |
| --- | --- | --- | --- | --- |
| R-01 | Per-slot accuracy | 92.8% (1458/1571) | >= 90% | **PASS** |
| R-02 | Free count within +-1/2 slots of the truth | 78.1% (50/64 frames) | >= 90% | **FAIL** |
| R-05 | Evening / daytime accuracy | 99.4% | >= 90% | PASS |
| R-05 | Rain / daytime accuracy | -- | >= 90% | NO DATA |
| R-05 | Overall | | | **INCOMPLETE** |
| R-07 | Occluded slots shown wrong (not unknown) | 0 of 0 | 0 | **NO DATA** |

- Coverage (slots not shown as unknown): 95.4%; accuracy on those: 97.3%
- Occupied slots shown as free (the costly error): 4
- Free count: exact in 57.8% of frames (37/64); tolerance 5% of the counted slots, rounded up; partly hidden slots not counted; mean absolute error 1.02 slots; over-reported in 1 frames; 49 frames skipped (not every counted slot labeled)
- Occluded slots: 0 correct, 0 unknown, 0 wrong (0 shown free while occupied, 0 shown taken while free)
- "Doesn't look empty" check (threshold 0): changed 0 vacant readings to unknown, 0 of them occupied (missed cars caught) and 0 truly vacant. Without it: accuracy 92.8%, occupied shown as free 4
- Shown as unknown by the review threshold: 73; of those, the raw guess would have been wrong 24 times (0 false free)

| Condition | Rows | Accuracy | Coverage | False free |
| --- | --- | --- | --- | --- |
| daytime | 989 | 93.0% | 95.6% | 4 |
| evening | 582 | 92.4% | 95.0% | 0 |

| True \ shown | occupied | vacant | unknown |
| --- | --- | --- | --- |
| occupied | 759 | 4 | 2 |
| vacant | 36 | 699 | 71 |

| Slot | Rows | Accuracy | Unknown | False free |
| --- | --- | --- | --- | --- |
| camera-60/60-01 | 23 | 100.0% | 0 | 0 |
| camera-60/60-02 | 27 | 81.5% | 5 | 0 |
| camera-60/60-03 | 25 | 100.0% | 0 | 0 |
| camera-60/60-04 | 25 | 100.0% | 0 | 0 |
| camera-60/60-05 | 27 | 96.3% | 1 | 0 |
| camera-60/60-06 | 27 | 100.0% | 0 | 0 |
| camera-60/60-07 | 21 | 100.0% | 0 | 0 |
| camera-60/60-08 | 24 | 95.8% | 0 | 0 |
| camera-60/60-09 | 26 | 100.0% | 0 | 0 |
| camera-60/60-10 | 27 | 100.0% | 0 | 0 |
| camera-60/60-11 | 21 | 100.0% | 0 | 0 |
| camera-60/60-12 | 27 | 96.3% | 1 | 0 |
| camera-60/60-13 | 26 | 100.0% | 0 | 0 |
| camera-60/60-14 | 27 | 100.0% | 0 | 0 |
| camera-60/60-15 | 27 | 100.0% | 0 | 0 |
| camera-60/60-16 | 27 | 100.0% | 0 | 0 |
| camera-60/60-17 | 26 | 88.5% | 3 | 0 |
| camera-62/62-01 | 12 | 83.3% | 0 | 0 |
| camera-62/62-02 | 12 | 91.7% | 1 | 0 |
| camera-62/62-03 | 13 | 92.3% | 0 | 0 |
| camera-62/62-04 | 13 | 92.3% | 1 | 0 |
| camera-62/62-05 | 13 | 100.0% | 0 | 0 |
| camera-62/62-06 | 13 | 100.0% | 0 | 0 |
| camera-62/62-07 | 13 | 100.0% | 0 | 0 |
| camera-62/62-08 | 13 | 100.0% | 0 | 0 |
| camera-62/62-09 | 12 | 100.0% | 0 | 0 |
| camera-62/62-10 | 5 | 100.0% | 0 | 0 |
| camera-62/62-11 | 13 | 100.0% | 0 | 0 |
| camera-62/62-12 | 12 | 100.0% | 0 | 0 |
| camera-62/62-13 | 13 | 100.0% | 0 | 0 |
| camera-62/62-14 | 10 | 100.0% | 0 | 0 |
| camera-62/62-15 | 6 | 83.3% | 1 | 0 |
| camera-62/62-16 | 12 | 83.3% | 2 | 0 |
| camera-62/62-17 | 13 | 100.0% | 0 | 0 |
| camera-62/62-18 | 13 | 92.3% | 1 | 0 |
| camera-62/62-19 | 13 | 100.0% | 0 | 0 |
| camera-62/62-20 | 13 | 100.0% | 0 | 0 |
| camera-62/62-21 | 13 | 100.0% | 0 | 0 |
| camera-64/64-01 | 23 | 95.7% | 1 | 0 |
| camera-64/64-02 | 24 | 100.0% | 0 | 0 |
| camera-64/64-03 | 22 | 95.5% | 1 | 0 |
| camera-64/64-04 | 24 | 95.8% | 1 | 0 |
| camera-64/64-05 | 24 | 100.0% | 0 | 0 |
| camera-64/64-06 | 25 | 100.0% | 0 | 0 |
| camera-64/64-07 | 22 | 95.5% | 1 | 0 |
| camera-64/64-08 | 26 | 100.0% | 0 | 0 |
| camera-64/64-09 | 23 | 87.0% | 0 | 0 |
| camera-64/64-10 | 22 | 95.5% | 1 | 0 |
| camera-64/64-11 | 22 | 100.0% | 0 | 0 |
| camera-64/64-12 | 25 | 100.0% | 0 | 0 |
| camera-64/64-13 | 25 | 96.0% | 1 | 0 |
| camera-64/64-14 | 24 | 100.0% | 0 | 0 |
| camera-64/64-16 | 26 | 100.0% | 0 | 0 |
| camera-64/64-17 | 25 | 84.0% | 2 | 0 |
| camera-64/64-18 | 26 | 96.2% | 1 | 0 |
| camera-64/64-19 | 26 | 100.0% | 0 | 0 |
| camera-64/64-20 | 26 | 96.2% | 1 | 0 |
| camera-69/69-01 | 13 | 92.3% | 0 | 1 |
| camera-69/69-02 | 12 | 25.0% | 2 | 1 |
| camera-69/69-03 | 11 | 90.9% | 0 | 0 |
| camera-69/69-04 | 12 | 83.3% | 0 | 0 |
| camera-69/69-05 | 13 | 92.3% | 1 | 0 |
| camera-69/69-06 | 13 | 76.9% | 3 | 0 |
| camera-69/69-07 | 13 | 69.2% | 3 | 0 |
| camera-69/69-08 | 13 | 76.9% | 2 | 1 |
| camera-69/69-09 | 13 | 84.6% | 1 | 1 |
| camera-69/69-10 | 13 | 38.5% | 6 | 0 |
| camera-69/69-11 | 13 | 61.5% | 0 | 0 |
| camera-69/69-12 | 13 | 76.9% | 2 | 0 |
| camera-69/69-13 | 13 | 61.5% | 5 | 0 |
| camera-69/69-14 | 13 | 100.0% | 0 | 0 |
| camera-69/69-15 | 13 | 100.0% | 0 | 0 |
| camera-69/69-16 | 13 | 100.0% | 0 | 0 |
| camera-69/69-17 | 13 | 100.0% | 0 | 0 |
| camera-73/73-01 | 9 | 100.0% | 0 | 0 |
| camera-73/73-02 | 14 | 92.9% | 0 | 0 |
| camera-73/73-03 | 14 | 78.6% | 1 | 0 |
| camera-73/73-04 | 14 | 42.9% | 4 | 0 |
| camera-73/73-05 | 14 | 57.1% | 5 | 0 |
| camera-73/73-06 | 14 | 100.0% | 0 | 0 |
| camera-73/73-07 | 14 | 71.4% | 4 | 0 |
| camera-78/78-01 | 11 | 81.8% | 2 | 0 |
| camera-78/78-02 | 12 | 100.0% | 0 | 0 |
| camera-78/78-03 | 12 | 91.7% | 1 | 0 |
| camera-78/78-04 | 12 | 100.0% | 0 | 0 |
| camera-78/78-05 | 12 | 100.0% | 0 | 0 |
| camera-78/78-06 | 12 | 91.7% | 1 | 0 |
| camera-78/78-07 | 12 | 75.0% | 2 | 0 |
| camera-78/78-08 | 12 | 91.7% | 1 | 0 |
| camera-83/83-01 | 8 | 87.5% | 1 | 0 |
| camera-83/83-02 | 8 | 100.0% | 0 | 0 |
| camera-83/83-03 | 7 | 100.0% | 0 | 0 |

#### Verdicts after the 2026-12-08 decisions

The two runs above are the verdicts. Weights C (tune data only, fine-tuned per reference); a slot marked partly hidden shows taken only from P(occupied) 0.95; a classifier at P(vacant) ≥ 0.95 outvotes a detector that only doubts; R-02 counts a frame as right when the shown free count is within 5 % of the counted slots, rounded up, with partly hidden slots left out (camera 3: 18 counted slots, ±1; NDISPark cameras: ±1, or ±2 for the 21-bay camera). Empty check off, as before.

| | CNR-EXT camera 3 (day, twilight, rain) | NDISPark (day, night) |
| --- | --- | --- |
| R-01 per-slot accuracy | 88.3 % **FAIL** (was 85.4 %) | 92.8 % **PASS** (was 90.8 %) |
| R-02 free count within tolerance | 87.5 % **FAIL** (exact: 77.7 %) | 78.1 % **FAIL** (exact: 57.8 %) |
| R-05 vs daytime | twilight 97.5 %, rain 104.2 % **PASS** | night 99.4 % **PASS** |
| R-07 partly hidden readings wrong | 2 of 1,008, none shown free **FAIL** (was 22) | no labels |
| Occupied shown as free | 0 of 7,056 (was 3) | 4 of 1,571 (was 6; none at night) |

#### Follow-up experiments with the adopted rules (2026-12-08, exploratory)

Same local harness (it reproduces the two verdicts above exactly); one training run each unless stated. The batch stopped for low memory after three runs; 64 px patches, a wider network and longer training were not run.

| Weights | CNR-EXT R-01 | R-02 (±1) | R-07 wrong | NDISPark R-01 | R-02 |
| --- | --- | --- | --- | --- | --- |
| C (the verdict weights) | 88.3 % | 87.5 % | 2 | 92.8 % | 78.1 % |
| C, seed 1 | 88.4 % | 87.2 % | 2 | 89.2 % | 67.2 % |
| C, seed 2 | 88.3 % | 86.6 % | 1 | 95.1 % | 87.5 % |
| F: C's recipe, patch includes 15 % of context around the bay | 89.2 % | **92.6 %** | 2 | 93.3 % | 76.6 % |
| Average of C and its two seeds | 88.2 % | 86.0 % | 1 | 92.0 % | 71.9 % |
| Average of C and F | 88.6 % | 89.0 % | 3 | 93.5 % | 78.1 % |
| C with flipped test-time copies | 88.2 % | 87.8 % | 2 | 92.6 % | 76.6 % |

- CNR-EXT is stable across seeds (±0.1 R-01); NDISPark is not (89.2-95.1 % R-01, 67-88 % R-02), so single NDISPark differences under about 3 points are noise.
- Context around the bay (F) is the only change that moved CNR-EXT: R-02 above 90 % with the decided tolerance, R-01 +0.9, coverage 89.8 %, 99.3 % right when it decides. It would change the dashboard's patch extraction (`warp_slot`), so it needs more seeds and the user's decision first.
- NDISPark's count misses are mostly cameras 69 and 73: dark cars in deep shade under trees missed by both models (the 4 occupied slots shown free, one daytime frame), and wet asphalt under street lamps at night read as taken. The tune sessions hold no night frames (every session with a night image is test).

On CNR-EXT the 0.95 bar for partly hidden slots costs 1.7 points of R-01 (90.0 % without it); 345 of the 828 wrong readings are the three tree slots held as unknown while free, which the partly hidden rule accepts by design. Coverage is 89.2 %, 98.9 % right when it decides.

### Accuracy run: 2026-12-08 13:08

- Labels: labels.csv --exclude tune/* - Public reference lot VERDICT (decisions 2026-12-08): as the run before last, with the classifier's patch including 15% context around each bay (same tune-data-only recipe, margin 0.15)
- 336 frames, 7056 labeled slot readings, 21 configured slots
- Model: YOLO11 small + slot classifier (classifier-all-tune-m15.pt); inference size 640; overlap threshold 0.4; review threshold 0.7
- Scoring: unknown counts as wrong for R-01, R-02 and R-05; R-07 allows correct or unknown on occluded slots

| Requirement | Measure | Result | Target | Verdict |
| --- | --- | --- | --- | --- |
| R-01 | Per-slot accuracy | 89.2% (6291/7056) | >= 90% | **FAIL** |
| R-02 | Free count within +-1 slots of the truth | 92.6% (311/336 frames) | >= 90% | **PASS** |
| R-05 | Evening / daytime accuracy | 99.0% | >= 90% | PASS |
| R-05 | Rain / daytime accuracy | 103.5% | >= 90% | PASS |
| R-05 | Overall | | | **PASS** |
| R-07 | Occluded slots shown wrong (not unknown) | 2 of 1008 | 0 | **FAIL** |

- Coverage (slots not shown as unknown): 89.8%; accuracy on those: 99.3%
- Occupied slots shown as free (the costly error): 0
- Free count: exact in 81.8% of frames (275/336); tolerance 5% of the counted slots, rounded up; partly hidden slots not counted; mean absolute error 0.35 slots; over-reported in 0 frames; 0 frames skipped (not every counted slot labeled)
- Occluded slots: 400 correct, 606 unknown, 2 wrong (0 shown free while occupied, 2 shown taken while free)
- "Doesn't look empty" check (threshold 0): changed 0 vacant readings to unknown, 0 of them occupied (missed cars caught) and 0 truly vacant. Without it: accuracy 89.2%, occupied shown as free 0
- Slots marked partly hidden in the layout (188, 191, 297), never shown free: 379 readings held as unknown, 24 of them truly occupied (false free prevented) and 355 truly vacant
- Shown as unknown by the review threshold: 342; of those, the raw guess would have been wrong 105 times (47 false free)

| Condition | Rows | Accuracy | Coverage | False free |
| --- | --- | --- | --- | --- |
| daytime | 4872 | 88.5% | 89.2% | 0 |
| evening | 525 | 87.6% | 89.0% | 0 |
| rain | 1659 | 91.6% | 91.8% | 0 |

| True \ shown | occupied | vacant | unknown |
| --- | --- | --- | --- |
| occupied | 3875 | 0 | 238 |
| vacant | 44 | 2416 | 483 |

| Slot | Rows | Accuracy | Unknown | False free |
| --- | --- | --- | --- | --- |
| 604 | 336 | 99.7% | 1 | 0 |
| 605 | 336 | 98.2% | 4 | 0 |
| 606 | 336 | 92.9% | 23 | 0 |
| 187 | 336 | 91.7% | 19 | 0 |
| 188 | 336 | 44.3% | 187 | 0 |
| 189 | 336 | 97.9% | 4 | 0 |
| 190 | 336 | 94.6% | 10 | 0 |
| 191 | 336 | 38.1% | 208 | 0 |
| 192 | 336 | 98.8% | 4 | 0 |
| 193 | 336 | 98.5% | 3 | 0 |
| 221 | 336 | 99.4% | 2 | 0 |
| 222 | 336 | 97.0% | 9 | 0 |
| 223 | 336 | 95.2% | 12 | 0 |
| 224 | 336 | 97.9% | 5 | 0 |
| 225 | 336 | 98.5% | 4 | 0 |
| 262 | 336 | 99.1% | 2 | 0 |
| 263 | 336 | 99.1% | 2 | 0 |
| 297 | 336 | 36.6% | 211 | 0 |
| 298 | 336 | 98.5% | 4 | 0 |
| 299 | 336 | 98.8% | 3 | 0 |
| 300 | 336 | 97.3% | 4 | 0 |

### Accuracy run: 2026-12-08 13:09

- Labels: camera-60/labels.csv, camera-62/labels.csv, camera-64/labels.csv, camera-69/labels.csv, camera-73/labels.csv, camera-78/labels.csv, camera-83/labels.csv --exclude tune/* - Public night reference VERDICT (decisions 2026-12-08): 15% context around each bay; camera 69's bays 69-06 and 69-12 (tree in front) marked partly hidden
- 113 frames, 1571 labeled slot readings, 92 configured slots
- Model: YOLO11 small + slot classifier (classifier-all-tune-m15.pt); inference size 640; overlap threshold 0.4; review threshold 0.7
- Scoring: unknown counts as wrong for R-01, R-02 and R-05; R-07 allows correct or unknown on occluded slots

| Requirement | Measure | Result | Target | Verdict |
| --- | --- | --- | --- | --- |
| R-01 | Per-slot accuracy | 92.3% (1450/1571) | >= 90% | **PASS** |
| R-02 | Free count within +-1/2 slots of the truth | 76.6% (49/64 frames) | >= 90% | **FAIL** |
| R-05 | Evening / daytime accuracy | 97.0% | >= 90% | PASS |
| R-05 | Rain / daytime accuracy | -- | >= 90% | NO DATA |
| R-05 | Overall | | | **INCOMPLETE** |
| R-07 | Occluded slots shown wrong (not unknown) | 1 of 26 | 0 | **FAIL** (small sample: 26 rows) |

- Coverage (slots not shown as unknown): 95.2%; accuracy on those: 96.9%
- Occupied slots shown as free (the costly error): 4
- Free count: exact in 57.8% of frames (37/64); tolerance 5% of the counted slots, rounded up; partly hidden slots not counted; mean absolute error 0.94 slots; over-reported in 1 frames; 49 frames skipped (not every counted slot labeled)
- Occluded slots: 8 correct, 17 unknown, 1 wrong (0 shown free while occupied, 1 shown taken while free)
- "Doesn't look empty" check (threshold 0): changed 0 vacant readings to unknown, 0 of them occupied (missed cars caught) and 0 truly vacant. Without it: accuracy 92.3%, occupied shown as free 4
- Slots marked partly hidden in the layout (camera-69/69-06, camera-69/69-12), never shown free: 16 readings held as unknown, 0 of them truly occupied (false free prevented) and 16 truly vacant
- Shown as unknown by the review threshold: 59; of those, the raw guess would have been wrong 16 times (1 false free)

| Condition | Rows | Accuracy | Coverage | False free |
| --- | --- | --- | --- | --- |
| daytime | 989 | 93.3% | 96.4% | 4 |
| evening | 582 | 90.5% | 93.3% | 0 |

| True \ shown | occupied | vacant | unknown |
| --- | --- | --- | --- |
| occupied | 760 | 4 | 1 |
| vacant | 42 | 690 | 74 |

| Slot | Rows | Accuracy | Unknown | False free |
| --- | --- | --- | --- | --- |
| camera-60/60-01 | 23 | 100.0% | 0 | 0 |
| camera-60/60-02 | 27 | 81.5% | 5 | 0 |
| camera-60/60-03 | 25 | 100.0% | 0 | 0 |
| camera-60/60-04 | 25 | 100.0% | 0 | 0 |
| camera-60/60-05 | 27 | 81.5% | 4 | 0 |
| camera-60/60-06 | 27 | 100.0% | 0 | 0 |
| camera-60/60-07 | 21 | 100.0% | 0 | 0 |
| camera-60/60-08 | 24 | 95.8% | 1 | 0 |
| camera-60/60-09 | 26 | 100.0% | 0 | 0 |
| camera-60/60-10 | 27 | 100.0% | 0 | 0 |
| camera-60/60-11 | 21 | 100.0% | 0 | 0 |
| camera-60/60-12 | 27 | 74.1% | 7 | 0 |
| camera-60/60-13 | 26 | 100.0% | 0 | 0 |
| camera-60/60-14 | 27 | 100.0% | 0 | 0 |
| camera-60/60-15 | 27 | 100.0% | 0 | 0 |
| camera-60/60-16 | 27 | 100.0% | 0 | 0 |
| camera-60/60-17 | 26 | 88.5% | 1 | 0 |
| camera-62/62-01 | 12 | 83.3% | 2 | 0 |
| camera-62/62-02 | 12 | 91.7% | 1 | 0 |
| camera-62/62-03 | 13 | 92.3% | 0 | 0 |
| camera-62/62-04 | 13 | 92.3% | 1 | 0 |
| camera-62/62-05 | 13 | 100.0% | 0 | 0 |
| camera-62/62-06 | 13 | 100.0% | 0 | 0 |
| camera-62/62-07 | 13 | 100.0% | 0 | 0 |
| camera-62/62-08 | 13 | 100.0% | 0 | 0 |
| camera-62/62-09 | 12 | 100.0% | 0 | 0 |
| camera-62/62-10 | 5 | 100.0% | 0 | 0 |
| camera-62/62-11 | 13 | 100.0% | 0 | 0 |
| camera-62/62-12 | 12 | 100.0% | 0 | 0 |
| camera-62/62-13 | 13 | 100.0% | 0 | 0 |
| camera-62/62-14 | 10 | 100.0% | 0 | 0 |
| camera-62/62-15 | 6 | 83.3% | 1 | 0 |
| camera-62/62-16 | 12 | 83.3% | 2 | 0 |
| camera-62/62-17 | 13 | 100.0% | 0 | 0 |
| camera-62/62-18 | 13 | 92.3% | 1 | 0 |
| camera-62/62-19 | 13 | 100.0% | 0 | 0 |
| camera-62/62-20 | 13 | 92.3% | 1 | 0 |
| camera-62/62-21 | 13 | 100.0% | 0 | 0 |
| camera-64/64-01 | 23 | 100.0% | 0 | 0 |
| camera-64/64-02 | 24 | 100.0% | 0 | 0 |
| camera-64/64-03 | 22 | 100.0% | 0 | 0 |
| camera-64/64-04 | 24 | 95.8% | 1 | 0 |
| camera-64/64-05 | 24 | 100.0% | 0 | 0 |
| camera-64/64-06 | 25 | 100.0% | 0 | 0 |
| camera-64/64-07 | 22 | 95.5% | 0 | 0 |
| camera-64/64-08 | 26 | 100.0% | 0 | 0 |
| camera-64/64-09 | 23 | 87.0% | 0 | 0 |
| camera-64/64-10 | 22 | 95.5% | 0 | 0 |
| camera-64/64-11 | 22 | 100.0% | 0 | 0 |
| camera-64/64-12 | 25 | 100.0% | 0 | 0 |
| camera-64/64-13 | 25 | 92.0% | 2 | 0 |
| camera-64/64-14 | 24 | 100.0% | 0 | 0 |
| camera-64/64-16 | 26 | 100.0% | 0 | 0 |
| camera-64/64-17 | 25 | 84.0% | 1 | 0 |
| camera-64/64-18 | 26 | 96.2% | 0 | 0 |
| camera-64/64-19 | 26 | 100.0% | 0 | 0 |
| camera-64/64-20 | 26 | 100.0% | 0 | 0 |
| camera-69/69-01 | 13 | 92.3% | 0 | 1 |
| camera-69/69-02 | 12 | 33.3% | 3 | 1 |
| camera-69/69-03 | 11 | 90.9% | 0 | 0 |
| camera-69/69-04 | 12 | 91.7% | 0 | 0 |
| camera-69/69-05 | 13 | 92.3% | 1 | 0 |
| camera-69/69-06 | 13 | 30.8% | 9 | 0 |
| camera-69/69-07 | 13 | 76.9% | 1 | 0 |
| camera-69/69-08 | 13 | 76.9% | 2 | 1 |
| camera-69/69-09 | 13 | 76.9% | 1 | 1 |
| camera-69/69-10 | 13 | 46.2% | 2 | 0 |
| camera-69/69-11 | 13 | 53.8% | 1 | 0 |
| camera-69/69-12 | 13 | 30.8% | 8 | 0 |
| camera-69/69-13 | 13 | 76.9% | 3 | 0 |
| camera-69/69-14 | 13 | 100.0% | 0 | 0 |
| camera-69/69-15 | 13 | 100.0% | 0 | 0 |
| camera-69/69-16 | 13 | 100.0% | 0 | 0 |
| camera-69/69-17 | 13 | 100.0% | 0 | 0 |
| camera-73/73-01 | 9 | 88.9% | 1 | 0 |
| camera-73/73-02 | 14 | 92.9% | 0 | 0 |
| camera-73/73-03 | 14 | 85.7% | 1 | 0 |
| camera-73/73-04 | 14 | 42.9% | 2 | 0 |
| camera-73/73-05 | 14 | 85.7% | 1 | 0 |
| camera-73/73-06 | 14 | 100.0% | 0 | 0 |
| camera-73/73-07 | 14 | 78.6% | 3 | 0 |
| camera-78/78-01 | 11 | 90.9% | 1 | 0 |
| camera-78/78-02 | 12 | 100.0% | 0 | 0 |
| camera-78/78-03 | 12 | 100.0% | 0 | 0 |
| camera-78/78-04 | 12 | 83.3% | 2 | 0 |
| camera-78/78-05 | 12 | 100.0% | 0 | 0 |
| camera-78/78-06 | 12 | 91.7% | 1 | 0 |
| camera-78/78-07 | 12 | 91.7% | 1 | 0 |
| camera-78/78-08 | 12 | 100.0% | 0 | 0 |
| camera-83/83-01 | 8 | 100.0% | 0 | 0 |
| camera-83/83-02 | 8 | 100.0% | 0 | 0 |
| camera-83/83-03 | 7 | 100.0% | 0 | 0 |

#### Verdicts with context around each bay (2026-12-08)

The two runs above are the verdicts. Same recipe as the verdicts before them, with the classifier's patch widened by 15 % on every side of the bay (decision 2026-12-08; the weights record `"margin": 0.15` and the dashboard warps with it). Camera 69 of NDISPark has its two bays behind a tree (69-06, 69-12) marked partly hidden, as CNR-EXT's three are (decision 2026-12-08), so NDISPark now has 26 partly hidden test readings for R-07.

| | CNR-EXT camera 3 (day, twilight, rain) | NDISPark (day, night) |
| --- | --- | --- |
| R-01 per-slot accuracy | 89.2 % **FAIL** (was 88.3 %) | 92.3 % **PASS** (92.8 % before; 92.0 % for the old weights with camera 69's tree bays marked) |
| R-02 free count within tolerance | **92.6 % PASS** (was 87.5 %; exact 81.8 %) | 76.6 % **FAIL** (exact 57.8 %) |
| R-05 vs daytime | twilight 99.0 %, rain 103.5 % **PASS** | night 97.0 % **PASS** |
| R-07 partly hidden readings wrong | 2 of 1,008, none shown free **FAIL** | 1 of 26, shown taken while free **FAIL** |
| Occupied shown as free | 0 of 7,056 | 4 of 1,571 (none at night) |

A second training run of the same recipe (seed 1, not adopted; chosen in advance to be seed 0) gave CNR-EXT R-01 90.1 %, R-02 93.2 %, R-07 1 wrong, 1 occupied slot shown free; NDISPark 88.7 % / 65.6 %. CNR-EXT's R-02 pass holds across both runs; its R-01 sits at 89-90 %. NDISPark moves by several points between runs (see above), so its R-02 gap is the larger problem: cameras 69 and 73 (dark cars in shade, wet asphalt at night). A third run and the other variants (wider network, longer training, 64 px) were stopped for low memory.

### Accuracy run: 2026-12-08 15:44

- Labels: labels.csv --exclude tune/* - Public reference lot VERDICT (decisions 2026-12-08): context-margin weights; review threshold 0.6 and partly hidden bar 0.90, both chosen by leave-one-tune-day-out cross-validation on the tune days
- 336 frames, 7056 labeled slot readings, 21 configured slots
- Model: YOLO11 small + slot classifier (classifier-all-tune-m15.pt); inference size 640; overlap threshold 0.4; review threshold 0.6
- Scoring: unknown counts as wrong for R-01, R-02 and R-05; R-07 allows correct or unknown on occluded slots

| Requirement | Measure | Result | Target | Verdict |
| --- | --- | --- | --- | --- |
| R-01 | Per-slot accuracy | 90.3% (6373/7056) | >= 90% | **PASS** |
| R-02 | Free count within +-1 slots of the truth | 94.6% (318/336 frames) | >= 90% | **PASS** |
| R-05 | Evening / daytime accuracy | 98.2% | >= 90% | PASS |
| R-05 | Rain / daytime accuracy | 102.0% | >= 90% | PASS |
| R-05 | Overall | | | **PASS** |
| R-07 | Occluded slots shown wrong (not unknown) | 3 of 1008 | 0 | **FAIL** |

- Coverage (slots not shown as unknown): 91.1%; accuracy on those: 99.1%
- Occupied slots shown as free (the costly error): 0
- Free count: exact in 84.5% of frames (284/336); tolerance 5% of the counted slots, rounded up; partly hidden slots not counted; mean absolute error 0.27 slots; over-reported in 0 frames; 0 frames skipped (not every counted slot labeled)
- Occluded slots: 446 correct, 559 unknown, 3 wrong (0 shown free while occupied, 3 shown taken while free)
- "Doesn't look empty" check (threshold 0): changed 0 vacant readings to unknown, 0 of them occupied (missed cars caught) and 0 truly vacant. Without it: accuracy 90.3%, occupied shown as free 0
- Slots marked partly hidden in the layout (188, 191, 297), never shown free: 408 readings held as unknown, 38 of them truly occupied (false free prevented) and 370 truly vacant
- Shown as unknown by the review threshold: 217; of those, the raw guess would have been wrong 77 times (33 false free)

| Condition | Rows | Accuracy | Coverage | False free |
| --- | --- | --- | --- | --- |
| daytime | 4872 | 90.0% | 90.9% | 0 |
| evening | 525 | 88.4% | 90.3% | 0 |
| rain | 1659 | 91.8% | 92.0% | 0 |

| True \ shown | occupied | vacant | unknown |
| --- | --- | --- | --- |
| occupied | 3930 | 0 | 183 |
| vacant | 58 | 2443 | 442 |

| Slot | Rows | Accuracy | Unknown | False free |
| --- | --- | --- | --- | --- |
| 604 | 336 | 99.7% | 1 | 0 |
| 605 | 336 | 99.1% | 1 | 0 |
| 606 | 336 | 94.0% | 19 | 0 |
| 187 | 336 | 93.5% | 9 | 0 |
| 188 | 336 | 49.1% | 170 | 0 |
| 189 | 336 | 98.2% | 2 | 0 |
| 190 | 336 | 96.4% | 3 | 0 |
| 191 | 336 | 44.0% | 188 | 0 |
| 192 | 336 | 99.1% | 3 | 0 |
| 193 | 336 | 98.8% | 2 | 0 |
| 221 | 336 | 99.4% | 1 | 0 |
| 222 | 336 | 97.9% | 5 | 0 |
| 223 | 336 | 96.7% | 5 | 0 |
| 224 | 336 | 97.9% | 4 | 0 |
| 225 | 336 | 98.5% | 4 | 0 |
| 262 | 336 | 99.1% | 2 | 0 |
| 263 | 336 | 99.1% | 1 | 0 |
| 297 | 336 | 39.6% | 201 | 0 |
| 298 | 336 | 99.1% | 2 | 0 |
| 299 | 336 | 99.1% | 2 | 0 |
| 300 | 336 | 98.2% | 0 | 0 |

### Accuracy run: 2026-12-08 15:44

- Labels: camera-60/labels.csv, camera-62/labels.csv, camera-64/labels.csv, camera-69/labels.csv, camera-73/labels.csv, camera-78/labels.csv, camera-83/labels.csv --exclude tune/* - Public night reference VERDICT (decisions 2026-12-08): context-margin weights; review threshold 0.6 and partly hidden bar 0.90 (chosen on CNR-EXT's tune days)
- 113 frames, 1571 labeled slot readings, 92 configured slots
- Model: YOLO11 small + slot classifier (classifier-all-tune-m15.pt); inference size 640; overlap threshold 0.4; review threshold 0.6
- Scoring: unknown counts as wrong for R-01, R-02 and R-05; R-07 allows correct or unknown on occluded slots

| Requirement | Measure | Result | Target | Verdict |
| --- | --- | --- | --- | --- |
| R-01 | Per-slot accuracy | 93.6% (1471/1571) | >= 90% | **PASS** |
| R-02 | Free count within +-1/2 slots of the truth | 81.2% (52/64 frames) | >= 90% | **FAIL** |
| R-05 | Evening / daytime accuracy | 99.1% | >= 90% | PASS |
| R-05 | Rain / daytime accuracy | -- | >= 90% | NO DATA |
| R-05 | Overall | | | **INCOMPLETE** |
| R-07 | Occluded slots shown wrong (not unknown) | 1 of 26 | 0 | **FAIL** (small sample: 26 rows) |

- Coverage (slots not shown as unknown): 96.8%; accuracy on those: 96.7%
- Occupied slots shown as free (the costly error): 4
- Free count: exact in 67.2% of frames (43/64); tolerance 5% of the counted slots, rounded up; partly hidden slots not counted; mean absolute error 0.75 slots; over-reported in 1 frames; 49 frames skipped (not every counted slot labeled)
- Occluded slots: 8 correct, 17 unknown, 1 wrong (0 shown free while occupied, 1 shown taken while free)
- "Doesn't look empty" check (threshold 0): changed 0 vacant readings to unknown, 0 of them occupied (missed cars caught) and 0 truly vacant. Without it: accuracy 93.6%, occupied shown as free 4
- Slots marked partly hidden in the layout (camera-69/69-06, camera-69/69-12), never shown free: 16 readings held as unknown, 0 of them truly occupied (false free prevented) and 16 truly vacant
- Shown as unknown by the review threshold: 34; of those, the raw guess would have been wrong 12 times (1 false free)

| Condition | Rows | Accuracy | Coverage | False free |
| --- | --- | --- | --- | --- |
| daytime | 989 | 93.9% | 97.4% | 4 |
| evening | 582 | 93.1% | 95.9% | 0 |

| True \ shown | occupied | vacant | unknown |
| --- | --- | --- | --- |
| occupied | 760 | 4 | 1 |
| vacant | 46 | 711 | 49 |

| Slot | Rows | Accuracy | Unknown | False free |
| --- | --- | --- | --- | --- |
| camera-60/60-01 | 23 | 100.0% | 0 | 0 |
| camera-60/60-02 | 27 | 96.3% | 1 | 0 |
| camera-60/60-03 | 25 | 100.0% | 0 | 0 |
| camera-60/60-04 | 25 | 100.0% | 0 | 0 |
| camera-60/60-05 | 27 | 81.5% | 4 | 0 |
| camera-60/60-06 | 27 | 100.0% | 0 | 0 |
| camera-60/60-07 | 21 | 100.0% | 0 | 0 |
| camera-60/60-08 | 24 | 95.8% | 1 | 0 |
| camera-60/60-09 | 26 | 100.0% | 0 | 0 |
| camera-60/60-10 | 27 | 100.0% | 0 | 0 |
| camera-60/60-11 | 21 | 100.0% | 0 | 0 |
| camera-60/60-12 | 27 | 96.3% | 1 | 0 |
| camera-60/60-13 | 26 | 100.0% | 0 | 0 |
| camera-60/60-14 | 27 | 100.0% | 0 | 0 |
| camera-60/60-15 | 27 | 100.0% | 0 | 0 |
| camera-60/60-16 | 27 | 100.0% | 0 | 0 |
| camera-60/60-17 | 26 | 88.5% | 1 | 0 |
| camera-62/62-01 | 12 | 83.3% | 0 | 0 |
| camera-62/62-02 | 12 | 100.0% | 0 | 0 |
| camera-62/62-03 | 13 | 92.3% | 0 | 0 |
| camera-62/62-04 | 13 | 92.3% | 1 | 0 |
| camera-62/62-05 | 13 | 100.0% | 0 | 0 |
| camera-62/62-06 | 13 | 100.0% | 0 | 0 |
| camera-62/62-07 | 13 | 100.0% | 0 | 0 |
| camera-62/62-08 | 13 | 100.0% | 0 | 0 |
| camera-62/62-09 | 12 | 100.0% | 0 | 0 |
| camera-62/62-10 | 5 | 100.0% | 0 | 0 |
| camera-62/62-11 | 13 | 100.0% | 0 | 0 |
| camera-62/62-12 | 12 | 100.0% | 0 | 0 |
| camera-62/62-13 | 13 | 100.0% | 0 | 0 |
| camera-62/62-14 | 10 | 100.0% | 0 | 0 |
| camera-62/62-15 | 6 | 83.3% | 1 | 0 |
| camera-62/62-16 | 12 | 83.3% | 2 | 0 |
| camera-62/62-17 | 13 | 100.0% | 0 | 0 |
| camera-62/62-18 | 13 | 100.0% | 0 | 0 |
| camera-62/62-19 | 13 | 100.0% | 0 | 0 |
| camera-62/62-20 | 13 | 92.3% | 1 | 0 |
| camera-62/62-21 | 13 | 100.0% | 0 | 0 |
| camera-64/64-01 | 23 | 100.0% | 0 | 0 |
| camera-64/64-02 | 24 | 100.0% | 0 | 0 |
| camera-64/64-03 | 22 | 100.0% | 0 | 0 |
| camera-64/64-04 | 24 | 95.8% | 0 | 0 |
| camera-64/64-05 | 24 | 100.0% | 0 | 0 |
| camera-64/64-06 | 25 | 100.0% | 0 | 0 |
| camera-64/64-07 | 22 | 95.5% | 0 | 0 |
| camera-64/64-08 | 26 | 100.0% | 0 | 0 |
| camera-64/64-09 | 23 | 87.0% | 0 | 0 |
| camera-64/64-10 | 22 | 95.5% | 0 | 0 |
| camera-64/64-11 | 22 | 100.0% | 0 | 0 |
| camera-64/64-12 | 25 | 100.0% | 0 | 0 |
| camera-64/64-13 | 25 | 96.0% | 1 | 0 |
| camera-64/64-14 | 24 | 100.0% | 0 | 0 |
| camera-64/64-16 | 26 | 100.0% | 0 | 0 |
| camera-64/64-17 | 25 | 84.0% | 1 | 0 |
| camera-64/64-18 | 26 | 96.2% | 0 | 0 |
| camera-64/64-19 | 26 | 100.0% | 0 | 0 |
| camera-64/64-20 | 26 | 100.0% | 0 | 0 |
| camera-69/69-01 | 13 | 92.3% | 0 | 1 |
| camera-69/69-02 | 12 | 33.3% | 3 | 1 |
| camera-69/69-03 | 11 | 90.9% | 0 | 0 |
| camera-69/69-04 | 12 | 91.7% | 0 | 0 |
| camera-69/69-05 | 13 | 100.0% | 0 | 0 |
| camera-69/69-06 | 13 | 30.8% | 9 | 0 |
| camera-69/69-07 | 13 | 76.9% | 1 | 0 |
| camera-69/69-08 | 13 | 92.3% | 0 | 1 |
| camera-69/69-09 | 13 | 76.9% | 1 | 1 |
| camera-69/69-10 | 13 | 46.2% | 2 | 0 |
| camera-69/69-11 | 13 | 53.8% | 1 | 0 |
| camera-69/69-12 | 13 | 30.8% | 8 | 0 |
| camera-69/69-13 | 13 | 84.6% | 2 | 0 |
| camera-69/69-14 | 13 | 100.0% | 0 | 0 |
| camera-69/69-15 | 13 | 100.0% | 0 | 0 |
| camera-69/69-16 | 13 | 100.0% | 0 | 0 |
| camera-69/69-17 | 13 | 100.0% | 0 | 0 |
| camera-73/73-01 | 9 | 88.9% | 1 | 0 |
| camera-73/73-02 | 14 | 92.9% | 0 | 0 |
| camera-73/73-03 | 14 | 85.7% | 1 | 0 |
| camera-73/73-04 | 14 | 50.0% | 1 | 0 |
| camera-73/73-05 | 14 | 85.7% | 1 | 0 |
| camera-73/73-06 | 14 | 100.0% | 0 | 0 |
| camera-73/73-07 | 14 | 85.7% | 2 | 0 |
| camera-78/78-01 | 11 | 90.9% | 1 | 0 |
| camera-78/78-02 | 12 | 100.0% | 0 | 0 |
| camera-78/78-03 | 12 | 100.0% | 0 | 0 |
| camera-78/78-04 | 12 | 100.0% | 0 | 0 |
| camera-78/78-05 | 12 | 100.0% | 0 | 0 |
| camera-78/78-06 | 12 | 91.7% | 1 | 0 |
| camera-78/78-07 | 12 | 91.7% | 0 | 0 |
| camera-78/78-08 | 12 | 100.0% | 0 | 0 |
| camera-83/83-01 | 8 | 100.0% | 0 | 0 |
| camera-83/83-02 | 8 | 100.0% | 0 | 0 |
| camera-83/83-03 | 7 | 100.0% | 0 | 0 |

#### Thresholds from cross-validation, and the verdicts with them (2026-12-08)

**Cross-validation on the tune days only.** For each of camera 3's six tune days, the context-margin recipe was trained without that day (in all nine CNR-EXT cameras), fine-tuned on camera 3's other tune days and used to predict the held-out day, giving out-of-fold readings for all 115 tune frames (345 partly hidden readings). Scanned on those alone: review threshold 0.6-0.8, partly hidden bar 0.8-0.98, classifier-over-detector bar 0.9-1.0 (off). Best with no partly hidden reading wrong: review 0.6, partly hidden bar 0.90 (tune: R-01 89.4 %, R-02 97.4 %, against 88.1 % / 95.7 % at the old 0.7 / 0.95); the classifier-over-detector bar made no difference on CNR-EXT and stays at 0.95. Adopted (decision 2026-12-08); the dashboard's default review threshold is now 0.6.

**Checked once on the test days** for the three context-margin training runs (CNR-EXT R-01 / R-02 / R-07 wrong, old → new thresholds): 89.2 → 90.3 % / 92.6 → 94.6 % / 2 → 3 (the verdict weights); 90.1 → 90.9 % / 93.2 → 93.8 % / 1 → 2; 89.5 → 90.7 % / 88.1 → 90.2 % / 1 → 2. Every run passes R-01 and R-02 on CNR-EXT with them.

The two runs above are the verdicts:

| | CNR-EXT camera 3 (day, twilight, rain) | NDISPark (day, night) |
| --- | --- | --- |
| R-01 per-slot accuracy | **90.3 % PASS** | **93.6 % PASS** |
| R-02 free count within tolerance | **94.6 % PASS** (exact 84.5 %) | 81.2 % **FAIL** (exact 67.2 %) |
| R-05 vs daytime | twilight 98.2 %, rain 102.0 % **PASS** | night 99.1 % **PASS** |
| R-07 partly hidden readings wrong | 3 of 1,008, none shown free **FAIL** | 1 of 26, shown taken while free **FAIL** |
| Occupied shown as free | 0 of 7,056 | 4 of 1,571 (one daytime frame, dark cars in shade; none at night) |

**Other training variants** (one run each, the old 0.7 / 0.95 thresholds; CNR-EXT R-01 / R-02, NDISPark R-01 / R-02): 25 % margin 89.1 / 94.0, 92.8 / 79.7; wider network (32-64-128-128) 88.8 / 87.8, 90.3 / 73.4; 64 px patches 88.8 / 91.7, 91.3 / 70.3; twice the training (20 + 10 epochs, no margin) 90.2 / 92.9, **94.0 / 82.8**. Longer training is the most promising for NDISPark; it was not yet combined with the margin or repeated (stopped for memory, then skipped by the user's choice).

### Accuracy run: 2026-12-18 04:24

- Labels: labels.csv --exclude tune/* - Public reference lot VERDICT (decision 2026-12-18): context-margin weights trained twice as long (20 + 10 epochs); review threshold 0.6, partly hidden bar 0.90
- 336 frames, 7056 labeled slot readings, 21 configured slots
- Model: YOLO11 small + slot classifier (classifier-all-tune-m15-e20.pt); inference size 640; overlap threshold 0.4; review threshold 0.6
- Scoring: unknown counts as wrong for R-01, R-02 and R-05; R-07 allows correct or unknown on occluded slots

| Requirement | Measure | Result | Target | Verdict |
| --- | --- | --- | --- | --- |
| R-01 | Per-slot accuracy | 91.1% (6428/7056) | >= 90% | **PASS** |
| R-02 | Free count within +-1 slots of the truth | 95.2% (320/336 frames) | >= 90% | **PASS** |
| R-05 | Evening / daytime accuracy | 97.1% | >= 90% | PASS |
| R-05 | Rain / daytime accuracy | 101.4% | >= 90% | PASS |
| R-05 | Overall | | | **PASS** |
| R-07 | Occluded slots shown wrong (not unknown) | 3 of 1008 | 0 | **FAIL** |

- Coverage (slots not shown as unknown): 91.7%; accuracy on those: 99.4%
- Occupied slots shown as free (the costly error): 0
- Free count: exact in 88.1% of frames (296/336); tolerance 5% of the counted slots, rounded up; partly hidden slots not counted; mean absolute error 0.20 slots; over-reported in 0 frames; 0 frames skipped (not every counted slot labeled)
- Occluded slots: 469 correct, 536 unknown, 3 wrong (0 shown free while occupied, 3 shown taken while free)
- "Doesn't look empty" check (threshold 0): changed 0 vacant readings to unknown, 0 of them occupied (missed cars caught) and 0 truly vacant. Without it: accuracy 91.1%, occupied shown as free 0
- Slots marked partly hidden in the layout (188, 191, 297), never shown free: 407 readings held as unknown, 32 of them truly occupied (false free prevented) and 375 truly vacant
- Shown as unknown by the review threshold: 179; of those, the raw guess would have been wrong 65 times (36 false free)

| Condition | Rows | Accuracy | Coverage | False free |
| --- | --- | --- | --- | --- |
| daytime | 4872 | 91.0% | 91.5% | 0 |
| evening | 525 | 88.4% | 90.1% | 0 |
| rain | 1659 | 92.3% | 92.6% | 0 |

| True \ shown | occupied | vacant | unknown |
| --- | --- | --- | --- |
| occupied | 3963 | 0 | 150 |
| vacant | 42 | 2465 | 436 |

| Slot | Rows | Accuracy | Unknown | False free |
| --- | --- | --- | --- | --- |
| 604 | 336 | 99.7% | 1 | 0 |
| 605 | 336 | 99.4% | 0 | 0 |
| 606 | 336 | 94.6% | 17 | 0 |
| 187 | 336 | 95.2% | 8 | 0 |
| 188 | 336 | 52.1% | 161 | 0 |
| 189 | 336 | 99.1% | 3 | 0 |
| 190 | 336 | 96.4% | 5 | 0 |
| 191 | 336 | 46.1% | 181 | 0 |
| 192 | 336 | 99.1% | 3 | 0 |
| 193 | 336 | 99.1% | 0 | 0 |
| 221 | 336 | 100.0% | 0 | 0 |
| 222 | 336 | 99.7% | 0 | 0 |
| 223 | 336 | 96.4% | 3 | 0 |
| 224 | 336 | 99.1% | 2 | 0 |
| 225 | 336 | 99.1% | 2 | 0 |
| 262 | 336 | 99.4% | 2 | 0 |
| 263 | 336 | 99.7% | 1 | 0 |
| 297 | 336 | 41.4% | 194 | 0 |
| 298 | 336 | 99.4% | 0 | 0 |
| 299 | 336 | 99.4% | 1 | 0 |
| 300 | 336 | 98.5% | 2 | 0 |

### Accuracy run: 2026-12-18 04:24

- Labels: camera-60/labels.csv, camera-62/labels.csv, camera-64/labels.csv, camera-69/labels.csv, camera-73/labels.csv, camera-78/labels.csv, camera-83/labels.csv --exclude tune/* - Public night reference VERDICT (decision 2026-12-18): context-margin weights trained twice as long (20 + 10 epochs); review threshold 0.6, partly hidden bar 0.90
- 113 frames, 1571 labeled slot readings, 92 configured slots
- Model: YOLO11 small + slot classifier (classifier-all-tune-m15-e20.pt); inference size 640; overlap threshold 0.4; review threshold 0.6
- Scoring: unknown counts as wrong for R-01, R-02 and R-05; R-07 allows correct or unknown on occluded slots

| Requirement | Measure | Result | Target | Verdict |
| --- | --- | --- | --- | --- |
| R-01 | Per-slot accuracy | 94.8% (1490/1571) | >= 90% | **PASS** |
| R-02 | Free count within +-1/2 slots of the truth | 89.1% (57/64 frames) | >= 90% | **FAIL** |
| R-05 | Evening / daytime accuracy | 100.0% | >= 90% | PASS |
| R-05 | Rain / daytime accuracy | -- | >= 90% | NO DATA |
| R-05 | Overall | | | **INCOMPLETE** |
| R-07 | Occluded slots shown wrong (not unknown) | 1 of 26 | 0 | **FAIL** (small sample: 26 rows) |

- Coverage (slots not shown as unknown): 97.1%; accuracy on those: 97.7%
- Occupied slots shown as free (the costly error): 3
- Free count: exact in 71.9% of frames (46/64); tolerance 5% of the counted slots, rounded up; partly hidden slots not counted; mean absolute error 0.53 slots; over-reported in 1 frames; 49 frames skipped (not every counted slot labeled)
- Occluded slots: 8 correct, 17 unknown, 1 wrong (0 shown free while occupied, 1 shown taken while free)
- "Doesn't look empty" check (threshold 0): changed 0 vacant readings to unknown, 0 of them occupied (missed cars caught) and 0 truly vacant. Without it: accuracy 94.8%, occupied shown as free 3
- Slots marked partly hidden in the layout (camera-69/69-06, camera-69/69-12), never shown free: 16 readings held as unknown, 0 of them truly occupied (false free prevented) and 16 truly vacant
- Shown as unknown by the review threshold: 30; of those, the raw guess would have been wrong 10 times (0 false free)

| Condition | Rows | Accuracy | Coverage | False free |
| --- | --- | --- | --- | --- |
| daytime | 989 | 94.8% | 97.3% | 3 |
| evening | 582 | 94.8% | 96.7% | 0 |

| True \ shown | occupied | vacant | unknown |
| --- | --- | --- | --- |
| occupied | 760 | 3 | 2 |
| vacant | 32 | 730 | 44 |

| Slot | Rows | Accuracy | Unknown | False free |
| --- | --- | --- | --- | --- |
| camera-60/60-01 | 23 | 100.0% | 0 | 0 |
| camera-60/60-02 | 27 | 100.0% | 0 | 0 |
| camera-60/60-03 | 25 | 100.0% | 0 | 0 |
| camera-60/60-04 | 25 | 100.0% | 0 | 0 |
| camera-60/60-05 | 27 | 88.9% | 3 | 0 |
| camera-60/60-06 | 27 | 100.0% | 0 | 0 |
| camera-60/60-07 | 21 | 100.0% | 0 | 0 |
| camera-60/60-08 | 24 | 100.0% | 0 | 0 |
| camera-60/60-09 | 26 | 100.0% | 0 | 0 |
| camera-60/60-10 | 27 | 100.0% | 0 | 0 |
| camera-60/60-11 | 21 | 100.0% | 0 | 0 |
| camera-60/60-12 | 27 | 100.0% | 0 | 0 |
| camera-60/60-13 | 26 | 100.0% | 0 | 0 |
| camera-60/60-14 | 27 | 100.0% | 0 | 0 |
| camera-60/60-15 | 27 | 100.0% | 0 | 0 |
| camera-60/60-16 | 27 | 100.0% | 0 | 0 |
| camera-60/60-17 | 26 | 88.5% | 2 | 0 |
| camera-62/62-01 | 12 | 91.7% | 0 | 0 |
| camera-62/62-02 | 12 | 100.0% | 0 | 0 |
| camera-62/62-03 | 13 | 92.3% | 0 | 0 |
| camera-62/62-04 | 13 | 92.3% | 1 | 0 |
| camera-62/62-05 | 13 | 100.0% | 0 | 0 |
| camera-62/62-06 | 13 | 100.0% | 0 | 0 |
| camera-62/62-07 | 13 | 100.0% | 0 | 0 |
| camera-62/62-08 | 13 | 100.0% | 0 | 0 |
| camera-62/62-09 | 12 | 100.0% | 0 | 0 |
| camera-62/62-10 | 5 | 100.0% | 0 | 0 |
| camera-62/62-11 | 13 | 100.0% | 0 | 0 |
| camera-62/62-12 | 12 | 100.0% | 0 | 0 |
| camera-62/62-13 | 13 | 100.0% | 0 | 0 |
| camera-62/62-14 | 10 | 100.0% | 0 | 0 |
| camera-62/62-15 | 6 | 83.3% | 1 | 0 |
| camera-62/62-16 | 12 | 83.3% | 2 | 0 |
| camera-62/62-17 | 13 | 100.0% | 0 | 0 |
| camera-62/62-18 | 13 | 100.0% | 0 | 0 |
| camera-62/62-19 | 13 | 100.0% | 0 | 0 |
| camera-62/62-20 | 13 | 100.0% | 0 | 0 |
| camera-62/62-21 | 13 | 100.0% | 0 | 0 |
| camera-64/64-01 | 23 | 100.0% | 0 | 0 |
| camera-64/64-02 | 24 | 100.0% | 0 | 0 |
| camera-64/64-03 | 22 | 100.0% | 0 | 0 |
| camera-64/64-04 | 24 | 100.0% | 0 | 0 |
| camera-64/64-05 | 24 | 100.0% | 0 | 0 |
| camera-64/64-06 | 25 | 100.0% | 0 | 0 |
| camera-64/64-07 | 22 | 95.5% | 0 | 0 |
| camera-64/64-08 | 26 | 100.0% | 0 | 0 |
| camera-64/64-09 | 23 | 87.0% | 2 | 0 |
| camera-64/64-10 | 22 | 95.5% | 0 | 0 |
| camera-64/64-11 | 22 | 100.0% | 0 | 0 |
| camera-64/64-12 | 25 | 100.0% | 0 | 0 |
| camera-64/64-13 | 25 | 100.0% | 0 | 0 |
| camera-64/64-14 | 24 | 100.0% | 0 | 0 |
| camera-64/64-16 | 26 | 100.0% | 0 | 0 |
| camera-64/64-17 | 25 | 84.0% | 1 | 0 |
| camera-64/64-18 | 26 | 100.0% | 0 | 0 |
| camera-64/64-19 | 26 | 100.0% | 0 | 0 |
| camera-64/64-20 | 26 | 100.0% | 0 | 0 |
| camera-69/69-01 | 13 | 92.3% | 0 | 1 |
| camera-69/69-02 | 12 | 41.7% | 3 | 1 |
| camera-69/69-03 | 11 | 90.9% | 0 | 0 |
| camera-69/69-04 | 12 | 91.7% | 0 | 0 |
| camera-69/69-05 | 13 | 100.0% | 0 | 0 |
| camera-69/69-06 | 13 | 30.8% | 9 | 0 |
| camera-69/69-07 | 13 | 84.6% | 0 | 0 |
| camera-69/69-08 | 13 | 76.9% | 2 | 1 |
| camera-69/69-09 | 13 | 84.6% | 1 | 0 |
| camera-69/69-10 | 13 | 61.5% | 2 | 0 |
| camera-69/69-11 | 13 | 53.8% | 1 | 0 |
| camera-69/69-12 | 13 | 30.8% | 8 | 0 |
| camera-69/69-13 | 13 | 100.0% | 0 | 0 |
| camera-69/69-14 | 13 | 100.0% | 0 | 0 |
| camera-69/69-15 | 13 | 100.0% | 0 | 0 |
| camera-69/69-16 | 13 | 100.0% | 0 | 0 |
| camera-69/69-17 | 13 | 100.0% | 0 | 0 |
| camera-73/73-01 | 9 | 100.0% | 0 | 0 |
| camera-73/73-02 | 14 | 100.0% | 0 | 0 |
| camera-73/73-03 | 14 | 92.9% | 0 | 0 |
| camera-73/73-04 | 14 | 50.0% | 3 | 0 |
| camera-73/73-05 | 14 | 92.9% | 1 | 0 |
| camera-73/73-06 | 14 | 100.0% | 0 | 0 |
| camera-73/73-07 | 14 | 78.6% | 2 | 0 |
| camera-78/78-01 | 11 | 100.0% | 0 | 0 |
| camera-78/78-02 | 12 | 100.0% | 0 | 0 |
| camera-78/78-03 | 12 | 100.0% | 0 | 0 |
| camera-78/78-04 | 12 | 100.0% | 0 | 0 |
| camera-78/78-05 | 12 | 100.0% | 0 | 0 |
| camera-78/78-06 | 12 | 91.7% | 1 | 0 |
| camera-78/78-07 | 12 | 91.7% | 1 | 0 |
| camera-78/78-08 | 12 | 100.0% | 0 | 0 |
| camera-83/83-01 | 8 | 100.0% | 0 | 0 |
| camera-83/83-02 | 8 | 100.0% | 0 | 0 |
| camera-83/83-03 | 7 | 100.0% | 0 | 0 |

#### Twice the training with the context margin, and the verdicts with it (2026-12-18)

**Recipe.** The same tune-only data and 15 % context as the 2026-12-08 verdict weights, trained for 20 epochs instead of 10 and fine-tuned per reference for 10 instead of 5. Three training runs of each recipe, test days, review threshold 0.6 and partly hidden bar 0.90; mean (range):

| Recipe | CNR-EXT R-01 | CNR-EXT R-02 | CNR-EXT R-07 wrong | NDISPark R-01 | NDISPark R-02 |
| --- | --- | --- | --- | --- | --- |
| Context, 10 + 5 epochs (the 2026-12-08 verdict) | 90.6 (90.3-90.9) | 92.9 (90.2-94.6) | 3, 2, 2 | 92.0 (89.6-93.6) | 76.6 (68.8-81.2) |
| No context, 20 + 10 epochs | 90.6 (90.4-91.0) | 92.9 (91.1-93.8) | 4, 5, 5 | 94.5 (93.6-95.2) | 85.4 (76.6-90.6) |
| **Context, 20 + 10 epochs (adopted)** | 91.2 (91.1-91.3) | 95.1 (93.5-96.7) | 3, 21, 7 | 94.4 (93.3-95.2) | 87.0 (82.8-89.1) |

The two runs above are the verdicts, with the seed-0 weights as for the earlier recipes:

| | CNR-EXT camera 3 (day, twilight, rain) | NDISPark (day, night) |
| --- | --- | --- |
| R-01 per-slot accuracy | **91.1 % PASS** (was 90.3) | **94.8 % PASS** (was 93.6) |
| R-02 free count within tolerance | **95.2 % PASS** (was 94.6; exact 88.1 %) | 89.1 % **FAIL** (was 81.2; exact 71.9 %); 57 of 64 frames, 58 needed |
| R-05 vs daytime | twilight 97.1 %, rain 101.4 % **PASS** | night 100.0 % **PASS** |
| R-07 partly hidden readings wrong | 3 of 1,008, none shown free **FAIL** | 1 of 26, shown taken while free **FAIL** |
| Occupied shown as free | 0 of 7,056 | 3 of 1,571 (one daytime frame, dark cars in shade; none at night) |

**Partly hidden bar, re-checked on the tune days only.** Leave-one-tune-day-out cross-validation of this recipe (115 tune frames, 345 partly hidden readings), seeds 0 and 1, with the rule used on 2026-12-08: the best R-01 with no partly hidden reading wrong. Review threshold 0.6; R-01 / partly hidden readings wrong:

| Bar | 0.80 | 0.85 | 0.90 | 0.95 |
| --- | --- | --- | --- | --- |
| Seed 0 | 90.1 % / 0 | 90.0 % / 0 | 89.5 % / 0 | 88.9 % / 0 |
| Seed 1 | 91.1 % / 3 | 90.7 % / 1 | 90.5 % / 0 | 89.9 % / 0 |

0.90 is the lowest bar with none wrong in both runs, so it stays; seed 0 alone would have allowed 0.80. Review threshold 0.6 is also still the best in both.

**Limits.**

- The recipe was adopted after its test results were seen, so the gain over the old recipe is somewhat optimistic. The tune-day cross-validation doesn't show a gain on CNR-EXT: R-01 89.5 % and 90.5 % against 89.4 % before, R-02 93.9 % in both against 97.4 %. The gain is clearest on NDISPark, which has no cross-validation.
- The tune days didn't warn about seed 1's 21 wrong partly hidden readings on the test days (0 of 345 on the tune days). 20 of those 21, 6 of seed 2's 7 and all 3 of the verdict's are slot 297, free behind a tree and shown taken. The verdict's 3 depend on the training run.
- NDISPark's R-02 misses are now 6 of camera 69's 9 scored frames and 1 of camera 73's 9; the other five cameras have none.

#### Partial-shadow augmentation (2026-12-18, exploratory, not adopted)

Aimed at NDISPark camera 69's misses (dark cars in tree shade), whose tune split is one frame, so nothing could be tuned on that camera. A soft-edged shadow, 25-75 % as bright, across part of the patch on 40 % of each training batch, on top of the usual augmentation; otherwise the adopted recipe (context 0.15, 20 + 10 epochs), seeds 0-2. How it would be judged was fixed before the runs: first views and days not used as verdicts, then CNR-EXT's tune-day cross-validation; NDISPark reported, not used for choosing.

Mean of three runs, adopted recipe → with shadow:

| Check | R-01 | R-02 | Occupied shown free |
| --- | --- | --- | --- |
| ACPDS test views (never trained on), shared model | 81.5 → 82.1 % | 22.2 → 23.4 % | 22 → 23 |
| CNR-EXT cameras 1, 2, 4-9 on test days, shared model | 95.7 → 95.8 % | 90.1 → 90.5 % | 868 → 896 |
| CNR-EXT camera 3, tune-day cross-validation (seeds 0 and 1) | 90.0 → 89.7 % | 93.9 → 94.0 % | 2 → 2.5 |

Reported only (test days, three runs): CNR-EXT R-01 91.2 → 91.7 %, R-02 95.1 → 97.3 %, partly hidden readings wrong 3, 21, 7 → 10, 10, 2; NDISPark R-01 94.4 → 94.7 %, R-02 87.0 → 85.9 % (92.2, 85.9, 79.7 %).

No check moves beyond the run-to-run noise, the tune days show no gain, and NDISPark's R-02, the reason for trying it, is slightly lower on average, so the verdict weights stay. The cross-validation also gives no reason to move the partly hidden bar (0.90). NDISPark's R-02 gap sits on one camera with a single tune frame; more labeled tune frames from that camera, not a general training change, is what would test a fix.

#### The 2026-12-18 readings under the new R-07 rule (2026-12-25)

R-07 now passes when no occluded slot is shown free while occupied and at most 5 % of the occluded readings are shown taken while free (decision 2026-12-25). The rule was loosened after these results were known; the runs above keep the verdicts of the strict rule they were scored with. The readings themselves are unchanged (NDISPark was re-run and gave the same numbers; CNR-EXT's are taken from its 2026-12-18 run):

| | Occluded readings | Shown free while occupied | Shown taken while free | New rule |
| --- | --- | --- | --- | --- |
| CNR-EXT camera 3 | 1,008 | 0 | 3 (0.3 %) | pass |
| NDISPark | 26 | 0 | 1 (3.8 %) | pass (small sample) |

This doesn't make R-07 met. All of these readings are on slots marked partly hidden in the layout, which are never shown free, so they can't fail the first half. That needs partly hidden readings on unmarked slots, which the unused NDISPark night frames are being labeled for.

### Accuracy run: 2026-12-25 02:51

- Labels: night-60/labels.csv, night-64/labels.csv, night-69/labels.csv, night-73/labels.csv, night-78/labels.csv, night-83/labels.csv - Public night reference, 117 unused NDISPark frames labeled by hand, scored once with the setup fixed on 2026-12-25
- 117 frames, 1517 labeled slot readings, 71 configured slots
- Model: YOLO11 small + slot classifier (classifier-all-tune-m15-e20.pt); inference size 640; overlap threshold 0.4; review threshold 0.6
- Scoring: unknown counts as wrong for R-01, R-02 and R-05; R-07 allows no occluded slot shown free while occupied, and at most 5% of occluded readings shown taken while free

| Requirement | Measure | Result | Target | Verdict |
| --- | --- | --- | --- | --- |
| R-01 | Per-slot accuracy | 87.1% (1321/1517) | >= 90% | **FAIL** |
| R-02 | Free count within +-1 slots of the truth | 66.7% (78/117 frames) | >= 90% | **FAIL** |
| R-05 | Evening / daytime accuracy | -- | >= 90% | NO DATA |
| R-05 | Rain / daytime accuracy | -- | >= 90% | NO DATA |
| R-05 | Overall | | | **NO DATA** |
| R-07 | Occluded, shown free while occupied | 0 of 48 | 0 | |
| R-07 | Occluded, shown taken while free | 0 of 48 (0.0%) | <= 5% | |
| R-07 | Overall | | | **PASS** |

- Coverage (slots not shown as unknown): 92.7%; accuracy on those: 94.0%
- Occupied slots shown as free (the costly error): 0
- Free count: exact in 29.1% of frames (34/117); tolerance 5% of the counted slots, rounded up; partly hidden slots not counted; mean absolute error 1.32 slots; over-reported in 0 frames; 0 frames skipped (not every counted slot labeled)
- Occluded slots: 12 correct, 36 unknown, 0 shown free while occupied, 0 shown taken while free. On slots not marked partly hidden in the layout (marked ones are never shown free): 10 readings, 0 shown free while occupied, 0 shown taken while free
- "Doesn't look empty" check (threshold 0): changed 0 vacant readings to unknown, 0 of them occupied (missed cars caught) and 0 truly vacant. Without it: accuracy 87.1%, occupied shown as free 0
- Slots marked partly hidden in the layout (night-69/69-06, night-69/69-12), never shown free: 36 readings held as unknown, 0 of them truly occupied (false free prevented) and 36 truly vacant
- Shown as unknown by the review threshold: 75; of those, the raw guess would have been wrong 24 times (4 false free)

| Condition | Rows | Accuracy | Coverage | False free |
| --- | --- | --- | --- | --- |
| evening | 1517 | 87.1% | 92.7% | 0 |

| True \ shown | occupied | vacant | unknown |
| --- | --- | --- | --- |
| occupied | 409 | 0 | 5 |
| vacant | 85 | 912 | 106 |

| Slot | Rows | Accuracy | Unknown | False free |
| --- | --- | --- | --- | --- |
| night-60/60-01 | 18 | 88.9% | 1 | 0 |
| night-60/60-02 | 18 | 72.2% | 5 | 0 |
| night-60/60-03 | 18 | 77.8% | 1 | 0 |
| night-60/60-04 | 18 | 94.4% | 0 | 0 |
| night-60/60-05 | 18 | 88.9% | 0 | 0 |
| night-60/60-06 | 18 | 100.0% | 0 | 0 |
| night-60/60-07 | 18 | 88.9% | 1 | 0 |
| night-60/60-08 | 18 | 77.8% | 0 | 0 |
| night-60/60-09 | 18 | 83.3% | 0 | 0 |
| night-60/60-10 | 18 | 88.9% | 2 | 0 |
| night-60/60-11 | 18 | 94.4% | 1 | 0 |
| night-60/60-12 | 18 | 100.0% | 0 | 0 |
| night-60/60-13 | 18 | 88.9% | 0 | 0 |
| night-60/60-14 | 18 | 100.0% | 0 | 0 |
| night-60/60-15 | 18 | 100.0% | 0 | 0 |
| night-60/60-16 | 18 | 83.3% | 3 | 0 |
| night-60/60-17 | 18 | 83.3% | 3 | 0 |
| night-64/64-01 | 31 | 83.9% | 1 | 0 |
| night-64/64-02 | 31 | 67.7% | 4 | 0 |
| night-64/64-03 | 31 | 93.5% | 1 | 0 |
| night-64/64-04 | 31 | 74.2% | 4 | 0 |
| night-64/64-05 | 31 | 90.3% | 2 | 0 |
| night-64/64-06 | 31 | 96.8% | 0 | 0 |
| night-64/64-07 | 31 | 100.0% | 0 | 0 |
| night-64/64-08 | 31 | 100.0% | 0 | 0 |
| night-64/64-09 | 31 | 100.0% | 0 | 0 |
| night-64/64-10 | 31 | 93.5% | 0 | 0 |
| night-64/64-11 | 31 | 77.4% | 3 | 0 |
| night-64/64-12 | 31 | 83.9% | 3 | 0 |
| night-64/64-13 | 31 | 87.1% | 2 | 0 |
| night-64/64-14 | 31 | 87.1% | 2 | 0 |
| night-64/64-16 | 31 | 100.0% | 0 | 0 |
| night-64/64-17 | 31 | 100.0% | 0 | 0 |
| night-64/64-18 | 31 | 100.0% | 0 | 0 |
| night-64/64-19 | 31 | 100.0% | 0 | 0 |
| night-64/64-20 | 31 | 100.0% | 0 | 0 |
| night-69/69-01 | 19 | 100.0% | 0 | 0 |
| night-69/69-02 | 19 | 100.0% | 0 | 0 |
| night-69/69-03 | 19 | 94.7% | 1 | 0 |
| night-69/69-04 | 19 | 84.2% | 0 | 0 |
| night-69/69-05 | 19 | 100.0% | 0 | 0 |
| night-69/69-06 | 19 | 5.3% | 18 | 0 |
| night-69/69-07 | 19 | 100.0% | 0 | 0 |
| night-69/69-08 | 19 | 68.4% | 2 | 0 |
| night-69/69-09 | 19 | 78.9% | 3 | 0 |
| night-69/69-10 | 19 | 78.9% | 3 | 0 |
| night-69/69-11 | 19 | 52.6% | 5 | 0 |
| night-69/69-12 | 19 | 5.3% | 18 | 0 |
| night-69/69-13 | 19 | 78.9% | 3 | 0 |
| night-69/69-14 | 19 | 100.0% | 0 | 0 |
| night-69/69-15 | 19 | 100.0% | 0 | 0 |
| night-69/69-16 | 19 | 84.2% | 3 | 0 |
| night-69/69-17 | 19 | 100.0% | 0 | 0 |
| night-73/73-01 | 18 | 100.0% | 0 | 0 |
| night-73/73-02 | 18 | 88.9% | 2 | 0 |
| night-73/73-03 | 18 | 100.0% | 0 | 0 |
| night-73/73-04 | 18 | 77.8% | 3 | 0 |
| night-73/73-05 | 18 | 100.0% | 0 | 0 |
| night-73/73-06 | 18 | 100.0% | 0 | 0 |
| night-73/73-07 | 18 | 77.8% | 3 | 0 |
| night-78/78-01 | 16 | 87.5% | 1 | 0 |
| night-78/78-02 | 16 | 75.0% | 0 | 0 |
| night-78/78-03 | 16 | 87.5% | 0 | 0 |
| night-78/78-04 | 16 | 87.5% | 2 | 0 |
| night-78/78-05 | 16 | 81.2% | 1 | 0 |
| night-78/78-06 | 16 | 100.0% | 0 | 0 |
| night-78/78-07 | 16 | 93.8% | 1 | 0 |
| night-78/78-08 | 16 | 81.2% | 0 | 0 |
| night-83/83-01 | 15 | 80.0% | 2 | 0 |
| night-83/83-02 | 15 | 86.7% | 0 | 0 |
| night-83/83-03 | 15 | 40.0% | 1 | 0 |

### Accuracy run: 2026-12-25 02:52

- Labels: camera-60/labels.csv, camera-62/labels.csv, camera-64/labels.csv, camera-69/labels.csv, camera-73/labels.csv, camera-78/labels.csv, camera-83/labels.csv, night-60/labels.csv, night-64/labels.csv, night-69/labels.csv, night-73/labels.csv, night-78/labels.csv, night-83/labels.csv --exclude tune/* - The same frames together with the 2026-12-18 NDISPark test frames
- 230 frames, 3088 labeled slot readings, 163 configured slots
- Model: YOLO11 small + slot classifier (classifier-all-tune-m15-e20.pt); inference size 640; overlap threshold 0.4; review threshold 0.6
- Scoring: unknown counts as wrong for R-01, R-02 and R-05; R-07 allows no occluded slot shown free while occupied, and at most 5% of occluded readings shown taken while free

| Requirement | Measure | Result | Target | Verdict |
| --- | --- | --- | --- | --- |
| R-01 | Per-slot accuracy | 91.0% (2811/3088) | >= 90% | **PASS** |
| R-02 | Free count within +-1/2 slots of the truth | 74.6% (135/181 frames) | >= 90% | **FAIL** |
| R-05 | Evening / daytime accuracy | 94.1% | >= 90% | PASS |
| R-05 | Rain / daytime accuracy | -- | >= 90% | NO DATA |
| R-05 | Overall | | | **INCOMPLETE** |
| R-07 | Occluded, shown free while occupied | 0 of 74 | 0 | |
| R-07 | Occluded, shown taken while free | 1 of 74 (1.4%) | <= 5% | |
| R-07 | Overall | | | **PASS** |

- Coverage (slots not shown as unknown): 94.9%; accuracy on those: 95.9%
- Occupied slots shown as free (the costly error): 3
- Free count: exact in 44.2% of frames (80/181); tolerance 5% of the counted slots, rounded up; partly hidden slots not counted; mean absolute error 1.04 slots; over-reported in 1 frames; 49 frames skipped (not every counted slot labeled)
- Occluded slots: 20 correct, 53 unknown, 0 shown free while occupied, 1 shown taken while free. On slots not marked partly hidden in the layout (marked ones are never shown free): 10 readings, 0 shown free while occupied, 0 shown taken while free
- "Doesn't look empty" check (threshold 0): changed 0 vacant readings to unknown, 0 of them occupied (missed cars caught) and 0 truly vacant. Without it: accuracy 91.0%, occupied shown as free 3
- Slots marked partly hidden in the layout (camera-69/69-06, camera-69/69-12, night-69/69-06, night-69/69-12), never shown free: 52 readings held as unknown, 0 of them truly occupied (false free prevented) and 52 truly vacant
- Shown as unknown by the review threshold: 105; of those, the raw guess would have been wrong 34 times (4 false free)

| Condition | Rows | Accuracy | Coverage | False free |
| --- | --- | --- | --- | --- |
| daytime | 989 | 94.8% | 97.3% | 3 |
| evening | 2099 | 89.2% | 93.8% | 0 |

| True \ shown | occupied | vacant | unknown |
| --- | --- | --- | --- |
| occupied | 1169 | 3 | 7 |
| vacant | 117 | 1642 | 150 |

| Slot | Rows | Accuracy | Unknown | False free |
| --- | --- | --- | --- | --- |
| camera-60/60-01 | 23 | 100.0% | 0 | 0 |
| camera-60/60-02 | 27 | 100.0% | 0 | 0 |
| camera-60/60-03 | 25 | 100.0% | 0 | 0 |
| camera-60/60-04 | 25 | 100.0% | 0 | 0 |
| camera-60/60-05 | 27 | 88.9% | 3 | 0 |
| camera-60/60-06 | 27 | 100.0% | 0 | 0 |
| camera-60/60-07 | 21 | 100.0% | 0 | 0 |
| camera-60/60-08 | 24 | 100.0% | 0 | 0 |
| camera-60/60-09 | 26 | 100.0% | 0 | 0 |
| camera-60/60-10 | 27 | 100.0% | 0 | 0 |
| camera-60/60-11 | 21 | 100.0% | 0 | 0 |
| camera-60/60-12 | 27 | 100.0% | 0 | 0 |
| camera-60/60-13 | 26 | 100.0% | 0 | 0 |
| camera-60/60-14 | 27 | 100.0% | 0 | 0 |
| camera-60/60-15 | 27 | 100.0% | 0 | 0 |
| camera-60/60-16 | 27 | 100.0% | 0 | 0 |
| camera-60/60-17 | 26 | 88.5% | 2 | 0 |
| camera-62/62-01 | 12 | 91.7% | 0 | 0 |
| camera-62/62-02 | 12 | 100.0% | 0 | 0 |
| camera-62/62-03 | 13 | 92.3% | 0 | 0 |
| camera-62/62-04 | 13 | 92.3% | 1 | 0 |
| camera-62/62-05 | 13 | 100.0% | 0 | 0 |
| camera-62/62-06 | 13 | 100.0% | 0 | 0 |
| camera-62/62-07 | 13 | 100.0% | 0 | 0 |
| camera-62/62-08 | 13 | 100.0% | 0 | 0 |
| camera-62/62-09 | 12 | 100.0% | 0 | 0 |
| camera-62/62-10 | 5 | 100.0% | 0 | 0 |
| camera-62/62-11 | 13 | 100.0% | 0 | 0 |
| camera-62/62-12 | 12 | 100.0% | 0 | 0 |
| camera-62/62-13 | 13 | 100.0% | 0 | 0 |
| camera-62/62-14 | 10 | 100.0% | 0 | 0 |
| camera-62/62-15 | 6 | 83.3% | 1 | 0 |
| camera-62/62-16 | 12 | 83.3% | 2 | 0 |
| camera-62/62-17 | 13 | 100.0% | 0 | 0 |
| camera-62/62-18 | 13 | 100.0% | 0 | 0 |
| camera-62/62-19 | 13 | 100.0% | 0 | 0 |
| camera-62/62-20 | 13 | 100.0% | 0 | 0 |
| camera-62/62-21 | 13 | 100.0% | 0 | 0 |
| camera-64/64-01 | 23 | 100.0% | 0 | 0 |
| camera-64/64-02 | 24 | 100.0% | 0 | 0 |
| camera-64/64-03 | 22 | 100.0% | 0 | 0 |
| camera-64/64-04 | 24 | 100.0% | 0 | 0 |
| camera-64/64-05 | 24 | 100.0% | 0 | 0 |
| camera-64/64-06 | 25 | 100.0% | 0 | 0 |
| camera-64/64-07 | 22 | 95.5% | 0 | 0 |
| camera-64/64-08 | 26 | 100.0% | 0 | 0 |
| camera-64/64-09 | 23 | 87.0% | 2 | 0 |
| camera-64/64-10 | 22 | 95.5% | 0 | 0 |
| camera-64/64-11 | 22 | 100.0% | 0 | 0 |
| camera-64/64-12 | 25 | 100.0% | 0 | 0 |
| camera-64/64-13 | 25 | 100.0% | 0 | 0 |
| camera-64/64-14 | 24 | 100.0% | 0 | 0 |
| camera-64/64-16 | 26 | 100.0% | 0 | 0 |
| camera-64/64-17 | 25 | 84.0% | 1 | 0 |
| camera-64/64-18 | 26 | 100.0% | 0 | 0 |
| camera-64/64-19 | 26 | 100.0% | 0 | 0 |
| camera-64/64-20 | 26 | 100.0% | 0 | 0 |
| camera-69/69-01 | 13 | 92.3% | 0 | 1 |
| camera-69/69-02 | 12 | 41.7% | 3 | 1 |
| camera-69/69-03 | 11 | 90.9% | 0 | 0 |
| camera-69/69-04 | 12 | 91.7% | 0 | 0 |
| camera-69/69-05 | 13 | 100.0% | 0 | 0 |
| camera-69/69-06 | 13 | 30.8% | 9 | 0 |
| camera-69/69-07 | 13 | 84.6% | 0 | 0 |
| camera-69/69-08 | 13 | 76.9% | 2 | 1 |
| camera-69/69-09 | 13 | 84.6% | 1 | 0 |
| camera-69/69-10 | 13 | 61.5% | 2 | 0 |
| camera-69/69-11 | 13 | 53.8% | 1 | 0 |
| camera-69/69-12 | 13 | 30.8% | 8 | 0 |
| camera-69/69-13 | 13 | 100.0% | 0 | 0 |
| camera-69/69-14 | 13 | 100.0% | 0 | 0 |
| camera-69/69-15 | 13 | 100.0% | 0 | 0 |
| camera-69/69-16 | 13 | 100.0% | 0 | 0 |
| camera-69/69-17 | 13 | 100.0% | 0 | 0 |
| camera-73/73-01 | 9 | 100.0% | 0 | 0 |
| camera-73/73-02 | 14 | 100.0% | 0 | 0 |
| camera-73/73-03 | 14 | 92.9% | 0 | 0 |
| camera-73/73-04 | 14 | 50.0% | 3 | 0 |
| camera-73/73-05 | 14 | 92.9% | 1 | 0 |
| camera-73/73-06 | 14 | 100.0% | 0 | 0 |
| camera-73/73-07 | 14 | 78.6% | 2 | 0 |
| camera-78/78-01 | 11 | 100.0% | 0 | 0 |
| camera-78/78-02 | 12 | 100.0% | 0 | 0 |
| camera-78/78-03 | 12 | 100.0% | 0 | 0 |
| camera-78/78-04 | 12 | 100.0% | 0 | 0 |
| camera-78/78-05 | 12 | 100.0% | 0 | 0 |
| camera-78/78-06 | 12 | 91.7% | 1 | 0 |
| camera-78/78-07 | 12 | 91.7% | 1 | 0 |
| camera-78/78-08 | 12 | 100.0% | 0 | 0 |
| camera-83/83-01 | 8 | 100.0% | 0 | 0 |
| camera-83/83-02 | 8 | 100.0% | 0 | 0 |
| camera-83/83-03 | 7 | 100.0% | 0 | 0 |
| night-60/60-01 | 18 | 88.9% | 1 | 0 |
| night-60/60-02 | 18 | 72.2% | 5 | 0 |
| night-60/60-03 | 18 | 77.8% | 1 | 0 |
| night-60/60-04 | 18 | 94.4% | 0 | 0 |
| night-60/60-05 | 18 | 88.9% | 0 | 0 |
| night-60/60-06 | 18 | 100.0% | 0 | 0 |
| night-60/60-07 | 18 | 88.9% | 1 | 0 |
| night-60/60-08 | 18 | 77.8% | 0 | 0 |
| night-60/60-09 | 18 | 83.3% | 0 | 0 |
| night-60/60-10 | 18 | 88.9% | 2 | 0 |
| night-60/60-11 | 18 | 94.4% | 1 | 0 |
| night-60/60-12 | 18 | 100.0% | 0 | 0 |
| night-60/60-13 | 18 | 88.9% | 0 | 0 |
| night-60/60-14 | 18 | 100.0% | 0 | 0 |
| night-60/60-15 | 18 | 100.0% | 0 | 0 |
| night-60/60-16 | 18 | 83.3% | 3 | 0 |
| night-60/60-17 | 18 | 83.3% | 3 | 0 |
| night-64/64-01 | 31 | 83.9% | 1 | 0 |
| night-64/64-02 | 31 | 67.7% | 4 | 0 |
| night-64/64-03 | 31 | 93.5% | 1 | 0 |
| night-64/64-04 | 31 | 74.2% | 4 | 0 |
| night-64/64-05 | 31 | 90.3% | 2 | 0 |
| night-64/64-06 | 31 | 96.8% | 0 | 0 |
| night-64/64-07 | 31 | 100.0% | 0 | 0 |
| night-64/64-08 | 31 | 100.0% | 0 | 0 |
| night-64/64-09 | 31 | 100.0% | 0 | 0 |
| night-64/64-10 | 31 | 93.5% | 0 | 0 |
| night-64/64-11 | 31 | 77.4% | 3 | 0 |
| night-64/64-12 | 31 | 83.9% | 3 | 0 |
| night-64/64-13 | 31 | 87.1% | 2 | 0 |
| night-64/64-14 | 31 | 87.1% | 2 | 0 |
| night-64/64-16 | 31 | 100.0% | 0 | 0 |
| night-64/64-17 | 31 | 100.0% | 0 | 0 |
| night-64/64-18 | 31 | 100.0% | 0 | 0 |
| night-64/64-19 | 31 | 100.0% | 0 | 0 |
| night-64/64-20 | 31 | 100.0% | 0 | 0 |
| night-69/69-01 | 19 | 100.0% | 0 | 0 |
| night-69/69-02 | 19 | 100.0% | 0 | 0 |
| night-69/69-03 | 19 | 94.7% | 1 | 0 |
| night-69/69-04 | 19 | 84.2% | 0 | 0 |
| night-69/69-05 | 19 | 100.0% | 0 | 0 |
| night-69/69-06 | 19 | 5.3% | 18 | 0 |
| night-69/69-07 | 19 | 100.0% | 0 | 0 |
| night-69/69-08 | 19 | 68.4% | 2 | 0 |
| night-69/69-09 | 19 | 78.9% | 3 | 0 |
| night-69/69-10 | 19 | 78.9% | 3 | 0 |
| night-69/69-11 | 19 | 52.6% | 5 | 0 |
| night-69/69-12 | 19 | 5.3% | 18 | 0 |
| night-69/69-13 | 19 | 78.9% | 3 | 0 |
| night-69/69-14 | 19 | 100.0% | 0 | 0 |
| night-69/69-15 | 19 | 100.0% | 0 | 0 |
| night-69/69-16 | 19 | 84.2% | 3 | 0 |
| night-69/69-17 | 19 | 100.0% | 0 | 0 |
| night-73/73-01 | 18 | 100.0% | 0 | 0 |
| night-73/73-02 | 18 | 88.9% | 2 | 0 |
| night-73/73-03 | 18 | 100.0% | 0 | 0 |
| night-73/73-04 | 18 | 77.8% | 3 | 0 |
| night-73/73-05 | 18 | 100.0% | 0 | 0 |
| night-73/73-06 | 18 | 100.0% | 0 | 0 |
| night-73/73-07 | 18 | 77.8% | 3 | 0 |
| night-78/78-01 | 16 | 87.5% | 1 | 0 |
| night-78/78-02 | 16 | 75.0% | 0 | 0 |
| night-78/78-03 | 16 | 87.5% | 0 | 0 |
| night-78/78-04 | 16 | 87.5% | 2 | 0 |
| night-78/78-05 | 16 | 81.2% | 1 | 0 |
| night-78/78-06 | 16 | 100.0% | 0 | 0 |
| night-78/78-07 | 16 | 93.8% | 1 | 0 |
| night-78/78-08 | 16 | 81.2% | 0 | 0 |
| night-83/83-01 | 15 | 80.0% | 2 | 0 |
| night-83/83-02 | 15 | 86.7% | 0 | 0 |
| night-83/83-03 | 15 | 40.0% | 1 | 0 |

#### The fresh night test: R-02 not met at night (2026-12-25)

The two runs above score NDISPark's unused test split: 117 night images from six of the seven cameras, never trained, tuned or scored on. The weights, thresholds, bay outlines and pass rule were committed before any image was labeled, and the set was scored once.

| | New night frames | With the 2026-12-18 frames | Needed |
| --- | --- | --- | --- |
| R-02 free count within tolerance | **66.7 % (78 of 117) FAIL** | **74.6 % (135 of 181) FAIL** | 90 % on both |
| R-01 per-slot accuracy | 87.1 % | 91.0 % | 90 % |
| R-05 night / daytime | no daytime frames | 94.1 % | 90 % |
| R-07 occluded: shown free while occupied / shown taken while free | 0 / 0 of 48 | 0 / 1 of 74 | 0 / 5 % |
| Occupied shown as free | 0 of 1,517 | 3 of 3,088 | |

R-02 by camera, new frames: 60 11 of 18, 64 18 of 31, 69 9 of 19, 73 17 of 18, 78 11 of 16, 83 12 of 15.

- **Every counting error is on the safe side.** No occupied slot was shown free. 85 free slots were shown taken and 106 unknown (36 of those are the two bays marked partly hidden, not counted in R-02), so the dashboard under-reports free slots at night.
- **About two thirds of the free slots shown taken or unknown (judged by eye, tree bays left out) have a neighbouring car reaching into the outline.** Cameras 60 and 64 are nearly all of this kind. These outlines were proposed from where cars recur, not from painted bays, and some overlap each other or the row behind.
- **The rest are truly empty:** dark verges and asphalt on cameras 69 and 73, the unlit bay 83-03, wet reflections on camera 78. The tune sessions hold no night frame.
- **The earlier 89.1 % was probably flattering.** Its labels came from car masks, and a bay 15-50 % covered by a car was left unlabeled, which took 49 of 113 frames out of R-02. Here a person labeled every slot, so those cases count. The two sets also differ in light and season, so this is a likely reason, not a measured one.
- **R-07 passes its rule, but the evidence is thin:** only 10 readings are on slots not marked partly hidden (30 needed), and all 10 are vacant, so a hidden car on an unmarked slot is still untested.

**How the labels were made.** The user labeled all 1,517 slots by hand. Before scoring, and without running the model, Claude compared the labels with the images by eye. 12 statuses contradicted the image; the user agreed and they were changed (6 to occupied, 6 to vacant). At the user's request Claude also redid camera 69's partly hidden marks by the recording guide's rule, which took them from 20 to 10 on unmarked slots. One slip was seen only after scoring and left alone: slot 64-05 in the last camera 64 frame is labeled vacant with a car in it. One reading can't change any verdict.

**Status after this test.** The user decided to mark R-02 and R-07 "Met (provisional)" in `PLAN.md` (2026-12-25). The verdicts above don't change: R-02 rests on CNR-EXT (day, rain and twilight, 95.2 %) and fails at night on NDISPark, and R-07 passes its rule without the 30 unmarked readings. Both are to be confirmed or withdrawn on the user's own lot.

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
