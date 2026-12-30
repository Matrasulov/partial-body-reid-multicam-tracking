# Benchmark: self-service café, 3 cameras

- **Recordings**: two recordings of the same room, 15 minutes each, with 4 and 7 labeled
  people. Most people sit at desks, so usually only the upper body is visible.
- **Labels**: made by hand about every 2 seconds. They are used for scoring, and those
  of recording 1 also to choose cutoffs and weights. The tracker never sees a label.
- **Hardware and software**: Apple M1 Pro (MPS), Python 3.11, PyTorch 2.11.0,
  Ultralytics 8.4.45.
- The recordings show real people and are not part of this repository.

![Dot chart of the two model tables below. CLIP-ReID is second at matching photos and best inside the tracker.](docs/reid-models-light.svg)

## 1. ReID models: matching photos

Each photo of a person whose knees and feet are hidden is compared with photos from the
**other cameras**, taken at least 60 seconds earlier or later. *Right person*: the five
most similar photos of each person are averaged, and the best average has to be the right
person. Scores are averaged over people, then over four tests: two recordings, each against
full-body photos and against other seated photos. 10,194 photos in total.

| Model | Trained on | Made for hidden people | Best photo cut | Right person % | mAP % |
|---|---|---|---|---|---|
| TransReID-SSL ViT-B | MSMT17 | no | whole box | **79.7** | **66.2** |
| **CLIP-ReID ViT-B/16 (used)** | MSMT17 | no | upper body | 78.4 | 63.9 |
| CLIP-ReID ViT-B/16 + SIE + OLP | MSMT17 | no | upper body | 77.6 | 64.9 |
| SOLIDER Swin-S | MSMT17 | no | whole box | 76.3 | 63.7 |
| TransReID ViT-B/16 | MSMT17 | no | upper body | 74.0 | 61.1 |
| OSNet-AIN x1.0 | MSMT17 | no | upper body | 69.9 | 54.4 |
| OSNet x1.0 | Market-1501 | no | upper body | 65.0 | 47.2 |
| OSNet x1.0 | MSMT17 | no | upper body | 63.3 | 45.6 |
| KPR (ImageNet backbone) | Occluded-PoseTrack | yes | body parts | 61.1 | 43.0 |
| TransReID ViT-B/16 | Occluded-Duke | yes | upper body | 60.5 | 40.3 |
| BPBreID | Market-1501 | yes | upper body | 58.3 | 42.0 |
| KPR (SOLIDER backbone) | Occluded-PoseTrack | yes | body parts | 56.7 | 40.4 |
| BPBreID | Occluded-Duke | yes | upper body | 46.0 | 34.7 |

The models made for hidden people did worst here. They also have different training data,
so this does not show that their method is worse. All scores, including the other photo
cut of each model: [`results/reid_photo_matching.csv`](results/reid_photo_matching.csv).

## 2. ReID models: inside the tracker

The six most useful models in an **earlier version** of the tracker (YOLO11s-pose, before
the steps in table 3). Averages of 5 runs, each without a random 2% of the boxes. *Cutoffs*:
only the similarity cutoffs were fitted to the model. *Cutoffs and weights*: the other
appearance settings were converted too. Not every model was tested both ways. The
settings for one recording always came from the other one.

| Model | Fitted | IDF1 rec. 1 | IDF1 rec. 2 | Average IDF1 | Right person % rec. 2 | ID switches rec. 2 |
|---|---|---|---|---|---|---|
| **CLIP-ReID ViT-B/16 (used)** | cutoffs and weights | **65.0** | **55.8** | **60.4** | **94.6** | 285 |
| SOLIDER Swin-S | cutoffs and weights | 64.9 | 50.7 | 57.8 | 85.5 | 352 |
| TransReID ViT-B/16 | cutoffs and weights | 63.2 | 50.8 | 57.0 | 83.4 | 405 |
| TransReID-SSL ViT-B | cutoffs and weights | 61.7 | 51.0 | 56.4 | 85.5 | 247 |
| OSNet-AIN x1.0 | cutoffs | 58.5 | 53.9 | 56.2 | 79.4 | 359 |
| TransReID ViT-B/16 | cutoffs | 55.0 | 50.4 | 52.7 | 89.9 | 220 |
| OSNet x1.0 | cutoffs | 60.3 | 42.9 | 51.6 | 72.0 | 376 |
| OSNet-AIN x1.0 | cutoffs and weights | 58.1 | 44.9 | 51.5 | 75.3 | 445 |
| SOLIDER Swin-S | cutoffs | 51.4 | 35.4 | 43.4 | 92.1 | 130 |

*Right person*: share of shown IDs that are on the person the ID belongs to. More columns:
[`results/reid_in_tracker.csv`](results/reid_in_tracker.csv).

## 3. From there to the current tracker

Recording 2, CLIP-ReID, averages of 20 runs.

| Version | IDF1 |
|---|---|
| Seat positions and steady IDs | 76.2 |
| + group boxes by floor position **and** look; photo bank per camera track | 82.0 |
| + a new ID needs a usable photo; re-check IDs that jump to someone else | 84.6 |
| + YOLO11m-pose instead of YOLO11s-pose (current) | 83.8 |

YOLO11m-pose finds more of the labeled people (90.4% instead of 87.8%), which is why it is
used. The difference in IDF1 is within what luck can cause.
Table 4 repeats the last row with other random boxes left out, so its average differs slightly.

## 4. Current result

Recording 2. *Full recording* is one run with every box; the averages show how much depends
on luck. **Use the averages to compare versions.**

| | Average of 20 runs | Lowest to highest | Full recording |
|---|---|---|---|
| IDF1 | 83.7% | 72.1 to 89.4 | 88.9% |
| ID on the right person | 97.2% | 95.0 to 98.6 | 97.8% |
| Boxes with an ID | 85.5% | 83.8 to 86.9 | 86.2% |
| Boxes with the right ID | 83.1% | 81.0 to 85.1 | 84.2% |
| Same ID across cameras | 93.3% | 84.9 to 96.4 | 96.3% |
| ID switches | 138 | 94 to 181 | 122 |
| IDs per person | 1.6 | 1.1 to 1.9 | 1.7 |
| People count exactly right | 60.3% | 41.0 to 74.2 | 71.2% |
| People count within 1 | 95.5% | 88.0 to 98.6 | 97.0% |
| Labeled people found | 89.9% | 89.5 to 91.6 | 91.6% |

*IDF1* counts an ID as right only if it is the person's one main ID. *Right person* counts
every ID that belongs to the person, so a person with two IDs can still score 100%.

## 5. Tested and not used

| Idea | IDF1, 20 runs | IDF1, full recording | Why not |
|---|---|---|---|
| Current tracker | 83.8 | 88.9 | |
| Stricter rules when a lost ID comes back on a weak match | 86.3 | 78.4 | better on average, but clearly worse on the full recording |
| The same, and stricter merging of IDs | 85.5 | 81.0 | no gain over the rule above |

## Limits

- One room, two recordings, 11 labeled people. Expect other numbers elsewhere.
- Recording 2 was used to choose between versions, so its scores are **not** a test on unseen
  data. A third recording still has to be labeled.
- Somebody who comes only briefly can lose their ID, or get no ID of their own.
- In one seat, the same person is sometimes split into two IDs.
- The number of people is exactly right in only about 60% of the scored moments.
