# Partial-Body ReID for Multi-Camera Tracking

Tracks people across several overlapping cameras and gives each person one global ID, even
when desks and monitors hide most of the body. Made for a self-service café with three
cameras, where most people sit for a long time. YOLO11m-pose finds people, BoT-SORT follows
them within each camera, and **CLIP-ReID features of the upper body** plus floor positions
link them across cameras.

On a 15-minute recording with 7 labeled people it reaches
**83.7% IDF1 on average over 20 runs** (88.9% on the full recording), and 97.2% of the shown IDs
are on the right person ([details and limits](#evaluation)). **13 ReID model versions** were compared on
the same café; see [ReID models](#reid-models).

The recordings show real people, so this repository has no videos, photos or labels.

## Pipeline

```mermaid
flowchart LR
  V[Videos] --> D[YOLO11m-pose<br/>people and hips]
  subgraph C [In each camera]
    D --> B[BoT-SORT<br/>camera tracks]
    D --> U[Cut at the hips] --> R[CLIP-ReID<br/>appearance, once a second]
    B --> F[Floor position<br/>feet, or the seat]
  end
  B --> G
  R --> G[Group boxes<br/>by floor and look]
  F --> G
  subgraph A [All cameras]
    G --> K[Floor tracker<br/>global IDs] --> S[Steady IDs<br/>locks, seats, merging]
  end
  S --> O[tracks.csv and video]
```

What helps with half-hidden people:

- **Upper-body photos.** The box is cut just below the hips, so the photo shows the person
  and not the desk. The average photo is subtracted from every feature, which removes what
  all photos of a room have in common.
- **Seat positions.** The bottom of a seated person's box is a desk, not their feet.
  Somebody who stays still in a seat zone gets that seat's fixed floor position.
- **Grouping by look and floor.** Boxes from different cameras are joined by both, the most
  certain pair first. Each camera track keeps its last 10 photos and starts over when it
  jumps to somebody else.
- **Steady IDs.** Seven simple rules in `steady_ids.py` stop short wrong IDs, let a
  seat remember its person, and merge two IDs of the same person.

Everything uses only the past, so the method could run live. This program works on recorded
videos.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate      # Python 3.11
pip install -r requirements.txt
./download_weights.sh       # YOLO11m-pose and CLIP-ReID, about 550 MB
```

## Your recording

Put these files into `data/` and describe them in a scene file. Start from
[`configs/example.json`](configs/example.json); paths are relative to the scene file.

| Entry | Meaning |
|---|---|
| `videos` | One video per camera, recorded at the same time |
| `timestamps` | Optional: per video a CSV with a `session_sec` column, the time of each frame. Without it, the video's frame rate is used and all videos must start together |
| `calibration` | One ground-plane homography per camera (image to floor), as in the [EPFL sequences](https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/) |
| `seats` | Optional: a polygon per seat and camera, `{"cameras": {"0": {"seats": [{"id": 1, "points": [[x, y], ...]}]}}}`, from 0 to 1. The same seat has the same `id` in every camera |
| `image_size` | Width and height of the videos |
| `floor_origin`, `floor_area` | Corner and size of the room, in the homography's floor units |
| `start`, `end` | Optional: seconds to process |

**For another room, camera or ReID model**, measure these again: the average feature
`assets/clip_feature_mean.npy`, the similarities at the top of `multiview_fusion.py`
and `steady_ids.py`, and `GROUP_WEIGHTS`. They come from one labeled recording of
this café.

## Run

```bash
python inference_multiview.py data/scene.json               # tracks and video
python inference_multiview.py data/scene.json --no-video    # tracks only
python evaluate.py outputs/<name>/tracks.csv data/labels.json --image-size 2880 1620
python benchmark.py data/scene.json data/labels.json        # average of 20 runs
```

Results are written to `outputs/<name>/`. Five steps per second are processed. Detections are
saved, so a second run takes only seconds plus the video. CUDA, Apple MPS or CPU is
selected automatically. On an Apple M1 Pro,
detection takes about 6 to 7 minutes per camera for a 15-minute recording.

## Docker

```bash
mkdir -p data weights outputs
docker compose run --rm download
docker compose run --rm track                  # uses data/scene.json
docker compose run --rm evaluate outputs/<name>/tracks.csv data/labels.json
```

On Linux, run as your own user: `export HOST_UID=$(id -u) HOST_GID=$(id -g)`. The image runs
on the CPU; on a Mac the direct setup is much faster. For an NVIDIA GPU with the NVIDIA
Container Toolkit (not tested yet):

```bash
docker compose -f compose.yaml -f compose.gpu.yaml run --rm --build track
```

## ReID models

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/reid-models-dark.svg">
  <img alt="Two dot charts. Photo matching: TransReID-SSL 79.7, CLIP-ReID 78.4, and eleven other models down to 46.0. In the tracker: CLIP-ReID 60.4 IDF1, SOLIDER 57.8, TransReID 57.0, TransReID-SSL 56.4, OSNet-AIN 56.2, OSNet 51.6." src="docs/reid-models-light.svg">
</picture>

| Model (trained on) | Right person, photos | mAP, photos | IDF1 in the tracker |
|---|---|---|---|
| TransReID-SSL ViT-B (MSMT17) | **79.7%** | **66.2%** | 56.4% |
| **CLIP-ReID ViT-B/16 (MSMT17), used** | 78.4% | 63.9% | **60.4%** |
| CLIP-ReID + SIE + OLP (MSMT17) | 77.6% | 64.9% | – |
| SOLIDER Swin-S (MSMT17) | 76.3% | 63.7% | 57.8% |
| TransReID ViT-B/16 (MSMT17) | 74.0% | 61.1% | 57.0% |
| OSNet-AIN (MSMT17) | 69.9% | 54.4% | 56.2% |
| OSNet (Market-1501) | 65.0% | 47.2% | – |
| OSNet (MSMT17) | 63.3% | 45.6% | 51.6% |
| KPR, ImageNet backbone (Occluded-PoseTrack) | 61.1% | 43.0% | – |
| TransReID ViT-B/16 (Occluded-Duke) | 60.5% | 40.3% | – |
| BPBreID (Market-1501) | 58.3% | 42.0% | – |
| KPR, SOLIDER backbone (Occluded-PoseTrack) | 56.7% | 40.4% | – |
| BPBreID (Occluded-Duke) | 46.0% | 34.7% | – |

*Photos*: photos of half-hidden people, matched with photos from the other cameras. *In the
tracker*: average of two recordings with an earlier version of this tracker, best settings
tested for each model; – means not tested. The current version scores higher (below).

TransReID-SSL is slightly better at matching photos, but CLIP-ReID gave the best global IDs.
Models made for hidden people did worst on these recordings. How it was measured:
[BENCHMARK.md](BENCHMARK.md).

## Evaluation

Recording 2: 15 minutes, 7 labeled people, 6,162 labeled boxes.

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

Each of the 20 runs except the first leaves out a random 2% of the boxes, to show how much
depends on luck. **Use the average to compare versions**; the full recording is one lucky run.

Limits:

- One room and two recordings. This recording was also used to choose between versions, so it
  is **not** a test on unseen data.
- Somebody who comes only briefly can lose their ID, or get no ID of their own.
- In one seat, the same person is sometimes split into two IDs.

## Tests and CI

```bash
pip install -r requirements-dev.txt
ruff check . && pytest
```

The tests use made-up data, so they need no videos or weights.

| Workflow | When | What |
|---|---|---|
| `ci.yml` | Every push | Lint, tests, Docker image build and start |
| `release.yml` | Version tag such as `v1.0.0` | Runs CI, then publishes the image to `ghcr.io` |

## Files

| Path | Purpose |
|---|---|
| `inference_multiview.py` | Entry point |
| `pipeline.py` | Scene file, video reading, detection and the tracking loop |
| `clip_reid.py` | CLIP-ReID model and the upper-body cut |
| `seats.py` | Seat zones and seat positions |
| `multiview_fusion.py` | Cross-camera grouping and global IDs |
| `floor_tracker.py` | Floor-plane Kalman tracks and feature banks |
| `steady_ids.py` | Keeps the global IDs steady |
| `calibration.py` | Homography loading and foot-point projection |
| `render.py` | Video with all cameras and a floor map |
| `evaluate.py` | Scores against hand labels |
| `benchmark.py` | Average score over many runs |
| `results/` | All scores of the ReID model comparison |
| `docs/plot_benchmark.py` | Draws the model chart from `results/` |
| `assets/clip_feature_mean.npy` | Average CLIP-ReID feature of this café (no photos) |
| `configs/example.json` | Example scene file |
| `botsort.yaml` | Per-camera tracker settings |
| `download_weights.sh` | Fetches both models into `weights/` |
| `Dockerfile`, `compose.yaml`, `compose.gpu.yaml` | Docker setup |
| `constraints.txt` | Exact versions used by Docker and CI |

## Credits

- [CLIP-ReID](https://github.com/Syliz517/CLIP-ReID) (MIT) and
  [CLIP](https://github.com/openai/CLIP) (MIT)
- YOLO and BoT-SORT: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
- Models tested for comparison ([scores above](#reid-models); only CLIP-ReID is used by this
  tracker, so their code and weights are not included):
  [TransReID-SSL](https://github.com/damo-cv/TransReID-SSL),
  [TransReID](https://github.com/damo-cv/TransReID),
  [SOLIDER](https://github.com/tinyvision/SOLIDER-REID),
  [OSNet and OSNet-AIN](https://github.com/KaiyangZhou/deep-person-reid),
  [KPR](https://github.com/VlSomers/keypoint_promptable_reidentification),
  [BPBreID](https://github.com/VlSomers/bpbreid)

## License

Copyright (C) 2026 Akbarjon Matrasulov

The code is licensed under the [GNU Affero General Public License v3.0](LICENSE)
(AGPL-3.0), the same license as Ultralytics YOLO, which it uses. The network in
`clip_reid.py` is based on CLIP-ReID and CLIP; their MIT notice is in that file. The model
weights are downloaded from their authors and have their own terms.
