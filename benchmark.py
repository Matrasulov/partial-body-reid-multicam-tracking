"""
How much of a score is luck? Repeats the tracking on saved detections, each time without
a random 2% of the boxes, and reports the average. Run inference_multiview.py first.

  python benchmark.py data/scene.json data/labels.json --runs 20
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from evaluate import load_labels, score
from pipeline import ROOT, Scene, load_detections, track

DROP = .02


def one_run(job):
    scene_file, folder, labels, people, seed = job
    scene, rng = Scene.load(scene_file), np.random.default_rng(seed)
    cameras = {c: load_detections(folder / f"camera{c + 1}.pkl") for c in range(len(scene.videos))}
    if seed:                               # run 0 uses every box
        cameras = {c: {k: [r for r in rows if rng.random() > DROP] for k, rows in steps.items()}
                   for c, steps in cameras.items()}
    return score(track(scene, cameras), load_labels(labels, scene.image_size, people))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene")
    parser.add_argument("labels")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=4, help="runs at the same time, 1 GB each")
    parser.add_argument("--people", nargs="*")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    folder = args.output / Scene.load(args.scene).name
    jobs = [(args.scene, folder, args.labels, args.people, seed) for seed in range(args.runs)]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(one_run, jobs))
    (folder / "benchmark.json").write_text(json.dumps(results, indent=1))
    print(f"{'':30} {'average':>8} {'lowest':>8} {'highest':>8}")
    for name in results[0]:
        values = [r[name] for r in results]
        print(f"{name:30} {np.mean(values):8.1f} {min(values):8.1f} {max(values):8.1f}")


if __name__ == "__main__":
    main()
