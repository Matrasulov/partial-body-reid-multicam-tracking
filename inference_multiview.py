"""
Track people across several cameras and give each person one global ID.

  python inference_multiview.py data/scene.json
  python inference_multiview.py data/scene.json --no-video

Writes outputs/<name>/tracks.csv and tracks.mp4. Detections are saved too, so a second
run only repeats the tracking; use --redo-detection after changing the videos.
"""
import argparse
from pathlib import Path

from pipeline import (ROOT, Scene, detect, load_detections, save_detections, track,
                      write_tracks)


def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", help="scene file, see configs/example.json")
    parser.add_argument("--detector", default=str(ROOT / "weights/yolo11m-pose.pt"))
    parser.add_argument("--reid", default=str(ROOT / "weights/clipreid_vit_msmt17.pth"))
    parser.add_argument("--conf", type=float, default=.35, help="YOLO confidence")
    parser.add_argument("--imgsz", type=int, default=960, help="YOLO image size")
    parser.add_argument("--device", help="cuda, mps or cpu; chosen automatically")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--camera", type=int, help="only detect in this camera (1, 2, ...)")
    parser.add_argument("--redo-detection", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    scene = Scene.load(args.scene)
    folder = args.output / scene.name
    files = [folder / f"camera{c + 1}.pkl" for c in range(len(scene.videos))]
    wanted = [args.camera - 1] if args.camera else range(len(files))
    for c in wanted:
        if args.redo_detection or not files[c].exists():
            steps = detect(scene, c, args.detector, args.reid, args.device or pick_device(),
                           args.conf, args.imgsz)
            save_detections(files[c], steps)
    if args.camera:
        return
    tracks = track(scene, {c: load_detections(f) for c, f in enumerate(files)})
    write_tracks(folder / "tracks.csv", tracks)
    people = {t["global_id"] for t in tracks if t["global_id"] > 0}
    print(f"{len(tracks)} boxes, {len(people)} global IDs -> {folder / 'tracks.csv'}")
    if not args.no_video:
        from render import render
        render(scene, tracks, folder / "tracks.mp4")
        print(f"video -> {folder / 'tracks.mp4'}")


if __name__ == "__main__":
    main()
