"""Validate a completed evaluation run and the recordings consumed at handoff."""

import argparse
import json
import math
from pathlib import Path
import subprocess


def video_frames(path: Path) -> int:
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
            "-show_entries", "stream=nb_read_frames", "-of", "default=nk=1:nw=1", str(path),
        ],
        capture_output=True,
        check=True,
        text=True,
    )
    return int(probe.stdout.strip())


def check_run(run_dir: Path, episodes: int, cameras: list[str]) -> dict:
    result = json.loads((run_dir / "_result.json").read_text(encoding="utf-8"))
    details = result["details"]
    if type(result["eval_time"]) is not int or result["eval_time"] != episodes or len(details) != episodes:
        raise ValueError(f"Expected {episodes} completed episodes in {run_dir}")
    for key, upper_limit in (("score", 100), ("success_rate", 1)):
        value = result[key]
        if not math.isfinite(value) or not 0 <= value <= upper_limit:
            raise ValueError(f"Invalid {key} in {run_dir}: {value}")

    for index in range(episodes):
        episode = details[str(index)]
        if "error" in episode:
            raise ValueError(f"Episode {index} failed with an evaluation error: {episode['error']}")
        if type(episode["success"]) is not bool or not math.isfinite(episode["score"]):
            raise ValueError(f"Invalid result for episode {index}")
        tag = "success" if episode["success"] else "fail"
        counts = {
            camera: video_frames(run_dir / f"episode_{index:07d}_{camera}_{tag}.mp4")
            for camera in cameras
        }
        if min(counts.values()) < 2 or len(set(counts.values())) != 1:
            raise ValueError(f"Incomplete camera recordings for episode {index}: {counts}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Directory for the specific evaluation run")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--camera", action="append", dest="cameras", help="Expected camera name; repeat per camera")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    cameras = args.cameras or ["cam_high", "cam_left_wrist", "cam_right_wrist"]
    try:
        result = check_run(args.run_dir, args.episodes, cameras)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Invalid evaluation artifacts: {error}\n")
    print(f"Validated {args.episodes} episode(s), score={result['score']}, success_rate={result['success_rate']}")


if __name__ == "__main__":
    main()
