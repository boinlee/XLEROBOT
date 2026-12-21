"""Check the authored trajectory using Python only. No robot connection."""
import csv
import json
from math import isfinite, dist
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ANIMATION = ROOT / "source/room/anim.json"


def require(condition, reason):
    if not condition:
        raise SystemExit(reason)


def main():
    data = json.loads(ANIMATION.read_text(encoding="utf-8"))
    frames, fps = data["frames"], data["fps"]
    require(fps == 24 and len(frames) == 2136, "Unexpected FPS or frame count")
    with (ROOT.parent / "results/chapters.csv").open(encoding="utf-8") as stream:
        chapters = list(csv.DictReader(stream))
    cursor = 0
    for number, row in enumerate(chapters, 1):
        start, stop = int(row["start_frame"]), int(row["end_frame"]) + 1
        require(start == cursor and start < stop <= len(frames), "Invalid chapter boundary")
        require(number == int(row["task"]), "Invalid task order")
        require(abs(start / fps - float(row["start_s"])) < 0.00051, "Start time mismatch")
        require(abs((stop-start) / fps - float(row["duration_s"])) < 0.00051, "Duration mismatch")
        for index in range(start, stop):
            frame = frames[index]
            require(frame["ti"] == number - 1, f"Wrong task at frame {index}")
            values = [*frame["b"], *frame["j"].values(), *frame["tip"]]
            require(all(map(isfinite, values)), f"Nonfinite position at frame {index}")
        print(f"{number:02d}  {start/fps:6.2f}s  {row['title']}")
        cursor = stop
    require(cursor == len(frames), "Missing final chapter")
    require(dist(frames[0]["b"][:2], frames[-1]["b"][:2]) < 1e-5, "Return XY mismatch")
    for item in ("cup", "plate", "trash"):
        begin = frames[1553]["o"][item][:3]
        end = frames[1898]["o"][item][:3]
        require(dist(begin, end) > 0.01, f"{item} did not move during sorting")
    for frame in frames:
        require(len(frame["tip"]) == 6, "Missing gripper position")
        for side in ("left", "right"):
            require(side + "_gripper" in frame["j"], f"Missing {side} gripper")
    print(f"OK: {len(frames)} frames at {fps} fps, {len(frames)/fps:g} seconds")


if __name__ == "__main__":
    main()
