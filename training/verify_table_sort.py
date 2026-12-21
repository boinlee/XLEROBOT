"""Replay the three recorded grasp segments and check the table controller without hardware."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from arm_teleop_common import keys
from table_sort_control import TableSort
from table_targets import detect

JOINTS = keys(("left", "right"))
# Episode 0 frame intervals contain one demonstrated grip, lift and release per class.
SEGMENTS = (("trash", 0, 230), ("cup", 1100, 1280), ("plate", 1660, 1910))


def verify(root):
    rows = pq.read_table(root / "meta/episodes", filters=[("episode_index", "=", 0)]).to_pylist()
    meta, = rows
    prefix = "videos/observation.images.head/"
    chunk, file = (meta[prefix + key] for key in ("chunk_index", "file_index"))
    cap = cv2.VideoCapture(str(root / prefix / f"chunk-{chunk:03}/file-{file:03}.mp4"))
    offset = round(meta[prefix + "from_timestamp"] * 30)
    states = np.stack(pq.read_table(root / "data", columns=["observation.state"],
                                    filters=[("episode_index", "=", 0)])["observation.state"].to_pylist())

    def frame(index):
        cap.set(cv2.CAP_PROP_POS_FRAMES, offset + index)
        ok, bgr = cap.read()
        if not ok:
            raise IOError(f"Missing frame {index}")
        return bgr

    try:
        for kind, start, end in SEGMENTS:
            side = "left" if kind == "plate" else "right"
            sort = TableSort(side, no_trash=kind == "cup")
            detect(frame(0), tray=sort.tray)
            inactive = slice(6, 12) if side == "left" else slice(0, 6)
            phases = []
            for index in range(start, end + 1, 6):
                bgr = frame(index)
                groups, hull, _ = detect(bgr, tray=sort.tray)
                measured = states[index]
                sort.observe(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), groups, hull,
                             (index-start)/30, dict(zip(JOINTS, measured)), JOINTS)
                # The recorded next pose stands in for a target in this gate test.
                goal = sort.command(states[index+6], measured, measured)
                np.testing.assert_array_equal(goal[inactive], measured[inactive])
                if not phases or sort.phase != phases[-1]:
                    phases.append(sort.phase)
            if phases[:3] != ["approach", "carry", "release"]:
                raise AssertionError((kind, phases))
            print(f"{kind} ({side}): {' -> '.join(phases)}")
    finally:
        cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path('data/table_clearing_30fps'))
    verify(parser.parse_args().root)
