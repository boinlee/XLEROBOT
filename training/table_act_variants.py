"""Experimental table-clearing observation contracts and ACT dataset preparation.

The existing control-center checkpoint and training dataset are left in place.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from train_labeled_act import (
    CAMERA, FEATURE, GRID_HEIGHT, GRID_WIDTH, OBJECT_SIZE,
    encode_objects, episode_stats, link_or_copy, read_json, write_json,
)

CATEGORIES = ("plate", "cup", "trash")
VARIANTS = ("mask_only", "instance_slots", "target_conditioned")
SLOTS = 3
BASE = Path('data')
SOURCE = BASE / "act_prepared/table_clearing"
DEST = BASE / "act_sort_variants"
# Gripper state hysteresis in normalized percentages.
OPEN_THRESHOLD = 17
CLOSE_THRESHOLD = 10
PIXEL_CENTERS = np.array(
    [[(x + .5) * 640 / GRID_WIDTH, (y + .5) * 480 / GRID_HEIGHT]
     for y in range(GRID_HEIGHT) for x in range(GRID_WIDTH)]
).reshape(GRID_HEIGHT, GRID_WIDTH, 2)


def feature_names(variant):
    fields = ["present", "x", "y", "w", "h"] + [
        f"mask_{y}_{x}" for y in range(GRID_HEIGHT) for x in range(GRID_WIDTH)
    ]
    if variant == "instance_slots":
        return [f"{category}.instance_{slot}.{k}" for category in CATEGORIES
                for slot in range(SLOTS) for k in fields]
    return [f"{c}.{k}" for c in CATEGORIES for k in fields] + (
        [f"target.{c}" for c in CATEGORIES] if variant == "target_conditioned" else []
    )


def mask_feature(mask):
    """Encode one fractional 18x24 occupancy map, with its cell-bound box."""
    value = np.zeros(OBJECT_SIZE, np.float32)
    x, y, w, h = cv2.boundingRect(np.uint8(mask > 0))
    if w:
        value[:5] = (1, x / GRID_WIDTH, y / GRID_HEIGHT, w / GRID_WIDTH, h / GRID_HEIGHT)
        value[5:] = mask.ravel()
    return value


def split_instances(feature):
    occupancy = np.ascontiguousarray(feature[5:].reshape(GRID_HEIGHT, GRID_WIDTH))
    # The coarse grid can merge objects which touch. Use substantial occupancy
    # to split cores, then assign the original occupied cells to their nearest core.
    if not np.any(occupancy > 0):
        return []
    core = np.uint8(occupancy >= .25)
    if not core.any():
        core = np.uint8(occupancy > 0)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(core, 8)
    if n == 1:
        return []
    ys, xs = np.nonzero(occupancy > 0)
    distance = (xs[:, None] - centers[None, 1:, 0]) ** 2 + (ys[:, None] - centers[None, 1:, 1]) ** 2
    assignment = np.argmin(distance, axis=1) + 1
    # Preserve actual connected-component pixels even if center distance ties.
    existing = labels[ys, xs]
    assignment[existing > 0] = existing[existing > 0]
    parts = []
    for label in range(1, n):
        mask = np.zeros_like(occupancy)
        selected = assignment == label
        mask[ys[selected], xs[selected]] = occupancy[ys[selected], xs[selected]]
        parts.append(mask_feature(mask))
    return sorted(parts, key=lambda x: (-float(x[5:].sum()), float(x[1]), float(x[2])))


def feature_transform(variant, baseline, target=None, target_point=None):
    """Same pure encoder for training and inference; target is a class index."""
    baseline = np.asarray(baseline, dtype=np.float32).reshape(3, OBJECT_SIZE)
    if variant == "mask_only":
        result = baseline.copy()
        result[:, 1:5] = 0
        return result.ravel()
    if variant == "instance_slots":
        result = np.zeros((3, SLOTS, OBJECT_SIZE), np.float32)
        for category, row in enumerate(baseline):
            for slot, value in enumerate(split_instances(row)[:SLOTS]):
                result[category, slot] = value
        return result.ravel()
    if variant != "target_conditioned":
        raise ValueError(variant)
    result = np.zeros(3 * OBJECT_SIZE + 3, np.float32)
    if target is None:
        return result
    if target not in range(3):
        raise ValueError("Invalid target")
    result[3 * OBJECT_SIZE + target] = 1
    candidates = split_instances(baseline[target])
    if candidates:
        selected = candidates[0]
        if target_point is not None:
            selected = min(candidates, key=lambda c: distance_to_mask(c, target_point))
            if distance_to_mask(selected, target_point) > 65:
                # The selected physical object may be occluded or already carried.
                return result
        result[target * OBJECT_SIZE:(target + 1) * OBJECT_SIZE] = selected
    return result


def distance_to_mask(feature, point):
    present = feature[5:].reshape(GRID_HEIGHT, GRID_WIDTH) > .15
    if not present.any():
        return float("inf")
    return float(np.linalg.norm(PIXEL_CENTERS[present] - point, axis=1).min())


def runtime_features(variant, rgb, scene, selected=None, target_kind=None):
    """Live contract. scene is table_targets.detect output; selected is its Item."""
    groups, _hull, _boxes = scene
    masks = {}
    for category in CATEGORIES:
        if variant == "target_conditioned":
            masks[category] = (selected.mask if selected is not None and selected.kind == category
                               else np.zeros(rgb.shape[:2], np.uint8))
        else:
            masks[category] = np.zeros(rgb.shape[:2], np.uint8)
            for obj in groups[category]:
                masks[category] = cv2.bitwise_or(masks[category], obj.mask)
    base = encode_objects("table_clearing", masks, {k: cv2.boundingRect(v) for k, v in masks.items()})
    if variant == "target_conditioned":
        kind = target_kind if target_kind is not None else (selected.kind if selected is not None else None)
        if selected is not None and kind != selected.kind:
            raise ValueError("Selected object and target class differ")
        target = CATEGORIES.index(kind) if kind is not None else None
    else:
        target = None
    return feature_transform(variant, base, target, selected.point if selected is not None else None)


def first_tray_mask(source, episode):
    from table_targets import tray_footprint
    key = f"videos/{CAMERA}"
    path = source / "videos" / CAMERA / f"chunk-{episode[key+'/chunk_index']:03d}" / f"file-{episode[key+'/file_index']:03d}.mp4"
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(30 * episode[key + "/from_timestamp"]))
        ok, image = cap.read()
        if not ok:
            raise ValueError(f"Cannot read initial frame: {path}")
    finally:
        cap.release()
    large = np.zeros(image.shape[:2], np.uint8)
    cv2.fillConvexPoly(large, tray_footprint(image), 1)
    return cv2.resize(large.astype(np.float32), (GRID_WIDTH, GRID_HEIGHT), interpolation=cv2.INTER_AREA)


def supported_features(base, footprint):
    """Remove off-tray fragments using the episode's first clear camera footprint."""
    values = np.asarray(base, np.float32).reshape(-1, 3, OBJECT_SIZE).copy()
    # Retain components near the tray rather than clipping projected cup tops.
    for frame in range(len(values)):
        for category in range(3):
            parts = split_instances(values[frame, category])
            supported = np.zeros((GRID_HEIGHT, GRID_WIDTH), np.float32)
            for part in parts:
                occupancy = part[5:].reshape(GRID_HEIGHT, GRID_WIDTH)
                if float((occupancy * footprint).sum()) >= .55 * float(occupancy.sum()):
                    supported = np.maximum(supported, occupancy)
            values[frame, category] = mask_feature(supported)
    return values


def closing_cycles(gripper):
    """Intervals around an open→closed→open gripper cycle, from state feedback."""
    open_at = None
    closed_at = None
    for i, value in enumerate(gripper):
        if closed_at is not None:
            if value >= OPEN_THRESHOLD:
                yield open_at, closed_at, i
                open_at, closed_at = i, None
        elif value >= OPEN_THRESHOLD and open_at is None:
            open_at = i
        elif open_at is not None and value <= CLOSE_THRESHOLD:
            closed_at = i
    if closed_at is not None:
        yield open_at, closed_at, len(gripper) - 1


def infer_cycle_targets(base, states, projection):
    """Conservative weak labels from gripper closure and jaw proximity.

    Uncertain or competing arm intervals stay unlabeled. These are pseudo-labels,
    not an object grasp/success annotation.
    """
    targets = np.full(len(states), -1, np.int8)
    anchors = np.full((len(states), 2), np.nan, np.float32)
    conflicts = np.zeros(len(states), bool)
    counts = Counter()
    for side, start, categories in (("left", 0, (0,)), ("right", 6, (1, 2))):
        for opened, closed, released in closing_cycles(states[:, start + 5]):
            best_by_category = {}
            for tick in range(max(opened, closed - 15), closed + 1, 3):
                try:
                    point = projection.pixel(side, states[tick, start:start + 6])
                except ValueError:
                    continue
                if not np.isfinite(point).all() or not (0 <= point[0] < 640 and 0 <= point[1] < 480):
                    continue
                for category in categories:
                    distance = distance_to_mask(base[tick, category], point)
                    if np.isfinite(distance) and (category not in best_by_category or distance < best_by_category[category][0]):
                        best_by_category[category] = (distance, point)
            ranked = sorted(best_by_category.items(), key=lambda entry: entry[1][0])
            if not ranked or ranked[0][1][0] > 36 or (len(ranked) > 1 and ranked[1][1][0] - ranked[0][1][0] < 10):
                counts["uncertain_cycles"] += 1
                continue
            category, (_, point) = ranked[0]
            begin = max(opened, closed - 120)
            end = min(len(states), released + 1)
            if end <= begin:
                continue
            prior = targets[begin:end]
            overlap = prior >= 0
            conflicts[begin:end] |= overlap & (prior != category)
            targets[begin:end] = category
            anchors[begin:end] = point
            counts[CATEGORIES[category] + "_cycles"] += 1
    targets[conflicts] = -1
    anchors[conflicts] = np.nan
    return targets, anchors, counts


def convert_episode(variant, base, state, footprint=None, projection=None):
    counts = Counter()
    if variant == "mask_only":
        result = base.copy().reshape(-1, 3, OBJECT_SIZE)
        result[:, :, 1:5] = 0
        return result.reshape(len(base), -1), counts
    filtered = supported_features(base, footprint)
    if variant == "instance_slots":
        return np.stack([feature_transform(variant, row) for row in filtered]), counts
    targets, anchors, counts = infer_cycle_targets(filtered, state, projection)
    result = []
    for i, row in enumerate(filtered):
        category = int(targets[i])
        result.append(feature_transform(variant, row, None if category < 0 else category,
                                       None if category < 0 else anchors[i]))
    for i, category in enumerate(CATEGORIES):
        counts[category + "_frames"] = int(np.sum(targets == i))
    counts["unlabeled_frames"] = int(np.sum(targets < 0))
    return np.stack(result), counts


def matrix(column, width):
    arr = column.combine_chunks().values.to_numpy().reshape(-1, width)
    return np.asarray(arr, dtype=np.float32)


def build_dataset(source, output, variant):
    from lerobot.datasets.compute_stats import aggregate_feature_stats
    names = feature_names(variant)
    dimension = len(names)
    info = read_json(source / "meta/info.json")
    manifest = read_json(source / "preprocessing.json")
    episodes = {ep["episode_index"]: ep for file in (source/"meta/episodes").rglob("*.parquet")
                for ep in pq.read_table(file).to_pylist()}
    if len(episodes) != info["total_episodes"]:
        raise ValueError("Metadata episode count mismatch")
    shutil.copytree(source / "meta", output / "meta")
    shutil.copytree(source / "videos", output / "videos", copy_function=link_or_copy)
    stats, counts, processed = {}, Counter(), set()
    projection = None
    if variant == "target_conditioned":
        from table_sort_control import JawProjection
        projection = JawProjection()
    for file in sorted((source / "data").rglob("*.parquet")):
        table = pq.read_table(file)
        base = matrix(table[FEATURE], 3 * OBJECT_SIZE)
        state = matrix(table["observation.state"], 12)
        ids = table["episode_index"].to_numpy()
        frames = table["frame_index"].to_numpy()
        values = np.empty((len(table), dimension), np.float32)
        for ep in np.unique(ids):
            mask = ids == ep
            if ep in processed or not np.array_equal(frames[mask], np.arange(episodes[ep]["length"])):
                raise ValueError("Expected one complete contiguous episode per source shard")
            footprint = first_tray_mask(source, episodes[ep]) if variant != "mask_only" else None
            result, labels = convert_episode(variant, base[mask], state[mask], footprint, projection)
            values[mask] = result
            stats[int(ep)] = episode_stats(result)
            processed.add(ep)
            counts.update(labels)
            print(f"{variant}: episode {ep} rows={len(result)} labels={dict(labels)}", flush=True)
        if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
            raise ValueError("Invalid environment observations")
        array = pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), dimension)
        index = table.schema.get_field_index(FEATURE)
        metadata = dict(table.schema.metadata or {})
        hf = json.loads(metadata[b"huggingface"])
        hf.pop("fingerprint", None)
        hf["info"]["features"][FEATURE]["length"] = dimension
        converted = table.set_column(index, FEATURE, array).replace_schema_metadata({**metadata, b"huggingface": json.dumps(hf).encode()})
        dest = output / file.relative_to(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(converted, dest, compression="zstd")
    if processed != set(episodes):
        raise ValueError("Missing episodes")
    for file in (output/"meta/episodes").rglob("*.parquet"):
        table = pq.read_table(file)
        ids = table["episode_index"].to_pylist()
        for key in stats[ids[0]]:
            column = f"stats/{FEATURE}/{key}"
            array = pa.array([stats[i][key].tolist() for i in ids])
            index = table.schema.get_field_index(column)
            table = table.set_column(index, column, array) if index >= 0 else table.append_column(column, array)
        pq.write_table(table, file)
    info["features"][FEATURE].update(shape=[dimension], names=names)
    write_json(output/"meta/info.json", info)
    stats_json = read_json(source/"meta/stats.json")
    stats_json[FEATURE] = {k: v.tolist() for k,v in aggregate_feature_stats(list(stats.values())).items()}
    write_json(output/"meta/stats.json", stats_json)
    write_json(output/"preprocessing.json", {**manifest, "variant": variant, "variant_version": 1,
                "variant_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "source_prepared": str(source), "dimensions": dimension, "weak_labels": dict(counts)})
    print(f"Prepared {variant}: {len(processed)} episodes, {dimension} features; {dict(counts)}", flush=True)


def check_dataset(root, variant):
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.factory import make_dataset
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.utils.feature_utils import dataset_to_policy_features
    manifest = read_json(root / "preprocessing.json")
    if (manifest["variant"] != variant or manifest["variant_code_sha256"] !=
            hashlib.sha256(Path(__file__).read_bytes()).hexdigest()):
        raise ValueError(f"Stale variant: {root}; regenerate in a new destination")
    cfg = TrainPipelineConfig(dataset=DatasetConfig("local/table_clearing_act", root=str(root), video_backend="pyav"),
                              policy=ACTConfig(device="cpu", push_to_hub=False))
    dataset = make_dataset(cfg)
    features = dataset_to_policy_features(dataset.features)
    cfg.policy.input_features = {k:v for k,v in features.items() if k.startswith("observation.")}
    cfg.policy.output_features = {"action": features["action"]}
    cfg.policy.validate_features()
    dimension = len(feature_names(variant))
    assert cfg.policy.env_state_feature.shape == (dimension,)
    for idx in (0, len(dataset)//2, len(dataset)-1):
        sample = dataset[idx]
        assert sample[FEATURE].shape == (dimension,) and sample["observation.state"].shape == (12,)
        assert sample["action"].shape == (cfg.policy.chunk_size, 12)
        assert np.isfinite(sample[FEATURE].numpy()).all()
    print(f"ACT contract verified: {variant}: {dataset.num_episodes} episodes, {len(dataset)} frames, {dimension} inputs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "check"))
    parser.add_argument("variant", choices=(*VARIANTS, "all"))
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--dest", type=Path, default=DEST)
    args = parser.parse_args()
    for variant in VARIANTS if args.variant == "all" else (args.variant,):
        dest = args.dest / variant / "table_clearing"
        if args.command == "prepare" and not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                stage = Path(tmp)/"dataset"
                build_dataset(args.source, stage, variant)
                stage.rename(dest)
        check_dataset(dest, variant)


if __name__ == "__main__":
    main()
