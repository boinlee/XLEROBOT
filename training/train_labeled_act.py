"""Prepare labeled LeRobot v3 datasets and train a separate ACT for one task."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


CATEGORIES = {
    "cloth_picking": ("cleaning_cloth",),
    "cloth_placing": ("cleaning_cloth",),
    "stain_wiping": ("cleaning_cloth", "stain"),
    "table_clearing": ("plate", "cup", "trash"),
}
FEATURE = "observation.environment_state"
CAMERA = "observation.images.head"
GRID_WIDTH, GRID_HEIGHT = 24, 18
OBJECT_SIZE = 5 + GRID_WIDTH * GRID_HEIGHT
FORMAT_VERSION = 1


def encode_objects(task, masks, boxes):
    """Shared train/inference encoder. Supply binary HxW masks and pixel xywh boxes by class.

    Supply an all-zero mask and a None box for each absent object. Output order
    is CATEGORIES[task], each with [visible,x/W,y/H,w/W,h/H,18x24 mask occupancy].
    """
    parts = []
    for category in CATEGORIES[task]:
        mask = np.asarray(masks[category])
        if mask.ndim != 2:
            raise ValueError(f"Expected 2D mask for {category}")
        height, width = mask.shape
        binary = np.ascontiguousarray(mask != 0, dtype=np.uint8)
        box = boxes[category]
        measured_box = cv2.boundingRect(binary)
        if tuple((0, 0, 0, 0) if box is None else box) != measured_box:
            raise ValueError(f"{category} box {box} disagrees with mask bounds {measured_box}")
        x, y, w, h = measured_box
        geometry = np.array([float(w > 0), x / width, y / height, w / width, h / height], np.float32)
        occupancy = cv2.resize(binary.astype(np.float32), (GRID_WIDTH, GRID_HEIGHT), interpolation=cv2.INTER_AREA)
        parts.extend((geometry, occupancy.ravel()))
    return np.concatenate(parts).clip(0, 1)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")


def source_signature(source, labels):
    digest = hashlib.sha256()
    for base, paths in [
        (source, sorted(p for name in ("meta", "data", "videos") for p in (source / name).rglob("*") if p.is_file())),
        (labels, [labels / "frames.jsonl", *sorted(labels.rglob("*.png"))]),
    ]:
        for path in paths:
            st = path.stat()
            digest.update(f"{path.relative_to(base)}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    return {"format_version": FORMAT_VERSION, "source": str(source), "labels": str(labels),
            "input_signature": digest.hexdigest()}


def observation_matrix(source, labels, task, info):
    height, width, _ = info["features"][CAMERA]["shape"]
    episode_paths = sorted((source / "meta/episodes").rglob("*.parquet"))
    episodes = {}
    for path in episode_paths:
        for ep in pq.read_table(path, columns=["episode_index", "length", "dataset_from_index", "dataset_to_index",
                f"videos/{CAMERA}/chunk_index", f"videos/{CAMERA}/file_index", f"videos/{CAMERA}/from_timestamp"]).to_pylist():
            episodes[ep["episode_index"]] = ep
    if len(episodes) != info["total_episodes"]:
        raise ValueError("Episode metadata count mismatch")
    values = np.empty((info["total_frames"], OBJECT_SIZE * len(CATEGORIES[task])), dtype=np.float32)
    seen = 0
    with (labels / "frames.jsonl").open() as lines:
        for index, line in enumerate(lines):
            row = json.loads(line)
            try:
                ep = episodes[row["episode_index"]]
                frame = index - ep["dataset_from_index"]
                video = info["video_path"].format(video_key=CAMERA, chunk_index=ep[f"videos/{CAMERA}/chunk_index"],
                                                   file_index=ep[f"videos/{CAMERA}/file_index"])
                video_frame = round(info["fps"] * ep[f"videos/{CAMERA}/from_timestamp"]) + frame
                if not (0 <= frame < ep["length"] and frame == row["frame_index"] and index == row["index"]
                        and video == row["video"] and video_frame == row["video_frame"] and index < len(values)):
                    raise ValueError("Label/data frame alignment mismatch")
                records = row["objects"] if "objects" in row else [row]
                if task == "stain_wiping":
                    records = [row, row["stain"]]
                if sorted(s["category"] for s in records) != sorted(CATEGORIES[task]):
                    raise ValueError("Expected exactly one record per configured category")
                masks, boxes = {}, {}
                for record in records:
                    category = record["category"]
                    mask = cv2.imread(str(labels / record["mask"]), cv2.IMREAD_GRAYSCALE)
                    if mask is None or mask.shape != (height, width) or cv2.countNonZero(mask) != record["area"]:
                        raise ValueError(f"Invalid mask dimensions or area for {category}")
                    masks[category], boxes[category] = mask, record["bbox_xywh"]
                values[index] = encode_objects(task, masks, boxes)
            except (IndexError, KeyError, ValueError) as exc:
                raise ValueError(f"{labels}/frames.jsonl line {index + 1}: {exc}") from exc
            seen += 1
            if seen % 5000 == 0:
                print(f"{task}: encoded {seen}/{len(values)} labeled frames", flush=True)
    if seen != len(values):
        raise ValueError(f"Missing frames: {seen} label rows for {len(values)} data rows")
    return values, episodes


def episode_stats(values):
    stats = {"min": values.min(axis=0), "max": values.max(axis=0),
             "mean": values.mean(axis=0, dtype=np.float64), "std": values.std(axis=0, dtype=np.float64),
             "count": np.array([len(values)])}
    for q, array in zip((1, 10, 50, 90, 99), np.quantile(values, [0.01, 0.1, 0.5, 0.9, 0.99], axis=0)):
        stats[f"q{q:02}"] = array
    return stats


def link_or_copy(source, dest):
    try:
        os.link(source, dest)
    except OSError:
        shutil.copy2(source, dest)


def build(source, labels, dest, task, signature):
    from lerobot.datasets.compute_stats import aggregate_feature_stats

    info = read_json(source / "meta/info.json")
    if info["fps"] != 30:
        raise ValueError(f"Expected 30 FPS, found {info['fps']}")
    values, episodes = observation_matrix(source, labels, task, info)
    dim = values.shape[1]
    shutil.copytree(source / "meta", dest / "meta")
    shutil.copytree(source / "videos", dest / "videos", copy_function=link_or_copy)
    stats = {i: episode_stats(values[e["dataset_from_index"]:e["dataset_to_index"]]) for i, e in episodes.items()}
    covered = np.zeros(len(values), dtype=bool)
    for path in sorted((source / "data").rglob("*.parquet")):
        table = pq.read_table(path)
        indices = table["index"].to_numpy()
        episode_ids = table["episode_index"].to_numpy()
        starts = {i: episodes[i]["dataset_from_index"] for i in np.unique(episode_ids)}
        if (np.any(indices < 0) or np.any(indices >= len(covered)) or np.any(covered[indices])
                or len(np.unique(indices)) != len(indices)
                or not np.array_equal(table["frame_index"].to_numpy() +
                    np.array([starts[i] for i in episode_ids]), indices)):
            raise ValueError(f"Unexpected dataset indices in {path}")
        covered[indices] = True
        array = pa.FixedSizeListArray.from_arrays(pa.array(values[indices].ravel()), dim)
        table = table.append_column(FEATURE, array)
        metadata = dict(table.schema.metadata or {})
        hf = json.loads(metadata[b"huggingface"])
        hf.pop("fingerprint", None)
        hf["info"]["features"][FEATURE] = {"feature": {"dtype": "float32", "_type": "Value"}, "length": dim, "_type": "List"}
        metadata[b"huggingface"] = json.dumps(hf).encode()
        out = dest / path.relative_to(source)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table.replace_schema_metadata(metadata), out, compression="zstd")
    if not covered.all():
        raise ValueError("Source parquet rows do not cover all frames")
    for path in sorted((dest / "meta/episodes").rglob("*.parquet")):
        table = pq.read_table(path)
        ids = table["episode_index"].to_pylist()
        for key in stats[ids[0]]:
            table = table.append_column(f"stats/{FEATURE}/{key}", pa.array([stats[i][key].tolist() for i in ids]))
        pq.write_table(table, path)
    names = ["present", "x", "y", "w", "h"] + [f"mask_{y}_{x}" for y in range(GRID_HEIGHT) for x in range(GRID_WIDTH)]
    info["features"][FEATURE] = {"dtype": "float32", "shape": [dim],
                                 "names": [f"{c}.{n}" for c in CATEGORIES[task] for n in names]}
    write_json(dest / "meta/info.json", info)
    global_stats = read_json(dest / "meta/stats.json")
    global_stats[FEATURE] = {k: v.tolist() for k, v in aggregate_feature_stats(list(stats.values())).items()}
    write_json(dest / "meta/stats.json", global_stats)
    write_json(dest / "preprocessing.json", {**signature, "task": task, "categories": CATEGORIES[task],
               "mask_width": GRID_WIDTH, "mask_height": GRID_HEIGHT, "feature": FEATURE})
    if source_signature(source, labels) != signature:
        raise ValueError("Source or annotations changed during preparation")


def prepare(source, labels, dest, task):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with (dest.parent / f".{task}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        signature = source_signature(source, labels)
        if dest.exists():
            manifest = read_json(dest / "preprocessing.json")
            if any(manifest.get(k) != v for k, v in signature.items()):
                raise ValueError(f"Inputs changed since {dest} was created. Use a new --prepared-dir.")
            print(f"Prepared dataset current: {dest}", flush=True)
            return
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=f".{task}-") as tmp:
            staged = Path(tmp) / "dataset"
            staged.mkdir()
            build(source, labels, staged, task, signature)
            staged.rename(dest)
    print(f"Prepared dataset: {dest}", flush=True)


def check(dest, task):
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.factory import make_dataset
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.utils.feature_utils import dataset_to_policy_features

    policy = ACTConfig(device="cpu", push_to_hub=False)
    cfg = TrainPipelineConfig(dataset=DatasetConfig(f"local/{task}_act", root=str(dest), video_backend="pyav"),
                              policy=policy)
    dataset = make_dataset(cfg)
    features = dataset_to_policy_features(dataset.features)
    policy.input_features = {k: v for k, v in features.items() if k.startswith("observation.")}
    policy.output_features = {"action": features["action"]}
    policy.validate_features()
    dim = OBJECT_SIZE * len(CATEGORIES[task])
    if policy.env_state_feature != features[FEATURE] or policy.env_state_feature.shape != (dim,):
        raise ValueError("ACT environment feature not recognized")
    for idx in (0, len(dataset) // 2, len(dataset) - 1):
        sample = dataset[idx]
        vec = sample[FEATURE].numpy()
        if (vec.shape != (dim,) or not np.isfinite(vec).all() or vec.min() < 0 or vec.max() > 1
                or sample[CAMERA].shape[0] != 3 or sample["observation.state"].shape != (12,)
                or sample["action"].shape != (policy.chunk_size, 12)):
            raise ValueError(f"Invalid ACT sample at {idx}")
    print(f"Checked {task}: {dataset.num_episodes} episodes, {len(dataset)} frames, {dim} label values/frame")


def saved_checkpoints(directory):
    return sorted((p for p in directory.glob("[0-9]*") if p.name.isdigit()
                   and (p / ".complete").is_file()), key=lambda p: int(p.name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "check", "train"])
    parser.add_argument("task", choices=CATEGORIES)
    parser.add_argument("--datasets-dir", type=Path, default=Path('data'))
    parser.add_argument("--prepared-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    task = args.task
    base = args.datasets_dir.expanduser().resolve()
    dest = ((args.prepared_dir or base / "act_prepared").expanduser() / task).resolve()
    source = base / f"{task}_30fps"
    labels = base / f"{task}_30fps_labels"
    if args.command == "prepare":
        prepare(source, labels, dest, task)
    elif args.command == "check":
        check(dest, task)
    else:
        output = (args.output_dir or Path(__file__).parent / "outputs/act_labeled" / task).expanduser().resolve()
        if min(args.steps, args.batch_size) < 1 or args.num_workers < 0:
            parser.error("steps and batch size must be positive, workers nonnegative")
        manifest = read_json(dest / "preprocessing.json")
        if manifest["task"] != task or manifest.get("input_signature") != source_signature(source, labels)["input_signature"]:
            parser.error("Prepared dataset is stale. Run prepare with a new --prepared-dir.")
        output.parent.mkdir(parents=True, exist_ok=True)
        settings_file = output.parent / f".{output.name}.settings.json"
        settings = {"task": task, "dataset": str(dest), "signature": manifest["input_signature"],
                    "batch_size": args.batch_size, "steps": args.steps, "device": args.device}
        if settings_file.exists():
            if read_json(settings_file) != settings:
                parser.error("기존 실행의 데이터 또는 학습 설정이 다릅니다. 새 --run-dir를 지정하세요.")
        else:
            if output.exists():
                parser.error("기존 출력의 설정을 확인할 수 없습니다. 새 --run-dir를 지정하세요.")
            temp = settings_file.with_suffix(".tmp")
            write_json(temp, settings)
            temp.replace(settings_file)

        checkpoints = saved_checkpoints(output / "checkpoints")
        if checkpoints:
            latest = checkpoints[-1]
            if int(latest.name) == args.steps:
                print(f"{task}: {args.steps}스텝 완료. 다음 태스크로 이동합니다.")
                return
            print(f"{task}: {int(latest.name)}스텝부터 재개합니다.", flush=True)
            command = [f"--config_path={latest}/pretrained_model/train_config.json",
                       "--resume=true", f"--output_dir={output}"]
        else:
            if output.exists():
                # LeRobot requires a fresh output directory when starting at zero.
                archive = Path(tempfile.mkdtemp(prefix=f".{output.name}-interrupted-", dir=output.parent))
                output.rename(archive / output.name)
            print(f"{task}: 0스텝부터 시작합니다.", flush=True)
            command = [f"--dataset.repo_id=local/{task}_act", f"--dataset.root={dest}", "--dataset.video_backend=pyav",
                   "--policy.type=act", f"--policy.device={args.device}", "--policy.push_to_hub=false",
                   "--wandb.enable=false", "--env_eval_freq=0", "--eval_steps=0",
                   f"--steps={args.steps}", "--save_freq=1000", f"--batch_size={args.batch_size}",
                   f"--num_workers={args.num_workers}", f"--output_dir={output}"]
        from lerobot.scripts import lerobot_train
        save = lerobot_train.save_checkpoint

        def save_atomically(*, checkpoint_dir, **kwargs):
            checkpoint_dir.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=checkpoint_dir.parent, prefix=".saving-") as tmp:
                staged = Path(tmp) / checkpoint_dir.name
                save(checkpoint_dir=staged, **kwargs)
                (staged / ".complete").touch()
                os.sync()
                staged.rename(checkpoint_dir)
                os.sync()
            for old in saved_checkpoints(checkpoint_dir.parent)[:-2]:
                shutil.rmtree(old)

        lerobot_train.save_checkpoint = save_atomically
        sys.argv = ["lerobot-train", *command]
        lerobot_train.main()


if __name__ == "__main__":
    main()
