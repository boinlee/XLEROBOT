"""Run a trained comparison ACT on saved observations only.

Other controllers can import load_model and make_live_observation to use the
matching feature contract once a checkpoint is verified.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from table_act_variants import CATEGORIES, DEST, VARIANTS, feature_names, runtime_features
from train_labeled_act import CAMERA, FEATURE
from arm_teleop_common import keys


def make_live_observation(variant, rgb, positions, scene, selected=None, target_kind=None):
    names = keys(("left", "right"))
    return {
        CAMERA: torch.from_numpy(rgb).permute(2, 0, 1).float() / 255,
        "observation.state": torch.tensor([positions[name] for name in names], dtype=torch.float32),
        FEATURE: torch.from_numpy(runtime_features(variant, rgb, scene, selected, target_kind)),
    }


def load_model(checkpoint, variant, device=None):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    config = PreTrainedConfig.from_pretrained(str(checkpoint), local_files_only=True)
    config.device = device
    config.pretrained_backbone_weights = None
    if config.input_features[FEATURE].shape != (len(feature_names(variant)),):
        raise ValueError("Checkpoint/variant feature mismatch")
    policy = ACTPolicy.from_pretrained(str(checkpoint), config=config, strict=True).eval()
    pre, post = make_pre_post_processors(config, pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": device}})
    return policy, pre, post


@torch.inference_mode()
def predict(policy, pre, post, observation):
    chunk = post(policy.predict_action_chunk(pre(observation))[0]).cpu().numpy()
    if chunk.shape != (policy.config.chunk_size, 12) or not np.isfinite(chunk).all():
        raise ValueError("Invalid action chunk")
    return chunk


def main():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant", choices=VARIANTS)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--prepared", type=Path, default=DEST)
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--frame", type=int, default=0)
    args = p.parse_args()
    root = args.prepared / args.variant / "table_clearing"
    dataset = LeRobotDataset("local/table_clearing_act", root=root, video_backend="pyav")
    ep = dataset.meta.episodes[args.episode]
    if not 0 <= args.frame < int(ep["length"]):
        raise ValueError("Frame outside episode")
    row = dataset[int(ep["dataset_from_index"]) + args.frame]
    model, pre, post = load_model(args.checkpoint, args.variant)
    obs = {k: row[k] for k in model.config.input_features}
    chunk = predict(model, pre, post, obs)
    error = float(np.mean(np.abs(chunk[0] - row["action"].cpu().numpy())))
    print(f"{args.variant}: chunk={chunk.shape}, recorded first-action MAE={error:.3f}")


if __name__ == "__main__":
    main()
