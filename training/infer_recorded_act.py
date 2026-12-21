"""Run a saved ACT policy on recorded XLeRobot observations without connecting to hardware."""
import argparse
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from train_labeled_act import CATEGORIES


def load_policy(task):
    checkpoint = Path(__file__).resolve().parent / 'outputs/act_labeled' / task / 'checkpoints/020000/pretrained_model'
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = PreTrainedConfig.from_pretrained(str(checkpoint), local_files_only=True)
    config.device = device
    config.pretrained_backbone_weights = None  # Full backbone is already in model.safetensors.
    policy = ACTPolicy.from_pretrained(str(checkpoint), config=config, strict=True).eval()
    pre, post = make_pre_post_processors(config, pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": device}})
    return policy, pre, post


@torch.inference_mode()
def run(task, episode, frame):
    dataset_root = Path("data/act_prepared") / task
    dataset = LeRobotDataset(f'local/{task}_act', root=dataset_root, video_backend='pyav')
    policy, pre, post = load_policy(task)
    if episode is not None and not 0 <= episode < dataset.num_episodes:
        raise ValueError(f'episode must be in 0..{dataset.num_episodes - 1}')
    errors = []
    for ep in range(dataset.num_episodes) if episode is None else [episode]:
        meta = dataset.meta.episodes[ep]
        start, length = int(meta['dataset_from_index']), int(meta['length'])
        frames = [frame] if frame is not None else [length * i // 4 for i in (1, 2, 3)]
        for offset in frames:
            if not 0 <= offset < length:
                raise ValueError(f'frame must be in 0..{length - 1} for episode {ep}')
            row = dataset[start + offset]
            batch = pre({key: row[key] for key in policy.config.input_features})
            chunk = policy.predict_action_chunk(batch)
            first = post(chunk[:, 0])[0].cpu()
            actual = row['action'].cpu()
            if first.shape != actual.shape or not torch.isfinite(first).all():
                raise ValueError(f'Invalid predicted action at episode {ep} frame {offset}')
            errors.append((first - actual).abs().mean().item())
            if episode is not None:
                print(f'episode={ep} frame={offset} predicted={first.numpy().round(2).tolist()}')
                print(f'recorded={actual.numpy().round(2).tolist()}')
    print(f'{task}: samples={len(errors)} first_action_MAE={np.mean(errors):.3f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=[*CATEGORIES, 'all'])
    parser.add_argument('--episode', type=int)
    parser.add_argument('--frame', type=int)
    args = parser.parse_args()
    if args.frame is not None and args.episode is None:
        parser.error('--frame requires --episode')
    for name in CATEGORIES if args.task == 'all' else [args.task]:
        run(name, args.episode, args.frame)
