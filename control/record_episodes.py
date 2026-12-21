#!/usr/bin/env python3
"""Record the verified SSH dual-arm teleop into a local LeRobot dataset."""
import re
import os
import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
import tempfile
import time
from types import SimpleNamespace

import cv2
import numpy as np

from configuration import JOINTS
from recording.camera_client import CameraStream

ROOT = Path(__file__).resolve().parent
NAMES = [f'{side}_arm_{joint}.pos' for side in ('left', 'right') for joint in JOINTS]


def features_for(images):
    features = {key: {'dtype': 'float32', 'shape': (12,), 'names': NAMES}
                for key in ('observation.state', 'action')}
    features.update({'observation.images.'+name: {'dtype': 'video', 'shape': tuple(image.shape),
                     'names': ['height', 'width', 'channels']} for name, image in images.items()})
    return features


def open_dataset(a, features):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.configs import RGBEncoderConfig
    encoder = RGBEncoderConfig(vcodec='h264', crf=23, preset='veryfast')
    kwargs = dict(repo_id=a.repo_id, root=a.root, video_backend='pyav',
                  rgb_encoder=encoder, image_writer_threads=4)
    if a.resume:
        if not (a.root/'meta/info.json').exists():
            raise ValueError('--resume 대상 데이터셋이 없습니다.')
        info = json.loads((a.root/'meta/info.json').read_text())
        if info.get('total_episodes') == 0 and info.get('total_frames') == 0:
            # LeRobot's metadata loader expects episode parquet files on resume
            # and otherwise falls back to the Hub, even for a local empty dataset.
            if info['fps'] != a.fps:
                raise ValueError('기존 데이터셋 fps가 다릅니다.')
            for key, spec in features.items():
                old = info['features'].get(key, {})
                if old.get('dtype') != spec['dtype'] or tuple(old.get('shape', ())) != tuple(spec['shape']) or old.get('names') != spec.get('names'):
                    raise ValueError('기존 데이터셋 feature가 다릅니다: '+key)
            allowed = {'meta/info.json', 'recording_profile.json'}
            for path in a.root.rglob('*'):
                if path.is_dir() and not path.is_symlink():
                    continue
                name = path.relative_to(a.root).as_posix()
                temporary_frame = re.fullmatch(r'images/observation[.]images[.][^/]+/episode-000000/frame-[0-9]+[.]png', name)
                if path.is_symlink() or (name not in allowed and not temporary_frame):
                    raise ValueError(f'빈 데이터셋에 확인이 필요한 파일이 있습니다: {name}')
            backup = a.root.with_name(a.root.name+f'_empty_backup_{time.time_ns()}')
            a.root.rename(backup)
            print('에피소드 0개: 기존 폴더와 미저장 프레임을 백업하고 로컬 수집을 시작합니다:', backup)
            return LeRobotDataset.create(fps=a.fps, features=features, robot_type='xlerobot_dual_arm_ssh', **kwargs)
        ds = LeRobotDataset.resume(**kwargs)
        for key, spec in features.items():
            old = ds.features[key]
            if old['dtype'] != spec['dtype'] or tuple(old['shape']) != tuple(spec['shape']) or old.get('names') != spec.get('names'):
                raise ValueError('기존 데이터셋 feature가 다릅니다: '+key)
        if ds.fps != a.fps:
            raise ValueError('기존 데이터셋 fps가 다릅니다.')
        return ds
    if a.root.exists():
        raise ValueError('폴더가 이미 있습니다. 이어서 수집할 때 --resume을 사용하세요: '+str(a.root))
    a.root.parent.mkdir(parents=True, exist_ok=True)
    return LeRobotDataset.create(fps=a.fps, features=features, robot_type='xlerobot_dual_arm_ssh', **kwargs)


def start_view(a, cameras):
    if a.no_view:
        return None
    from recording.live_view import LiveView
    view = LiveView(cameras)
    view.start()
    return view


def preview(a):
    with CameraStream(a.host, a.identity, a.cameras) as cameras:
        view = start_view(a, cameras)
        if view:
            input('카메라 창을 확인하세요. Enter=종료: ')
            view.close()
        images, _ = cameras.frames()
        for name, image in images.items():
            path = ROOT/'reports'/f'camera-preview-{name}.jpg'
            cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            print('Preview:', path, 'shape:', image.shape)


def self_test():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    with tempfile.TemporaryDirectory(prefix='xlerobot-recording-test-') as tmp:
        a = SimpleNamespace(root=Path(tmp)/'dataset', repo_id='local/test_dual', fps=10, resume=False)
        images = {'head': np.zeros((64, 96, 3), dtype=np.uint8)}
        ds = open_dataset(a, features_for(images))
        ds.finalize()
        a.resume = True
        ds = open_dataset(a, features_for(images))
        assert ds.num_episodes == 0
        for i in range(10):
            ds.add_frame({'observation.state': np.zeros(12, dtype=np.float32),
                          'action': np.full(12, i/10, dtype=np.float32),
                          'observation.images.head': images['head'], 'task': 'test'})
        ds.save_episode(parallel_encoding=False)
        ds.finalize()
        a.resume = True
        ds = open_dataset(a, features_for(images))
        for _ in range(5):
            ds.add_frame({'observation.state': np.zeros(12, dtype=np.float32),
                          'action': np.zeros(12, dtype=np.float32),
                          'observation.images.head': images['head'], 'task': 'test'})
        ds.save_episode(parallel_encoding=False)
        ds.finalize()
        ds = LeRobotDataset(a.repo_id, root=a.root, video_backend='pyav')
        assert len(ds) == 15 and ds.num_episodes == 2
        assert tuple(ds[0]['observation.state'].shape) == (12,)
        assert tuple(ds[0]['observation.images.head'].shape) == (3, 64, 96)
        print('PASS: 12-axis state/action + H264 video, save, resume, readback; no hardware accessed')


def record(a):
    from teleop_leaders import main as teleop
    from recording.gui_engine import DatasetLease
    profile = {'repo_id': a.repo_id, 'fps': a.fps, 'control_hz': a.hz, 'gain': a.gain, 'rate': a.rate,
               'joint_names': NAMES, 'camera_sources': a.cameras, 'task': a.task,
               'action_semantics': 'absolute normalized follower goals after teleop limiting',
               'leader_layout': json.loads((ROOT/'leader_layout.json').read_text()),
               'leader_calibration_hashes': {side: hashlib.sha256((ROOT/'leader_calibration'/f'leader-{side}.json').read_bytes()).hexdigest() for side in ('left', 'right')}}
    with DatasetLease(a.root), CameraStream(a.host, a.identity, a.cameras) as cameras:
        view = start_view(a, cameras)
        images, _ = cameras.frames()
        profile_path = a.root/'recording_profile.json'
        if a.resume:
            old = json.loads(profile_path.read_text())
            for key in ('repo_id', 'fps', 'control_hz', 'gain', 'rate', 'joint_names', 'camera_sources', 'leader_layout', 'leader_calibration_hashes'):
                if old[key] != profile[key]:
                    raise ValueError('수집 설정이 바뀌었습니다. 새 데이터셋을 사용하세요: '+key)
        ds = open_dataset(a, features_for(images))
        profile_path.write_text(json.dumps(profile, ensure_ascii=False, indent=2)+'\n')
        count = 0
        try:
            while count < a.episodes:
                print(f'\n저장된 에피소드: {ds.num_episodes}. 이번 세션 {count}/{a.episodes}')
                if input('작업 시작 자세와 물체를 준비하세요. Enter=다음 녹화 / q=종료: ').strip().lower() == 'q':
                    break
                timing = []
                first = None
                captured = 0

                def on_frame(leader, response, now):
                    nonlocal first, captured
                    if first is None:
                        first = now
                    if now+1e-6 < first+captured/a.fps:
                        return
                    if now-(first+captured/a.fps) > .15:
                        raise RuntimeError('녹화 루프가 목표 fps에서 0.15초 이상 지연됐습니다. 이번 시연은 저장하지 마세요.')
                    images, stamps = cameras.frames()
                    ds.add_frame({'observation.state': np.array([response['positions'][n] for n in NAMES], dtype=np.float32),
                                  'action': np.array([response['goals'][n] for n in NAMES], dtype=np.float32),
                                  **{'observation.images.'+n: image for n, image in images.items()}, 'task': a.task})
                    timing.append({'pc_control_monotonic': now, 'seq': response['seq'], 'cameras': stamps})
                    captured += 1

                args = SimpleNamespace(side='both', seconds=a.episode_seconds, motion=True,
                                       start_mode='relative',
                                       gain=a.gain, rate=a.rate, hz=a.hz, host=a.host, identity=a.identity)
                teleop(args, on_frame=on_frame)
                print('녹화 종료. 팔로워 토크가 꺼졌으므로 팔을 받쳐 주세요. frames:', captured)
                choice = input('s=저장 / r=버리고 다시 / q=버리고 종료: ').strip().lower()
                if choice == 's' and captured >= 2:
                    index = ds.num_episodes
                    ds.save_episode(parallel_encoding=False)
                    sidecar = a.root/'timing';sidecar.mkdir(exist_ok=True)
                    (sidecar/f'episode_{index:06d}.json').write_text(json.dumps(timing)+'\n')
                    count += 1
                    print('Saved episode:', index, 'frames:', captured)
                else:
                    ds.clear_episode_buffer()
                    if choice == 'q':
                        break
        finally:
            if view:
                view.close()
            if ds.has_pending_frames():
                ds.clear_episode_buffer()
            ds.finalize()
            print('데이터셋 저장 위치:', a.root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-id', default='local/xlerobot_dual_arm')
    p.add_argument('--root', type=Path, default=Path('data/xlerobot_dual_arm'))
    p.add_argument('--task', default='물체를 집어 지정한 위치에 놓기')
    p.add_argument('--episodes', type=int, default=1, help='이번 실행에서 추가로 저장할 에피소드 수')
    p.add_argument('--episode-seconds', type=float, default=30)
    p.add_argument('--fps', type=int, default=20)
    p.add_argument('--hz', type=float, default=50)
    p.add_argument('--gain', type=float, default=1)
    p.add_argument('--rate', type=float, default=300)
    p.add_argument('--cameras', type=lambda x: x.split(','), default=['top'])
    p.add_argument('--host', default=os.getenv('XLE_HOST'))
    p.add_argument('--identity', type=Path, default=os.getenv('XLE_IDENTITY'))
    p.add_argument('--resume', action='store_true')
    p.add_argument('--preview', action='store_true')
    p.add_argument('--no-view', action='store_true', help='Rerun 카메라 창을 띄우지 않음')
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--motion', action='store_true', help='Permit physical recording with leaders')
    a = p.parse_args()
    if not a.self_test and not a.preview and not a.motion:
        p.error('Recording moves the arms. Use --motion only after checking the setup.')
    a.root = a.root.expanduser().resolve()
    if not 0 < a.fps <= a.hz <= 50 or not 0 < a.episode_seconds <= 600 or a.episodes < 1:
        p.error('fps/hz/duration/episodes 설정이 잘못됐습니다.')
    if a.self_test:
        return self_test()
    if a.preview:
        return preview(a)
    record(a)


if __name__ == '__main__':
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        main()
    except KeyboardInterrupt:
        print('중단됨. 진행 중 에피소드는 버렸고, 이전에 저장한 에피소드는 유지했습니다.')
    except Exception as e:
        print('녹화 중단:', e, file=sys.stderr)
        raise SystemExit(1)
