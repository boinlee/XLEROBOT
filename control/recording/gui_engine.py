"""Single-owner recording worker. GUI never performs motor or dataset I/O."""
import fcntl
import hashlib
import json
from pathlib import Path
import queue
import shutil
import threading
import time
from types import SimpleNamespace

import numpy as np


class DatasetLease:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.file = None

    def __enter__(self):
        self.root.parent.mkdir(parents=True, exist_ok=True)
        self.file = (self.root.parent/('.'+self.root.name+'.recording.lock')).open('a')
        try:
            fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.file.close()
            self.file = None
            raise RuntimeError('다른 수집기가 이 데이터셋을 사용 중입니다.')
        return self

    def __exit__(self, *args):
        if self.file:
            self.file.close()
            self.file = None


def archive_dataset(root):
    root = Path(root)
    if root.is_symlink() or not (root/'meta/info.json').is_file():
        raise ValueError('삭제할 LeRobot 데이터셋 폴더를 확인할 수 없습니다.')
    trash = root.parent/'.trash'
    trash.mkdir(exist_ok=True)
    target = trash/(root.name+'-'+str(time.time_ns()))
    root.rename(target)
    return target


class RecordingEngine(threading.Thread):
    def __init__(self, events):
        super().__init__(daemon=False)
        self.events = events
        self.commands = queue.Queue()
        self.stop_recording = threading.Event()
        self.camera = self.dataset = self.lease = self.args = None
        self.pending_timing = []
        self.return_pose = None
        self.camera_signature = None
        self.dataset_features = None

    def emit(self, kind, **value):
        self.events.put((kind, value))

    def submit(self, command, **data):
        self.commands.put((command, data))

    def run(self):
        try:
            while True:
                command, data = self.commands.get()
                if command == 'shutdown':
                    break
                try:
                    getattr(self, '_'+command)(**data)
                except BaseException as e:
                    if command == 'record' and self.dataset is not None and self.dataset.has_pending_frames():
                        self.dataset.clear_episode_buffer()
                        self.pending_timing = []
                    report = Path(__file__).resolve().parents[1]/'reports/recording-app-errors.jsonl'
                    with report.open('a') as stream:
                        stream.write(json.dumps({'timestamp': time.time(), 'command': command,
                                                 'error': str(e)}, ensure_ascii=False)+'\n')
                    self.emit('error', message=str(e), dataset_ready=self.dataset is not None,
                              pending=bool(self.dataset is not None and self.dataset.has_pending_frames()))
        finally:
            try:
                self._close_dataset()
            finally:
                if self.camera:
                    self.camera.close()
                self.emit('closed')

    def _connect(self, args):
        signature = (args.host, str(args.identity), tuple(args.cameras))
        changed = self.camera_signature is not None and self.camera_signature != signature
        process = getattr(self.camera, 'process', None)
        dead = bool(self.camera and (getattr(self.camera, 'error', None) or (process is not None and process.poll() is not None)))
        if self.camera and (changed or dead):
            if changed:
                if self.dataset is not None and self.dataset.has_pending_frames():
                    raise ValueError('카메라를 바꾸기 전에 현재 시연을 저장하거나 버리세요.')
                self._close_dataset()
            self.camera.close()
            self.camera = None
        if self.camera:
            self.emit('connected', camera=self.camera, dataset_ready=self.dataset is not None)
            return
        from recording.camera_client import CameraStream
        self.camera = CameraStream(args.host, args.identity, args.cameras)
        self.camera_signature = signature
        self.emit('connected', camera=self.camera, dataset_ready=self.dataset is not None)

    def _close_dataset(self):
        try:
            if self.dataset is not None:
                try:
                    if self.dataset.has_pending_frames():
                        self.dataset.clear_episode_buffer()
                    self.dataset.finalize()
                finally:
                    self.dataset = None
        finally:
            if self.lease:
                self.lease.__exit__()
                self.lease = None

    def profile(self, args):
        from record_episodes import ROOT, NAMES
        return {'repo_id': args.repo_id, 'fps': args.fps, 'control_hz': args.hz,
                'gain': args.gain, 'rate': args.rate, 'joint_names': NAMES,
                'camera_sources': args.cameras, 'task': args.task,
                'action_semantics': 'absolute normalized follower goals after teleop limiting',
                'leader_layout': json.loads((ROOT/'leader_layout.json').read_text()),
                'leader_calibration_hashes': {s: hashlib.sha256((ROOT/'leader_calibration'/f'leader-{s}.json').read_bytes()).hexdigest() for s in ('left', 'right')}}

    def _open(self, args):
        from record_episodes import open_dataset, features_for
        self._connect(args)
        self._close_dataset()
        self.lease = DatasetLease(args.root).__enter__()
        try:
            args.resume = (args.root/'meta/info.json').is_file()
            profile = self.profile(args)
            if args.resume:
                old = json.loads((args.root/'recording_profile.json').read_text())
                for key in ('repo_id', 'fps', 'control_hz', 'gain', 'rate', 'joint_names', 'camera_sources', 'leader_layout', 'leader_calibration_hashes'):
                    if old[key] != profile[key]:
                        raise ValueError('기존 수집 설정과 다릅니다. 새로 시작을 사용하세요: '+key)
            images, _ = self.camera.frames()
            self.dataset_features = features_for(images)
            self.dataset = open_dataset(args, self.dataset_features)
            (args.root/'recording_profile.json').write_text(json.dumps(profile, ensure_ascii=False, indent=2)+'\n')
            self.args = args
            self.pending_timing = []
            self._state()
        except BaseException:
            self._close_dataset()
            raise

    def _state(self, message='준비 완료'):
        self.emit('ready', episodes=self.dataset.num_episodes if self.dataset is not None else 0,
                  root=str(self.args.root) if self.args else '', message=message,
                  dataset_ready=self.dataset is not None,
                  pending=bool(self.dataset is not None and self.dataset.has_pending_frames()),
                  camera_ok=bool(self.camera and not getattr(self.camera, 'error', None)))

    def _reopen_writer(self, args):
        # Video/metadata saving must not depend on a live camera connection.
        from record_episodes import open_dataset
        self._close_dataset()
        self.lease = DatasetLease(args.root).__enter__()
        try:
            args.resume = True
            self.dataset = open_dataset(args, self.dataset_features)
            self.args = args
            self.pending_timing = []
        except BaseException:
            self._close_dataset()
            raise

    def _remember_pose(self, pose):
        self.return_pose = pose
        path = Path(__file__).resolve().parents[1]/'reports/return-pose-latest.json'
        path.write_text(json.dumps(pose, indent=2)+'\n')
        self.emit('pose_ready', timestamp=pose['timestamp'])

    def _initial_pose(self, ready, args):
        if self.return_pose is None:
            from recording.return_pose import snapshot
            self._remember_pose(snapshot(args, ready))

    def _capture_pose(self, args):
        from recording.return_pose import capture_pose
        self._remember_pose(capture_pose(args))
        self._state('현재 팔로워 자세를 복귀 기준으로 저장했습니다. 모터는 켜지지 않았습니다.')

    def _teleop(self, args):
        from teleop_leaders import main as teleop
        shown = 0
        def frame(leader, response, now):
            nonlocal shown
            if now-shown > .2:
                self.emit('teleop_progress')
                shown = now
        control = SimpleNamespace(side='both', seconds=600, motion=True, gain=args.gain,
                                  rate=args.rate, hz=args.hz, host=args.host, identity=args.identity)
        teleop(control, on_frame=frame, arm_confirm=lambda: 'ARM', stop_event=self.stop_recording,
               on_ready=lambda ready: self._initial_pose(ready, args))
        self._state('텔레옵 종료 · 학습 데이터는 저장하지 않았습니다. 팔로워를 받쳐 주세요.')

    def _return_pose(self, args):
        from recording.return_pose import return_to_pose
        if self.return_pose is None:
            raise ValueError('먼저 기준 자세 저장 또는 텔레옵을 시작하세요.')
        message = return_to_pose(args, self.return_pose, self.stop_recording,
                                progress=lambda error, elapsed: self.emit('return_progress', error=error, elapsed=elapsed))
        self._state(message)

    def _record(self, task, seconds):
        if self.dataset is None or self.dataset.has_pending_frames():
            raise RuntimeError('데이터셋을 열고 현재 시연을 저장하거나 버린 뒤 시작하세요.')
        if not task.strip() or not 0 < seconds <= 600:
            raise ValueError('작업 설명과 녹화 길이를 확인하세요.')
        self._connect(self.args)
        self.camera.frames()
        from record_episodes import NAMES
        from teleop_leaders import main as teleop
        self.pending_timing = []
        first, captured, shown = None, 0, 0

        def frame(leader, response, now):
            nonlocal first, captured, shown
            if first is None:
                first = now
            if now+1e-6 < first+captured/self.args.fps:
                return
            if now-(first+captured/self.args.fps) > .15:
                raise RuntimeError('녹화가 목표 fps에서 0.15초 이상 지연됐습니다. 이번 시연을 버렸습니다.')
            images, timing = self.camera.frames()
            self.dataset.add_frame({'observation.state': np.array([response['positions'][n] for n in NAMES], dtype=np.float32),
                                    'action': np.array([response['goals'][n] for n in NAMES], dtype=np.float32),
                                    **{'observation.images.'+n: image for n, image in images.items()}, 'task': task})
            self.pending_timing.append({'pc_control_monotonic': now, 'seq': response['seq'], 'cameras': timing})
            captured += 1
            if now-shown > .15:
                self.emit('progress', frames=captured, elapsed=now-first)
                shown = now

        args = SimpleNamespace(side='both', seconds=seconds, motion=True, gain=self.args.gain,
                               rate=self.args.rate, hz=self.args.hz, host=self.args.host, identity=self.args.identity)
        teleop(args, on_frame=frame, arm_confirm=lambda: 'ARM', stop_event=self.stop_recording,
               on_ready=lambda ready: self._initial_pose(ready, args))
        self.emit('review', frames=captured, elapsed=(time.monotonic()-first) if first else 0)

    def _save(self):
        if self.dataset is None or len(self.pending_timing) < 2:
            raise ValueError('저장할 시연이 없거나 너무 짧습니다. 버리고 다시 녹화하세요.')
        index = self.dataset.num_episodes
        self.dataset.save_episode(parallel_encoding=False)
        timing = self.args.root/'timing'
        timing.mkdir(exist_ok=True)
        (timing/f'episode_{index:06d}.json').write_text(json.dumps(self.pending_timing)+'\n')
        # Flush metadata after each save so the list/check/upload sees a complete dataset.
        args = self.args
        self._reopen_writer(args)
        camera_note = '카메라 재연결 버튼을 눌러 주세요.' if self.camera and getattr(self.camera, 'error', None) else '물체를 재설정하고 다음 녹화를 시작하세요.'
        self._state(f'에피소드 {index} 저장 완료. '+camera_note)

    def _discard(self):
        if self.dataset is not None:
            self.dataset.clear_episode_buffer()
        self.pending_timing = []
        self._state('현재 시연을 버렸습니다. 다시 녹화할 수 있습니다.')

    def _reset(self, args):
        self._connect(args)
        self._close_dataset()
        with DatasetLease(args.root):
            backup = archive_dataset(args.root) if args.root.exists() else None
        args.resume = False
        self._open(args)
        self._state('새로 시작했습니다. 이전 데이터 백업: '+str(backup) if backup else '새 데이터셋을 만들었습니다.')

    def _delete_episodes(self, indices):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.datasets.dataset_tools import delete_episodes
        if self.dataset is None or self.dataset.has_pending_frames():
            raise ValueError('현재 시연부터 저장하거나 버리세요.')
        total = self.dataset.num_episodes
        if not indices or any(i < 0 or i >= total for i in indices):
            raise ValueError('삭제할 에피소드를 선택하세요.')
        args = self.args
        if len(set(indices)) == total:
            return self._reset(args)
        self._close_dataset()
        lease = DatasetLease(args.root).__enter__()
        try:
            source = LeRobotDataset(args.repo_id, root=args.root, video_backend='pyav')
            edited = args.root.parent/('.'+args.root.name+'-edit-'+str(time.time_ns()))
            result = delete_episodes(source, sorted(set(indices)), output_dir=edited, repo_id=args.repo_id)
            assert result.num_episodes == total-len(set(indices))
            shutil.copy2(args.root/'recording_profile.json', edited/'recording_profile.json')
            kept = [i for i in range(total) if i not in indices]
            for new, old in enumerate(kept):
                path = args.root/'timing'/f'episode_{old:06d}.json'
                if path.exists():
                    (edited/'timing').mkdir(exist_ok=True)
                    shutil.copy2(path, edited/'timing'/f'episode_{new:06d}.json')
            backup = archive_dataset(args.root)
            try:
                edited.rename(args.root)
            except BaseException:
                backup.rename(args.root)
                raise
        finally:
            lease.__exit__()
        self._reopen_writer(args)
        self._state('선택한 시연을 삭제하고 번호를 다시 정리했습니다. 원본 백업: '+str(backup))
