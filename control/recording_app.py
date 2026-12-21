#!/usr/bin/env python3
"""Camera and button-based dual-arm episode collection."""
import os
import argparse
from io import BytesIO
import json
from pathlib import Path
import queue
import signal
import time
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk, messagebox, filedialog
from types import SimpleNamespace

from PIL import Image, ImageTk

from recording.gui_engine import RecordingEngine


class RecordingApp:
    def __init__(self, root, dataset_root=None, task='Pick up the cleaning cloth with the right hand.',
                 repo_id='local/cloth_picking', seconds=20, target_episodes=30, cameras='top'):
        self.root = root
        self.events = queue.Queue()
        self.engine = RecordingEngine(self.events)
        self.engine.start()
        self.camera = None
        self.phase = 'idle'
        self.closing = False
        self.pending_operation = None
        self.target_episodes = target_episodes
        self.episodes = 0
        self.last_stamp = None
        self.photo = None
        self.pose_available = False
        self.pose_label = tk.StringVar(value='복귀 기준: 아직 없음')
        self.status = tk.StringVar(value='카메라를 연결하고 데이터셋을 열어 주세요.')
        self.counter = tk.StringVar(value='저장 0개 · 현재 0프레임')
        self.task = tk.StringVar(value=task)
        self.repo = tk.StringVar(value=repo_id)
        self.path = tk.StringVar(value=str(dataset_root or Path('data/cloth_picking')))
        self.seconds = tk.StringVar(value=str(seconds))
        self.camera_source = tk.StringVar(value=cameras)
        root.title('XLeRobot · 양팔 에피소드 수집')
        root.geometry('1280x850')
        root.minsize(1060, 760)
        root.protocol('WM_DELETE_WINDOW', self.close)
        style = ttk.Style()
        style.configure('Title.TLabel', font=('', 22, 'bold'))
        style.configure('Big.TButton', font=('', 13), padding=10)
        outer = ttk.Frame(root, padding=18)
        outer.pack(fill='both', expand=True)
        ttk.Label(outer, text='양팔 에피소드 수집', style='Title.TLabel').pack(anchor='w')
        ttk.Label(outer, text='카메라를 보며 녹화하고, 저장하거나 버린 뒤 다음 시연을 시작합니다.').pack(anchor='w', pady=(4, 12))
        settings = ttk.Frame(outer)
        settings.pack(fill='x')
        self.entries = []
        for row, (label, variable) in enumerate([('작업 설명', self.task), ('Hugging Face ID', self.repo), ('로컬 저장 폴더', self.path)]):
            ttk.Label(settings, text=label, width=17).grid(row=row, column=0, sticky='w', pady=3)
            entry = ttk.Entry(settings, textvariable=variable)
            entry.grid(row=row, column=1, sticky='ew', padx=(0, 10), pady=3)
            self.entries.append(entry)
        settings.columnconfigure(1, weight=1)
        self.browse = ttk.Button(settings, text='폴더 선택', command=self.choose_folder)
        self.browse.grid(row=2, column=2)
        header = ttk.Frame(outer)
        header.pack(fill='x', pady=10)
        self.connect_button = ttk.Button(header, text='카메라 연결 / 재연결', command=self.connect)
        self.connect_button.pack(side='left', padx=(0, 8))
        self.camera_selector = ttk.Combobox(header, textvariable=self.camera_source,
                                           values=['top', 'base'], width=5, state='readonly')
        self.camera_selector.pack(side='left', padx=(0, 8))
        self.open_button = ttk.Button(header, text='기존 데이터 열기 / 이어 수집', command=self.open_dataset)
        self.open_button.pack(side='left', padx=8)
        self.reset_button = ttk.Button(header, text='전체 비우고 새로 시작', command=self.reset_dataset)
        self.reset_button.pack(side='left', padx=8)
        ttk.Label(header, text='시연 길이(초)').pack(side='left', padx=(18, 4))
        self.duration = ttk.Spinbox(header, from_=2, to=600, increment=5, textvariable=self.seconds, width=6)
        self.duration.pack(side='left')
        ttk.Label(header, text=f'목표 {target_episodes}개 · 제어 50Hz · 영상/데이터 20fps').pack(side='right')
        motion = ttk.Frame(outer)
        motion.pack(fill='x', pady=(0, 10))
        self.teleop_button = ttk.Button(motion, text='텔레옵 시작 · 저장 안 함', command=self.start_teleop)
        self.teleop_button.pack(side='left', padx=(0, 8))
        self.capture_pose_button = ttk.Button(motion, text='현재 자세를 복귀 기준으로 저장', command=self.capture_pose)
        self.capture_pose_button.pack(side='left', padx=8)
        self.return_button = ttk.Button(motion, text='시작 자세로 천천히 복귀', command=self.return_to_start)
        self.return_button.pack(side='left', padx=8)
        ttk.Label(motion, textvariable=self.pose_label).pack(side='right')
        body = ttk.Frame(outer)
        body.pack(fill='both', expand=True)
        camera_box = ttk.LabelFrame(body, text='실시간 카메라', padding=8)
        camera_box.pack(side='left', fill='both', expand=True)
        self.video = tk.Canvas(camera_box, background='#111827', highlightthickness=0, width=780, height=460)
        self.video.pack(fill='both', expand=True)
        self.video.create_text(390, 260, text='카메라 연결 대기', fill='#d1d5db', font=('', 20), tags='placeholder')
        side = ttk.Frame(body, padding=(14, 0, 0, 0))
        side.pack(side='right', fill='y')
        ttk.Label(side, textvariable=self.counter, font=('', 13, 'bold')).pack(anchor='w', pady=8)
        self.start_button = ttk.Button(side, text='● 녹화 시작 · 모터 ON', style='Big.TButton', command=self.start_recording)
        self.start_button.pack(fill='x', pady=5)
        self.stop_button = ttk.Button(side, text='■ 동작 종료 · 모터 OFF', style='Big.TButton', command=self.stop_recording)
        self.stop_button.pack(fill='x', pady=5)
        self.save_button = ttk.Button(side, text='✓ 현재 시연 저장', style='Big.TButton', command=lambda: self.command('save'))
        self.save_button.pack(fill='x', pady=5)
        self.discard_button = ttk.Button(side, text='현재 시연 버리고 다시 준비', command=lambda: self.command('discard'))
        self.discard_button.pack(fill='x', pady=5)
        ttk.Label(side, text='저장된 에피소드', font=('', 12, 'bold')).pack(anchor='w', pady=(18, 6))
        self.list = tk.Listbox(side, height=6, width=30, selectmode='extended', exportselection=False)
        self.list.pack(fill='both', expand=True)
        self.delete_button = ttk.Button(side, text='선택한 에피소드 삭제', command=self.delete_selected)
        self.delete_button.pack(fill='x', pady=8)
        ttk.Label(side, text='삭제 원본은 로컬 .trash에 보관합니다.\nHugging Face 데이터는 삭제하지 않습니다.', justify='left').pack(anchor='w')
        ttk.Label(outer, textvariable=self.status, wraplength=1200, font=('', 11, 'bold')).pack(anchor='w', pady=(12, 5))
        ttk.Label(outer, text='시작 버튼은 양팔 토크를 켭니다. 종료·오류·창 닫기 시 토크 해제를 시도하므로 팔로워를 받쳐 주세요.').pack(anchor='w')
        self.set_phase('idle')
        root.after(80, self.poll)

    def args(self):
        seconds = float(self.seconds.get())
        if not 0 < seconds <= 600 or not self.task.get().strip():
            raise ValueError('작업 설명과 1~600초 사이의 시연 길이를 입력하세요.')
        if self.repo.get().count('/') != 1:
            raise ValueError('Hugging Face ID는 local/데이터셋이름 형식입니다.')
        path = Path(self.path.get()).expanduser()
        if path.is_symlink():
            raise ValueError('심볼릭 링크 대신 실제 데이터 폴더를 지정하세요.')
        return SimpleNamespace(root=path.resolve(), repo_id=self.repo.get().strip(), task=self.task.get().strip(),
            fps=20, hz=50., gain=1., rate=300., cameras=[self.camera_source.get()], episode_seconds=seconds,
            host=os.environ['XLE_HOST'], identity=Path(os.environ['XLE_IDENTITY']), resume=False)

    def choose_folder(self):
        result = filedialog.askdirectory(title='데이터셋 폴더 선택')
        if result:
            self.path.set(result)

    def set_phase(self, phase):
        self.phase = phase
        idle = phase in ('idle', 'ready')
        enabled = lambda widget, condition: widget.configure(state='normal' if condition else 'disabled')
        for widget in [self.connect_button, self.open_button, self.reset_button, self.browse, *self.entries, self.duration]:
            enabled(widget, idle and not self.closing)
        self.camera_selector.configure(state='readonly' if idle and not self.closing else 'disabled')
        camera_ok = self.camera is not None and not getattr(self.camera, 'error', None)
        enabled(self.start_button, phase == 'ready' and camera_ok and not self.closing)
        enabled(self.stop_button, phase in ('recording', 'teleop', 'returning') and not self.closing)
        can_move = phase in ('idle', 'ready', 'review') and not self.closing
        enabled(self.teleop_button, can_move)
        enabled(self.capture_pose_button, can_move)
        enabled(self.return_button, can_move and self.pose_available)
        enabled(self.save_button, phase == 'review' and not self.closing)
        enabled(self.discard_button, phase == 'review' and not self.closing)
        enabled(self.delete_button, phase == 'ready' and self.episodes > 0 and not self.closing)

    def connect(self):
        try:
            args = self.args()
            self.pending_operation = 'connect'
            self.set_phase('busy')
            self.camera = None
            self.last_stamp = None
            self.video.delete('all')
            self.video.create_text(390, 230, text=f'{args.cameras[0]} 카메라 연결 중',
                                   fill='#d1d5db', font=('', 18))
            self.status.set('Pi 카메라 연결 중… 모터는 켜지지 않습니다.')
            self.engine.submit('connect', args=args)
        except Exception as e:
            messagebox.showerror('설정 확인', str(e))

    def open_dataset(self):
        try:
            args = self.args()
            self.pending_operation = 'open'
            self.set_phase('busy')
            self.status.set('데이터셋 여는 중…')
            self.engine.submit('open', args=args)
        except Exception as e:
            messagebox.showerror('설정 확인', str(e))

    def reset_dataset(self):
        try:
            args = self.args()
            info = args.root/'meta/info.json'
            total = json.loads(info.read_text()).get('total_episodes', 0) if info.exists() else 0
            if args.root.exists() and not messagebox.askyesno('기존 데이터 비우기',
                    f'로컬 데이터셋의 {total}개 에피소드를 비우고 새로 시작할까요?\n\n{args.root}\n\n원본은 .trash 폴더에 백업합니다. HF 데이터는 변경하지 않습니다.'):
                return
            self.pending_operation = 'reset'
            self.set_phase('busy')
            self.status.set('기존 데이터를 백업하고 새로 시작하는 중…')
            self.engine.submit('reset', args=args)
        except Exception as e:
            messagebox.showerror('설정 확인', str(e))

    def start_recording(self):
        try:
            args = self.args()
            if not self.engine.args or args.root != self.engine.args.root or args.repo_id != self.engine.args.repo_id:
                raise ValueError('저장 위치나 HF ID를 바꿨다면 먼저 데이터셋 열기를 누르세요.')
            if args.cameras != self.engine.args.cameras:
                raise ValueError('카메라 선택이 바뀌었습니다. 카메라 연결 후 새 데이터셋을 열어 주세요.')
            if not messagebox.askokcancel('양팔 작동 확인', '리더와 양팔의 보정, 이동 공간, 비상정지 수단을 확인하세요. 종료 시 팔이 내려갈 수 있습니다. 작동할까요?', default='cancel'):
                return
            self.engine.stop_recording.clear()
            self.set_phase('recording')
            self.status.set('양팔 연결 및 토크 ON 중… 팔을 받치고 준비하세요.')
            self.engine.submit('record', task=args.task, seconds=args.episode_seconds)
        except Exception as e:
            messagebox.showerror('시작 확인', str(e))

    def stop_recording(self):
        self.engine.stop_recording.set()
        self.stop_button.configure(state='disabled')
        self.status.set('목표 전송 종료와 토크 OFF 확인 중… 팔을 받쳐 주세요.')

    def start_teleop(self):
        try:
            args = self.args()
            if not messagebox.askokcancel('양팔 작동 확인', '리더와 양팔의 보정, 이동 공간, 비상정지 수단을 확인하세요. 종료 시 팔이 내려갈 수 있습니다. 작동할까요?', default='cancel'):
                return
            self.engine.stop_recording.clear()
            self.set_phase('teleop')
            self.status.set('양팔 텔레옵 시작 중 · 학습 데이터는 기록하지 않습니다.')
            self.engine.submit('teleop', args=args)
        except Exception as e:
            messagebox.showerror('텔레옵 시작', str(e))

    def capture_pose(self):
        try:
            args = self.args()
            if self.pose_available and not messagebox.askyesno('복귀 기준 변경', '이전 기준을 현재 팔로워 자세로 바꿀까요?\n모터는 켜지지 않습니다.'):
                return
            self.set_phase('busy')
            self.status.set('현재 팔로워 자세를 읽는 중 · 모터 OFF')
            self.engine.submit('capture_pose', args=args)
        except Exception as e:
            messagebox.showerror('기준 자세 저장', str(e))

    def return_to_start(self):
        try:
            args = self.args()
            if not messagebox.askyesno('시작 자세로 복귀', '저장한 팔로워 자세로 양팔을 천천히 움직일까요?\n\n집게 열림도 복귀합니다. 잡고 있는 물체를 먼저 치우고, 팔의 이동 경로를 비워 주세요.\n완료·중단 시 모터 토크가 꺼집니다.'):
                return
            if not messagebox.askokcancel('양팔 작동 확인', '리더와 양팔의 보정, 이동 공간, 비상정지 수단을 확인하세요. 종료 시 팔이 내려갈 수 있습니다. 작동할까요?', default='cancel'):
                return
            self.engine.stop_recording.clear()
            self.set_phase('returning')
            self.status.set('시작 자세로 천천히 복귀 중 · 동작 종료 버튼으로 중단할 수 있습니다.')
            self.engine.submit('return_pose', args=args)
        except Exception as e:
            messagebox.showerror('시작 자세 복귀', str(e))

    def command(self, name):
        self.set_phase('busy')
        self.status.set('영상 저장 중…' if name == 'save' else '현재 시연을 버리는 중…')
        self.engine.submit(name)

    def delete_selected(self):
        indices = list(map(int, self.list.curselection()))
        if not indices:
            return messagebox.showinfo('에피소드 선택', '목록에서 삭제할 에피소드를 선택하세요.')
        if messagebox.askyesno('선택한 시연 삭제', f'{indices}번 에피소드를 로컬 데이터셋에서 삭제할까요?\n원본은 .trash에 백업합니다.'):
            self.set_phase('busy')
            self.status.set('선택한 에피소드 삭제 및 영상 정리 중…')
            self.engine.submit('delete_episodes', indices=indices)

    def close(self):
        if self.phase in ('recording', 'review', 'teleop', 'returning') and not messagebox.askyesno('수집 종료', '진행 중인 동작을 중단하고 종료할까요?\n저장하지 않은 시연은 버립니다. 팔로워를 받쳐 주세요. 이전에 저장한 시연은 유지됩니다.'):
            return
        self.closing = True
        self.engine.stop_recording.set()
        self.engine.submit('shutdown')
        self.set_phase('closing')
        self.status.set('연결 종료 중… 팔로워를 받쳐 주세요.')

    def poll(self):
        while not self.events.empty():
            kind, value = self.events.get_nowait()
            if kind == 'connected':
                self.camera = value['camera']
                if self.pending_operation == 'connect' and not self.closing:
                    self.set_phase('ready' if value.get('dataset_ready') else 'idle')
                    self.status.set(f'{self.camera_source.get()} 카메라 연결됨. 화면을 확인하고 데이터셋을 열거나 새로 시작하세요.')
                    self.pending_operation = None
            elif kind == 'ready':
                self.episodes = value['episodes']
                self.pending_operation = None
                self.list.delete(0, 'end')
                for index in range(self.episodes):
                    self.list.insert('end', f'에피소드 {index:04d}')
                self.counter.set(f'저장 {self.episodes}/{self.target_episodes}개 · 현재 0프레임')
                self.status.set(value['message'])
                if not self.closing:
                    self.set_phase('review' if value.get('pending') else 'ready' if value.get('dataset_ready') else 'idle')
            elif kind == 'pose_ready':
                self.pose_available = True
                self.pose_label.set('복귀 기준: '+time.strftime('%H:%M:%S', time.localtime(value['timestamp'])))
                self.set_phase(self.phase)
            elif kind == 'teleop_progress':
                self.status.set('양팔 텔레옵 중 · 저장 안 함 · 동작 종료 버튼으로 정지')
            elif kind == 'return_progress':
                self.status.set(f"시작 자세로 복귀 중 {value['elapsed']:.1f}초 · 최대 위치 차이 {value['error']:.1f} units")
            elif kind == 'progress':
                self.counter.set(f"저장 {self.episodes}개 · 현재 {value['frames']}프레임")
                self.status.set(f"녹화 중 {value['elapsed']:.1f}초 · 종료 버튼을 누르거나 설정 시간까지 시연하세요.")
            elif kind == 'review':
                self.counter.set(f"저장 {self.episodes}개 · 현재 {value['frames']}프레임")
                self.status.set('녹화 종료 · 모터 OFF. 저장하거나 버린 뒤 다음 시연을 시작하세요.')
                if not self.closing:
                    self.set_phase('review')
            elif kind == 'error':
                self.status.set('오류: '+value['message'])
                if self.engine.camera is None:
                    self.camera = None
                    self.last_stamp = None
                    self.video.delete('all')
                    self.video.create_text(390, 230, text='선택한 카메라 연결 안 됨',
                                           fill='#fca5a5', font=('', 18))
                if not self.closing:
                    self.set_phase('review' if value.get('pending') else 'ready' if value['dataset_ready'] else 'idle')
                    messagebox.showerror('수집 중단', value['message'])
            elif kind == 'closed':
                self.closing = True
        if self.camera and not self.closing:
            with self.camera.lock:
                latest = dict(self.camera.latest)
            if latest:
                jpeg, stamp, received = next(iter(latest.values()))
                if stamp != self.last_stamp:
                    try:
                        image = Image.open(BytesIO(jpeg)).convert('RGB')
                        width, height = max(1, self.video.winfo_width()), max(1, self.video.winfo_height())
                        image.thumbnail((width, height))
                        self.photo = ImageTk.PhotoImage(image)
                        self.video.delete('all')
                        self.video.create_image(width//2, height//2, image=self.photo)
                        self.last_stamp = stamp
                    except Exception as e:
                        self.status.set('화면 표시 오류: '+str(e))
            if self.camera.error:
                self.status.set('카메라 연결이 끊겼습니다. [카메라 연결 / 재연결]을 눌러 주세요. 저장된 에피소드는 유지됩니다.')
                if self.phase in ('ready', 'idle'):
                    self.start_button.configure(state='disabled')
        if self.closing and not self.engine.is_alive():
            self.root.destroy()
            return
        self.root.after(80, self.poll)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path)
    p.add_argument('--repo-id', default='local/cloth_picking')
    p.add_argument('--task', default='Pick up the cleaning cloth with the right hand.')
    p.add_argument('--episode-seconds', type=float, default=20)
    p.add_argument('--target-episodes', type=int, default=30)
    p.add_argument('--cameras', choices=['top', 'base'], default='top', help='top=상단, base=하단 카메라')
    args = p.parse_args()
    root = tk.Tk()
    root.tk.call('tk', 'scaling', 1.25)
    for name in ('TkDefaultFont', 'TkTextFont', 'TkMenuFont'):
        tkfont.nametofont(name).configure(size=11)
    app = RecordingApp(root, dataset_root=args.root, task=args.task, repo_id=args.repo_id,
                       seconds=args.episode_seconds, target_episodes=args.target_episodes, cameras=args.cameras)
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: root.after(0, app.close))
    root.mainloop()


if __name__ == '__main__':
    main()
