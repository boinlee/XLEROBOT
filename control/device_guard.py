"""Prevent simultaneous ownership. Does not stop or disable existing services."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess
import tempfile


@contextmanager
def exclusive(profile):
    locks = []
    try:
        for name in profile['base']['existing_services']:
            argv = ['systemctl']
            if name.startswith('user:'):
                argv.append('--user')
                name = name[5:]
            result = subprocess.run(argv + ['is-active', name], capture_output=True, text=True)
            if result.stdout.strip() not in ('inactive', 'failed'):
                raise RuntimeError(f'기존 서비스 중지 및 상태 확인 필요: {name}: {result.stdout.strip()} {result.stderr.strip()}')
        for board in profile['boards'].values():
            port = os.path.realpath(board['port'])
            result = subprocess.run(['fuser', port], capture_output=True, text=True)
            if result.returncode != 1 or result.stdout.strip() or result.stderr.strip():
                raise RuntimeError(f'포트 점유/검사 실패: {port}: {result.stdout} {result.stderr}')
            lock = Path(tempfile.gettempdir()) / ('xlerobot-' + Path(port).name + '.lock')
            f = lock.open('a')
            locks.append(f)
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        for f in locks:
            f.close()
