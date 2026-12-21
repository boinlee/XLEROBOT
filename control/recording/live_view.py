"""Live camera window (Rerun) for recording. Display only; never affects saved data or teleop."""
from pathlib import Path
import sys
import threading
import time


class LiveView(threading.Thread):
    def __init__(self, cameras, hz=15):
        super().__init__(daemon=True)
        import rerun as rr
        self.rr, self.cameras, self.hz = rr, cameras, hz
        self.halt = threading.Event()
        rr.init('xlerobot_record')
        # The viewer lives in .venv/bin, which is not on PATH unless the venv is activated.
        rr.spawn(executable_path=str(Path(sys.executable).with_name('rerun')), hide_welcome_screen=True)

    def run(self):
        rr = self.rr
        sent = {}
        while not self.halt.is_set():
            with self.cameras.lock:
                latest = dict(self.cameras.latest)
            for name, (jpeg, stamp, _) in latest.items():
                if sent.get(name) != stamp:
                    # Forward the Pi's JPEG as is; no decode on the PC just for display.
                    rr.log('camera/'+name, rr.EncodedImage(contents=jpeg, media_type='image/jpeg'))
                    sent[name] = stamp
            time.sleep(1/self.hz)

    def close(self):
        self.halt.set()
        self.join(timeout=1)
