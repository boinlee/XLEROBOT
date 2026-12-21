import io
import queue
import threading
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from arm_teleop_common import keys
from recording import return_pose as rp
from recording.gui_engine import RecordingEngine


class Clock:
    def __init__(self): self.now = 100.
    def monotonic(self): return self.now
    def sleep(self, duration): self.now += duration


class ReturnPoseTests(unittest.TestCase):
    def setUp(self):
        self.initial = dict.fromkeys(keys(('left', 'right')), 0.)
        self.args = SimpleNamespace(host='fake-host', identity='/fake/key', gain=1., rate=300., hz=50.)
        self.pose = {'positions': dict(self.initial), 'host': self.args.host, 'calibration_sha256': 'a'*64}

    def test_interpolation_rate_and_no_overshoot(self):
        target = dict(self.initial); target['right_arm_elbow_flex.pos'] = 100
        previous = self.initial
        for index in range(301):
            next_pose = rp.interpolate(self.initial, target, index*.02)
            self.assertLessEqual(abs(next_pose['right_arm_elbow_flex.pos']-previous['right_arm_elbow_flex.pos']), .400001)
            self.assertLessEqual(next_pose['right_arm_elbow_flex.pos'], 100)
            previous = next_pose
        self.assertEqual(previous, target)

    def simulate(self, pose=None, fingerprint='a'*64, cancel=False, stop_after=None):
        events = []
        stop = threading.Event()
        if cancel: stop.set()
        clock = Clock()
        @contextmanager
        def host(args, motion):
            self.assertTrue(motion)
            try:
                yield object(), {'positions': self.initial}
            finally:
                events.append({'command': 'stop'})
        def send(process, message):
            events.append(message)
            if stop_after and len(events) >= stop_after: stop.set()
            return {'status': 'ok', 'seq': message['seq'], 'positions': message['positions']}
        with patch.object(rp, 'follower', host), patch.object(rp, 'calibration_hash', return_value=fingerprint), \
             patch.object(rp, 'time', clock), patch('teleop_leaders.send', side_effect=send):
            result = rp.return_to_pose(self.args, pose or self.pose, stop)
        return result, events

    def test_already_at_pose_does_not_arm(self):
        result, events = self.simulate()
        self.assertEqual([e['command'] for e in events], ['stop'])

    def test_cancel_before_begin_does_not_arm(self):
        target = dict(self.pose); target['positions'] = dict(self.initial)
        target['positions']['right_arm_elbow_flex.pos'] = 5
        result, events = self.simulate(target, cancel=True)
        self.assertEqual([e['command'] for e in events], ['stop'])

    def test_calibration_mismatch_does_not_arm(self):
        with self.assertRaisesRegex(ValueError, '보정값'):
            self.simulate(fingerprint='b'*64)

    def test_wrist_half_turn_does_not_arm(self):
        self.initial['right_arm_wrist_roll.pos'] = 90
        self.pose['positions']['right_arm_wrist_roll.pos'] = -90
        with self.assertRaisesRegex(ValueError, '반 바퀴'):
            self.simulate()

    def test_return_converges_then_stops(self):
        self.pose['positions']['right_arm_elbow_flex.pos'] = 5
        result, events = self.simulate()
        self.assertIn('복귀했습니다', result)
        self.assertEqual(events[0]['command'], 'begin')
        self.assertEqual(events[0]['positions'], self.initial)
        self.assertEqual(events[-1]['command'], 'stop')
        updates = [e for e in events if e['command'] == 'update']
        self.assertEqual(updates[-1]['positions'], self.pose['positions'])
        previous = self.initial
        for event in updates:
            self.assertLessEqual(max(abs(event['positions'][n]-previous[n]) for n in previous), .400001)
            previous = event['positions']

    def test_stop_button_interrupts_return(self):
        self.pose['positions']['right_arm_elbow_flex.pos'] = 50
        result, events = self.simulate(stop_after=4)
        self.assertIn('중단', result)
        self.assertEqual(events[-1]['command'], 'stop')
        self.assertLess(len(events), 10)

    @patch.dict('os.environ', XLE_REMOTE_PYTHON='python3', XLE_REMOTE_ROOT='/test-robot')
    def test_follower_cleanup_sends_stop_on_exception(self):
        import tempfile
        from pathlib import Path
        sent = []
        class Process:
            stdin = io.StringIO()
            def poll(self): return None
            def wait(self, timeout): return 0
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(rp, '__file__', str(Path(folder)/'recording/return_pose.py')), \
                 patch.object(rp.subprocess, 'Popen', return_value=Process()), \
                 patch('teleop_leaders.receive', return_value={'status': 'ready', 'side': 'both', 'motion': True}), \
                 patch('teleop_leaders.send', side_effect=lambda process, message: sent.append(message)):
                with self.assertRaisesRegex(ValueError, 'test'):
                    with rp.follower(self.args, True): raise ValueError('test')
        self.assertEqual(sent, [{'command': 'stop'}])

    def test_free_teleop_does_not_need_dataset_or_write_frames(self):
        engine = RecordingEngine(queue.Queue())
        args = self.args
        def teleop(control, on_frame, arm_confirm, stop_event, on_ready):
            self.assertEqual(arm_confirm(), 'ARM')
            self.assertEqual(control.side, 'both')
            on_ready({'positions': self.initial})
            on_frame(self.initial, {'positions': self.initial}, 100)
        with patch('teleop_leaders.main', side_effect=teleop), \
             patch.object(engine, '_initial_pose') as remember:
            engine._teleop(args)
        remember.assert_called_once()
        self.assertIsNone(engine.dataset)
        self.assertEqual(engine.pending_timing, [])


if __name__ == '__main__':
    unittest.main()
