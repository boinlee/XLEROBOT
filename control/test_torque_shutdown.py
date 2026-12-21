import unittest
from torque_shutdown import shutdown_buses


class Bus:
    def __init__(self, broken=None, transient=None, reenable=False):
        self.motors = dict.fromkeys(('shoulder', 'wrist', 'gripper'))
        self.torque = dict.fromkeys(self.motors, 1)
        self.is_connected = True
        self.broken, self.transient = broken, transient
        self.calls, self.reads = [], {}
        self.reenable = reenable

    def write(self, reg, name, value, **kwargs):
        self.calls.append(name)
        if name == self.broken:
            raise OSError('USB failure')
        if name == self.transient:
            self.transient = None
            raise OSError('temporary failure')
        self.torque[name] = value

    def read(self, reg, name, **kwargs):
        self.reads[name] = self.reads.get(name, 0)+1
        if self.reenable and name == 'wrist' and self.reads[name] >= 2:
            return 1
        return self.torque[name]

    def disconnect(self, disable_torque):
        self.is_connected = False


class ShutdownTests(unittest.TestCase):
    def test_failed_motor_does_not_skip_later_ids_or_other_arm(self):
        left, right = Bus(broken='wrist'), Bus()
        _, errors = shutdown_buses({'left': left, 'right': right}, {'left', 'right'})
        self.assertTrue(errors)
        self.assertEqual(left.torque['gripper'], 0)
        self.assertEqual(set(right.torque.values()), {0})
        self.assertFalse(left.is_connected)
        self.assertFalse(right.is_connected)

    def test_transient_failure_is_retried(self):
        bus = Bus(transient='wrist')
        verified, errors = shutdown_buses({'left': bus}, {'left'})
        self.assertEqual(errors, [])
        self.assertEqual(len(verified), 3)
        self.assertEqual(bus.calls[:3], ['shoulder', 'wrist', 'gripper'])
        self.assertEqual(bus.calls[-1], 'wrist')

    def test_readonly_connection_never_changes_existing_torque(self):
        bus = Bus()
        _, errors = shutdown_buses({'left': bus}, set())
        self.assertTrue(errors)
        self.assertEqual(bus.calls, [])
        self.assertEqual(set(bus.torque.values()), {1})

    def test_final_sweep_detects_reenabled_motor(self):
        bus = Bus(reenable=True)
        verified, errors = shutdown_buses({'left': bus}, {'left'})
        self.assertTrue(errors)
        self.assertNotIn('wrist', verified)

    def test_disconnected_touched_bus_fails(self):
        bus = Bus(); bus.is_connected = False
        _, errors = shutdown_buses({'left': bus}, {'left'})
        self.assertTrue(errors)


if __name__ == '__main__':
    unittest.main()
