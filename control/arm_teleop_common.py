"""Pure validation and bounded relative SO-101 teleoperation; no hardware imports."""
import math
from configuration import JOINTS

# Max goal lead over the measured follower position, in normalized units (LeRobot's
# max_relative_target). 2 units capped speed and force so hard that the elbow stalled and every
# joint topped out near the rate limit; 20 lets the follower keep up with a hand-driven leader.
TRACKING_WINDOW = 20.0
# Max goal speed in normalized units/s. Hand-driven leaders reached ~220 units/s.
MAX_RATE = 400.0


def keys(sides):
    return [f'{s}_arm_{j}.pos' for s in sides for j in JOINTS]


def validate_positions(values, expected):
    if not isinstance(values, dict) or set(values) != set(expected):
        raise ValueError('Missing/unknown joints')
    for n, v in values.items():
        lo = 0 if n.endswith('gripper.pos') else -100
        if type(v) not in (int, float) or not math.isfinite(v) or not lo <= v <= 100:
            raise ValueError('Invalid normalized joint: '+n)
    return dict(values)


class RelativeTargets:
    def __init__(self, leader, follower, gain=0.25, rate=10.0, right_close_rate=None):
        validate_positions(leader, follower)
        validate_positions(follower, leader)
        if not 0 < gain <= 1 or not 0 < rate <= MAX_RATE:
            raise ValueError('Invalid gain/rate')
        self.right_close_rate = rate if right_close_rate is None else right_close_rate
        if not 0 < self.right_close_rate <= MAX_RATE:
            raise ValueError('Invalid right gripper closing rate')
        self.previous = dict(leader)
        self.desired = dict(follower)
        self.last_goal = dict(follower)
        self.settle_time = dict.fromkeys(follower, 0.0)
        self.gain, self.rate = gain, rate

    def update(self, leader, present, dt):
        validate_positions(leader, self.previous)
        validate_positions(present, self.previous)
        if not math.isfinite(dt) or dt <= 0 or dt > 0.5:
            raise ValueError('Stale control interval')
        deltas = {}
        for n, v in leader.items():
            delta = v - self.previous[n]
            if n.endswith('wrist_roll.pos'):
                delta = (delta + 100) % 200 - 100
            if abs(delta) > 20:
                raise ValueError('Leader jump; stop and restart: '+n)
            deltas[n] = delta
        desired, goals = {}, {}
        settle_time = {}
        for n, delta in deltas.items():
            lo = 0 if n.endswith('gripper.pos') else -100
            desired[n] = max(lo, min(100, self.desired[n]+delta*self.gain))
            # Limit goal rate AND distance from current measured follower position.
            rate = self.rate
            if n == 'right_arm_gripper.pos' and desired[n] < self.last_goal[n]:
                rate = self.right_close_rate
            limit = rate*min(dt, 0.1)
            window = 25.0 if n.startswith("left_arm_") else TRACKING_WINDOW
            low = max(lo, self.last_goal[n]-limit, present[n]-window)
            high = min(100, self.last_goal[n]+limit, present[n]+window)
            if low > high or abs(present[n]-self.last_goal[n]) > window:
                # The motor may move slightly when torque engages. Never jump
                # the goal to that measured position: hold the already-issued
                # goal briefly, then require the motor to settle back into the
                # normal tracking window. Large or persistent errors still fail.
                error = abs(present[n]-self.last_goal[n])
                elapsed = self.settle_time[n]+dt
                if error > window+2.0 or elapsed > 0.3:
                    raise ValueError(
                        f'Follower deviated from previous goal: {n}; '
                        f'present={present[n]:.3f}, goal={self.last_goal[n]:.3f}, '
                        f'error={error:.3f}, unsettled={elapsed:.3f}s')
                goals[n] = self.last_goal[n]
                settle_time[n] = elapsed
            else:
                goals[n] = max(low, min(high, desired[n]))
                settle_time[n] = 0.0
        self.previous, self.desired, self.last_goal = dict(leader), desired, goals
        self.settle_time = settle_time
        return goals
