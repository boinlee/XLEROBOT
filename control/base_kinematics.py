"""Preserve the LeKiwi native base frame, radius, wheel ordering and signs.

Equations cross-checked against the original image's omni_kinematics.cpp.
XLeRobot network theta is degrees/s; native math uses radians/s.
"""
import math

TICKS_PER_RAD = 4096 / (2 * math.pi)


def to_raw(x, y, theta_degrees, k, bus_motors):
    omega = math.radians(theta_degrees)
    c, s = math.cos(k['frame_yaw']), math.sin(k['frame_yaw'])
    px = x - omega*k['frame_y']
    py = y + omega*k['frame_x']
    mx, my = c*px + s*py, -s*px + c*py
    model = [(-math.sin(a)*mx - math.cos(a)*my + k['base_radius']*omega)/k['wheel_radius']
             for a in (2*math.pi/3, 0, 4*math.pi/3)]
    raw = [v * sign * TICKS_PER_RAD for v, sign in zip(model, k['wheel_directions'])]
    scale = min(1, k['max_raw']/max(max(map(abs, raw)), 1e-12))
    by_id = {i: round(v*scale) for i, v in zip(k['model_wheel_ids'], raw)}
    return {n: by_id[i] for n, i in bus_motors.items() if n.startswith('base_')}


def from_raw(raw_by_name, k, bus_motors):
    by_id = {bus_motors[n]: v/TICKS_PER_RAD for n, v in raw_by_name.items()}
    left, back, right = [by_id[i]/sign*k['wheel_radius']
                         for i, sign in zip(k['model_wheel_ids'], k['wheel_directions'])]
    omega = (left + back + right)/(3*k['base_radius'])
    mx, my = (right-left)/math.sqrt(3), -(back-k['base_radius']*omega)
    c, s = math.cos(k['frame_yaw']), math.sin(k['frame_yaw'])
    return {'x.vel': c*mx-s*my+omega*k['frame_y'],
            'y.vel': s*mx+c*my-omega*k['frame_x'],
            'theta.vel': math.degrees(omega)}
