"""Best-effort per-motor shutdown with readback; never enable torque."""


def shutdown_buses(buses, touched):
    verified, errors = {}, []
    for side, bus in buses.items():
        if not bus.is_connected:
            if side in touched:
                errors.append(side+': disconnected before torque OFF verification')
            continue
        pending = list(bus.motors)
        last_errors = {}
        # Visit every motor before retrying failures; one bad ID must not block
        # shutdown of the following motors or the other arm.
        for _ in range(3):
            retry = []
            for name in pending:
                try:
                    if side in touched:
                        bus.write('Torque_Enable', name, 0, normalize=False, num_retry=1)
                    value = bus.read('Torque_Enable', name, normalize=False, num_retry=1)
                    if value != 0:
                        raise RuntimeError(f'Torque_Enable={value}')
                    verified[name] = 0
                except Exception as exc:
                    retry.append(name)
                    last_errors[name] = str(exc)
            pending = retry
            if not pending:
                break
        errors.extend(side+'/'+name+': '+last_errors[name] for name in pending)
    # A final sweep detects a motor switching back ON after its first readback.
    for side, bus in buses.items():
        if not bus.is_connected:
            continue
        for name in bus.motors:
            try:
                value = bus.read('Torque_Enable', name, normalize=False, num_retry=1)
                if value != 0:
                    raise RuntimeError(f'Final Torque_Enable={value}')
            except Exception as exc:
                verified.pop(name, None)
                errors.append(side+'/'+name+': '+str(exc))
        try:
            bus.disconnect(disable_torque=False)
        except Exception as exc:
            errors.append(side+'/disconnect: '+str(exc))
    return verified, errors
