"""Expand short ACT shoulder-pan strokes after the cloth reaches the wiping area."""


class WipeStroke:
    # In the demonstrations the 5–10 s pan excursion was 40–81 units.
    # Aim near the low end and restrict extra travel to the common workspace.
    target_span = 45.0
    pan_limits = (-50.0, 10.0)
    reversal = 3.0

    def __init__(self):
        self.reset()

    def reset(self):
        self.started = False
        self.direction = 0
        self.extreme = None
        self.last_turn = None
        self.center = 0.0
        self.gain = 1.0
        self.missing_cloth_steps = 0

    def update(self, pan, lift, measured_lift, region):
        self.missing_cloth_steps = 0 if region.cloth_in_work_area else self.missing_cloth_steps + 1
        if min(lift, measured_lift) < -10 or self.missing_cloth_steps >= 15:
            self.reset()
            return pan
        self.started |= region.cloth_at_stain
        if self.extreme is None:
            self.extreme = pan
        change = pan - self.extreme
        if self.direction == 0:
            if abs(change) >= self.reversal:
                self.direction = 1 if change > 0 else -1
                self.extreme = pan
        elif change * self.direction >= 0:
            self.extreme = pan
        elif abs(change) >= self.reversal:
            if self.last_turn is not None:
                span = abs(self.extreme - self.last_turn)
                self.center = (self.extreme + self.last_turn) / 2
                self.gain = min(3.0, max(1.0, self.target_span / span)) if span >= 8 else 1.0
            self.last_turn = self.extreme
            self.extreme = pan
            self.direction *= -1
        low, high = self.pan_limits
        if (not self.started or not region.cloth_in_work_area
                or not (region.occluded or region.visible_pixels) or not low < pan < high):
            return pan
        extra = max(-16.0, min(16.0, (pan - self.center) * (self.gain - 1)))
        return max(low, min(high, pan + extra))
