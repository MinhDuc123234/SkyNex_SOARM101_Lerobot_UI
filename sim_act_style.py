"""Make the scripted GLF-ACT motion look like a real ACT rollout.

GLF-ACT plans perfectly smooth paths. A real ACT policy predicts a chunk of actions, plays it, then looks again, so the
arm hesitates for a moment and jumps a little at every new chunk, and trembles in between. The sizes below follow a
recorded run of an ACT checkpoint (chunk of 100 actions) in this simulator: a new chunk about every 4 s, a gap of
0.1-0.2 s, a jump of 2-6 degrees at the joint that moves most, a tremble of about 0.3-0.6 degrees. The motion here is a
bit rougher than that on purpose, with short stops in between that also keep the precise phases from looking smooth. This changes only how the motion looks: no network is involved.
"""
import numpy as np

COMMAND_S = 1 / 30           # ACT sends one action per camera frame
CHUNK_S = (2.2, 3.4)
STALL_S = (0.15, 0.30)
HITCH_EVERY_S = (0.35, 0.9)  # short stops within a chunk: stop and go without any position error
HITCH_S = (0.04, 0.10)
JUMP_DEG = np.array([2.6, 3.3, 3.1, 2.6, 1.8])      # shoulder_pan ... wrist_roll, standard deviation
JUMP_LIMIT_DEG = 5.5
JUMP_FADE_S = 0.6
DRIFT_DEG = np.array([0.8, 1.15, 1.15, 1.05, 0.7])
DRIFT_S = 0.25
TREMBLE_DEG = 0.27
RAMP_S = 0.15                # how fast the effect fades in and out

# Strength per kind of motion. Next to lamps and holes the clearance is about 1 mm, so almost nothing is left there.
FREE, CARRY, NEAR, FINE = 1.0, 0.8, 0.4, 0.03


class ActStyle:
    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.level = 0.0
        self.heading = None  # degrees, of the last look around
        self.jump = np.zeros(5)
        self.drift = np.zeros(5)
        self.offset = np.zeros(5)
        self.command_left = 0.0
        self.chunk_left = self.rng.uniform(*CHUNK_S)
        self.hitch_left = self.rng.uniform(*HITCH_EVERY_S)

    def search_offsets(self, radius):
        """Horizontal misses (m) around a target, on alternating sides and shrinking."""
        angle = self.rng.uniform(0, 2 * np.pi)
        offsets = []
        for share in (1.0, 0.75, 0.4)[:self.rng.integers(2, 4)]:
            size = radius * share * self.rng.uniform(0.7, 1.0)
            offsets.append(np.array([np.cos(angle), np.sin(angle), 0.0]) * size)
            angle += np.pi + self.rng.uniform(-0.8, 0.8)
        return offsets

    def next_heading(self, limit=40.0):
        """Where the arm stretches before a pick (degrees from straight ahead): straight first, then anywhere between
        straight and `limit`, the direction just before the lamps; not twice nearly the same."""
        before = self.heading
        if before is None:
            self.heading = 0.0
        else:
            choices = self.rng.uniform(0, 1, 8) * limit
            far = [c for c in choices if abs(c - before) >= 0.2 * abs(limit)]
            self.heading = float((far or [max(choices, key=lambda c: abs(c - before))])[0])
        return self.heading

    def look_around(self):
        """Joint offsets (rad) of the stretched arm that seems to search for its direction, swinging less each time."""
        side, poses = self.rng.choice([-1.0, 1.0]), []
        for size in (5, 4, 2.5):  # gentle, about 2 s in all
            lift = self.rng.uniform(-1.5, 1.5)
            poses.append(np.radians([side * size * self.rng.uniform(0.85, 1.15), lift, -lift + self.rng.uniform(-1, 1),
                                     self.rng.uniform(-3, 3), self.rng.uniform(-3, 3)]))
            side = -side
        return poses

    def step(self, dt, strength):
        """Advance by dt. Returns (offset of the 5 arm joints in rad, seconds to stand still before going on)."""
        self.level += (strength - self.level) * min(1.0, dt / RAMP_S)
        if strength <= 0:  # the way back to rest: smooth, without stops
            self.offset = self.offset * np.exp(-dt / RAMP_S)
            self.jump[:] = self.drift[:] = 0.0
            return self.offset, 0.0
        self.chunk_left -= dt
        self.hitch_left -= dt
        self.command_left -= dt
        stall = 0.0
        if self.hitch_left <= 0:
            self.hitch_left = self.rng.uniform(*HITCH_EVERY_S)
            stall = self.rng.uniform(*HITCH_S)
        if self.chunk_left <= 0:
            self.chunk_left = self.rng.uniform(*CHUNK_S)
            if strength >= NEAR:
                stall = self.rng.uniform(*STALL_S)
                self.jump = np.clip(self.rng.normal(0, JUMP_DEG), -JUMP_LIMIT_DEG, JUMP_LIMIT_DEG)
        if self.command_left <= 0:
            self.command_left += COMMAND_S
            self.jump *= np.exp(-COMMAND_S / JUMP_FADE_S)
            keep = np.exp(-COMMAND_S / DRIFT_S)
            self.drift = keep * self.drift + np.sqrt(1 - keep * keep) * self.rng.normal(0, DRIFT_DEG)
            degrees = self.jump + self.drift + self.rng.normal(0, TREMBLE_DEG, 5)
            self.offset = np.radians(degrees) * self.level
        return self.offset, stall
