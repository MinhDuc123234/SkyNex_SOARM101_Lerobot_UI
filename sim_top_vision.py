"""Lamp and hole coordinates for GLF-ACT, measured in the simulator's top camera image.

YOLO gives lamp boxes and hole segmentations in pixels; the known pose of the top camera turns them into metres.
A lamp counts as placed when its box lies over a hole. The segmentation model does not see a hole once a lamp stands
in it, so every hole is remembered from the time it was visible.
"""
from dataclasses import dataclass

import numpy as np

OVERLAP_MIN = 0.5            # share of the lamp box that must lie over the hole (a seated lamp: about 0.6)
LAMP_VIEW_Z = 0.010          # the centre of a lamp box is the image of a point this far above the lamp base
HOLE_BIAS_PX = (0.75, 0.75)  # measured: this model's masks end this much too early on the right and at the bottom
MASK_SCALE = 1.07            # measured: its masks are this much wider than the hole
SAME_HOLE_M = 0.010          # a visible hole this close to a remembered one is the same hole
TRAY_MOVED_M = 0.004


class TopCamera:
    """Pinhole model of a MuJoCo free camera (image x to the right, y down)."""

    def __init__(self, camera, fovy, width, height):
        azimuth, elevation = np.radians(camera.azimuth), np.radians(camera.elevation)
        self.forward = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth),
                                 np.sin(elevation)])
        self.right = np.array([np.sin(azimuth), -np.cos(azimuth), 0.0])
        self.up = np.cross(self.right, self.forward)
        self.position = np.array(camera.lookat, dtype=float) - float(camera.distance) * self.forward
        self.width, self.height = width, height
        self.focal = height / 2 / np.tan(np.radians(fovy) / 2)

    def to_world(self, u, v, z):
        """World x, y of an image point that is known to lie at height z."""
        ray = (self.forward + (u - self.width / 2) / self.focal * self.right
               - (v - self.height / 2) / self.focal * self.up)
        return (self.position + ray * (z - self.position[2]) / ray[2])[:2]

    def to_image(self, x, y, z):
        d = np.array([x, y, z]) - self.position
        depth = d @ self.forward
        return (self.width / 2 + self.focal * (d @ self.right) / depth,
                self.height / 2 - self.focal * (d @ self.up) / depth)

    def same_view(self, other):
        return (other is not None and self.width == other.width and self.height == other.height
                and self.focal == other.focal and np.allclose(self.position, other.position)
                and np.allclose(self.forward, other.forward))


def overlap(box, mask):
    """Share of a lamp box covered by a hole mask."""
    height, width = mask.shape
    x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
    x2, y2 = min(width, int(np.ceil(box[2]))), min(height, int(np.ceil(box[3])))
    return float(mask[y1:y2, x1:x2].mean()) if x2 > x1 and y2 > y1 else 0.0


@dataclass
class Lamp:
    box: tuple
    position: np.ndarray      # estimated centre of the lamp base (x, y, z)
    hole: int | None = None   # the hole it stands in
    score: float = 0.0


class HoleMap:
    """The four holes of the brown tray: pocket pattern from the tray's drawing, tray position from the masks."""

    def __init__(self, pockets, radius, floor_z):
        self.pockets, self.radius, self.floor_z = np.asarray(pockets, dtype=float), float(radius), float(floor_z)
        self.tray = None      # x, y of the tray centre
        self.masks = {}       # hole -> mask, as last seen while the hole was empty
        self.camera = None

    def update(self, camera, masks, lamps_xy=()):
        if self.camera is not None and not camera.same_view(self.camera):
            self.tray, self.masks = None, {}
        self.camera = camera
        seen = []
        for mask in masks:
            ys, xs = np.nonzero(mask)
            if len(xs):
                seen.append((camera.to_world(xs.mean() + 0.5 + HOLE_BIAS_PX[0], ys.mean() + 0.5 + HOLE_BIAS_PX[1],
                                             self.floor_z), mask))
        if not seen:
            return
        best = None
        for centre, _ in seen:                     # try every way to lay the pocket pattern over the masks
            for pocket in self.pockets:
                tray = centre - pocket
                pairs = {}
                for n, (other, _) in enumerate(seen):
                    gaps = np.hypot(*(self.pockets + tray - other).T)
                    k = int(np.argmin(gaps))
                    if gaps[k] < SAME_HOLE_M and k not in pairs:
                        pairs[k] = n
                covered = sum(any(np.hypot(*(self.pockets[k] + tray - xy)) < self.radius for xy in lamps_xy)
                              for k in range(len(self.pockets)) if k not in pairs)
                near = 0.0 if self.tray is None else -float(np.hypot(*(tray - self.tray)))
                # Holes that match, then the position known from before, then lamps standing where a hole is missing.
                rank = (len(pairs), round(near, 2), covered, near)
                if best is None or rank > best[0]:
                    best = (rank, pairs)
        pairs = best[1]
        tray = np.mean([seen[n][0] - self.pockets[k] for k, n in pairs.items()], axis=0)
        if self.tray is None or len(pairs) == len(self.pockets) or np.hypot(*(tray - self.tray)) > TRAY_MOVED_M:
            if self.tray is not None and np.hypot(*(tray - self.tray)) > TRAY_MOVED_M:
                self.masks = {}                    # the tray was moved: old masks are in the wrong place
            self.tray = tray
        for k, n in pairs.items():
            self.masks[k] = seen[n][1]

    def centre(self, hole):
        return self.tray + self.pockets[hole]

    def mask(self, hole):
        """Remembered segmentation; a hole that was never seen empty is drawn from the tray's position."""
        if hole not in self.masks:
            u, v = self.camera.to_image(*self.centre(hole), self.floor_z)
            u, v = u - HOLE_BIAS_PX[0], v - HOLE_BIAS_PX[1]  # as the model would have drawn it
            r = MASK_SCALE * self.radius * self.camera.focal / (self.camera.position[2] - self.floor_z)
            ys, xs = np.ogrid[:self.camera.height, :self.camera.width]
            return (xs + 0.5 - u) ** 2 + (ys + 0.5 - v) ** 2 <= r * r
        return self.masks[hole]

    def all_masks(self):
        return [] if self.tray is None else [self.mask(k) for k in range(len(self.pockets))]


def locate(camera, boxes, masks, holes, base_height):
    """Measure the scene in one top image. base_height(xy) -> height of the surface a lamp stands on there."""
    def position(box, z):
        return camera.to_world((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, z + LAMP_VIEW_Z)

    rough = [position(box, 0.005) for box in boxes]
    holes.update(camera, masks, rough)
    remembered = holes.all_masks()
    lamps = []
    for box, xy in zip(boxes, rough):
        z = base_height(xy)
        lamps.append(Lamp(tuple(box), np.array([*position(box, z), z])))
    pairs = sorted(((overlap(lamp.box, mask), n, k) for n, lamp in enumerate(lamps)
                    for k, mask in enumerate(remembered)), reverse=True)
    used = set()
    for score, n, k in pairs:                      # one lamp per hole, best overlap first
        lamps[n].score = max(lamps[n].score, score)
        if score >= OVERLAP_MIN and lamps[n].hole is None and k not in used:
            lamps[n].hole = k
            used.add(k)
    return lamps
