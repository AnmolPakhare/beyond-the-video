"""Choose frames by what is on screen, so slides, diagrams and code are captured once they are complete."""
from __future__ import annotations

import math

SIZE = (480, 272)
GRID = 4
CHANGED = 0.6  # Share of a tile's outlines that must vanish before its content counts as replaced.


def _tiles(mask):
    height, width = mask.shape
    return mask.reshape(GRID, height // GRID, GRID, width // GRID).sum(axis=(1, 3))


class _View:
    """Outlines of one sampled frame. Text, boxes and arrows survive as outlines on any background."""

    def __init__(self, cv2, np, frame, index: int):
        gray = cv2.cvtColor(cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        self.index = index
        self.edges = cv2.Canny(gray, 40, 120) > 0
        smooth = cv2.GaussianBlur(gray, (3, 3), 0)  # Tolerates tiny shifts and compression noise.
        self.dx, self.dy = (cv2.Sobel(smooth, cv2.CV_32F, *order) for order in ((1, 0), (0, 1)))
        self.strength = np.hypot(self.dx, self.dy)
        self.tiles = _tiles(self.edges)
        self.detail = int(self.tiles.sum())
        self.settled = False

    def missing_in(self, other):
        """Outline pixels with no similar outline at the same place in the other view.

        Direction matters because one block of dense text covers the same area as another. Contrast does not,
        so dimmed or highlighted content still counts as present.
        """
        same = self.dx * other.dx + self.dy * other.dy > 0.6 * self.strength * other.strength
        return self.edges & ~(same & (other.strength > 0.2 * self.strength))

    def lost_in(self, other):
        """Share of this view's outlines missing from the other one, per tile, and which tiles have content."""
        filled = self.tiles >= 0.004 * self.edges.size / GRID ** 2
        return _tiles(self.missing_in(other)) / self.tiles.clip(min=1), filled

    def replaced_by(self, other) -> bool:
        lost, filled = self.lost_in(other)
        count = int(filled.sum())
        # Several tiles must change: a presenter moving in a corner is not new content.
        return count > 0 and int(((lost > CHANGED) & filled).sum()) >= max(min(2, count), math.ceil(count / 3))

    def matches(self, other) -> bool:
        return all(not ((lost > 0.08) & filled).any()
                   for lost, filled in (self.lost_in(other), other.lost_in(self)))


def find_scenes(capture, cv2, np, fps: float, count: int) -> list[dict]:
    """Decode the video once and return stretches showing the same content, each with its most complete frame."""
    duration = count / fps
    step = max(1, round(fps * max(min(1.0, duration / 12), duration / 7200)))
    scenes, anchor, best, previous, start = [], None, None, None, 0

    def finish(end):
        if best is not None and best.detail >= 0.0008 * best.edges.size:  # Skip blank and faded-out stretches.
            scenes.append({"start": start / fps, "end": end / fps, "view": best})

    index = 0
    while capture.grab():
        if index % step == 0:
            ok, frame = capture.retrieve()
            if ok and frame is not None:
                view = _View(cv2, np, frame, index)
                if previous is not None:
                    changed = view.missing_in(previous).sum() + previous.missing_in(view).sum()
                    view.settled = changed <= 0.1 * max(view.detail, previous.detail, 1)
                if best is None or anchor.replaced_by(view) or best.replaced_by(view):
                    finish(index)
                    anchor = best = view
                    start = index
                elif view.settled >= best.settled and view.detail >= (0.98 if best.settled else 0.8) * best.detail:
                    best = view  # Content was added or an animation finished: keep the more complete state.
                previous = view
        index += 1
    finish(index)
    return scenes


def choose_scenes(scenes: list[dict], limit: int) -> list[dict]:
    """Drop repeats and constant motion, then keep informative scenes from across the whole video."""
    if not scenes:
        return []
    spacing = (scenes[-1]["end"] - scenes[0]["start"]) / limit
    unique = []
    for scene in scenes:
        # Nothing stays still while a person talks, a camera moves or code scrolls: sample that at the usual pace.
        if (not scene["view"].settled and unique and not unique[-1]["view"].settled
                and scene["start"] - unique[-1]["start"] < spacing):
            continue
        if not any(scene["view"].matches(other["view"]) for other in unique):
            unique.append(scene)

    def score(scene):
        view = scene["view"]
        # Teaching material stays on screen; b-roll and transitions pass quickly.
        return (math.sqrt(scene["end"] - scene["start"]) * (0.3 + min(1, view.detail / view.edges.size / 0.02))
                * (1 if view.settled else 0.4))

    chosen, remaining = [], list(unique)
    while remaining and len(chosen) < limit:
        def value(scene):
            gap = min((abs(scene["start"] - other["start"]) for other in chosen), default=spacing)
            return score(scene) * min(1, gap / spacing)  # Spread the budget instead of clustering it.
        best = max(remaining, key=value)
        remaining.remove(best)
        chosen.append(best)
    return sorted(chosen, key=lambda scene: scene["start"])
