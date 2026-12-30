import math

CORNER_RADIUS = 50   # how close to a corner counts as grabbing it
MIN_SIZE = 40        # smaller boxes are treated as accidents


class SelectionBox:
    def __init__(self, width, height):
        self.width, self.height = width, height
        self.box = None          # (left, top, right, bottom)
        self.mode = "idle"       # idle, create, move or resize
        self.before = None       # box before this drag, for undoing
        self.anchor = (0, 0)     # corner that stays fixed
        self.offset = (0, 0)     # gap between cursor and grabbed point

    def corners(self):
        l, t, r, b = self.box
        return [(l, t), (r, t), (r, b), (l, b)]

    def hit_test(self, x, y):
        """Return the mode a pinch here would start, and the corner index."""
        if self.box is None:
            return "create", None
        l, t, r, b = self.box
        inside = l <= x <= r and t <= y <= b
        radius = CORNER_RADIUS
        if inside:
            # Leave room in the middle of small boxes for moving
            radius = min(radius, min(r - l, b - t) / 3)
        distances = [math.hypot(x - cx, y - cy) for cx, cy in self.corners()]
        nearest = distances.index(min(distances))
        if distances[nearest] <= radius:
            return "resize", nearest
        return ("move", None) if inside else ("create", None)

    def update(self, cursor, pinching):
        """Call once per frame."""
        if cursor is None or not pinching:
            if self.mode != "idle":
                self._finish()
            return
        if self.mode == "idle":
            self._start(*cursor)
        self._drag(*cursor)

    def _start(self, x, y):
        self.before = self.box
        self.mode, corner = self.hit_test(x, y)
        if self.mode == "create":
            self.anchor, self.offset = (x, y), (0, 0)
        elif self.mode == "move":
            self.offset = (self.box[0] - x, self.box[1] - y)
        else:
            corners = self.corners()
            cx, cy = corners[corner]
            self.anchor = corners[(corner + 2) % 4]   # opposite corner
            self.offset = (cx - x, cy - y)

    def _drag(self, x, y):
        x, y = x + self.offset[0], y + self.offset[1]
        if self.mode == "move":
            w = self.box[2] - self.box[0]
            h = self.box[3] - self.box[1]
            x = min(max(x, 0), self.width - w)
            y = min(max(y, 0), self.height - h)
            self.box = (x, y, x + w, y + h)
        else:
            x = min(max(x, 0), self.width)
            y = min(max(y, 0), self.height)
            ax, ay = self.anchor
            self.box = (min(x, ax), min(y, ay), max(x, ax), max(y, ay))

    def _finish(self):
        l, t, r, b = self.box
        if r - l < MIN_SIZE or b - t < MIN_SIZE:
            self.box = self.before
        self.mode = "idle"