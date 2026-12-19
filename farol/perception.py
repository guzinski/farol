"""Perception: detection/tracking (YOLO), traffic light colour and analysis of the corridor ahead."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

import cv2
import numpy as np
from ultralytics import YOLO

# COCO classes we care about
PERSON, BICYCLE, CAR, MOTORCYCLE, BUS, TRUCK, TRAFFIC_LIGHT, STOP_SIGN = 0, 1, 2, 3, 5, 7, 9, 11
CLASSES = [PERSON, BICYCLE, CAR, MOTORCYCLE, BUS, TRUCK, TRAFFIC_LIGHT, STOP_SIGN]
# class -> object kind (translated through the "object.<kind>" message keys)
VULNERABLE = {PERSON: "pedestrian", BICYCLE: "cyclist", MOTORCYCLE: "motorcycle"}
VEHICLES = {CAR: "vehicle", BUS: "bus", TRUCK: "truck"}


@dataclass
class Detection:
    id: int
    cls: int
    conf: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2
    in_corridor: bool = False
    ttc: float | None = None  # estimated time to collision (s)
    color: str | None = None  # traffic lights only: "red", "yellow" or "green"
    from_behind: bool = False  # traffic lights only: its back or side faces the camera
    position: str | None = None  # traffic lights only: "left", "ahead" or "right" when it counts


def prefer_directml() -> bool:
    """Makes ONNX models run on the GPU through DirectML (any DirectX 12 GPU on Windows: AMD,
    Intel or NVIDIA). Ultralytics only picks CUDA, CoreML or Windows ML (Windows 11 24H2+) by
    itself, so on Windows 10 it would fall back to the CPU. Needs the `onnxruntime-directml`
    package; does nothing without it."""
    try:
        import onnxruntime as ort
    except ImportError:
        return False
    if "DmlExecutionProvider" not in ort.get_available_providers():
        return False
    if getattr(ort.InferenceSession, "farol_directml", False):
        return True
    base = ort.InferenceSession

    class DirectMLSession(base):
        farol_directml = True

        def __init__(self, path, sess_options=None, providers=None, **kwargs):
            if providers == ["CPUExecutionProvider"]:
                providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
                sess_options = sess_options or ort.SessionOptions()
                sess_options.enable_mem_pattern = False  # not supported by DirectML
                sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            super().__init__(path, sess_options, providers=providers, **kwargs)

    ort.InferenceSession = DirectMLSession
    return True


class Detector:
    def __init__(self, model: str = "yolo11s.pt", imgsz: int = 1600, conf: float = 0.3):
        if str(model).endswith(".onnx"):
            prefer_directml()
        self.model = YOLO(model, task="detect")
        self.imgsz = imgsz
        self.conf = conf

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        r = self.model.track(
            frame, persist=True, classes=CLASSES, imgsz=self.imgsz, conf=self.conf,
            tracker="bytetrack.yaml", verbose=False,
        )[0]
        dets = []
        if r.boxes is None or r.boxes.id is None:
            return dets
        for box, cls, conf, tid in zip(
            r.boxes.xyxy.int().tolist(), r.boxes.cls.int().tolist(),
            r.boxes.conf.tolist(), r.boxes.id.int().tolist(),
        ):
            dets.append(Detection(tid, cls, conf, tuple(box)))
        return dets


def lit_pixel_counts(frame: np.ndarray, box: tuple[int, int, int, int]) -> tuple[dict[str, int], int] | None:
    """Bright, saturated pixels of each lamp hue inside a traffic light box, and the box area.
    In a vertical light each colour only counts in its own lamp's third (red top, yellow middle,
    green bottom), so a yellow-painted housing or a reflection does not read as a lit lamp.
    None when the box is too small to read."""
    x1, y1, x2, y2 = box
    crop = frame[max(y1, 0):y2, max(x1, 0):x2]
    if crop.size == 0 or crop.shape[0] < 8:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lit = (s > 90) & (v > 160)
    hues = {
        "red": (h < 10) | (h > 168),
        "yellow": (h >= 14) & (h <= 34),
        "green": (h >= 42) & (h <= 98),
    }
    if crop.shape[0] >= 2 * crop.shape[1]:
        third = np.zeros(h.shape, dtype=np.uint8)
        bounds = np.linspace(0, h.shape[0], 4).astype(int)
        for i in range(3):
            third[bounds[i]:bounds[i + 1]] = i
        for i, color in enumerate(hues):
            hues[color] = hues[color] & (third == i)
    counts = {color: int((lit & mask).sum()) for color, mask in hues.items()}
    return counts, lit.size


def thirds_brightness(frame: np.ndarray, box) -> tuple[float, float, float] | None:
    """Mean brightness of the top, middle and bottom thirds of a box."""
    x1, y1, x2, y2 = box
    crop = frame[max(y1, 0):y2, max(x1, 0):x2]
    if crop.size == 0 or crop.shape[0] < 6:
        return None
    v = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[..., 2].astype(np.float32)
    top, mid, bottom = np.array_split(v, 3, axis=0)
    return float(top.mean()), float(mid.mean()), float(bottom.mean())


def lamp_by_position(frame: np.ndarray, box, min_gap: float = 25) -> str | None:
    """Reads a vertical light by which lamp is lit: top = red, middle = yellow, bottom = green.
    Works when the colour itself is washed out (old incandescent lamps in direct sun, LED green
    that the camera renders almost white), as long as one third is clearly brighter."""
    x1, y1, x2, y2 = box
    if y2 - y1 < 2 * (x2 - x1):  # not a vertical light, or seen from the side
        return None
    thirds = thirds_brightness(frame, box)
    if thirds is None:
        return None
    ranked = sorted(range(3), key=lambda i: thirds[i], reverse=True)
    if thirds[ranked[0]] - thirds[ranked[1]] < min_gap:
        return None
    return ("red", "yellow", "green")[ranked[0]]


def seen_from_behind(frame: np.ndarray, box, max_housing: float = 0.25, min_dark: float = 0.25) -> bool:
    """True for a light seen from the back or the side. Porto Alegre paints its signal housings
    yellow: from behind the box is mostly that yellow, while from the front it is the dark face
    and lamps. Sunlight on a yellow back would otherwise read as a lit lamp."""
    x1, y1, x2, y2 = box
    crop = frame[max(y1, 0):y2, max(x1, 0):x2]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    housing = ((h >= 12) & (h <= 35) & (s > 40) & (v > 90)).mean()
    return housing > max_housing and (v < 90).mean() < min_dark


def _lamp_pixels(mask: np.ndarray) -> tuple[int, int, int]:
    """Pixels of a mask in the top, middle and bottom thirds of a box."""
    n = mask.shape[0]
    top, bottom = n // 3, n * 2 // 3
    return int(mask[:top].sum()), int(mask[top:bottom].sum()), int(mask[bottom:].sum())


def _gathered(mask: np.ndarray, lamp: int, fraction: float) -> bool:
    """True when a mask fills enough of the middle half of one lamp's third, with at most a
    quarter as many pixels in the other two. Red or green only at the sides of the third is what
    is behind the light, such as a sign or leaves."""
    n, w = mask.shape
    inner = mask[:, w // 4:w - w // 4]
    area = (n // 3 if lamp == 0 else n - n * 2 // 3) * inner.shape[1]
    pixels = _lamp_pixels(mask)
    return _lamp_pixels(inner)[lamp] >= max(4, fraction * area) \
        and 4 * (sum(pixels) - pixels[lamp]) <= pixels[lamp]


def faint_lamp(hsv: np.ndarray, housing: bool, thirds: tuple[float, float, float]) -> str | None:
    """Reads a vertical light whose lamp is lit but has few saturated pixels: a lamp or arrow
    that renders almost white, or a red one dimmed by LED flicker. Brightness alone is not
    enough: a dark pole against the sky also has one brighter third."""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (h >= 42) & (h <= 98)
    if _gathered(green & (s >= 35) & (v >= 100), 2, 0.1):
        return "green"
    if _gathered(((h < 8) | (h > 165)) & (s >= 70) & (v >= 100), 0, 0.3):
        return "red"
    if not housing:
        tinted = (s >= 12) & (v >= 150)
        if thirds[2] - max(thirds[0], thirds[1]) >= 25 and _gathered(green & tinted, 2, 0.2):
            return "green"
        if thirds[0] - max(thirds[1], thirds[2]) >= 25 and _gathered(((h < 10) | (h > 165)) & tinted, 0, 0.4):
            return "red"
    return None


def traffic_light_color(frame: np.ndarray, box: tuple[int, int, int, int]) -> str | None:
    """Classifies the lit lamp by the hue and place of the bright, saturated pixels, falling
    back to a faint lamp in a vertical light."""
    read = lit_pixel_counts(frame, box)
    if read is None:
        return None
    counts, area = read
    x1, y1, x2, y2 = box
    crop = frame[max(y1, 0):y2, max(x1, 0):x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    n, w = h.shape
    vertical = n >= 2 * w
    lit = (s > 90) & (v > 160)
    if not vertical:
        # The lamps are not in clean thirds here, but red is still never at the bottom nor green
        # at the top. Boxes wider than tall are not traffic lights (a transformer, a sign).
        counts = dict(counts)
        for color, mask in (("red", (h < 10) | (h > 168)), ("green", (h >= 42) & (h <= 98))):
            rows = np.nonzero(lit & mask)[0]
            center = (rows.mean() + 0.5) / n if rows.size else 0.5
            if w > 1.1 * n or (center >= 0.54 if color == "red" else center <= 0.42):
                counts[color] = 0
    minimum = max(4, 0.02 * area)
    thirds = thirds_brightness(frame, box)
    # Porto Alegre paints its housings yellow, so yellow pixels alone say nothing. A lit yellow
    # lamp puts them in the middle third, far more than the housing does above and below it, and
    # makes that third clearly the brightest.
    yellow = _lamp_pixels(lit & (h >= 14) & (h <= 34))
    yellow_lamp = yellow[1] >= minimum and yellow[1] >= 3 * max(yellow[0], yellow[2]) \
        and thirds[1] - max(thirds[0], thirds[2]) >= 20
    housing = seen_from_behind(frame, box)
    color = "green" if counts["green"] > counts["red"] else "red"
    if counts[color] >= minimum:
        if yellow_lamp:  # two lamps at once: a painted sign that announces a traffic light
            return None
        # In direct sun the yellow frame around the face of a front-facing light also passes
        # the housing test, so the lit colour must beat the yellow or match the brighter lamp.
        if housing and counts[color] <= counts["yellow"] and lamp_by_position(frame, box) != color:
            return None
        return color
    if yellow_lamp:
        return "yellow"
    return faint_lamp(hsv, housing, thirds) if vertical else None


class Corridor:
    """Trapezoid ahead of the car: anything whose bottom edge is inside it is in the way."""

    def __init__(self, width: int, height: int, horizon: float = 0.55,
                 hood: float = 0.92, bottom_half_width: float = 0.30, top_half_width: float = 0.04,
                 center: float = 0.5):
        self.w, self.h = width, height
        c = center * width
        self.y_top, self.y_bottom = horizon * height, hood * height
        self.polygon = np.array([
            [c - bottom_half_width * width, self.y_bottom],
            [c - top_half_width * width, self.y_top],
            [c + top_half_width * width, self.y_top],
            [c + bottom_half_width * width, self.y_bottom],
        ], dtype=np.int32)

    def contains(self, box) -> bool:
        x1, _, x2, y2 = box
        y = min(y2, self.y_bottom - 1)
        # tests the centre and the 30%/70% points of the box's bottom edge
        return any(
            cv2.pointPolygonTest(self.polygon, (float(x), float(y)), False) >= 0
            for x in ((x1 + x2) / 2, x1 + (x2 - x1) * 0.3, x1 + (x2 - x1) * 0.7)
        )

    def proximity(self, box) -> float:
        """0 = at the horizon, 1 = touching the hood."""
        return float(np.clip((box[3] - self.y_top) / (self.y_bottom - self.y_top), 0, 1))


class TTCEstimator:
    """Time to collision from the box growth rate (no real distance needed)."""

    def __init__(self, window_s: float = 0.8):
        self.window = window_s
        self.history: dict[int, deque] = {}

    def update(self, t: float, det: Detection) -> float | None:
        x1, y1, x2, y2 = det.box
        size = float(np.sqrt(max(x2 - x1, 1) * max(y2 - y1, 1)))
        h = self.history.setdefault(det.id, deque())
        h.append((t, size))
        while h and t - h[0][0] > self.window:
            h.popleft()
        if len(h) < 4 or h[-1][0] - h[0][0] < self.window * 0.5:
            return None
        ts = np.array([p[0] for p in h])
        sizes = np.array([p[1] for p in h])
        rate = np.polyfit(ts, sizes, 1)[0]  # px/s
        if rate <= 0.03 * size:  # growing less than 3%/s: not approaching in a relevant way
            return None
        return float(size / rate)

    def prune(self, live_ids: set[int]):
        for k in [k for k in self.history if k not in live_ids]:
            del self.history[k]


class RelevantTrafficLight:
    """Picks the traffic light that applies to the driver and smooths its colour across frames."""

    def __init__(self, width: int, height: int, frames: int = 9):
        self.w, self.h = width, height
        self.votes: deque = deque(maxlen=frames)
        self.state: str | None = None

    @property
    def display(self) -> list[str | None]:
        return [self.state]

    def update(self, lights: list[Detection], t: float = 0.0) -> str | None:
        candidates = [s for s in lights if s.color and s.box[3] < 0.65 * self.h]
        chosen = None
        if candidates:
            def score(s: Detection) -> float:
                x1, y1, x2, y2 = s.box
                offset = abs((x1 + x2) / 2 - self.w / 2) / (self.w / 2)
                return (y2 - y1) * (1.0 - 0.6 * offset)  # bigger and more central
            chosen = max(candidates, key=score)
        self.votes.append(chosen.color if chosen else None)
        color, count = Counter(self.votes).most_common(1)[0]
        if count >= (self.votes.maxlen * 2) // 3 and len(self.votes) == self.votes.maxlen:
            self.state = color
        return self.state


POSITIONS = ("left", "ahead", "right")


class RedMemory:
    """Remembers each light last read as red. LED lamps flicker with the mains, and against the
    camera's frame rate a lit red can look off for many seconds. A light that was red and now
    shows no lamp at all still counts as red until it shows another colour or leaves the view."""

    def __init__(self, hold_s: float = 30, lost_s: float = 3):
        self.hold_s, self.lost_s = hold_s, lost_s
        self.reds: list[dict] = []  # id, box, seen (last sighting), read (last actual red)
        self.turned_green_at = float("-inf")  # when a light remembered as red last read green

    def update(self, t: float, lights: list[Detection]) -> set[int]:
        """Returns the indices of the colourless lights that still count as red."""
        self.reds = [r for r in self.reds if t - r["seen"] <= self.lost_s and t - r["read"] <= self.hold_s]
        held, kept, free = set(), [], set(range(len(lights)))
        for r in self.reds:
            match = min((i for i in free if same_light(r, lights[i])),
                        key=lambda i: (lights[i].id != r["id"], center_distance(r["box"], lights[i].box)), default=None)
            if match is None:
                kept.append(r)
                continue
            free.remove(match)
            light = lights[match]
            if light.color is None:
                held.add(match)
            elif light.color == "green":
                self.turned_green_at = t
            if light.color in (None, "red"):
                kept.append(dict(id=light.id, box=light.box, seen=t, read=t if light.color else r["read"]))
        kept += [dict(id=lights[i].id, box=lights[i].box, seen=t, read=t) for i in sorted(free) if lights[i].color == "red"]
        self.reds = kept
        return held


def center_distance(a, b) -> float:
    return float(np.hypot(a[0] + a[2] - b[0] - b[2], a[1] + a[3] - b[1] - b[3]) / 2)


def same_light(red: dict, light: Detection) -> bool:
    """About the same size, and the same track or within one and a half heights of where it was.
    A new track that shows no lamp and is seen from behind is another light."""
    a, b = red["box"], light.box
    ha, hb = a[3] - a[1], b[3] - b[1]
    near = center_distance(a, b) < 1.5 * max(ha, hb) and not (light.color is None and light.from_behind)
    return hb < 1.5 * ha and ha < 1.5 * hb and (light.id == red["id"] or near)


class TrafficLightsByPosition:
    """Tracks one colour per side of the image (left / ahead / right) instead of a single light,
    for junctions where each movement has its own signal.

    `state` is a colour name when every visible light agrees, a tuple of (position, colour)
    pairs when they differ, and None when no light is visible.
    """

    def __init__(self, width: int, height: int, frames: int = 9,
                 left_until: float = 0.38, right_from: float = 0.62, min_relative_height: float = 0.5):
        self.w, self.h = width, height
        self.left_until, self.right_from = left_until * width, right_from * width
        self.min_relative_height = min_relative_height
        self.votes = {p: deque(maxlen=frames) for p in POSITIONS}
        self.colors: dict[str, str | None] = {p: None for p in POSITIONS}
        self.state: str | tuple | None = None
        self.memory = RedMemory()

    @property
    def display(self) -> list[str | None]:
        return [self.colors[p] for p in POSITIONS]

    def _position(self, box) -> str:
        x = (box[0] + box[2]) / 2
        return "left" if x < self.left_until else "right" if x > self.right_from else "ahead"

    def update(self, lights: list[Detection], t: float = 0.0) -> str | tuple | None:
        inside = [s for s in lights if s.box[3] < 0.65 * self.h]
        held = self.memory.update(t, inside)
        candidates = [s for i, s in enumerate(inside) if s.color or i in held]
        if candidates:
            # much smaller lights belong to the next junction, not this one
            tallest = max(s.box[3] - s.box[1] for s in candidates)
            candidates = [s for s in candidates if s.box[3] - s.box[1] >= self.min_relative_height * tallest]
        for s in candidates:
            s.position = self._position(s.box)
        if not any(s.position == "left" for s in candidates):
            # A turn arrow often hangs beside the main signal, both in front of the car. The left
            # one of two lights side by side at the same height and size is the left movement.
            ahead = [s for s in candidates if s.position == "ahead"]
            for a in ahead:
                if any(side_by_side(a.box, b.box) for b in ahead if b is not a):
                    a.position = "left"
        best: dict[str, Detection] = {}
        for s in candidates:
            other = best.get(s.position)
            if other is None or s.box[3] - s.box[1] > other.box[3] - other.box[1]:
                best[s.position] = s
        for p in POSITIONS:
            votes = self.votes[p]
            votes.append((best[p].color or "red") if p in best else None)
            color, count = Counter(votes).most_common(1)[0]
            if count >= (votes.maxlen * 2) // 3 and len(votes) == votes.maxlen:
                self.colors[p] = color
        seen = [(p, self.colors[p]) for p in POSITIONS if self.colors[p]]
        if not seen:
            self.state = None
        elif len({c for _, c in seen}) == 1:
            self.state = seen[0][1]
        else:
            self.state = tuple(seen)
        return self.state


def side_by_side(left, right) -> bool:
    """True when box `left` sits wholly left of `right`, overlapping it vertically by more than
    half of the shorter one, with heights within a factor of 1.5."""
    hl, hr = left[3] - left[1], right[3] - right[1]
    overlap = min(left[3], right[3]) - max(left[1], right[1])
    return left[2] < right[0] and overlap > 0.5 * min(hl, hr) and hr / 1.5 < hl < hr * 1.5


def red_fraction(frame: np.ndarray, box) -> float:
    """A STOP sign is almost entirely red; a speed limit sign (red border, white middle) is not."""
    x1, y1, x2, y2 = box
    crop = frame[max(y1, 0):y2, max(x1, 0):x2]
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return float((((h < 10) | (h > 168)) & (s > 80) & (v > 60)).mean())


def riding(person, vehicle) -> bool:
    """The person is on the motorcycle/bicycle: centres aligned and boxes overlapping vertically."""
    overlap_x = min(person[2], vehicle[2]) - max(person[0], vehicle[0])
    narrower = max(1, min(person[2] - person[0], vehicle[2] - vehicle[0]))
    return overlap_x / narrower > 0.5 and person[3] > vehicle[1] and person[1] < vehicle[3]
