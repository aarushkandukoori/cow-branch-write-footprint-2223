"""Tiny dependency-free log-log plotter that writes a grayscale PNG.

Standard library only (zlib + struct). Used by run_demo.py when matplotlib is
not installed, so results/figure.png is always produced. Text uses a built-in
5x7 bitmap font (shown in upper case).
"""
import math
import struct
import zlib

FONT = {
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F),
    "3": (0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    "A": (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    "D": (0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F),
    "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "J": (0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    "N": (0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D),
    "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E),
    "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A),
    "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04),
    "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
    "(": (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02),
    ")": (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
    ",": (0x00, 0x00, 0x00, 0x00, 0x0C, 0x04, 0x08),
    ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C),
    "-": (0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00),
    ":": (0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00),
    "=": (0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00),
    "/": (0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10),
}


def _gray(g):
    return max(0, min(255, int(round(g * 255))))


class Canvas:
    """8-bit grayscale raster, white background."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray([255]) * (w * h)

    def set(self, x, y, g):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = g

    def fill_rect(self, x0, y0, x1, y1, g):
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                self.set(x, y, g)

    def rect(self, x0, y0, x1, y1, g):
        self.line(x0, y0, x1, y0, g)
        self.line(x1, y0, x1, y1, g)
        self.line(x1, y1, x0, y1, g)
        self.line(x0, y1, x0, y0, g)

    def line(self, x0, y0, x1, y1, g, dash=0):
        """Bresenham line; dash > 0 draws dash-on / dash-off pixels."""
        x0, y0, x1, y1 = (int(round(v)) for v in (x0, y0, x1, y1))
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err, i = dx + dy, 0
        while True:
            if not dash or (i // dash) % 2 == 0:
                self.set(x0, y0, g)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy
            i += 1

    def marker(self, x, y, kind, g, r=4):
        x, y = int(round(x)), int(round(y))
        if kind == "o":
            for a in range(-r, r + 1):
                for b in range(-r, r + 1):
                    if a * a + b * b <= r * r + 1:
                        self.set(x + a, y + b, g)
        elif kind == "s":
            self.rect(x - r, y - r, x + r, y + r, g)
            self.rect(x - r + 1, y - r + 1, x + r - 1, y + r - 1, g)
        elif kind == "^":
            for row in range(2 * r + 1):
                half = row // 2
                for a in range(-half, half + 1):
                    self.set(x + a, y - r + row, g)
        elif kind == "D":
            for a in range(-r, r + 1):
                for b in range(-r, r + 1):
                    if abs(a) + abs(b) <= r:
                        self.set(x + a, y + b, g)

    def text(self, x, y, s, g=0, scale=1, anchor="left"):
        width = len(s) * 6 * scale - scale
        if anchor == "center":
            x -= width // 2
        elif anchor == "right":
            x -= width
        for i, ch in enumerate(s.upper()):
            rows = FONT.get(ch)
            if not rows:
                continue
            for r, bits in enumerate(rows):
                for c in range(5):
                    if bits >> (4 - c) & 1:
                        for a in range(scale):
                            for b in range(scale):
                                self.set(x + i * 6 * scale + c * scale + a,
                                         y + r * scale + b, g)

    def text_vertical(self, x, y_center, s, g=0):
        """Text rotated 90 degrees counter-clockwise, centred on y_center."""
        y_start = y_center + (len(s) * 6 - 1) // 2
        for i, ch in enumerate(s.upper()):
            rows = FONT.get(ch)
            if not rows:
                continue
            for r, bits in enumerate(rows):
                for c in range(5):
                    if bits >> (4 - c) & 1:
                        self.set(x + r, y_start - i * 6 - c, g)

    def save_png(self, path):
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)
            raw += self.px[y * self.w:(y + 1) * self.w]

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0)
        with open(path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                    + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
                    + chunk(b"IEND", b""))


def _draw_panel(cv, panel, box):
    left, top, right, bottom = box
    xs = [v for s in panel["series"] for v in s["x"]]
    ys = [v for s in panel["series"] for v in s["y"]] + [h[0] for h in panel["hlines"]]
    lx0, lx1 = math.log10(min(xs) / 1.6), math.log10(max(xs) * 1.6)
    ly0, ly1 = math.log10(min(ys) / 1.6), math.log10(max(ys) * 1.6)

    def to_px(x, y):
        px = left + (math.log10(x) - lx0) / (lx1 - lx0) * (right - left)
        py = bottom - (math.log10(y) - ly0) / (ly1 - ly0) * (bottom - top)
        return px, py

    # Decade ticks and labels.
    for k in range(math.ceil(lx0), math.floor(lx1) + 1):
        px, _ = to_px(10 ** k, 10 ** ly0)
        cv.line(px, bottom, px, bottom - 5, 0)
        cv.text(int(round(px)), bottom + 6, str(10 ** k), 0, anchor="center")
    for k in range(math.ceil(ly0), math.floor(ly1) + 1):
        _, py = to_px(10 ** lx0, 10 ** k)
        cv.line(left, py, left + 5, py, 0)
        cv.text(left - 6, int(round(py)) - 3, str(10 ** k), 0, anchor="right")

    for yv, g in panel["hlines"]:
        _, py = to_px(10 ** lx0, yv)
        cv.line(left, py, right, py, _gray(g), dash=3)

    for s in panel["series"]:
        g = _gray(s["gray"])
        pts = [to_px(x, y) for x, y in zip(s["x"], s["y"])]
        if s["line"] != "none":
            dash = 2 if s["line"] == "dotted" else 0
            for (ax, ay), (bx, by) in zip(pts, pts[1:]):
                cv.line(ax, ay, bx, by, g, dash=dash)
        if s["marker"]:
            for px, py in pts:
                cv.marker(px, py, s["marker"], g)

    cv.rect(left, top, right, bottom, 0)
    cv.text((left + right) // 2, top - 14, panel["title"], 0, anchor="center")
    cv.text((left + right) // 2, bottom + 22, panel["xlabel"], 0, anchor="center")
    if panel.get("ylabel"):
        cv.text_vertical(left - 52, (top + bottom) // 2, panel["ylabel"], 0)

    # Legend, top-left inside the axes, on a white box.
    labeled = [s for s in panel["series"] if s["label"]]
    if labeled:
        width = 34 + 6 * max(len(s["label"]) for s in labeled)
        lx, ly = left + 6, top + 6
        cv.fill_rect(lx, ly, lx + width, ly + 8 + 14 * len(labeled), 255)
        cv.rect(lx, ly, lx + width, ly + 8 + 14 * len(labeled), 160)
        for j, s in enumerate(labeled):
            g = _gray(s["gray"])
            yy = ly + 11 + 14 * j
            if s["line"] != "none":
                cv.line(lx + 5, yy, lx + 25, yy, g, dash=2 if s["line"] == "dotted" else 0)
            if s["marker"]:
                cv.marker(lx + 15, yy, s["marker"], g, r=3)
            cv.text(lx + 30, yy - 3, s["label"], 0)


def render(panels, suptitle, path, w=900, h=552):
    """Draw side-by-side log-log panels and write a grayscale PNG."""
    cv = Canvas(w, h)
    cv.text(w // 2, 10, suptitle, 0, scale=2, anchor="center")
    slot = w // len(panels)
    for i, panel in enumerate(panels):
        left = i * slot + 75
        _draw_panel(cv, panel, (left, 62, left + slot - 105, h - 70))
    cv.save_png(path)
