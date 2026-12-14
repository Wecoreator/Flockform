"""Graffiti "piece" render: a throw-up (bubble) or outlined-3D handstyle drawn from the final graph.

Pure numpy/OpenCV/stdlib so it runs natively and inside Pyodide. The style is a deterministic
"genome": the main choices follow the data (graph complexity, stroke width, ink colour) and a hash
of the input graphs only breaks ties and places details. No global randomness is used.
"""
import colorsys
import hashlib

import cv2
import numpy as np

from .graph_render import _resample_curve_to_points

SS = 3  # supersampling factor for the letter shapes
BLACK, WHITE = (20, 20, 23), (250, 250, 247)
NEUTRAL = (24, 24, 26)
MIN_CONTRAST = 30.  # Lab L difference between outline and fill


# ------------------------------------------------------------------ colour

def _lab(rgb) -> np.ndarray:
    lab = cv2.cvtColor(np.uint8([[[int(c) for c in rgb]]]), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
    return np.array([lab[0] * 100 / 255, lab[1] - 128, lab[2] - 128], np.float32)


def lab_lightness(rgb) -> float:
    return float(_lab(rgb)[0])


def vivid(rgb) -> tuple[int, int, int]:
    """Boost chroma and clamp lightness to ~30-58; near-neutral ink becomes near-black."""
    L, a, b = _lab(rgb)
    c = float(np.hypot(a, b))
    if c < 6:
        return NEUTRAL
    k = max(1.9, 38 / c)
    L = float(np.clip(L, 30, 58))
    lab2 = np.float32([[[L * 255 / 100, np.clip(a * k + 128, 0, 255), np.clip(b * k + 128, 0, 255)]]]).astype(np.uint8)
    return tuple(int(v) for v in cv2.cvtColor(lab2, cv2.COLOR_LAB2RGB)[0, 0])


def _hls(rgb):
    return colorsys.rgb_to_hls(*(np.asarray(rgb, float) / 255))


def _from_hls(h, l, s):
    return tuple(int(round(255 * v)) for v in colorsys.hls_to_rgb(h % 1, float(np.clip(l, 0, 1)), float(np.clip(s, 0, 1))))


def is_neutral(base_rgb) -> bool:
    base = tuple(int(c) for c in base_rgb)
    return base == NEUTRAL or _hls(base)[2] < 0.15 or float(np.hypot(*_lab(base)[1:])) < 6


def _mix(a, b, t):
    return tuple(int(round(x * (1 - t) + y * t)) for x, y in zip(a, b))


# Classic spray-can hues (HLS hue) used as accents on neutral pieces: red, orange, yellow,
# green, teal, blue, violet, pink.
ACCENT_HUES = (0.0, 0.07, 0.14, 0.33, 0.48, 0.61, 0.75, 0.9)


def piece_palette(base_rgb, scheme: str, accent: float | None = None):
    """Return fill, fill2, outline, block, keyline colours for a scheme.

    `accent` (an HLS hue) colours the 3D and keyline of neutral pieces, so grey local ink
    does not always give a black-and-white piece. It is ignored for chromatic ink.
    """
    base = tuple(int(c) for c in base_rgb)
    h, _, s = _hls(base)
    neutral = is_neutral(base)
    if neutral:
        h, s = 0.0, 0.0
    if scheme == "white":       # near-white fill, black outline, dark-grey 3D (the neutral-ink classic)
        fill, fill2, outline, block, key = (246, 246, 242), (208, 208, 204), BLACK, (52, 52, 56), WHITE
    elif scheme == "ink":       # black fill, white outline, the 3D carries the colour
        fill, fill2, outline, block, key = (30, 30, 33), (64, 64, 70), (244, 244, 240), (90, 90, 96), BLACK
    elif scheme == "chrome":    # silver fill, black outline, black 3D
        fill, fill2, outline, block = (206, 208, 212), (150, 153, 160), BLACK, BLACK
        key = WHITE if neutral else _from_hls(h, .55, max(s, .6))
    elif scheme == "tint":      # light tint of the local colour, dark outline in the same hue
        fill, fill2, outline, block, key = (_from_hls(h, .74, s), _from_hls(h, .62, s), _from_hls(h, .14, s),
                                            _from_hls(h, .32, s), WHITE)
    elif scheme == "solid":     # saturated local colour, black outline, deep-shade 3D
        fill, fill2, outline, block, key = (_from_hls(h, .5, s), _from_hls(h, .38, s), BLACK,
                                            _from_hls(h, .22, s), WHITE)
    elif scheme == "pop":       # local colour with its complement as 3D
        fill = _from_hls(h + .5, .62, .85) if neutral else _from_hls(h, .58, max(s, .7))
        fill2, outline, block, key = _from_hls(h, .45, max(s, .7)), BLACK, _from_hls(h + .5, .3, .7), WHITE
    else:
        raise ValueError(scheme)
    if neutral and accent is not None:
        if scheme == "ink":
            block, key = _from_hls(accent, .5, .85), _from_hls(accent, .3, .8)
        else:
            block, key = _from_hls(accent, .3, .8), _from_hls(accent, .55, .85)
    return _ensure_contrast(fill, fill2, outline, block, key)


def _ensure_contrast(fill, fill2, outline, block, key):
    """Outline and fill must differ by >= MIN_CONTRAST Lab L: lighten the fill, else darken the outline."""
    for _ in range(40):
        lo = lab_lightness(outline)
        if min(abs(lab_lightness(fill) - lo), abs(lab_lightness(fill2) - lo)) >= MIN_CONTRAST:
            break
        if lo < 50:
            fill, fill2 = _mix(fill, WHITE, .08), _mix(fill2, WHITE, .08)
        else:
            outline = _mix(outline, BLACK, .15)
    return fill, fill2, outline, block, key


# ------------------------------------------------------------------ genome

def _canonical_edges(graph: dict):
    for e in graph.get("edges", []):
        yield [round(float(c), 1) for p in e["path_xy"] for c in p]


def input_digest(graphs: list[dict]) -> bytes:
    """SHA-256 over a canonical rounded serialization of the input graphs' edge paths, in order."""
    h = hashlib.sha256()
    for g in graphs:
        h.update(b"G")
        for coords in _canonical_edges(g):
            h.update(b"E" + ",".join(f"{c:.1f}" for c in coords).encode())
    return h.digest()


def piece_genome(graph: dict, input_digest: bytes, base_rgb, stroke_width) -> dict:
    """Main choices follow the data; the hash breaks ties and places details."""
    hb = hashlib.sha256(bytes(input_digest)).digest()
    edges = len(graph.get("edges", []))
    archetype = "throwup" if (edges <= 26 or stroke_width >= 15) else "handstyle"
    if hb[0] % 4 == 0:
        archetype = "handstyle" if archetype == "throwup" else "throwup"
    if is_neutral(base_rgb):
        scheme = ["chrome", "white", "ink"][hb[1] % 3]
    else:
        h = _hls(base_rgb)[0]
        scheme = ["solid", "tint", "pop", "chrome"][(int(h * 4) + hb[1]) % 4]
    return {
        "archetype": archetype,
        "scheme": scheme,
        "depth": ["drop", "block", "block"][hb[2] % 3],
        "direction": [(1, 1), (-1, 1), (1, 0.6), (-1, 0.6)][hb[3] % 4],
        "fill": ["flat", "split", "fade", "bubbles", "stripes"][hb[4] % 5],
        "keyline": hb[5] % 3 != 0,
        # Neutral pieces get an accent colour three times in four; chromatic ink ignores it.
        "accent": ACCENT_HUES[hb[6] % len(ACCENT_HUES)] if hb[7] % 4 else None,
        "seed": int.from_bytes(hb[8:16], "little"),
    }


# ------------------------------------------------------------------ geometry

def _frame(graph, pad_fn, size, margin, centre_shift):
    """Scale/centre so the whole piece (letters + outline + 3D + keyline) fits inside the margin.

    `pad_fn(k)` gives the total extra extent (px, both sides summed) added to span*k at scale k.
    """
    pts = np.concatenate([np.asarray(e["path_xy"], np.float32).reshape(-1, 2) for e in graph["edges"]])
    lo, hi = pts.min(0), pts.max(0)
    span = np.maximum(hi - lo, 1)
    usable = size * (1 - 2 * margin)
    k_hi = 2.2
    if span.max() * k_hi + pad_fn(k_hi) <= usable:
        k = k_hi
    else:
        k_lo, k_hi_ = 0.01, k_hi
        for _ in range(30):  # bisection: extent is monotonic in k
            k = (k_lo + k_hi_) / 2
            if span.max() * k + pad_fn(k) <= usable:
                k_lo = k
            else:
                k_hi_ = k
        k = k_lo
    centre = (lo + hi) / 2
    offset = np.float32(size / 2) - np.asarray(centre_shift(k), np.float32)
    return (lambda p: (np.asarray(p, np.float32) - centre) * k + offset), k


def _edges_dense(graph, tf, step=1.5):
    deg = {n["id"]: n.get("degree", 0) for n in graph["nodes"]}
    out = []
    for e in graph["edges"]:
        p = tf(e["path_xy"])
        length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0
        if length < 1:
            continue
        p = _resample_curve_to_points(p, max(4, int(length / step)))
        out.append((p, deg.get(e["u"], 2) == 1, deg.get(e["v"], 2) == 1, length))
    return out


def _taper(n, length, free_a, free_b, width, lo, reach):
    s = np.linspace(0, length, n)
    f = np.ones(n)
    r = reach * width
    if free_a:
        f = np.minimum(f, lo + (1 - lo) * np.clip(s / r, 0, 1) ** 0.6)
    if free_b:
        f = np.minimum(f, lo + (1 - lo) * np.clip((length - s) / r, 0, 1) ** 0.6)
    return f


def _sweep_round(canvas, p, widths):
    q = p * SS
    r = widths * SS / 2
    for i in range(len(q) - 1):
        a, b = q[i], q[i + 1]
        d = b - a
        n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-6)
        poly = np.array([a + n * r[i], b + n * r[i + 1], b - n * r[i + 1], a - n * r[i]])
        cv2.fillConvexPoly(canvas, np.rint(poly).astype(np.int32), 255)
        cv2.circle(canvas, tuple(np.rint(a).astype(int)), int(round(r[i])), 255, -1)
    cv2.circle(canvas, tuple(np.rint(q[-1]).astype(int)), int(round(r[-1])), 255, -1)


def _sweep_chisel(canvas, p, widths, angle_deg=38, thin=0.35):
    q = p * SS
    t = np.deg2rad(angle_deg)
    nib = np.array([np.cos(t), -np.sin(t)])
    for i in range(len(q) - 1):
        a, b = q[i], q[i + 1]
        ha, hb = nib * widths[i] * SS / 2, nib * widths[i + 1] * SS / 2
        cv2.fillConvexPoly(canvas, np.rint(np.array([a + ha, b + hb, b - hb, a - ha])).astype(np.int32), 255)
        d = b - a
        n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-6)
        th = thin * widths[i] * SS / 2
        cv2.fillConvexPoly(canvas, np.rint(np.array([a + n * th, b + n * th, b - n * th, a - n * th])).astype(np.int32), 255)


def _down(c, size):
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def _disk(r):
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)


def _shift(a, dx, dy, size):
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(a, m, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)


# Piece extent beyond the letter strokes, in units of the letter width `wd`.
_THROWUP = dict(wscale=2.1, ow=.16, depth=.55, taper=(.55, 1.2), wbase=3.4)
_HAND = dict(wscale=1.55, ow=.2, depth=.45, taper=(.3, 1.6), wbase=2.2)


def _letter_mask(graph, width, gen, size):
    cfg = _THROWUP if gen["archetype"] == "throwup" else _HAND
    dx, dy = gen["direction"]
    depth_f = cfg["depth"]
    key_f = (cfg["ow"] * 2.2 + 0.02) if gen["keyline"] else 0.0
    # extent beyond the stroke centreline spans: wd (stroke) + 2*outline + 2*key + 3D depth along the axis
    extra = 1 + 2 * cfg["ow"] * 1.45 + 2 * key_f + depth_f * max(abs(dx), abs(dy)) * 1.0
    wd_of = lambda k: width * k ** .75 * cfg["wscale"]
    pad = lambda k: wd_of(k) * extra + 4
    shift_c = lambda k: (dx * wd_of(k) * depth_f / 2, dy * wd_of(k) * depth_f / 2)
    tf, k = _frame(graph, pad, size, .035, shift_c)
    wd = wd_of(k)
    c = np.zeros((size * SS, size * SS), np.uint8)
    lo, reach = cfg["taper"]
    for p, fa, fb, length in _edges_dense(graph, tf):
        f = _taper(len(p), length, fa, fb, wd, lo, reach)
        if gen["archetype"] == "throwup":
            _sweep_round(c, p, wd * (0.82 + 0.18 * f))
        else:
            _sweep_chisel(c, p, wd * f)
    return _down(c, size), wd, cfg


def _fill_layer(face, gen, c1, c2, wd, size, rng):
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    rows = np.nonzero(face.max(1) > .5)[0]
    top, bot = (rows.min(), rows.max()) if len(rows) else (0, size)
    t = np.clip((ys - top) / max(1, bot - top), 0, 1)
    kind = gen["fill"]
    light = lab_lightness(c1) > 70
    deco = deco_c = None
    m = np.zeros((size, size), np.float32)
    if kind == "split":
        cut = .52 + .08 * np.sin(xs / size * np.pi * rng.uniform(2, 4) + rng.uniform(0, 6))
        m = np.clip((t - cut) * 40, 0, 1)
    elif kind == "fade":
        m = np.clip((t - .25) / .6, 0, 1) ** 1.3
    elif kind == "stripes":
        m = (np.sin((xs + ys * .6) / max(4, wd * .55)) > .55).astype(np.float32)
        m = cv2.GaussianBlur(m, (0, 0), .7) * (.4 if light else .8)
    elif kind == "bubbles":  # a few large light rings/discs sitting in the letters
        deco = np.zeros((size, size), np.float32)
        inner = cv2.erode(face, _disk(wd * .3)) > .5
        pys, pxs = np.nonzero(inner & (t > .3))
        count = int(rng.integers(6, 15))
        if len(pys):
            for j in rng.choice(len(pys), min(len(pys), count), replace=False):
                r = max(2, int(rng.uniform(.14, .28) * wd))
                centre = (int(pxs[j]), int(pys[j]))
                if rng.random() < .5:
                    cv2.circle(deco, centre, r, .55, -1, cv2.LINE_AA)
                else:
                    cv2.circle(deco, centre, r, .9, max(1, int(r * .3)), cv2.LINE_AA)
        deco_c = _mix(c1, BLACK, .3) if light else WHITE
    img = np.asarray(c1, np.float32) * (1 - m[..., None]) + np.asarray(c2, np.float32) * m[..., None]
    return img, deco, deco_c


def _shines(face, wd, size):
    """White glints near the top-left of the largest letter blobs."""
    m = np.zeros((size, size), np.float32)
    inner = (cv2.erode(face, _disk(wd * .22)) > .5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inner)
    order = sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])[:6]
    for i in order:
        ys, xs = np.nonzero(lab == i)
        j = int(np.argmin(xs + ys * 1.6))
        x, y = int(xs[j] + wd * .12), int(ys[j] + wd * .12)
        L = max(3, int(wd * .32))
        cv2.ellipse(m, (x + L // 2, y), (L // 2, max(1, int(wd * .07))), -20, 0, 360, 1, -1, cv2.LINE_AA)
        cv2.circle(m, (x + L + int(wd * .12), y - 1), max(1, int(wd * .06)), 1, -1, cv2.LINE_AA)
    return m * (face > .5)


def render_piece(graph: dict, genome: dict, base_rgb, stroke_width, size: int = 512) -> np.ndarray:
    """Return an HxWx3 uint8 RGB piece on an opaque white background."""
    rng = np.random.default_rng(genome["seed"])
    face, wd, cfg = _letter_mask(graph, stroke_width, genome, size)
    fill1, fill2, outline_c, block_c, key_c = piece_palette(base_rgb, genome["scheme"], genome.get("accent"))
    ow = wd * cfg["ow"]
    outline = cv2.dilate(face, _disk(ow))
    dx, dy = genome["direction"]
    depth = wd * cfg["depth"]
    steps = max(1, int(depth))
    if genome["depth"] == "block":
        block = np.zeros_like(outline)
        shade_map = np.zeros_like(outline)
        for k in range(steps, 0, -1):
            s = _shift(outline, dx * k, dy * k, size)
            block = np.maximum(block, s)
            shade_map = np.where(s > .5, k / steps, shade_map)
    else:
        block = _shift(outline, dx * depth, dy * depth, size)
        shade_map = block
    block_outline = cv2.dilate(block, _disk(max(1, ow * .45)))
    whole = np.maximum(outline, block_outline)
    key = cv2.dilate(whole, _disk(ow * 1.1)) if genome["keyline"] else None
    key_line = cv2.dilate(key, _disk(1.2)) if key is not None else None

    img = np.full((size, size, 3), 255, np.float32)

    def over(alpha, color):
        nonlocal img
        a = np.clip(alpha, 0, 1)[..., None]
        img = img * (1 - a) + np.asarray(color, np.float32) * a

    if key is not None:
        over(key_line, BLACK)
        over(key, key_c)
    over(block_outline, BLACK)
    over(block, np.clip(np.asarray(block_c, np.float32)[None, None, :] * (0.75 + 0.45 * shade_map[..., None]), 0, 255))
    over(outline, outline_c)
    fimg, deco, deco_c = _fill_layer(face, genome, fill1, fill2, wd, size, rng)
    over(face, fimg)
    if deco is not None:
        over(deco * face, deco_c)
    over(np.clip(face - _shift(face, 0, -wd * .18, size), 0, 1) * .35, BLACK)
    over(_shines(face, wd, size), WHITE)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)
