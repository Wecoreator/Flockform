"""Graffiti render of the final graph, with the style chosen by stroke thickness.

Thin strokes give a single-ink *tag* (chisel marker or spray line), medium ones an outlined
*handstyle* and thick ones a *throw-up* (bubble). Every colour drawn is an ink colour observed in
the selected tags or a same-hue shade of one; white is used only for shines, the canvas and the
keyline band. A hash of the input graphs decides cosmetics only (never colour).

Pure numpy/OpenCV/stdlib so it runs natively and inside Pyodide. No global randomness is used.
"""
import hashlib

import cv2
import numpy as np

from .graph_render import _resample_curve_to_points

SS = 3  # supersampling factor for the letter shapes
WHITE = (250, 250, 247)
MIN_CONTRAST = 30.  # Lab L difference between outline and fill
MIN_SECOND_SHARE = 0.12
STYLES = ("tag", "handstyle", "throwup")


# ------------------------------------------------------------------ colour

def _lab(rgb) -> np.ndarray:
    """Real-scale Lab (L 0..100) of an 8-bit RGB triple."""
    return cv2.cvtColor(np.float32([[[c / 255 for c in rgb]]]), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float64)


def lab_lightness(rgb) -> float:
    return float(_lab(rgb)[0])


def lab_hue(rgb) -> float:
    a, b = _lab(rgb)[1:]
    return float(np.arctan2(b, a))


def lab_chroma(rgb) -> float:
    return float(np.hypot(*_lab(rgb)[1:]))


def delta_e(p, q) -> float:
    return float(np.linalg.norm(_lab(p) - _lab(q)))


def _from_lab(L, a, b) -> tuple[int, int, int]:
    """Lab to sRGB; chroma is reduced (hue kept) until the colour is inside the gamut."""
    L = float(np.clip(L, 0, 100))
    for k in np.linspace(1, 0, 21):
        rgb = cv2.cvtColor(np.float32([[[L, a * k, b * k]]]), cv2.COLOR_LAB2RGB)[0, 0]
        if rgb.min() >= -0.002 and rgb.max() <= 1.002:
            break
    return tuple(int(v) for v in np.rint(np.clip(rgb, 0, 1) * 255))


def shade_to(rgb, L_new: float) -> tuple[int, int, int]:
    """Same hue at another lightness; chroma follows the lightness ratio (clamped)."""
    L, a, b = _lab(rgb)
    k = float(np.clip(L_new / L, .35, 1.)) if L > 1 else 1.
    return _from_lab(L_new, a * k, b * k)


def tonal_shade(rgb) -> tuple[int, int, int]:
    """A same-hue shade that contrasts strongly: much darker for light ink, much lighter for dark ink."""
    L = lab_lightness(rgb)
    return shade_to(rgb, L * .3 if L >= 55 else L + (100 - L) * .7)


def piece_roles(palette) -> dict:
    """Colour roles from the observed ink palette [(rgb, share), ...] sorted by share."""
    main = tuple(int(c) for c in palette[0][0])
    second = None
    for rgb, share in palette[1:]:
        if share >= MIN_SECOND_SHARE and (abs(lab_lightness(rgb) - lab_lightness(main)) >= 30
                                          or delta_e(rgb, main) >= 35):
            second = tuple(int(c) for c in rgb)
            break
    if second is None:
        second = tonal_shade(main)
    fill2 = shade_to(main, lab_lightness(main) * .7 if lab_lightness(main) > 35 else lab_lightness(main) + (100 - lab_lightness(main)) * .3)
    block = shade_to(second, lab_lightness(second) * .65)
    dark = main if lab_lightness(main) < lab_lightness(second) else second
    edge = shade_to(dark, min(lab_lightness(dark) * .5, 12))
    fill, fill2, outline = _ensure_contrast(main, fill2, second)
    return {"main": fill, "fill2": fill2, "second": second, "outline": outline, "block": block, "edge": edge}


def _ensure_contrast(fill, fill2, outline):
    """Outline and fill must differ by >= MIN_CONTRAST Lab L. Only lightness moves, never hue."""
    lo = lab_lightness(outline)
    for sides in (0, 2):  # first keep the outline on its own side, then allow the other
        for second_fill in (fill2, fill):
            lf = [lab_lightness(fill), lab_lightness(second_fill)]
            if min(abs(v - lo) for v in lf) >= MIN_CONTRAST:
                return fill, second_fill, outline
            order = ("dark", "light") if lo <= np.mean(lf) else ("light", "dark")
            for side in order[: sides or 1]:
                target = min(lf) - MIN_CONTRAST if side == "dark" else max(lf) + MIN_CONTRAST
                if 3 <= target <= 97:
                    return fill, second_fill, shade_to(outline, min(lo, target) if side == "dark" else max(lo, target))
    return fill, fill, shade_to(outline, 97 if lo > lab_lightness(fill) else 3)


# ------------------------------------------------------------------ genome

def piece_style(measured_width, tag_max_width_px: float = 14, piece_min_width_px: float = 24) -> str:
    """Tag, handstyle or throwup from the location-weighted median stroke width (None means tag)."""
    if measured_width is None or measured_width < tag_max_width_px:
        return "tag"
    return "handstyle" if measured_width < piece_min_width_px else "throwup"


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


def piece_genome(input_digest: bytes, style: str) -> dict:
    """Cosmetic choices only; colours never depend on the hash."""
    if style not in STYLES:
        raise ValueError(style)
    hb = hashlib.sha256(bytes(input_digest)).digest()
    return {
        "style": style,
        "tool": ["marker", "spray"][hb[0] % 2],
        "drips": hb[1] % 5,
        "depth": "drop" if style == "handstyle" else ["drop", "block", "block"][hb[2] % 3],
        "direction": [(1, 1), (-1, 1), (1, 0.6), (-1, 0.6)][hb[3] % 4],
        "fill": ["flat", "split", "fade"][hb[4] % 3],
        "keyline": hb[5] % 3 != 0,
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
    cfg = _THROWUP if gen["style"] == "throwup" else _HAND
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
        if gen["style"] == "throwup":
            _sweep_round(c, p, wd * (0.82 + 0.18 * f))
        else:
            _sweep_chisel(c, p, wd * f)
    return _down(c, size), wd, cfg


def _fill_layer(face, gen, c1, c2, size, rng):
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    rows = np.nonzero(face.max(1) > .5)[0]
    top, bot = (rows.min(), rows.max()) if len(rows) else (0, size)
    t = np.clip((ys - top) / max(1, bot - top), 0, 1)
    kind = gen["fill"]
    m = np.zeros((size, size), np.float32)
    if kind == "split":
        cut = .52 + .08 * np.sin(xs / size * np.pi * rng.uniform(2, 4) + rng.uniform(0, 6))
        m = np.clip((t - cut) * 40, 0, 1)
    elif kind == "fade":
        m = np.clip((t - .25) / .6, 0, 1) ** 1.3
    return np.asarray(c1, np.float32) * (1 - m[..., None]) + np.asarray(c2, np.float32) * m[..., None]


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


def _drips(graph, tf, wd, rng, count, size):
    """Short drips hanging from the lowest points of strokes."""
    c = np.zeros((size * SS, size * SS), np.uint8)
    cands = []
    for e in graph["edges"]:
        p = tf(e["path_xy"])
        if len(p) >= 3:
            cands.append(p[int(np.argmax(p[:, 1]))])
    cands = sorted(cands, key=lambda q: -q[1])
    head = cands[: max(count * 2, 1)]
    order = rng.permutation(len(head))
    cands[: len(head)] = [head[i] for i in order]
    for q in cands[:count]:
        length = min(rng.uniform(1.5, 5.5) * wd, size * .975 - q[1])
        if length < wd:
            continue
        dw = wd * rng.uniform(0.28, 0.42)
        ys = np.linspace(0, length, 40)
        xs = np.sin(ys / length * np.pi * rng.uniform(.3, .8)) * rng.uniform(-1, 1) * 1.2
        prof = dw * (1 - 0.35 * (ys / length))
        prof[-6:] *= 1.0 + 0.6 * np.sin(np.linspace(0, np.pi, 6))  # bulb
        _sweep_round(c, np.stack([q[0] + xs, q[1] + ys], 1), prof)
    return _down(c, size)


def _compose(img, layers):
    for alpha, color in layers:
        a = np.clip(alpha, 0, 1)[..., None]
        img = img * (1 - a) + np.asarray(color, np.float32) * a
    return img


def _render_tag(graph, genome, roles, width, size):
    """Single-ink tag: chisel marker (crossings darker) or soft spray line, tapered ends, drips."""
    rng = np.random.default_rng(genome["seed"])
    marker = genome["tool"] == "marker"
    main = roles["main"]
    wd_of = lambda k: width * k ** .75 * (1.6 if marker else 1.4)
    tf, k = _frame(graph, lambda k: wd_of(k) * 1.3 + 4, size, .06, lambda k: (0, 0))
    wd = wd_of(k)
    total = np.zeros((size * SS, size * SS), np.uint8)
    strokes = []
    for p, fa, fb, length in _edges_dense(graph, tf):
        if marker:
            c = np.zeros_like(total)
            _sweep_chisel(c, p, wd * _taper(len(p), length, fa, fb, wd, .35, 1.6), thin=.22)
            total = np.maximum(total, c)
            strokes.append(_down(c, size))
        else:
            _sweep_round(total, p, wd * _taper(len(p), length, fa, fb, wd, .35, 2.6))
    a = _down(total, size)
    drip = _drips(graph, tf, wd * (.5 if marker else .8), rng, genome["drips"], size) if genome["drips"] else None
    img = np.full((size, size, 3), 255, np.float32)
    layers = []
    if marker:
        if drip is not None:
            a = np.maximum(a, drip)
        dark = shade_to(main, lab_lightness(main) * .62)
        overlap = np.clip(sum(strokes) - 1, 0, 1) if strokes else np.zeros_like(a)
        edge = np.clip(a - cv2.erode(a, np.ones((3, 3))), 0, 1) * .3
        body = np.clip(a * .96, 0, 1)
        layers = [(body, main), (overlap * .6, dark), (edge, dark)]
        solid = a
    else:
        soft = cv2.GaussianBlur(a, (0, 0), max(.8, wd * .07))
        halo = cv2.GaussianBlur(a, (0, 0), wd * .45)
        speck = (rng.random((size, size)) < halo * .22).astype(np.float32) * rng.uniform(.2, .6, (size, size))
        speck = cv2.GaussianBlur(speck, (0, 0), .5)
        body = np.clip(np.maximum(soft, drip) if drip is not None else soft, 0, 1)
        layers = [(halo * .22, main), (speck * (1 - body), main), (body, main)]
        solid = body
    if lab_lightness(main) > 80:  # keep a light tag visible on the white canvas
        ring = cv2.dilate((solid > .3).astype(np.float32), _disk(max(1, wd * .12)))
        layers.insert(0, (ring, roles["outline"]))
    return _compose(img, layers)


def render_piece(graph: dict, genome: dict, palette, stroke_width, size: int = 512) -> np.ndarray:
    """Return an HxWx3 uint8 RGB graffiti piece on an opaque white background.

    `palette` is the observed ink palette [(rgb, share), ...] sorted by share.
    """
    roles = piece_roles(palette)
    if genome["style"] == "tag":
        return np.clip(np.rint(_render_tag(graph, genome, roles, stroke_width, size)), 0, 255).astype(np.uint8)
    rng = np.random.default_rng(genome["seed"])
    face, wd, cfg = _letter_mask(graph, stroke_width, genome, size)
    fill1, fill2, outline_c, block_c, edge_c = (roles[k] for k in ("main", "fill2", "outline", "block", "edge"))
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
    layers = []
    if key is not None:
        layers += [(key_line, edge_c), (key, WHITE)]
    layers += [(block_outline, edge_c)]
    img = np.full((size, size, 3), 255, np.float32)
    img = _compose(img, layers)
    a = np.clip(block, 0, 1)[..., None]
    img = img * (1 - a) + np.clip(np.asarray(block_c, np.float32)[None, None, :] * (0.75 + 0.45 * shade_map[..., None]), 0, 255) * a
    img = _compose(img, [(outline, outline_c)])
    fa = np.clip(face, 0, 1)[..., None]
    img = img * (1 - fa) + _fill_layer(face, genome, fill1, fill2, size, rng) * fa
    img = _compose(img, [(np.clip(face - _shift(face, 0, -wd * .18, size), 0, 1) * .35, edge_c),
                         (_shines(face, wd, size), WHITE)])
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)
