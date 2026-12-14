"""Graffiti piece render: determinism, genome variety, framing, contrast and the flat fallback."""
import numpy as np
from PIL import Image

from flockform.synthesis.piece_render import (
    NEUTRAL,
    input_digest,
    is_neutral,
    lab_lightness,
    piece_genome,
    piece_palette,
    render_piece,
    vivid,
)
from flockform.synthesis.weighted_graph import synthesize_weighted_graph
from tests.test_stroke_width import graphs_for


def synthetic_graph(seed: int, strokes: int = 5) -> dict:
    rng = np.random.default_rng(seed)
    nodes, edges = [], []
    for i in range(strokes):
        x0 = 60 + i * (390 / strokes) + rng.uniform(-10, 10)
        pts = [[x0 + rng.uniform(-20, 20), 90 + j * 80 + rng.uniform(-20, 20)] for j in range(5)]
        nodes += [{"id": 2 * i, "degree": 1}, {"id": 2 * i + 1, "degree": 1}]
        edges.append({"u": 2 * i, "v": 2 * i + 1, "path_xy": pts})
    return {"nodes": nodes, "edges": edges}


def ink_bbox(img):
    ys, xs = np.nonzero((img < 250).any(axis=2))
    return xs.min(), ys.min(), xs.max(), ys.max()


def make(seed, base=(200, 60, 50), width=9, strokes=5):
    g = synthetic_graph(seed, strokes)
    gen = piece_genome(g, input_digest([g]), vivid(base), width)
    return g, gen, vivid(base)


def test_same_input_is_byte_identical():
    g, gen, base = make(1)
    assert render_piece(g, gen, base, 9).tobytes() == render_piece(g, gen, base, 9).tobytes()
    assert input_digest([g]) == input_digest([synthetic_graph(1)])


def test_genome_varies_with_input():
    genomes = set()
    for i in range(12):
        base = [(200, 60, 50), (40, 160, 70), (60, 80, 200), (128, 128, 128)][i % 4]
        g, gen, _ = make(i, base, width=6 + 2 * i, strokes=3 + i)
        genomes.add(repr(sorted(gen.items())))
    assert len(genomes) >= 6


def test_output_is_opaque_rgb_with_white_corners_and_margin():
    for seed, w in ((1, 6), (2, 20), (3, 12)):
        g, gen, base = make(seed, width=w)
        img = render_piece(g, gen, base, w)
        assert img.shape == (512, 512, 3) and img.dtype == np.uint8
        for corner in (img[0, 0], img[0, -1], img[-1, 0], img[-1, -1]):
            assert tuple(corner) == (255, 255, 255)
        x0, y0, x1, y1 = ink_bbox(img)
        assert min(x0, y0) >= 3 and max(x1, y1) <= 508


def test_neutral_base_never_black_on_black():
    assert vivid((120, 121, 119)) == NEUTRAL and is_neutral(NEUTRAL)
    schemes = set()
    for i in range(12):
        g = synthetic_graph(i)
        schemes.add(piece_genome(g, input_digest([g]), NEUTRAL, 9)["scheme"])
    assert schemes <= {"chrome", "white", "ink"}
    for scheme in ("chrome", "white", "ink"):
        fill, fill2, outline, _, _ = piece_palette(NEUTRAL, scheme)
        assert abs(lab_lightness(fill) - lab_lightness(outline)) >= 30
        assert abs(lab_lightness(fill2) - lab_lightness(outline)) >= 30


def test_every_scheme_keeps_outline_contrast():
    for base in ((200, 60, 50), (240, 220, 40), (30, 40, 200), NEUTRAL):
        for scheme in ("chrome", "tint", "solid", "pop", "white", "ink"):
            fill, fill2, outline, _, _ = piece_palette(vivid(base), scheme)
            lo = lab_lightness(outline)
            assert abs(lab_lightness(fill) - lo) >= 30 and abs(lab_lightness(fill2) - lo) >= 30


def test_all_fills_render(tmp_path):
    g, gen, base = make(4)
    for fill in ("flat", "split", "fade", "bubbles", "stripes"):
        for depth in ("block", "drop"):
            img = render_piece(g, {**gen, "fill": fill, "depth": depth}, base, 9)
            assert img.shape == (512, 512, 3)


def test_flat_style_reproduces_old_output_and_piece_is_opaque_rgb(tmp_path):
    graphs, sources = graphs_for([8, 8, 8])
    w = np.ones(3) / 3
    flat = synthesize_weighted_graph(graphs, w, tmp_path / "flat", sources=sources, render_style="flat", debug=True)
    out = np.asarray(Image.open(tmp_path / "flat" / "final_average_tag.png"))
    assert out.shape == (512, 512, 4) and flat["piece"] is None and flat["render_style"] == "flat"
    alpha = np.asarray(Image.open(tmp_path / "flat" / "07_fused.png"))
    assert np.array_equal(out[:, :, 3], alpha if alpha.ndim == 2 else alpha[:, :, 0])
    piece = synthesize_weighted_graph(graphs, w, tmp_path / "piece", sources=sources, debug=False)
    img = Image.open(tmp_path / "piece" / "final_average_tag.png")
    assert img.mode == "RGB" and img.size == (512, 512)
    assert piece["render_style"] == "piece" and "seed" not in piece["piece"] and "base_rgb" in piece["piece"]


def test_neutral_pieces_get_varied_accents():
    accents, blocks = set(), set()
    for i in range(16):
        g = synthetic_graph(i)
        gen = piece_genome(g, input_digest([g]), NEUTRAL, 9)
        accents.add(gen["accent"])
        blocks.add(piece_palette(NEUTRAL, gen["scheme"], gen["accent"])[3])
    assert len(accents) >= 4 and len(blocks) >= 4
    # Chromatic ink ignores the accent.
    red = vivid((200, 60, 50))
    assert piece_palette(red, "solid", 0.6) == piece_palette(red, "solid")
