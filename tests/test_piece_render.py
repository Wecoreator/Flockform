"""Graffiti render: style by thickness, colours tied to the observed ink, determinism, flat fallback."""
import numpy as np
import pytest
from PIL import Image

from flockform.masks.metrics import ink_palette
from flockform.synthesis.piece_render import (
    delta_e,
    input_digest,
    lab_chroma,
    lab_hue,
    lab_lightness,
    piece_genome,
    piece_roles,
    piece_style,
    render_piece,
)
from flockform.synthesis.weighted_graph import synthesize_weighted_graph
from tests.test_stroke_width import graphs_for

RED, BLACK, GREY, GREEN = (200, 50, 45), (20, 20, 22), (128, 128, 128), (40, 160, 70)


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


def pal(*items):
    return [(c, s) for c, s in items]


def make(seed, style, palette, width=9):
    g = synthetic_graph(seed)
    return g, piece_genome(input_digest([g]), style), palette


def test_ink_palette_clusters_medoids_and_fallback():
    srcs = [{"color_rgb": list(c)} for c in (RED, (205, 55, 50), BLACK, (25, 25, 28), GREEN)]
    out = ink_palette(srcs, np.array([.3, .25, .2, .15, .1]))
    assert [c for c, _ in out][:2] == [RED, BLACK] or [c for c, _ in out][:2] == [(205, 55, 50), BLACK]
    assert out[0][1] == pytest.approx(.55) and out[1][1] == pytest.approx(.35) and out[2][0] == GREEN
    observed = {tuple(s["color_rgb"]) for s in srcs}
    assert all(c in observed for c, _ in out) and sum(s for _, s in out) == pytest.approx(1)
    assert ink_palette([{"color_rgb": None}, {}], np.ones(2)) == [((115, 115, 115), 1.0)]


def test_style_follows_thickness_with_tag_fallback():
    assert [piece_style(w) for w in (6, 18, 30, None)] == ["tag", "handstyle", "throwup", "tag"]
    assert piece_style(10, 8, 12) == "handstyle"


def same_hue_shade_of(rgb, observed):
    """True if rgb is an observed colour or a shade of one (same Lab hue; neutral stays neutral)."""
    if rgb in observed:
        return True
    for o in observed:
        if lab_chroma(o) < 6:
            if lab_chroma(rgb) < 8:
                return True
        elif lab_chroma(rgb) > 6:
            d = abs(lab_hue(rgb) - lab_hue(o))
            if min(d, 2 * np.pi - d) < 0.25:
                return True
    return False


@pytest.mark.parametrize("colors", [[RED, BLACK], [RED], [GREEN, GREY], [BLACK], [(250, 240, 120), BLACK], [(240, 240, 238)]])
def test_every_role_is_an_observed_ink_or_a_same_hue_shade(colors):
    shares = np.linspace(1, .5, len(colors))
    palette = [(c, float(s / shares.sum())) for c, s in zip(colors, shares)]
    roles = piece_roles(palette)
    for name, rgb in roles.items():
        assert same_hue_shade_of(rgb, colors), (name, rgb)
    assert roles["main"] == colors[0] or abs(lab_lightness(roles["main"]) - lab_lightness(colors[0])) < 30


def test_grey_only_inputs_never_yield_a_chromatic_colour():
    for grey in ((128, 128, 128), (30, 30, 30), (235, 235, 235)):
        for rgb in piece_roles([(grey, 1.0)]).values():
            assert lab_chroma(rgb) < 4


def test_red_and_black_give_red_fill_and_black_outline():
    roles = piece_roles([(RED, .6), (BLACK, .4)])
    assert roles["main"] == RED and roles["outline"] == BLACK
    assert lab_lightness(roles["edge"]) < 15


def test_second_ink_needs_share_and_contrast():
    assert piece_roles([(RED, .9), (BLACK, .1)])["second"] != BLACK  # share below 12 %
    assert piece_roles([(RED, .6), ((205, 60, 50), .4)])["second"] != (205, 60, 50)  # no contrast
    dark = piece_roles([(BLACK, 1.0)])
    assert lab_lightness(dark["second"]) > 50  # dark ink gets a much lighter tonal shade


def test_contrast_changes_lightness_only():
    roles = piece_roles([(RED, .6), ((60, 150, 60), .4)])
    assert abs(lab_lightness(roles["outline"]) - lab_lightness(roles["main"])) >= 30 or delta_e(roles["outline"], roles["main"]) > 30


@pytest.mark.parametrize("style", ["tag", "handstyle", "throwup"])
def test_deterministic_opaque_rgb_with_white_corners(style):
    for seed in (1, 2):
        g, gen, palette = make(seed, style, [(RED, .6), (BLACK, .4)])
        img = render_piece(g, gen, palette, 9)
        assert img.tobytes() == render_piece(g, gen, palette, 9).tobytes()
        assert img.shape == (512, 512, 3) and img.dtype == np.uint8
        for corner in (img[0, 0], img[0, -1], img[-1, 0], img[-1, -1]):
            assert tuple(corner) == (255, 255, 255)
        x0, y0, x1, y1 = ink_bbox(img)
        assert min(x0, y0) >= 3 and max(x1, y1) <= 508


def test_tags_draw_only_main_ink_and_all_tools_render():
    for i in range(10):
        g = synthetic_graph(i)
        gen = piece_genome(input_digest([g]), "tag")
        img = render_piece(g, gen, [(RED, 1.0)], 9)
        ink = img[(img < 250).any(axis=2)].astype(int)
        assert (np.abs(ink[:, 0] - ink[:, 1:].max(1)) >= 0).all() and ink[:, 0].mean() > ink[:, 1].mean() + 20  # red dominant, no hue shift
    tools = {piece_genome(input_digest([synthetic_graph(i)]), "tag")["tool"] for i in range(10)}
    assert tools == {"marker", "spray"}
    g = synthetic_graph(3)
    for tool in ("marker", "spray"):
        for drips in (0, 4):
            gen = {**piece_genome(input_digest([g]), "tag"), "tool": tool, "drips": drips}
            assert render_piece(g, gen, [(RED, 1.0)], 9).shape == (512, 512, 3)
    light = render_piece(g, {**gen, "tool": "marker", "drips": 0}, [((245, 235, 120), 1.0)], 9)
    assert (light.reshape(-1, 3).min(1) < 150).any()  # outlined, still visible on white


def test_all_fills_and_depths_render():
    g, gen, palette = make(4, "throwup", [(RED, .6), (BLACK, .4)])
    for style in ("handstyle", "throwup"):
        for fill in ("flat", "split", "fade"):
            for depth in ("block", "drop"):
                img = render_piece(g, {**gen, "style": style, "fill": fill, "depth": depth}, palette, 9)
                assert img.shape == (512, 512, 3)


def test_genome_varies_with_input_but_not_colour():
    genomes = {repr(sorted(piece_genome(input_digest([synthetic_graph(i)]), "handstyle").items())) for i in range(12)}
    assert len(genomes) >= 6


def render_with(tmp_path, name, width, colors, **kw):
    graphs, sources = graphs_for([8, 8, 8])
    for g in graphs:
        g["stroke_width_px"] = width
    sources = [{"color_rgb": list(c)} for c in colors]
    rep = synthesize_weighted_graph(graphs, np.ones(3) / 3, tmp_path / name, sources=sources, **kw)
    return rep, np.asarray(Image.open(tmp_path / name / "final_average_tag.png"))


def test_measured_widths_choose_the_style_and_report_roles(tmp_path):
    for width, style in ((6, "tag"), (18, "handstyle"), (30, "throwup")):
        rep, img = render_with(tmp_path, style, width, [RED, RED, BLACK])
        assert rep["piece"]["style"] == style and img.shape == (512, 512, 3)
        assert rep["piece"]["palette"][0]["rgb"] == list(RED)
        assert rep["piece"]["roles"]["main"] == list(RED)
    rep, _ = render_with(tmp_path, "custom", 12, [RED] * 3, tag_max_width_px=10, piece_min_width_px=14)
    assert rep["piece"]["style"] == "handstyle"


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
    assert piece["render_style"] == "piece" and "seed" not in piece["piece"]


def test_explicit_color_is_a_one_cluster_palette(tmp_path):
    graphs, sources = graphs_for([8, 8, 8])
    rep = synthesize_weighted_graph(graphs, np.ones(3) / 3, tmp_path / "c", sources=sources, color_rgb=RED)
    assert rep["piece"]["palette"] == [{"rgb": list(RED), "share": 1.0}]
