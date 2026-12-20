"""Tests for the slitcam port.

Three layers:

1. Golden tests -- expected pixels come from tests/java/SlitRef.java, a transcription of the
   original sketch's movieEvent() run on a real JVM (tests/make_golden.py regenerates the fixtures).
   Exact equality (every byte) is required.
2. Hand-computed tests -- tiny frames with expectations worked out by hand from the sketch's
   source, independent of both the port and the Java harness.
3. End-to-end tests -- synthetic movie -> ffmpeg reader -> CLI -> TIFF.
"""
from __future__ import annotations

import contextlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import slitcam
from slitcam import F32, SlitParams, build_slit_image

GOLDEN_PATH = Path(__file__).parent / "golden" / "golden.npz"
golden = np.load(GOLDEN_PATH, allow_pickle=False)
CASES = json.loads(str(golden["cases_meta"]))


# ============================================================================================
# 1. Golden tests (reference = the original logic executed by Java)
# ============================================================================================
@pytest.mark.parametrize("i", range(len(CASES)), ids=[f"{i}:{c['name']}" for i, c in enumerate(CASES)])
def test_golden_case(i):
    meta = CASES[i]
    frames = golden[f"case{i}_frames"]
    params = SlitParams(**meta["params"])

    if meta["status"] == "throws":          # the sketch dies with ArrayIndexOutOfBounds
        with pytest.raises(IndexError):
            build_slit_image(iter(frames), params)
        return
    if meta["status"] == "empty":           # the sketch produces no columns
        with pytest.raises(ValueError):
            build_slit_image(iter(frames), params)
        return

    expected = golden[f"case{i}_out"]       # (ncols, slit_pixels, 3), as the JVM wrote it
    got = build_slit_image(iter(frames), params)   # (slit_pixels, ncols, 3)
    assert got.dtype == np.uint8
    assert got.shape == (expected.shape[1], expected.shape[0], 3)
    np.testing.assert_array_equal(got, expected.transpose(1, 0, 2))


def test_golden_set_covers_what_we_claim():
    """Guard against the fixtures silently shrinking or losing a mode."""
    ok = [c for c in CASES if c["status"] == "ok"]
    P = [c["params"] for c in ok]
    assert len(ok) > 300
    assert any(p["difference"] for p in P)
    assert any(p["average"] > 1 for p in P)
    assert any(p["scan_r"] and not p["scan_rate_one"] for p in P)
    assert any(p["scan_l"] and not p["scan_rate_one"] for p in P)
    assert any(p["scan_r"] and p["scan_rate_one"] for p in P)
    assert any(p["scan_l"] and p["scan_rate_one"] for p in P)
    assert any(p["startpoint"] > 0 for p in P)
    assert any(not p["horizontal_slit"] for p in P)
    assert sum(c["status"] == "throws" for c in CASES) >= 5


def test_lerp_color_exhaustive_vs_java():
    """All 256x256 start/end values for every blend amount, including edge amounts and amounts
    outside 0..1 (clamped)."""
    amts, expected = golden["lerp_amts"], golden["lerp_out"]
    v = np.arange(256, dtype=np.uint8)
    c1 = np.repeat(v[:, None], 256, axis=1)          # [v1, v2] -> v1
    c2 = np.repeat(v[None, :], 256, axis=0)          # [v1, v2] -> v2
    for amt, exp in zip(amts, expected):
        got = slitcam.lerp_color_rgb(c1, c2, amt)
        np.testing.assert_array_equal(got, exp, err_msg=f"amt={amt!r}")


def test_fixed_offset_vs_java():
    widths, fs, expected = golden["offset_widths"], golden["offset_fs"], golden["offset_out"]
    for f, row in zip(fs, expected):
        got = np.array([slitcam.fixed_offset(int(w), float(f)) for w in widths])
        np.testing.assert_array_equal(got, row, err_msg=f"fixedslit={f!r}")


@pytest.mark.parametrize("i", range(len(golden["interp_cfg"])))
def test_interpolated_positions_vs_java(i):
    """k, kc and the float32 fractionAcross bit pattern for every frame of the sweep.  Large
    scanWidth * scanFrames products exceed 2**24, where float32 rounding really bites."""
    sw, sf, scan_r = (int(x) for x in golden["interp_cfg"][i])
    expected = golden[f"interp_out_{i}"]
    got = np.empty_like(expected)
    for frame in range(sf):
        k, kc, fa = slitcam.interp_position(sw, sf, frame, bool(scan_r))
        got[frame] = (k, kc, np.array(fa, dtype=np.float32).view(np.int32))
    np.testing.assert_array_equal(got, expected)


def test_edge_sweeps_exercise_both_outcomes():
    """First frame of a scanL sweep at real video sizes: float32 rounding puts fractionAcross just
    above scanWidth-1 (ceil clamp fires) or just below (near-1.0 blend of the last two rows).  The
    golden cases for these (see make_golden.EDGE_SWEEPS) are only meaningful if both really occur."""
    over = under = 0
    for sw, sf in ((720, 23337), (1080, 15549), (1920, 8745), (3840, 4373)):
        k, kc, fa = slitcam.interp_position(sw, sf, 0, False)
        assert fa > F32(sw - 1) and (k, kc) == (sw - 1, sw - 1)
        over += 1
    for sw, sf in ((720, 23335), (1080, 15551), (1920, 8743), (3840, 4371)):
        k, kc, fa = slitcam.interp_position(sw, sf, 0, False)
        assert fa < F32(sw - 1) and (k, kc) == (sw - 2, sw - 1)
        under += 1
    assert over == under == 4
    # ...and in the full pipeline the clamped case reads the last row instead of raising
    fr = np.random.default_rng(0).integers(0, 256, (3, 1080, 2, 3), dtype=np.uint8)
    out = build_slit_image(iter(fr), SlitParams(scan_l=True, scan_frames=15549))
    np.testing.assert_array_equal(out[:, 0], fr[0, 1079])


# ============================================================================================
# 2. Hand-computed tests (expectations derived by reading the sketch, not by running anything)
# ============================================================================================
def grad_frames(n, h, w):
    """Frame f, pixel (y, x) = (10*y + x, f, 100 + y): every row/column/frame is distinguishable."""
    fr = np.zeros((n, h, w, 3), np.uint8)
    for f in range(n):
        for y in range(h):
            for x in range(w):
                fr[f, y, x] = (10 * y + x, f, 100 + y)
    return fr


def test_float32_truncation_of_fixed_slit():
    # The sketch computes int(scanWidth * fixedslit) with fixedslit a float32.  Values taken from
    # the Java-generated table (test_fixed_offset_vs_java): plain float64 maths gets these wrong.
    assert slitcam.fixed_offset(20, 0.35) == 7        # float32 product rounds up to exactly 7.0f
    assert int(20 * float(F32(0.35))) == 6            # float32 *value* but double arithmetic
    assert slitcam.fixed_offset(180, 0.35) == 63
    assert int(180 * 0.35) == 62                      # plain decimal in double arithmetic
    fr = grad_frames(2, 20, 3)
    out = build_slit_image(iter(fr), SlitParams(fixedslit=0.35))
    assert (out[:, 0, 2] == 100 + 7).all()            # row 7 was used


def test_offset_table_really_discriminates_float32_from_float64():
    widths, fs, expected = golden["offset_widths"], golden["offset_fs"], golden["offset_out"]
    naive = np.array([[int(int(w) * float(f)) for w in widths] for f in fs])
    assert (naive != expected).sum() > 500            # so the exact match above is a meaningful check


def test_fixed_horizontal_takes_a_row_per_frame():
    fr = grad_frames(4, 6, 5)                    # slit = int(6 * 0.5f) = row 3
    out = build_slit_image(iter(fr), SlitParams(fixedslit=0.5))
    assert out.shape == (5, 4, 3)                # slit_pixels (width) x frames
    for f in range(4):
        for x in range(5):
            assert tuple(out[x, f]) == (30 + x, f, 103)


def test_fixed_vertical_takes_a_column_per_frame():
    fr = grad_frames(4, 6, 8)                    # slit = int(8 * 0.25f) = column 2
    out = build_slit_image(iter(fr), SlitParams(horizontal_slit=False, fixedslit=0.25))
    assert out.shape == (6, 4, 3)
    for f in range(4):
        for y in range(6):
            assert tuple(out[y, f]) == (10 * y + 2, f, 100 + y)


def test_scan_rate_one_moves_a_pixel_per_frame_and_stops_at_edge():
    fr = grad_frames(20, 5, 4)
    out = build_slit_image(iter(fr), SlitParams(scan_r=True, scan_rate_one=True))
    assert out.shape == (4, 5, 3)                # maxframes = height = 5, though 20 frames exist
    assert [int(out[0, f, 0]) for f in range(5)] == [0, 10, 20, 30, 40]     # rows 0..4, x = 0
    out = build_slit_image(iter(fr), SlitParams(scan_l=True, scan_rate_one=True))
    assert [int(out[0, f, 0]) for f in range(5)] == [40, 30, 20, 10, 0]     # rows 4..0


def test_interpolated_scan_blends_neighbouring_rows():
    # 5 rows, sweep over 8 frames: frame f -> position 4*f/8.  Frame 1 = 0.5 between rows 0 and 1.
    fr = np.zeros((8, 5, 1, 3), np.uint8)
    fr[:, :, 0, 0] = np.array([0, 100, 50, 7, 255])[None, :]
    out = build_slit_image(iter(fr), SlitParams(scan_r=True, scan_frames=8))
    assert out.shape == (1, 8, 3)
    # positions: 0, .5, 1, 1.5, 2, 2.5, 3, 3.5  ->  Math.round(a + (b-a)*frac)
    #   0->0 ; .5: 0..100 -> 50 ; 1 -> 100 ; 1.5: 100..50 -> 75 ; 2 -> 50 ; 2.5: 50..7 -> 28.5 -> 29 ;
    #   3 -> 7 ; 3.5: 7..255 -> 131
    assert out[0, :, 0].tolist() == [0, 50, 100, 75, 50, 29, 7, 131]


def test_scan_overrides_user_maxframes_and_crops_to_frames_available():
    fr = grad_frames(6, 9, 3)
    out = build_slit_image(iter(fr), SlitParams(maxframes=2, scan_r=True, scan_frames=100))
    assert out.shape[1] == 6                     # scan mode ignores maxframes=2; movie ends first


def test_maxframes_startpoint_and_empty():
    fr = grad_frames(10, 4, 3)
    out = build_slit_image(iter(fr), SlitParams(startpoint=3, maxframes=4, fixedslit=0.0))
    assert out.shape[1] == 4 and out[0, :, 1].tolist() == [3, 4, 5, 6]      # frames 3..6
    with pytest.raises(ValueError):
        build_slit_image(iter(fr), SlitParams(startpoint=10))


def test_difference_mode_first_column_raw_then_halved_deltas_truncated_toward_zero():
    fr = np.zeros((4, 1, 1, 3), np.uint8)
    fr[:, 0, 0, 0] = [10, 11, 10, 255]           # R
    fr[:, 0, 0, 1] = [0, 255, 0, 0]              # G
    fr[:, 0, 0, 2] = [50, 49, 45, 40]            # B
    out = build_slit_image(iter(fr), SlitParams(difference=True, fixedslit=0.0))
    assert tuple(out[0, 0]) == (10, 0, 50)                       # raw
    # R: +1/2 = 0 -> 127 ; G: +255/2 = 127 -> 254 ; B: -1/2 = 0 (Java truncates, floor would give -1) -> 127
    assert tuple(out[0, 1]) == (127, 254, 127)
    # R: -1/2 = 0 -> 127 ; G: -255/2 = -127 -> 0 ; B: -4/2 = -2 -> 125
    assert tuple(out[0, 2]) == (127, 0, 125)
    # R: +245/2 = 122 -> 249 ; G: 0 ; B: -5/2 = -2 -> 125
    assert tuple(out[0, 3]) == (249, 127, 125)


def test_average_greater_than_one_reproduces_the_legacy_black_output():
    fr = grad_frames(5, 6, 4) + 1
    out = build_slit_image(iter(fr), SlitParams(average=3))
    assert out.shape == (4, 5, 3) and not out.any()
    # ... and it shortens scans: maxframes = scanFrames + 1 - average
    out = build_slit_image(iter(fr), SlitParams(average=3, scan_r=True, scan_rate_one=True))
    assert out.shape[1] == 6 + 1 - 3
    assert SlitParams(average=0).average == 1 and SlitParams(average=1).average == 1


@pytest.mark.parametrize("fixed, horizontal", [(1.0, True), (1.0, False), (-0.3, True), (-0.3, False)])
def test_slit_outside_frame_raises_instead_of_wrapping(fixed, horizontal):
    with pytest.raises(IndexError):
        build_slit_image(iter(grad_frames(2, 10, 7)), SlitParams(fixedslit=fixed, horizontal_slit=horizontal))


def test_rejects_bad_frames():
    with pytest.raises(ValueError):
        build_slit_image(iter([np.zeros((4, 4), np.uint8)]))
    with pytest.raises(ValueError):
        build_slit_image(iter([np.zeros((4, 4, 3), np.uint8), np.zeros((5, 4, 3), np.uint8)]))


def test_columns_do_not_keep_whole_frames_alive():
    big = np.zeros((50, 40, 3), np.uint8)
    out = build_slit_image(iter([big] * 3), SlitParams())
    assert out.base is None or out.base.nbytes <= out.nbytes     # np.stack made a fresh array


def test_stops_pulling_frames_once_maxframes_reached():
    pulled = []

    def gen():
        for i in range(100):
            pulled.append(i)
            yield np.zeros((4, 4, 3), np.uint8)
    build_slit_image(gen(), SlitParams(maxframes=3))
    assert len(pulled) <= 4


# ============================================================================================
# 3. End to end: synthetic lossless movie -> ffmpeg reader -> CLI -> TIFF
# ============================================================================================
HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg/ffprobe not installed")


def write_movie(path, frames, vf=None, fps=25):
    n, h, w, _ = frames.shape
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-"]
    if vf:
        cmd += ["-vf", vf, "-fps_mode", "vfr"]
    cmd += ["-c:v", "ffv1", "-pix_fmt", "bgr0", str(path)]        # lossless RGB
    subprocess.run(cmd, input=frames.tobytes(), check=True)


@pytest.fixture(scope="module")
def movie(tmp_path_factory):
    rng = np.random.default_rng(1)
    frames = rng.integers(0, 256, (40, 24, 32, 3), dtype=np.uint8)
    p = tmp_path_factory.mktemp("mov") / "clip.mkv"
    write_movie(p, frames)
    return p, frames


@needs_ffmpeg
def test_reader_returns_every_frame_bit_exactly(movie):
    path, frames = movie
    with contextlib.closing(slitcam.ffmpeg_frames(str(path))) as g:
        got = np.stack(list(g))
    np.testing.assert_array_equal(got, frames)


@needs_ffmpeg
def test_reader_does_not_duplicate_or_drop_frames_on_irregular_timestamps(tmp_path):
    rng = np.random.default_rng(2)
    frames = rng.integers(0, 256, (30, 16, 16, 3), dtype=np.uint8)
    p = tmp_path / "vfr.mkv"
    write_movie(p, frames, vf="setpts='N+0.7*mod(N,2)+3*floor(N/10)'")   # uneven spacing and gaps
    with contextlib.closing(slitcam.ffmpeg_frames(str(p))) as g:
        got = np.stack(list(g))
    np.testing.assert_array_equal(got, frames)


def write_yuv444_movie(path, y, cb, cr, matrix_tag="bt709"):
    """Lossless limited-range yuv444p movie from given planes, tagged with `matrix_tag`."""
    n, h, w = y.shape
    raw = b"".join(np.stack([y[i], cb[i], cr[i]]).tobytes() for i in range(n))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv444p", "-s", f"{w}x{h}",
                    "-r", "25", "-i", "-", "-c:v", "ffv1", "-colorspace", matrix_tag, "-color_primaries", matrix_tag,
                    "-color_trc", matrix_tag, "-color_range", "tv", str(path)], input=raw, check=True)


def reference_ycc_to_rgb(y, cb, cr, kr, kb):
    """Plain float limited-range YCbCr -> RGB (what the matrix means), for checking ffmpeg's integer maths."""
    y, cb, cr = (a.astype(np.float64) for a in (y, cb, cr))
    kg = 1 - kr - kb
    yn, cbn, crn = (y - 16) / 219, (cb - 128) / 224, (cr - 128) / 224
    r = yn + 2 * (1 - kr) * crn
    b = yn + 2 * (1 - kb) * cbn
    g = yn - (2 * kb * (1 - kb) / kg) * cbn - (2 * kr * (1 - kr) / kg) * crn
    return np.clip(np.stack([r, g, b], -1) * 255, 0, 255)


@pytest.fixture(scope="module")
def yuv_movie(tmp_path_factory):
    rng = np.random.default_rng(11)
    shape = (4, 16, 32)
    y = rng.integers(16, 236, shape, dtype=np.uint8)
    cb = rng.integers(16, 241, shape, dtype=np.uint8)
    cr = rng.integers(16, 241, shape, dtype=np.uint8)
    p = tmp_path_factory.mktemp("yuv") / "tagged709.mkv"
    write_yuv444_movie(p, y, cb, cr, "bt709")           # the file says bt709
    return p, (y, cb, cr)


@needs_ffmpeg
@pytest.mark.parametrize("matrix, kr_kb", [("bt601", (0.299, 0.114)), ("bt709", (0.2126, 0.0722)),
                                            ("auto", (0.2126, 0.0722))])      # auto == the file's own tag
def test_yuv_matrix_option_decodes_with_the_requested_matrix(yuv_movie, matrix, kr_kb):
    path, planes = yuv_movie
    with contextlib.closing(slitcam.ffmpeg_frames(str(path), yuv_matrix=matrix)) as g:
        got = np.stack(list(g)).astype(np.float64)
    expected = reference_ycc_to_rgb(*planes, *kr_kb)
    assert np.abs(got - expected).max() <= 1.0          # ffmpeg is fixed-point; float reference

def test_yuv_matrices_really_differ_in_the_fixture(yuv_movie):
    _, planes = yuv_movie
    d = np.abs(reference_ycc_to_rgb(*planes, 0.299, 0.114) - reference_ycc_to_rgb(*planes, 0.2126, 0.0722))
    assert d.mean() > 3 and d.max() > 20                # so the test above can tell the matrices apart


@needs_ffmpeg
def test_legacy_matrix_is_the_default_and_rgb_movies_are_unaffected(yuv_movie, movie):
    assert slitcam.LEGACY_YUV_MATRIX == "bt601"
    path, planes = yuv_movie
    with contextlib.closing(slitcam.ffmpeg_frames(str(path))) as g:                 # no argument
        default = np.stack(list(g))
    with contextlib.closing(slitcam.ffmpeg_frames(str(path), yuv_matrix="bt601")) as g:
        explicit = np.stack(list(g))
    np.testing.assert_array_equal(default, explicit)
    rgb_path, rgb_frames = movie                        # already RGB: every option must be bit-exact
    for m in slitcam.YUV_MATRICES:
        with contextlib.closing(slitcam.ffmpeg_frames(str(rgb_path), yuv_matrix=m)) as g:
            np.testing.assert_array_equal(np.stack(list(g)), rgb_frames)


@needs_ffmpeg
def test_cli_yuv_matrix_flag(yuv_movie, tmp_path):
    path, _ = yuv_movie
    outs = {}
    for name, args in (("default", []), ("601", ["--yuv-matrix", "bt601"]), ("auto", ["--yuv-matrix", "auto"])):
        out = tmp_path / f"{name}.tiff"
        slitcam.main([str(path), "-o", str(out), "--vertical", "--slit", "0.5", *args])
        outs[name] = np.asarray(Image.open(out))
    np.testing.assert_array_equal(outs["default"], outs["601"])
    assert np.abs(outs["auto"].astype(int) - outs["601"].astype(int)).max() > 10
    with pytest.raises(SystemExit):
        slitcam.main([str(path), "--yuv-matrix", "bogus"])


@needs_ffmpeg
def test_reader_stops_early_when_closed(movie):
    path, frames = movie
    g = slitcam.ffmpeg_frames(str(path))
    first = next(g)
    g.close()
    np.testing.assert_array_equal(first, frames[0])


@needs_ffmpeg
@pytest.mark.parametrize("args, params", [
    ([], SlitParams()),
    (["--vertical", "--slit", "0.7"], SlitParams(horizontal_slit=False, fixedslit=0.7)),
    (["--scan-r", "--scan-frames", "40"], SlitParams(scan_r=True, scan_frames=40)),
    (["--scan-l", "--scan-frames", "25", "--start", "5"], SlitParams(scan_l=True, scan_frames=25, startpoint=5)),
    (["--scan-r", "--scan-rate-one", "--vertical"], SlitParams(scan_r=True, scan_rate_one=True, horizontal_slit=False)),
    (["--difference", "--max-frames", "17"], SlitParams(difference=True, maxframes=17)),
])
def test_cli_matches_core_and_writes_rgb_tiff(movie, tmp_path, capsys, args, params):
    path, frames = movie
    out = tmp_path / "out.tiff"
    assert slitcam.main([str(path), "-o", str(out), *args]) == 0
    expected = build_slit_image(iter(frames), params)
    img = Image.open(out)
    assert img.mode == "RGB" and img.format == "TIFF"
    assert img.info.get("compression", "raw") == "raw"
    np.testing.assert_array_equal(np.asarray(img), expected)
    assert f"{expected.shape[1]} x {expected.shape[0]}" in capsys.readouterr().out


@needs_ffmpeg
def test_cli_compare_reports_identical_and_different(movie, tmp_path, capsys):
    path, _ = movie
    ref = tmp_path / "ref.tiff"
    slitcam.main([str(path), "-o", str(ref)])
    capsys.readouterr()
    slitcam.main([str(path), "-o", str(tmp_path / "again.tiff"), "--compare", str(ref)])
    assert "IDENTICAL" in capsys.readouterr().out
    slitcam.main([str(path), "-o", str(tmp_path / "other.png"), "--slit", "0.9", "--compare", str(ref)])
    assert "differs" in capsys.readouterr().out
