#!/usr/bin/env python3
"""slitcam -- Python port of Martin Dixon's Processing "Slit Camera" (slit_cam_v1_03.pde).

Turns a movie into a time-line image: one column of pixels (a "slit") is taken from every frame
and the columns are laid side by side.  The slit is either fixed, or sweeps across the frame.

The core (`build_slit_image`) takes an iterable of RGB frames and is independent of video decoding,
so it can be tested exactly.  The pixel maths intentionally follows the original, including its
float32 arithmetic and a couple of quirks (see "Quirks kept on purpose" in README.md).

Usage:  python slitcam.py movie.mov                # same settings as the sketch's defaults
        python slitcam.py movie.mov --slit 0.5 --vertical -o out.tiff
"""
from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional

import numpy as np

F32 = np.float32


# --------------------------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SlitParams:
    """Same names and defaults as the settings block at the top of the sketch."""
    horizontal_slit: bool = True     # slit is a row (True) or a column (False) of the frame
    fixedslit: float = 0.3           # fixed slit position, fraction 0..1 (stored as float32, like Processing's float)
    startpoint: int = 0              # skip this many frames first
    maxframes: int = 20000           # stop after this many processed frames (overridden by scan modes)
    scan_r: bool = False             # sweep from top/left to bottom/right (wins over scan_l)
    scan_l: bool = False             # sweep from bottom/right to top/left
    scan_rate_one: bool = False      # sweep 1 pixel per frame (else: scan_frames frames for the whole frame)
    scan_frames: int = 10000
    difference: bool = False         # "experimental": show change from the previous column
    average: int = 1                 # "experimental": broken in the original, see QUIRKS.md 1.1

    def __post_init__(self):
        # setup(): if (average < 2) average = 1;
        if self.average < 2:
            object.__setattr__(self, "average", 1)


# --------------------------------------------------------------------------------------------
# Numerics that must match Java/Processing bit for bit
# --------------------------------------------------------------------------------------------
def fixed_offset(scan_width: int, fixedslit: float) -> int:
    """Java: int(scanWidth * fixedslit) -- an int times a *float32*, truncated.

    Doing this in float64 gives different answers (e.g. 10 * 0.7f is 7 in Java, 6 in float64).
    """
    return int(F32(scan_width) * F32(fixedslit))


def interp_position(scan_width: int, scan_frames: int, frame: int, scan_r: bool):
    """Slit position for the interpolated scan: returns (k, kc, fractionAcross).

    Java: fractionAcross = (scanWidth-1) * float(frame) / scanFrames          (scanR)
                         = (scanWidth-1) * float(scanFrames - frame) / scanFrames   (scanL)
    evaluated left to right in float32.
    """
    if scan_r:
        fa = F32(scan_width - 1) * F32(frame) / F32(scan_frames)
    else:
        fa = F32(scan_width - 1) * F32(scan_frames - frame) / F32(scan_frames)
    k = int(np.floor(fa))
    kc = int(np.ceil(fa))
    if kc > scan_width - 1:
        k = scan_width - 1
        kc = k
    return k, kc, fa


def lerp_color_rgb(c1: np.ndarray, c2: np.ndarray, amt) -> np.ndarray:
    """Processing's lerpColor() (RGB mode) applied per channel to uint8 arrays.

    amt is clamped to 0..1; the blend a + (b-a)*amt is done in float32 (two separately rounded
    operations) and rounded with Java's Math.round, i.e. floor(x + 0.5).
    """
    amt = F32(amt)
    if amt < 0:
        amt = F32(0)
    if amt > 1:
        amt = F32(1)
    a = c1.astype(np.float32)
    b = c2.astype(np.float32)
    s = a + (b - a) * amt                      # float32 throughout, no fused multiply-add
    return np.floor(s.astype(np.float64) + 0.5).astype(np.uint8)   # exact: s has <= 24 bits


def _trunc_div2(x: np.ndarray) -> np.ndarray:
    """Java integer division by 2 (truncates toward zero; numpy's // floors)."""
    return np.sign(x) * (np.abs(x) // 2)


# --------------------------------------------------------------------------------------------
# Core
# --------------------------------------------------------------------------------------------
class _Scanner:
    """The per-run state that the sketch keeps in globals (initialised on the first frame)."""

    def __init__(self, shape, p: SlitParams):
        h, w, ch = shape
        self.p = p
        self.horizontal = p.horizontal_slit
        if self.horizontal:
            self.scan_width, self.slit_pixels = h, w
        else:
            self.scan_width, self.slit_pixels = w, h
        self.scanning = p.scan_r or p.scan_l
        self.interpolated = self.scanning and not p.scan_rate_one

        if p.scan_r:
            self.slit_offset, self.scan_inc = -1, 1
        elif p.scan_l:
            self.slit_offset, self.scan_inc = self.scan_width + 1 - p.average, -1
        else:
            self.slit_offset, self.scan_inc = fixed_offset(self.scan_width, p.fixedslit), 0

        self.maxframes: Optional[int] = None     # only scan modes override the user's maxframes
        if self.scanning:
            m = self.scan_width if p.scan_rate_one else p.scan_frames
            self.maxframes = m + 1 - p.average
        if self.interpolated and p.scan_frames <= 0:
            raise ValueError("scan_frames must be positive for an interpolated scan")

        self.prev: Optional[np.ndarray] = None

    def _line(self, img: np.ndarray, idx: int) -> np.ndarray:
        # Original indexes a flat pixel array: Java throws if idx is out of range, numpy would
        # silently wrap negatives, so check explicitly.
        if not 0 <= idx < self.scan_width:
            raise IndexError(f"slit position {idx} is outside the frame (0..{self.scan_width - 1})")
        line = img[idx, :, :] if self.horizontal else img[:, idx, :]
        return np.array(line, dtype=np.uint8)      # copy: don't keep whole frames alive

    def column(self, img: np.ndarray, frame: int) -> np.ndarray:
        p = self.p
        k = self.slit_offset
        kc = 0
        fa = F32(0)
        if p.scan_rate_one:
            k += self.scan_inc
        elif self.interpolated:
            k, kc, fa = interp_position(self.scan_width, p.scan_frames, frame, p.scan_r)
        self.slit_offset = k

        if self.interpolated:
            if k == kc:
                col = self._line(img, k)
            else:
                col = lerp_color_rgb(self._line(img, k), self._line(img, kc), fa - F32(k))
        elif p.average == 1:
            col = self._line(img, k)
        else:
            # Legacy: the pixel-fetch lines in the averaging loop are commented out in the
            # original, so every sum is 0 and the column is solid black.  Nothing is read from
            # the frame, so (as in the original) no range error can occur here either.
            col = np.zeros((self.slit_pixels, 3), dtype=np.uint8)

        if p.difference:
            if self.prev is None:
                self.prev = col.copy()             # first column is shown raw
            else:
                d = col.astype(np.int32) - self.prev.astype(np.int32)
                self.prev = col.copy()
                col = np.clip(127 + _trunc_div2(d), 0, 255).astype(np.uint8)
        return col


def build_slit_image(frames: Iterable[np.ndarray], params: SlitParams = SlitParams(),
                     progress: Optional[Callable[[int], None]] = None) -> np.ndarray:
    """Build the slit-scan image from RGB frames (each H x W x 3 uint8).

    Returns an (slit_pixels x n_frames x 3) uint8 array: one column per processed frame, i.e. the
    output image already cropped to the frames actually processed.
    """
    p = params
    maxframes = p.maxframes
    frame = -1
    skipped = 0
    scanner: Optional[_Scanner] = None
    shape = None
    cols = []
    for img in frames:
        if frame + 1 >= maxframes:          # if (frame + 1 >= maxframes) return;
            break
        if skipped < p.startpoint:          # startpointn < startpoint
            skipped += 1
            continue
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise ValueError(f"frames must be HxWx3 uint8 RGB, got {img.shape} {img.dtype}")
        frame += 1
        if frame == 0:
            shape = img.shape
            scanner = _Scanner(shape, p)
            if scanner.maxframes is not None:
                maxframes = scanner.maxframes
        elif img.shape != shape:
            raise ValueError(f"frame size changed mid-movie: {shape} -> {img.shape}")
        cols.append(scanner.column(img, frame))
        if progress:
            progress(frame + 1)
    if not cols:
        raise ValueError("no frames were processed (empty movie, startpoint past the end, or maxframes <= 0)")
    return np.stack(cols, axis=1)


# --------------------------------------------------------------------------------------------
# Movie reading (ffmpeg)
# --------------------------------------------------------------------------------------------
def _find(tool: str) -> str:
    path = shutil.which(tool)
    if not path:
        raise RuntimeError(f"{tool} not found on PATH (install ffmpeg)")
    return path


def _probe_size(path: str, autorotate: bool) -> tuple[int, int]:
    out = subprocess.run(
        [_find("ffprobe"), "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height:stream_side_data=rotation:stream_tags=rotate",
         "-of", "json", path],
        capture_output=True, text=True, check=True).stdout
    streams = json.loads(out).get("streams") or []
    if not streams:
        raise RuntimeError(f"no video stream in {path}")
    s = streams[0]
    w, h = int(s["width"]), int(s["height"])
    rot = 0
    for sd in s.get("side_data_list", []):
        if "rotation" in sd:
            rot = int(round(float(sd["rotation"])))
    if not rot and "rotate" in s.get("tags", {}):
        rot = int(s["tags"]["rotate"])
    if autorotate and rot % 180 != 0:
        w, h = h, w
    return w, h


def _passthrough_args(ffmpeg: str) -> list[str]:
    """Deliver every decoded frame exactly once (no CFR duplicate/drop)."""
    help_text = subprocess.run([ffmpeg, "-hide_banner", "-h", "full"], capture_output=True, text=True).stdout
    return ["-fps_mode", "passthrough"] if "-fps_mode" in help_text else ["-vsync", "0"]


YUV_MATRICES = ("auto", "bt601", "bt709", "bt2020")
LEGACY_YUV_MATRIX = "bt601"     # what the old Processing/GStreamer pipeline did; see QUIRKS.md 3.1


def ffmpeg_frames(path: str, autorotate: bool = True,
                  yuv_matrix: str = LEGACY_YUV_MATRIX) -> Iterator[np.ndarray]:
    """Yield every frame of the first video stream as an HxWx3 uint8 RGB array.

    Frames are yielded as decoded, with no frame-rate conversion.  `yuv_matrix` is the colour matrix
    used to turn the movie's YCbCr into RGB: "bt601" (default) reproduces the old sketch's output,
    "auto" follows the matrix the file itself is tagged with (usually bt709 for HD/4K video).
    It has no effect on movies that are already RGB.  Close the generator (or use
    contextlib.closing) to stop ffmpeg early.
    """
    if yuv_matrix not in YUV_MATRICES:
        raise ValueError(f"yuv_matrix must be one of {YUV_MATRICES}, got {yuv_matrix!r}")
    ffmpeg = _find("ffmpeg")
    w, h = _probe_size(path, autorotate)
    cmd = [ffmpeg, "-v", "error", "-nostdin"]
    if not autorotate:
        cmd.append("-noautorotate")
    cmd += ["-i", path, "-map", "0:v:0", "-an", "-sn", *_passthrough_args(ffmpeg)]
    if yuv_matrix == "auto":
        cmd += ["-pix_fmt", "rgb24"]
    else:   # do the YUV->RGB conversion inside the scale filter, where the matrix can be forced
        cmd += ["-vf", f"scale=in_color_matrix={yuv_matrix},format=rgb24"]
    cmd += ["-f", "rawvideo", "-"]
    nbytes = w * h * 3
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
        finished = False
        try:
            while True:
                buf = proc.stdout.read(nbytes)
                if not buf:
                    finished = True
                    break
                if len(buf) != nbytes:
                    raise RuntimeError(f"truncated frame ({len(buf)} of {nbytes} bytes): "
                                       f"probed size {w}x{h} does not match the decoded stream?")
                yield np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            if finished and proc.returncode != 0:
                err.seek(0)
                raise RuntimeError("ffmpeg failed:\n" + err.read().decode(errors="replace"))


# --------------------------------------------------------------------------------------------
# Output / comparison
# --------------------------------------------------------------------------------------------
def save_image(arr: np.ndarray, path: str) -> None:
    from PIL import Image
    Image.fromarray(arr, "RGB").save(path)     # .tiff -> uncompressed 8-bit RGB, like PImage.save()


def compare_images(a: np.ndarray, b: np.ndarray) -> str:
    if a.shape != b.shape:
        return f"SIZE DIFFERS: new {a.shape[1]}x{a.shape[0]}  vs reference {b.shape[1]}x{b.shape[0]}"
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    same = np.all(d == 0, axis=2)
    return (f"{a.shape[1]}x{a.shape[0]} px; identical pixels: {100 * same.mean():.4f}%; "
            f"max channel diff: {d.max()}; mean channel diff: {d.mean():.4f}; "
            f"{'IDENTICAL' if d.max() == 0 else 'differs'}")


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------
def _parse_args(argv=None):
    d = SlitParams()
    ap = argparse.ArgumentParser(
        description="Movie -> slit-scan (time-line) image. Defaults match the original sketch's settings.")
    ap.add_argument("movie", help="input movie file (anything ffmpeg can read)")
    ap.add_argument("-o", "--output", help="output image (.tiff or .png); default: <movie name>.tiff")
    ap.add_argument("--vertical", action="store_true", help="use a vertical slit (default: horizontal row)")
    ap.add_argument("--slit", type=float, default=d.fixedslit, metavar="FRACTION",
                    help="fixed slit position, 0..1 across the frame (default %(default)s)")
    ap.add_argument("--start", type=int, default=d.startpoint, help="first frame to use (default 0)")
    ap.add_argument("--max-frames", type=int, default=d.maxframes, help="stop after this many frames (default %(default)s)")
    scan = ap.add_mutually_exclusive_group()
    scan.add_argument("--scan-r", action="store_true", help="sweep slit from top/left to bottom/right")
    scan.add_argument("--scan-l", action="store_true", help="sweep slit from bottom/right to top/left")
    ap.add_argument("--scan-rate-one", action="store_true", help="sweep 1 pixel per frame")
    ap.add_argument("--scan-frames", type=int, default=d.scan_frames,
                    help="frames taken to sweep the whole frame (default %(default)s)")
    ap.add_argument("--difference", action="store_true", help="experimental: show change from previous column")
    ap.add_argument("--average", type=int, default=d.average,
                    help="experimental; values >1 reproduce the original's bug (QUIRKS.md 1.1)")
    ap.add_argument("--no-autorotate", action="store_true", help="ignore the movie's rotation metadata")
    ap.add_argument("--yuv-matrix", choices=YUV_MATRICES, default=LEGACY_YUV_MATRIX,
                    help="colour matrix for YUV->RGB. Default %(default)s matches the old sketch's output; "
                         "'auto' follows the file's own tag (usually bt709) and is more colour-accurate")
    ap.add_argument("--compare", metavar="REFERENCE_IMAGE",
                    help="after rendering, report how the result differs from an image made by the old sketch")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = _parse_args(argv)
    p = SlitParams(horizontal_slit=not a.vertical, fixedslit=a.slit, startpoint=a.start,
                   maxframes=a.max_frames, scan_r=a.scan_r, scan_l=a.scan_l,
                   scan_rate_one=a.scan_rate_one, scan_frames=a.scan_frames,
                   difference=a.difference, average=a.average)
    if p.average > 1:
        print("warning: --average > 1 reproduces the original's bug: solid black output for a fixed slit "
              "or --scan-rate-one, ignored in interpolated sweeps (see QUIRKS.md).", file=sys.stderr)
    out = a.output or str(Path(a.movie).with_suffix(".tiff"))

    def progress(n):
        if n % 250 == 0 and sys.stderr.isatty():
            print(f"\rframes: {n}", end="", file=sys.stderr, flush=True)

    with contextlib.closing(ffmpeg_frames(a.movie, autorotate=not a.no_autorotate,
                                          yuv_matrix=a.yuv_matrix)) as frames:
        img = build_slit_image(frames, p, progress)
    if sys.stderr.isatty():
        print(file=sys.stderr)
    save_image(img, out)
    print(f"wrote {out} ({img.shape[1]} x {img.shape[0]} px)")

    if a.compare:
        from PIL import Image
        ref = np.asarray(Image.open(a.compare).convert("RGB"))
        print("compare:", compare_images(img, ref))
    return 0


if __name__ == "__main__":
    sys.exit(main())
