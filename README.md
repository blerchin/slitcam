# slitcam — Python port of the Processing "Slit Camera" sketch

Port of Martin Dixon's `slit_cam_v1_03.pde`. Turns a movie into a time-line image: one row or column
(the "slit") is taken from every frame and the results are laid side by side. The slit is fixed, or
sweeps across the frame. The UI is gone; it is a command-line tool.

## Install and run

ffmpeg and ffprobe must be on PATH (macOS: `brew install ffmpeg`).

With [pipx](https://pipx.pypa.io) (gives you a `slitcam` command in its own isolated environment):

    pipx install /path/to/slitcam_port        # the unzipped folder containing pyproject.toml
    pipx ensurepath                           # once, if "slitcam" is not found; then open a new terminal
    slitcam "2025-05-12 13.18.50.mov"         # same settings as the sketch as you had it:
                                              # horizontal slit at 0.3, writes "<name>.tiff"

    pipx upgrade slitcam                      # not for path installs; re-run with --force instead:
    pipx install --force /path/to/slitcam_port
    pipx uninstall slitcam

Without pipx: `pip install numpy pillow` and run `python slitcam.py <movie>` directly.

To run the tests from a checkout: `pip install -e ".[test]"` (in a venv) then `python -m pytest`.

Sketch setting → command-line flag:

| sketch                       | flag                                  |
|------------------------------|---------------------------------------|
| `horizontal_slit = false`    | `--vertical`                          |
| `fixedslit = 0.5`            | `--slit 0.5`                          |
| `startpoint`, `maxframes`    | `--start N`, `--max-frames N`         |
| `scanR` / `scanL`            | `--scan-r` / `--scan-l`               |
| `scanRateOne`, `scanFrames`  | `--scan-rate-one`, `--scan-frames N`  |
| `difference`, `average`      | `--difference`, `--average N`         |
| *(video decoding)*           | `--yuv-matrix {bt601,bt709,bt2020,auto}` |
| `outfilename`                | `-o out.tiff` (or `.png`)             |

Defaults equal the values in the sketch. As in the sketch, the scan modes override `maxframes`, and
the image is cropped to the frames actually processed. Output is an uncompressed 8-bit RGB TIFF (pixel
values are what is compared, not file bytes).

To check a render against an image the old sketch produced: `--compare old_output.tiff` prints the
size, the percentage of identical pixels and the largest channel difference.

From Python: `slitcam.build_slit_image(frames, SlitParams(...))` takes any iterable of `HxWx3` uint8 RGB
arrays and returns the image as an array, so other frame sources can be plugged in.

## How the output is kept identical

The sketch's pixel maths relies on Java behaviour that is easy to get subtly wrong in Python, and it
is reproduced exactly:

* `int(scanWidth * fixedslit)` is an int times a **float32**, truncated. In float64 it gives a different
  row for about 0.7% of (width, fraction) pairs, e.g. width 180 at 0.35 is row 63 in Java, 62 in float64.
* The sweep position `(scanWidth-1) * float(frame) / scanFrames` is evaluated in float32. For large
  frames and long sweeps the product exceeds 2^24 and rounds, which changes which rows are blended
  (see the 1080-row, 15549-frame example in the tests).
* `lerpColor` blends in float32 and rounds with Java's `Math.round`; the amount is clamped to 0..1.
* `difference` mode halves with Java integer division, which truncates toward zero (numpy's `//` floors).

### Quirks kept on purpose

The full list, with what each one does and how it is tested, is in [QUIRKS.md](QUIRKS.md). In brief:

* `--average N` (N > 1) produces a **solid black** image for a fixed slit or a `--scan-rate-one` sweep, because
  in the original the lines that fetch the pixels inside the averaging loop are commented out. In an
  interpolated sweep, `average` is ignored. In every scan mode it shortens the output by `average - 1`
  frames. If you want a working average, that loop is the place to fix.
* In `difference` mode the first column is the raw slit; later columns are `127 + delta/2`.
* If both `scanR` and `scanL` are set, `scanR` wins; `scanRateOne` is ignored without a scan direction.
* A slit position outside the frame (e.g. `--slit 1.0`) is an error, as the sketch threw there.

## Tests

    python -m pytest tests

* **Golden tests (496 cases, exhaustive tables).** `tests/java/SlitRef.java` is `movieEvent()`
  transcribed into Java with the same variable names, types and expression order, executed on a real JVM.
  The stand-ins are `video.pixels`, `color()` and `lerpColor()` (the last uses Processing's own
  `PApplet.lerpColor` if `core.jar` is on the classpath, otherwise a copy of its RGB branch).
  The fixtures in `tests/golden/golden.npz` cover every scan mode, vertical and horizontal, difference,
  average, startpoint, maxframes, out-of-range slits, degenerate sizes and 400 random combinations.
  Every output byte must match. Exhaustive tables cover `lerpColor` (all 256×256 value pairs × 88 blend
  amounts), the fixed-slit row (252,000 width/fraction pairs) and the sweep position for every frame of
  40 sweeps up to 30,000 frames.
* **Hand-computed tests** with tiny frames and expectations worked out from the source.
* **End to end:** lossless synthetic movie → ffmpeg reader → CLI → TIFF. This includes irregular
  timestamps, to check that no frame is dropped or duplicated.
* The suite was **mutation-checked**: 22 deliberate bugs (float64 maths, wrong rounding, floor division,
  off-by-ones, swapped axes, removed clamps…) were injected and 21 are caught. The 22nd (a different
  start offset for `scanL` with `average > 1`) cannot change any output, so it is not detectable.

Regenerate the fixtures with `python tests/make_golden.py` (needs `javac`/`java`; add
`--core-jar <Processing>/core/library/core.jar` to use Processing's real `lerpColor`). The tests themselves
do not need Java.

## What is not guaranteed identical

Everything after frames are decoded is reproduced exactly. **Decoding is not part of the script**: the
sketch got its frames from Processing's GStreamer video library, here they come from ffmpeg.

* **Colour matrix (measured).** On a real 4K clip the old output decoded YCbCr with the BT.601 matrix, where ffmpeg
  follows the file's BT.709 tag; with the default ffmpeg decoding 92% of pixels differed by up to 12 levels. So
  `--yuv-matrix` defaults to `bt601`, which is what reproduces the old output. Use `--yuv-matrix auto` for the
  colours the file actually specifies. With `bt601`, the same clip then compared at 47% identical pixels, a largest
  difference of 1 level and a mean of 0.25; what is left is a one-sided ±1 rounding difference
  ([QUIRKS.md](QUIRKS.md) sections 3.1 and 3.2).
* Possible small remaining differences: chroma upsampling and rounding, range handling, and how a decoder treats the
  first frames of an edit-listed `.mov`. Frames are delivered exactly as decoded, with no frame-rate conversion, and
  rotation metadata is applied (`--no-autorotate` to ignore it).

If you still have an image from the old sketch for the same movie, `--compare` tells you how close you are.
