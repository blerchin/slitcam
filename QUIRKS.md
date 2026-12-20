# Quirks of the original sketch (and what the port does about them)

Findings from reading `slit_cam_v1_03.pde` closely while porting it. Each entry says what the original
does, why it matters, and how `slitcam.py` behaves. "Kept" means reproduced on purpose so the output
stays pixel-identical. "Changed" means a deliberate difference, and these are all outside the pixel maths.

Where a claim is checked by the golden tests, the entry names the case group. Section 3 is a difference
measured on real footage, and anything I could not check is in the last section, labelled as unverified.

## 1. Pixel-maths quirks (all kept)

### 1.1 `average > 1` is broken, and only sometimes visible

In the averaging loop, the two lines that fetch pixels are commented out:

```java
for (int n = 0 ; n < average; n++ ) {
  //if (horizontal_slit) c = video.pixels[SlitPixels * (k + n) + j ];  // row
  //else c = video.pixels[k + n + j * scanWidth];  //  column
  r += (c >> 16) & 0xFF; ...
```

`c` is `0` at that point, so every sum is 0 and the column is black. What that means in practice:

| mode                                   | result with `average > 1`                                           |
|----------------------------------------|---------------------------------------------------------------------|
| fixed slit                             | **solid black** image                                               |
| scan with `scanRateOne`                | **solid black** image                                               |
| scan interpolated (`scanR`/`scanL`, not `scanRateOne`) | **average is ignored**; the image is normal |

The interpolated branch is tested first (`if (interpolatedScan) … else if (average == 1) … else {average}`),
so averaging never runs there.

In every scan mode, `average` still shortens the output, because `maxframes = frames + 1 - average`.
`scanL` also starts at `scanWidth + 1 - average`, which has no visible effect (black in rate-one mode, and
the interpolated branch computes its own position).

`average < 2` (including 0 and negatives) is treated as 1 by `setup()`.

*Port:* kept. `--average N` prints a warning. Golden cases: `average 2/3/4` × fixed / scanR one / scanL one /
scanL interp. The hand-written test `test_average_greater_than_one_reproduces_the_legacy_black_output` covers
the black cases.

If you want a working average, the fix is to restore those two lines with the index `k + n`, which then
needs a bounds check near the edge. This is not done, because it would change the output.

### 1.2 The fixed-slit row is computed in float32

`int(scanWidth * fixedslit)`: `fixedslit` is a Java `float`, so the product is float32, truncated toward zero.
Python's float64 picks a different row for about 0.7% of (width, fraction) pairs. Example: width 180 at 0.35
is row 63 in Java and row 62 in float64.

*Port:* kept (`fixed_offset`). Checked against 252,000 Java-computed width/fraction pairs.

### 1.3 The sweep position is float32, and the clamp can fire

For `scanR`: `(scanWidth-1) * float(frame) / scanFrames`. For `scanL`: `(scanWidth-1) * float(scanFrames-frame) / scanFrames`.
Both are evaluated left to right in float32. For large frames and long sweeps the product passes 2^24, where
float32 can no longer represent every integer, so the result is slightly off.

The visible effect is at the start of a `scanL` sweep (frame 0), where the position should be exactly
`scanWidth-1`:

* it can land **just above** `scanWidth-1`; `ceil` then gives an out-of-range index, and the sketch's
  `if (kc > scanWidth-1)` clamp is what stops a crash;
* it can land **just below**, so the first column is a near-1.0 blend of the last two rows instead of the
  last row alone.

Both occur at ordinary video sizes: 1080 rows with `scanFrames` 15549 (above) or 15551 (below), 1920 with
8745 / 8743, 720 with 23337 / 23335, 3840 with 4373 / 4371. The blend is nearly invisible but not bit-identical,
which is the point of keeping it.

*Port:* kept (`interp_position`). Checked per frame for 40 sweeps (up to 30,000 frames) against Java, comparing
the float32 bit pattern of the position, plus full-image golden cases for the eight sizes above.

### 1.4 `lerpColor` rounding and clamping

Interpolated sweeps blend adjacent rows/columns with Processing's `lerpColor`: the blend `a + (b-a)*amt` is float32,
the result is rounded with Java's `Math.round` (round half up), and `amt` is clamped to 0..1. numpy's default
rounding is half-to-even, which gives different pixels.

*Port:* kept (`lerp_color_rgb`). Checked exhaustively: all 256×256 start/end values at 88 blend amounts,
including 0, 1, values outside 0..1 and values one float32 step from 0, 0.5 and 1.

### 1.5 `difference` mode

* The first column is the raw slit; later columns are `127 + (current − previous) / 2` per channel, clamped to 0..255.
* The `/ 2` is Java integer division, which **truncates toward zero** (−1/2 = 0). Floor division (numpy's `//`,
  Python's `//`) gives −1 and shifts those pixels by one level.
* "Previous" is the previous *raw* column, not the previous difference.
* With interpolated sweeps the differences are taken on the blended colours.

*Port:* kept. Golden cases for fixed, vertical and all four scan modes, plus a hand-computed test.

### 1.6 Option precedence

* `scanR` and `scanL` both true: `scanR` wins.
* `scanRateOne` without `scanR`/`scanL` is ignored.
* `scanFrames` is ignored with `scanRateOne` (then the sweep lasts as many frames as the frame has rows/columns).
* Any scan mode **overrides `maxframes`**: it is replaced by `scanFrames` (or the frame height/width in rate-one
  mode) `+ 1 − average`. The `maxframes` you set is ignored.
* A sweep never reaches its final position: with `average = 1` the last frame processed is `scanFrames − 1`,
  so a `scanR` sweep ends just short of the last row and a `scanL` sweep just short of row 0.
  (Rate-one sweeps do cover every row.)

*Port:* kept. Golden cases: `scan R+L`, `scan R+L one`, `rate_one no scan`, `scan overrides maxframes`.

### 1.7 Frame selection

`startpoint` skips that many frames (they are read but not used); `maxframes` counts only the frames used, and
the check happens *before* reading, so the movie stops being consumed at the limit.

*Port:* kept; it stops pulling frames from ffmpeg at the limit (the unit test allows one extra frame to be pulled).

### 1.8 Slit outside the frame is an error

A `fixedslit` of 1.0 or more, or a value whose truncated row is negative (e.g. −0.3 at height 10), indexes outside
the pixel array. The sketch throws `ArrayIndexOutOfBoundsException` inside `movieEvent`. Small negatives that truncate
to 0 are fine (−0.05 × 10 → `int(−0.5)` = 0).

*Port:* raises `IndexError` with the position and the valid range. numpy would otherwise silently wrap negative
indices and return the wrong row. Golden cases: `slit 1.0/1.5/−0.3 … (throws)` and `slit −0.05 -> 0 (ok)`.
Which exact failure you would have seen in Processing (console error, silent stop) I did not determine.

## 2. Behaviour that is deliberately different

### 2.1 The end of the run

The original decides it has finished when the displayed frame number has not changed for 20 consecutive `draw()`
calls (frame-rate dependent), then crops the image to `frame + 1` columns. On a stall or a slow machine it could
stop early. The port reads to the end of the movie or to `maxframes`, and crops to the number of frames used, which
is the same result without the timing dependence. If the movie is shorter than `maxframes` the image is
shorter, as before.

### 2.2 UI-only and no-op settings are gone

The preview window, `closeafter`, the on-screen slit marker and the info text are dropped. `speed` is dropped too:
the sketch's own comment says it has no effect, and it does not touch the pixels. (The slit marker for vertical
slits used a wrong coordinate pair; this only affected the display.)

### 2.3 Errors are explicit

An empty result (movie empty, `startpoint` past the end, `maxframes ≤ 0`) is an error in the port. In the
sketch it ended with "Error: no image generated". A change of frame size mid-movie is an error too.
`--scan-frames` ≤ 0 in an interpolated scan is rejected. The sketch divides by `scanFrames` there, so a value of 0
gives a meaningless slit position.

## 3. Measured: the old sketch decoded colour with a different matrix than ffmpeg

### 3.1 BT.601 (old) vs BT.709 (ffmpeg's default)

First real comparison: a 4K vertical-slit render (8615 × 3840 px), the old sketch's TIFF against the port's
with ffmpeg's default decoding.

* Same size, both 8-bit RGB with no alpha channel. But **91.7% of pixels differed**: mean |difference| 1.6 levels,
  at most 5 in red, 12 in green, 8 in blue, and the port mostly darker. The two images look the same by eye.
* The differences were spread over every column and every row, so they were not from the slit maths.
* Fit: treat the port's pixels as BT.709-decoded video, re-encode to YCbCr and decode again with BT.601.
  The result lands within 0.45 levels of the old output on average (1.8 with no transform). That is about the
  size of the 8-bit rounding noise (a free affine colour fit leaves a residual std of 0.4–0.6). Other matrix
  pairs, including BT.2020, fit worse. The two limited/full range choices fit equally well, because only the
  *difference* between the two pipelines is visible, so the range could not be separated this way.

So the old pipeline turned the movie's YCbCr into RGB with the BT.601 matrix, where ffmpeg followed the BT.709
tag. This is what GStreamer 0.10's `ffmpegcolorspace` does (it ignores the colourimetry tag), which would fit a
sketch from 2012/13, but I did not check which GStreamer your sketch ran on, so I treat that as a likely
explanation and not as established.

*Port:* `--yuv-matrix` (default `bt601`, which is what reproduces the old output; `auto` follows the file's own tag
and is the more accurate colour). Tested against a plain numpy YCbCr→RGB for bt601, bt709 and auto: ffmpeg's integer
maths stays within 1 level. Movies that are already RGB are unaffected.

### 3.2 What is left after the matrix fix: a one-sided ±1 rounding difference

Re-rendering the same clip with `--yuv-matrix bt601` and comparing with the old TIFF:

* **47.3% of pixels identical, largest channel difference 1, mean channel difference 0.248** (was 91.7% differing,
  up to 12).
* Every remaining difference is exactly ±1 and **one-sided**: the port is one level *lower* in 17.8% of red values,
  38.7% of green and 17.3% of blue, and one level higher in under 0.4% of any channel.
* No row or column parity pattern (so it is not chroma siting), and flat areas differ nearly as often (46% of pixels)
  as sharp edges (59%). That points to a systematic rounding difference in the YUV→RGB arithmetic, with chroma
  upsampling a minor second contributor at edges.
* On synthetic 4:2:0 video, none of ffmpeg's scaler flags moves the rounding by that amount: `accurate_rnd` changes
  results by up to 12 levels (a different conversion path, not a rounding tweak), and `full_chroma_int`, `bilinear`
  and `neighbor` change nothing. I did not find a setting that reproduces the old rounding.

*Not resolved.* Closing it needs the movie's own YCbCr values next to the old output (to fit the old converter's exact
integer formula). The first N columns of the old TIFF are the slit from the first N frames, so a short stream-copied clip
from the start of the movie is enough.

## 4. Not verified (read before trusting "pixel-identical" for your own footage)

* **The reference is my transcription of the sketch, not the sketch running in Processing.** The Java harness
  keeps the sketch's names, types and expression order, and runs on a real JVM, so Java's own float32, casts and
  integer division decide the answers. But if I misread a line, the port and the harness would be wrong
  together. The best independent check is `--compare` against an image your old setup made.
* **`lerpColor` is a copy of Processing's RGB branch** (the sandbox could not download Processing). With a real
  `core.jar`, `python tests/make_golden.py --core-jar …/core.jar` regenerates the fixtures from the real function.
* **Frame decoding is not part of the sketch's code.** It came from Processing's video library (GStreamer). The colour
  matrix is handled in 3.1. Still unchecked: whether the old library could skip frames when the sketch was slow,
  how it treated rotation metadata (the port applies it; `--no-autorotate` ignores it), `.mov` edit lists, full- vs
  limited-range handling, and chroma upsampling (the likely source of any remaining ±1 differences).
* **The TIFF is compared by pixel values, not file bytes.** Checked on the real pair: both are uncompressed 8-bit
  RGB with no alpha channel and the same dimensions, so they are directly comparable. The files differ in header
  size (the old file is 628 bytes larger), which does not matter.
