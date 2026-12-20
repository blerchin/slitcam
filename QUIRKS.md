# Quirks of the original sketch (and what the port does about them)

Findings from reading `slit_cam_v1_03.pde` closely while porting it. Each entry says what the original
does, why it matters, and how `slitcam.py` behaves. "Kept" means reproduced on purpose so the output
stays pixel-identical. "Changed" means a deliberate difference, and these are all outside the pixel maths.

Where a claim is checked by the golden tests, the entry names the case group. Anything I could not check
is in the last section, labelled as unverified.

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

## 3. Not verified (read before trusting "pixel-identical" for your own footage)

* **The reference is my transcription of the sketch, not the sketch running in Processing.** The Java harness
  keeps the sketch's names, types and expression order, and runs on a real JVM, so Java's own float32, casts and
  integer division decide the answers. But if I misread a line, the port and the harness would be wrong
  together. The best independent check is `--compare` against an image your old setup made.
* **`lerpColor` is a copy of Processing's RGB branch** (the sandbox could not download Processing). With a real
  `core.jar`, `python tests/make_golden.py --core-jar …/core.jar` regenerates the fixtures from the real function.
* **Frame decoding is not part of the sketch's code.** It came from Processing's video library (GStreamer); the port
  uses ffmpeg, so YUV→RGB conversion can differ by a level or two, and I did not check whether the old library could
  skip frames when the sketch was slow, or how it treated rotation metadata (the port applies it; `--no-autorotate`
  ignores it) or `.mov` edit lists.
* **The TIFF is compared by pixel values, not file bytes.** The port writes uncompressed 8-bit RGB through Pillow.
  I did not check how `PImage.save()` lays out its TIFF (for instance, whether it stores an alpha channel).
