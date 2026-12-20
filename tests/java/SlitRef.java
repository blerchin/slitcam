// Reference harness for the slitcam Python port.
//
// This is the body of movieEvent() from slit_cam_v1_03.pde transcribed to plain Java with as
// little change as possible (same variable names, same expression order, same int/float types),
// so that Java's own float32 arithmetic, (int) casts, Math.round and truncating integer division
// decide the expected pixels -- not anything we reason out in Python.
//
// Only the Processing API pieces are stubbed:
//   * video.pixels / video.width / video.height  -> vpixels / vw / vh (packed 0xFFRRGGBB ints)
//   * outimg.copy(currslit, ...)                 -> append a column to outcols
//   * color(r,g,b)                               -> clamp to 0..255, alpha 0xFF
//   * lerpColor(c1,c2,amt)                       -> processing.core.PApplet.lerpColor via reflection
//                                                   if core.jar is on the classpath, otherwise a
//                                                   copy of its RGB-mode implementation.
// UI/draw() code is dropped; the "stop when nothing changes" logic is replaced by "stop when the
// input frames run out", and the final crop to frame+1 columns is kept.
//
// Modes (args: mode infile outfile), all big-endian binary:
//   run     : many slit-camera cases (see main)
//   lerp    : lerpColor on grey pairs, for exhaustive checking of the rounding
//   interp  : per-frame k / kc / fractionAcross for the interpolated scan
//   offset  : int(scanWidth * fixedslit) for fixed slits

import java.io.*;
import java.lang.reflect.Method;
import java.util.ArrayList;

public class SlitRef {

  // ---- parameters (names as in the .pde) ----
  boolean horizontal_slit;
  float fixedslit;
  int startpoint;
  int maxframes;
  boolean scanR, scanL, scanRateOne;
  int scanFrames;
  boolean difference;
  int average;

  // ---- globals (names as in the .pde) ----
  int frame = -1;
  int SlitPixels;
  int slitOffset = 0;
  int scanWidth = 0;
  int scanInc = 0;
  boolean startscan = false;
  boolean interpolatedScan = false;
  int[] currslit;
  int[] prevslit, tempslit;
  int startpointn = 0;

  // stand-ins for the Movie object
  int vw, vh;
  int[] vpixels;

  ArrayList<int[]> outcols = new ArrayList<int[]>();

  // ------------------------------------------------------------------ Processing API stand-ins
  static Method realLerp = null;
  static {
    try {
      realLerp = Class.forName("processing.core.PApplet")
          .getMethod("lerpColor", int.class, int.class, float.class, int.class);
      System.err.println("SlitRef: using real processing.core.PApplet.lerpColor");
    } catch (Throwable t) {
      System.err.println("SlitRef: processing core not on classpath, using built-in copy of lerpColor");
    }
  }

  static int round(float x) { return Math.round(x); }   // PApplet.round(float)

  static int lerpColor(int c1, int c2, float amt) {
    if (realLerp != null) {
      try { return ((Integer) realLerp.invoke(null, c1, c2, amt, 1 /* RGB */)).intValue(); }
      catch (Exception e) { throw new RuntimeException(e); }
    }
    // RGB branch of PApplet.lerpColor(int, int, float, int)
    if (amt < 0) amt = 0;
    if (amt > 1) amt = 1;
    float a1 = ((c1 >> 24) & 0xff);
    float r1 = (c1 >> 16) & 0xff;
    float g1 = (c1 >> 8) & 0xff;
    float b1 = c1 & 0xff;
    float a2 = (c2 >> 24) & 0xff;
    float r2 = (c2 >> 16) & 0xff;
    float g2 = (c2 >> 8) & 0xff;
    float b2 = (c2 & 0xff);
    return ((round(a1 + (a2 - a1) * amt) << 24) |
            (round(r1 + (r2 - r1) * amt) << 16) |
            (round(g1 + (g2 - g1) * amt) << 8) |
            (round(b1 + (b2 - b1) * amt)));
  }

  static int color(int r, int g, int b) {
    if (r > 255) r = 255; else if (r < 0) r = 0;
    if (g > 255) g = 255; else if (g < 0) g = 0;
    if (b > 255) b = 255; else if (b < 0) b = 0;
    return 0xff000000 | (r << 16) | (g << 8) | b;
  }

  // ------------------------------------------------------------------ movieEvent() transcription
  void movieEvent() {
    int r = 0;
    int g = 0;
    int b = 0;
    if (frame + 1 >= maxframes) return;

    // m.read();   (the frame is already in vpixels)

    if (startpointn < startpoint) {
      startpointn++;
      return;
    }

    frame++;
    // video.loadPixels();

    if (frame == 0) { // initialisation start
      if (horizontal_slit) {
        scanWidth = vh;
        SlitPixels = vw;
      } else {
        scanWidth = vw;
        SlitPixels = vh;
      }

      currslit = new int[SlitPixels];

      if (scanR) {
        slitOffset = -1;
        scanInc = 1;
      } else if (scanL) {
        slitOffset = scanWidth + 1 - average;
        scanInc = -1;
      } else slitOffset = (int) (scanWidth * fixedslit);

      if (scanR || scanL) {
        if (scanRateOne) {
          if (horizontal_slit) maxframes = vh;
          else maxframes = vw;
        } else maxframes = scanFrames;
        maxframes = maxframes + 1 - average;
      }
      startscan = true;

      if ((scanR || scanL) && !scanRateOne) interpolatedScan = true;
    } // initialisation end

    // Begin loop for rows
    int k = slitOffset;
    int kc = 0;
    float fractionAcross = 0;

    if (scanRateOne) k += scanInc;
    else if (interpolatedScan) {
      if (scanR) fractionAcross = (scanWidth - 1) * (float) frame / scanFrames;
      else fractionAcross = (scanWidth - 1) * (float) (scanFrames - frame) / scanFrames;
      k = (int) Math.floor(fractionAcross);
      kc = (int) Math.ceil(fractionAcross);
      if (kc > scanWidth - 1) {
        k = scanWidth - 1;
        kc = k;
      }
    }
    slitOffset = k;

    for (int j = 0; j < SlitPixels; j++) {
      // Looking up the appropriate color in the pixel array
      int c = 0;
      if (interpolatedScan) {
        if (k == kc) {
          if (horizontal_slit) c = vpixels[SlitPixels * k + j];  // row
          else c = vpixels[k + j * scanWidth];  // column
        } else {
          if (horizontal_slit) c = lerpColor(vpixels[SlitPixels * k + j], vpixels[SlitPixels * kc + j], fractionAcross - k);
          else c = lerpColor(vpixels[k + j * scanWidth], vpixels[kc + j * scanWidth], fractionAcross - k);
        }
      } else if (average == 1) {
        if (horizontal_slit) c = vpixels[SlitPixels * k + j];  // row
        else c = vpixels[k + j * scanWidth];  //  column
      } else { //average the colours
        r = g = b = 0;
        for (int n = 0; n < average; n++) {
          //if (horizontal_slit) c = video.pixels[SlitPixels * (k + n) + j ];  // row
          //else c = video.pixels[k + n + j * scanWidth];  //  column
          r += (c >> 16) & 0xFF;
          g += (c >> 8) & 0xFF;
          b += c & 0xFF;
        }
        c = color(r / average, g / average, b / average);
      }
      currslit[j] = c;
    }
    // End loop for rows

    if (difference) { // just show difference from last slit column.
      if (prevslit == null) {
        prevslit = new int[SlitPixels];
        tempslit = new int[SlitPixels];
        System.arraycopy(currslit, 0, prevslit, 0, SlitPixels);
      } else {
        System.arraycopy(currslit, 0, tempslit, 0, SlitPixels);
        // Begin loop for rows
        int c;
        int d;
        for (int j = 0; j < SlitPixels; j++) {
          c = currslit[j];
          d = prevslit[j];
          r = 127 + (((c >> 16) & 0xFF) - ((d >> 16) & 0xFF)) / 2;
          g = 127 + (((c >> 8) & 0xFF) - ((d >> 8) & 0xFF)) / 2;
          b = 127 + ((c & 0xFF) - (d & 0xFF)) / 2;
          currslit[j] = color(r, g, b);
        }
        System.arraycopy(tempslit, 0, prevslit, 0, SlitPixels);
      }
    }

    // add column to the output image
    outcols.add(currslit.clone());
  }

  // ------------------------------------------------------------------ drivers
  static void runCases(DataInputStream in, DataOutputStream out) throws IOException {
    int ncases = in.readInt();
    out.writeInt(ncases);
    for (int ci = 0; ci < ncases; ci++) {
      SlitRef s = new SlitRef();
      s.horizontal_slit = in.readInt() != 0;
      s.startpoint = in.readInt();
      s.maxframes = in.readInt();
      s.scanR = in.readInt() != 0;
      s.scanL = in.readInt() != 0;
      s.scanRateOne = in.readInt() != 0;
      s.scanFrames = in.readInt();
      s.difference = in.readInt() != 0;
      s.average = in.readInt();
      s.fixedslit = in.readFloat();
      int nframes = in.readInt();
      s.vw = in.readInt();
      s.vh = in.readInt();
      if (s.average < 2) s.average = 1;   // setup() validation

      byte[] raw = new byte[s.vw * s.vh * 3];
      boolean failed = false;
      for (int f = 0; f < nframes; f++) {
        in.readFully(raw);
        if (failed) continue;
        s.vpixels = new int[s.vw * s.vh];
        for (int i = 0; i < s.vpixels.length; i++) {
          s.vpixels[i] = 0xff000000 | ((raw[3 * i] & 0xff) << 16) | ((raw[3 * i + 1] & 0xff) << 8) | (raw[3 * i + 2] & 0xff);
        }
        try {
          s.movieEvent();
        } catch (ArrayIndexOutOfBoundsException e) {
          failed = true;
        }
      }
      if (failed) {              // the sketch would have thrown inside movieEvent
        out.writeInt(-1);
        out.writeInt(0);
        continue;
      }
      int ncols = s.frame + 1;   // outimg.get(0, 0, frame+1, height)
      out.writeInt(ncols);
      out.writeInt(s.SlitPixels);
      for (int x = 0; x < ncols; x++) {
        int[] col = s.outcols.get(x);
        for (int j = 0; j < s.SlitPixels; j++) {
          out.writeByte((col[j] >> 16) & 0xff);
          out.writeByte((col[j] >> 8) & 0xff);
          out.writeByte(col[j] & 0xff);
        }
      }
    }
  }

  static void runLerp(DataInputStream in, DataOutputStream out) throws IOException {
    int n = in.readInt();
    for (int i = 0; i < n; i++) {
      float amt = in.readFloat();
      for (int v1 = 0; v1 < 256; v1++) {
        int c1 = 0xff000000 | (v1 << 16) | (v1 << 8) | v1;
        for (int v2 = 0; v2 < 256; v2++) {
          int c2 = 0xff000000 | (v2 << 16) | (v2 << 8) | v2;
          int c = lerpColor(c1, c2, amt);
          out.writeByte((c >> 16) & 0xff);
          out.writeByte((c >> 8) & 0xff);
          out.writeByte(c & 0xff);
        }
      }
    }
  }

  static void runInterp(DataInputStream in, DataOutputStream out) throws IOException {
    int n = in.readInt();
    for (int i = 0; i < n; i++) {
      int scanWidth = in.readInt();
      int scanFrames = in.readInt();
      boolean scanR = in.readInt() != 0;
      for (int frame = 0; frame < scanFrames; frame++) {
        float fractionAcross;
        if (scanR) fractionAcross = (scanWidth - 1) * (float) frame / scanFrames;
        else fractionAcross = (scanWidth - 1) * (float) (scanFrames - frame) / scanFrames;
        int k = (int) Math.floor(fractionAcross);
        int kc = (int) Math.ceil(fractionAcross);
        if (kc > scanWidth - 1) {
          k = scanWidth - 1;
          kc = k;
        }
        out.writeInt(k);
        out.writeInt(kc);
        out.writeInt(Float.floatToIntBits(fractionAcross));
      }
    }
  }

  static void runOffset(DataInputStream in, DataOutputStream out) throws IOException {
    int n = in.readInt();
    for (int i = 0; i < n; i++) {
      int scanWidth = in.readInt();
      float fixedslit = in.readFloat();
      out.writeInt((int) (scanWidth * fixedslit));
    }
  }

  public static void main(String[] args) throws Exception {
    String mode = args[0];
    try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(args[1]), 1 << 20));
         DataOutputStream out = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(args[2]), 1 << 20))) {
      if (mode.equals("run")) runCases(in, out);
      else if (mode.equals("lerp")) runLerp(in, out);
      else if (mode.equals("interp")) runInterp(in, out);
      else if (mode.equals("offset")) runOffset(in, out);
      else throw new IllegalArgumentException("unknown mode " + mode);
    }
  }
}
