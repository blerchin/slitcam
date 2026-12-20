#!/usr/bin/env python3
"""Regenerate tests/golden/golden.npz by running tests/java/SlitRef.java (a transcription of the
original sketch's movieEvent(), executed by a real JVM).

    python tests/make_golden.py                       # uses a built-in copy of Processing's lerpColor
    python tests/make_golden.py --core-jar /path/to/processing/core/library/core.jar
                                                      # uses Processing's real lerpColor

The committed golden file means the test-suite itself needs no Java.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
F32 = np.float32

# (scan width, scanFrames, kind) found by brute-force search; see test_edge_sweeps_exercise_both_outcomes
EDGE_SWEEPS = [(720, 23337, "over"), (720, 23335, "under"), (1080, 15549, "over"), (1080, 15551, "under"),
               (1920, 8745, "over"), (1920, 8743, "under"), (3840, 4373, "over"), (3840, 4371, "under")]


# ---------------------------------------------------------------- running the JVM
class Jvm:
    def __init__(self, core_jar: str | None):
        self.build = tempfile.mkdtemp(prefix="slitref_")
        subprocess.run(["javac", "-d", self.build, str(HERE / "java" / "SlitRef.java")], check=True)
        self.cp = os.pathsep.join([self.build] + ([core_jar] if core_jar else []))

    def run(self, mode: str, payload: bytes) -> bytes:
        inp = Path(self.build) / f"{mode}.in"
        outp = Path(self.build) / f"{mode}.out"
        inp.write_bytes(payload)
        r = subprocess.run(["java", "-cp", self.cp, "SlitRef", mode, str(inp), str(outp)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr)
        for line in r.stderr.splitlines():
            if line.startswith("SlitRef:"):
                print(line)
        return outp.read_bytes()


# ---------------------------------------------------------------- slit-camera cases
def default_params(**kw):
    p = dict(horizontal_slit=True, fixedslit=float(F32(0.3)), startpoint=0, maxframes=20000,
             scan_r=False, scan_l=False, scan_rate_one=False, scan_frames=10000,
             difference=False, average=1)
    p.update(kw)
    p["fixedslit"] = float(F32(p["fixedslit"]))
    return p


def pack_cases(cases) -> bytes:
    b = struct.pack(">i", len(cases))
    for c in cases:
        p, fr = c["params"], c["frames"]
        n, h, w, _ = fr.shape
        b += struct.pack(">9i", int(p["horizontal_slit"]), p["startpoint"], p["maxframes"],
                         int(p["scan_r"]), int(p["scan_l"]), int(p["scan_rate_one"]),
                         p["scan_frames"], int(p["difference"]), p["average"])
        b += struct.pack(">f", p["fixedslit"]) + struct.pack(">3i", n, w, h)
        b += np.ascontiguousarray(fr).tobytes()
    return b


def unpack_cases(buf: bytes):
    pos = 0
    (n,) = struct.unpack_from(">i", buf, pos); pos += 4
    outs = []
    for _ in range(n):
        ncols, slit = struct.unpack_from(">2i", buf, pos); pos += 8
        if ncols <= 0:
            outs.append(ncols)           # -1: the sketch throws, 0: nothing produced
            continue
        size = ncols * slit * 3
        outs.append(np.frombuffer(buf, np.uint8, size, pos).reshape(ncols, slit, 3).copy())
        pos += size
    return outs


def make_cases(rng: np.random.Generator):
    cases = []

    def add(name, h, w, n, **kw):
        cases.append(dict(name=name, params=default_params(**kw),
                          frames=rng.integers(0, 256, (n, h, w, 3), dtype=np.uint8)))

    # --- fixed slit positions (float32 truncation matters: int(10 * 0.7f) == 7 but float64 says 6)
    for hz in (True, False):
        for fs in (0.0, 0.1, 0.2, 0.3, 0.35, 0.5, 0.7, 0.9, 0.99):
            add(f"fixed {'h' if hz else 'v'} {fs}", 10, 10, 5, horizontal_slit=hz, fixedslit=fs)
    add("fixed big-scan-dim h 0.3", 1080, 3, 3, fixedslit=0.3)
    add("fixed big-scan-dim h 0.7", 1080, 3, 3, fixedslit=0.7)
    add("fixed big-scan-dim v 0.35", 3, 1080, 3, horizontal_slit=False, fixedslit=0.35)

    # --- every scan mode on a small frame, each with/without difference
    for hz in (True, False):
        for r, l in ((True, False), (False, True)):
            for one in (True, False):
                for diff in (False, True):
                    add(f"scan {'R' if r else 'L'} {'h' if hz else 'v'} one={one} diff={diff}",
                        9, 6, 30, horizontal_slit=hz, scan_r=r, scan_l=l, scan_rate_one=one,
                        scan_frames=30, difference=diff)
    # sweep length shorter / longer than the movie, movie shorter than sweep
    for sf in (5, 9, 20, 37, 100):
        add(f"scanR interp scan_frames={sf}", 9, 6, 25, scan_r=True, scan_frames=sf)
        add(f"scanL interp scan_frames={sf}", 9, 6, 25, scan_l=True, scan_frames=sf)
    # float32 edge: on the first frame of a scanL sweep, (scanWidth-1)*scanFrames overflows float32's
    # 24-bit mantissa and fractionAcross lands just ABOVE scanWidth-1 (the ceil clamp fires: "over")
    # or just BELOW it (a near-1.0 blend of the last two rows: "under"), at real video sizes.
    for sw, sf, kind in EDGE_SWEEPS:
        add(f"scanL float32 edge {kind} h {sw}/{sf}", sw, 2, 3, scan_l=True, scan_frames=sf)
        add(f"scanL float32 edge {kind} v {sw}/{sf}", 2, sw, 3, scan_l=True, scan_frames=sf, horizontal_slit=False)
    # scanR and scanL both set (scanR wins)
    add("scan R+L", 9, 6, 12, scan_r=True, scan_l=True, scan_frames=12)
    add("scan R+L one", 9, 6, 12, scan_r=True, scan_l=True, scan_rate_one=True)
    # scan_rate_one without a scan direction is ignored
    add("rate_one no scan", 9, 6, 8, scan_rate_one=True)

    # --- frame selection
    add("startpoint 3", 8, 5, 10, startpoint=3)
    add("startpoint 3 + maxframes 4", 8, 5, 10, startpoint=3, maxframes=4)
    add("maxframes 1", 8, 5, 10, maxframes=1)
    add("startpoint past end", 8, 5, 4, startpoint=9)
    add("scan overrides maxframes", 8, 5, 12, maxframes=2, scan_r=True, scan_frames=6)
    add("scan startpoint", 8, 5, 20, startpoint=4, scan_l=True, scan_frames=10)
    # --- difference mode on a fixed slit
    add("difference fixed", 8, 7, 20, difference=True)
    add("difference vertical fixed", 8, 7, 20, difference=True, horizontal_slit=False)
    # --- legacy average quirk
    for avg in (2, 3, 4):
        add(f"average {avg} fixed", 8, 7, 6, average=avg)
        add(f"average {avg} scanR one", 8, 7, 12, average=avg, scan_r=True, scan_rate_one=True)
        add(f"average {avg} scanL one", 8, 7, 12, average=avg, scan_l=True, scan_rate_one=True)
        add(f"average {avg} scanL interp", 8, 7, 12, average=avg, scan_l=True, scan_frames=10)
    add("average 0 and negative behave as 1", 8, 7, 6, average=0)
    # --- slit outside the frame: the sketch throws
    add("slit 1.0 h (throws)", 10, 7, 3, fixedslit=1.0)
    add("slit 1.0 v (throws)", 10, 7, 3, fixedslit=1.0, horizontal_slit=False)
    add("slit 1.5 h (throws)", 10, 7, 3, fixedslit=1.5)
    add("slit -0.3 h (throws)", 10, 7, 3, fixedslit=-0.3)
    add("slit -0.3 v (throws)", 10, 7, 3, fixedslit=-0.3, horizontal_slit=False)
    add("slit -0.05 -> 0 (ok)", 10, 7, 3, fixedslit=-0.05)
    # --- degenerate sizes
    add("1x1 frames", 1, 1, 5)
    add("1 row scan", 1, 9, 5, scan_r=True, scan_frames=5)
    add("1 col scan L", 9, 1, 5, scan_l=True, scan_frames=5, horizontal_slit=False)

    # --- random sweep
    for i in range(400):
        h, w = (int(x) for x in rng.integers(1, 15, 2))
        n = int(rng.integers(1, 45))
        mode = rng.choice(["none", "R", "L", "RL"])
        sf = int(rng.choice([1, 2, 3, 5, 9, n, n + 3, max(1, n - 2), 100]))
        fs = float(F32(rng.random())) if rng.random() < 0.7 else float(rng.choice([0.0, 0.25, 0.5, 0.7, 0.99]))
        add(f"random {i}", h, w, n,
            horizontal_slit=bool(rng.random() < 0.5), fixedslit=fs,
            startpoint=int(rng.choice([0, 0, 0, 1, 3, 7])),
            maxframes=int(rng.choice([20000, 20000, 5, 12])),
            scan_r=mode in ("R", "RL"), scan_l=mode in ("L", "RL"),
            scan_rate_one=bool(rng.random() < 0.4), scan_frames=sf,
            difference=bool(rng.random() < 0.3), average=int(rng.choice([1, 1, 1, 2, 3, 4])))
    return cases


# ---------------------------------------------------------------- the numeric micro-tables
def make_lerp(jvm):
    amts = [0.0, 1.0, 0.5, 0.25, 1 / 3, 0.1, 0.9, 1e-8, -0.5, 1.5, float(np.nextafter(F32(1), F32(0))),
            float(np.nextafter(F32(0), F32(1))), float(np.nextafter(F32(0.5), F32(1)))]
    amts += [float(x) for x in rng_lerp().random(60)]
    # amounts of the kind the sketch really uses: fractionAcross - k for a swept slit
    for sw, sf in ((1080, 20000), (1920, 10000), (7, 5)):
        for fr in (1, 2, 3, sf // 3, sf - 2):
            amts.append(float(F32(F32(sw - 1) * F32(fr) / F32(sf)) - F32(int(F32(sw - 1) * F32(fr) / F32(sf)))))
    amts = np.array(amts, dtype=np.float32)
    payload = struct.pack(">i", len(amts)) + b"".join(struct.pack(">f", float(a)) for a in amts)
    raw = np.frombuffer(jvm.run("lerp", payload), np.uint8).reshape(len(amts), 256, 256, 3)
    assert (raw[..., 0] == raw[..., 1]).all() and (raw[..., 0] == raw[..., 2]).all()
    return amts, raw[..., 0].copy()


def rng_lerp():
    return np.random.default_rng(20250512)


def make_interp(jvm):
    cfgs = [(1080, 20000), (1080, 29999), (1920, 10000), (1081, 15001), (4000, 29999),
            (3840, 29000), (1080, 16777), (1080, 17000), (7, 5), (2, 1), (1, 3), (100, 100)]
    cfgs += [(sw, sf) for sw, sf, _ in EDGE_SWEEPS]
    rows, payload = [], struct.pack(">i", 2 * len(cfgs))
    for sw, sf in cfgs:
        for r in (1, 0):
            rows.append((sw, sf, r))
            payload += struct.pack(">3i", sw, sf, r)
    raw = jvm.run("interp", payload)
    outs, pos = [], 0
    for sw, sf, r in rows:
        outs.append(np.frombuffer(raw, ">i4", sf * 3, pos).reshape(sf, 3).astype(np.int32))
        pos += sf * 12
    return np.array(rows, dtype=np.int32), outs


def make_offset(jvm):
    widths = np.arange(1, 4201, dtype=np.int32)
    fs = [0.0, 0.05, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9,
          0.95, 0.99, 0.999, 1.0 / 3, 2.0 / 3, 0.123, 0.777]
    fs += [float(x) for x in np.random.default_rng(7).random(36)]
    fs = np.array(fs, dtype=np.float32)
    payload = struct.pack(">i", len(fs) * len(widths))
    for f in fs:
        for w in widths:
            payload += struct.pack(">if", int(w), float(f))
    raw = np.frombuffer(jvm.run("offset", payload), ">i4").astype(np.int32).reshape(len(fs), len(widths))
    return widths, fs, raw


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core-jar", help="Processing core.jar, to use the real lerpColor")
    ap.add_argument("--out", default=str(HERE / "golden" / "golden.npz"))
    a = ap.parse_args()

    jvm = Jvm(a.core_jar)
    store = {}

    cases = make_cases(np.random.default_rng(20121201))
    outs = unpack_cases(jvm.run("run", pack_cases(cases)))
    meta = []
    for i, (c, o) in enumerate(zip(cases, outs)):
        meta.append(dict(name=c["name"], params=c["params"], status=("throws" if isinstance(o, int) and o < 0 else
                                                                      "empty" if isinstance(o, int) else "ok")))
        store[f"case{i}_frames"] = c["frames"]
        if not isinstance(o, int):
            store[f"case{i}_out"] = o
    store["cases_meta"] = np.array(json.dumps(meta))
    print(f"{len(cases)} cases: " + ", ".join(f"{s}={sum(m['status'] == s for m in meta)}" for s in ("ok", "throws", "empty")))

    amts, lerp = make_lerp(jvm)
    store["lerp_amts"], store["lerp_out"] = amts, lerp
    cfg, interp = make_interp(jvm)
    store["interp_cfg"] = cfg
    for i, o in enumerate(interp):
        store[f"interp_out_{i}"] = o
    w, f, o = make_offset(jvm)
    store["offset_widths"], store["offset_fs"], store["offset_out"] = w, f, o

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **store)
    print(f"wrote {a.out} ({Path(a.out).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
