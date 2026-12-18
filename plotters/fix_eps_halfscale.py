#!/usr/bin/env python3
"""fix_eps_halfscale.py — repair MATLAB exportgraphics EPS files that render at
exactly HALF the requested physical size on macOS/Retina (observed 2026-07-21:
a figure authored at W in exports with a bounding box of W/2).

Wraps the original EPS body in a 2x scale + translate, and writes a fresh
header whose %%BoundingBox is the intended (doubled) size with origin at 0 0.
Idempotent: files already containing the %%FixedHalfscale marker are skipped.

Usage: fix_eps_halfscale.py file1.eps [file2.eps ...]
"""
import re, sys

MARK = "%%FixedHalfscale: true"

def fix(path):
    raw = open(path, "rb").read().decode("latin-1")
    if MARK in raw:
        print(f"  skip (already fixed): {path}")
        return
    m = re.search(r"%%BoundingBox:\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)", raw)
    if not m:
        print(f"  ERROR no BoundingBox: {path}"); return
    x0, y0, x1, y1 = map(int, m.groups())
    W, H = 2 * (x1 - x0), 2 * (y1 - y0)
    body = raw
    new = (f"%!PS-Adobe-3.0 EPSF-3.0\n"
           f"%%BoundingBox: 0 0 {W} {H}\n"
           f"%%HiResBoundingBox: 0 0 {W}.00 {H}.00\n"
           f"{MARK}\n"
           f"%%EndComments\n"
           f"save\n"
           f"/showpage {{}} def\n"
           f"2 2 scale\n"
           f"{-x0} {-y0} translate\n"
           f"%%BeginDocument: original\n"
           f"{body}\n"
           f"%%EndDocument\n"
           f"restore\nshowpage\n")
    open(path, "w", encoding="latin-1").write(new)
    print(f"  fixed: {path}  ({x1-x0}x{y1-y0} -> {W}x{H} pt)")

if __name__ == "__main__":
    for p in sys.argv[1:]:
        fix(p)
