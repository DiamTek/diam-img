# diam-img
# Copyright (C) 2026 DiamTek / Alexéy Shishkin
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as
# published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

﻿import os, struct, subprocess, sys, tempfile, zlib

exe = sys.argv[1] if len(sys.argv) > 1 else os.path.join("target", "release", "diam-img" + (".exe" if os.name == "nt" else ""))

def chunk(t, d):
    return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

def png(w, h, extra=b"", hw=None):
    raw = b"".join(b"\x00" + bytes([(x * 7 + y * 3) & 255 for x in range(w) for _ in range(3)]) for y in range(h))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", hw or w, hw or h, 8, 2, 0, 0, 0)) + extra + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")

def run(*args):
    return subprocess.run([exe, *args], capture_output=True).returncode

def expect(label, got, want):
    print(f"{label}: exit {got} (expected {want})")
    if got != want:
        sys.exit(1)

with tempfile.TemporaryDirectory() as tmp:
    src, out = os.path.join(tmp, "in.png"), os.path.join(tmp, "out.png")
    marker = b"SMOKE_TEST_METADATA"
    with open(src, "wb") as f:
        f.write(png(16, 16, chunk(b"tEXt", b"Comment\x00" + marker)) + b"TRAILING_POLYGLOT")
    expect("inspect", run("inspect", src, "--no-sandbox"), 0)
    expect("clean", run("clean", src, out, "--format", "png", "--no-sandbox"), 0)
    with open(out, "rb") as f:
        data = f.read()
    if marker in data or b"TRAILING_POLYGLOT" in data:
        sys.exit("metadata or trailing bytes survived sanitization")
    expect("sanitize", run("sanitize", "--in", out, "--out", os.path.join(tmp, "again.png"), "--no-sandbox"), 0)
    bomb = os.path.join(tmp, "bomb.png")
    with open(bomb, "wb") as f:
        f.write(png(16, 16, hw=60000))
    garbage = os.path.join(tmp, "garbage.png")
    with open(garbage, "wb") as f:
        f.write(b"not an image at all")
    for name, path, want in (("bomb", bomb, 2), ("garbage", garbage, 3)):
        expect(name, run("clean", path, os.path.join(tmp, name + ".out"), "--format", "png", "--no-sandbox"), want)
print("CLI smoke test passed")