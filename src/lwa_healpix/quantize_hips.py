#!/usr/bin/env python3
"""Convert a float FITS HiPS into 16-bit integer tiles with pre-compressed .fits.gz copies.

Aladin Lite reads BSCALE/BZERO/BLANK from one tile and applies them to every
tile, so the whole HiPS shares a single linear scale spanning its full data
range. NaN pixels become BLANK. Non-FITS files (properties, index.html, PNG
tiles, ...) are copied unchanged, except that hips_pixel_bitpix is set to 16.

The source HiPS is not modified; output goes to <hips>.new. After checking the
result in the viewer, --install renames <hips> to <hips>.f32 and <hips>.new to <hips>.
"""

import argparse
import gzip
import logging
import os
import shutil
import sys

import numpy as np

logger = logging.getLogger(__name__)

BLOCK = 2880
QMAX = 32767
BLANK = -32768
FLOAT_DTYPES = {-32: ">f4", -64: ">f8"}
DROP_KEYS = {"BSCALE", "BZERO", "BLANK", "DATAMIN", "DATAMAX"}


def parse_fits(raw):
    """Return (header cards, header dict, data array) for a single-HDU 2D FITS file."""
    cards = []
    pos = 0
    while True:
        if pos + 80 > len(raw):
            raise ValueError("no END card")
        card = raw[pos:pos + 80].decode("ascii")
        pos += 80
        if card[:8].rstrip() == "END":
            break
        cards.append(card)
    data_start = -(-pos // BLOCK) * BLOCK
    header = {c[:8].rstrip(): c[10:].split("/")[0].strip() for c in cards if c[8:10] == "= "}
    bitpix = int(header["BITPIX"])
    if int(header["NAXIS"]) != 2:
        raise ValueError("expected NAXIS = 2")
    shape = (int(header["NAXIS2"]), int(header["NAXIS1"]))
    dtype = FLOAT_DTYPES.get(bitpix) or {16: ">i2", 32: ">i4", 8: "u1"}[bitpix]
    count = shape[0] * shape[1]
    data = np.frombuffer(raw, dtype=dtype, count=count, offset=data_start).reshape(shape)
    return cards, header, data


def format_card(key, value, comment):
    return ("%-8s= %20s / %s" % (key, value, comment))[:80].ljust(80)


def format_float(value):
    return repr(float(value)).upper()


def build_tile(cards, q, bscale, bzero):
    out = []
    naxis_end = 0
    for card in cards:
        key = card[:8].rstrip()
        if key in DROP_KEYS:
            continue
        if key == "BITPIX":
            card = format_card("BITPIX", "16", "array data type")
        out.append(card)
        if key.startswith("NAXIS"):
            naxis_end = len(out)
    out[naxis_end:naxis_end] = [
        format_card("BSCALE", format_float(bscale), "physical = BSCALE * stored + BZERO"),
        format_card("BZERO", format_float(bzero), "physical = BSCALE * stored + BZERO"),
        format_card("BLANK", str(BLANK), "stored value of undefined (NaN) pixels"),
    ]
    out.append("END".ljust(80))
    header = "".join(out).encode("ascii")
    header += b" " * (-len(header) % BLOCK)
    data = q.astype(">i2").tobytes()
    data += b"\0" * (-len(data) % BLOCK)
    return header + data


def fits_files(root):
    for dirpath, _, filenames in os.walk(root):
        for name in sorted(filenames):
            if name.endswith(".fits"):
                yield os.path.join(dirpath, name)


def data_range(src):
    lo, hi, n = np.inf, -np.inf, 0
    for path in fits_files(src):
        with open(path, "rb") as f:
            _, header, data = parse_fits(f.read())
        if int(header["BITPIX"]) not in FLOAT_DTYPES:
            raise ValueError("%s: BITPIX %s is not floating point" % (path, header["BITPIX"]))
        if any(k in header for k in ("BSCALE", "BZERO")):
            raise ValueError("%s: already has BSCALE/BZERO" % path)
        finite = data[np.isfinite(data)]
        if finite.size:
            lo = min(lo, float(finite.min()))
            hi = max(hi, float(finite.max()))
        n += 1
    if n == 0:
        raise ValueError("no .fits tiles found in %s" % src)
    if not np.isfinite(lo):
        raise ValueError("all tiles are NaN")
    return lo, hi, n


def rewrite_properties(src_path, dst_path):
    with open(src_path) as f:
        lines = f.read().splitlines()
    found = False
    for i, line in enumerate(lines):
        if line.split("=")[0].strip() == "hips_pixel_bitpix":
            lines[i] = "%-20s = 16" % "hips_pixel_bitpix"
            found = True
    if not found:
        lines.append("%-20s = 16" % "hips_pixel_bitpix")
    with open(dst_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def convert(src, dst, level=9):
    """Write a 16-bit copy of the float HiPS *src* to *dst*, with .fits.gz alongside each tile."""
    src = os.fspath(src)
    dst = os.fspath(dst)
    lo, hi, ntiles = data_range(src)
    bscale = (hi - lo) / (2 * QMAX) if hi > lo else 1.0
    bzero = lo + QMAX * bscale
    logger.info("%s: %d tiles, data range %.6g .. %.6g, BSCALE %.6g, BZERO %.6g"
                % (src, ntiles, lo, hi, bscale, bzero))

    bytes_in = bytes_fits = bytes_gz = 0
    max_err = 0.0
    for dirpath, _, filenames in os.walk(src):
        outdir = os.path.join(dst, os.path.relpath(dirpath, src))
        os.makedirs(outdir, exist_ok=True)
        for name in sorted(filenames):
            src_path = os.path.join(dirpath, name)
            dst_path = os.path.join(outdir, name)
            if name.endswith(".fits.gz"):
                continue
            if name == "properties" and dirpath == src:
                rewrite_properties(src_path, dst_path)
                continue
            if not name.endswith(".fits"):
                shutil.copy2(src_path, dst_path)
                continue

            with open(src_path, "rb") as f:
                raw = f.read()
            cards, _, data = parse_fits(raw)
            values = data.astype(np.float64)
            finite = np.isfinite(values)
            q = np.full(values.shape, BLANK, dtype=np.int16)
            q[finite] = np.clip(np.round((values[finite] - bzero) / bscale), -QMAX, QMAX)
            tile = build_tile(cards, q, bscale, bzero)

            # Verify the written bytes decode back to the original within half a step.
            _, header, stored = parse_fits(tile)
            back = stored.astype(np.float64) * float(header["BSCALE"]) + float(header["BZERO"])
            blank = stored == int(header["BLANK"])
            if not np.array_equal(blank, ~finite):
                raise ValueError("%s: NaN mask changed" % src_path)
            if finite.any():
                err = float(np.max(np.abs(back[finite] - values[finite])))
                if err > 0.5 * bscale * (1 + 1e-6):
                    raise ValueError("%s: error %.3g exceeds half a step" % (src_path, err))
                max_err = max(max_err, err)

            compressed = gzip.compress(tile, compresslevel=level)
            with open(dst_path, "wb") as f:
                f.write(tile)
            # Written after the .fits so the server sees it as up to date.
            with open(dst_path + ".gz", "wb") as f:
                f.write(compressed)
            bytes_in += len(raw)
            bytes_fits += len(tile)
            bytes_gz += len(compressed)

    logger.info("tiles: %.1f MB -> %.1f MB int16 (%.2fx), %.1f MB gzip (%.2fx); max error %.3g"
                % (bytes_in / 1e6, bytes_fits / 1e6, bytes_in / bytes_fits,
                   bytes_gz / 1e6, bytes_in / bytes_gz, max_err))


def install(src, dst):
    backup = src + ".f32"
    if os.path.exists(backup):
        raise FileExistsError("%s already exists; remove it first" % backup)
    if not os.path.isdir(dst):
        raise FileNotFoundError("%s does not exist; run without --install first" % dst)
    os.rename(src, backup)
    os.rename(dst, src)
    logger.info("installed %s (original kept as %s)" % (src, backup))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("hips", nargs="+", help="HiPS directories to convert")
    parser.add_argument("--level", type=int, default=9, help="gzip compression level")
    parser.add_argument("--force", action="store_true", help="overwrite an existing <hips>.new")
    parser.add_argument("--install", action="store_true",
                        help="swap a converted <hips>.new into place instead of converting")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    for hips in args.hips:
        src = os.path.abspath(hips.rstrip("/"))
        dst = src + ".new"
        if args.install:
            try:
                install(src, dst)
            except OSError as exc:
                sys.exit(str(exc))
            continue
        if os.path.exists(dst):
            if not args.force:
                sys.exit("%s exists; use --force to overwrite" % dst)
            shutil.rmtree(dst)
        try:
            convert(src, dst, args.level)
        except ValueError as exc:
            sys.exit(str(exc))


if __name__ == "__main__":
    main()
