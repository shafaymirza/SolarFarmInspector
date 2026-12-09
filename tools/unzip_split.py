"""Extract a split ZIP archive (name.z01, name.z02, ..., name.zip) without external tools.

    python tools/unzip_split.py data/zenodo/PV03.zip data/zenodo/PV03
"""
import struct
import sys
import zlib
from pathlib import Path


def main(last: str, out: str):
    last = Path(last)
    parts = sorted(last.parent.glob(last.stem + ".z[0-9][0-9]")) + [last]
    offs, total = [], 0
    for p in parts:
        offs.append(total)
        total += p.stat().st_size
    fh = [open(p, "rb") for p in parts]

    def read_abs(pos, n):
        buf = b""
        while n > 0:
            i = max(j for j, o in enumerate(offs) if o <= pos)
            f = fh[i]
            f.seek(pos - offs[i])
            chunk = f.read(min(n, parts[i].stat().st_size - (pos - offs[i])))
            if not chunk:
                break
            buf += chunk
            pos += len(chunk)
            n -= len(chunk)
        return buf

    data = last.read_bytes()[-(1 << 20):]
    e = data.rfind(b"PK\x05\x06")
    (_, disk, cd_disk, n_this, n_total, cd_size, cd_off, _) = struct.unpack("<IHHHHIIH", data[e:e + 22])
    cd = read_abs(offs[cd_disk] + cd_off, cd_size)
    i = 0
    out = Path(out)
    n = 0
    while i < len(cd) and cd[i:i + 4] == b"PK\x01\x02":
        (_, _, _, flag, method, _, _, crc, csize, usize, fnl, exl, cml, dstart, _, _, lho) = struct.unpack(
            "<IHHHHHHIIIHHHHHII", cd[i:i + 46])
        name = cd[i + 46:i + 46 + fnl].decode("utf-8", "replace")
        i += 46 + fnl + exl + cml
        if name.endswith("/"):
            continue
        pos = offs[dstart] + lho
        lh = read_abs(pos, 30)
        lfn, lex = struct.unpack("<HH", lh[26:30])
        raw = read_abs(pos + 30 + lfn + lex, csize)
        blob = zlib.decompress(raw, -15) if method == 8 else raw
        dst = out / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(blob)
        n += 1
    print(f"extracted {n} files to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
