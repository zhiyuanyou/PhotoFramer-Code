import os
import argparse
import subprocess
import struct
import math
from concurrent.futures import ThreadPoolExecutor, as_completed


def list_raw_files(input_dir: str):
    exts = {".dng", ".DNG"}
    entries = [e for e in os.scandir(input_dir) if e.is_file()]
    files = [e for e in entries if os.path.splitext(e.name)[1] in exts]
    files.sort(key=lambda e: e.name)
    return files


def main():
    parser = argparse.ArgumentParser(description="Convert RAW (DNG) to JPG using cr_validate.")
    parser.add_argument("--input_dir", default="/mnt/localssd/Data-IAA/NextCam/images_dng",
                        help="Directory containing RAW (DNG) files")
    parser.add_argument("--output_dir", default="/mnt/localssd/Data-IAA/NextCam/images_jpg_v1",
                        help="Directory to write JPG files")
    parser.add_argument("--cr_validate_dir", default="/mnt/localssd/Data-IAA/NextCam/cr_validate_dir",
                        help="Directory containing cr_validate binary")
    parser.add_argument("--short_side", type=int, default=1024,
                        help="Target short side pixels; long side is computed per image")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing JPGs")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    cr_validate_path = os.path.join(args.cr_validate_dir, "cr_validate")
    if not os.path.isfile(cr_validate_path):
        raise FileNotFoundError(f"cr_validate not found at {cr_validate_path}")

    files = list_raw_files(args.input_dir)
    print(f"Found {len(files)} RAW files in {args.input_dir}")

    def read_dng_effective_wh(path: str):
        TAG_ImageWidth = 256
        TAG_ImageLength = 257
        TAG_Orientation = 274
        TAG_DefaultCropSize = 50720
        TAG_ActiveArea = 50829
        with open(path, "rb") as f:
            header = f.read(32)
            if len(header) < 8:
                raise ValueError("Not a TIFF/DNG file")
            endian = header[:2]
            if endian == b"II":
                le = True
                u16 = lambda b: struct.unpack("<H", b)[0]
                u32 = lambda b: struct.unpack("<I", b)[0]
                u64 = lambda b: struct.unpack("<Q", b)[0]
            elif endian == b"MM":
                le = False
                u16 = lambda b: struct.unpack(">H", b)[0]
                u32 = lambda b: struct.unpack(">I", b)[0]
                u64 = lambda b: struct.unpack(">Q", b)[0]
            else:
                raise ValueError("Bad endian tag")
            magic = u16(header[2:4])
            f.seek(0)
            def resolve_classic_value(typ: int, cnt: int, valoff: bytes):
                # SHORT inline if cnt<=2 (fits in 4 bytes)
                if typ == 3 and cnt == 1:
                    return [u16(valoff[:2])]
                if typ == 3 and cnt == 2:
                    return [u16(valoff[:2]), u16(valoff[2:4])]
                # LONG inline only when cnt==1
                if typ == 4 and cnt == 1:
                    return [u32(valoff)]
                off = u32(valoff)
                cur = f.tell()
                f.seek(off)
                vals = []
                if typ == 3:
                    for _ in range(cnt):
                        vals.append(u16(f.read(2)))
                elif typ == 4:
                    for _ in range(cnt):
                        vals.append(u32(f.read(4)))
                elif typ == 5:  # RATIONAL
                    for _ in range(cnt):
                        num = u32(f.read(4))
                        den = u32(f.read(4)) or 1
                        vals.append(int(round(num / den)))
                else:
                    for _ in range(cnt):
                        vals.append(u32(f.read(4)))
                f.seek(cur)
                return vals

            if magic == 42:  # Classic TIFF
                f.seek(4)
                ifd0 = u32(f.read(4))
                f.seek(ifd0)
                count = u16(f.read(2))
                width = height = orientation = None
                default_crop = None
                active_area = None
                for _ in range(count):
                    entry = f.read(12)
                    if len(entry) < 12:
                        break
                    tag = u16(entry[0:2])
                    typ = u16(entry[2:4])
                    valcnt = u32(entry[4:8])
                    valoff = entry[8:12]
                    if tag not in (TAG_ImageWidth, TAG_ImageLength, TAG_Orientation, TAG_DefaultCropSize, TAG_ActiveArea):
                        continue
                    vals = resolve_classic_value(typ, valcnt, valoff)
                    if tag == TAG_ImageWidth and vals:
                        width = int(vals[0])
                    elif tag == TAG_ImageLength and vals:
                        height = int(vals[0])
                    elif tag == TAG_Orientation and vals:
                        orientation = int(vals[0])
                    elif tag == TAG_DefaultCropSize and len(vals) >= 2:
                        default_crop = [int(vals[0]), int(vals[1])]
                    elif tag == TAG_ActiveArea and len(vals) >= 4:
                        active_area = [int(vals[0]), int(vals[1]), int(vals[2]), int(vals[3])]
                eff_w = eff_h = None
                if default_crop and default_crop[0] > 0 and default_crop[1] > 0:
                    eff_w, eff_h = default_crop[0], default_crop[1]
                elif active_area and all(v >= 0 for v in active_area):
                    top, left, bottom, right = active_area
                    eff_w = max(1, right - left)
                    eff_h = max(1, bottom - top)
                else:
                    eff_w, eff_h = width, height
                if eff_w is None or eff_h is None:
                    raise ValueError("Effective dimensions not found")
                if orientation in (5, 6, 7, 8):
                    eff_w, eff_h = eff_h, eff_w
                return eff_w, eff_h
            elif magic == 43:  # BigTIFF
                f.seek(4)
                offsize = u16(f.read(2))
                f.read(2)  # reserved
                if offsize != 8:
                    raise ValueError("Unexpected BigTIFF offset size")
                ifd0 = u64(f.read(8))
                f.seek(ifd0)
                count = u64(f.read(8))
                width = height = orientation = None
                default_crop = None
                active_area = None
                for _ in range(min(count, 2048)):
                    entry = f.read(20)
                    if len(entry) < 20:
                        break
                    tag = u16(entry[0:2])
                    typ = u16(entry[2:4])
                    valcnt = u64(entry[4:12])
                    valoff = entry[12:20]
                    if tag not in (TAG_ImageWidth, TAG_ImageLength, TAG_Orientation, TAG_DefaultCropSize, TAG_ActiveArea):
                        continue
                    # SHORT inline when valcnt<=4 (8-byte field)
                    if typ == 3 and valcnt <= 4:
                        vals = []
                        for i in range(int(valcnt)):
                            vals.append(u16(valoff[i*2:(i+1)*2]))
                    elif typ == 4 and valcnt == 1:
                        vals = [u32(valoff[0:4]) if le else u32(valoff[4:8])]
                    else:
                        off = u64(valoff)
                        cur = f.tell()
                        f.seek(off)
                        vals = []
                        if typ == 3:
                            for _ in range(valcnt):
                                vals.append(u16(f.read(2)))
                        elif typ == 4:
                            for _ in range(valcnt):
                                vals.append(u32(f.read(4)))
                        elif typ == 5:  # RATIONAL
                            for _ in range(valcnt):
                                num = u32(f.read(4))
                                den = u32(f.read(4)) or 1
                                vals.append(int(round(num / den)))
                        else:
                            for _ in range(valcnt):
                                vals.append(u32(f.read(4)))
                        f.seek(cur)
                    if tag == TAG_ImageWidth and vals:
                        width = int(vals[0])
                    elif tag == TAG_ImageLength and vals:
                        height = int(vals[0])
                    elif tag == TAG_Orientation and vals:
                        orientation = int(vals[0])
                    elif tag == TAG_DefaultCropSize and len(vals) >= 2:
                        default_crop = [int(vals[0]), int(vals[1])]
                    elif tag == TAG_ActiveArea and len(vals) >= 4:
                        active_area = [int(vals[0]), int(vals[1]), int(vals[2]), int(vals[3])]
                eff_w = eff_h = None
                if default_crop and default_crop[0] > 0 and default_crop[1] > 0:
                    eff_w, eff_h = default_crop[0], default_crop[1]
                elif active_area and all(v >= 0 for v in active_area):
                    top, left, bottom, right = active_area
                    eff_w = max(1, right - left)
                    eff_h = max(1, bottom - top)
                else:
                    eff_w, eff_h = width, height
                if eff_w is None or eff_h is None:
                    raise ValueError("Effective dimensions not found (BigTIFF)")
                if orientation in (5, 6, 7, 8):
                    eff_w, eff_h = eff_h, eff_w
                return eff_w, eff_h
            else:
                raise ValueError("Unknown TIFF magic")

    def convert(entry):
        name_no_ext, _ = os.path.splitext(entry.name)
        out_no_ext = os.path.join(args.output_dir, name_no_ext)
        out_jpg = out_no_ext + ".jpg"
        if (not args.overwrite) and os.path.exists(out_jpg):
            return (entry.path, "skip")
        try:
            w, h = read_dng_effective_wh(entry.path)
            if w <= 0 or h <= 0:
                return (entry.path, "error: invalid dimensions")
            long_over_short = (w / h) if w >= h else (h / w)
            long_side = int(math.ceil(args.short_side * long_over_short))
        except Exception as ex:
            return (entry.path, f"error: read dims failed: {ex}")
        command = [
            cr_validate_path,
            "-cs1",
            "-thumbnailLongSide", str(long_side),
            "-jpg",
            out_no_ext,
            entry.path,
        ]
        result = subprocess.run(command, capture_output=True, cwd=args.cr_validate_dir)
        if result.returncode != 0:
            stdout = result.stdout.decode("utf-8", errors="ignore")
            stderr = result.stderr.decode("utf-8", errors="ignore")
            return (entry.path, f"error: {stdout}\n{stderr}")
        return (entry.path, "ok")

    max_workers = 64
    total = len(files)
    ok = 0
    skip = 0
    err = 0
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(convert, e): e for e in files}
        for fut in as_completed(futures):
            src, status = fut.result()
            done += 1
            if status == "ok":
                ok += 1
            elif status == "skip":
                skip += 1
            else:
                err += 1
            print(f"Progress: {done}/{total} (OK {ok}, SKIP {skip}, ERR {err})")

    print("Done.")


if __name__ == "__main__":
    main()
