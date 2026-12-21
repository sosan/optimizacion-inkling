#!/usr/bin/env python3
"""tools/qwen4/qwen4_split_gguf_min.py - the same trunk-view split as qwen4_split_gguf.py, with no
strata-gguf-py dependency: the standard library only.

`qwen4_split_gguf.py` reads and writes through Strata's own GGUF package, which is right inside the repo
and wrong on a machine that only downloaded the release.  This one parses the header itself:

  * the metadata KVs are copied BYTE FOR BYTE - their value types are whatever the source said, so a
    nested array or an i64 stays exactly what it was.  Only the four keys that describe the trunk are
    rewritten (block_count, nextn_predict_layers, attention.compress_ratios, attention.recurrent_layers),
    and a rewritten array keeps the source's element type;
  * the tensor infos are read as the format says (name, n_dims u32, ne[n_dims] u64, type u32, offset u64 -
    ggml/include/gguf.h's `struct gguf_tensor_info`), and a quantized tensor's size comes from its block
    geometry, so the padding between two tensors is never copied into the next one;
  * the tensors are written in the order they appear, each aligned, with its own GGML type untouched.

The split rules are `qwen4_merged.merged_splits`, the same function the in-repo tool calls.

    python3 qwen4_split_gguf_min.py --gguf model-00001-of-00002.gguf --out trunk40.gguf [--keep-mtp]
"""
from __future__ import annotations

import argparse
import mmap
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qwen4_merged import merged_splits  # noqa: E402

# The tool's own version, and the engine revision it ships with (build-info.txt, next to the script).
# A split made by one version has to be readable by the engine of the same release.
__version__ = "1.1.0"


def _read_info(name: str, key: str) -> str:
    """A value of an info file next to this script ("" when the file or the key is not there)."""
    for path in sorted(HERE.glob(name)):
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith(key + "="):
                return line.split("=", 1)[1].strip()
    return ""


def version_line() -> str:
    """The tool's identity, plus the revision of the engine it ships with.

    The two can differ (the tools come from the publish checkout, the binary from the build run);
    saying both is the point - a split made by one build has to be read by a compatible engine.
    """
    engine = _read_info("build-info*.txt", "revision")[:12] or "unknown"
    tools = _read_info("tools-info.txt", "tools_revision")[:12]
    out = f"qwen4_split_gguf_min v{__version__} (engine {engine}"
    if tools and tools != engine:
        out += f", tools {tools}"
    return out + ")"

GGUF_MAGIC = 0x46554747

# the metadata value types of the format (gguf.h's enum_gguf_types)
T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARRAY, T_U64, T_I64, T_F64 = range(13)
_FMT = {T_U8: "<B", T_I8: "<b", T_U16: "<H", T_I16: "<h", T_U32: "<I", T_I32: "<i", T_F32: "<f",
        T_BOOL: "<?", T_U64: "<Q", T_I64: "<q", T_F64: "<d"}
_SIZE = {T_U8: 1, T_I8: 1, T_U16: 2, T_I16: 2, T_U32: 4, T_I32: 4, T_F32: 4, T_BOOL: 1,
         T_U64: 8, T_I64: 8, T_F64: 8}

# (values per block, bytes per block), keyed by the GGML type id. The ids and the sizes are ggml's
# (ggml.h's enum_ggml_type and ggml-common.h's block sizes), and the values are the ones the
# repo's own writer carries (strata-gguf-py/gguf/constants.py's GGML_QUANT_SIZES).
QK_K = 256
BLOCK_GEOMETRY = {
    0: (1, 4),                        # F32
    1: (1, 2),                        # F16
    2: (32, 2 + 16),                  # Q4_0
    3: (32, 2 + 2 + 16),              # Q4_1
    6: (32, 2 + 4 + 16),              # Q5_0
    7: (32, 2 + 2 + 4 + 16),          # Q5_1
    8: (32, 2 + 32),                  # Q8_0
    9: (32, 2 + 2 + 32),              # Q8_1
    10: (256, 2 + 2 + QK_K // 16 + QK_K // 4),   # Q2_K
    11: (256, 2 + QK_K // 4 + QK_K // 8 + 12),   # Q3_K
    12: (256, 2 + 2 + QK_K // 2 + 12),           # Q4_K
    13: (256, 2 + 2 + QK_K // 2 + QK_K // 8 + 12),  # Q5_K
    14: (256, 2 + QK_K // 2 + QK_K // 4 + QK_K // 16),  # Q6_K
    15: (256, 4 + QK_K + QK_K // 8),  # Q8_K
    16: (256, 2 + QK_K // 4),         # IQ2_XXS
    17: (256, 2 + QK_K // 4 + QK_K // 32),   # IQ2_XS
    18: (256, 2 + QK_K // 4 + QK_K // 8),    # IQ3_XXS
    19: (256, 2 + QK_K // 8 + QK_K // 16),   # IQ1_S
    20: (32, 2 + 16),                 # IQ4_NL
    21: (256, 2 + QK_K // 4 + QK_K // 8 + QK_K // 32 + 4),   # IQ3_S
    22: (256, 2 + QK_K // 4 + QK_K // 16),  # IQ2_S
    23: (256, 2 + 2 + QK_K // 2 + QK_K // 64),  # IQ4_XS
    24: (1, 1),                       # I8
    25: (1, 2),                       # I16
    26: (1, 4),                       # I32
    27: (1, 8),                       # I64
    28: (1, 8),                       # F64
    29: (256, QK_K // 8 + QK_K // 16 + QK_K // 32),  # IQ1_M
    30: (1, 2),                       # BF16
    34: (256, 2 + 4 * 13),            # TQ1_0
    35: (256, 2 + 64),                # TQ2_0
    39: (32, 1 + 16),                 # MXFP4
    40: (64, 4 + 32),                 # NVFP4
    41: (128, 2 + 16),                # Q1_0
    42: (64, 2 + 16),                 # Q2_0
    43: (1, 1),                       # F8_E4M3
    # the ternary family (agention's llama.cpp fork): a fp16 scale and a trellis stream
    143: (128, 28),                   # PTQ1_0
    144: (128, 34),                   # TQ2_T
    145: (128, 26),                   # TQK6
    146: (128, 30),                   # TQK7
    147: (128, 42),                   # TQP5
    148: (128, 50),                   # TQP6
    149: (128, 58),                   # TQP7
}


class _Str:
    """the cursor over the mapped file: every read is bounds-checked, a truncated file says so."""

    def __init__(self, buf: mmap.mmap):
        self.b = buf
        self.pos = 0          # mmap has no cursor of its own worth trusting across a slice

    def take(self, n: int, what: str) -> bytes:
        if n < 0 or self.pos + n > len(self.b):
            raise ValueError(f"the file ends in the middle of {what}: {n} bytes wanted at offset {self.pos}")
        raw = bytes(self.b[self.pos:self.pos + n])
        self.pos += n
        return raw

    def num(self, fmt: str) -> object:
        return struct.unpack(fmt, self.take(struct.calcsize(fmt), "a number"))[0]

    def string(self) -> str:
        n = self.num("<Q")
        return self.take(n, "a string").decode("utf-8", "replace")


def read_header(cur: _Str) -> tuple[int, int, int]:
    magic = cur.num("<I")
    if magic != GGUF_MAGIC:
        raise ValueError(f"not a GGUF file (magic {magic:#x})")
    version, n_tensors, n_kv = cur.num("<I"), cur.num("<Q"), cur.num("<Q")
    if version != 3:
        raise ValueError(f"GGUF v{version}, this tool handles v3")
    return version, n_tensors, n_kv


def read_kvs(cur: _Str, n_kv: int) -> list[dict]:
    """one entry per KV: its key, its value's type, where the value is, and - for an array - the element
    type and the byte length of one element."""
    out = []
    for _ in range(n_kv):
        key = cur.string()
        vt = cur.num("<I")
        start = cur.pos
        if vt == T_ARRAY:
            et, count = cur.num("<I"), cur.num("<Q")
            if et == T_STR:
                for _ in range(count):
                    cur.string()
            elif et in _SIZE:
                cur.take(count * _SIZE[et], "an array")
            else:
                raise ValueError(f"unknown array element type {et} for {key}")
            out.append({"key": key, "type": vt, "start": start, "end": cur.pos,
                        "elem": et, "count": count})
        elif vt == T_STR:
            cur.string()
            out.append({"key": key, "type": vt, "start": start, "end": cur.pos})
        elif vt == T_BOOL:
            cur.take(1, "a bool")
            out.append({"key": key, "type": vt, "start": start, "end": cur.pos})
        elif vt in _SIZE:
            cur.take(_SIZE[vt], "a value")
            out.append({"key": key, "type": vt, "start": start, "end": cur.pos})
        else:
            raise ValueError(f"unknown metadata value type {vt} for {key}")
    return out


def read_tensors(cur: _Str, n_tensors: int) -> list[dict]:
    out = []
    for _ in range(n_tensors):
        name = cur.string()
        nd = cur.num("<I")
        if not 0 < nd <= 4:
            raise ValueError(f"bad n_dims ({nd}) for {name}")
        ne = [cur.num("<Q") for _ in range(nd)]
        ty = cur.num("<I")
        off = cur.num("<Q")
        out.append({"name": name, "ne": ne, "type": ty, "offset": off})
    return out


def tensor_bytes(t: dict) -> int:
    """the tensor's own bytes, without the alignment padding that may follow it."""
    ne = t["ne"]
    if not ne:
        raise ValueError(f"{t['name']}: a tensor with no dimensions")
    geom = BLOCK_GEOMETRY.get(t["type"])
    n = 1
    for d in ne:
        n *= int(d)
    if geom is None:
        raise ValueError(f"{t['name']}: GGML type {t['type']} has no known block geometry")
    block_elems, block_bytes = geom
    per_row = (int(ne[0]) + block_elems - 1) // block_elems * block_bytes
    rows = 1
    for d in ne[1:]:
        rows *= int(d)
    return per_row * rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the model's shard 1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-mtp", action="store_true",
                    help="keep the in-file MTP block and the metadata that says it is there")
    ap.add_argument("--version", action="version", version=version_line())
    a = ap.parse_args()
    print(version_line(), file=sys.stderr)
    src = Path(a.gguf)

    with src.open("rb") as fh:
        buf = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        cur = _Str(buf)
        version, n_tensors, n_kv = read_header(cur)
        kvs = read_kvs(cur, n_kv)
        tensors = read_tensors(cur, n_tensors)
        align = 32
        for kv in kvs:
            if kv["key"] == "general.alignment" and kv["type"] in _SIZE and kv["end"] - kv["start"] == 8:
                buf.seek(kv["start"])
                align = int(struct.unpack("<Q", buf[kv["start"]:kv["start"] + 8])[0])
        data_start = (cur.pos + align - 1) // align * align
        if not tensors and data_start > len(buf):
            raise ValueError("the file has no tensors and its data section starts past EOF")

        meta = {}
        for kv in kvs:
            if kv["key"].startswith("GGUF."):
                continue
            buf.seek(kv["start"])
            if kv["type"] == T_ARRAY:
                meta[kv["key"]] = kv  # arrays keep their raw form, the truncation reads it
            elif kv["type"] == T_STR:
                meta[kv["key"]] = buf[kv["start"]:kv["end"]].decode("utf-8", "replace")[8:]
            elif kv["type"] in _SIZE:
                meta[kv["key"]] = struct.unpack(_FMT[kv["type"]], buf[kv["start"]:kv["end"]])[0]
            elif kv["type"] == T_BOOL:
                meta[kv["key"]] = bool(buf[kv["start"]])

        arch = meta.get("general.architecture")
        if arch != "qwen4exp":
            print(f"this is {arch!r}, not a qwen4exp file")
            return 1
        p = "qwen4exp."
        block_count = int(meta[p + "block_count"])
        n_mtp = int(meta.get(p + "nextn_predict_layers", 0) or 0)
        trunk = block_count - n_mtp
        if n_mtp <= 0:
            print(f"the file has no in-file MTP block (block_count {block_count}); nothing to cut")
        splits = merged_splits(meta, keep_mtp=a.keep_mtp)
        drop_prefix = "blk.%d." % trunk
        if a.keep_mtp and n_mtp > 0:
            drop_prefix = "blk.%d.nope." % trunk

        # the output's tensors: a fused one becomes its parts, the rest stay as they were.  "src" is where the
        # bytes are in the source, "dst" where they will be declared to be in the output: they are NOT the same
        # number, the output has its own layout, and the two must never be confused.
        plan = []
        for t in tensors:
            if t["name"].startswith(drop_prefix) or t["name"] == "per_layer_token_embd.weight":
                continue
            size = tensor_bytes(t)
            if t["name"] in splits:
                if len(t["ne"]) < 2:
                    raise ValueError(f"{t['name']}: a fused tensor with no output dimension")
                rows = int(t["ne"][1])
                if rows <= 0:
                    raise ValueError(f"{t['name']}: no output rows")
                row_bytes = size // rows
                if row_bytes * rows != size:
                    raise ValueError(f"{t['name']}: {size} bytes do not divide into {rows} rows")
                for name, r0, r1 in splits[t["name"]]:
                    ne = list(t["ne"])
                    ne[1] = r1 - r0
                    plan.append({"name": name, "ne": ne, "type": t["type"], "dst": -1,
                                 "src": t["offset"] + r0 * row_bytes, "bytes": (r1 - r0) * row_bytes})
            else:
                plan.append({"name": t["name"], "ne": t["ne"], "type": t["type"], "dst": -1,
                             "src": t["offset"], "bytes": size})
        if not plan:
            raise ValueError("nothing left to write: the prefix drops every tensor")

        # the KV entries that describe the trunk, in the source's own value type
        # with the MTP block kept the metadata stays as it was: the engine reads block_count and takes
        # nextn_predict_layers off it, exactly as it does for the original file
        keep = a.keep_mtp and n_mtp > 0
        cut = {} if keep else {p + "block_count": trunk}
        keep_drop = set() if keep else {p + "nextn_predict_layers"}
        trunc = set() if keep else {p + "attention.compress_ratios", p + "attention.recurrent_layers"}

        # the count in the header has to be the number of entries actually written: the reader walks exactly
        # that many, so an over-count walks into the tensor directory and reads it as a string
        write_kvs = [kv for kv in kvs
                     if not (kv["key"].startswith("GGUF.") or kv["key"] == "general.architecture"
                             or kv["key"].startswith("split.") or kv["key"] in keep_drop)]
        # the architecture is the one key the writer owns: it is not copied from the source but written here.
        # A KV is its key (a string), then its type, then its value (a string here).
        arch_key = b"general.architecture"
        arch_val = struct.pack("<Q", len(b"qwen4exp")) + b"qwen4exp"
        written = 0
        with open(a.out, "wb") as out:
            out.write(struct.pack("<IIQQ", GGUF_MAGIC, 3, len(plan), len(write_kvs) + 1))
            out.write(struct.pack("<Q", len(arch_key)) + arch_key + struct.pack("<I", T_STR) + arch_val)
            for kv in write_kvs:
                k = kv["key"]
                buf.seek(kv["start"])
                if k in cut and kv["type"] in _SIZE:
                    out.write(struct.pack("<Q", len(k)) + k.encode() + struct.pack("<I", kv["type"])
                              + struct.pack(_FMT[kv["type"]], cut[k]))
                elif k in trunc and kv["type"] == T_ARRAY and kv["elem"] in _SIZE:
                    buf.seek(kv["start"])
                    et, count = struct.unpack("<IQ", buf[kv["start"]:kv["start"] + 12])
                    take = min(trunk, int(count))
                    out.write(struct.pack("<Q", len(k)) + k.encode() + struct.pack("<IIQ", T_ARRAY, et, take))
                    body = buf[kv["start"] + 12: kv["end"]]
                    out.write(body[:take * _SIZE[et]])
                else:
                    # key, then the source's own type, then its value verbatim
                    out.write(struct.pack("<Q", len(k)) + k.encode() + struct.pack("<I", kv["type"])
                              + buf[kv["start"]: kv["end"]])
            # the tensor directory, then the padding that aligns the data section
            pos = 0
            infos = bytearray()
            for t in plan:
                nm = t["name"].encode()
                infos += struct.pack("<Q", len(nm)) + nm + struct.pack("<I", len(t["ne"]))
                for d in t["ne"]:
                    infos += struct.pack("<Q", int(d))
                infos += struct.pack("<IQ", t["type"], pos)
                t["dst"] = pos
                pos += t["bytes"]
                pos = (pos + align - 1) // align * align
            out.write(infos)
            # the directory does not have to end aligned: the data section does, and its start is measured
            # from the beginning of the file - the source's own start says nothing about this one's
            out.write(b"\0" * ((-out.tell()) % align))
            base = out.tell()          # where the directory's offsets are counted from

            for t in plan:
                # the directory's offset is where this tensor's bytes go, and the offsets are aligned: the
                # gap before it has to be written, or every tensor after the first reads from the wrong place
                want = base + t["dst"]
                if out.tell() < want:
                    out.write(b"\0" * (want - out.tell()))
                left = t["bytes"]
                at = data_start + t["src"]
                while left:
                    n = min(left, 1 << 24)
                    out.write(bytes(buf[at:at + n]))
                    at += n
                    left -= n
                written += 1
                if written % 64 == 0:
                    print(f"{written} tensors", flush=True)
        buf.close()

    if a.keep_mtp and n_mtp > 0:
        print(f"wrote {a.out}: {written} tensors, trunk {trunk} (+{n_mtp} MTP kept as blk.{trunk}.*), "
              f"{sum(len(v) for v in splits.values())} splits")
    else:
        print(f"wrote {a.out}: {written} tensors, trunk {trunk} (+{n_mtp} MTP left out), "
              f"{sum(len(v) for v in splits.values())} splits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
