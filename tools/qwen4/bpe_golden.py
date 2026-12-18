#!/usr/bin/env python3
"""tools/qwen4/bpe_golden.py - the golden vectors of the GGUF's byte-level BPE.

The reference is this script: the GGUF's own vocabulary and merges, the Qwen pre-tokenizer over the `regex`
module's Unicode properties, and GPT-2's merge loop.  The engine's scanner (src/ik2/qwen4_tok_unicode.inc) is
Oniguruma's own table, so the two agree on the pieces.

    python3 tools/qwen4/bpe_golden.py --gguf <model>.gguf --out tests/data/ik2_bpe_golden.txt

The output is one case per line: the text in hex, a space, the ids comma-separated.
"""
import argparse
import json
import struct
import sys
import urllib.request

# Qwen's pre-tokenizer (llama.cpp's qwen4 regex; the engine's scanner cuts the same pieces).
PRE = re_pat = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

CASES = [
    "hello",
    " hello",
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "it's a test",          # the contractions
    "IT'S",                 # the case folds
    "don'T",                # a fold in the middle
    "1234567890",           # the digits
    " 12345",               # a digit run with a space
    "a1b2c3",
    "line1\nline2",         # the newlines
    "line1\n\nline2",
    "  \n  ",
    "tab\there",
    "   leading spaces",
    "trailing spaces   ",
    "multiple    spaces",
    "\n\n\n",
    "code: def f(x):\n    return x + 1\n",
    "{\"key\": \"value\", \"n\": 42}",
    "<html><body>hi</body></html>",
    "áéíóú",
    "ñ á 花",
    "こんにちは世界",
    "Здравствуй мир",
    "emoji: 😀🎉",
    "mixed 中文 with English and 数字 123",
    "a" * 200,
    "the " * 50,
    "supercalifragilisticexpialidocious",
    "Qwen4-35B-A3B",
    "https://example.com/path?q=1&x=2",
    "()[]{}<>",
    "!@#$%^&*()",
    "a\r\nb",
    "3.14159",
    "-42",
    "1e-10",
    "  \t \n  ",
    "éèê",
    "ÅÄÖ åäö",
]


def read_gguf_metadata(url_or_path, want):
    """The metadata of a GGUF (local file or https URL): the values of the keys in `want`."""
    if url_or_path.startswith("http"):
        req = urllib.request.Request(url_or_path, headers={"Range": "bytes=0-209715199"})
        with urllib.request.urlopen(req, timeout=300) as r:
            buf = bytearray(r.read())
    else:
        with open(url_or_path, "rb") as f:
            buf = bytearray(f.read(210 << 20))

    magic, ver, n_tensors, n_kv = struct.unpack_from("<IIQQ", buf, 0)
    assert magic == 0x46554747, "not a GGUF"
    off = 24

    def read_str():
        nonlocal off
        (ln,) = struct.unpack_from("<Q", buf, off)
        off += 8
        s = bytes(buf[off:off + ln]).decode("utf-8", "replace")
        off += ln
        return s

    def read_val(t):
        nonlocal off
        if t == 0:
            v = struct.unpack_from("<b", buf, off)[0]; off += 1
        elif t == 1:
            v = struct.unpack_from("<B", buf, off)[0]; off += 1
        elif t == 2:
            v = struct.unpack_from("<h", buf, off)[0]; off += 2
        elif t == 3:
            v = struct.unpack_from("<H", buf, off)[0]; off += 2
        elif t == 4:
            v = struct.unpack_from("<i", buf, off)[0]; off += 4
        elif t == 5:
            v = struct.unpack_from("<I", buf, off)[0]; off += 4
        elif t == 6:
            v = struct.unpack_from("<f", buf, off)[0]; off += 4
        elif t == 7:
            v = bool(buf[off]); off += 1
        elif t == 10:
            v = struct.unpack_from("<q", buf, off)[0]; off += 8
        elif t == 11:
            v = struct.unpack_from("<Q", buf, off)[0]; off += 8
        elif t == 12:
            v = struct.unpack_from("<d", buf, off)[0]; off += 8
        elif t == 8:
            v = read_str()
        elif t == 9:
            et = struct.unpack_from("<I", buf, off)[0]; off += 4
            (n,) = struct.unpack_from("<Q", buf, off); off += 8
            if et == 8:
                v = [read_str() for _ in range(n)]
            else:
                fmt = {0: "b", 1: "B", 2: "h", 3: "H", 4: "i", 5: "I", 6: "f", 7: "?", 10: "q", 11: "Q", 12: "d"}[et]
                sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[et]
                v = list(struct.unpack_from("<" + fmt * n, buf, off)); off += sz * n
        else:
            raise ValueError(t)
        return v

    out = {}
    for _ in range(n_kv):
        k = read_str()
        t = struct.unpack_from("<I", buf, off)[0]; off += 4
        v = read_val(t)
        if k in want:
            out[k] = v
    return out


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="the GGUF (a path or an https URL)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fixture", default=None, help="the fixture the engine's test expands (the tokens and merges)")
    ap.add_argument("--regen", action="store_true", help="write anyway (the CMake step: a check that nothing moved)")
    args = ap.parse_args()

    import regex

    meta = read_gguf_metadata(args.gguf, {
        "tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type",
    })
    vocab = meta["tokenizer.ggml.tokens"]
    merges = meta["tokenizer.ggml.merges"]
    types = meta["tokenizer.ggml.token_type"]
    ids = {t: i for i, t in enumerate(vocab)}
    rank = {}
    for i, m in enumerate(merges):
        rank[m] = i
    b2u = bytes_to_unicode()

    specials = [vocab[i] for i, t in enumerate(types) if t == 3]
    specials.sort(key=len, reverse=True)

    def bpe(word):
        while len(word) > 1:
            best, at = None, 0
            for i in range(len(word) - 1):
                r = rank.get(word[i] + " " + word[i + 1])
                if r is not None and (best is None or r < best):
                    best, at = r, i
            if best is None:
                break
            a, b = word[at], word[at + 1]
            nw, i = [], 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == a and word[i + 1] == b:
                    nw.append(a + b)
                    i += 2
                else:
                    nw.append(word[i])
                    i += 1
            word = nw
        return word

    def encode(text):
        out = []
        pos = 0
        while pos < len(text):
            nxt, match = len(text), None
            for s in specials:
                p = text.find(s, pos)
                if p != -1 and (p < nxt or (p == nxt and len(s) > len(match or ""))):
                    nxt, match = p, s
            if nxt > pos:
                chunk = text[pos:nxt]
                for m in regex.finditer(PRE, chunk):
                    piece = m.group(0)
                    word = [b2u[b] for b in piece.encode("utf-8")]
                    for t in bpe(word):
                        out.append(ids[t])
            if match is None:
                break
            out.append(ids[match])
            pos = nxt + len(match)
        return out

    # the merges and the tokens the cases touch: the fixture the engine's test expands into a synthetic GGUF
    used_merges = {}
    used_tokens = {}

    def encode_traced(text):
        out = []
        pos = 0
        while pos < len(text):
            nxt, match = len(text), None
            for s in specials:
                p = text.find(s, pos)
                if p != -1 and (p < nxt or (p == nxt and len(s) > len(match or ""))):
                    nxt, match = p, s
            if nxt > pos:
                chunk = text[pos:nxt]
                for m in regex.finditer(PRE, chunk):
                    piece = m.group(0)
                    word = [b2u[b] for b in piece.encode("utf-8")]
                    for t in bpe(word):
                        out.append(ids[t])
                        used_tokens[ids[t]] = t
            if match is None:
                break
            out.append(ids[match])
            used_tokens[ids[match]] = match
            pos = nxt + len(match)
        return out

    def merges_used(text):
        pos = 0
        while pos < len(text):
            nxt, match = len(text), None
            for s in specials:
                p = text.find(s, pos)
                if p != -1 and (p < nxt or (p == nxt and len(s) > len(match or ""))):
                    nxt, match = p, s
            if nxt > pos:
                chunk = text[pos:nxt]
                for m in regex.finditer(PRE, chunk):
                    word = [b2u[b] for b in m.group(0).encode("utf-8")]
                    while len(word) > 1:
                        best, at = None, 0
                        for i in range(len(word) - 1):
                            r = rank.get(word[i] + " " + word[i + 1])
                            if r is not None and (best is None or r < best):
                                best, at = r, i
                        if best is None:
                            break
                        used_merges[merges[best]] = best
                        a, b = word[at], word[at + 1]
                        nw, i = [], 0
                        while i < len(word):
                            if i + 1 < len(word) and word[i] == a and word[i + 1] == b:
                                nw.append(a + b); i += 2
                            else:
                                nw.append(word[i]); i += 1
                        word = nw
            if match is None:
                break
            pos = nxt + len(match)

    with open(args.out, "w", encoding="utf-8") as f:
        for case in CASES:
            got = encode_traced(case)
            f.write("%s %s\n" % (case.encode("utf-8").hex(), ",".join(str(i) for i in got)))
            merges_used(case)
    print("wrote %s: %d cases" % (args.out, len(CASES)))

    with open(args.fixture, "w", encoding="utf-8") as f:
        f.write("# the tokens the cases touch (the id, the token string in hex) and the merges they consult\n")
        f.write("# (the merges keep their relative order: the rank is the order)\n")
        for i in sorted(used_tokens):
            f.write("T %d %s\n" % (i, used_tokens[i].encode("utf-8").hex()))
        for m, r in sorted(used_merges.items(), key=lambda kv: kv[1]):
            f.write("M %s\n" % m.encode("utf-8").hex())
    print("wrote %s: %d tokens, %d merges" % (args.fixture, len(used_tokens), len(used_merges)))
    print("example:", encode("Hello, world!"))


if __name__ == "__main__":
    main()
