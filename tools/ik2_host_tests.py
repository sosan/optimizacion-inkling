#!/usr/bin/env python3
"""tools/ik2_host_tests.py - build and run every host-only ctest target, locally, in seconds.

Why this exists: the CI job `host-tests` takes ~6 minutes a round, and a test that compiles here
(where a shell can pass any -I) can still fail in the container because its CMake `target_include_directories`
does not declare a header it transitively includes.  This script reads the include dirs THE TARGET DECLARES in
CMakeLists.txt and compiles with exactly those, so a local green means the container will be green.

It parses CMakeLists.txt rather than re-listing the tests, so a test added to the CMake is picked up here with
no edit.  Two of the 30 tests need extra CMake bits (ik2_bpe_test takes its fixture and golden file as argv;
ik2_qwen4_layer_test adds a .cpp through target_sources) and both are handled by reading the same file.

    python3 tools/ik2_host_tests.py            # compile + run all 30, summary at the end
    python3 tools/ik2_host_tests.py -k ple     # only the tests whose name contains "ple"
    python3 tools/ik2_host_tests.py --compile-only
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CMAKE = os.path.join(ROOT, "CMakeLists.txt")
CXX = os.environ.get("CXX", "g++")


def parse_tests(text: str):
    """(name, sources, include dirs, argv) for every add_executable(ik2_*_test ...) with an add_test."""
    out = []
    for block in re.split(r"\nadd_executable\(", text):
        m = re.match(r"(ik2_[a-z0-9_]*_test)\b", block)
        if not m:
            continue
        name = m.group(1)
        head = re.search(r"^[a-z0-9_]*_test\b(.*?)\)", block, re.S)
        if not head:
            continue
        sources = re.findall(r"(tests/[a-z0-9_]+\.cpp|src/ik2/[a-z0-9_]+\.cpp|engine/src/[a-z0-9_/]+\.cpp)",
                             head.group(1))
        extra = re.search(r"target_sources\(%s PRIVATE(.*?)\)" % name, block, re.S)
        if extra:
            sources += re.findall(r"(src/ik2/[a-z0-9_]+\.cpp|engine/src/[a-z0-9_/]+\.cpp)", extra.group(1))
        inc = re.search(r"target_include_directories\(%s PRIVATE(.*?)\)\s*\n" % name, block, re.S)
        incs = re.findall(r'"\$\{CMAKE_CURRENT_SOURCE_DIR\}/([^"]+)"', inc.group(1)) if inc else []
        # argv, as the add_test line gives it: the only test with one is the BPE test (fixture + golden).
        argv = []
        at = re.search(r"add_test\(NAME %s COMMAND %s([^\n]*)\)" % (name, name), block)
        if at:
            for tok in re.findall(r'"([^"]+)"', at.group(1)):
                tok = tok.replace("${CMAKE_CURRENT_SOURCE_DIR}", ROOT).replace("${IK2_BPE_GOLDEN}",
                                                                              os.path.join(ROOT, "tests/data/ik2_bpe_golden.txt"))
                # un argumento de add_test: una ruta de test, un fichero de texto o un .cu (el chequeo
                # de la geometria de lanzamiento recibe la lista de fuentes)
                if (tok.startswith(os.path.join(ROOT, "tests")) or tok.endswith(".txt")
                        or tok.endswith(".cu") or tok.endswith(".cpp")):
                    argv.append(tok)
        out.append((name, sources, incs, argv))
    return out


def check_aggregate_target(text: str, tests) -> int:
    """TODO TEST DEBE ESTAR EN EL TARGET AGREGADO `ik2_host_tests`.

    POR QUE.  CI no compila los tests uno a uno: compila UN target, `ik2_host_tests`, que depende de todos
    ellos, y luego los ejecuta con ctest.  Un test con su `add_executable` y su `add_test` pero SIN estar en
    ese `DEPENDS` se compila aqui (este script los compila uno a uno) y NO en CI: en CI sale como "Not Run",
    que es un fallo de ctest, no un test rojo.  Es exactamente lo que paso con `ik2_qwen4_finite_test`.

    Que este script lo pille en local, en segundos, es lo que evita el rodeo de CI."""
    m = re.search(r"add_custom_target\(ik2_host_tests DEPENDS(.*?)\)", text, re.S)
    if not m:
        print("no encuentro el target `ik2_host_tests` en CMakeLists.txt", file=sys.stderr)
        return 1
    deps = set(re.findall(r"(ik2_[a-z0-9_]*_test)", m.group(1)))
    missing = [t[0] for t in tests if t[0] not in deps]
    for name in missing:
        print(f"AGREGADO: {name} tiene su add_test pero NO esta en el target `ik2_host_tests`: "
              f"CI no lo compila y ctest lo da por NOT RUN", file=sys.stderr)
    return len(missing)


def check_headers() -> int:
    """#include DENTRO de un `namespace ... {` mete lo incluido en ese namespace (p.ej. `namespace ik2::k` -> las
    constantes del header acaban en `ik2::k::ik2::k`, y el .cu que las usa no las ve).  El barrido de tests NO
    compila los .cu, asi que un fallo asi solo sale en el CI; esto lo pilla en local, sobre los .cuh/.hpp.

    Cuenta llaves REALES (no lineas): un `};` que cierra un struct no cierra el namespace, y contar lineas
    que empiezan por `}` confundia los dos."""
    import glob
    bad = []
    for f in glob.glob(os.path.join(ROOT, "src/ik2/*.cuh")) + glob.glob(os.path.join(ROOT, "src/ik2/*.hpp")):
        depth = 0
        opener = None
        for i, line in enumerate(open(f, errors="ignore"), 1):
            code = line.split("//", 1)[0]          # sin comentarios de linea
            if code.strip().startswith("namespace"):
                depth += 1
                opener = opener or code.strip()
            if code.strip().startswith("#include") and depth > 0:
                bad.append((os.path.relpath(f, ROOT), i, code.strip(), opener))
                # (la llave del include no cambia la profundidad: #include no abre bloque)
                continue
            # llaves de lo demas: suman y restan la profundidad
            opens = code.count("{")
            closes = code.count("}")
            # un `namespace X {` de una linea ya se conto arriba con +1, no vuelvas a sumar su llave
            if code.strip().startswith("namespace"):
                opens = max(0, opens - 1)
            depth += opens - closes
            if depth <= 0:
                depth = 0
                opener = None
    for f, i, s2, opener in bad:
        print(f"HEADER: {f}:{i}: {s2}  (dentro de `{opener}`)", file=sys.stderr)
    return len(bad)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", default="", help="only tests whose name contains this")
    ap.add_argument("--compile-only", action="store_true")
    args = ap.parse_args()

    cmake_text = open(CMAKE).read()
    hdr_bad = check_headers()
    tests = [t for t in parse_tests(cmake_text) if args.k in t[0]]
    if not tests:
        print("no tests matched", file=sys.stderr)
        return 2
    # el target agregado se comprueba con TODOS los tests, no solo los filtrados: un test que se queda fuera
    # del `-k` sigue sin estar en el `DEPENDS` de CI
    agg_bad = check_aggregate_target(cmake_text, parse_tests(cmake_text))

    tmp = tempfile.mkdtemp(prefix="ik2_t_")
    failed = []
    for name, sources, incs, argv in tests:
        exe = os.path.join(tmp, name)
        cmd = [CXX, "-std=c++20", "-O1", "-o", exe]
        for i in incs:                       # EXACTLY the dirs the target declares, nothing more
            cmd += ["-I", os.path.join(ROOT, i)]
        cmd += [os.path.join(ROOT, s) for s in sources]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            errs = [l for l in r.stderr.splitlines() if "error" in l][:2]
            failed.append((name, "COMPILE", errs))
            print(f"COMPILE FAIL {name}")
            continue
        if args.compile_only:
            print(f"ok (compiled) {name}")
            continue
        run = subprocess.run([exe] + argv, capture_output=True, text=True)
        if run.returncode != 0:
            failed.append((name, f"RUN exit {run.returncode}",
                           (run.stdout + run.stderr).splitlines()[-2:]))
            print(f"RUN FAIL     {name}")
        else:
            print(f"ok           {name}")

    print()
    if failed or hdr_bad or agg_bad:
        if failed:
            print(f"{len(failed)} of {len(tests)} FAILED:")
            for name, kind, lines in failed:
                print(f"  {name} ({kind})")
                for l in lines:
                    print(f"      {l}")
        if hdr_bad:
            print(f"{hdr_bad} header(s) with an #include inside a namespace (see above)")
        if agg_bad:
            print(f"{agg_bad} test(s) not in the `ik2_host_tests` target (see above): CI would not run them")
        return 1
    print(f"all {len(tests)} host tests OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
