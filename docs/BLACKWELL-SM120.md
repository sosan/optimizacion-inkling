# Blackwell SM120 (RTX 5090 / GB202) - porte desde blackwellsmatter.com

Fuente: https://blackwellsmatter.com/ (notas #001-#015, probes silicon-verified, SASS de 128 bits). Rama: `pr/blackwell-sm120-tma` (off `pr/qwen4-35b-a3b`).

**Ámbito:** solo lo que aplica a **sm_120** (GB202, RTX 5090) y descendientes con `pr.major >= 12`. Las notas de **B300** (sm_103a: tcgen05 port-B/A-collector, QFMA4, W6A8 native, E0M3 `.RS`, 2:4 sparse, dual-die L2, governor B300) **no aplican** a la 5090.

## Inventario y aplicabilidad a sm_120

| Nota | Optimización | ¿Aplica a 5090? | Dónde engancha |
|---|---|---|---|
| #011 | TMA host→VRAM 52.2 GB/s (`cp.async.bulk`) | **sí** | `src/ik2/ik2_tma.cu` — cableado en `copy_in` (expertos pinned→VRAM) bajo `IK2_TMA_H2D=1` |
| #010 | `MXINT8` (opcode `0x47e`, 1,074 TF, ΔPPL 7.76× menor que MXFP8) | sí (sm_120) | GEMMs int8 de expertos/atención — **investigación**, ver abajo |
| #010 | `F2FP.S2_6` con `Rc` → dual-UE8M0 scale-divide (1.52× vs PTX 9.1) | sí | dequant de pesos int4/int8 en kernels de expertos |
| #010 | E5M2 6+2 con DCC zero-plane, 2,222 GB/s E2E | sí | KV int8 (`--kv int8` ya lo usa qwen4). **Trap:** `COMP_GENERIC=1` + P2P → CUDA 700 (desactivar P2P o no usar DCC con peer access) |
| #014 | L2 comprimida 2:1/4:1 en GB202 vía `LDG.E.EF` + `.ENL2` (2.04× en GEMV BF16) | sí | lecturas de pesos/expertos desde L2. **Trap:** ptxas 13.3 sin `.ENL2` |
| #014 | stride pad 512 KB (+24% alias-free) | sí | padding de buffers KV/peso — trivial |
| #015 | SM120 HMMA/QMMA/OMMA bit-exact; evitar `UTCOMMA K=96` (19.9% drift) | sí | validación de kernels MMA en sm_120; elegir K≠96 en splits |
| #015 | harness de paridad bit-exact: 0/7,168 diffs | sí | base del harness de paridad (abajo) |

No aplica a 5090: todo lo B300/sm_103a (tcgen05, QFMA4, W6A8, E0M3 `.RS`, 2:4 sparse 12 PF, dual-die L2, `setmaxnreg`/LDL cliff, governor B300).

## Slice 1 (hecho en esta rama): TMA host→VRAM

- `src/ik2/ik2_tma.cuh` / `ik2_tma.cu`: `ik2_tma_h2d_async(dst, src, bytes, stream)` — un CTA hace pinned host → shared → VRAM en chunks de 128 KiB con `cp.async.bulk` + mbarrier (PTX sm_90+, gate de runtime `pr.major >= 12` + env `IK2_TMA_H2D=1`). Fallback a `cudaMemcpyAsync` si: arch < sm_120, env off, < 128 KiB, o no alineado a 16 B.
- Cableado en `Pool::copy_in` (`src/ik2/ik2_main.cu`): los uploads de expertos desde host pinned (`Ly.host`, `cudaHostAlloc`) — el H2D más caliente en decode con expertos en host.
- **Por qué no en el KV "managed":** `IK2_KV_MANAGED` usa `cudaMallocManaged` + `cudaMemPrefetchAsync` (migración UVM, no copia H2D); el park/restore copia desde `std::vector` pageable, que `cp.async.bulk` no puede leer (fallaría). Esos paths se quedan en `cudaMemcpyAsync`.
- Test: `tests/ik2_tma_test.cu` (bit-exact vs `cudaMemcpyAsync` en 4 tamaños + contrato de fallback; pasa trivial sin sm_120/env). Compila con nvcc; **pendiente correr en la 5090** (este entorno no tiene nvcc).
- Env documentada en `docs/SETTINGS.md` (`IK2_TMA_H2D`).

## Slice 2 (pendiente): staging de prefetch en el engine q4lite (`engine/`)

El qwen4-35b-a3b lo sirve el engine de `engine/` (q4lite), no el ik2 raíz (D=256 ≠ 128). Sus H2D calientes son el staging de prefetch (`ink_runner.cuh`: `d_pf_stage` ← `h_pf_bounce`, `h2d_reload` de elastic sec4) — misma idea: copiar el helper TMA a `engine/src/inkling2/cuda/` y cablearlo ahí. Fuentes pinned (`h_pf_bounce` es `cudaHostAlloc`).

## Investigación: MXINT8 / F2FP.S2_6 / DCC (nota #010) + harness de paridad

Son opcodes SASS/PTX **no documentados**; el sitio publica probes silicon-verified y un assembler (`cubit`). Portarlos = kernels inline-PTX propios en vez de wgmma/mma.sync estándar. **Porte de días por kernel**, empezando por el GEMM de expertos int8 (el más caliente en qwen4-35b).

Harness de paridad obligatorio antes de tocar producción (basado en la nota #015, 0/7,168 diffs):

1. **Bit-exact:** correr el kernel nuevo y el de referencia (mma.sync/wgmma actual) sobre las mismas entradas (pesos reales del modelo, activaciones de un dump `--dump`), comparar SASS-level salida bit a bit; 0 diffs exigido (la nota #015 logró 0/7,168 en HMMA/QMMA/OMMA de SM120).
2. **ΔPPL:** como la nota #010 (MXINT8 ΔPPL 7.76× menor que MXFP8): correr un set fijo de prompts y comparar perplexity vs el path actual; umbral a definir con el dueño del modelo.
3. **Throughput:** tok/s en decode y prefill antes/después, misma config (`docs/config/qwen4-35b-a3b-ud-iq2_xs.json`).
4. **Traps a verificar en cada porte:** `UTCOMMA K=96` (19.9% drift — elegir K≠96), `COMP_GENERIC=1` + P2P → CUDA 700 con DCC, ptxas 13.3 sin `.ENL2`.

## Orden propuesto

1. ✅ TMA H2D en ik2 `copy_in` (esta rama) → validar en 5090 con `tests/ik2_tma_test.cu` + bench de decode con expertos en host.
2. TMA H2D en el staging de prefetch de `engine/` (slice 2).
3. stride pad 512 KB en buffers KV/peso (trivial, +24% alias-free).
4. `.ENL2` en loads de pesos (con cuidado con ptxas 13.3).
5. MXINT8 en el GEMM de expertos int8 con harness de paridad bit-exact + ΔPPL.
6. DCC zero-plane en KV int8 (sin P2P, o sin `COMP_GENERIC=1`).
