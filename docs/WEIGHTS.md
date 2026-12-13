# Seam `weights` — formato y contenedor de pesos (port de Seppia)

Port del seam `weights` de **Seppia** ([`include/seppia/weights.h`](https://github.com/sfumato-ai/seppia/blob/main/include/seppia/weights.h), `DESIGN.md` §5.5 Weight Format & Container): la taxonomía de formatos (`Storage` / `DenseFormat` / `ExpertFormat` / `Container`), la matemática de bytes (`storage_bytes`) y la tabla de bloques. Sin llamadas CUDA.

## Qué es

```cpp
#include "ik2_weights.cuh"
using namespace ik2::weights;

// los bytes que ocupa una matriz (rows x row_elems) en un formato
auto b = storage_bytes(Storage::q4_k, /*row_elems*/ 4096, /*rows*/ 4096);   // std::optional<size_t>
```

`storage_bytes` copia la semántica de upstream **exactamente**:

- una fila cuyo número de elementos no es múltiplo del bloque → `std::nullopt` (no redondea);
- `rows == 0` → 0 bytes;
- un tamaño que desbordaría → `std::nullopt`.

## La tabla de bloques

| Formato | elementos/bloque | bytes/bloque |
|---|---|---|
| `f32` / `f16` / `bf16` / `fp8_e4m3` / `u8` / `i8` / `i16` / `i32` / `i64` | 1 | 4 / 2 / 2 / 1 / 1 / 1 / 2 / 4 / 8 |
| `q4_0` / `q5_0` / `q8_0` | 32 | 18 / 22 / 34 |
| `q4_k` / `q5_k` / `q6_k` | 256 | 144 / 176 / 210 |
| `iq4_nl` | 32 | 18 |
| `iq4_xs` | 256 | 136 |
| `mxfp4` | 32 | 17 |
| `nvfp4_ggml` | 64 | 36 |
| `iq1_s` / `iq1_m` | 256 | 50 / 56 |
| `iq2_xxs` / `iq2_xs` / `iq2_s` | 256 | 66 / 74 / 82 |
| `iq3_xxs` / `iq3_s` | 256 | 98 / 110 |

Los siete últimos (`iq1_s`…`iq3_s`) son los que añade el fork [`timoncool/seppia`](https://github.com/timoncool/seppia) para los expertos MoE.

## Los ids del motor

El motor usa los ids de ggml (`src/ik2/ik2_kernels.cuh:539`), que son otra taxonomía: `kQ8_0=8`, `kQ4_K=12`, `kQ5_K=13`, `kQ6_K=14`, `kIQ2_XXS=16`, `kIQ2_XS=17`, `kIQ3_XXS=18`, `kIQ1_S=19`, `kIQ2_S=22`, `kIQ4_XS=23`, `kMXFP4=39`, `kNVFP4=40`, `kQ2_0=42`. `engine_block_geom()` da su geometría (tomada del motor, `ik2_kernels.cu:6420`) y `storage_of_engine_type()` la traduce a la taxonomía de upstream.

## API

| Símbolo | Qué |
|---|---|
| `Storage` / `k_storage_names` | 26 formatos (19 de upstream + 7 del fork) |
| `DenseFormat` / `k_dense_names` | los 14 formatos densos |
| `ExpertFormat` / `k_expert_names` | los 15 formatos de experto |
| `Exl3DenseMode` | `native` / `q8_0` |
| `Container` | `safetensors` / `gguf` |
| `block_geom(Storage)` | la tabla de bloques |
| `storage_bytes(Storage, row_elems, rows)` | los bytes (con la semántica exacta de upstream) |
| `Dense` | una matriz densa (data + scales + zeros + maps) |
| `engine_block_geom(id)` / `storage_of_engine_type(id)` | el puente con la taxonomía del motor |
| `name_of` / `parse_*` | los nombres |

## Compilar y probar

```bash
g++ -std=c++20 -Wall -Wextra tests/ik2_weights_test.cpp -o /tmp/ik2_weights_test && /tmp/ik2_weights_test
# o vía ctest (target ik2_weights_test)
ctest --test-dir build -R ik2_weights
```

## Relación con el motor (coexiste, no sustituye)

El motor define sus ids `k::` (`src/ik2/ik2_kernels.cuh:539`) y su geometría (`block_values`/`block_bytes`, `ik2_kernels.cu:6420`), y lee GGUF con `strata/artifact/gguf_reader.hpp`. Este seam no cambia nada de eso: da el catálogo de upstream y el puente entre las dos taxonomias. El dispatch device por formato sigue en el motor.

## Fuera de alcance (intencional)

- Los kernels de dequant/GEMM por formato: viven en el motor.
- La lectura de los contenedores (GGUF / safetensors): la hace el motor.
- El EXL3 (`exl3_bits`, `exl3_codebook`, `exl3_flags`): el motor no lo implementa; el `Dense` solo lleva los campos.
