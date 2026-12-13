# Seam `kv` — formato KV (port de Seppia)

Port del seam `kv` de **Seppia** ([`include/seppia/kv.h`](https://github.com/sfumato-ai/seppia/blob/main/include/seppia/kv.h), `DESIGN.md` §5.2 KV Format): los formatos de KV, su `Spec` (la matemática de bytes), las constantes de SealKV y el `CacheView`. Sin llamadas CUDA.

## Qué es

Upstream implementa 12 formatos KV: `bf16`, `fp8`, `int8`, `k8v4`, `int4`, `fp4`, `tq4`, `tq3` y los cuatro de SealKV (`seal4`, `seal42`, `seal3`, `seal2`). El `Spec` de cada uno dice si es low-bit, si lleva rotación, cuántos tokens caben en un bloque y cuántos bytes lleva K, V y el bloque auxiliar (el codebook trellis de los formatos `seal*`).

```cpp
#include "ik2_kv.cuh"
using namespace ik2::kv;

kv::Shape shape{/*kv_heads*/ 8, /*head_dim*/ 128, /*full_visits*/ 4};
kv::Spec s = kv::spec(kv::Format::seal2, shape.head_dim);
size_t bytes = kv::total_bytes(kv::Format::seal2, /*tokens*/ 8192, shape);
```

## API

| Símbolo | Qué |
|---|---|
| `Format` | los 12 formatos (`k_format_names` los nombra) |
| `Spec` | `format`/`is_low_bit`/`has_rotation`/`is_hw_fp8_required`/`block_tokens`/`k_block_bytes`/`v_block_bytes`/`aux_block_bytes` |
| `spec(fmt, head_dim)` | la matemática de bytes de un formato (verbatim de upstream) |
| `Shape` | lo mínimo que la matemática necesita: `kv_heads`, `head_dim`, `full_visits` |
| `is_low_bit` / `is_sealed` | las banderas de los formatos |
| `seal_boundary(tokens)` | dónde empieza el medio sellado de un contexto |
| `seal_sink_visit_bytes` / `seal_win_visit_bytes` / `fixed_bytes` | los bytes fijos (sink + ventana) de los formatos sellados |
| `blocks` / `k_bytes` / `v_bytes` / `aux_bytes` / `visit_bytes` / `total_bytes` | los bytes del caché |
| `CacheView` | el layout del caché (K/V/aux + sink/win por visita) |
| `name_of` / `parse` | el nombre del formato |

Las constantes de SealKV (`k_seal_sink_tokens` 128, `k_seal_ring_tokens` 256, `k_seal_eff_tail_tokens` 240, `k_seal_block_tokens` 16) son las de upstream.

## Compilar y probar

```bash
g++ -std=c++20 -Wall -Wextra tests/ik2_kv_test.cpp -o /tmp/ik2_kv_test && /tmp/ik2_kv_test
# o vía ctest (target ik2_kv_test)
ctest --test-dir build -R ik2_kv
```

## Relación con el motor (coexiste, no sustituye)

El motor tiene su propia ruta KV (`IK2_KV=f16/fp8/turbo6`, `kv_row_bytes()` en `ik2_main.cu:878`, la geometría turbo6 en `ik2_turbo6.h`). Este seam describe los formatos de upstream; para usar un formato de aquí el motor tendría que mapear `Format` → su ruta (opt-in). Ninguna fuente del motor incluye este header.

## Mapeo a Seppia (DESIGN.md §5.2)

| Seppia | Aquí |
|---|---|
| `Format` + `k_format_names` | igual (los 12 formatos) |
| `Spec` + `spec()` | igual (la misma matemática de bytes) |
| `is_low_bit` / `is_sealed` | igual |
| `seal_boundary` / `seal_*_visit_bytes` / `fixed_bytes` | igual |
| `blocks` / `k_bytes` / `v_bytes` / `aux_bytes` / `visit_bytes` / `total_bytes` | igual, con `Shape` en vez de `ModelConfig` |
| `CacheView` | igual |
| `ModelConfig` (upstream) | `Shape` (los tres campos que la matemática usa) |

## Fuera de alcance (intencional)

- Los kernels de atención de cada formato: viven en el motor (`ik2_main.cu`/`ik2_kernels.cu`).
- El códec de los formatos `seal*`: su algoritmo host está en [`ik2_sealkv.cuh`](SEALKV.md) (`ik2_sealkv_test`); el device necesita GPU.
