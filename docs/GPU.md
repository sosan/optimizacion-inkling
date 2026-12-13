# Seam `gpu` — perfil de GPU (port de Seppia)

Port del seam `gpu` de **Seppia** ([`include/seppia/{gpu,gpu_facts}.h`](https://github.com/sfumato-ai/seppia/blob/main/include/seppia/gpu.h), `DESIGN.md` §5.1 GPU Profile): los `Facts` kernel-safe, los `Paths` de dispatch, los presets y el math host (`pick`, `is_supported`, `fit_ctx`, `describe`). Sin llamadas CUDA en el header; la query del device vive en `ik2_gpu_device.cu`.

## Qué es

```cpp
#include "ik2_gpu.cuh"
using namespace ik2::gpu;

Facts f = gpu::read(0);              // necesita GPU (ik2_gpu_device.cu)
Profile p = gpu::pick(f, gpu::Preset::auto_pick, gpu::Overrides{});
int ctx = gpu::fit_ctx(f.vram_bytes, /*margin*/ 1u << 30, p.precision.kv);
```

## API

| Símbolo | Qué |
|---|---|
| `Facts` | el POD kernel-safe del device (nombre, cc, SMs, smem, L2, VRAM, versiones, y los `has_*`) |
| `Paths` | las 10 rutas de dispatch (attention, dense M1, MoE down nvfp4/mxfp8, MoE MMA, prefill GEMM, sliding prefill, gates router, L2 hints, PDL) |
| `Support` / `Preset` | `tested`/`untested`; `auto_pick`, `rtx_3090`, `rtx_4090`, `rtx_5090`, `none` |
| `Precision` | dense + expertos w13/w2 + KV + vision + EXL3 + las rutas |
| `Overrides` / `PathOverrides` | lo que el usuario puede forzar |
| `Profile` | el resultado de `pick()` |
| `CtxMode` / `CtxLimit` | `fixed` / `auto_fit` + los tokens |
| `VisionFormat` | `auto_pick`, `bf16`, `fp8`, `int8`, `int4` |
| `is_supported(...)` | las 5 sobrecargas (KV, dense, expert, vision, paths) |
| `unsupported_path_reason` | por qué un path no vale en esta GPU |
| `detect_preset` / `default_paths` / `build_preset` / `pick` | la política de perfiles |
| `fit_ctx` | los tokens de contexto que caben en la VRAM libre |
| `describe` / `format_cuda_version` / `l2_hints_*` | la texto del perfil y las razones de las L2 hints |
| `read(device)` | la query del device (en `ik2_gpu_device.cu`, necesita GPU) |

## Las reglas que codifica (verbatim de upstream)

- `is_supported(kv::Format)`: el formato no debe exigir FP8 por hardware salvo que la GPU lo tenga.
- `cluster_reduce` (attention / gates router) → clusters multi-CTA; `coop_grid` → cooperative launch; `block_scaled_120a` → sm_120a; `l2_hints=evict_first` → L2 evict-first; `pdl=on` → sm_90+.
- Los presets se detectan por cc + VRAM + nº de SMs (3090: sm_86, 20-28 GiB, 78-86 SMs; 4090: sm_89, 20-28 GiB, 120-136; 5090: sm_120, 28-36 GiB, 160-180).
- `pick()` lanza `std::invalid_argument` si un override pide algo que la GPU no soporta.

## Compilar y probar

```bash
g++ -std=c++20 -Wall -Wextra tests/ik2_gpu_test.cpp -o /tmp/ik2_gpu_test && /tmp/ik2_gpu_test
# o vía ctest (target ik2_gpu_test)
ctest --test-dir build -R ik2_gpu
```

## En la máquina con GPU

```bash
cmake --build build --target ik2_gpu_device && ./build/ik2_gpu_device 0
# o:
nvcc -std=c++20 -I src/ik2 src/ik2/ik2_gpu_device.cu -o /tmp/ik2_gpu_device && /tmp/ik2_gpu_device 0
```

Imprime los `Facts` que lee `read()`: el nombre, el cc, la VRAM, los SMs, el L2 y los `has_*`.

## Relación con el motor (coexiste, no sustituye)

El motor hace su propia query de device (inline en `ik2_main.cu`, macro `CU()`) y su propio dispatch. Este seam da el descriptor + la política; el motor puede adoptarlo opt-in. Ninguna fuente del motor incluye este header.

## Fuera de alcance (intencional)

- Los kernels de cada path: viven en el motor.
- `ModelConfig` completo: aquí solo `ModelShape` (q_heads, kv_heads, head_dim, full_visits), lo que el perfil usa.
- La comprobación de la EXL3 (`exl3_dense`): solo se propaga, no se valida.
