# Seams de Seppia — port a Inkling 2

Port de las **seis seams** del `DESIGN.md` de Seppia ([`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia/blob/main/DESIGN.md)), host-only y coexistentes con el motor.

## Qué es una seam

Seppia isolate seis contratos **sin NVCC** (`include/seppia/{gpu,kv,tier,draft,weights,edit}.h`) para que el motor pueda cambiar de implementación sin tocar el resto. Aquí se portan esas seis como headers host-only en `src/ik2/`, cada una con su test y su `add_test` de ctest.

Los contratos se tomaron de los **headers reales de upstream** (`include/seppia/*.h`) y de su implementación host (`src/gpu/profile.cpp`), no de la prosa del `DESIGN.md`: la prosa deja cosas sin fijar y porta mal los números.

## Las seis seams

| Seam | Header aquí | Contrato upstream | Test |
|---|---|---|---|
| `gpu` (§5.1) | `ik2_gpu.cuh` + `ik2_gpu_device.cu` | `gpu.h` / `gpu_facts.h` | `ik2_gpu_test` |
| `kv` (§5.2) | `ik2_kv.cuh` | `kv.h` | `ik2_kv_test` |
| `tier` (§5.3) | `ik2_tier.cuh` | `tier.h` | `ik2_tier_test` |
| `draft` (§5.4) | `ik2_drafter.cuh` (+ `ik2_dflash2.cuh` / `.cu`) | `draft.h` | `ik2_drafter_test`, `ik2_dflash2_test` |
| `weights` (§5.5) | `ik2_weights.cuh` | `weights.h` | `ik2_weights_test` |
| `edit` (§5.6) | `ik2_edit.cuh` | `edit.h` / `edit_visit.h` | `ik2_edit_test` |

Además, dos referencias host-only que no son seams pero cuyos contratos importan:

- `ik2_sealkv.cuh` — la compresión KV de [SealKV](https://arxiv.org/abs/2612.02036) (arXiv:2612.02036): el algoritmo (RHT, BMS, Viterbi CPTC) en host, con los kernels device pendientes de GPU. Test: `ik2_sealkv_test`.
- `ik2_dflash2.cuh` / `ik2_dflash2.cu` — el drafter [DFlash2](https://github.com/z-lab/dflash): la conv agrupada dinámica y el `CandidateSelector` fused (host + device). Test: `ik2_dflash2_test`; en GPU: el target `ik2_dflash2_device`.

## Contrato con el motor

**Ninguna fuente del motor incluye estos headers.** El comportamiento por defecto no cambia: el motor sigue con su propio `IK2_KV`, sus tipos `k::`, su reader GGUF, su drafter y su query de device. Los seams son un contrato alternative, verificable sin GPU, que el motor puede adoptar opt-in.

## Compilar y probar (sin GPU)

```bash
g++ -std=c++20 -Wall -Wextra tests/ik2_kv_test.cpp -o /tmp/ik2_kv_test && /tmp/ik2_kv_test
# o todos:
cmake -S . -B build && cmake --build build && ctest --test-dir build -R "ik2_"
```

Los targets host no necesitan CUDA: `cmake -S . -B build` configura la rama CUDA si hay `nvcc`, pero los tests de las seams son C++ puro y se compilan igual en la rama no-CUDA.

## En la máquina con GPU

Dos probes validan el lado device contra la referencia host, sin necesitar los pesos del modelo:

```bash
cmake --build build --target ik2_gpu_device && ./build/ik2_gpu_device 0
cmake --build build --target ik2_dflash2_device && ./build/ik2_dflash2_device 0
```

- `ik2_gpu_device` imprime los `Facts` que `read()` lee del device.
- `ik2_dflash2_device` compara los kernels de la conv y del selector fused contra la referencia host de `ik2_dflash2.cuh` (sale con 0 si coinciden).

## El fork `timoncool/seppia`

El fork está **21 commits adelante y 76 detrás** de upstream (diverged): no lo sustituye, lo extiende. Lo único que toca un seam es **`weights.h`**: añade siete formatos IQ para los expertos MoE (`iq1_s`, `iq1_m`, `iq2_xxs`, `iq2_xs`, `iq2_s`, `iq3_xxs`, `iq3_s`) con su geometría exacta. El seam `weights` de aquí incluye esos siete.

El resto de los cambios del fork (formatos IQ en los kernels, el fast path int8 dp4a, el `logit_bias`, los LoRA, el Viterbi B=2, la compatibilidad MSVC/CUDA 13.5) son **cambios de motor**, no de seam: no entran aquí.
