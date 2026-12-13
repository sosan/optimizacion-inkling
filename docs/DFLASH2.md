# DFlash2 — drafter por difusión de bloques (port de z-lab/dflash)

Port de **DFlash2** ([z-lab/dflash](https://github.com/z-lab/dflash), "Block Diffusion for Flash Speculative Decoding"), el drafter que Seppia llama `dflash2` (`src/models/common/dflash2.{h,cpp}`; `DESIGN.md` §5.4 lista `dflash2`/`mtp`/`Dspark`/`SuffixIndex`/`hybrid`/`none`).

DFlash2 **DRAFTa un bloque** de `block_size` posiciones (16 por defecto) con un modelo de difusión: los hidden del drafter se condicionan a los hidden del target (recogidos de `target_layer_ids`) y el bloque se llena con un mask token.

## Qué hay aquí

| Archivo | Qué | ¿GPU? |
|---|---|---|
| `src/ik2/ik2_dflash2.cuh` | Contrato host-only: hiperparámetros, plan del propose, y la **matemática de referencia** de las dos piezas device | No |
| `src/ik2/ik2_dflash2.cu` | Los **kernels device** + un probe que los valida contra la referencia en hardware real | Sí |
| `tests/ik2_dflash2_test.cpp` | Tests host-only de la referencia | No |

Las dos piezas device:

1. **`GroupedDynamicCausalConv`** — conv causal **agrupado** con kernel parcialmente dinámico (`base_kernel` estático + `kernel_projection` por token y por grupo). Envuelve la attention y el MLP del drafter ("prepare" antes, "finish" después).
2. **`CandidateSelector` fused** — elige uno de los `top_k` candidatos por posición; **el pick de la posición t es el predecessor de t+1**, así que la selección es secuencial: por eso va fused en un solo kernel.

## La conv, en fórmula

```
out[b][t][h] = sum_{o < min(K, t+1)} ( base[o][h] + dyn[b][t][o][g(h)] ) * hidden[b][t-o][h]
```

con `g(h) = h / group_size` el grupo del canal `h`. Es causal: `t - o < 0` no aporta nada. El término dinámico depende solo del **grupo** (no del canal dentro del grupo), que es lo que hace `dynamic` una corrección por grupo y no por canal.

## El selector fused

```
score(b,t,k) = unary[b][t] + sum_r ( pred_cb[pred_token][r] * hidden_proj[b][t][r] ) * succ_cb[cand[b][t][k]][r]
pick(b,t)    = cand[b][t][argmax_k score(b,t,k)]      (greedy)
pred_token   = pick(b,t)                              (el predecessor de t+1)
```

`pred_cb` y `succ_cb` son tablas `(vocab_size, rank)`; el predecessor arranca en el *anchor* de cada secuencia.

## Compilar y probar

```bash
# la referencia host-only (sin GPU)
g++ -std=c++20 -Wall -Wextra tests/ik2_dflash2_test.cpp -o /tmp/ik2_dflash2_test && /tmp/ik2_dflash2_test
# o vía ctest (target ik2_dflash2_test)
ctest --test-dir build -R ik2_dflash2
```

## En la máquina con GPU

El probe compila los kernels y los **valida contra la referencia host** (sin el checkpoint del drafter, sin pesos):

```bash
# con CMake (rama CUDA):
cmake -S . -B build && cmake --build build --target ik2_dflash2_device
./build/ik2_dflash2_device 0
# o directo:
nvcc -std=c++20 -O2 -I src/ik2 src/ik2/ik2_dflash2.cu -o /tmp/ik2_dflash2_device && /tmp/ik2_dflash2_device
```

Salida esperada:

```
conv: max |device - reference| = < 1e-4
selector: 0 / 34 positions differ from the reference
ik2_dflash2_device: device kernels match the host reference
```

Sale con código 0 si todo coincide, 1 si hay discrepancia.

## Relación con el motor (coexiste, no sustituye)

- El motor tiene su propio drafter (`src/ik2/ik2_draft.{hpp,cu}`, DSpark de 3 capas) y ya referencia DFlash como modelo a seguir (`ik2_draft.hpp:2` menciona `dflash.py` de SGLang). Este port **no** cambia ese camino.
- El modelo de difusión completo (attention/MLP/RMSNorm/RoPE del drafter) reutiliza los kernels del motor; aquí solo se implementan las dos piezas que DFlash2 añade y que el motor no tiene.
- Ninguna fuente del motor incluye `ik2_dflash2.cuh`; el comportamiento por defecto no cambia.

## Mapeo a z-lab/dflash

| z-lab/dflash | Aquí |
|---|---|
| `build_target_layer_ids()` | `build_target_layer_ids()` (+ `round_half_even`, porque Python redondea a par) |
| `_grouped_dynamic_convolve()` | `grouped_dynamic_convolve()` (referencia) y `dflash2_grouped_dynamic_conv_kernel` (device) |
| `GroupedDynamicCausalConv.prepare/finish` | `reshape_dynamic_kernel()` + `project_kernel()` + la conv |
| `CandidateSelector.select` | `selector_run()` (referencia) y `dflash2_fused_selector_kernel` (device) |
| `CandidateSelector` codebooks | `pred_table` / `succ_table` `(vocab_size, rank)` |

## Fuera de alcance (intencional)

- El **modelo de difusión** (sus capas, el `GroupedDynamicCausalConv` ya sí, pero no la attention/MLP/RoPE del drafter): son los kernels del motor; aquí solo la conv y el selector.
- El muestreo por distribución en device: el kernel hace el pick greedy (temperatura 0), que es el modo por defecto; el muestreo queda en host (`ik2::drafter::sample_index`).
- El `kernel_projection` (GEMM): lo hace el GEMM del motor; la referencia host lo implementa solo para validar.
- Cargar el checkpoint `RadixArk/Qwen4-35B-A3B-Dflash2` (754 MB) y los pesos del drafter: eso es integración en el motor, requiere GPU + pesos.
