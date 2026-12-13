# Seam `edit` — edits de activación (port de Seppia)

Port del seam `edit` de **Seppia** ([`include/seppia/{edit,edit_visit}.h`](https://github.com/sfumato-ai/seppia/blob/main/include/seppia/edit.h), `DESIGN.md` §5.6 Activation Edits): los vectores de control (steering / ablation), el plan por visita y el cargador host de los ficheros de control. Sin llamadas CUDA.

## Qué es

El seam edita las **activaciones** del modelo durante el forward (vectores de steering y ablaciones), no los pesos. Upstream:

- `AblationKind`: `none`, `plain`, `gated`, `detected`.
- `Visit`: el POD que los kernels leen (los punteros de ablation, el vector de steer y su alpha). Máximo 40 bytes.
- `Kind`: `none`, `ablation`, `steer`, `combined`.
- `Settings`: las rutas del fichero de ablation / steer, la escala del steer, los vectores de control extra y el rango de capas.
- `Plan`: lo que produce una carga — el kind, un hash y las listas de visitas de attention y MLP.

## El esquema en disco

El fichero `--steer FILE` es un **safetensors** con (opcionalmente):

| Tensor | Forma | Tipo |
|---|---|---|
| `attn_vecs` | `[n_capas, hidden]` | F32 o BF16 |
| `attn_alpha` | `[n_capas]` | F32 o BF16 |
| `mlp_vecs` | `[n_capas, hidden]` | F32 o BF16 |
| `mlp_alpha` | `[n_capas]` | F32 o BF16 |

La semántica (verbatim del `DESIGN.md`):

- el alpha efectivo de un vector es `file_alpha[v] * steer_scale`;
- un alpha efectivo cero deja el vector **sin asignar** (`steer_vec == nullptr`), así que la visita queda inactiva;
- un plan cuyas visitas están todas inactivas normaliza su kind a `Kind::none`.

```cpp
#include "ik2_edit.cuh"
using namespace ik2::edit;

Settings s;
s.steer_scale = 0.5f;
LoadedPlan loaded;
if (load_steer_file("steer.safetensors", s, loaded)) {
    // loaded.plan.kind == Kind::steer
    // loaded.plan.attn[i].steer_alpha, .steer_vec
}
```

## API

| Símbolo | Qué |
|---|---|
| `AblationKind` | `none` / `plain` / `gated` / `detected` |
| `Visit` | el POD por visita (`has_ablation`, `has_steer`, `is_active`) |
| `Kind` / `k_kind_names` / `name_of` | el kind del plan |
| `ControlVector` | `{path, scale}` |
| `Settings` | ablation / steer / escala / vectores extra / rango de capas |
| `Plan` | `kind`, `hash`, `attn`, `mlp`, `is_active()`, `attn_at(i)`, `mlp_at(i)` |
| `SafeTensors` / `parse_safetensors` | el lector del formato safetensors (header JSON + blob) |
| `tensor_as_f32` / `tensor_as_f32_1d` | un tensor a floats (F32 / BF16 / F16) |
| `build_steer_plan` / `load_steer_file` | el plan de un fichero de steer |

## Compilar y probar

```bash
g++ -std=c++20 -Wall -Wextra tests/ik2_edit_test.cpp -o /tmp/ik2_edit_test && /tmp/ik2_edit_test
# o vía ctest (target ik2_edit_test)
ctest --test-dir build -R ik2_edit
```

## Relación con el motor (coexiste, no sustituye)

El motor no tiene edits de activación; este seam es la referencia del contrato (y un lector de safetensors host-only utilizable). Ninguna fuente del motor incluye este header.

## Fuera de alcance (intencional)

- Los kernels que aplican las visitas: viven en el engine de upstream; en el motor habría que añadirlos.
- Los ficheros de ablation (el motor solo trae el de steer): el esquema es el mismo, pero upstream los carga aparte.
- El `device_owner` de upstream's `Plan` (el puntero de device que mantiene vivos los vectores): aquí los vectores viven en el `LoadedPlan` (host).
