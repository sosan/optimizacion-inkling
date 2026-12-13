# Seam `tier` — tier de almacenamiento KV (port de Seppia)

Port del seam `tier` de **Seppia** ([`include/seppia/tier.h`](https://github.com/sfumato-ai/seppia/blob/main/include/seppia/tier.h), `DESIGN.md` §5.3 KV Storage Tier): el store de **conversaciones aparcadas** — el KV de una conversación terminada se queda en RAM de host (y opcionalmente en disco) para que una petición posterior pueda retomarla desde su prefijo. Sin llamadas CUDA.

> Ojo: este header también trae `ExpertStore`, que **no** es el seam: es la residencia de expertos MoE del motor (host slab / VRAM / disco). El seam es `ParkStore`.

## Qué es

```cpp
#include "ik2_tier.cuh"
using namespace ik2::tier;

Settings settings;
settings.host_mode = HostMode::auto_size;
settings.min_park_tokens = 256;

Fingerprint fp;                     // el modelo / la política / los edits / el drafter
ParkStore store(settings, fp);

Entry e;
e.tokens = { /* los tokens de la conversación */ };
const uint64_t id = store.park(e, payload);

auto m = store.find_prefix(prompt, /*min_tokens*/ 32);
if (m) { /* la entrada m->id es un prefijo de prompt, con m->matched_tokens tokens */ }
```

## API

| Símbolo | Qué |
|---|---|
| `StoreKind` | `host_ram` / `disk` / `host_and_disk` |
| `Location` | dónde vive una entrada: `host_ram` / `disk` |
| `HostMode` | `auto_size` / `fixed_bytes` / `disabled` |
| `Fingerprint` | `model_hash`, `policy_hash`, `edit_hash`, `drafter_hash`, `kv_format`, `layout_version` (=3) + `serialize()` (campo a campo) |
| `Entry` | `tokens`, `drafter_context`, `runtime_metadata`, `warmed_prefix` |
| `Meta` | `id`, `entry`, `payload_bytes`, `resident` |
| `PrefixMatch` | `id`, `matched_tokens`, `resident` |
| `Usage` / `Stats` | `slots_used`/`used_bytes`/`budget_bytes` por tier |
| `Settings` | `host_mode`, `host_budget_bytes`, `disk_dir`, `disk_budget_bytes`, `min_park_tokens` (=256) |
| `k_default_disk_budget_bytes` | 16 GiB |
| `ParkStore` | el store host: `kind()`, `park()`, `find_prefix()`, `meta()`, `restore_bytes()`, `remove()`, `clear()`, `stats()` |

## Las reglas que codifica

- **Superseding por prefijo estricto completo**: aparcar una entrada que *extiende* a otra ya aparcada elimina a la anterior (solo si es un prefijo estricto).
- **`find_prefix`** devuelve la entrada aparcada **más larga** que sea prefijo del prompt, con su número de tokens casados.
- **`min_park_tokens`**: una entrada más corta no se aparca.
- **`Fingerprint`**: serializado campo a campo (los cuatro hashes, el formato KV y la versión del layout); dos huellas iguales ⇔ mismas entradas serializadas.

## Compilar y probar

```bash
g++ -std=c++20 -Wall -Wextra tests/ik2_tier_test.cpp -o /tmp/ik2_tier_test && /tmp/ik2_tier_test
# o vía ctest (target ik2_tier_test)
ctest --test-dir build -R ik2_tier
```

## Relación con el motor (coexiste, no sustituye)

El motor tiene su propio parking (`IK2_SLOT_KEEP`/`Park`/`park_live`) para las conversaciones. Este seam describe el contrato de upstream y da la parte host (entradas, prefijo, contabilidad). `ExpertStore` (la otra clase del header) sí es una pieza del motor, y su test la cubre.

## Fuera de alcance (intencional)

- Los spans de device que un `park`/`restore` mueve y el fence `cuda::Event` por entrada: son device-side (el engine).
- El slab pinned con hugepages de 2 MiB y el allocador first-fit: son la implementación device-side de upstream (`src/tier/slab.{h,cpp}`); aquí está el contrato y la parte host.
- El tier de disco por ficheros NVMe: `ParkStore` mantiene las entradas en RAM; el volcado a disco (y el `disk_dir`) queda para la implementación device-side.
