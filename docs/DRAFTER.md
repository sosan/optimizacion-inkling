# Seam `drafter` — drafter especulativo (port de Seppia)

Port del seam `draft` de **Seppia** ([`include/seppia/draft.h`](https://github.com/sfumato-ai/seppia/blob/main/include/seppia/draft.h), `DESIGN.md` §5.4 Drafter): el contrato host-only — `Kind`, `Mode`, `Settings`, `Proposal`, `SharedWeights`, `RoundBinding` — con los invariantes. Sin llamadas CUDA.

## Qué es

Upstream tiene seis drafters: `none`, `dspark`, `dflash2`, `mtp`, `suffix`, `hybrid`. El drafter device (propose/advance/note_prompt) vive en el motor (`src/ik2/ik2_draft.{hpp,cu}`).

```cpp
#include "ik2_drafter.cuh"
using namespace ik2::drafter;

Kind k = drafter::kind_from_env(getenv);       // IK2_DRAFT
Settings s = drafter::settings_from_env(getenv); // IK2_DRAFT_WIDTH
Drafter* d = drafter::make(k, s);                // nullptr para none y para los device kinds
```

## API

| Símbolo | Qué |
|---|---|
| `Kind` / `k_kind_names` / `name_of` / `parse` | los seis drafters |
| `Mode` | `distribution` / `greedy_only` |
| `Settings` | `min_confidence` (0.8) + su flag, `weights_path`, `shortlist_path`, `suffix_corpus_path`, `max_tokens` (7) + su flag, `weight_format` |
| `Proposal` | `mode`, `tokens_dev`, `logits_dev`, `confidences_dev`, `count_dev`, `logits_stride_elems`, `max_tokens`, `host_count` (**-1** = lo decide el device), `sparse_ids_dev`/`sparse_probs_dev`/`sparse_stride_elems`/`sparse_k_elems`, `tree_spec_dev` |
| `proposal_invariants_ok` | el stride de logits múltiplo de 4 y ≥ `max_tokens`; `host_count == -1` o dentro de `[0, max_tokens]` |
| `SharedWeights` | `embed`/`unembed` (un `weights::Dense`), `embed_norm_dev`, `valid_vocab_size`, `embed_on_host` |
| `RoundBinding` | los anchos verificados de la ronda y sus contadores de device (`k_max_round_widths` = 4) |
| `kind_available_host` / `make` / `kind_from_env` / `settings_from_env` / `adapt_from_env` | la parte host |

## Compilar y probar

```bash
g++ -std=c++20 -Wall -Wextra tests/ik2_drafter_test.cpp -o /tmp/ik2_drafter_test && /tmp/ik2_drafter_test
# o vía ctest (target ik2_drafter_test)
ctest --test-dir build -R ik2_drafter
```

## Relación con el motor (coexiste, no sustituye)

El motor ya tiene su drafter (`src/ik2/ik2_draft.{hpp,cu}`, DSpark de 3 capas) y las envs `IK2_DRAFT*`. Este seam no cambia ese camino: da el contrato POD como decisión host-side standalone. Namespace `ik2::drafter` (distinto del `ik2::draft` del motor) para coexistir.

## DFlash2

El drafter `dflash2` ([z-lab/dflash](https://github.com/z-lab/dflash), block diffusion) tiene su propia pieza aquí: [`ik2_dflash2.cuh` / `ik2_dflash2.cu`](DFLASH2.md), con la conv agrupada dinámica y el `CandidateSelector` fused (host + device).

## Fuera de alcance (intencional)

- `propose`/`advance`/`note_prompt`/`finish_round` device: requieren GPU + pesos; el motor ya los tiene.
- El árbol (sparse / tree spec): el contrato los lleva, la implementación es device-side.
- `fingerprint_hash`: lo compute el device; host-side queda en 0.
