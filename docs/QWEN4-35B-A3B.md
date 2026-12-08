# Qwen4-35B-A3B cuantizado (rama `pr/qwen4-35b-a3b`)

Objetivo: arrancar **Qwen4-35B-A3B** (`Qwen/Qwen4-35B-A3B`, publicado 2026-12-03) con un GGUF cuantizado de forma
eficiente en las GPUs de esta máquina (sm_89 24 GB, sm_120 32 GB), por el mismo path Qwen (`qwen4exp`) que
CYBER-FROST-3.8.

## Hechos del GGUF (leídos del header de `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M)

- `general.architecture = qwen4exp` (el único arch que el motor Qwen acepta).
- `block_count = 41` (40 capas + 1 bloque MTP, `nextn_predict_layers = 1`), `context_length = 1048576`.
- `embedding_length = 2048`, `attention.head_count = 16`, `head_count_kv = 2`, `key_length = value_length = 256`.
- MoE: `expert_count = 256`, `expert_used_count = 8`, `expert_feed_forward_length = 512`,
  `expert_shared_feed_forward_length = 512`.
- Híbrido: `attention.recurrent_layers` (41 entradas) marca GDN (linear attention) cada 3 de 4; las de atención
  completa llevan QSA. `ssm.*`: state 128, group 16, rank 32, inner 4096, conv 4.
- PLE (n-gram) en la capa 2, MTP 1 capa, visión (mmproj aparte), vocab 248320,
  `rope.dimension_sections = [11, 11, 10, 0]`, `rope.freq_base = 1e7`.
- Sampling de la card (`generation_config.json`): temperature 1.0, top_p 0.95, top_k 20; eos `[248046, 248044]`.

## Quants y VRAM (tamaños reales de Hugging Face)

| Quant | Repo | Tamaño | sm_89 24 GB | sm_120 32 GB |
|---|---|---|---|---|
| UD-IQ2_XS | unsloth (2 shards, 12.95+11.52 GB) | 24.5 GB | **sí** (justo; expertos a RAM) | sí |
| IQ2_XS | bartowski (1 archivo) | 23.6 GB | **sí** (justo) | sí |
| UD-IQ3_S | unsloth (2 shards) | 29.8 GB | no | **sí** |
| UD-Q4_K_S | unsloth (2 shards) | 34.2 GB | no | sí (justo) |
| UD-Q4_K_M | unsloth (2 shards) | 35.2 GB | no | no (>32 GiB) |
| Q8_0 | unsloth (2 shards) | 60.0 GB | no | no |

El segundo shard de 11.5 GB es común a todos los UD de unsloth. Con 24 GB la carga útil queda en ~22.8 GiB, así
que los expertos que no caben en VRAM van a RAM (`INKLING-CUSTOM-ENGINE_EXPERT_RAM_GB`, ver el config de ejemplo).
Recomendación: **UD-IQ2_XS en sm_89**, **UD-IQ3_S en sm_120**.

## Estado del motor (lo que bloquea arrancar hoy)

El engine que sirve `qwen4exp` es el de `local/` (binario `maya`); la raíz del fork solo compila ik2 (`inkling2`,
D=128) y no sirve qwen4exp. Ese engine está especializado a las dims de Qwen3.8-Flash-Next; los sitios con la
geometría fija que hay que generalizar a las del GGUF (41/2048/16/2/256/8, head_dim 256, FF 512):

- `local/include/strata/artifact/gguf_reader.hpp` — `Qwen4ExpGuard` con defaults 48/2560/24/2; llamado con defaults
  en `local/src/artifact/gguf_reader.cpp:57`, `local/src/core/native_dense.cpp:93`, `local/src/core/native_head.cpp:30`.
- `local/include/strata/core/layout.hpp` — `ModelGeometry` con `n_embd = 2560`, `n_layers = 48`, `n_ff = 640`,
  ssm/qsa hardcodeados; en `local/src/program/generate.cpp:5424` se construye con defaults y solo la forma MoE se
  lee del GGUF (`generate.cpp:5446`).
- `local/include/strata/kernels/ngram.hpp` — `NG_N_EMBD = 2560`, `PLE_HEAD_DIM = 160`, `NGRAM_SIZE = 3`,
  `HEADS_PER_NGRAM = 8`.
- `local/include/strata/kernels/native_ple_postops.hpp` — "embd=2560, streams=4, history=9".
- `local/include/strata/kernels/cpu/expert.hpp` — `H = 2560`, `FF = 640`; `cpu/native_expert.hpp` —
  `kNativeActBytes`/`kNativeHBytes` medidos para 2560/640.
- `local/include/strata/core/expert_source.hpp` — `H = 2560`, `FF = 640`, `BLOB` fijo.
- `local/src/ik2/ik2_main.cu:5539` — offsets fijos de un buffer (2560) en la ruta de expertos.

La ruta ik2 de la raíz lee sus dims del GGUF (`ik2_main.cu:6196+`, prefijo `inkling2.`) pero exige `D == 128`
(`ik2_main.cu:6234`); Qwen4-35B-A3B tiene `key_length = 256`, así que ik2 no sirve para este modelo sin portar
los kernels de atención a D=256.

## Cambios de esta rama (lado repo)

- `include/strata/artifact/gguf_reader.hpp`: perfiles nombrados en `Qwen4ExpGuard` —
  `qwen3_8_flash_next()` (el default, sin cambio) y `qwen4_35b_a3b()` (41/2048/256/8/16/2; `block_count` incluye
  el bloque MTP, el check ya lo permite vía `nextn_predict_layers`).
- `tools/inkling_custom_engine_quants.py`: family nueva `"qwen4"` — modelo `Qwen4-35B-A3B`, defaults de sampling de
  su card, quants `ud-iq2_xs` / `ud-iq3_s` / `ud-q4_k_s` / `ud-q4_k_m` / `q8_0`, ids `QWEN4_IDS`,
  `resolve`/`family_of`/`config_key`/`config_stem`.
- `serve/models.py`: `"qwen4"` tratado como `"qwen"` en keys, contextos, KV, MTP, draft turbo (mismo engine path).
- `docs/config/qwen4-35b-a3b-ud-iq2_xs.json`: config de ejemplo (24 GB).

## Estado del port del engine (rama `pr/qwen4-35b-a3b`)

Slice 1 hecho: el set qwen4exp dormido de `include/strata/kernels/` ya está cableado al build principal —
`src/ik2/ik2_qwen4.cuh` lo incluye todo y `src/ik2/ik2_qwen4.cu` (nuevo TU en `CMakeLists.txt` y
`engine-inkling-custom/CMakeLists.txt`) lo compila dentro de `inkling-custom-engine`. Lee la geometría completa
de las claves `qwen4exp.*` del GGUF (`load_dims`) y elige el perfil del guard por `general.name`
(`guard_for`: Qwen4-35B-A3B → `qwen4_35b_a3b()`). `ik2_main.cu` detecta `general.architecture == qwen4exp`,
imprime el resumen y rechaza con mensaje preciso hasta que llegue el compute path.

Pendiente (siguiente slice):

1. Compute path sobre esos headers: GDN/QSA/PLE/HC/MoE con las dims del GGUF (los sitios hardcodeados de
   `local/` de arriba son la lista de trabajo; en la raíz los constexpr equivalentes están en
   `include/strata/kernels/ngram.hpp`, `native_ple_postops.hpp`, `cpu/expert.hpp`, `core/expert_source.hpp`).
2. MTP drafter desde el bloque NextN (`tools/mtp_from_gguf.py`, como CYBER-FROST); visión opcional con el mmproj.
3. Validación en CI (CUDA Linux/Windows sm_89/sm_120, HIP) y en la GPU del owner antes de release.

Nada de esto se sube a GitHub sin permiso explícito.

## Slice 2: engine `strata-q4-lite` vendorizado (q4_lite geometry, no ik2)

El compute path de ik2 exige `D == 128` y Qwen4-35B-A3B tiene `key_length = 256`, así que en vez de
generalizar ik2 se vendoriza el engine `q4_lite` (MIT, licencia en `engine/LICENSE`) que ya corre
`qwen4exp` de forma nativa (GDN/QSA/PLE/HC/MoE 256 expertos/MTP):

- `engine/`: árbol del engine vendorizado a revisión fija, con el stack CUDA consolidado para
  Qwen4-35B-A3B en sm_75/86/89/120 (prefill, drafter DFlash2, decode Wide-64 y UBTree; gates por arch
  y tests de paridad por `STRATA_EMULATE_CC`). Slice 2b.
- `tools/qwen4/`: tools de conversión y packing (`qwen4_split_gguf.py`, `iq_pack.py`, `make_profile.py`,
  `qwen4_mtp_rt.py`, `dflash2_pack.py`, …) con sus tests (`test_make_profile.py`, `test_qwen4_mtp_rt.py`, verdes).
- `.github/workflows/build-strata-q4lite-linux.yml`: CI del engine q4_lite (push a `pr/**` con cambios en
  `engine/**`, o `workflow_dispatch` con `cuda_arch`).

### Build (CUDA, tu sm_89 / sm_120)

```sh
cmake -S engine/src/q4lite -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release -DQ4LITE_CUDA_ARCH="89;120"
cmake --build build-q4lite --target strata-q4-lite -j "$(nproc)"
```

### Conversión del GGUF unsloth (trunk 40 bloques + pack; el PLE de 11.5 GB queda en el shard 2)

```sh
python3 tools/qwen4/qwen4_split_gguf.py --gguf Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --out qwen4-35b-a3b-trunk40.gguf
python3 tools/qwen4/iq_pack.py --gguf qwen4-35b-a3b-trunk40.gguf --out pack-trunk40 --compat-bf16
python3 tools/qwen4/make_profile.py --no-base --n-layer 40 --n-expert 256 --out pack-trunk40/expert-profile.bin
```

(`--n-layer 40 --n-expert 256` es la shape de Qwen4-35B-A3B; el default 48x512 es de Flash-Next.)

### Lanzamiento (API OpenAI-compatible propia del engine; el proxy `serve/` de ik2 no aplica aquí)

```sh
./build-q4lite/strata-q4-lite --serve --pack pack-trunk40 \
  --native qwen4-35b-a3b-trunk40.gguf --native-dense-gguf qwen4-35b-a3b-trunk40.gguf \
  --ple-gguf Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf \
  --expert-profile pack-trunk40/expert-profile.bin --expert-cache auto \
  --prefill 4096 --max-context 131072 --kv fp16 --spec 4 --spec-min-p 0.5
```

VRAM: UD-IQ2_XS 23.6 GB (sm_89 24 GB, justo) / UD-IQ3_S 29.8 GB o UD-Q4_K_S 34.2 GB (sm_120 32 GB con
`--kv int8` y expert-cache parcial).

Pendiente: validación real en GPU (sm_89/sm_120) de los binarios CI.

## Compresión de contexto (pr/billion-context, mergeada)

El proxy `serve/` ya va delante del engine qwen4 (`build/maya`): `serve/context_compress.py` inyecta las
herramientas `compress` / `decompress` / `search_context` / `acp_status` en las tres APIs
(`/v1/chat/completions`, `/v1/responses`, `/v1/messages`), pliega rangos viejos del historial en
resúmenes (generados con el mismo engine entre rondas de tools) y reenvía el prompt reconstruido —
el engine solo ve tokens. Estado por sesión persistido en disco (`INKLING_CONTEXT_COMPRESS_DIR`,
por defecto `$XDG_STATE_HOME/inkling-custom-engine/context-sessions`).

Activado para este modelo en `docs/config/qwen4-35b-a3b-ud-iq2_xs.json` vía
`"env": {"INKLING_CONTEXT_COMPRESS": "1"}` (el server lo aplica a su proceso desde `SERVER_ENV`;
también vale por request con `"strata_context_compress": true`). Tunables `INKLING_CC_*`
(nudge, reserve, preflight, protección) también desde el `env` del config. Detalles:
`docs/CONTEXT-COMPRESS.md`.

## Slice 3: GDN batch chunking configurable (arch-agnostic)

- `engine/include/strata/kernels/verify_kernels.hpp`: `GdnGroups` pasa de 8 a `kGdnGroupsMax = 16` grupos por launch.
- `engine/src/kernels/cuda/verify_kernels.cu`: chequeos `groups.n > kGdnGroupsMax`; `gdn_step_norm_groups_q8`
  selecciona kernel por `commit` (con xq_out) y valida `commit && !keep[i]`; el avance de `xq` pasa a `if constexpr (Q)`.
- `engine/src/core/verify.cpp`: `batch_gdn_groups_max()` (env `STRATA_BATCH_GDN_GROUPS_MAX`, default 8, tope 16);
  el window de verify trocea los slot-runs en chunks de ese tamaño en vez de caer a recurrencia por slot cuando
  hay más de 8. El 0-ULP skip de dflash2 y el guard residual pre-PLE ya venían con el stack consolidado (slice 2b).

El window de batch en sí es compile-time (`STRATA_WINDOW_MAX_T=64` en el build W64), no hace falta knob runtime.
