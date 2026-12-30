# qwen4exp: el compute path

La ruta `qwen4exp` (Qwen4-35B-A3B) estaba en **Slice 1**: las cabeceras de kernels cableadas en
`src/ik2/ik2_qwen4.cuh`, la geometría leída del GGUF, y un `die()` en `ik2_main.cu:6196` que decía
*"the compute path is the next slice"*.

Esta es la Etapa 1: **los kernels ya no están dormidos** y **la semántica de la capa GDN está fijada por un
test que corre sin GPU**.

## Qué aterrizó

| Pieza | Dónde | Estado |
|---|---|---|
| Los kernels CUDA de Strata | `src/kernels/cuda/{gdn,qsa,elementwise,bf16_gemv}.cu` | Traídos del árbol `engine/`. Antes solo existían las **declaraciones** (`include/strata/kernels/*.hpp`): las cabeceras estaban cableadas sin nada detrás. |
| La capa GDN a nivel de modelo | `src/ik2/ik2_qwen4_gdn.{cuh,cu}` | La secuencia de los kernels del Strata: conv → SiLU → split → l2_norm → escala → gates → recurrencia → norma de cierre. |
| La semántica de la capa GDN | `src/ik2/ik2_qwen4_gdn_ref.cuh` | La misma aritmética en C++ plano: el **ground truth** contra el que se comprueba el CUDA. |
| El test | `tests/ik2_qwen4_gdn_test.cpp` | 10 grupos de propiedades, host-only, corre bajo `ctest`. |

## La capa GDN, y por qué su orden es el contrato

La especificación es `ref/gdn.py::gdn_decode` (transcrita por `strata/core/layer.cpp::gdn_layer`):

```
qkv  = attn_qkv.weight @ x          (2*h_k*S + h_v*S valores: q | k | v)
conv -> SiLU                         (SiLU sobre TODA la salida de la conv, ANTES del split)
q,k  = l2_norm                       (v NO se normaliza)
q    = q / sqrt(S)                   (el 1/sqrt(S) va DESPUÉS de la norma, y solo sobre q)
beta = sigmoid(ssm_beta.weight @ x)
gate = softplus(ssm_alpha.weight @ x + dt) * ssm_a
o    = step(state, q, k, v, gate, beta)
z    = attn_gate.weight @ x
y    = rms_norm(o) * ssm_norm * sigmoid(z)
out  = ssm_out.weight @ y
```

Cuatro cosas de ese orden producen un número plausible si se leen mal, y el test las fija una a una:

- **SiLU antes del split**, sobre toda la salida de la conv (no solo q y k).
- **v no se normaliza**: la `l2_norm` corre sobre q y k (dos tramos de `h_k` cabezas), no sobre las `h_v` de v.
- **el `1/sqrt(S)` va sobre q solo y después de la norma**.
- **la puerta de salida es una SIGMOID**, no una SiLU (qwen3.5 usaba SiLU; este artefacto no).

Y tres detalles de layout, que son igual de silenciosos si se mezclan:

- **el estado es (S, h_v, S)**, no (S, S, h_v) del referencial: `state[(i * h_v + h) * S + j]`.
- **el estado de la conv es channel-major**: `conv_state[c * (d_conv - 1) + i]`, el más viejo primero.
- **el apareamiento de cabezas es MODULO** (`h % h_k`), no entrelazado (`h / (h_v / h_k)`). El interruptor
  existe (`strata/kernels/gdn_pairing.hpp`) pero el modo agrupado solo se activa para el target `q4lite`,
  no para la ruta GGUF.

Además: **la decaencia se aplica ANTES de la actualización de rango 1**, y las dos normas **acumulan en
double** (porque `ref/gdn.py` las calcula en float64 y luego castea: imitar su precisión es parte de la
transcripción).

## El test

`tests/ik2_qwen4_gdn_test.cpp` no comprueba que la salida sea finita: cada aserción distingue la lectura
correcta de la plausible. Por ejemplo, para la decaencia:

```
gate = -1e30  ->  exp(gate) = 0  ->  el estado se olvida por completo
con la decaencia primero:  o = v,  y el estado queda k*d
con la decaencia después:  o = 0
```

Y para el apareamiento, con `h_k = 2, h_v = 4`: la cabeza de valor 2 se empareja con la cabeza 0 (modulo) o
con la 1 (entrelazado); el test usa dos dot products distintos para que solo uno dé el número esperado.

## Las proyecciones (Etapa 2, punto 1)

`src/ik2/ik2_qwen4_proj.{cuh,cu}`: las cinco matrices que leen el residual, y la sexta que cierra la capa.

| Peso | Tipo | Forma | Se proyecta sobre |
|---|---|---|---|
| `attn_qkv.weight` | FP16 | `[conv_channels, n_embd]` | la imagen FP16 de la activacion |
| `attn_gate.weight` | FP16 | `[value_dim, n_embd]` | la imagen FP16 de la activacion |
| `ssm_out.weight` | FP16 | `[n_embd, value_dim]` | la imagen FP16 de `y` |
| `ssm_alpha.weight` | BF16 | `[h_v, n_embd]` | la activacion **F32** |
| `ssm_beta.weight` | BF16 | `[h_v, n_embd]` | la activacion **F32** |

Las tres densas son `cublasGemmEx` (el `gemm16` del motor, movido a `ik2::k::gemm16` con el handle como
parametro); las dos BF16 son el `bf16_gemv_fp32_mmvf` de Strata, que es el contrato fijado por llama.cpp: **la
activacion no se redondea, solo el peso es BF16**.

El riesgo de esta pieza no es la aritmetica (un GEMV es un GEMV) sino el **LAYOUT**: un peso en `[out][in]` y
uno en `[in][out]` tienen las mismas formas y valores distintos, y el equivocado da un numero plausible. Por
eso `src/ik2/ik2_qwen4_proj_ref.cuh` escribe el layout de forma explicita y el test lo fija (compara las dos
lecturas y exige que den numeros distintos).

`ik2_qwen4_proj_device` es el probe: valida los cinco productos contra la referencia del host con pesos
sinteticos, sin modelo.

## La Etapa 2: puntos 2-5

1. ~~**Las proyecciones.**~~ **Hecho** (arriba).
2. ~~**El binding y la clasificación de capas.**~~ **Hecho**: `src/ik2/ik2_qwen4_geom.{cuh,cpp}` (la geometría
   leída del GGUF, con sus formas **derivadas**) y `src/ik2/ik2_qwen4_bind.{cuh,cpp}` (el conjunto de tensores de
   cada tipo de capa y su verificación de forma **y de tipo**).
3. ~~**El estado por capa.**~~ **Hecho**: `src/ik2/ik2_qwen4_state.{cuh,cu}` (el pool por capa y su ciclo de vida).
4. ~~**La capa QSA.**~~ **Hecho**: `src/ik2/ik2_qwen4_qsa.{cuh,cu}` (la composición de device) y
   `src/ik2/ik2_qwen4_qsa_ref.cuh` (la semántica en host).
5. ~~**El MoE.**~~ **Hecho** en su parte de **routing y experto compartido**:
   `src/ik2/ik2_qwen4_moe.{cuh,cu}` y `src/ik2/ik2_qwen4_moe_ref.cuh`. Los **expertos enrutados** (256 en
   Qwen4-35B-A3B) son el grueso del modelo y viven en el expert cache, con el layout EXL3 del artefacto: eso
   es un trabajo aparte (ver "Lo que queda" abajo).

### El binding: por qué importa más de lo que parece

Un error de wiring aquí **no** sale como un número malo: sale como un número *plausible*. El motor leía
`ffn_gate_inp_shexp.weight` como F32 y el artefacto lo guarda **BF16** (2 B/elem): el kernel recorre el doble
de su largo dentro de una arena de 4.5 GiB, no falla, y cada salida del MoE sale no finita — la versión con
suerte de un error de anchura.

Por eso `check_layer` exige, para cada tensor, **la forma exacta y el tipo exacto**, y el mensaje nombra el
tensor, lo que tiene y lo que se requiere. Lo que encontró al contrastar con los headers reales del engine:

- los `indexer.{q,k}_proj.weight` son **BF16**, no FP16 (son los dos GEMV BF16 del engine);
- `ffn_gate_inp_shexp.weight` es el único 1-D que **no** es F32;
- `attn_q.weight` tiene el **doble** del ancho de cabeza (la segunda mitad es la puerta, no una query);
- las formas del MoE y de la gated residual son `[n_in, n_out]` en **orden GGUF** (la dimensión 0 es la que
  varía más rápido), que es lo contrario del orden de lectura en todas partes.

### La geometría: dos capas, comprobadas dos veces

`read_geometry` lee las claves `qwen4exp.*` y **deriva** lo que los kernels asumen (`conv_channels =
2*state*k_heads + value_dim`, `value_dim = state*v_heads`), y **rechaza** el fichero cuando el fichero y la
geometría no coinciden:

- `ssm.inner_size` tiene que ser `state_size * v_heads` (el estado de GDN es cuadrado);
- `attention.value_length` tiene que ser `attention.key_length` (un solo ancho de cabeza);
- `expert_shared_feed_forward_length` tiene que ser `expert_feed_forward_length`;
- `attention.compress_ratios` (la **segunda** declaración del split de capas) tiene que coincidir con
  `full_attention_interval` (la primera). Una lista de ceros es el *placeholder* de un conversor y se trata
  como ausente;
- el bloque MTP dentro del fichero (`nextn_predict_layers`) se resta de `block_count`: no es una capa del tronco.

### El estado: la trampa es el ciclo de vida

El estado recurrente **no es un buffer de scratch**: es la memoria de la capa sobre la secuencia hasta ahora.
El pool (`src/ik2/ik2_qwen4_state.{cuh,cu}`) lo reparte en una sola arena (para poder moverlo o guardarlo como
un bloque) y `reset()` es explícito: cero al empezar una secuencia, y **nunca** por token.

El mapeo de capa a ordinal es la parte que se confunde: las capas QSA **no tienen ordinal** (no llevan estado
recurrente), así que el ordinal cuenta las capas GDN anteriores. Para Flash-Next (48 capas, 12 QSA) el ordinal
va de 0 a 35; para Qwen4-35B-A3B (40 capas, 10 QSA), de 0 a 29.

### La capa QSA: el orden y los cuatro cepos

La composición (`src/ik2/ik2_qwen4_qsa.cu`) sigue el orden del engine:

```
idx_raw = indexer.k_proj @ x                   (BF16)
k, v    = attn_k @ x, attn_v @ x
k       = rms_norm(k) * attn_k_norm, luego RoPE  (V NUNCA se rota)
kv_append(k, v);  indexer_key_append(idx_raw)
q_full  = attn_q @ x                           (2 x head_dim por cabeza)
q, gate = las dos mitades de q_full
q       = rms_norm(q) * attn_q_norm, luego RoPE
q_idx   = indexer.q_proj @ x, luego norma + RoPE
scores  = qsa_index(pooled, q_idx);  ids = top-k;  attn = qsa_attend(...)
out     = attn * sigmoid(gate)
```

La referencia de host (`src/ik2/ik2_qwen4_qsa_ref.cuh`) fija las cuatro cosas que tienen una lectura
plausible:

- la norma del QSA divide por la **media** (no por la suma) y multiplica por el peso — **no** es la `l2_norm`
  del GDN (difieren en un `/cols`, y el resultado sigue bien escalado);
- el **split q/gate** es por cabeza: la primera mitad es la query, la segunda la puerta;
- el RoPE es **NEOX** (los pares son `(i, i + n_rot/2)`, no `(2i, 2i+1)`) y **parcial** (solo los primeros
  `n_rot` canales);
- el Relu del indexer es **por cabeza**: los dots no se pueden sumar antes.

**Los dos scratches del QSA.** El paso en lote y el paso de un token usan scratches DISTINTOS:
`BatchScratch::qsa` (`QsaBatchScratch`, B filas) y `LayerScratch::qsa` (`QsaScratch`, una fila). El del
lote estaba carveado desde el principio; el de un token, no — y como sus punteros eran nulos, la primera
capa QSA del decode escribía en `s.qsa.idx_raw` (nulo). El error salía en el GEMM **siguiente**, como
`cuBLAS status 7` (`INTERNAL_ERROR`): el contexto ya estaba corrupto, no el puntero que lo corrompió, y
por eso el crash parecía de la atención QSA y no del MoE. Los dos scratches tienen ahora la misma
fórmula-por-campo (`qsa_scratch_bytes`) y el carve se cruza con ella al cargar.

### El MoE: el softmax es sobre TODOS los expertos

La referencia (`src/ik2/ik2_qwen4_moe_ref.cuh`) fija el routing: softmax sobre **todos** los expertos (no
sobre los `k` seleccionados — el orden es el mismo pero los pesos no), la selección por `(peso DESC, indice
ASC)` — un empate se queda con el **índice menor** — y la renormalización con el **clamp de ggml, 2\*\*-14**.

Y el experto compartido: `h = silu(gate) * up`, `h = h @ down`, `g = sigmoid(x @ gate_inp_shexp)`, y el
resultado se **suma** a la salida enrutada (no se pondera contra ella). El `silu` es `x * sigmoid(x)`: un
"silu" que en realidad sea un sigmoid cambia cada salida del experto sin que nada falle.

## La capa completa y el modelo (Etapa 2, puntos 2-5)

Lo que faltaba ya está:

| Pieza | Dónde |
|---|---|
| La **capa completa** (norma → atención → residual → norma → MoE → residual) | `src/ik2/ik2_qwen4_layer.{cuh,cu}` |
| Los **expertos enrutados** (los 256 de Qwen4-35B-A3B, quantized, uno a uno) | `src/ik2/ik2_qwen4_experts.{cuh,cu}` |
| El **modelo** (la carga, los estados, el bucle de secuencia, la cabeza) | `src/ik2/ik2_qwen4_model.{cuh,cu}` |
| El **arranque** en el motor | `src/ik2/ik2_main.cu` (`ik2_qwen4_run`), que sustituye al `die()` |

Tres decisiones que conviene conocer:

1. **Los expertos routed NO se cargan en VRAM**: 256 expertos × 3 matrices × (2048 × 512) son 18 GB en
   cuantizado y 38 GB en FP16. Se quedan en los bytes del fichero y se traen **uno a uno**, cuando el router
   los elige, y se expanden con el mismo `k::decode_f16` que usa el resto del motor.
2. **Los tipos que el dequantizador no conoce se rechazan**: Q3_K, Q4_0, Q5_0, Q8_K e IQ4_NL no están en
   `k::decode_f16`, así que un artefacto UD-IQ3_S es **rechazado con un mensaje claro** en vez de expandirse
   a ruido. Los quants que sí funcionan son UD-IQ2_XS, UD-Q4_K_S, UD-Q4_K_M, **IQ3_S** e **IQ1_M** (los dos
   últimos, los que usan los packs GSQ-RCO: ver "Los quants IQ" más abajo).
3. **La cola de la capa**: `attn_norm` norma una **copia** del residual, no el residual; normalizar el stream
   en su sitio cambiaría la entrada de la segunda mitad.

El `ik2_qwen4_layer_test` fija lo que se puede fijar sin GPU: el scratch contra los buffers que la capa
tocan, que el scratch crece con la geometría, las formas derivadas y el split de capas.

## La residual conectora: hyper-connections (GSQ-RCO)

Los GGUF GSQ-RCO (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-*`) sustituyen las dos normas por capa de la residual
plana por **hyper-connections**: el residual es una pila de `hc` streams de ancho `n_embd` (en el artefacto
real: `hc = 4`, `hc_lr = 256`, `hc_dim = 8192`). Cada mitad de la capa hace dos pasos del conector
(`include/strata/kernels/gr.hpp`, kernels en `src/kernels/cuda/gr.cu` + `native_gr_norm.cu` +
`native_gr_postops.cu`, copiados del engine sin cambios de aritmética):

1. `gr_read(R, w_norm, w_down, w_up, w_inject, …)` colapsa la pila `R` (hc, n_embd) a un `mixed` de
   `n_embd`: norma RMS por stream con su gamma (los `hc_*_norm`, F32 ya plegados a `1 + w` por el
   conversor), proyección `down` → `silu(·/hc)` → gate `up` → media ponderada por `sigmoid`, y la
   inyección por stream `w_inject`.
2. La mitad produce su contribución (atención o MoE) sobre ese `mixed`, exactamente como en la residual
   plana: `layer_step_hc` reutiliza las mismas mitades, sólo cambia cómo entra y sale el stream.
3. `gr_write(R, contribución, inject, …)` la devuelve a CADA stream ponderada por `2*sigmoid(inject[c]/hc)`
   - un gate centrado en 1, de modo que una inyección cero es una suma residual plana.

En el modelo (`ik2_qwen4_model.cu`): la pila `R` se inicializa difundiendo el embedding a cada stream en el
primer decode (`hc_started`), cada capa usa `layer_step_hc`, y la cabeza usa un `gr_read` final con los
`output_hc_*` y `w_inject = NULL` (no hay write-back que portear) en vez de `output_norm`. El bind gatea los
ocho `hc_*` por geometría (`g.hc > 0`): un Qwen4 plano no los trae y sigue con la residual plana de siempre.

Lo mismo vale para los **globales**, y es una trampa que sólo se veía en la GPU: `check_globals` exigía
`output_norm.weight` sin condición, y un fichero con hiper-conexiones **no lo trae** - su cabeza se cierra
con el mixer `output_hc_norm` / `output_hc_down` / `output_hc_up`. La carga moría con
`the file does not carry the embedding or the head`, un mensaje que nombra dos tensores y no dice cuál de
los tres faltaba. Ahora la norma final y el mixer son mutuamente excluyentes según `g.hc > 0`, el check vive
en el bind (host, con test) en vez de dentro de `qwen4_load` junto a los `cudaMalloc`, y cada tensor que
falta se nombra por su nombre completo.

El bloque MTP tiene su propia variante de la misma clase de fallo: su capa vive en la posición `n_layers`,
y `is_qsa(n_layers)` sólo es verdadero si `full_attention_interval` divide a `n_layers + 1`. Validarla con el
split derivado la exigía como capa GDN y pedía un `attn_qkv.weight` que el bloque no trae; `check_layer_as`
fija el split a atención completa, que es lo que el bloque es por construcción.

Dos trampas del fichero real que el port tiene resueltas:

- **Los `hc_*` de capa vienen en Q8_0** (no BF16 como el BF16 del resto de matrices del conector). El
  `Loader` los dequantiza en el host al load con `k::decode_host` y guarda los 16 bits altos de cada F32 -
  los mismos bits que produce el desquantizador del engine, truncado, sin re-redondear.
- **Nombres fundidos**: el GGUF publicado trae `hc_*_down_inject.weight` y `attn_qkv_gate.weight`. Antes de
  usarlo hay que pasar `tools/qwen4/qwen4_split_gguf.py --gguf <shard1> --out trunk40.gguf` (corta además el
  bloque MTP `blk.40`); las partes son rebanadas byte-exact de las filas Q8_0, no re-cuantización.

## Los quants IQ: IQ1_S, IQ3_S e IQ1_M

Los tres decodes viven en `src/ik2/ik2_iq_decode.hpp` (no en el `.cu`) para que un test **de host** pueda
contrastarlos con el propio ggml:

- **El oráculo** es ggml: las tablas y los layouts de bloque de `third_party/ggml/ggml-common.h`, y los
  `dequantize_row_iq1_s` / `_iq3_s` / `_iq1_m` transcritos en `tests/ik2_iq_types_test.cpp`. El test compara
  **bit a bit**, 64 bloques aleatorios × 256 valores por tipo.
- **Los codebooks** son copias transcritas de ggml (el grid de IQ3_S, `IK2_IQ3S_GRID`, se añadió a
  `src/ik2/ik2_iq2_tables.h`); `tools/check_iq_tables.py` los verifica contra `ggml-common.h` en cada run.
- **El grid de IQ1_S** empaqueta ocho nibbles (el valor int8 **más uno**); el `-1` va dentro del delta, como en
  el camino CUDA de ggml. El grid de IQ3_S empaqueta cuatro multiplicadores por entrada.

Los tipos que el MoE acepta están en `expert_type_supported` (`src/ik2/ik2_qwen4_experts.cuh`): ahora
incluye **IQ3_S (21)** e **IQ1_M (29)**, con lo que el pack hermano `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` (3.50 bpw)
se puede cargar. Ojo: el MoE de ik2 usa la ruta genérica (un valor por vez) para estos dos, no un kernel
fused como el de IQ2_XXS: la corrección está, la velocidad no.

## Los quants K: Q2_K y Q3_K

Los tipos 10 y 11 de ggml. Aparecen en el pack **Q4_K_S** (10 de sus 911 tensores: los `ffn_gate_exps` y
`ffn_up_exps` de las capas 0, 1, 2, 12 y 13) y en toda la familia Q3_K (42..87 tensores).

- **Los decodes** viven junto a los IQ, en `src/ik2/ik2_iq_decode.hpp` (`q2k_decode`, `q3k_decode`), con
  la geometria de bloque (256 valores / 84 B y 110 B) en `ik2_kernels.cu`.
- **El oráculo** son dos: la transcripcion de ggml (`dequantize_row_q2_K` / `_q3_K`) y el `dequant_row`
  del engine (`engine/src/quant/dequant.cpp`), que desempaqueta las escalas de 6 bits del Q3_K con el
  truco `aux[]` de ggml mientras el port las desempaqueta en directo: son dos implementaciones
  independientes, y el test (`tests/ik2_kq_types_test.cpp`) compara **bit a bit** 400 bloques aleatorios
  por tipo, los extremos (todo 0x00 y todo 0xff) y cada bit movido de uno en uno.
- **El bug que cerraban**: `block_values()` no tenia caso para 10 y 11 y devolvia 0, pero
  `strata::block_geometry` (el bind) si los conoce: el modelo cargaba y esas cinco capas salian con
  basura. Un fallo silencioso, de los que no se ven hasta que la salida es mala.

El MoE los toma por la ruta genérica (un valor por vez), no por el kernel fused: la correccion esta, la
velocidad no. Los dots `q8_1` de ggml para estos dos tipos (`vec_dot_q2_K_q8_1`, `vec_dot_q3_K_q8_1`) son
el siguiente paso si el Q4_K_S va a usarse en serio.

## El drafter DFlash2

El drafter del README (`dflash2-q4_0-sel4.pack`, 213 MiB) entra por tres piezas:

- **El pack (DF2P v1)**: `src/ik2/ik2_df2_pack.{hpp,cpp}` lo lee (magic `DF2P`, un indice de texto con las
  lineas `cfg` de la geometria y `t` de los tensores, y el plano de datos). El lector valida la geometria
  contra los limites del formato, asi que un pack que carga es un pack que el drafter puede correr.
  `tests/ik2_df2_pack_test.cpp` monta un pack sintetico, lo relee y comprueba que se rechazan los
  malformados (magic, version, taps repetidos, tamano de tensor, pack cortado).
- **Los kernels**: `src/ik2/ik2_df2_kernels.cu` es el `dflash2.cu` del engine **verbatim** (2408 lineas): la
  conv agrupada dinamica, la atencion de ventana sobre el anillo K/V, los cuantizadores (Q8_1 y el plano
  int8 de la GEMM), el top-16 y el selector. Sus cabeceras (`include/strata/kernels/dflash2.hpp`,
  `dflash2_mask.hpp`, `gfx_arch.hpp`, `pdl.hpp`, `include/strata/core/{per_device_flag,sm120_series,
  defaults_026,emulate,dispatch_stats}.hpp`) se copiaron tal cual; `s26_tsum.cuh` vive en `src/ik2/`.
- **El core**: `src/ik2/ik2_df2.{hpp,cu}` (el host) sube el pack a la device (las matrices cuantizadas se
  tilean para la GEMM del drafter), reparte los buffers y hace la ronda: el contexto (los taps -> `fc` ->
  la norma -> los anillos K/V de cada capa) y el bloque (el ancla + siete filas de mascara -> el modelo del
  drafter -> la cabeza -> el top-16 -> el selector).

**Los taps**: el drafter se condiciona al estado oculto del target. El tap de una capa es la **media de las
hc streams de R tras el write de esa capa** (`df2_tap_rows`); es el mismo valor que da `df2_tap_gr` con el
write pendiente, porque `R_out[c] = R[c] + bo * 2*sigmoid(inject[c]/hc)` y la media de eso es la media de R
con el write aplicado. El modelo los graba (`qwen4_set_taps`) en las capas que declara el pack (19, 23, 27,
31 y 35 para el Qwen4-35B-A3B) y guarda una fila por posicion.

**Como se usa**: `--dflash2 <pack>` en el camino qwen4. El drafter propone 7 tokens por posicion y el
target los VERIFICA en una pasada por lote (ver la sección siguiente): se acepta el prefijo cuyo argmax
coincide y el target emite lo que elija tras el ultimo aceptado. Al terminar se imprime cuantas de las
propuestas se quedaron (`dflash2 propuso N tokens, el target acepto M`).

## El forward en lote (el target del verificador)

`ik2_qwen4_batch.cu` es la capa y el modelo sobre un **chunk de B tokens**. Es lo que hace falta para que
el drafter sirva de algo: un target que puntúa los B tokens propuestos uno a uno no gana nada, paga el
coste del drafter y hace el mismo trabajo. La ganancia está en que el **peso denso se lee una vez para los
B tokens**, y en que la recurrencia del GDN —serial por naturaleza— recorre el chunk en un solo kernel.

**Qué se lotea y qué no, y por qué:**

| lote | por token |
|---|---|
| los embeddings, las proyecciones densas FP16 (cuBLAS con B filas), las normas RMS | las proyecciones BF16 pequeñas (las puertas, el router, el indexer): su GEMV multi es un bucle |
| la conv, la L2 y la recurrencia del GDN (los kernels del prefill), el enrutador, el experto compartido, los expertos ruteados AGRUPADOS y la atención del QSA (un lanzamiento por pieza) | - |
| el mixer (`gr_read_multi`/`gr_write_multi`) y la cabeza | - |

**El orden de las dos mitades es el del camino de un token** y no es negociable: el write-back de la
atención ocurre ANTES de la lectura del MoE.

**La pila residual es POR TOKEN.** El upstream la construye como `res_hc = repeat_4d(inpL, n_embd, hc,
n_tokens)` — la pila de cada token empieza con **su** embedding, repetido `hc` veces — y el motor del
verificador hace lo mismo (`broadcast_streams(emb_, R_, n_embd, hc, T)`). El port arrancaba la pila UNA
vez por secuencia y la arrastraba entre tokens: la referencia no lo hace, así que el port corrige el
broadcast por token. Una pila heredada del token anterior sería otro modelo: el mixer leería el residual
del token anterior.

**El verificador y el estado.** Un lote avanza los estados recurrentes del GDN y la caché del QSA B
tokens. Si sólo se aceptan n, el estado tiene que volver a como estaba y volver a avanzar por los n
aceptados. De ahí `qwen4_snapshot`/`qwen4_restore`:

- el **arena del GDN** entero, en una copia (el snapshot es una COPIA, no un diario);
- por capa QSA: el **paso** (la cuenta de tokens), la **cola cruda** del indexer y las filas **poolables**
  alrededor del `n_bid` que guardó el snapshot;
- la caché KV **no** hace falta copiarla: sus celdas son posicionales, las rechazadas las sobrescribe el
  token que sigue, y nada lee una celda por encima de la posición actual.

**El bucle de verificación** (`ik2_main.cu`):

1. `pos` es la posición de `best`, el token que el target acaba de elegir. El drafter propone los B tokens
   que **vendrán después** de `best`, es decir los de las posiciones `pos+1 .. pos+B`.
2. El lote es **`[best, d1..dB]`** — B+1 tokens en `pos..pos+B` — porque la predicción de d1 sale de la
   pasada que consume `best`, no de la pasada anterior. Ése es el desplazamiento: si el lote sólo llevara
   los drafts, su fila 0 sería la predicción de d2.
3. La fila k del lote es la predicción para la posición `pos+k+1`, que es `drafts[k]`: se compara su
   argmax y se acepta el prefijo (aquí es greedy: basta con que coincida).
4. El estado vuelve al snapshot y el lote **se repite** con lo que se queda: `best` + los n aceptados,
   n+1 tokens. La fila n del lote es la predicción para la nueva posición, que es el token de la
   siguiente ronda.
5. Los taps de los n+1 tokens que se quedaron entran al anillo del drafter (`context`), porque el contexto
   de la próxima ronda tiene que saber los tokens que de verdad se quedaron.

**Sin snapshot, el verificador corrompería la secuencia**: un lote que no se acepta entero deja el estado
recurrente B+1 tokens adelantado, y el siguiente token se generaría desde ahí.

## Los expertos ruteados, agrupados por experto

Con B tokens y K expertos hay **B\*K pares (token, experto)**, y la mayoría nombra al **mismo** experto:
con 256 expertos y B = 8, los 80 pares nombran unos 69 distintos. Sin agrupar, cada par copia los bytes del
experto del fichero mapeado, los desquantiza y lee la imagen FP16 completa — y esos bytes son el coste del
MoE (los expertos son la mayor parte del fichero).

Ahora cada experto distinto se copia y expande **una vez** y sus proyecciones sirven a todos los tokens que
lo eligieron:

1. la agrupación es **en el host** (`ik2_qwen4_moe_group.hpp`), porque la copia del experto la lanza el
   host: el host tiene que saber qué experto viene. Se ordena por `(experto, token)`, que es un orden total
   y por tanto **determinista**;
2. la copia de los ids del router al host se pide **antes** del experto compartido, para que el compartido
   la rellene mientras viaja; el sincronismo sólo espera la copia; **y lo mismo vale el camino de un token**:
   `experts_run` decide en el host qué experto trae, así que lee `ids[j]` en el host. Pasarle
   `s.moe.ids` — un `cudaMalloc` — era leer memoria del dispositivo desde el host: `Segmentation fault` en
   el primer token de decode, justo detrás del prefill. Ahora `MoeScratch::host_ids` existe en los dos
   caminos y `ik2_qwen4_router_ids_host_test` fija que ninguna llamada a `experts_run` reciba un campo del
   dispositivo;
3. una **recogida** por capa (`gather_rows_kernel`) pone las filas del chunk en orden de par, así que las
   filas de un grupo son contiguas y sus proyecciones son **un GEMM con tantas filas como tokens tenga el
   grupo**;
4. las sumas ponderadas son **un lanzamiento por grupo** (`axpy_group_kernel`), no uno por par.

Y dos fusiones que salen gratis:

- la desquantización de las tres matrices es **una llamada** (el tipo es el mismo y los dos buffers las
  contienen contiguas);
- `silu(gate)*up` escribe su imagen FP16 **en el mismo kernel** que el producto (antes era un lanzamiento
  propio).

**Lo que NO mejora:** el camino de un token sigue usando `experts_run`, con sus proyecciones de una fila.
Y el agrupamiento **no** reduce los lanzamientos por experto (el motor lo hace con sus propios kernels:
cuatro lanzamientos por capa, no cinco por experto); aquí el ahorro está en los bytes y en las filas de los
GEMM.

## El lote del QSA

La atención del QSA (cinco capas) es lo que más pesa del target y era lo último que iba por token. Ahora
`qsa_layer_step_batch` puntúa, selecciona, recoge y atiende **un trozo entero en un lanzamiento cada uno**
(`qsa_index_batch`, `topk_batch`, `kv_gather_batch`, `qsa_attend_batch`, `qsa_gate_apply_f32_batch`).

**El hueco que no se puede mover: el append del indexador.** El agrupamiento es una RECURRENCIA sobre las
celdas (la cola guarda las últimas `idx_block - 1` claves en crudo), así que los appends van uno a uno y en
orden: no se pueden reordenar ni fusionar. Son pequeños, y son el precio del agrupamiento.

**La cola se puntúa contra `dead`, no contra `pooled[n_bid]`.** Este es el detalle que hace que el lote dé
lo mismo que el camino de un token:

- el indexador agrupa las celdas en bloques de `idx_block` y, al completar uno, escribe su clave en la fila
  `n_bid` y **mueve la fila de repuesto** a `n_bid + 1`;
- el camino de un token puntúa la cola justo después de su propio append, así que allí `pooled[n_bid]` ES
  el repuesto;
- en un trozo el puntuado ocurre **después de todos** los appends, y esa fila puede contener ya la clave de
  un bloque completado: los tokens iniciales se puntuarían contra la clave equivocada;
- la clave de repuesto tiene un **valor constante** para toda la secuencia, así que `dead` es contra lo que
  hay que puntuar la cola.

`tests/ik2_qwen4_qsa_batch_test.cpp` fija esa propiedad en host: token a token, las puntuaciones del lote
son **exactamente** las del camino de un token. Comprobé que el test caza el fallo (con la cola puntuada
contra `pooled[n_bid]` fallan seis tokens).

**Un detalle de unidades que no se ve:** la recogida copia las celdas de cuatro en cuatro (un `uint2` son
cuatro mitades) mientras que la atención lee mitades. Las dos regiones son la misma memoria; sólo cambia la
unidad del paso.

## El pool de los expertos en VRAM

`src/ik2/ik2_qwen4_expert_pool.cuh`. Sin él, cada token copia sus expertos **por PCIe** desde el fichero
mapeado: 320 copias de ~1,3 MB por token (40 capas × 8 expertos), y la copia es de memoria *pageable*, así
que el driver la prepara y bloquea. Es el coste dominante del MoE, y es puro desperdicio: los mismos expertos
vuelven en el token siguiente.

El pool son **slots** de tamaño fijo (las tres matrices de un expert, contiguas) en VRAM, y un slot es una
caché de la copia del host (el fichero mapeado sigue siendo el respaldo: evictar no pierde nada, así que no
hay que escribir nada de vuelta). Guarda los bytes **cuantizados**, no su imagen FP16: la imagen es cinco
veces mayor que todo el presupuesto.

La eviction es **CLOCK** (segunda oportunidad): una mano que recorre los slots; un slot referenciado recibe
una segunda oportunidad y se le borra el bit. CLOCK es O(1) por toque, y un LRU con lista movería ~1000
entradas en cada uno de los 320 toques de un token.

La clave es **(capa, expert)**: el mismo id de experto en otra capa es otro experto. La cola del indexador de
la QSA tuvo el mismo error y lo regaló: se puntuaba contra `pooled[n_bid]`, que **se mueve** al completarse
un bloque — el valor constante es `dead`.

Presupuesto: `IK2_EXPERT_VRAM_GB` (0 = automático: un cuarto de la VRAM libre, tope 4 GiB). Si no cabe, el
modelo corre igual que antes. Test: `tests/ik2_qwen4_expert_pool_test.cpp`.

## El vector de control (seam 5.6)

`src/kernels/cuda/cvec.cu` (copia del motor, sin dependencias suyas) + `src/ik2/ik2_cvec.{cuh,cu}` (el
cargador). El fichero es un GGUF con `general.architecture = "controlvector"` y un tensor F32
`direction.<capa>` por capa; `--cvec <file.gguf> [--cvec-mode project|add] [--cvec-layers A B]`.

Se aplica **después del write del FFN** de cada capa que cubre — la referencia es `build_cvec`, justo detrás
del segundo `build_hc_combine` (el motor: `layer.cpp:1653` y `verify.cpp:3758`). En modo *project* la
dirección se normaliza y su norma es la escala; en modo *add* se suma con escala 1.

Sin vector cargado, `covers()` es falso y la pila no se toca: el resultado es **idéntico bit a bit**.

Test: `tests/ik2_cvec_test.cu` (necesita GPU; es el test de paridad del motor, sin la parte de `fused_gr`).

## El bloque MTP, encadenado

`src/ik2/ik2_qwen4_mtp.cu` + el binding del bloque `blk.<tronco>.nextn.*`. El bloque es **una capa más** (de
atención completa, con sus propios pesos y su propio estado: la KV y el indexer son suyos, porque el drafter
corre su propia secuencia).

Su entrada es el **join** de la embedding del token siguiente y la pila residual del token anterior:

```
e_norm = rms_norm(embedding[token], enorm)       [n_embd]
h_norm = rms_norm(pila, hnorm) SOBRE TODA LA PILA  [hc][n_embd]
concat = [e_norm ; h_norm_c] por stream            [hc][2*n_embd]
res    = eh_proj @ concat                         [hc][n_embd]
```

**El `hnorm` reduce sobre toda la pila, no stream por stream** (las normas del tronco sí son por stream).
La razón: el upstream normaliza el vector **plano** `[hc*n_embd]` — su `h` es ese vector, y su norma corre
sobre él entero. El gamma sí es por elemento.

y su cabeza es su **propio mixer** (`nextn.hc_head_*`) sobre la pila, con la matriz de salida del target.

**El bloque se encadena sobre sí mismo**: la pila que deja su mixer de cabeza es el `h` del paso siguiente
(el upstream lo dice: *"the next draft step reads this residual as its h"*). Así una sola capa propone
varios tokens y el target los verifica en un solo lote.

La ronda del MTP va **después** del decode del target, porque el bloque procesa un token con la pila del
target *en la posición de ese token*. La primera verificación es **gratis**: la predicción del target para
la posición siguiente son sus propios logits.

Su KV es su propia secuencia, así que tiene que llevar la cuenta de los tokens **aceptados**: tras el
rollback la cadena se vuelve a hacer con `n+1` pasos (el ancla y los n aceptados). Por eso el snapshot
cubre también la pila residual del target (`R_shadow`).

El split tool gana `--keep-mtp`: sin él el bloque se descartaba (y con él la metadata lo declara y la
geometría lo resta del tronco, como el motor lo trata).

El bloque tiene **su propio snapshot** (`qwen4_mtp_snapshot` / `qwen4_mtp_restore`): la cadena se hace dos
veces por ronda (la primera propone `depth` tokens, la segunda `n+1` tras el rollback), y entre ambas el
bloque tiene que volver a su punto de partida —su posición y el estado de su indexer—. El snapshot del
target no puede servir para eso (cubre el estado del bloque *después* de la primera cadena).

## El fichero real: lo que trae y en qué forma

Del `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (leído por rangos, sin bajarlo entero):

| | |
|---|---|
| `block_count` | 41 → **40 capas** del tronco + **1** bloque MTP (`blk.40.nextn.*`) |
| `embedding_length` | 2048 |
| `hyper_connection.count` / `.low_rank` | 4 / 256 → `hc_dim` = 8192 |
| `token_embd.weight` | BF16, 248320 × 2048 |
| `output.weight` | Q6_K |
| `hc_attn_down_inject` / `hc_attn_up` (del tronco) | **Q8_0** |
| `hc_attn_norm` / `hc_ffn_norm` | F32 |
| `nextn.eh_proj` / `nextn.hc_head_down` / `nextn.hc_head_up` | **Q4_K** |
| `nextn.enorm` / `nextn.hnorm` / `nextn.hc_head_norm` | F32 |

**Ninguno de los pesos del mixer viene en BF16.** El `Loader` los dequantiza al cargar y los guarda en bits
BF16 (que es lo que el kernel del mixer multiplica), con redondeo al **más cercano par** — el mismo del
empaquetador del motor. Para Q8_0 eso da el mismo resultado que un truncamiento (su dequantizado tiene 8
bits de mantisa y BF16 tiene 8), así que el camino del tronco no cambia ni un bit.

El `bind` acepta un tensor cuantizado para una lectura BF16, y también **F32**: el paquete GSQ-RCO trae en
F32 los sesgos del router (`ffn_gate_inp_shexp.weight`) y `nextn.enorm`, y el `Loader` los ensancha a bits
BF16 al cargar (`host_widen`, en `src/ik2/ik2_qwen4_load_host.hpp`).  **F16 no**: tiene 10 bits de mantisa
contra los 7 de BF16, así que convertirlo perdería tres bits en silencio, y se rechaza en el `bind` **y** en
la carga.

**F32 NO ES UN TIPO DE BLOQUE**, y de ahí salió un fallo real: la tabla de bloques contesta *0 valores por
bloque* para F32 y el dequantizador contesta `0.0f`.  Un `Loader` que mandara todo lo que no es BF16 por la
tabla de bloques tenía sólo dos salidas para un tensor F32 — un error ruidoso (`not a whole number of
blocks`) o, saltándose la comprobación, **ceros**, que se cargan sin queja y generan basura.  Las tres formas
planas (F32, F16, BF16) se leen ahora fuera de la tabla, y el camino de bloques sólo lo pisa un tipo de
bloque de verdad.

### Los expertos de una capa NO traen el mismo tipo los tres

Ésta es la que más cara sale de no mirar.  Los tres `ffn_*_exps.weight` de una capa pueden venir de
tipos distintos entre sí:

```
blk.0.ffn_gate_exps.weight  [2048, 512, 256]  IQ2_XXS
blk.0.ffn_up_exps.weight    [2048, 512, 256]  IQ2_XXS
blk.0.ffn_down_exps.weight  [512, 2048, 256]  IQ3_S
```

En el fichero IQ3_XXS **20 de las 41 capas** tienen gate/up de un tipo y down de otro.  Los tipos que
aparecen repartidos por los roles son IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS y Q4_K.

`ExpertWeights` guardaba UN `stride` y UN `type` para los tres, con el comentario "they are one type in
every artifact this engine reads": eso es falso en GSQ-RCO, y la carga lo convertsía en un rechazo
explícito (`the routed experts' three tensors are of different types`) que habría matado el arranque justo
después de los globales.

Por eso el tipo y el stride son **por matriz**: el stride de cada una es `bytes de su tensor / n_expert`,
el buffer crudo aloja las tres rebanadas en `0`, `stride_gate` y `stride_gate + stride_up`, el slot del
pool es la suma de las tres, y el desquant se hace en TRES llamadas — una por tipo — en vez de la llamada
única a `elems * 3` que suponía el tipo compartido.

Y no era un detalle de tamaño, era una dirección mal: en `blk.0` los tres strides reales son

| | tipo | bytes del tensor | bytes por experto |
|---|---|---|---|
| `ffn_gate_exps` | IQ2_XXS | 69 206 016 | **270 336** |
| `ffn_up_exps` | IQ2_XXS | 69 206 016 | **270 336** |
| `ffn_down_exps` | IQ3_S | 115 343 360 | **450 560** |

Con un `stride` único (el de gate, 270 336) el experto `e` de `down` se leía en
`down + e * 270336` cuando tiene que ser `down + e * 450560`, y además se copiaban 270 336 de sus 450 560
bytes: cada experto de `down` habría sido un trozo equivocado del fichero, truncado. Eso no da un fallo
ruidoso, da una salida plausible y equivocada — que es peor.

Otra corrección que sale de lo mismo: el comentario de `ik2_qwen4_experts.cuh` dice que los tres son
`{n_embd, n_ff, n_expert}`.  `down` es `[n_ff, n_embd, n_expert]`, como dice el layout del engine
(`family_layout.hpp`).  El `stride` no se veía afectado porque se calcula de los bytes, no de las formas.

## La cabeza, por franjas

La cabeza es la matriz de salida: **248320 filas de 2048**. Dequantizada a FP16 son **970 MiB** que se
quedan en la VRAM toda la vida del proceso; el fichero la trae en **Q6_K**, que son **398 MiB**.

El camino troceado (`src/ik2/ik2_head_proj.{hpp,cu}`) deja la cabeza **cuantizada** en la VRAM y dequantiza
una **franja** de 16 MiB de filas antes de cada proyección, así que la cabeza cuesta `398 MiB + 16 MiB` en
vez de `970 MiB`. Es la misma técnica que el upstream usa en su dflash2 (`chunk dflash2 lm_head`).

Lo que hace posible el troceo es que **una fila es un número entero de bloques**: la anchura de la fila
(2048) es múltiplo de los 256 valores del bloque K-quant, así que la fila `r` empieza en el bloque `r·8` y
una franja puede empezar en un **desplazamiento** de los bytes de la cabeza sin desalinear la
dequantización.

Tres detalles:

- El logits salen **completos** (n_vocab × 4 bytes = 1 MiB), así que no hace falta fusionar el top-k entre
  franjas: cada franja escribe su rango de columnas y ninguna lo pisa. La franja no es un ahorro del
  logits sino de la **cabeza**.
- El drafter **hereda la forma de la cabeza** del target (proyecta la misma matriz), así que tiene su
  propia franja (16 MiB) y el mismo camino por franjas.
- El camino entero sigue ahí: `--head-fp16` fuerza la cabeza dequantizada entera (970 MiB). Es lo que hay
  que usar si la anchura de la fila **no** es un número entero de bloques.

El motor lo dice al arrancar (`la cabeza va por franjas (398 MiB en el fichero + una de 16 MiB; entera
serían 970 MiB)`).

## Lo que queda

- **La verificación en hardware**: todo el camino de device está sin ejecutar. La máquina con GPU es la
  prueba real; el host reference es el ground truth contra el que comparar. Esta es la única que importa:
  el resto de esta lista es optimización o comodidad, y ninguna cambia el resultado.
- **SealKV y el tier de KV** — *el mapa del port, para que sea ejecución y no redescubrimiento*.

  **La aritmética YA está aquí.** `src/ik2/ik2_sealkv.cuh` (457 líneas, todo host) tiene el códec
  completo y su test (`ik2_sealkv_test`): el layout de tramas (`frame_layout`: sink `P=128`, medio sellado,
  ventana reciente `W=256`), la rotación RHT y sus signos (`rht_signs`, `rht_rotate`), el registro de media
  por bloque (BMS: `mean_record` / `mean_reconstruct`), el codebook (`codebook_lloyd`, `sigma_C = 2.0008`),
  el Viterbi con cola (`viterbi_encode`, y su versión exacta), el empaquetado de bits y la decodificación
  (`seal_token` / `decode_token`), la atención fundida (`fused_attention`) y la métrica de bits
  (`sealed_bits_per_value`).

  **Cruce con el fork, hecho.** Nuestro cómputo de bits/valor da **2.38** para el payload (2,2) y el fork
  publica **2.41** para `seal2` (y 4.38 frente a 4.41 para el (4,4)): las dos fórmulas coinciden dentro del
  1 %. La diferencia es la aritmética de relleno del registro (`pi_bits`), que en el fork se modela.

  **Lo que falta, y por qué no se puede hacer a ciegas.** El fork trae la parte de device en
  `seal_codec.cuh` (947 líneas), `pf_seal_codec.cuh` (987), `seal_pack.cu` (360) y `decode_seal.cu`: el
  Viterbi fundido en un warp (DP + traceback con la memoria compartida del warp), el códec fundido dentro
  del kernel de atención y el empaquetado de los bloques. Son ~2.300 líneas cuyo valor depende de que
  codificador, decodificador y atención coincidan **bit a bit**, y nada de eso se puede ejecutar sin GPU.
  En nuestro motor, además, el camino QSA es otro (otro indexer, otra selección, otro gather), así que no
  es un copiar-pegar: es reimplementar.

  **Dónde entra.** El KV de la ruta qwen4 vive en `QsaLayerState`: `k_pool` / `v_pool` (FP16) y
  `page_table` (página lógica → física), con las celdas reunidas en `k_scratch` / `v_scratch` del scratch
  del lote. Cambiar a tramas SellKV toca, en orden:
  1. **La forma del cache**: el medio sellado se guarda en su forma codificada (un bloque de `B=16`
     tokens por registro de media), y el sink y la ventana reciente siguen en BF16.
  2. **El codificador**: los kernels del fork que empaquetan un bloque (BMS + Viterbi + bits) — aquí es
     donde hay que reimplementar, no copiar.
  3. **La atención**: `qsa_attend_batch` y `qsa_attend` leen las celdas reunidas y tendrían que
     reconstruirlas al vuelo (`x_hat = a_t * C_L[w(c_t)] + mu_hat_j`, que se pliega en los productos
     escalares: un rank-1 por bloque para las medias del valor).
  4. **El snapshot** (`qwen4_snapshot` / `qwen4_restore`): la caché ya no es un array de FP16, así que lo
     que se guarda y se restaura cambia de forma.

  **Lo que SÍ es testeable en host, y ya lo está**: la aritmética entera del códec (la que está en
  `ik2_sealkv.cuh`), el layout de tramas y el ida-y-vuelta de los bits. Un test de host que codifique y
  decodifique un bloque y compruebe el error contra el `mean_record` cazaría cualquier cambio en la
  aritmética — pero no cazaría un error de la reconstrucción dentro del kernel de atención, y ese es
  justamente el paso que no se puede ejecutar aquí.
- **El prefill GQA disperso agrupado** — el fork lo trae en `gqa_prefill.cu` (1091 líneas) más
  `pf_gqa_common.cuh` (361), y ese commit arrastra además los códecs de KV (1381 + 987 líneas).

  **Qué hace y por qué.** Nuestro camino QSA ya es disperso: `qsa_index_batch` puntúa las celdas,
  `topk_batch` elige las `cap` mejores por token, `kv_gather_batch` las reúne y `qsa_attend_batch` atiende.
  Pero la reunión es **por token**: el scratch del lote guarda `B` veces `cap` celdas (`k_scratch` /
  `v_scratch`), y eso es lo que hace crecer el scratch del lote con el trozo del prefill. El fork **agrupa**
  los tokens que eligen el mismo conjunto de bloques: una reunión por grupo en vez de una por token.

  **El beneficio es doble**: menos memoria en el gather (los grupos comparten celdas) y menos lecturas en
  la atención. Es la pieza que haría el prefill de contextos largos realmente rápido.

  **Lo que no es un copiar-pegar.** Nuestro QSA tiene su propio indexer (las celdas agrupadas, la
  normalización, el `idx_bias`) y su propia selección (`steps`: los recuentos por token que el kernel
  comparte); el fork tiene otro. Cambiar el gather por el agrupado significa cambiar el contrato entre
  esos cuatro kernels, y el contrato son los `steps` y los strides.

  **Qué se puede comprobar sin GPU**: el agrupado en sí es aritmética de host — dado un conjunto de
  selecciones por token, el reparto en grupos y la asignación de celdas son deterministas y se pueden
  verificar contra una agrupación por fuerza bruta. Lo que no: los kernels.

- **wide64 y QFUSE**: no portados. Viven dentro de `engine/src/kernels/cuda/fused_gr.cu` (7699 líneas) y
  exigen el contrato q8_1 de ese fichero; `wide64` además es de Blackwell, así que en una 3090 no aplica.
- **STRATA_MOE_SH9**: no portado. Sólo existe en `engine/src/core/verify.cpp`.
- **El MoE agrupado, referencia de host parcial**: el camino de grupo de `ik2_qwen4_experts.cu` (recoger las
  filas, gate/up, silu, down, combinar con el peso del router) tiene ahora tres de sus cuatro pasos fijados en
  host: el **router** (`moe_ref::route`), el **producto** `silu(gate)*up` y el **down** del experto
  compartido (`moe_ref::shared_expert`), y la **combinación** ruteada (`moe_ref::combine`: `acc[token] +=
  w[slot]*y`, que acumula y no confunde `slot` con `token`). La **recogida** también está
  (`moe_ref::gather_rows`: `xg[r] = x16[token[r]]`, con `token[r]` y no `r`). Lo único que no tiene
  referencia de host son las **tres proyecciones** del experto ruteado, que son matvecs cuantizados ya
  cubiertos por los tests de IQ (decode y geometría de bloque). El camino del MoE queda, por tanto, fijado
  en host en todas las partes que no son un matvec cuantizado.
- **El troceado del bind** (diferido a propósito, hasta que el camino de carga esté depurado): el motor
  exige el GGUF troceado por `qwen4_split_gguf_min.py`. Seppia no lo necesita porque lee el tensor
  fusionado entero y lo parte en vistas por rango de filas (`weights::slice_rows`), cero copia.
  Aceptar el layout fusionado quitaría el paso previo, el fichero intermedio de 15 GiB y la trampa de
  "motor y troceador de commits distintos".

  **Cómo está medido**: un rango de filas del eje lento del GGUF es un **offset contiguo en los bytes**
  (el GGUF guarda `ne0` como el eje más rápido, así que las filas del eje lento son contiguas), y el bloque
  cuántico corre por `ne0`, así que el rango empieza en un bloque. Por eso la vista es trivial: mismo
  `type`, `data + offset`, y la forma con `ne1` reducido. **El cambio entero cabe en
  `TensorSource::find`**: que `find("blk.0.attn_gate.weight")` devuelva la vista del tensor fusionado
  `attn_qkv_gate.weight`. Ni el cargador ni el bind se tocan.

  Lo que hay que escribir: las reglas de fusión en C++ (las de `merged_splits` en Python, con la misma
  aritmética de la geometría: `2*state*group+inner`, `inner//state`, `hc`, `low_rank`), y que
  `find` sepa resolver un nombre partido a (fuente, rango). Las fusiones del fichero real:

  | Capa | Fusionado | Partidas en |
  |---|---|---|
  | GDN (0, 4, 8…) | `attn_qkv_gate.weight` | `attn_qkv` + `attn_gate` |
  | GDN | `ssm_beta_alpha.weight` | `ssm_beta` + `ssm_alpha` |
  | todas | `hc_attn_down_inject.weight` | `hc_attn_down` + `hc_attn_inject` |
  | todas | `hc_ffn_down_inject.weight` | `hc_ffn_down` + `hc_ffn_inject` |
  | QSA (3, 7, 11…) | *(q/k/v ya vienen separados)* | — |

  Ojo: las matrices cuantizadas con `row_map`/swizzle (los expertos de Strata) NO admiten troceo de
  filas, así que esto sólo alcanza a las matrices densas.

### La invarianza del lote (auditado contra el commit `dae1fc1` de seppia)

Seppia corrigió un bug de divergencia bit a bit entre el camino de un token y el del lote: su path *solo*
pasaba por `rmsnorm_neox_rope_head`, que redondeaba a BF16 antes de RoPE, y su path *batched* por
`slot_rmsnorm_neox_rope`, que no. Comprobado punto por punto en este port: **no tiene esa asimetría.**

- **RoPE.** El camino de un token (`ik2_qwen4_qsa.cu`, el `qsa_step` de la capa) y el del lote
  (`qsa_step_batch`) llaman a los **mismos** `rms_norm_weighted` + `rope_neox_apply`; no existe aquí un
  kernel fusionado equivalente al de seppia. Ninguno de los dos redondea, así que coinciden.
- **La cabeza del rango.** `mv1` (`mv_q8p`, F32) en el solo y `tile_rows` (`q8_tile`, tensor cores FP16) en
  el lote sí son kernels distintos — pero nuestro port no usa ninguno de los dos: los dos caminos proyectan
  con `k::gemm16` sobre `x16`. La asimetría de seppia no existe.
- **El argmax.** `argmax_sum` (solo) y `argmax_rows` (lote) comparten `argmax_better`, que desempata por
  índice menor. Y en `OutMode::kArgmax` **ninguno de los dos aplica softcap**, así que el verificador elige
  el mismo token que el camino unitario.
- **`gr_write`.** Seppia redondea a BF16 tras combinar porque su estado hc es BF16; el nuestro es F32 de
  punta a punta, así que no hay nada que redondear.

De esta lista han salido cuatro cosas que estaban marcadas como pendientes y ya no lo están: el **prefill**
(`qwen4_prefill`, reutiliza el forward en lote), el **PLE** (`--ple-gguf`, geometría leída del fichero),
la **proyección del QSA en lote** (las cinco variantes batcheadas, un launch cada una) y el **muestreo**
(temperatura, top-p y top-k, con la aceptación probabilística del verificador).

### Lo que de seppia **sí** nos tocaba (y ya está arreglado)

Tres bugs del upstream aplicaban a este port, encontrados al revisar sus commits:

- **Normas de capa con hiper-conexiones** (`aef0558d`/`#505`): el bind pedía `attn_norm` y `ffn_norm` en
  toda capa, pero con hc el fichero sólo trae `hc_attn_norm`/`hc_ffn_norm` — la norma vive *dentro* del
  mixer. Era el fallo número tres de la lista de arranque.
- **Q8_0 en el mixer** (`#506`/`#505`): los `hc_*` de capa vienen **Q8_0**, no BF16; el bind exigía BF16 y
  el cargador ya sabía dequantizar.
- **Sentinelas -1 del router** (`#464`/`#515`: `cudaErrorIllegalAddress`): no aplica — nuestro
  `router_top10` llena siempre los ocho slots y la agrupación del MoE filtra en host.

## Un aviso sobre `include/strata/`

El arbol `include/strata/` de este repo es un **snapshot atrasado** del arbol `engine/`: casi todas las
cabeceras difieren, y al engine le faltan aqui ~350 cabeceras. Las diferencias son **aditivas** (el engine es
mas nuevo; aqui no falta ningun simbolo), asi que se sincronizo lo que la ruta qwen4 necesita:

`kernels/{qsa,f16_bits,kv_stream,rope,mrope,elementwise,dp4a,bf16_bits,bf16_gemv,kv_fp8,qsa_decode_attn,
rope_scaling,rope_scaling_type,rope_yarn_math,gr,ngram,ple,shared_expert,router_sigmoid,router_top10,
native_gdn,native_gdn_preprocess,native_qsa,native_qsa_indexer,native_qsa_score}.hpp`,
`core/{geometry,emulate,layout,layer,weights,vmm}.hpp`, `core/geometries/flash_next.hpp`,
`core/geometry_checks.hpp`, `artifact/model_family.hpp` y `kernels/gdn_pairing.hpp`.

Los `core/{layout,layer,weights}.hpp` estaban **atrasados** y definían `ModelGeometry` a la vez que
`core/geometry.hpp` — una redefinición que no rompía el build solo porque nadie unía los dos. Con la capa QSA
y el MoE, el `layout.hpp` del engine (que es el que trae `qsa_shapes`) hace falta, así que están sincronizados.

Sincronizar **todo** `include/strata/` con el engine es un trabajo aparte, y conviene hacerlo antes de que
la ruta qwen4 dependa de mas cabeceras: cada `.cu` que se trae del engine arrastra las suyas.

## PLE (n-gram): el bloque está escrito y su geometría YA está parametrizada

El device está completo (`src/ik2/ik2_qwen4_ple_device.cu`, copia de `engine/src/kernels/cuda/ple.cu`):
`ple_block`, `ple_block_projected`, `ple_history_advance`, la dequant de IQ4_NL y el hash canónico en
`src/ik2/ik2_qwen4_ngram.cpp` (`ngram_rows` / `ngram_mixed` / `iq4nl_dequant_row`: la ventana es
`[token, predicción más reciente, predicción anterior]`, `prev` va del más viejo al más nuevo, el corte
guarda el `ple.eos_token_id` del fichero (248044 en los de GSQ-RCO), y las ventanas son PREFIJOS - bigram
heads 0..7, trigram 8..15). La conv es dilación 3,
layout `hist[row + NG_HIST*canal]`, y ya aplica SiLU. Test: `tests/ik2_qwen4_ple_test.cpp`.

**La geometría ya es de ejecución.** Antes las constantes del artifact (`NG_N_EMBD = 2560`,
`PLE_HEAD_DIM = 160`) eran EL contrato, y el modelo real dice otra cosa: su metadata trae
`qwen4exp.embedding_length = 2048` y `qwen4exp.embedding_length_per_layer_input = 128` (el README del repo
lo confirma: `token_embd.weight` 248,320 x **2048**; la tabla n-gram 160,003,584 x **128**). Ahora:

- `include/strata/kernels/ngram.hpp` define `PleGeom`: la geometría en runtime (n_embd, head_dim,
  ngram_size, heads_per_ngram, conv_kernel, hc) con los derivados como fórmulas (`n_heads()`, `hist()`,
  `dil()`, `hc_dim()`, `row_bytes()`), `valid()` y `ple_is_artifact()`. Las constantes viejas siguen ahí,
  como valores por defecto del artifact.
- `ple.hpp`: `ple_block`, `ple_block_projected`, `ple_history_advance`, `ple_iq4nl_dequant` y
  `ple_block_scratch_bytes` reciben `const PleGeom& g` (default: el del artifact).
- `ik2_qwen4_geom`: `Geometry` trae `ple_head_dim`, `ple_ngram_size`, `ple_heads_per_ngram`,
  `ple_conv_kernel`, leídos de `embedding_length_per_layer_input`, `ple.ngram_size`, `ple.heads_per_ngram`
  y `ple.conv_kernel` (ausentes = default del artifact), validados en `read_geometry`.
- `ik2_qwen4_ple.cuh`: `ple_geom(const Geometry&)` convierte la geometría del fichero en `PleGeom`.
- La ruta nativa de post-ops (`native_ple_postops`) sigue clavada a la geometría del artifact: cualquier
  otra geometría lanza en vez de correr constantes equivocadas sobre los pesos del modelo.

### Y el bloqueo que quedaba, cerrado

La tabla n-gram es un fichero aparte (no va dentro del shard del modelo): `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`
(21,76 GB), que es lo que trae el repo de GSQ-RCO. El README lo pasa con `--ple`; aquí el flag es
**`--ple-gguf`**, y el bloque se activa solo si el fichero trae sus pesos Y hay tabla.

- **El lector** (`src/ik2/ik2_qwen4_ple_table.{hpp,cpp}`) mapea el fichero (0 VRAM; solo se tocan las
  páginas que se leen) y recoge las dieciséis filas de un token: 136 B cada una (Q8_0, 128 de ancho).
  Una fila pasada el final lee ceros, como en llama.cpp (una clave ausente deja el campo a cero).
- **La geometría** lee del fichero lo que el hash necesita: `ple.layer_multipliers` (3 u64),
  `ple.head_offsets` y `ple.head_vocab_sizes` (16 cada uno), `ple.layers` (la capa que lleva el bloque),
  `ple.eos_token_id` y `ple.image_token_id` (opcional). Antes eran constantes del artifact.

> **El hash lee la tabla del FICHERO, y eso es load-bearing.** `ngram_rows` indexaba `vocab`/`offset` con
> las tablas fijadas en `ple_artifact_consts()` e ignoraba las que el llamador pasaba. Los dos juegos son
> DISTINTOS: el artifact empieza en `20000003` con offsets `0, 20000003, 40000026`; los ficheros GSQ-RCO
> declaran `head_vocab_sizes = [10000019, 10000079, 10000103, ...]` y
> `head_offsets = [0, 10000019, 20000098, 30000201, ...]`. Con la tabla del artifact el hash apuntaba a
> filas que no existen en la tabla a la que el fichero senala, y no fallaba en nada hasta una GPU, porque
> los tests usan las dos tablas del artifact y por los dos lados la equivocada se cancela. El test ahora
> usa los 16 valores reales de los dos arrays y comprueba las 16 cabezas; con la version anterior falla.

- **El bind** comprueba los seis tensores del bloque (`ple_key`, `ple_value`, las tres normas y
  `ple_conv1d`) con sus formas. `ple_conv1d` está en **BF16** en los ficheros de GSQ-RCO y en F16 en el
  pack del engine: el nuevo modo de lectura (`Read::kMatHalf`) los copia tal cual y el consumidor pregunta
  cuál es (convertir entre medias sería un redondeo que la referencia no hace).
- **El paso** (`ple_step`): hash (host) → índices → lectura de la tabla (host) → filas al device →
  `ple_block` → la historia de la conv avanza → la ventana del hash corre. Va **al principio de la capa
  que lo declara**, como en llama.cpp (`res_hc = build_ple(...)` dentro del bucle de capas).
- **El lote** (el prefill y el verify del drafter) también pasa por él: el bloque es de un token, así que se
  llama B veces en orden, con la ventana corriendo por el trozo.
- **El reset** pone la historia a cero y la ventana sin predecesores: son estado de la secuencia.

Test: `tests/ik2_qwen4_ple_table_test.cpp` (la tabla sintética se lee y sus valores son los del fichero;
la geometría lee los cuatro grupos de constantes tal cual) y `tests/ik2_qwen4_ple_test.cpp` (el hash).

**Lo que NO se portó:** las rutas nativas del engine (el MMVQ de la clave y los post-ops fusionados), que
son de otro artefacto (n_embd 2560, filas de 160) y no del fichero de GSQ-RCO.

## Bloque MTP

`src/ik2/ik2_qwen4_mtp.{cuh,cu}` + `ik2_qwen4_mtp_ref.cuh`. Pipeline: `enorm(emb) + hnorm(hidden previo)` →
concat 2d → `eh_proj` (BF16, `bf16_gemv_fp32_mmvf`) → bloque de atención → `hnorm` → cabeza compartida.
`kPleEosTokenId = 248044`. Test: `tests/ik2_qwen4_mtp_test.cpp`.

## Prefill (chunk de T tokens)

`src/ik2/ik2_qwen4_prefill.{cuh,cu}` + `ik2_qwen4_prefill_ref.cuh`. Cuatro kernels, cada uno la forma por
lotes de su contraparte de decode: `gdn_gates` (softplus saturado a 20), `gdn_conv` (4 taps causales, SiLU
sobre la salida completa, history `hist[ch*3 + k]`), `gdn_l2` (solo cabezas q/k, las v no), `gdn_recurrence`
(cadena serial por chunk, pairing q/k→v por MÓDULO, estado `(S, HV, S)` con j más rápido, salida × 1/√S) y
`route` (softmax sobre todos los expertos, top-k con empate al id MENOR, pesos renormalizados sobre los
seleccionados; una warp por token, probabilidades en registros). Test: `tests/ik2_qwen4_prefill_test.cpp`.

## El prompt en trozos, y el muestreo

**El prefill** (`qwen4_prefill`, en `ik2_qwen4_model.cu`): el prompt ya no va token a token. Recorre el
MISMO forward en lote que verifica al drafter, en trozos de `--batch-tokens` (32 por defecto). Solo la
ultima fila del ultimo trozo pasa por la cabeza - la matriz mas grande del modelo - y sus logits se copian
de `last_logits` a `logits`, que es donde los lee el bucle de generacion. El tamano del lote es una
decision de carga (`LoadOptions::batch_size`, entre `kBatchMin = 8` y `kBatchMax = 64`): el scratch se
talla para el, y las tablas de host del agrupado de expertos pasaron de arreglos fijos de ocho
tokens a vectores dimensionados por el lote.

**El muestreo** (`src/ik2/ik2_qwen4_sample.{hpp,cuh,cu}`): `--temp`, `--top-p`, `--top-k` y `--seed`. La
aritmetica de la distribucion vive en el HEADER (`ik2_qwen4_sample.hpp`), donde un test de host la
comprueba sin GPU; el top-k de los logits se elige en el device (`cand_topk` del motor) porque son 151936
y elegir los 64 mayores en el host cuesta mas que el paso del modelo. Con temperatura <= 0 el camino es el
greedy de siempre (el argmax, y entre empates el token menor) y NO toca el azar.

El verificador especulativo usa la regla de Leviathan cuando hay muestreo: se acepta la propuesta con
probabilidad `min(1, p/q)` (`p` la del target, `q` la del drafter), y el token que queda en lugar del
rechazado se SAKEA de la distribucion del propio target. El bloque MTP no da probabilidades, así que su
ronda sigue aceptando en greedy.

## Cómo se escribe el prompt

El GGUF del tronco lleva su tokenizador completo (248320 tokens, 247587 merges, 33 literales de control), y el
binario lo lee: `--prompt` codifica el texto y lo pone en el anillo del modelo. La plantilla es la del fichero en
su forma simple: system (una línea, la del template: "Reasoning effort is set to high."), cada `--user` (repetible)
y el prompt de generación con el razonamiento abierto (`<think>`).

```
maya-ik2 --model Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --prompt "Escribe un poema corto sobre la lluvia." --gen 256 --ctx 16384 --batch-tokens 32
```

- `--system TEXT` cambia la línea del system; sin ella va la del template.
- `--user A --user B`: la conversación, en orden (cada turno es un par `user` / `assistant` que el modelo genera).
- `--tokens 1,2,3` sigue existiendo y no toca el tokenizador: los ids se pasan tal cual.
- Tools y media no están en la plantilla; para eso, `--tokens`.

La aritmética está fijada por `tests/ik2_bpe_test.cpp`: 41 casos golden (los que produce `tools/qwen4/bpe_golden.py`
sobre el vocabulario y los merges reales, con el módulo `regex` y su bucle de mezcla) contra un GGUF sintético de
6 KB. El pre-tokenizador y las tablas Unicode son los del engine (`engine/src/image/te/qwen2_tok.cpp`).

## El camino `--serve`: la ruta qwen4 como motor del servidor

El repo tiene la capa que hace el *billion context* (`serve/context_compress.py`, 70 KB): pliega el
historial viejo en resúmenes y lo sirve por un protocolo de texto. Esa capa es **agnóstica del
modelo**: habla con el binario `inkling-custom-engine` por lineas en stdin/stdout. Lo que faltaba era
que la ruta qwen4 hablara ese protocolo (era solo CLI).

### El protocolo

El motor se anuncia con `READY <contexto> stop` y lee peticiones de una linea:

```
GEN <max_new> [clave=valor ...] <id,id,id,...>
```

Las claves que el motor no conoce se ignoran (`think_budget`, los knobs del afinador): el servidor las
manda para el motor que las tiene. Las que el motor conoce pero estan mal son un error, no un valor por
defecto en silencio. Responde con `T <id>` por token, `PP <leidos> <total> <reuso> <ms> <tok_s>` durante
el prompt, `DONE <generados> <prompt_tokens> <prompt_ms> <decode_ms> <motivo>` al final y `ERR <mensaje>`
si la peticion no se puede atender.

### La cache de conversaciones

Una peticion suele empezar por los mismos tokens que la anterior (el bucle de un agente, la conversa que
crece). El motor guarda el estado del final del prompt anterior y la siguiente solo prefilla lo que no
coincide.

La regla de reuso: con `common` = el prefijo comun mas largo entre la peticion y el historial de la
ranura, el estado guardado sirve **solo si la instantanea esta en una posicion que no pase de
`common`**. Si esta mas adelante, el estado ya no describe esa posicion (los tokens delante cambiaron) y
no vale: la peticion empieza de cero.

La reusa sale gratis porque la cache de la QSA pagina sus celdas **por posicion** (el token de la
posicion `p` ocupa la celda `p`): las celdas de un prefijo siguen validas y la peticion que empieza donde
termino la anterior solo escribe las de mas.

El estado recurrente (las capas GDN) no se puede leer en cualquier posicion, asi que se vuelve al final
del prompt anterior con la instantanea y se re-prefilla desde ahi.

### La instantanea de la conversacion

Es como la de la ronda especulativa, pero **en buffers aparte**: la ronda ocurre durante la generacion,
y si compartieran buffer, al terminar la peticion el estado guardado seria el del final de la
generacion y no el del final del prompt, que es lo que la peticion siguiente puede reusar. Guarda el
arena recurrente, la pila residual, el estado del indexer de cada capa QSA y la historia del PLE.

### Lo que no hay

- **El drafter (DFlash2, MTP) no corre en el servidor.** Su ronda pide el estado del target en una
  posicion y la hace muchas veces por token; un servidor que las pidas todas atenderia peor que uno que
  no las pide.
- **Una sola instantanea por ranura.** El motor de referencia guarda hasta ocho por conversacion (los
  finales de los prompts anteriores); con una sola, una peticion que cambia por el medio (un pliegue) no
  puede reusar nada.

### Donde esta el reparto

| Fichero | Que es |
|---|---|
| `src/ik2/ik2_qwen4_serve.hpp` | el formato de la linea y la cache de conversaciones (de host: se prueba sin GPU) |
| `src/ik2/ik2_qwen4_serve.cpp` | su implementacion (de host) |
| `src/ik2/ik2_qwen4_serve.cu` | el bucle del servidor |
| `src/ik2/ik2_qwen4_serve.cuh` | la entrada del bucle y sus knobs |
| `src/ik2/ik2_qwen4_model.cu` | la instantanea de la conversacion (`qwen4_conv_snapshot` / `qwen4_conv_restore`) |

## Compilar y probar

```bash
cmake -S . -B build && cmake --build build          # los .cu nuevos van en inkling_custom_kernels
ctest --test-dir build -R ik2_qwen4                 # semantica de capa/PLE/MTP/prefill, sin GPU
```

La mitad de device (`src/ik2/ik2_qwen4_*.cu`) necesita CUDA; la de referencia y los tests, no.
