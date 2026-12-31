# Cómo probar el motor en una máquina con GPU

Esto es el camino completo, desde cero, con lo que hay en este repositorio.

## Arranque en frio (todo de una vez)

En un contenedor nuevo no hay nada: ni el binario, ni el troceador, ni el `trunk40.gguf`.  Esta
secuencia va del contenedor vacio a la primera generacion.  Fija el tag y no lo cambies: motor y
troceador tienen que ser del mismo commit.

```bash
TAG=v0.9.3-qwen4-port-4576b8a4cc
BASE=https://github.com/sosan/optimizacion-inkling/releases/download/$TAG

mkdir -p bin models
wget -q -O bin/inkling-custom-engine   "$BASE/inkling-custom-engine-$TAG-linux"
wget -q -O qwen4_split_gguf_min.py     "$BASE/qwen4_split_gguf_min.py"
wget -q -O qwen4_merged.py             "$BASE/qwen4_merged.py"
wget -q -O RUN-QWEN4.md                "$BASE/RUN-QWEN4.md"
chmod +x bin/inkling-custom-engine

hf download hf://ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --local-dir models

python3 qwen4_split_gguf_min.py \
  --gguf models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --out trunk40.gguf --keep-mtp

./bin/inkling-custom-engine --model trunk40.gguf --check
```

Tres cosas que fallan si se saltan:

- `qwen4_merged.py` va **en el mismo directorio** que el troceador: el troceador lo importa.
- `build-info.txt` va **junto al troceador**: de ahi saca la revision del motor que acompana
  (`--version` dice `engine unknown` si falta), que es lo que permite ver que motor y troceador son
  del mismo release.
- El troceador **lee** 15,5 GB y **escribe** ~14,5 GB: hacen falta ~30 GB libres.
- Todas las rutas son relativas al directorio que tiene `models/`, `bin/`, los dos `.py` y `build-info.txt`.  Si lo
  corres desde otro sitio, `models/...` cambia (`../models/...` en el `bin/` de antes).

## 1. El motor

El binario está en un *release* (los *assets* de un release se descargan sin token; los de un run de
Actions, no).

Cada build tiene su release con un tag fijo, así que el comando de abajo es reproducible: no hay
que buscar "el último", basta con fijar el `BASE`.

```bash
mkdir -p ~/ik2 && cd ~/ik2
# Tag fijo: reproducible.  756a0ccd7 trae --check, --scan-weights (el BARRIDO DE PESOS: hay algun peso
# no-finito en el fichero?  Sin GPU), --no-mtp, el diagnostico por etapa (IK2_GR_DUMP,
# IK2_SYNC_EACH), la BUSQUEDA DEL NaN (IK2_PROBE_FINITE: que etapa produce el primer numero no finito),
# el volcado de la capa 0 del lote SIEMPRE (sin variable), la copia de los pesos a device corregida
# (HostToDevice) y el camino --serve con el protocolo de serve/server.py completo.
BASE=https://github.com/sosan/optimizacion-inkling/releases/download/v0.9.4-qwen4-port-756a0ccd7

wget -O inkling-custom-engine   $BASE/inkling-custom-engine-v0.9.4-qwen4-port-756a0ccd7-linux
wget -O qwen4_split_gguf_min.py $BASE/qwen4_split_gguf_min.py
wget -O qwen4_merged.py         $BASE/qwen4_merged.py
wget -O RUN-QWEN4.md            $BASE/RUN-QWEN4.md
chmod +x inkling-custom-engine
```

El motor imprime su revisión al arrancar (`--version`) y el troceador la suya; si las dos no
coinciden, el troceado y el motor no son del mismo commit.

`qwen4_split_gguf_min.py` y `qwen4_merged.py` van **juntos**: el segundo es el módulo con la
aritmética de qué filas de un tensor fundido pasan a cuál, y el primero lo importa. No necesitan numpy
ni nada instalado: Python y ya.

**Comprueba las versiones antes de nada.** El motor imprime su revisión al arrancar y acepta
`--version`; el troceador igual. Si las dos no coinciden, el troceado y el motor no son del mismo
commit y el motor puede rehusar el fichero:

```bash
./inkling-custom-engine --version
python3 qwen4_split_gguf_min.py --version
```

Un motor viejo (sin la revisión) rehusaba los ficheros GSQ-RCO con
`guard: qwen4exp.block_count = 41, expected 48`: elegía el perfil por defecto de 48 bloques en vez de
medir la geometría del fichero.

`inkling-custom-engine` viene compilado con `cuda_arch=all` (sm_80, 86, 89, 90a, 100, 120), así que la
tarjeta que tengas sirve, mientras sea una NVIDIA de las últimas.

Todos los releases que publica el workflow llevan los mismos seis archivos.

## 2. El modelo

```bash
pip install -U "huggingface_hub[cli]"
hf download hf://ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --local-dir models
```

**Un solo shard.** El nombre dice `-of-00002` pero el shard 2 no está publicado: el shard 1 lleva los 911
tensores, los 123 `ffn_*_exps` (los expertos ruteados) y los 30 de la cabeza del bloque MTP.

Elige el quant que quieras: `IQ3_XXS` (3,25 bpw, 15,54 GB, el que recomienda el README), `IQ3_S`,
`IQ2_S` o `Q2_K_XL`. **El `Q4_K_S` y la familia `Q3_K` también cargan** (hace falta el decodificador de
Q2_K/Q3_K, que ya está).

## 3. La tabla n-gram (opcional, pero es el PLE)

```bash
hf download hf://ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf --local-dir models
```

21,76 GB. Es la tabla del PLE: el bloque que mezcla las filas n-gram en la pila residual, en la capa 1.
**Sin ella el modelo corre igual**, pero el PLE no aporta nada (es lo que hace llama.cpp cuando la tabla no
está: el bloque contributes ceros), y los PPL publicados (8,369) se midieron **con** ella.

La tabla va mapeada: 0 VRAM, pero ~20 GB de RAM del host cuando se toca. Con 32 GB de RAM vas justo.

## 4. El split

El GGUF viene con los tensores **fundidos** (`hc_attn_down_inject`, `attn_qkv`...) y el motor los quiere
separados (`hc_attn_down` + `hc_attn_inject`, `attn_q` + `attn_k` + `attn_v`...). El troceador los separa
por bytes, sin recuantizar.

**Todas las rutas de esta guía son relativas al directorio donde tienes `models/`, `bin/` y el
troceador.** Si los ejecutas desde otro sitio, la ruta cambia (`../models/` en vez de `models/`):

```bash
python3 qwen4_split_gguf_min.py --gguf models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
                                 --out trunk40.gguf --keep-mtp
```

`--keep-mtp` conserva el bloque MTP (sus 30 tensores). Sin él, el bloque se descarta y el drafter del
MTP no puede funcionar (el drafter DFlash2, sí: usa otra cosa).

## 5. Comprobar antes de cargar (`--check`)

`--check` corre todo lo estático que la carga comprueba — el guard, la geometría, el binding de las 40
capas, el bloque MTP y, con `--ple-gguf`, la tabla del PLE — **sin tocar CUDA**.  Dice en segundos si
el fichero cargará en la GPU (cada tensor que el cargador va a leer está, con su forma y un tipo
legible), sin necesitar una GPU ni compilar un kernel.  Es lo primero que correr tras el split:

```bash
./inkling-custom-engine --model trunk40.gguf --check
# maya-ik2: --check OK: los 40 tensores que el cargador lee estan, con su forma y un tipo legible; el fichero cargara en GPU

./inkling-custom-engine --model trunk40.gguf --check --ple-gguf models/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf
```

Las dos tablas que publica el repo del modelo valen: la **Q8_0** (21,8 GB, la mitad) y la **BF16**
(41 GB), con la misma forma `[128, 160003584]`.  El lector acepta las dos; la de Q8_0 es la que
compensa en RAM.

También comprueba el **tamaño** de cada tensor: que su número de elementos sea un número entero de
bloques del tipo (si no, el lector no sabe recorrerlo) y que sus bytes quepan en el fichero — un
fichero truncado abre bien (la cabecera cabe) y revienta a mitad de carga; `--check` lo dice antes.

Si falla, el mensaje es el mismo que daría la carga, pero llega antes de gastar un `cudaMalloc`.

### 5.1 El barrido de pesos (`--scan-weights`)

`--check` dice que el fichero está **atado**; no dice que sus **pesos** estén sanos.  Y esa es la otra
mitad de la pregunta del `probe` (que dice *qué etapa* se rompió, nunca *qué peso*): un peso no-finito
en el fichero produce activaciones no-finitas, sea cual sea el kernel — y el fichero se mira **sin GPU**.
`--scan-weights` (que implica `--check`) recorre los tensores que el cargador lee — los globales, las
capas, el bloque MTP y el PLE — y busca valores no-finitos:

```bash
./inkling-custom-engine --model trunk40.gguf --scan-weights
# maya-ik2: weight sweep: 1234 tensors, 45678901 quantized blocks
# maya-ik2: weight sweep: the biggest block scale is 0.0234 (a healthy model's is ~1e-2)
```

Un tensor **plano** (F32, F16, BF16) se recorre elemento a elemento: es el tensor entero, exacto.  Uno
**cuantizado** (Q4_K, Q8_0, IQ3_XXS...) se recorre bloque a bloque, y de cada bloque solo se leen como
número sus **campos de escala**: la carga útil es un entero, y un entero no puede ser no-finito.  Una
escala NaN o Inf es un NaN en todos los valores de ese bloque.

El barrido señala además los pesos cuyo valor **no cabe en un F16**: el cargador los dequantiza a F32 y
los redondea a F16, y ese redondeo **no** satura — un peso de 1e5 sale como Inf, y el Inf es un NaN en
el primer producto.  Y da la **escala más grande** del fichero: la de un modelo sano ronda 1e-2, y la de
uno corrupto aparece como 1e4.

Cuesta lo que cuesta **leer el fichero entero** (el barrido lo recorre todo): con el modelo en RAM son
unos segundos; con 20 GB en disco, del orden de un minuto.

Si encuentra algo, **falla** (código de salida 1) y dice en qué tensor:

```
maya-ik2: weight sweep: blk.7.ffn_gate_exps.weight: a not-finite scale (first at 1234, value -nan) x1
maya-ik2: qwen4exp: the weight sweep found a not-finite weight
```

## 6. Cuando algo falla: el diagnostico por etapa

Un `an illegal memory access was encountered` en un kernel no dice **que** kernel faulta: CUDA lo
reporta en la primera llamada que sincroniza, que suele ser otra.  El motor tiene dos variables de
entorno que lo resuelven sin sanitizer:

```bash
IK2_GR_DUMP=1 IK2_SYNC_EACH=1 ./inkling-custom-engine --model trunk40.gguf \
  --ctx 4096 --prompt "hola" --gen 1 --temp 0
```

**`IK2_SYNC_EACH=1`** — sincroniza y comprueba `cudaGetLastError()` tras **cada** etapa de la capa, y
la nombra:

```
maya-ik2: layer 0: gr_read (atencion): an illegal memory access was encountered
```

Las etapas son `gr_read (atencion)`, `qsa_layer_step`, `gdn_layer_step`, `gr_write (atencion)`,
`gr_read (ffn)`, `moe (ruta + compartido + ruteados)`, `gr_write (ffn)` y `residuo (atencion)`.

**`IK2_STAGE_TRACE=1`** — imprime **cada etapa al entrar**, una linea por etapa.  Es lo que hace falta
para un **crash de host** (un segfault): ese no pasa por `cudaGetLastError`, asi que el motor no se
entera y el mensaje no dice nada.  Con el rastro, la ultima linea antes del crash es la culpable:

```
ik2: etapa: L0 gdn (atencion lineal, lote)
ik2: etapa: L0 gdn (puertas, lote)
ik2: etapa: L0 gdn (recurrencia, lote)
```

El `L0` es la capa.  Las etapas del lote y las del camino de un token llevan la capa delante, porque
en un lote de 40 capas todas anuncian los mismos nombres.

**`IK2_GR_DUMP=1`** — imprime los punteros que recibe el kernel de hiper-conexiones y el tamano del
workspace.  Lo hace en **los dos caminos**, porque son kernels distintos y fallan por su cuenta:

- el de un token (`ik2: layer N gr:`), que es el del decode;
- el del **lote** (`ik2: batch layer N gr:` y `... gr ffn:`), que es el del **prefill** — el primero
  que corre, y por tanto el primero que puede fallar.

```
ik2: batch layer 0 gr: R=0x... norm=0x... down=0x... up=0x... inject=0x... | mixed=... lo=... gated=... in=... | ws.bytes=83456 need=83456 B=8 n_embd=2048 hc=4 hc_lr=256
ik2: batch layer 0 gr ffn: R=0x... norm=0x... down=0x... up=0x... inject=0x... | mixed=0x...
```

En el lote la capa 0 imprime **siempre**, sin variable de entorno: son dos lineas por trozo (no por
capa), y es lo que distingue `R` de `w_norm` cuando el kernel falla con una direccion que no dice cual
de los dos es.  Ademas imprime **cualquier** capa en la que alguno de los punteros sea nulo (marcada con
`<-- NULO`), para que un nulo que aparece mas tarde no se escape.

Si un puntero sale `(nil)` o `0x0`, ese peso no se cargo: el mensaje dice cual por su nombre en la
linea.  Si `ws.bytes` es menor que `need`, el workspace no se tallo.  Si todo sale con direccion valida
y los bytes cuadran, el fallo esta en un indice dentro del kernel, y entonces si hace falta
`compute-sanitizer --tool memcheck`.

**`IK2_PROBE_FINITE=1`** — cuenta los valores **no finitos** (NaN, +Inf, -Inf) de cada activacion que
escribe una etapa, y dice cual es la primera etapa que sale mal.  Es para el fallo que **no** es un crash:
un numero que se ha vuelto NaN y sigue las capas hacia adelante, y del que el unico sintoma es que el
muestreo sale siempre el mismo token (un NaN no es mayor que otro NaN, asi que el argmax no elige nada y
devuelve el primero).

```bash
IK2_PROBE_FINITE=1 ./inkling-custom-engine --model trunk40.gguf \
  --ctx 4096 --no-mtp --prompt "hola" --gen 8 --temp 0 --text
```

Cada linea es una etapa:

```
maya-ik2: probe layer entry h_in l0: n=2048 bad=0
maya-ik2: probe residuo (atencion) out h_mid l0: n=2048 bad=0
maya-ik2: probe moe (entrada) f_norm l0: n=2048 bad=0
maya-ik2: probe router logits l0: n=524288 bad=1 first_bad_idx=137 val=nan
```

`bad=0` es una etapa sana.  **La primera linea con `bad>0` es donde el numero se rompio**: lo que se
imprime antes (`n` es cuantos valores hay, `first_bad_idx` es la posicion del primero, `val` es lo que
vale) y lo que se imprime despues ya viene de ese numero roto.

Cubre **los dos caminos**: el del lote (el prefill, de donde salen los logits del primer token) y el de
un token (el decode).  Las etapas del lote llevan el prefijo `lote:`.

Es **lento**: cada probe copia la activacion entera al host.  Es un diagnostico, no un modo para correr
rapido.  Sin la variable, el probe no hace nada (ni una copia).

**`--no-mtp`** — apaga el bloque MTP.  El MTP corre **por defecto** siempre que el fichero lo trae
(`trunk40.gguf` con `--keep-mtp`), y su ronda va en el mismo bucle que el decode del target: un fallo
ahi no se puede atribuir a uno u otro.  Con `--no-mtp` el bucle se queda con el target solo; si asi
genera y con el MTP encendido no, el fallo esta en el bloque MTP o en el verificador.

Las dos variables cuestan nada cuando no se usan: sin ellas el motor no imprime ni sincroniza nada
extra.

## 7. Correr

```bash
./inkling-custom-engine --model trunk40.gguf \
  --ctx 4096 \
  --prompt "Escribe una funcion en Python que devuelva los primos hasta 50." \
  --gen 128 --temp 0
```

`--ctx 4096` reserva 88 MiB de KV. Sin el, `--ctx` vale 262144 y la KV pide ~5 GiB
para 128 tokens: sube `--ctx` solo si el prompt y la generacion no caben juntos.

Con el PLE (ojo: `hf download` conserva el subdirectorio del repo, así que la tabla queda en
`models/ngram/`):

```bash
./inkling-custom-engine --model trunk40.gguf \
  --ctx 4096 \
  --ple-gguf models/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --prompt "Escribe una funcion en Python que devuelva los primos hasta 50." \
  --gen 128 --temp 0
```

### Los fallos que ya se han encontrado (y como se ven)

Estos no son hipotesis: son bugs reales de este port, ya corregidos.  El patron que los comparten es
**que nada los delata**: el motor carga bien, el kernel corre, y el resultado solo esta mal.

| El fallo | Como se ve | Por que no lo decia nadie |
|---|---|---|
| La rejilla del `axpy` agrupado era 1-D | (nada: el MoE del prefill salia mal en un factor 32) | El kernel recorre `blockIdx.y` y se lanzaba sin segunda dimension: solo se acumulaba la primera fila del grupo, y 64 de sus 2048 elementos |
| Los pesos de hc no se cargaban en las capas QSA | `layer 3: hc_attn_norm is null` | La rama de QSA hacia `return true` **antes** del bloque de hc: las capas 3, 7, ... se quedan sin pesos |
| La tabla de RoPE no existia | `kv_append_steps: an illegal memory access` | El estado la tinha a `nullptr` y el kernel la leia sin condicion |
| La tabla de paginas de la QSA era 64 veces corta | (el mismo `illegal memory access`, en otro kernel) | Se tallaba con el page size del OTRO motor (256) y el kernel divide por el del indexer (4): leia la entrada 1023 de una tabla de 16 |
| Los ids del router se leian en el host desde memoria del dispositivo | `Segmentation fault` tras `etapa: gr_read (ffn)` en el primer token de decode | `experts_run` (camino simple) decidia que experto traer en el host y leia `ids[j]` ahi; el lote siempre copio los ids al host, el simple nunca |
| El scratch QSA del token UNO no estaba reservado | `ik2::k::gemm16: cuBLAS status 7` en la primera capa QSA del decode | `alloc_scratch` carveaba solo el del lote: los punteros de `s.qsa` eran nulos, la capa escribia en `s.qsa.idx_raw` (nulo) y el GEMM siguiente veia el contexto corrupto |
| La tabla de embeddings se leia como si fuera un formato de bloque | `0 0 0 0 0 0 0 0`: el token 0 en **cada** paso, con los ocho primeros logits a 0.0000 y la ultima fila del lote a cero | `decode_value` solo tenia la tabla de tipos de bloque y terminaba en `return 0.0f`.  El `token_embd.weight` del paquete GSQ-RCO es **F16**, que no es un formato de bloque: `tensor_bytes_of` si lo conocia, asi que la carga **triunfaba**, el embedding salia TODO CEROS, no habia ningun NaN y el argmax devolvia 0 para siempre.  El test `ik2_qwen4_plain_types_test` lo fija |
| La copia del conv del PLE era `DeviceToDevice` desde memoria del host | `the PLE block: its weights could not be read` | La copia de un puntero del host con el tipo de copia equivocado: falla, y el `err` salia vacio |
| El guard elegia el perfil por defecto | `qwen4exp.block_count = 41, expected 48` | Buscaba `Qwen4-35B-A3B` (con guiones) en `general.name`, que es `Qwen4 35B A3B GSQ-RCO` (con espacios) |
| Un logit no finito contaminaba toda la fila del router | el token 0 en cada paso, y texto que parece texto | `exp(l[e] - mx)` con `l[e]` NaN es NaN, el NaN se extendia a los k pesos, y la seleccion no escribia NINGUN id: el buffer conservaba los expertos de la capa ANTERIOR.  Un logit no finito es ahora -infinito, y el motor **muere** con el numero de logits malos en vez de seguir con basura.  `IK2_PROBE_FINITE=1` dice en que capa y etapa |

El primero es el mas instructive: **una geometria de lanzamiento que no casa con el indexado del kernel
no dice nada**.  El motor no la ve, el kernel no la ve, y el numero sale mal.  Por eso hay un test que
comprueba el fuente (`ik2_qwen4_launch_geom_test`).

### El orden: un fallo tapa a los demas

Un `illegal memory access` **envenena el contexto de CUDA**: todo lo que se lance despues falla tambien.
Por eso los tres subsistemas se prueban **por separado**, del mas simple al mas compuesto — y cada
prueba tiene su forma de apagarlo:

```bash
# 1. EL MODELO SOLO (ni PLE, ni drafter, ni MTP)
./inkling-custom-engine --model trunk40.gguf --ctx 4096 --no-mtp \
  --prompt "hola" --gen 8 --temp 0

# 2. + EL PLE (con la tabla real)
./inkling-custom-engine --model trunk40.gguf --ctx 4096 --no-mtp \
  --ple-gguf models/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --prompt "hola" --gen 8 --temp 0

# 3. + EL DRAFTER (el pack y el MTP)
./inkling-custom-engine --model trunk40.gguf --ctx 4096 \
  --dflash2 dflash2-q4_0-sel4.pack \
  --prompt "hola" --gen 8 --temp 0
```

El **MTP corre por defecto** si el fichero trae el bloque (`--no-mtp` lo apaga): sin esa bandera, un
fallo del MTP aparece **antes** que el texto del modelo y tapa lo que estabas mirando.

Si el paso 1 falla, los otros dos no dicen nada: arregla ese primero.

### Las banderas que importan

| Bandera | Qué hace |
|---|---|
| `--model` | el GGUF troceado (obligatoria) |
| `--prompt` | el texto (lo tokeniza con el BPE del propio GGUF) |
| `--gen` | cuántos tokens genera |
| `--temp 0` | greedy (sin muestreo). `--temp 0.7` muestrea |
| `--top-p`, `--top-k` | los del muestreo (por defecto 0,95 y 40) |
| `--seed` | la semilla del muestreo |
| `--ctx` | las celdas de la caché KV (por defecto 262144). Son ~5,5 GiB repartidos en las 10 capas de atención completa más el bloque MTP: si la tarjeta se queda corta, bájalo (4096 son 88 MiB) |
| `--batch-tokens` | los tokens de un trozo del prefill (por defecto 32) |
| `--ple-gguf` | la tabla n-gram del PLE |
| `--cvec` | el vector de control (el seam 5.6 del README) |
| `--dflash2` | el pack del drafter DFlash2 (`dflash2-q4_0-sel4.pack`) |
| `--no-mtp` | apaga el bloque MTP (corre por defecto si el fichero lo trae) |
| `--user`, `--system` | el chat (aplica la plantilla del GGUF) |

## 8. Qué mirar

El motor imprime su revisión y su geometría al arrancar.  Estas son las líneas reales del build actual:

```
inkling-custom-engine 628b67074b64 (qwen4 port v0.9.0)
maya-ik2: qwen4exp: 41 layers (+1 MTP), width 2048, 16 heads / 2 kv x 256, 256 experts (8 a token),
         ffn 512 (+shared 512), ssm 128/16/32/4096 conv 4, ple ngram 3, ctx 1048576, vocab 248320;
         27 qwen4exp headers wired
maya-ik2: 40 layers (+1 MTP), width 2048, 16 heads / 2 kv x 256, ssm 128/16/32 conv 4, qsa every 4,
         indexer 4 x 128 block 4 top 2048, hc 4 x 256, 256 experts (8 used), ff 512
maya-ik2: el prompt son 37 tokens (...)
```

La primera línea es la revisión del binario: si no coincide con `build-info.txt`, el binario que
estás corriendo no es el del release.

**Pega el log entero** si algo va mal: la línea que nombra el kernel que falla es lo que hace falta para
saber dónde está. Y si la salida sale rara pero no falla, dilo también: hay fallos silenciosos (un peso
leído con el ancho equivocado, por ejemplo) que dan números plausibles y equivocados.

## Las opciones nuevas del camino qwen4

| Opción | Qué hace |
|---|---|
| `--text` | imprime el **texto** detokenizado, no los ids.  Antes solo se veían ids (`0 0 0 0…`), así que no había forma de leer la salida |
| `--logit-bias FICHERO` | el sesgo por token: un fichero con `id:valor, id:valor`.  Un valor por debajo del veto (`-inf`) **banea** el token |
| `--think-guard off` | apaga el veto del bloque de pensamiento (por defecto está **activo**) |
| `--int8-experts` | multiplica los expertos IQ sobre sus bytes cuantizados (dp4a) en vez de dequantizarlos enteros a FP16 |

**El veto del bloque de pensamiento.**  El prompt de Qwen4 termina en la marca de apertura del bloque de
razonamiento, así que el primer EOS del modelo llega al cerrar ese bloque.  Sin el veto, la generación se
cortaba ahí y nunca llegaba a la respuesta.  Ahora la generación **se detiene en el token de parada**
(el EOS del fichero, o los que se pasen con `--eos`), y el veto aparta ese token *mientras se piensa*.

**El camino int8.**  Los pesos son **exactos** (el valor int8 por su escala es bit a bit el valor FP16; lo
comprueba `ik2_iq_int8_test` en el host).  Lo que se cuantiza a ocho bits es la **activación**, con la
escala del máximo de la fila dividido entre 127: alrededor del **0.7 %** de error típico (el 2.7 % es el
peor de 256 casos medidos), muy por debajo del error de los pesos de dos bits.  El algoritmo del kernel
también está comprobado sin GPU (`ik2_qwen4_int8_ref_test` lo emula en la CPU y su resultado coincide con
la referencia ideal hasta el redondeo de float).  Aun así los dos caminos **no dan el mismo número**, así que:

```bash
# el camino de siempre (el de FP16)
./bin/inkling-custom-engine --model trunk40.gguf --ctx 4096 --no-mtp --prompt "hola" --gen 32 --temp 0 --text

# el camino int8
./bin/inkling-custom-engine --model trunk40.gguf --ctx 4096 --no-mtp --prompt "hola" --gen 32 --temp 0 --text --int8-experts
```

Si los dos dan texto coherente pero distinto token en algún punto, eso es el error de la cuantización de la
activación, no un fallo del kernel.  Si el int8 da basura, el kernel tiene un bug: **pégame el log entero**.

## El lote del prefill

El prefill camina el prompt en **trozos**, y el tamaño del trozo es lo que decide cuántos lanzamientos por
capa hace un prompt largo.  Por defecto es **automático**: el motor carga los pesos, mira cuánta VRAM
queda, y elige el mayor trozo que cabe (la mitad de lo que queda libre; el pool de expertos y el resto del
scratch se llevan la otra mitad).  El motor lo dice al arrancar:

```
maya-ik2: el lote del prefill: 256 tokens (el mayor que cabe en la VRAM libre)
```

`--batch-tokens N` lo fija (y si no cabe, la carga falla diciendo cuánto pidió y cuánto había).

**Por qué no un número fijo como los 8192 del fork.**  En el scratch del lote, las celdas reunidas de la
QSA son **una por token del trozo**: cada token elige sus propias celdas y las necesita guardadas.  El
scratch crece linealmente con el trozo, y un trozo de 8192 con un contexto de 4096 pediría **37 GB**: no
cabe en una tarjeta de 24 GiB.  El límite aquí es la memoria, no un número.

## Los fallos que ya están corregidos (y cómo se ضربieron)

Cada uno de estos salió de un run real en una GPU.  La lección que los une: **el `--check` no los
puede ver**, porque son trabajo de device o de una lista que se había quedado atrás.

| Síntoma | Causa | Dónde |
|---|---|---|
| `illegal memory access` en `gr_read` | la rama QSA del bind hacía `return` **antes** del bloque de pesos hc, así que las capas 3, 7, 11… se quedaron sin ellos | `bind.cpp` |
| `illegal memory access` en `kv_append_steps` | el kernel lee la tabla de RoPE, y el estado la tenía a `nullptr` con un comentario que decía que no hacía falta | `model.cu` (`alloc_qsa_state`) |
| `the PLE block: its weights could not be read` | la copia de los pesos a device usaba `cudaMemcpyDeviceToDevice` sobre el mmap del GGUF (memoria de host) | `model.cu` (`Loader::read`) |
| `layer 0: the file does not carry blk.0.attn_norm.weight` | con hiper-conexiones no hay norma plana: la norma la hace el mixer, y el bind la pedía igual | `bind.cpp` |
| `the tensor's width is not a whole number of blocks` | un tensor F32 de 2048 valores pasado por la comprobación de bloques | `model.cu` (`Loader::read`) |

Dos de ellos eran **listas duplicadas** que se habían separado: la del bind y la de la carga. Ahora
hay un test (`ik2_qwen4_bind_test`) que las compara nombre a nombre, para que la próxima divergencia
salta en el host y no en la GPU.

## Lo que aún no está probado en una GPU

Todo lo de arriba compila y enlaza, y la aritmética de cada pieza está fijada contra la referencia o
con un test de host. Pero **ningún kernel se ha ejecutado todavía**: no hay GPU en la máquina donde se
desarrolló esto. El primer run es el que dirá si el camino completo (el forward en lote, la residual
conectora, el PLE, el bloque MTP, el muestreo) da lo que debe.

Lo que **sí** está verificado, con datos del fichero real del modelo (el `IQ3_XXS` de GSQ-RCO):

* el **split**: 1053 tensores, y el bind los encuentra todos con su forma y un tipo legible;
* la **geometría**: 41 capas (40 + el bloque MTP), 2048 de ancho, 16 cabezas, 4 de KV, 256 expertos
  (8 por token), hc 4×256, el PLE con 3 n-gramas y 16 cabezas de 128 valores;
* la **tabla del PLE**: las dos del repo (Q8_0 y BF16) tienen la misma forma y caben en lo que la
  metadata pide;
* el **hash**: idéntico a llama.cpp, incluido el corte por EOS y el orden del `prev`;
* el **pack del drafter**: valida presencia, tipo y forma de cada tensor antes de usarlo.
