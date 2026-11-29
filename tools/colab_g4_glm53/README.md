# GLM-5.3-Flash en Colab G4 — launcher Python

Script **Python multiplataforma** (Linux, macOS y Windows) que aprovisiona una
VM **Google Colab G4** (RTX PRO 6000 Blackwell 96 GB), compila Project Maya para
`sm_120`, descarga y empaqueta un EXL3 "abliterated" de GLM-5.3-Flash (321B-A18B)
junto al drafter DFlash2, arranca el servidor compatible OpenAI/Anthropic 
en `:8090` de la VM y abre un port-forward SSH **autoreparable** hacia 
`http://127.0.0.1:18100`. Opcionalmente mantiene la VM despierta con un watchdog
remoto y puede exponer el endpoint mediante un túnel Cloudflare público (opt-in).

Cuando `/v1/models` responde `200 OK`, imprime los endpoints locales, el nombre
del modelo, los snippets `OPENAI_*` / Claude Code y el comando de parada.

> **Aviso de uso**: esta herramienta está pensada para uso personal y local con
> tu propia cuenta de Colab. El **alojamiento público** del endpoint (exponerlo
> a terceros, compartirlo o revender el acceso) podría **infringir las reglas de
> uso de Google** y las condiciones del servicio de Colab. Úsalo bajo tu propia
> responsabilidad y no lo ofrezcas como servicio público.
>
> Tampoco elimina las limitaciones de Colab: la **disponibilidad de las tarjetas
> gráficas** (las G4 pueden agotarse y el launcher reintenta con backoff) y los
> **límites de duración de las sesiones** siguen existiendo. La sesión puede
> caducar o ser recuperada por la plataforma; reconecta con `tunnel` si la VM sigue
> vivo y para siempre la sesión con `stop` cuando termines.

## Modelos utilizados y por qué

El launcher no usa un único modelo, sino **un modelo principal más un drafter**.
Ambos se eligen para que el par completo quepa en la G4 (RTX PRO 6000 Blackwell,
96 GB de VRAM) con el excedente en RAM de la VM, y para poder servirlo con
Project Maya desde el primer arranque.

### Modelo principal: GLM-5.3-Flash EXL3 (MikeRoz, "Uncensored")

Se usan los packs EXL3 **h6** de `MikeRoz` en tres cuantizaciones. Es un MoE de
321B parámetros con ~18B activos por token, convertido a EXL3 para que Maya lo
empaquete sin copiar (`exl3_pack.py`, zero-copy) y lo ejecute con sus kernels
nativos de expertos. Las variantes "Uncensored" son las que usa el patch
upstream del que deriva este launcher.

| Tier (`start <tier>`) | Repositorio HF | Shards / tamaño | `--spec-min-p` | Config generada | Perfil upstream (131K) |
|---|---|---:|---:|---|---|
| **2.51** (default) | `MikeRoz/GLM-5.3-Flash-Uncensored-2.51bpw-h6-exl3` | 13 / ~105 GB | 0.95 | `maya-2.51bpw-131k.json` | 102.3 tok/s, prefill 1190 / 2255 tok/s |
| **3.05** | `MikeRoz/GLM-5.3-Flash-Uncensored-3.05bpw-h6-exl3` | 15 / ~126 GB | 0.90 | `maya-3.05bpw-131k.json` | ~89–95 tok/s, prefill 1139 / 2258 tok/s |
| **4.05** | `MikeRoz/GLM-5.3-Flash-Uncensored-4.05bpw-h6-exl3` | 23 / ~165 GB | 0.95 | `maya-4.05bpw-131k.json` | 71.8 tok/s, prefill 819 / 2164 tok/s |

**Por qué tres tiers**: es un compromiso explícito entre velocidad, calidad y
espacio en el NVMe efímero. `2.51` es el más rápido y el que cabe con más holgura
(default); `3.05` equilibra; `4.05` da más calidad pero ocupa ~165 GB en disco y
casi la mitad de tok/s. El `spec-min-p` es la probabilidad mínima del drafter para
aceptar la especulación: baja un poco en `3.05` porque su distribución acepta
menos drafts con el mismo umbral.

### Drafter: GLM-5.3-Flash-DFlash2-Q4_K_M

- Repo: `Anbeeld/GLM-5.3-Flash-DFlash2-GGUF`, archivo
  `GLM-5.3-Flash-DFlash2-Q4_K_M.gguf` (~0,7 GB), fijado en el commit
  `f3569acb7f9cee95e66d24442d75536eb00ab842`.
- Se pasa a Maya con `--dflash` junto a `--spec-min-p`, `MAYA_GLM_NGRAM_DRAFT=1`
  y `MAYA_GLM_DSA_GRAPHS=1`.
- **Por qué**: DFlash2 es el drafter de la familia Flash; con speculative
  decoding multiplica el decode sin cambiar la salida. Q4_K_M es suficiente y
  deja el coste de memoria del drafter en ~0,7 GB, frente a los 2,4 GB de BF16.
  El commit fijado evita que una actualización del repo cambie la GPU o la
  precisión entre sesiones.

### Contexto y KV

- Por defecto **131072 tokens** con KV `k8v4` (claves 8-bit, valores 4-bit) y
  `--vram-reserve-mib 200`, que es la combinación de referencia del upstream.
- Con `--ctx 262144` se cambia a KV `int8` y `--kv-resident 20480`: no cabe todo
  en VRAM, así que se residentiza una parte y el resto se desplaza a RAM.
- `--glm-ram-resident` mantiene los expertos en RAM; `MAYA_GLM_CPU_LANE=18` y
  `MAYA_GLM_PCIE_SHARE=0.00` son los ajustes de CPU/PCIe del patch upstream.

### Lo que **no** se está usando todavía

`docs/COLAB_G4_BASALT.md` evalúa cambiar el motor por Basalt con el pack
`Qwen3.8-FN-NVFP4-DQ6_K.basalt`. Es solo un documento de viabilidad: **no está
integrado**, y sería otro modelo (Qwen3.8-Flash-Next), no GLM-5.3. Las cifras de
esta sección son de referencia del upstream en G4, no medidas por este launcher.

## Requisitos

- Cuenta de Google Colab con Compute Units (Pro / AI Pro / AI Ultra).
- `google-colab-cli` (`colab`) instalado y autenticado. Se busca en `COLAB_BIN`,
  luego en el `PATH`, y por defecto en `~/.local/bin/colab` (`colab.exe` en Windows).
- OpenSSH: `ssh` y `ssh-keygen` (en Windows, el cliente OpenSSH incluido).
- Si no existe `~/.ssh/id_ed25519_colab`, se genera automáticamente
  (`COLAB_SSH_KEY` permite cambiar la ruta).

## Uso

Desde esta carpeta (o desde cualquier directorio, indicando la ruta al script):

```bash
# Linux / macOS
python3 colab_g4.py start                       # 2.51 bpw, 131K, puerto 18100
python3 colab_g4.py start 3.05                  # equilibrado
python3 colab_g4.py start 4.05 --ctx 262144    # calidad Q4, contexto largo
python3 colab_g4.py start 2.51 --bg             # túnel en segundo plano
python3 colab_g4.py start --keepalive           # + watchdog remoto (VM despierta)
python3 colab_g4.py keepalive glm53 18100 --bg  # reenganchar el watchdog
python3 colab_g4.py tunnel glm53 18100 --bg     # reconectar tras dormir el portátil
python3 colab_g4.py stop                        # cerrar túnel/watchdog y cortar facturación
```

```bat
:: Windows
py colab_g4.py start
py colab_g4.py start 3.05 --ctx 262144
py colab_g4.py start --keepalive
py colab_g4.py keepalive glm53 18100 --bg
py colab_g4.py tunnel glm53 18100 --bg
py colab_g4.py stop
```

Opciones comunes: `--ctx 131072|262144`, `--port N`, `--session NAME`,
`--no-wait` (no esperar a que haya G4 libre), `--keepalive` (watchdog remoto),
`--tunnel ssh|cf` (por defecto `ssh`). `REMOTE_PORT` cambia el puerto
remoto (por defecto `8090`); `COLAB_MAX_ATTEMPTS`, `COLAB_RETRY_BASE` y
`COLAB_WAIT_CAP` controlan los reintentos de asignación G4.

## Watchdog remoto y `--keepalive`

Colab puede recoger la VM cuando el kernel de Jupyter lleva ~20 min inactivo,
aunque el túnel SSH siga reconectando. `--keepalive` lanza un daemon local que
ejecuta el watchdog de `remote_provision.py` en slices de 15 min mediante
`colab exec`: emite un heartbeat cada 60 s (mantiene ocupado el kernel), comprueba
`/v1/models` y reinicia el servidor Maya si muere. Si elegiste Cloudflare,
también reabre el túnel y guarda la URL nueva en el meta. `stop` detiene el
watchdog, el túnel y la sesión. El modo se guarda en el archivo de metadatos
(`TUNNEL_MODE`, `WATCHDOG`, `CLOUDFLARE_URL`) y se reutiliza al reconectar.

## Túnel Cloudflare (opt-in)

`start --tunnel cf` abre un **Quick Tunnel público** (`https://*.trycloudflare.com/v1`)
en la VM. No es el modo por defecto. **Aviso importante**: el servidor Maya
acepta cualquier cadena `Bearer`, así que la URL pública **no está realmente
autenticada**. Úsala solo para pruebas personales, no la compartas ni la ofrezcas
como servicio; puede infringir las condiciones de Google Colab (ver aviso arriba).
El modo `ssh` sigue siendo local y recomendado.

## Endpoints tras el `200 OK`

| Servicio | URL |
|---|---|
| OpenAI | `http://127.0.0.1:18100/v1` |
| Anthropic | `http://127.0.0.1:18100` (`/v1/messages`) |
| Web UI + monitor Maya | `http://127.0.0.1:18100/` |
| API key | `sk-local` (cualquier cadena no vacía) |
| Modelo | `glm-5.3-flash-uncensored-<tier>bpw` |

El estado del PID, log y metadatos del túnel viven en el directorio temporal
del sistema con el nombre `colab-tunnel-<sesion>-<puerto>`.

## Diferencias respecto a los scripts bash

- Un único CLI Python en vez de `start.sh` / `tunnel.sh` / `stop.sh`. No queda código bash incrustado: el aprovisionamiento de la VM es `remote_provision.py`, un segundo archivo Python que se envía por `stdin` a `ssh ... python3 -`. `apt-get`, `cmake`, `pip` y `pkill` se lanzan con `subprocess` desde Python.
- Rutas y procesos multiplataforma (`pathlib`, `tempfile`, `shutil.which`,
  `subprocess` sin `shell=True`; `taskkill` en Windows, `pkill` en Unix).
- El aprovisionamiento remoto se envía por `stdin` a `ssh ... python3 -`, sin
  archivos temporales locales ni bash incrustado.
- Los snippets de entorno usan `set VAR=...` en Windows y `export VAR=...` en Unix.
- La lógica remota (compilación, descarga, pack, configuración y carga) es la
  misma del patch upstream; los `configs/` se copian tal cual. Archivos: `colab_g4.py` (CLI local), `remote_provision.py` (VM), `test_colab_g4.py` (smoke tests) y `configs/`.

## Rendimiento de referencia (upstream, G4)

| Quant | Contexto | Decode | Prefill 2K / 8K |
|---|---|---:|---:|
| 2.51 bpw | 131K | **102.3 tok/s** | 1190 / 2255 tok/s |
| 3.05 bpw | 131K | ~89–95 tok/s | 1139 / 2258 tok/s |
| 4.05 bpw | 131K | 71.8 tok/s | 819 / 2164 tok/s |

Consumo medido: **10.05 CU/hora**. Carga en frío: 10–20 min según el quant.
Detalles y comparativas completas en el [README upstream](https://github.com/alesha-pro/tools/blob/main/colab-g4-glm53/README.md).

## Coste de referencia: G4 frente a H100

Otra razón para usar la G4 es económica: **tiene más VRAM que una H100 y sale
más barata** por hora. Cifras orientativas (precios aproximados, pueden variar
según plan, región y proveedor; Colab factura en Compute Units, de ahí el
consumo de 10.05 CU/hora medido arriba):

| GPU | VRAM | Precio aprox. / hora |
|---|---:|---:|
| NVIDIA H100 | 80 GB | **~$2.50** |
| Colab G4 (RTX PRO 6000 Blackwell) | **96 GB** | **~$2.00** |

Para un MoE de 321B parámetros como GLM-5.3-Flash, esos 16 GB extra de VRAM
permiten mantener más expertos residentes y mandar menos a RAM por PCIe; junto
con el menor precio, la G4 es la opción natural de este launcher. Recuerda que
el precio real depende del plan de Colab y de que la sesión siga viva: por eso
importan el watchdog y el comando `stop` para cortar la facturación.
