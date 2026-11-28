# Viabilidad: usar Basalt como motor en el launcher de Colab G4

Estado: **documento de viabilidad únicamente**. No se ha modificado código.
Fecha: 2026-11-28. Datos verificados contra `jesdga95/basalt` @ `f006d61`
(release `v0.6.0`) y la API de Hugging Face.

## Resumen ejecutivo

Es técnicamente posible, pero **no es un cambio de motor aislado**: Basalt no
sabe ejecutar GLM-5.3-Flash. Hoy `tools/colab_g4_glm53/` aprovisiona
`project-maya`, descarga un EXL3 de GLM-5.3-Flash (321B-A18B) más el drafter
DFlash2 y genera `maya-glm53.json`. Para usar Basalt hay que cambiar también el
modelo por uno de los suyos — el candidato natural es
**Qwen3.8-Flash-Next NVFP4-DQ6_K** (`Qwen3.8-FN-NVFP4-DQ6_K.basalt`, 131,7 GB).

La infraestructura del launcher sí se reutiliza casi entera: asignación de G4
con reintentos, port-forward SSH autoreparable, watchdog remoto,
`--keepalive`, túnel Cloudflare opt-in y metadatos persistentes. Lo que cambia
es el aprovisionamiento de la VM, el pack de pesos y la configuración del
servidor.

## Qué cubre Basalt (verificado)

- Modelos: Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash, Qwen3.8-27B, Hy4-flash,
  Inkling 2 Mini, ERNIE-5.5-Flash y Gemma 4. **GLM-5.3 no figura**.
- Hardware: NVIDIA Blackwell `sm_120` en Linux/Windows x64 (y `sm_121` en DGX
  Spark). La G4 (RTX PRO 6000 Blackwell 96 GB) encaja.
- Requisitos: **CUDA 13**, driver Linux r580 ≥ 580.95.05, CMake 3.24+ y GCC 13+
  solo si se compila. Python 3.10+ para el servidor.
- Distribución: releases con `basalt-v0.6.0-linux-x64.tar.gz` (~80 MB) que
  incluyen `bin/`, `serve/`, `tools/`, `data/`, `docs/` y `requirements.txt`.
  **No incluyen librerías CUDA ni entorno Python**.
- Servidor: habla **OpenAI y Anthropic** (`/v1`, `/v1/messages`), expone
  `/health`, `/metrics` y página de stats. `--api-key` (o `--api-key-file`) da
  autenticación real, a diferencia del `sk-local` de Maya, que acepta cualquier
  cadena.
- Config `version: 2`: `models[].model`, `gpu`, `max-context`, `kv`, `engine`,
  `server.port`. Las rutas son relativas al archivo de configuración.
- Drafting: MTP activo por defecto si el pack trae el drafter; `--spec 8` por
  defecto, `--spec 0` lo desactiva.
- Los expertos que no caben en VRAM se dejan en RAM del host con tier
  adaptativo; por eso importa la RAM de la VM.

## Tamaños de pack (Hugging Face `jesdga/Qwen3.8-Flash-Next-Basalt`)

| Pack | Tamaño | Uso previsto |
|---|---:|---|
| `Qwen3.8-FN-NVFP4-DQ6_K.basalt` | **131,7 GB** (≈122,7 GiB) | Recomendado; el default de Basalt |
| `Qwen3.8-FN-NVFP4-DQ8.basalt` | 132,4 GB | Denso Q8_0, menor KLD, más lento |
| `Qwen3.8-FN-UD-IQ1_S.basalt` | 70,4 GB | Alternativa si aprieta disco o RAM |
| `Qwen3.8-FN-Q8_0.basalt` | 192,2 GB | Solo con mucho espacio |

El tokenizer viene dentro del pack, así que no hay que descargarlo aparte.

## Comparativa frente al launcher actual

| Pieza | Hoy (Maya) | Con Basalt |
|---|---|---|
| Adquisición del motor | `git clone` + `cmake` + build sm_120 | descargar release `~80 MB`, sin compilar |
| CUDA en la VM | el que traiga la imagen de Colab (12.x) | hace falta CUDA 13 (cudart + cuBLAS) en la VM |
| Motor | `project-maya/build/maya` | `basalt-v0.6.0-linux-x64/bin/basalt` |
| Servidor | `python serve/server.py --engine maya --config maya-glm53.json` | `bin/basalt serve --config basalt_config.json` |
| Pesos | EXL3 2.51/3.05/4.05 bpw + DFlash2 (~126 GiB) | pack `.basalt` (131,7 GB para NVFP4-DQ6_K) |
| Config | `maya-glm53.json` (`--glm-pack`, `--dflash`, `spec_min_p`) | `basalt_config.json` v2 (`model`, `kv`, `max-context`, `server.port`) |
| Contexto | 131072 / 262144, `k8v4` o `int8` | `--max-context 262144`, `--kv int8` |
| Drafting | DFlash2 GGUF | MTP incluido en el pack |
| API key | `sk-local`, no validada | `--api-key` real (Bearer / `x-api-key`) |
| Health | `/v1/models` | `/health` o `/v1/models` |
| Endpoints | OpenAI `/v1`, Anthropic raíz | OpenAI `/v1`, Anthropic `/v1/messages` |

## Configuración propuesta (si se implementa)

`basalt_config.json`:

```json
{
  "version": 2,
  "models": [{
    "model": "models/Qwen3.8-FN-NVFP4-DQ6_K.basalt",
    "gpu": "0",
    "max-context": 262144,
    "kv": "int8"
  }],
  "engine": { "resident-experts": true },
  "server": { "host": "127.0.0.1", "port": 8090 }
}
```

Arranque:

```sh
bin/basalt serve --config basalt_config.json \
  --host 127.0.0.1 --port 8090 \
  --api-key-file /content/basalt_api_key
```

El puerto remoto 8090 coincide con el `REMOTE_PORT` actual, así que el
port-forward `127.0.0.1:<port> -> VM:8090` y el watchdog no tendrían que cambiar.

## Plan propuesto (no ejecutado)

1. Añadir `--engine basalt` a `colab_g4.py`, manteniendo Maya como default.
2. Crear `remote_provision_basalt.py`, hermano de `remote_provision.py`, con
   pasos: verificar driver y CUDA 13; descargar y descomprimir el release;
   crear `.venv` e instalar `requirements.txt`; descargar el pack con
   `hf download`; escribir `basalt_config.json`; arrancar `basalt serve`;
   esperar `/health`.
3. Reutilizar `create_session`, `ssh_args`, `tunnel`, `keepalive`, el meta
   persistente y el túnel Cloudflare con `--api-key` real.
4. Adaptar el watchdog: health `/health`, reinicio de `basalt serve` y
   auto-heal de cloudflared.
5. Nuevos flags: `--pack nvfp4-dq6-k|iq1-s`, `--ctx 262144`, `--kv int8`,
   `--parallel N` (Flash-Next admite hasta 8, con `kv int8` si N > 1).
6. Tests host-side (generación de config, flags, parseo de URL) + CI, y una
   validación real en G4 antes de cualquier comparativa de rendimiento.

## Riesgos y puntos a validar en una sesión G4 real

- **CUDA 13**: las imágenes de Colab suelen traer 12.x. El release no incluye
  `cudart`/`cuBLAS`; hay que instalar los runtime de CUDA 13 y ponerlos en la
  ruta de librerías. Comprobar antes con `nvidia-smi` que el driver es ≥
  580.95.05; si no, el binario no arranca.
- **Espacio**: 131,7 GB de pack en el NVMe efímero. Ya movemos ~126 GiB con GLM,
  así que previsiblemente cabe, pero hay que medir el espacio libre real.
- **RAM**: los expertos que no caben en 96 GB de VRAM van a RAM del host. Hay
  que confirmar cuánta RAM expone la G4 y ajustar `ram-reserve-mib` / `kv`.
- **Tiempo de descarga y carga**: primer arranque de un pack de ~132 GB; el
  watchdog y el timeout de `colab exec` deben dimensionarse en consecuencia.
- **Cambio de modelo**: Qwen3.8-Flash-Next no es GLM-5.3; cualquier comparativa
  tok/s sería entre modelos distintos, no entre motores sobre los mismos pesos.

## Alternativas descartadas

- **Compilar Basalt desde fuente** en la VM (`-DBASALT_MODELS=qwen4exp`): requiere
  CUDA 13 + GCC 13 y mucho tiempo de build; el release archive evita todo eso.
- **Añadir GLM-5.3 a Basalt**: exige adapter, `ModelSession`, dialect y kernels
  nuevos, además de fixtures y tests de paridad
  (`docs/architecture/adding-a-model.md`). Proyecto de desarrollo, no de
  launcher.
- **Pack Q8_0 (192,2 GB)**: descartado por espacio.

## Decisión registrada

El usuario eligió **solo documento de viabilidad**, sin cambios de código, con
`Qwen3.8-FN-NVFP4-DQ6_K` como pack de referencia para una futura implementación.

## Referencias

- Basalt: <https://github.com/jesdga95/basalt>
- Releases: <https://github.com/jesdga95/basalt/releases> (`v0.6.0`)
- Requisitos y plataformas: `docs/platforms.md` y `docs/building.md`
- Modelo Flash-Next: `docs/models/qwen38-flash-next.md`
- Configuración: `docs/configuration/index.md` y `docs/configuration/examples.md`
- Pack: <https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt>
