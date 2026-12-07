# MFlashKV — KV cache en SSD con co-diseño modelo–almacenamiento

Vendorizado en `third_party/MFlashKV/` (upstream: <https://github.com/MiniMax-AI/MFlashKV>, licencia MIT).
Paper: `third_party/MFlashKV/docs/MFlashKV-MiniMax.pdf` (MiniMax, 2026).

## Qué es

MFlashKV permite que kernels de acelerador (GPU NVIDIA vía CUDA/DOCA GPUNetIO, o Ascend 950 AIV vía UDMA) lean y escriban bloques de 4 KiB directamente en un SSD NVMe, sin trabajo de CPU por I/O en ninguno de los dos extremos. Un módulo de kernel (`mflashkv_target.ko`) en el host del SSD toma control exclusivo del controlador NVMe y exporta sus colas I/O; cada "IoLink" conecta un acelerador con un par de colas. La interfaz común es un array de descriptores `IoBatch` con dos fases en stream nativo: `submit_batches` (emite primera ola) y `finish_batches` (drena y completa el resto).

Componentes upstream:

- `include/mflashkv/` — headers públicos (batch, cuda, ascend, nvme, uapi).
- `src/cuda/` — backend NVIDIA (RoCEv2 RC QP, kernels de batch, RDMA).
- `src/ascend/` — backend Ascend (UDMA/URMA).
- `target/` — módulo de kernel para el host del SSD + `target_ctl`.
- `examples/` — read/write de bloques 4 KiB de ejemplo.
- `mflashkv/` (en la raíz de este repo) — paquete Go que refleja la UAPI userspace de `/dev/mflashkv_target` (structs, constantes, ioctls).

## Ideas clave del paper

Pensado para servir atención dispersa (sparse attention) con historiales KV de agentes multi-turno que ya no caben en HBM ni en DRAM de host:

1. **Lookahead entrenado de 2 capas**: predice las selecciones reales que consumirá la atención, eliminando correcciones inducidas por predicción y creando ventanas separadas para selección y para fetch.
2. **Compresión aprendida del índice + representación KV compartida y alineada a página**: el índice vive en HBM; cada bloque KV que falta cuesta exactamente una lectura de 4 KiB al SSD.
3. **Cache planner con un pool HBM exact-LRU compartido por GPU** entre capas y peticiones, calentado desde las selecciones de prefill, para acotar los misses por ventana.
4. **Transporte GPU-driven**: batches asíncronos a SSDs locales y remotos (el IoLink de arriba) sin CPU por I/O.

Resultados sobre MiniMax-M4 (clase 3T params): throughput de salida 1.5–1.8× frente a Janus (prefetching especulativo estado del arte) y −48–52% de latencia por token de salida, con KV almacenada en SSD en vez de HBM/DRAM extra.

## Relevancia para este motor

`inkling-custom-engine` ya sirve KV en FP8 (~5,5 GiB a `--ctx 344064` en RTX 3090 24 GB) y el contexto está limitado por HBM. MFlashKV es el candidato para descargar bloques KV fríos a NVMe local y ampliar contexto efectivo sin pagar DRAM de host. El bloque de 4 KiB alinea bien con páginas de KV cache; falta un planner LRU y un lookahead por capa.

## Build upstream

```sh
cd third_party/MFlashKV
make -j cuda DEPTH=256      # iniciador CUDA (Hopper+, DOCA 3.4, RoCEv2)
make -j ascend              # iniciador Ascend 950 AIV
make target TRANSPORT=verbs # módulo kernel en host del SSD
```

## Seguridad — leer antes de usar el target

`mflashkv_target.ko` toma **control exclusivo** del controlador NVMe seleccionado: hay que desmontar sistemas de archivos, desactivar swap y detener I/O de todos sus namespaces antes de cargarlo. Al descargar el módulo y rebindar el driver nativo, Linux recupera los dispositivos. **Una escritura sobrescribe el bloque de 4 KiB elegido** (puede ser metadatos de partición o de filesystem); usar solo en un SSD dedicado offline. Ver `third_party/MFlashKV/target/README.md` y el README upstream.
