# SealKV — referencia host-only de compresión de KV trellis-codeada

Referencia host-only de **SealKV** (Yang, Dao, Netravali, Saha, Balín; [arXiv:2612.02036](https://arxiv.org/abs/2612.02036), dic 2026): compresión de la caché KV por **cuantización trellis-codeada** (CPTC) — rotación RHT, resta de media por bloque (BMS), escalado por token, Viterbi tail-biting, matemática de la atención fusionada y contabilidad de bits. Sin CUDA: `tests/ik2_sealkv_test.cpp` verifica todo el pipeline en gaussianas sintéticas. El lado device — el codificador Viterbi fusionado y los kernels de atención con dequantización fusionada por cada `(bK, bV)` — necesita GPU y vive fuera de este archivo (los kernels de atención del motor despacharían a través de él cuando existan).

## Qué implementa

| Parte del paper | Aquí | Verificación |
|---|---|---|
| Frame: sink `[0,P)` BF16, middle sellado, window `[N−W,N)` BF16; sellado cuando `N−Δ−P ≡ 0 (mod B)` | `Frame`/`frame_layout`/`seal_due` | layout exacto (N=1000/1008) |
| RHT: `R = H_D diag(s)`, signos balanceados (semilla 0) | `rht_signs`/`rht_rotate` (butterfly O(D log D)) | ortogonalidad (preserva productos internos/normas), balance D/2 |
| BMS: media por canal del bloque, record `(m, u)` offset-binary de `beta_mu` bits | `mean_record`/`mean_reconstruct` | round-trip acotado por `m/2` |
| Codebook `C_L`: 2^L niveles Lloyd-Max para N(0, σ²) | `codebook_lloyd` (fórmula exacta con `erf`) | monotón, simétrico, b_eff escalar 8.800 a 10 bits |
| CPTC (Ec. 1): bitstream circular, ventana L bits avanza b bits/valor, Viterbi tail-biting | `viterbi_encode` (fixed-point, rápido) + `viterbi_encode_exact` (enumeración 2^S, óptimo global) | **exacto == fuerza bruta** (3 casos pequeños); fast ≤ 2.5× exacto; ventana cola acotada; monotón en b |
| Seal por token: `e = x − mu_hat`, `rho = std(e)`, `a = BF16(rho/σ_C)`, códigos = Viterbi(σ_C·e/rho) | `seal_token`/`decode_token` | round-trip `err/sig = 0.007` a b=4 (casi sin pérdidas, como el paper ≥3 bits) |
| Atención fusionada (Ecs. 6-7): scores con `a·(q·k̄) + q·muK`, softmax online, rank-1 por bloque | `fused_attention` | coincide con la referencia directa |
| Contabilidad (Ec. 5): `r = b + 16/D + (1/B)(β_μ + 16/D + π)` | `sealed_bits_per_value` | 4.3828125 exacto; ratio 2-bit vs BF16 = 6.71× (paper: 6.6×) |

Hiperparámetros del backend servido del paper (Apéndice H): `B=16`, `P=128`, `W=256`, `L=10`, `T=D=128`, `(bK,bV) ∈ {(4,4),(4,2),(2,2)}`, `β_μ=4`, `σ_C=2.0008`.

## Nota honesta sobre los números del paper

Esta referencia optimiza la **Ec. 1 tal cual está escrita** (búsqueda verificada óptima contra fuerza bruta). Los bits-efectivos de la Table 1 del paper (3.79 a L=10, b=4) provienen de la construcción específica de **CPTC** (Balín 2026, "built into AWS Trainium 4"), que el paper de SealKV no especifica completamente (su codebook: 127 valores distintos, σ=2.0008, ±6.75). Con el codebook Lloyd-Max de esta referencia, el trellis da ~2.3-2.8 bits-efectivos a b=4 en gaussianas i.i.d. — **no comparar contra la Table 1**. Lo que sí se verifica y coincide con el paper cualitativamente: round-trip casi sin pérdidas a b≥4 (err/sig 0.007) y el ratio de memoria 6.6-6.7× a 2 bits.

## Compilar y probar

```bash
g++ -std=c++20 -Wall -Wextra tests/ik2_sealkv_test.cpp -o /tmp/ik2_sealkv_test && /tmp/ik2_sealkv_test
# o vía ctest (target ik2_sealkv_test cableado en CMakeLists.txt)
ctest --test-dir build -R ik2_sealkv
```

## Relación con el motor (coexiste, no sustituye)

- Ninguna fuente del motor incluye `ik2_sealkv.cuh`; el comportamiento por defecto no cambia. La ruta KV del motor (`IK2_KV=f16/fp8/turbo6`, `kv_row_bytes`) queda intacta.
- Si algún día hay kernels device, SealKV entraría como un `Format` adicional de la seam `kv` (`ik2_kv.cuh`) más los kernels fusionados; el frame/BMS/escalado/contabilidad ya están verificados aquí.
- `seal_token`/`decode_token` son host-only y deterministas: sirve como oracle para los kernels device cuando existan.

## Fuera de alcance (intencional)

- Kernels device: Viterbi fusionado con normalización/nibble-packing/store, atención con dequant en registros, stage asíncrono — requieren GPU.
- Integración en el decode loop del motor (sellado por paso, ring buffer del window) — requiere GPU + pesos.
- La construcción CPTC específica de Balín 2026 (codebook de 127 valores, trellis de 2^{L−b} estados) — no especificada en el paper de SealKV.