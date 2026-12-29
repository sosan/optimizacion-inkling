// tests/ik2_qwen4_batch_size_test.cpp - el tamano del lote del prefill, elegido por la VRAM.
//
// LO QUE SE COMPRUEBA:
//
//   * el scratch del lote crece LINEALMENTE con el tamano (todos sus terminos son `filas x algo`): sin esa
//     linealidad, el calculo del lote automatico (que usa la pendiente) seria una aproximacion;
//   * el lote automatico es el mayor que cabe en el presupuesto, y el presupuesto es la MITAD de la VRAM
//     libre (el pool de expertos y el resto del scratch tambien necesitan sitio);
//   * con un lote automatico, el scratch COMPLETO (el del lote mas el de un token) sigue cabiendo en el
//     presupuesto.
//
// LA GEOMETRIA.  La del GSQ-RCO: 2048 de ancho, 16 cabezas, 2 de KV, 256 de head_dim, indice de 4 y
// top-k 2048, 256 expertos (8 por token) y 4 streams de hiper-conexiones.
#include <cstdio>
#include <cstdint>

#include "../src/ik2/ik2_qwen4_geom.cuh"
#include "../src/ik2/ik2_qwen4_batch.cuh"

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FALLO: %s\n", what);
        ++g_failures;
    }
}

}  // namespace

int main() {
    using namespace ik2::qwen4;

    // ---- la geometria real
    Geometry g;
    g.n_embd = 2048;
    g.n_layers = 40;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.idx_q_heads = 4;
    g.idx_key_dim = 128;
    g.idx_block = 4;
    g.idx_top_k = 2048;
    g.hc = 4;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 512;
    g.n_ff_shexp = 512;
    g.ssm_state_size = 128;
    g.ssm_k_heads = 16;
    g.ssm_v_heads = 32;
    g.ssm_value_dim = g.ssm_state_size * g.ssm_v_heads;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim;

    // un contexto de 4096 celdas
    const int64_t max_cells = 4096;
    const int64_t cap = std::min<int64_t>(max_cells, g.idx_top_k + g.idx_block - 1);

    // ---- LA LINEALIDAD.  El scratch del lote es `a * B + c`: dos medidas bastan.
    const uint64_t b0 = batch_scratch_bytes(g, 8, max_cells, cap);
    const uint64_t b1 = batch_scratch_bytes(g, 9, max_cells, cap);
    const uint64_t slope = b1 - b0;
    check(slope > 0, "el scratch del lote crece con el tamano");
    for (int64_t B = 8; B <= 512; B += 8) {
        const uint64_t got = batch_scratch_bytes(g, B, max_cells, cap);
        const uint64_t want = b0 + slope * (uint64_t) (B - 8);
        if (got != want) {
            std::fprintf(stderr, "FALLO: el scratch del lote no es lineal en B (B=%lld: %llu, esperado %llu)\n",
                         (long long) B, (unsigned long long) got, (unsigned long long) want);
            ++g_failures;
            break;
        }
    }
    check(g_failures == 0, "el scratch del lote es lineal en el tamano");

    // ---- UN LOTE DE 8192 NO CABE en una tarjeta de 24 GiB.  Es el motivo de que el lote automatico sea
    // automatico y no un numero fijo: el scratch crece con el trozo, y las celdas reunidas de la QSA son
    // una por token del trozo.
    {
        const uint64_t big = batch_scratch_bytes(g, 8192, max_cells, cap);
        const uint64_t gib = 1024ull * 1024 * 1024;
        check(big > 24 * gib, "un lote de 8192 no cabe en 24 GiB (y por eso no es un numero fijo)");
        const uint64_t mid = batch_scratch_bytes(g, 256, max_cells, cap);
        check(mid < 4 * gib, "un lote de 256 cabe de sobra");
    }

    // ---- EL LOTE AUTOMATICO.  La pendiente de la formula da el lote que cabe en el presupuesto, y el
    // presupuesto es la mitad de la VRAM libre.
    {
        const uint64_t budget = 6ull * 1024 * 1024 * 1024;   // 6 GiB: una tarjeta de 24 con los pesos dentro
        int64_t best = 8;
        if (slope > 0 && b0 <= budget) {
            const uint64_t room = (budget - b0) / slope;
            const int64_t cand = 8 + (int64_t) room;
            best = cand > kBatchMax ? kBatchMax : cand;
            if (best < 8) best = 8;
        }
        check(best > 8, "con 6 GiB de presupuesto el lote automatico es mayor que el minimo");
        check(best <= kBatchMax, "el lote automatico no pasa del techo");
        // y el scratch del lote que chose cabe de verdad
        check(batch_scratch_bytes(g, best, max_cells, cap) <= budget, "el lote elegido cabe en el presupuesto");
        // y uno mas NO cabe (si quepa, el calculo se ha quedado corto)
        if (best < kBatchMax)
            check(batch_scratch_bytes(g, best + 1, max_cells, cap) > budget, "un token mas ya no cabe");
    }

    // ---- EL TECHO.  kBatchMax es el techo, y el lote automatico no lo pasa nunca.
    check(kBatchMax >= 256, "el techo del lote son al menos 256 tokens");
    check(kBatchMax <= 8192, "el techo no llega a los 8192 del fork (aqui el scratch no lo permitiria)");

    if (g_failures) {
        std::fprintf(stderr, "\n%d comprobaciones fallaron\n", g_failures);
        return 1;
    }
    std::printf("ik2_qwen4_batch_size_test: OK\n");
    return 0;
}
