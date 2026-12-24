// tests/ik2_qwen4_scratch_test.cpp - la aritmetica del scratch de una capa, con la geometria REAL.
//
// `layer_scratch_bytes` (en el header, inline) y el carve (en el .cu) son DOS aritmeticas que tienen que dar
// el mismo numero.  Si el carve asigna de menos, es un desbordamiento de heap que solo se ve cuando el modelo
// es lo bastante grande para llegar al final del buffer - y entonces sale texto basura, no un error.
//
// El caso mas dificil es una PARTICION mal hecha que deja la SUMA bien: con hc_dim 8192 y hc_lr 256,
// intercambiar xq (hc_dim*2) y lq (hc_lr*2) da el mismo total.  Por eso se compara region a region contra la
// aritmetica del kernel (transcrita de gr_workspace_init, que vive en un .cu y no se puede enlazar aqui), y
// se usa `gr_ws_regions` - la funcion que la formula de la capa usa de verdad - no una copia local.
#include "ik2_qwen4_layer.cuh"

#include <array>
#include <cstdio>
#include <cstdlib>

static int g_fails = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fails;                                                        \
        }                                                                     \
    } while (0)

// la geometria del artifact real (GSQ-RCO IQ3_XXS): los numeros de `describe(g)`.
static ik2::qwen4::Geometry real_geometry() {
    ik2::qwen4::Geometry g;
    g.n_embd = 2048;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 512;
    g.n_ff_shexp = 512;
    g.hc = 4;
    g.hc_lr = 256;
    g.ssm_state_size = 128;
    g.ssm_k_heads = 16;
    g.ssm_v_heads = 32;
    g.ssm_d_conv = 4;
    g.ssm_conv_channels = 2 * 16 * 128 + 32 * 128;
    g.ssm_value_dim = 32 * 128;
    return g;
}

// Las cinco regiones del workspace de gr_read, region a region, contra la aritmetica del kernel.
static void test_hc_workspace_fits() {
    const ik2::qwen4::Geometry g = real_geometry();
    CHECK(g.hc > 0);

    const uint64_t hc_dim = (uint64_t) g.hc * (uint64_t) g.n_embd;

    // lo que la formula de la capa usa de verdad
    const std::array<uint64_t, 5> al = ik2::qwen4::gr_ws_regions(g);
    uint64_t inline_ws = 0;
    for (uint64_t a : al) inline_ws += a;

    // la aritmetica del kernel, transcrita de gr_workspace_init (src/kernels/cuda/gr.cu)
    const size_t ksz[5] = {(size_t) hc_dim * 4, (size_t) hc_dim * 2, (size_t) g.hc_lr * 2,
                           (size_t) hc_dim * 4, (size_t) g.hc_lr * 4};
    uint64_t kernel_ws = 0;
    for (size_t k : ksz) kernel_ws += (k + 15) & ~(size_t) 15;

    std::printf("hc: workspace capa=%llu kernel=%llu (hc_dim=%llu, hc_lr=%llu)\n",
                (unsigned long long) inline_ws, (unsigned long long) kernel_ws,
                (unsigned long long) hc_dim, (unsigned long long) g.hc_lr);
    CHECK(inline_ws == kernel_ws);

    // REGION A REGION: la suma puede cuadrar con la particion mal.  Cada region lleva SU tamano.
    for (int k = 0; k < 5; ++k) CHECK(al[k] == ((ksz[k] + 15) & ~(size_t) 15));
}

// La formula crece con la geometria: un termino con una constante se cazaria aqui.
static void test_scales_with_geometry() {
    ik2::qwen4::Geometry a = real_geometry();
    ik2::qwen4::Geometry b = real_geometry();
    b.n_embd = 4096;
    b.n_head = 32;
    b.n_ff = 1024;
    b.n_ff_shexp = 1024;
    b.ssm_value_dim = 64 * 128;
    b.ssm_conv_channels = 2 * 16 * 128 + 64 * 128;
    const uint64_t ba = ik2::qwen4::layer_scratch_bytes(a);
    const uint64_t bb = ik2::qwen4::layer_scratch_bytes(b);
    std::printf("scratch: n_embd 2048 -> %llu bytes, n_embd 4096 -> %llu bytes\n",
                (unsigned long long) ba, (unsigned long long) bb);
    CHECK(bb > ba);
}

// Con hc == 0 no se reserva ni el inject ni el workspace; con hc > 0, si.
static void test_hc_gating() {
    ik2::qwen4::Geometry a = real_geometry();
    ik2::qwen4::Geometry b = real_geometry();
    b.hc = 0;
    b.hc_lr = 0;
    CHECK(ik2::qwen4::layer_scratch_bytes(a) > ik2::qwen4::layer_scratch_bytes(b));
}

int main() {
    test_hc_workspace_fits();
    test_scales_with_geometry();
    test_hc_gating();
    if (g_fails) {
        std::fprintf(stderr, "%d checks failed\n", g_fails);
        return 1;
    }
    std::printf("all OK\n");
    return 0;
}
