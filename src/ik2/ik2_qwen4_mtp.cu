// ik2_qwen4_mtp.cu - the MTP block on the device.
//
// The join is two norms, a concatenation and one matrix-vector product, so it is a handful of element-wise
// kernels plus a gemv - nothing that needs a kernel of its own beyond the ones the trunk already has.  What
// the block adds to the model is the ORDER (enorm on the embedding, hnorm on the previous hidden) and the
// weights, both of which the host reference pins down.
#include "ik2_qwen4_mtp.cuh"

#include "ik2_head_proj.hpp"
#include "ik2_kernels.cuh"
#include "ik2_qwen4_layer.cuh"
#include "ik2_qwen4_model.cuh"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/gr.hpp"

#include <cuda_runtime.h>

#include <vector>

namespace ik2::qwen4 {

namespace {

/// The concatenation of two rows, each already normalised.  One thread per output column.
__global__ void join_kernel(float* joined, const float* e, const float* h, int64_t d) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * d) return;
    joined[i] = i < d ? e[i] : h[i - d];
}

/// THE STACK'S NORM.  The MTP's `hnorm` is a gamma over the WHOLE stack ([hc][n_embd]), and the norm reduces
/// over all of it - NOT per stream (the trunk's hc norms are per stream; this one is not, because the
/// reference's `h` is the flat [hc*n_embd] vector and its norm runs over that whole vector).
///
/// One block; the sum of squares is a block reduction over the entire stack.
__global__ void mtp_stack_norm_kernel(const float* __restrict__ R, const float* __restrict__ gamma, float eps,
                                      int64_t n_embd, int64_t hc, uint16_t* __restrict__ out16) {
    __shared__ float scratch[32];
    __shared__ float part[32];
    const int64_t total = hc * n_embd;
    float ss = 0.0f;
    for (int64_t i = threadIdx.x; i < total; i += blockDim.x) {
        const float v = R[i];
        ss += v * v;
    }
    // the reduction: a warp's shuffle, then one warp over the partials
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float p = threadIdx.x < (int) ((blockDim.x + 31) / 32) ? part[threadIdx.x] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
        if (threadIdx.x == 0) scratch[0] = p;
    }
    __syncthreads();
    const float rs = rsqrtf(scratch[0] / (float) total + eps);
    for (int64_t i = threadIdx.x; i < total; i += blockDim.x) {
        const float x = R[i] * rs * gamma[i];
        out16[i] = __half_as_ushort(__float2half_rn(x));
    }
}

/// THE CONCAT of the MTP's input: [enorm(e) ; hnorm(h)_c] per stream.  The embedding's norm is the same
/// for every stream (the reference repeats it), so it is written hc times.
///
/// The output is [hc][2*n_embd]: the stream-major layout the reference's reshape produces.
__global__ void mtp_concat_kernel(const uint16_t* __restrict__ e16, const uint16_t* __restrict__ h16, int64_t n_embd,
                                  int64_t hc, uint16_t* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hc * 2 * n_embd) return;
    const int64_t c = i / (2 * n_embd);          // the stream
    const int64_t j = i - c * 2 * n_embd;        // the place inside the stream
    out[i] = (j < n_embd) ? e16[j] : h16[c * n_embd + (j - n_embd)];
}

/// EL ARGMAX de los logits del bloque, en el device (una cadena son varios pasos, y una ida y vuelta al
/// host por paso costaria mas que el paso).  Un bloque, una reduccion.
/// THE TIE-BREAK MUST BE THE TARGET'S. On an exact tie the target's own decode takes the LOWER token
/// id (`ik2_kernels.cu`'s `argmax_better`: `v > best || (v == best && i < idx)`), and the drafter's
/// propose has to agree with it or every tied step is proposed with one id and rejected against the
/// other. This kernel used to take the HIGHER id.
__global__ void mtp_argmax_kernel(const float* __restrict__ logits, int64_t n, int* __restrict__ out) {
    __shared__ float wv[32];
    __shared__ int wi[32];
    float v = -3.0e38f;
    int idx = 0;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float x = logits[i];
        if (x > v || (x == v && (int) i < idx)) { v = x; idx = (int) i; }
    }
    // the reduction: each warp picks its best, then one warp over the warps
    for (int o = 16; o > 0; o >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, v, o);
        const int oidx = __shfl_xor_sync(0xffffffffu, idx, o);
        if (other > v || (other == v && oidx < idx)) { v = other; idx = oidx; }
    }
    if ((threadIdx.x & 31) == 0) { wv[threadIdx.x >> 5] = v; wi[threadIdx.x >> 5] = idx; }
    __syncthreads();
    if (threadIdx.x < 32) {
        float v2 = threadIdx.x < (int) ((blockDim.x + 31) / 32) ? wv[threadIdx.x] : -3.0e38f;
        int i2 = threadIdx.x < (int) ((blockDim.x + 31) / 32) ? wi[threadIdx.x] : 0;
        for (int o = 16; o > 0; o >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, v2, o);
            const int oidx = __shfl_xor_sync(0xffffffffu, i2, o);
            if (other > v2 || (other == v2 && oidx < i2)) { v2 = other; i2 = oidx; }
        }
        if (threadIdx.x == 0) *out = i2;
    }
}

}  // namespace

/// THE MTP BLOCK'S STEP: one token of the chain.
///
/// The block is a full-attention layer whose input is the JOIN of the next token's embedding and the
/// previous token's residual stack:
///
///   e_norm  = rms_norm(embedding[token], enorm)              [n_embd]
///   h_norm  = rms_norm(stack, hnorm) over the WHOLE stack     [hc][n_embd]
///   concat  = [e_norm ; h_norm_c] per stream                   [hc][2*n_embd]
///   res     = eh_proj @ concat                                [hc][n_embd]
///
/// and then it IS a layer: the mixer, the attention, the MoE, and its own head mixer over the result.
///
/// The upstream (llama.cpp's qwen4exp, src/models/qwen4exp.cpp `graph_mtp`) does exactly this, and the
/// block's residual stack is what the NEXT draft step would read as its `h`.
void qwen4_mtp_propose(Qwen4Model& m, int token, const float* stack, void* stream) {
    if (!m.has_mtp || !m.mtp_w.valid()) return;
    const Geometry& g = m.g;
    const int64_t ne = g.n_embd, hc = g.hc;
    cudaStream_t st = (cudaStream_t) stream;
    const float* R = stack ? stack : m.R;   // la pila del target en la posicion del token

    // ---- the embedding, read on the HOST (as the decode does: the table does not fit beside the layers).
    // El buffer de host es FIJADO y del modelo: un vector local moriria antes de que la copia asincrona
    // terminase, y la fila se leeria a medio escribir.
    float* e = m.mtp_h;   // the model's n_embd buffer, reused
    if (m.mtp_host) {
        k::decode_host((int) m.embd_type, m.embd + (size_t) token * (size_t) m.embd_row_bytes, (size_t) ne,
                       m.mtp_host);
        cudaMemcpyAsync(e, m.mtp_host, (size_t) ne * 4, cudaMemcpyHostToDevice, st);
    }
    // ---- e_norm: the embedding's norm, and its FP16 image (the concat is FP16)
    {
        float* tmp = m.mtp_tmp;   // n_embd floats: the embedding's row, normalised in place
        cudaMemcpyAsync(tmp, e, (size_t) ne * 4, cudaMemcpyDeviceToDevice, st);
        strata::kernels::rms_norm_weighted(tmp, m.mtp_w.enorm, 1, ne, (float) g.rms_eps, st);
        strata::kernels::f32_to_f16_bulk(tmp, m.mtp_h16, ne, st);
    }
    // ---- h_norm: the stack's norm, over the WHOLE stack (the reference's `h` is the flat [hc*n_embd])
    mtp_stack_norm_kernel<<<1, 256, 0, st>>>(R, m.mtp_w.hnorm, (float) g.rms_eps, ne, hc, m.mtp_hnorm16);
    // ---- concat: [e_norm ; h_norm_c] per stream
    mtp_concat_kernel<<<(unsigned) ((hc * 2 * ne + 255) / 256), 256, 0, st>>>(m.mtp_h16, m.mtp_hnorm16, ne, hc,
                                                                              m.mtp_concat);
    // ---- res = eh_proj @ concat: ONE GEMM with hc rows (one per stream).  The GEMM's output is F32 (that
    // is the accumulator's type), and the block's residual stack is F32 - like the trunk's, because that is
    // what the mixer reads.
    k::gemm16(m.blas, m.mtp_w.eh_proj, (int) ne, (int) (2 * ne), m.mtp_concat, (int) hc, m.mtp_R, (int) ne);

    // ---- the block IS a layer: the mixer, la atencion, el MoE.  Su propio estado (la KV y el indexer son
    // suyos: el drafter corre su propia secuencia).
    m.scratch.pool = &m.pool;
    m.scratch.layer_index = (int) g.n_layers;
    layer_step_hc(m.blas, g, m.mtp.w, true, &m.mtp.gdn, &m.mtp.qsa, m.scratch, m.mtp_R, m.mtp_pos, 0,
                  (float) g.rms_eps, st);

    // ---- la cabeza del bloque: su propio mixer sobre la pila, y la matriz de salida del TARGET
    {
        const strata::kernels::GrShapes gs{ne, hc, g.hc_lr};
        strata::kernels::gr_read(m.mtp_R, m.mtp_w.hc_head_norm, m.mtp_w.hc_head_down, m.mtp_w.hc_head_up, nullptr,
                                 (float) g.rms_eps, gs, m.scratch.gr, m.mtp_h, nullptr, st);
        strata::kernels::f32_to_f16_bulk(m.mtp_h, m.mtp_h16, ne, st);
        head::project(m.head_view(), m.blas, m.mtp_h16, 1, m.mtp_logits, (int64_t) g.n_vocab, st);
    }
    // el bloque ha procesado un token: su propia secuencia avanza
    ++m.mtp_pos;
}

/// LA CADENA DEL BLOQUE MTP.
///
/// El bloque se encadena SOBRE SI MISMO: su salida (la pila residual que deja el mixer de cabeza) es el
/// `h` del paso siguiente - el upstream lo dice explicitamente ("the next draft step reads this residual
/// as its h", llama.cpp's qwen4exp graph_mtp).  Asi una sola capa (la del bloque) propone VARIOS tokens,
/// y el target los verifica de una vez.
///
/// El primer paso lee la pila del TARGET (la que su ultimo decode dejo); los siguientes leen la pila
/// del propio bloque.  `out` recibe los tokens propuestos (el device), `depth` cuantos.
///
/// El bloque es un drafter: un token por capa, y la capa es UNA de las cuarenta del target.
void qwen4_mtp_chain(Qwen4Model& m, int token, const float* target_stack, int depth, int32_t* out,
                     void* stream) {
    if (!m.has_mtp || !m.mtp_w.valid() || depth <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    int tok = token;
    int32_t host_tok = 0;
    for (int k = 0; k < depth; ++k) {
        // el stack: el del target en el primer paso, el del bloque en los demas (el bloque se encadena
        // sobre si mismo)
        const float* stack = (k == 0) ? target_stack : m.mtp_R;
        qwen4_mtp_propose(m, tok, stack, st);
        // el token propuesto: el argmax de los logits del bloque, en el device
        mtp_argmax_kernel<<<1, 256, 0, st>>>(m.mtp_logits, m.g.n_vocab, out + k);
        // el siguiente paso lo necesita en el host (la embedding se lee por id, en host)
        cudaMemcpyAsync(&host_tok, out + k, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        tok = (int) host_tok;
    }
}

bool mtp_join(const MtpWeights& w, const MtpParams& p, const float* e, const float* h, float* joined,
              float* state, float eps) {
    if (!w.eh_proj || !w.enorm || !w.hnorm || !e || !h || !joined || !state) return false;
    if (p.d <= 0 || w.eh_proj_rows != p.d || w.eh_proj_cols != 2 * p.d) return false;

    cudaStream_t stream = nullptr;

    // Each input is normalised in place, under its own weight: `enorm` on the embedding, `hnorm` on the
    // previous hidden.  Neither is the block's attn_norm.
    strata::kernels::rms_norm_weighted(const_cast<float*>(e), w.enorm, 1, p.d, eps, stream);
    strata::kernels::rms_norm_weighted(const_cast<float*>(h), w.hnorm, 1, p.d, eps, stream);

    const int64_t n = 2 * p.d;
    join_kernel<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(joined, e, h, p.d);

    // The projection reads a BF16 weight and an FP32 input, the same route the trunk's output projection
    // takes.  The host reference is FP32 throughout and is the ground truth for the ORDER; this is the
    // device's arithmetic on the same inputs.
    strata::kernels::bf16_gemv_fp32_mmvf(joined, w.eh_proj, state, w.eh_proj_cols, w.eh_proj_rows, stream);
    return true;
}

}  // namespace ik2::qwen4