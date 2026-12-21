"""tools/qwen4/qwen4_merged.py - how the merged tensors of a published Qwen4-35B-A3B file split apart.

Pure arithmetic over the geometry metadata: no GGUF reader, no numpy.  Two tools need it and both must
agree, byte for byte, on which rows of a fused tensor become which tensor:
`qwen4_split_gguf.py` (the trunk-view GGUF, through strata's reader/writer) and
`qwen4_split_gguf_min.py` (the same split with no dependencies, for a machine that only has the release).
"""
from __future__ import annotations

# The module's own version. The two splitters and the engine have to agree on which rows of a fused
# tensor become which tensor; this is the module that decides.
__version__ = "1.1.0"


def merged_splits(meta: dict, keep_mtp: bool = False) -> dict:
    """source name -> [(target name, first row, end row)], the output-dimension ranges llama.cpp fuses."""
    p = "qwen4exp."
    block_count = int(meta[p + "block_count"])
    n_mtp = int(meta.get(p + "nextn_predict_layers", 0) or 0)
    trunk = block_count - n_mtp
    n_embd = int(meta[p + "embedding_length"])
    state = int(meta[p + "ssm.state_size"])
    group = int(meta[p + "ssm.group_count"])
    inner = int(meta[p + "ssm.inner_size"])
    hc = int(meta[p + "hyper_connection.count"])
    lr = int(meta[p + "hyper_connection.low_rank"])
    qkv_w = 2 * state * group + inner
    gate_w = inner
    beta_w = inner // state
    out = {}
    for l in range(trunk):
        b = "blk.%d." % l
        out[b + "attn_qkv_gate.weight"] = [
            (b + "attn_qkv.weight", 0, qkv_w),
            (b + "attn_gate.weight", qkv_w, qkv_w + gate_w),
        ]
        out[b + "ssm_beta_alpha.weight"] = [
            (b + "ssm_beta.weight", 0, beta_w),
            (b + "ssm_alpha.weight", beta_w, 2 * beta_w),
        ]
        out[b + "hc_attn_down_inject.weight"] = [
            (b + "hc_attn_down.weight", 0, lr),
            (b + "hc_attn_inject.weight", lr, lr + hc),
        ]
        out[b + "hc_ffn_down_inject.weight"] = [
            (b + "hc_ffn_down.weight", 0, lr),
            (b + "hc_ffn_inject.weight", lr, lr + hc),
        ]
    if keep_mtp and n_mtp > 0:
        # el bloque MTP: es una CAPA MAS del tronco, asi que sus tensores llevan el prefijo normal
        # ("blk.<trunk>."); el prefijo "nextn." es solo de sus seis pesos propios (eh_proj, las dos normas
        # y el mixer de cabeza), que no se funden.  Los fundidos de la capa si se parten, como los del tronco.
        b = "blk.%d." % trunk
        out[b + "hc_attn_down_inject.weight"] = [
            (b + "hc_attn_down.weight", 0, lr),
            (b + "hc_attn_inject.weight", lr, lr + hc),
        ]
        out[b + "hc_ffn_down_inject.weight"] = [
            (b + "hc_ffn_down.weight", 0, lr),
            (b + "hc_ffn_inject.weight", lr, lr + hc),
        ]
    return out
