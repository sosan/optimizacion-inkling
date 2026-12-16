// src/ik2/ik2_cvec.cuh - the control vector on the residual stream (the seam 5.6 of the upstream design,
// "Activation Edits"): a file of directions that are projected out of (or added to) the residual stack.
//
// THE FILE.  A GGUF whose `general.architecture` is "controlvector", with one F32 tensor per layer named
// `direction.<layer>` and `n_embd` elements each.  The direction of layer 0 does not exist, and a layer
// past the model's is ignored - the same rules llama.cpp's `common_control_vector_load` follows.
//
// THE TWO MODES.  `project` (llama.cpp's projection-mode patch): the direction is normalised and its norm
// becomes the scale, so the stream loses the component along it.  `add` (llama.cpp's stock): the direction
// is added to the stream, with a scale of 1.
//
// WHERE IT APPLIES.  After the FFN write of every layer the vector covers - llama.cpp's `build_cvec`
// right after the layer's second `build_hc_combine`.  The engine's call sites are the model of this one:
// `src/core/layer.cpp:1653` (after the write, without folding it) and `src/core/verify.cpp:3758` (the
// write the next layer's fused read would have folded, folded in here).

#pragma once

#include <cstdint>
#include <string>

namespace ik2::qwen4 {

/// How the vector acts on the stream.
enum class CvecMode : uint8_t { kProject = 0, kAdd = 1 };

/// Loads a control vector file and puts it on the device.
///
/// `path` is the GGUF; `mode` how it acts; `first` and `last` the layers it follows (inclusive, -1 = the
/// model's default: 1 .. the last).  `n_layers` and `n_embd` and `hc` are the model's.
///
/// Returns false and fills `err` naming what was wrong.  A model without a vector is not an error: the
/// layer's call site checks `cvec().covers(layer)`, which is false without one, and the result is
/// bit-identical to a model without the feature.
bool qwen4_load_cvec(const std::string& path, CvecMode mode, int first, int last, int64_t n_layers, int64_t n_embd,
                     int64_t hc, std::string& err);

}  // namespace ik2::qwen4