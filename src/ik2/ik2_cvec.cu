// src/ik2/ik2_cvec.cu - the control vector's loader (see ik2_cvec.cuh).
#include "ik2_cvec.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/cvec.hpp"

namespace ik2::qwen4 {

bool qwen4_load_cvec(const std::string& path, CvecMode mode, int first, int last, int64_t n_layers, int64_t n_embd,
                     int64_t hc, std::string& err) {
    if (n_layers <= 0 || n_embd <= 0) {
        err = "the control vector: the model has no layers or no width";
        return false;
    }
    strata::GgufFile f(path);
    const strata::MetaValue* arch = f.get("general.architecture");
    if (arch == nullptr || arch->type != strata::MetaType::STRING || arch->s != "controlvector") {
        err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
        return false;
    }
    // the model's hint: a warning, not an error (the engine warns too)
    if (const strata::MetaValue* hint = f.get("controlvector.model_hint")) {
        if (hint->type == strata::MetaType::STRING && hint->s != "qwen4exp")
            std::fprintf(stderr, "ik2: %s was made for '%s', not qwen4exp\n", path.c_str(), hint->s.c_str());
    }

    // the scale: the file may carry one, and the command line may multiply it
    float scale = 1.0f;
    if (const strata::MetaValue* sc = f.get("controlvector.scale")) {
        if (sc->is_num()) scale = (float) sc->num();
    }
    if (const char* env = std::getenv("IK2_CVEC_SCALE")) {
        const double v = std::atof(env);
        if (v != 0.0) scale = (float) v;
    }

    // the directions, accumulated over the files (one here) into [layer][n_embd]
    std::vector<float> data((size_t) (n_layers * n_embd), 0.0f);
    std::vector<bool> have((size_t) n_layers, false);
    int found = 0;
    const uint64_t payload = f.file_size() >= f.data_start() ? f.file_size() - f.data_start() : 0;
    for (const strata::TensorInfo& t : f.tensors()) {
        if (t.name.rfind("direction.", 0) != 0) continue;
        const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);
        if (l < 1 || l >= n_layers) continue;   // layer 0 has none; past the model is ignored
        if (t.type != 0 || t.elements() != (uint64_t) n_embd) {
            err = path + ": " + t.name + " must be " + std::to_string((long long) n_embd) + " f32";
            return false;
        }
        // the tensor's bytes have to be inside the file
        const uint64_t need = (uint64_t) n_embd * sizeof(float);
        if (t.offset > payload || need > payload - t.offset) {
            err = path + ": " + t.name + " is truncated";
            return false;
        }
        const float* src = reinterpret_cast<const float*>(f.tensor_data(t));
        for (int64_t j = 0; j < n_embd; ++j) data[(size_t) (l * n_embd + j)] += scale * src[j];
        have[(size_t) l] = true;
        ++found;
    }
    if (found == 0) {
        err = path + ": no direction.<layer> tensors";
        return false;
    }

    const int first_l = first <= 0 ? 1 : first;
    const int last_l = (last <= 0 || last >= n_layers) ? (int) n_layers - 1 : last;
    std::vector<float> dir((size_t) (n_layers * n_embd), 0.0f);
    std::vector<float> s((size_t) n_layers, 0.0f);
    int steered = 0;
    for (int64_t l = first_l; l <= last_l; ++l) {
        if (!have[(size_t) l]) continue;
        const float* d = data.data() + (size_t) (l * n_embd);
        if (mode == CvecMode::kProject) {
            double nrm = 0.0;
            for (int64_t j = 0; j < n_embd; ++j) nrm += (double) d[j] * d[j];
            nrm = std::sqrt(nrm);
            if (nrm <= 0.0) continue;
            s[(size_t) l] = (float) nrm;
            for (int64_t j = 0; j < n_embd; ++j) dir[(size_t) (l * n_embd + j)] = (float) (d[j] / nrm);
        } else {
            s[(size_t) l] = 1.0f;
            for (int64_t j = 0; j < n_embd; ++j) dir[(size_t) (l * n_embd + j)] = d[j];
        }
        ++steered;
    }
    if (steered == 0) {
        err = path + ": the control vector has no direction in layers " + std::to_string(first_l) + ".." +
              std::to_string(last_l);
        return false;
    }
    return strata::kernels::cvec_upload(dir, s, (int) mode, first_l, last_l, n_embd, hc, err);
}

}  // namespace ik2::qwen4