// src/ik2/ik2_qwen4_ple_table.cpp - the PLE's n-gram table reader (see the header).
#include "ik2_qwen4_ple_table.hpp"

#include <cstdio>
#include <cstring>

#include "strata/kernels/bf16_bits.hpp"

namespace ik2::qwen4 {

namespace {

/// The half of `h` as a float.  Same conversion as the rest of the port (bit for bit).
float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (m == 0) {
            u = sign;
        } else {
            int sh = 0;
            uint32_t mm = m;
            while (!(mm & 1024)) mm <<= 1, ++sh;
            u = sign | ((uint32_t) (113 - sh) << 23) | ((mm & 1023) << 13);
        }
    } else if (e == 31) {
        u = sign | 0x7f800000u | (m << 13);
    } else {
        u = sign | ((e + 112) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}   // namespace

void PleTable::close() {
    tensor_ = nullptr;
    rows_ = 0;
    head_dim_ = 0;
    row_bytes_ = 0;
    file_.reset();
}

bool PleTable::open(const std::string& path, std::string& err) {
    close();
    try {
        file_ = std::make_unique<strata::GgufFile>(path);
    } catch (const std::exception& e) {
        err = std::string("PLE table: ") + e.what();
        close();
        return false;
    }
    tensor_ = file_->find("per_layer_token_embd.weight");
    if (!tensor_) {
        err = "PLE table: " + path + " has no per_layer_token_embd.weight";
        close();
        return false;
    }
    if (tensor_->shape.size() != 2) {
        err = "PLE table: per_layer_token_embd.weight has " + std::to_string(tensor_->shape.size()) +
              " dimensions, 2 are needed";
        close();
        return false;
    }
    // LOS DOS TIPOS QUE PUBLICA EL REPO DEL MODELO: Q8_0 (8) y BF16 (30).  Las dos tablas tienen la MISMA
    // forma ([128, 160003584]) y solo cambia la codificacion; la de Q8_0 ocupa la mitad.
    if (tensor_->type != 8 && tensor_->type != 30) {   // Q8_0, BF16
        err = std::string("PLE table: per_layer_token_embd.weight is ") + tensor_->type_name() +
              ", only Q8_0 and BF16 are read here";
        close();
        return false;
    }
    type_ = (int) tensor_->type;
    head_dim_ = (int) tensor_->shape[0];
    rows_ = tensor_->shape[1];
    if (head_dim_ <= 0 || head_dim_ % 32 != 0) {
        err = "PLE table: a row is " + std::to_string(head_dim_) + " wide, it must be a multiple of 32";
        close();
        return false;
    }
    // Q8_0: 32 valores por bloque de 34 B.  BF16: dos bytes por valor.
    row_bytes_ = (type_ == 30) ? (uint64_t) head_dim_ * 2 : (uint64_t) (head_dim_ / 32) * 34;
    // the tensor must fit in the file, or the gather would read past the mapping
    const uint64_t need = (uint64_t) tensor_->offset + rows_ * row_bytes_;
    if (need > file_->file_size() - file_->data_start()) {
        err = "PLE table: the tensor needs " + std::to_string(need) + " bytes and the file has " +
              std::to_string(file_->file_size() - file_->data_start());
        close();
        return false;
    }
    return true;
}

void PleTable::gather(const uint32_t* rows, int n_heads, float* out) const {
    if (!file_ || !tensor_ || !rows || !out || n_heads <= 0) return;
    const uint8_t* base = file_->tensor_data(*tensor_);
    const int blocks = head_dim_ / 32;
    for (int h = 0; h < n_heads; ++h) {
        float* dst = out + (size_t) h * head_dim_;
        const uint32_t r = rows[h];
        if (r >= rows_) {   // past the end: zeros, like a missing key group
            std::memset(dst, 0, sizeof(float) * head_dim_);
            continue;
        }
        const uint8_t* row = base + (size_t) r * row_bytes_;
        if (type_ == 30) {
            // BF16: los 16 bits altos de un f32, uno por valor.  `f32_from_bf16` es un desplazamiento, sin
            // redondeo (include/strata/kernels/bf16_bits.hpp).
            const uint16_t* bits = (const uint16_t*) row;
            for (int j = 0; j < head_dim_; ++j) dst[j] = strata::kernels::f32_from_bf16(bits[j]);
            continue;
        }
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* blk = row + (size_t) b * 34;
            const float d = half_to_float((uint16_t) (blk[0] | (blk[1] << 8)));
            for (int j = 0; j < 32; ++j) dst[b * 32 + j] = d * (float) (int8_t) blk[2 + j];
        }
    }
}

}   // namespace ik2::qwen4
