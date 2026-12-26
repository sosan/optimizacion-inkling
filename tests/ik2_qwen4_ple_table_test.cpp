// tests/ik2_qwen4_ple_table_test.cpp - the PLE's n-gram table reader and the geometry the hash needs.
//
// Two things are checked here, both on the host:
//
//   * the TABLE: a GGUF with one tensor, `per_layer_token_embd.weight`, Q8_0.  The reader maps the file
//     and gathers rows out of it; the test writes a synthetic table with known contents and checks that the
//     gathered values are the ones the file holds (d * the int8), that a row past the end reads as zeros,
//     and that a file without the tensor is refused with a message.
//   * the GEOMETRY: the hash needs four things the file declares - the XOR multipliers, where each head's
//     rows live (offsets), how many rows each head may address (vocab sizes), and which layer carries the
//     block.  A file that declares none of them leaves the block off, and one that declares them has them
//     read verbatim.
#include "ik2_qwen4_ple_table.hpp"

#include "ik2_qwen4_geom.cuh"

#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); return 1; } } while (0)

namespace {

// ---- a minimal GGUF writer: magic, version, the tensor directory, the data.  No metadata (the reader
// does not need any for the table).
void put_u32(std::string& s, uint32_t v) {
    for (int i = 0; i < 4; ++i) s.push_back((char) ((v >> (8 * i)) & 0xff));
}
void put_u64(std::string& s, uint64_t v) {
    for (int i = 0; i < 8; ++i) s.push_back((char) ((v >> (8 * i)) & 0xff));
}
void put_str(std::string& s, const char* v) {
    const size_t n = std::strlen(v);
    put_u64(s, n);
    s.append(v, n);
}
void put_u16le(std::string& s, uint16_t v);
void put_f16(std::string& s, float f) {
    // the F16 bits of `f`: the port's own conversion (the exponent's bias changes, so it is not a shift)
    put_u16le(s, strata::kernels::f16_from_f32(f));
}
void put_u16le(std::string& s, uint16_t v) {
    s.push_back((char) (v & 0xff));
    s.push_back((char) ((v >> 8) & 0xff));
}

/// Writes a table with `n_rows` rows of `head_dim` values, in the encoding `type` (8 = Q8_0, 30 = BF16).
/// The Q8_0 row r's block b has the scale `1 + r` and the codes `(i * 7 + r) % 127 - 63`; the BF16 row r's
/// value j is the f32 whose 16 high bits are `j + r`.
void write_table_typed(const std::string& path, int head_dim, int n_rows, int type) {
    const size_t blocks = (size_t) (head_dim / 32);
    const size_t row_bytes = (type == 30) ? (size_t) head_dim * 2 : blocks * 34;
    std::string data;
    data.reserve((size_t) n_rows * row_bytes);
    for (int r = 0; r < n_rows; ++r) {
        if (type == 30) {
            for (int j = 0; j < head_dim; ++j)
                put_u16le(data, (uint16_t) (j + r));
            continue;
        }
        for (size_t b = 0; b < blocks; ++b) {
            put_f16(data, (float) (1 + r));
            for (int j = 0; j < 32; ++j) {
                const int code = ((b * 32 + j) * 7 + r) % 127 - 63;
                data.push_back((char) (int8_t) code);
            }
        }
    }
    std::string head;
    head.append("GGUF", 4);
    put_u32(head, 3);          // version
    put_u64(head, 1);          // n_tensors
    put_u64(head, 0);          // n_kv
    put_str(head, "per_layer_token_embd.weight");
    put_u32(head, 2);          // n_dims
    put_u64(head, (uint64_t) head_dim);
    put_u64(head, (uint64_t) n_rows);
    put_u32(head, (uint32_t) type);
    put_u64(head, 0);          // the offset, relative to the data section
    while ((head.size() % 32) != 0) head.push_back('\0');
    std::ofstream f(path, std::ios::binary);
    f.write(head.data(), (std::streamsize) head.size());
    f.write(data.data(), (std::streamsize) data.size());
}

/// Writes a table with `n_rows` rows of `head_dim` values, Q8_0.  The row r's block b has the scale
/// `1 + r` and the codes `(i * 7 + r) % 127 - 63`.
void write_table(const std::string& path, int head_dim, int n_rows) {
    write_table_typed(path, head_dim, n_rows, 8);
}

/// The same table in BF16: one row's value j is `f32_from_bf16(bits[j])`, with `bits[j]` the 16 bits of
/// `(j + row)`.  The Q8_0 and the BF16 tables have the SAME shape; only the encoding differs.
void write_table_bf16(const std::string& path, int head_dim, int n_rows) {
    write_table_typed(path, head_dim, n_rows, 30);
}

/// The metadata source the geometry reads.
struct MapMeta final : ik2::qwen4::MetaSource {
    std::map<std::string, strata::MetaValue> m;
    const strata::MetaValue* get(const char* key) const override {
        auto it = m.find(key);
        return it == m.end() ? nullptr : &it->second;
    }
    void num(const char* key, uint64_t v) {
        strata::MetaValue x;
        x.type = strata::MetaType::U32;
        x.u = v;
        m[key] = x;
    }
    void arr(const char* key, const std::vector<uint64_t>& items) {
        strata::MetaValue x;
        x.type = strata::MetaType::ARRAY;
        x.elem = strata::MetaType::U64;
        x.count = items.size();
        for (uint64_t v : items) {
            strata::MetaValue e;
            e.type = strata::MetaType::U64;
            e.u = v;
            x.items.push_back(e);
        }
        m[key] = x;
    }
};

}   // namespace

int main() {
    using namespace ik2::qwen4;

    // ---- the table: a synthetic one, gathered and checked value by value.
    {
        const int head_dim = 128, n_rows = 37;
        const std::string path = "/tmp/ik2_ple_table_test.gguf";
        write_table(path, head_dim, n_rows);
        PleTable t;
        std::string err;
        CHECK(t.open(path, err));
        CHECK(t.rows() == (uint64_t) n_rows);
        CHECK(t.head_dim() == head_dim);
        const uint32_t ids[3] = {0, 5, 36};
        float out[3 * 128] = {0};
        t.gather(ids, 3, out);
        for (int h = 0; h < 3; ++h) {
            const int r = (int) ids[h];
            for (int j = 0; j < head_dim; ++j) {
                const float scale = (float) (1 + r);
                const int code = ((j) * 7 + r) % 127 - 63;
                const float want = scale * (float) code;
                const float got = out[h * head_dim + j];
                if (want != got) {
                    std::fprintf(stderr, "FAIL row %d value %d: %g != %g\n", r, j, got, want);
                    return 1;
                }
            }
        }
        // a row past the end reads as zeros (llama.cpp leaves a missing key group alone)
        const uint32_t past[2] = {(uint32_t) n_rows, (uint32_t) n_rows + 1000};
        float zero[2 * 128];
        std::memset(zero, 0x7f, sizeof(zero));
        t.gather(past, 2, zero);
        for (int i = 0; i < 2 * head_dim; ++i) CHECK(zero[i] == 0.0f);
        t.close();
        CHECK(!t.is_open());
    }

    // ---- THE SAME TABLE IN BF16: the model repo ships both (Q8_0 at 21.8 GB and BF16 at 41 GB) with the
    //      same shape, and the reader has to take either.  The gathered value is the f32 whose 16 high bits
    //      are the stored word - a shift, no rounding.
    {
        const int head_dim = 128, n_rows = 37;
        const std::string path = "/tmp/ik2_ple_table_bf16_test.gguf";
        write_table_bf16(path, head_dim, n_rows);
        PleTable t;
        std::string err;
        CHECK(t.open(path, err));
        CHECK(t.rows() == (uint64_t) n_rows);
        CHECK(t.head_dim() == head_dim);
        const uint32_t ids[3] = {0, 5, 36};
        float out[3 * 128] = {0};
        t.gather(ids, 3, out);
        for (int h = 0; h < 3; ++h) {
            const int r = (int) ids[h];
            for (int j = 0; j < head_dim; ++j) {
                const float want = strata::kernels::f32_from_bf16((uint16_t) (j + r));
                const float got = out[h * head_dim + j];
                if (want != got) {
                    std::fprintf(stderr, "FAIL bf16 row %d value %d: %g != %g\n", r, j, got, want);
                    return 1;
                }
            }
        }
        t.close();
        CHECK(!t.is_open());
    }

    // ---- a file without the table is refused, with a message that says which file.
    {
        const std::string path = "/tmp/ik2_ple_table_missing.gguf";
        {
            std::string head;
            head.append("GGUF", 4);
            put_u32(head, 3);
            put_u64(head, 0);
            put_u64(head, 0);
            std::ofstream f(path, std::ios::binary);
            f.write(head.data(), (std::streamsize) head.size());
        }
        PleTable t;
        std::string err;
        CHECK(!t.open(path, err));
        CHECK(err.find("per_layer_token_embd") != std::string::npos);
    }

    // ---- the geometry: the hash's constants come from the file, verbatim.
    {
        MapMeta meta;
        meta.num("qwen4exp.block_count", 41);
        meta.num("qwen4exp.embedding_length", 2048);
        meta.num("qwen4exp.expert_count", 256);
        meta.num("qwen4exp.expert_used_count", 8);
        meta.num("qwen4exp.attention.head_count", 16);
        meta.num("qwen4exp.attention.head_count_kv", 2);
        meta.num("qwen4exp.hyper_connection.count", 4);
        meta.num("qwen4exp.hyper_connection.low_rank", 256);
        meta.num("qwen4exp.embedding_length_per_layer_input", 128);
        meta.num("qwen4exp.ple.ngram_size", 3);
        meta.num("qwen4exp.ple.heads_per_ngram", 8);
        meta.num("qwen4exp.ple.conv_kernel", 4);
        meta.num("qwen4exp.ple.eos_token_id", 248044);
        // EXACTLY ple.ngram_size multipliers, as the GSQ-RCO files carry them: a fourth entry would be
        // padding, and reading a fixed four refused the real file ("has 3 elements, 4 are needed").
        const std::vector<uint64_t> mult = {23703573157769ull, 20109073645365ull, 8052911324071ull};
        meta.arr("qwen4exp.ple.layer_multipliers", mult);
        std::vector<uint64_t> offs(16), voc(16);
        uint64_t off = 0;
        for (int i = 0; i < 16; ++i) {
            offs[i] = off;
            voc[i] = 10000019 + (uint64_t) i;
            off += voc[i];
        }
        meta.arr("qwen4exp.ple.head_offsets", offs);
        meta.arr("qwen4exp.ple.head_vocab_sizes", voc);
        meta.arr("qwen4exp.ple.layers", {1});

        Geometry g;
        std::string err;
        CHECK(read_geometry(meta, g, err));
        CHECK(g.ple_head_dim == 128);
        CHECK(g.ple_ngram_size == 3);
        CHECK(g.ple_heads_per_ngram == 8);
        CHECK(g.ple_conv_kernel == 4);
        CHECK(g.ple_n_heads() == 16);
        CHECK(g.ple_n_hist() == 9);
        // EL INVARIANTE QUE `qwen4_ple_open` VALIDA: `gather` escribe `ple_n_heads * head_dim` floats y el
        // buffer de host mide `n_embd`.  Las filas recogidas tienen que llenar el vector exactly.
        CHECK(g.ple_n_heads() * g.ple_head_dim == g.n_embd);
        CHECK(g.ple_layer == 1);
        CHECK(g.ple_eos_token_id == 248044);
        for (int i = 0; i < 3; ++i) CHECK(g.ple_mult[i] == mult[i]);
        CHECK(g.ple_mult[3] == 0);   // never written: the file carries three
        for (int i = 0; i < 16; ++i) {
            CHECK(g.ple_head_offset[i] == offs[i]);
            CHECK(g.ple_head_vocab[i] == voc[i]);
        }
    }

    // ---- a file WITHOUT the PLE's metadata leaves the block off, and the geometry is still valid.
    {
        MapMeta meta;
        meta.num("qwen4exp.block_count", 40);
        meta.num("qwen4exp.embedding_length", 2048);
        meta.num("qwen4exp.expert_count", 256);
        meta.num("qwen4exp.expert_used_count", 8);
        meta.num("qwen4exp.attention.head_count", 16);
        meta.num("qwen4exp.attention.head_count_kv", 2);
        Geometry g;
        std::string err;
        CHECK(read_geometry(meta, g, err));
        CHECK(g.ple_mult[0] == 0);   // sin multiplicadores no hay hash
        CHECK(g.ple_layer == 1);
    }

    // ---- Y el caso por el que existe la guarda: un fichero con el bloque PLE pero SIN
    // `embedding_length_per_layer_input` deja `ple_head_dim` en su default (160), y 16 cabezas de 160 son
    // 2560 floats en un buffer de 2048.  `read_geometry` NO lo rechaza - el default es usable - asi que el
    // cruce lo hace `qwen4_ple_open`, y este bloque fija que el producto es el que ahi se compara.
    {
        MapMeta meta;
        meta.num("qwen4exp.block_count", 41);
        meta.num("qwen4exp.embedding_length", 2048);
        meta.num("qwen4exp.expert_count", 256);
        meta.num("qwen4exp.expert_used_count", 8);
        meta.num("qwen4exp.attention.head_count", 16);
        meta.num("qwen4exp.attention.head_count_kv", 2);
        meta.num("qwen4exp.hyper_connection.count", 4);
        meta.num("qwen4exp.hyper_connection.low_rank", 256);
        // embedding_length_per_layer_input AUSENTE: el default es 160
        meta.num("qwen4exp.ple.ngram_size", 3);
        meta.num("qwen4exp.ple.heads_per_ngram", 8);
        meta.num("qwen4exp.ple.conv_kernel", 4);
        meta.arr("qwen4exp.ple.layer_multipliers",
                 std::vector<uint64_t>{23703573157769ull, 20109073645365ull, 8052911324071ull});
        std::vector<uint64_t> offs(16, 0), voc(16, 1);
        meta.arr("qwen4exp.ple.head_offsets", offs);
        meta.arr("qwen4exp.ple.head_vocab_sizes", voc);
        meta.arr("qwen4exp.ple.layers", {1});

        Geometry g;
        std::string err;
        CHECK(read_geometry(meta, g, err));
        CHECK(g.ple_head_dim == 160);   // el default, no lo que el fichero declara
        CHECK(g.ple_n_heads() * g.ple_head_dim != g.n_embd);   // 2560 != 2048: la guarda lo rechaza
    }

    std::printf("all OK\n");
    return 0;
}
