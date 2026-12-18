// src/ik2/ik2_bpe.hpp - the GPT-2 byte-level BPE of a GGUF's own tokenizer.
//
// The ids are the GGUF's (tokenizer.ggml.tokens), the merge ranks are the GGUF's (tokenizer.ggml.merges) and the
// control literals are the GGUF's (the tokens of type 3 in tokenizer.ggml.token_type).  Nothing is assumed about the
// vocabulary's size or its order: a token that is not in the GGUF's list is an error, not a guess.
//
// The pre-tokenizer is Qwen's:
//
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//
// The scanner is the engine's port of stable-diffusion.cpp's Oniguruma build (engine/src/image/te/qwen2_tok.cpp),
// with its Unicode tables copied verbatim (src/ik2/qwen4_tok_unicode.inc): \p{L}, \p{N}, \s and the case folds of the
// contractions are that build's, not this file's approximations.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata {

class BpeTokenizer {
public:
    struct Impl;
    ~BpeTokenizer();

    // From a GGUF file: reads tokenizer.ggml.tokens (the ids), tokenizer.ggml.merges (the ranks) and
    // tokenizer.ggml.token_type (the control tokens).  nullptr and *err on failure.
    static std::unique_ptr<BpeTokenizer> from_gguf(const std::string& path, std::string* err);

    // The text to its ids.  false and *err for text that is not valid UTF-8 or a token the GGUF does not carry.
    bool encode(const std::string& text, std::vector<int32_t>& ids, std::string* err) const;

    // The ids to the text (the byte-level inverse; the control tokens give their literal).
    bool decode(const std::vector<int32_t>& ids, std::string& text, std::string* err) const;

    size_t vocab_size() const;
    // The control token ids, in the GGUF's order.
    const std::vector<int32_t>& control_ids() const;
    // The literal of a control id ("" when the id is not one).
    const std::string& control_literal(int32_t id) const;

private:
    explicit BpeTokenizer(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata
