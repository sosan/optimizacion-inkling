// ik2_drafter_test.cpp - host-only tests for ik2_drafter.cuh (the drafter seam: Kind / Mode / Settings /
// Proposal / SharedWeights / RoundBinding, the invariants and the env helpers).
// Builds without nvcc:  g++ -std=c++20 -Wall -Wextra tests/ik2_drafter_test.cpp -o /tmp/ik2_drafter_test && run
#include "../src/ik2/ik2_drafter.cuh"
#include <cstdio>
#include <map>
#include <string>

static int fails = 0;
#define CHECK(cond) do { if (!(cond)) { ++fails; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)

using namespace ik2::drafter;

static void test_parse_int() {
    int v;
    CHECK(parse_int("42", v) && v == 42);
    CHECK(parse_int("-3", v) && v == -3);
    CHECK(parse_int("+7", v) && v == 7);
    CHECK(parse_int("0", v) && v == 0);
    CHECK(!parse_int("abc", v));
    CHECK(!parse_int("12x", v));
    CHECK(!parse_int("", v));
    CHECK(!parse_int(nullptr, v));
}

static void test_kinds() {
    // upstream's Kind: none, dspark, dflash2, mtp, suffix, hybrid
    CHECK(name_of(Kind::none) == "none");
    CHECK(name_of(Kind::dspark) == "dspark");
    CHECK(name_of(Kind::dflash2) == "dflash2");
    CHECK(name_of(Kind::mtp) == "mtp");
    CHECK(name_of(Kind::suffix) == "suffix");
    CHECK(name_of(Kind::hybrid) == "hybrid");
    CHECK(parse("dflash2").value() == Kind::dflash2);
    CHECK(parse("mtp").value() == Kind::mtp);
    CHECK(!parse("bogus").has_value());
}

static void test_settings_defaults() {
    Settings s;
    CHECK(s.min_confidence == 0.8f);
    CHECK(!s.min_confidence_explicit);
    CHECK(!s.weights_path.has_value());
    CHECK(!s.shortlist_path.has_value());
    CHECK(!s.suffix_corpus_path.has_value());
    CHECK(s.max_tokens == 7);
    CHECK(!s.max_tokens_explicit);
    CHECK(s.weight_format == ik2::weights::DenseFormat::bf16);
}

static void test_settings_from_env() {
    std::map<std::string, std::string> env;
    auto lookup = [&env](const char* k) -> const char* {
        auto it = env.find(k);
        return it == env.end() ? nullptr : it->second.c_str();
    };

    // no env: the defaults
    CHECK(kind_from_env(lookup) == Kind::none);
    Settings s0 = settings_from_env(lookup);
    CHECK(s0.max_tokens == 7 && !s0.max_tokens_explicit);
    CHECK(adapt_from_env(lookup) == true);

    // the kind
    env["IK2_DRAFT"] = "dflash2";
    CHECK(kind_from_env(lookup) == Kind::dflash2);
    env["IK2_DRAFT"] = "mtp";
    CHECK(kind_from_env(lookup) == Kind::mtp);
    env["IK2_DRAFT"] = "bogus";
    CHECK(kind_from_env(lookup) == Kind::none);

    // the width: clamped to [2, kBlockMax]
    env["IK2_DRAFT_WIDTH"] = "12";
    Settings s1 = settings_from_env(lookup);
    CHECK(s1.max_tokens == kBlockMax && s1.max_tokens_explicit);
    env["IK2_DRAFT_WIDTH"] = "1";
    CHECK(settings_from_env(lookup).max_tokens == 2);
    env["IK2_DRAFT_WIDTH"] = "4";
    CHECK(settings_from_env(lookup).max_tokens == 4);
    env["IK2_DRAFT_WIDTH"] = "not-a-number";
    Settings s2 = settings_from_env(lookup);
    CHECK(s2.max_tokens == 7 && !s2.max_tokens_explicit);

    // the adapt knob
    env["IK2_DRAFT_ADAPT"] = "0";
    CHECK(adapt_from_env(lookup) == false);
    env["IK2_DRAFT_ADAPT"] = "1";
    CHECK(adapt_from_env(lookup) == true);
}

static void test_proposal_invariants() {
    Proposal p;
    p.max_tokens = 4;
    p.logits_stride_elems = 16;   // a multiple of 4 and >= max_tokens
    p.host_count = 2;
    CHECK(proposal_invariants_ok(p));

    // the logits stride must be a multiple of 4
    p.logits_stride_elems = 15;
    CHECK(!proposal_invariants_ok(p));
    p.logits_stride_elems = 16;
    CHECK(proposal_invariants_ok(p));

    // the stride must cover max_tokens
    p.max_tokens = 32;
    CHECK(!proposal_invariants_ok(p));
    p.max_tokens = 4;

    // host_count: -1 means the device decides; otherwise it is within [0, max_tokens]
    p.host_count = -1;
    CHECK(proposal_invariants_ok(p));
    p.host_count = 5;      // > max_tokens
    CHECK(!proposal_invariants_ok(p));
    p.host_count = 4;
    CHECK(proposal_invariants_ok(p));

    // the defaults
    Proposal d;
    CHECK(d.mode == Mode::greedy_only);
    CHECK(d.max_tokens == 0);
    CHECK(d.host_count == -1);
    CHECK(d.tokens_dev == nullptr && d.count_dev == nullptr);
    CHECK(d.sparse_ids_dev == nullptr && d.tree_spec_dev == nullptr);
    CHECK(proposal_invariants_ok(d));
}

static void test_shared_weights_and_binding() {
    SharedWeights sw;
    CHECK(sw.embed.data == nullptr);
    CHECK(sw.embed_norm_dev == nullptr);
    CHECK(sw.unembed.data == nullptr);
    CHECK(sw.valid_vocab_size == 0);
    CHECK(!sw.embed_on_host);

    RoundBinding rb;
    CHECK(rb.num_widths == 0);
    CHECK(rb.width_dev == nullptr && rb.accepted_dev == nullptr);
    CHECK(rb.taps_bf16[0] == nullptr);
    CHECK(k_max_round_widths == 4);
    rb.widths[0] = 4;
    rb.num_widths = 1;
    CHECK(rb.widths[0] == 4 && rb.num_widths == 1);
}

static void test_make() {
    Settings s;
    // no drafter
    CHECK(make(Kind::none, s) == nullptr);
    // the device kinds are the engine's drafter, not this seam's
    CHECK(make(Kind::dspark, s) == nullptr);
    CHECK(make(Kind::dflash2, s) == nullptr);
    CHECK(make(Kind::mtp, s) == nullptr);
    CHECK(make(Kind::suffix, s) == nullptr);
    CHECK(make(Kind::hybrid, s) == nullptr);
    // only none is answerable host-side
    CHECK(!kind_available_host(Kind::dspark));
    CHECK(!kind_available_host(Kind::dflash2));
    CHECK(kind_available_host(Kind::none));
}

static void test_drafter_pod() {
    Drafter d;
    CHECK(d.kind == Kind::none);
    CHECK(d.mode == Mode::greedy_only);
    CHECK(d.has_taps);
    CHECK(d.max_tokens == 0 && d.width == 0);
    CHECK(d.adapt);
    CHECK(d.fingerprint_hash == 0);   // host-side: 0
    d.shared.embed.data = (const void*) 1;
    d.shared.unembed.data = (const void*) 2;
    CHECK(d.shared.embed.data != nullptr && d.shared.unembed.data != nullptr);
}

int main() {
    test_parse_int();
    test_kinds();
    test_settings_defaults();
    test_settings_from_env();
    test_proposal_invariants();
    test_shared_weights_and_binding();
    test_make();
    test_drafter_pod();
    if (fails) { std::fprintf(stderr, "%d FAILURES\n", fails); return 1; }
    std::printf("ik2_drafter_test: all OK\n");
    return 0;
}
