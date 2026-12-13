// ik2_tier_test.cpp - host-only tests for ik2_tier.cuh (tiered expert store + fit_ctx).
// Builds without nvcc:  g++ -std=c++17 -I src tests/ik2_tier_test.cpp -o /tmp/ik2_tier_test && /tmp/ik2_tier_test
#include "../src/ik2/ik2_tier.cuh"

#include <cassert>
#include <cstdio>
#include <vector>

using ik2::tier::ExpertStore;
using ik2::tier::fit_ctx;
using ik2::tier::FitInput;

static int fails = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++fails; } } while (0)

static void test_basic_up_park() {
    ExpertStore s(0, 1000);                       // no slab cap, 1000 B VRAM
    uint8_t host[4][100] = {};
    uint8_t dev[4][100] = {};
    for (int i = 0; i < 4; ++i) s.add(i, 100, host[i], dev[i]);
    CHECK(s.tier_of(0) == 0);
    uint8_t* p = s.ensure_device(0);
    CHECK(p == dev[0]);
    CHECK(s.tier_of(0) == 1);
    CHECK(s.vram_used() == 100);
    // fill VRAM: 10 experts of 100 B fit exactly (keys 0..9)
    for (int i = 1; i < 10; ++i) { s.add(100 + i, 100, host[0], dev[0]); CHECK(s.ensure_device(100 + i) != nullptr); }
    CHECK(s.vram_used() == 1000);
    // one more evicts the LRU (key 0) back to tier 0
    s.add(200, 100, host[0], dev[0]);
    CHECK(s.ensure_device(200) != nullptr);
    CHECK(s.tier_of(0) == 0);
    CHECK(s.tier_of(200) == 1);
    // park explicitly
    s.park(200);
    CHECK(s.tier_of(200) == 0);
    CHECK(s.vram_used() == 900);
}

static void test_too_big_never_resident() {
    ExpertStore s(0, 500);
    uint8_t h[600] = {}, d[600] = {};
    CHECK(!s.add(1, 600, h, d));            // bytes > vram cap
    CHECK(s.ensure_device(1) == nullptr);
    CHECK(s.tier_of(1) == 0);
}

static void test_lru_order() {
    ExpertStore s(0, 300);
    uint8_t h[3][100] = {}, d[3][100] = {};
    for (int i = 0; i < 3; ++i) s.add(i, 100, h[i], d[i]);
    s.ensure_device(0); s.ensure_device(1); s.ensure_device(2);   // vram full: 0,1,2
    s.ensure_device(0);                     // touch 0 -> LRU is now 1
    uint8_t h4[100] = {}, d4[100] = {};
    s.add(3, 100, h4, d4);
    s.ensure_device(3);                     // evicts 1, not 0
    CHECK(s.tier_of(1) == 0);
    CHECK(s.tier_of(0) == 1);
    CHECK(s.tier_of(2) == 1);
    CHECK(s.tier_of(3) == 1);
}

static void test_disk_tier() {
    ExpertStore s(150, 200, "/tmp/ik2-tier-test");   // slab 150 B, vram 200 B, disk on
    int saved = 0, loaded = 0;
    s.save_to_disk = [&](const ik2::tier::ExpertRec&) { ++saved; };
    s.load_from_disk = [&](ik2::tier::ExpertRec&) { ++loaded; };
    uint8_t h[3][100] = {}, d[3][100] = {};
    for (int i = 0; i < 3; ++i) s.add(i, 100, h[i], d[i]);
    CHECK(s.slab_used() == 300);            // all registered in slab? cap 150 -> only accounting; see below
    s.ensure_device(0); s.ensure_device(1); // vram 200 full
    s.park(0);                              // slab full (300 > 150) -> disk
    CHECK(s.tier_of(0) == 2);
    CHECK(saved == 1);
    s.ensure_device(0);                     // disk -> slab -> vram, evicting LRU
    CHECK(loaded == 1);
    CHECK(s.tier_of(0) == 1);
    CHECK(s.slab_used() == 100);            // disk->device must not leave the expert counted in the slab
    CHECK(s.count_in(0) == 1);              // only expert 2 is still tier 0
    CHECK(s.count_in(1) == 2);              // experts 0 and 1 are tier 1
    CHECK(s.count_in(2) == 0);              // nothing is left on disk
}

static void test_fit_ctx() {
    // qwen4-35b-a3b int8 KV: 41 layers * 2 * (2*256) * 1 B = 41984 B/pos
    FitInput in;
    in.vram_bytes = 32ull << 30;
    in.fixed_bytes = 30ull << 30;          // weights 23.6 + activations + KV reserve
    in.kv_bytes_per_pos = 41 * 2 * (2 * 256);
    long c = fit_ctx(in);
    CHECK(c == (long) ((2ull << 30) / in.kv_bytes_per_pos));
    // clamp max: enough VRAM that raw fit exceeds the clamp
    in.vram_bytes = 32ull << 30;
    in.fixed_bytes = 1ull << 30;
    in.max_ctx = 131072;
    in.kv_bytes_per_pos = 41 * 2 * (2 * 256);
    CHECK(fit_ctx(in) == 131072);
    // clamp min when nothing fits
    in.vram_bytes = 1ull << 30;
    CHECK(fit_ctx(in) == in.min_ctx);
    // zero kv -> max
    in.kv_bytes_per_pos = 0;
    CHECK(fit_ctx(in) == in.max_ctx);
}

// ---- the upstream tier::Store contract (the parked conversations) ----

static void test_park_store_basics() {
    using namespace ik2::tier;
    Settings settings;
    settings.host_mode = HostMode::fixed_bytes;
    settings.host_budget_bytes = 1024;
    settings.min_park_tokens = 4;

    Fingerprint fp;
    fp.model_hash = 0x1234;
    fp.layout_version = 3;
    ParkStore store(settings, fp);

    CHECK(store.kind() == StoreKind::host_ram);
    CHECK(store.count() == 0);

    // an entry shorter than min_park_tokens is not parked
    Entry short_entry;
    short_entry.tokens = {1, 2, 3};
    CHECK(store.park(short_entry, std::vector<uint8_t>(10, 0)) == 0);
    CHECK(store.count() == 0);

    // a long enough entry is parked
    Entry e;
    e.tokens = {1, 2, 3, 4, 5};
    e.drafter_context = {9, 9};
    e.warmed_prefix = true;
    const uint64_t id = store.park(e, std::vector<uint8_t>(64, 7));
    CHECK(id != 0);
    CHECK(store.count() == 1);

    // meta() carries the entry and the payload size
    auto m = store.meta(id);
    CHECK(m != nullptr);
    CHECK(m->id == id);
    CHECK(m->payload_bytes == 64);
    CHECK(m->resident == Location::host_ram);
    CHECK(m->entry.tokens.size() == 5);
    CHECK(m->entry.warmed_prefix);
    CHECK(store.meta(9999) == nullptr);

    // restore_bytes() returns the payload
    std::vector<uint8_t> out;
    CHECK(store.restore_bytes(id, out));
    CHECK(out.size() == 64 && out[0] == 7);
    CHECK(!store.restore_bytes(9999, out));

    // stats()
    Stats st = store.stats();
    CHECK(st.host.has_value());
    CHECK(st.host->slots_used == 1);
    CHECK(st.host->used_bytes == 64);
    CHECK(st.host->budget_bytes == 1024);
    CHECK(!st.disk.has_value());

    // remove() and clear()
    store.remove(id);
    CHECK(store.count() == 0);
    CHECK(store.stats().host->slots_used == 0);
    const uint64_t id2 = store.park(e, std::vector<uint8_t>(32, 1));
    CHECK(id2 != 0);
    store.clear();
    CHECK(store.count() == 0);
}

static void test_park_store_prefix_matching() {
    using namespace ik2::tier;
    Settings settings;
    settings.host_mode = HostMode::fixed_bytes;
    settings.host_budget_bytes = 4096;
    settings.min_park_tokens = 2;
    Fingerprint fp;
    ParkStore store(settings, fp);

    Entry a;
    a.tokens = {1, 2, 3, 4};
    const uint64_t id_a = store.park(a, std::vector<uint8_t>(16, 0));

    // a prompt that extends the entry
    auto m = store.find_prefix({1, 2, 3, 4, 5, 6}, 2);
    CHECK(m.has_value());
    CHECK(m->id == id_a);
    CHECK(m->matched_tokens == 4);

    // a prompt that diverges after two tokens
    m = store.find_prefix({1, 2, 9, 9}, 2);
    CHECK(m.has_value());
    CHECK(m->matched_tokens == 2);

    // a prompt that does not match at all
    CHECK(!store.find_prefix({7, 8, 9}, 1).has_value());
    // below the minimum
    CHECK(!store.find_prefix({1, 2, 3, 4}, 10).has_value());

    // the longest match wins
    Entry b;
    b.tokens = {1, 2, 3, 4, 5, 6};
    store.park(b, std::vector<uint8_t>(16, 1));
    m = store.find_prefix({1, 2, 3, 4, 5, 6, 7}, 2);
    CHECK(m.has_value());
    CHECK(m->matched_tokens == 6);
}

static void test_park_store_supersedes_prefixes() {
    using namespace ik2::tier;
    Settings settings;
    settings.host_mode = HostMode::fixed_bytes;
    settings.host_budget_bytes = 4096;
    settings.min_park_tokens = 2;
    Fingerprint fp;
    ParkStore store(settings, fp);

    Entry a;
    a.tokens = {1, 2, 3};
    const uint64_t id_a = store.park(a, std::vector<uint8_t>(16, 0));

    // parking an entry that extends it supersedes it (the full-entry strict-prefix rule)
    Entry b;
    b.tokens = {1, 2, 3, 4, 5};
    const uint64_t id_b = store.park(b, std::vector<uint8_t>(16, 1));
    CHECK(id_b != id_a);
    CHECK(store.meta(id_a) == nullptr);
    CHECK(store.count() == 1);
    CHECK(store.meta(id_b) != nullptr);

    // an entry that is not a prefix of the stored one does not supersede it
    Entry c;
    c.tokens = {9, 9, 9};
    store.park(c, std::vector<uint8_t>(16, 2));
    CHECK(store.count() == 2);
}

static void test_fingerprint_serialization() {
    using namespace ik2::tier;
    Fingerprint a;
    a.model_hash = 1; a.policy_hash = 2; a.edit_hash = 3; a.drafter_hash = 4;
    a.kv_format = ik2::kv::Format::seal2;
    Fingerprint b = a;
    CHECK(a == b);
    CHECK(a.serialize() == b.serialize());
    CHECK(a.serialize().size() == 4 * 8 + 4 + 1);
    // a different hash -> a different serialization
    b.model_hash = 99;
    CHECK(!(a == b));
    CHECK(a.serialize() != b.serialize());
    // the layout version is part of it
    Fingerprint c = a;
    c.layout_version = 4;
    CHECK(c.serialize() != a.serialize());
}

int main() {
    test_basic_up_park();
    test_too_big_never_resident();
    test_lru_order();
    test_disk_tier();
    test_fit_ctx();
    test_park_store_basics();
    test_park_store_prefix_matching();
    test_park_store_supersedes_prefixes();
    test_fingerprint_serialization();
    if (fails) { std::fprintf(stderr, "%d FAILURES\n", fails); return 1; }
    std::printf("ik2_tier_test: all OK\n");
    return 0;
}
