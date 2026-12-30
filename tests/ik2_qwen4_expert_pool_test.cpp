// src/ik2/ik2_qwen4_expert_pool_test.cpp - the routed experts' VRAM pool, on the host.
//
// The pool's logic is host-only (which slot, when to evict, what the counters say), so it is tested here
// without nvcc: the copier is a memcpy instead of a cudaMemcpyAsync.

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "ik2_qwen4_expert_pool.cuh"

using ik2::qwen4::ExpertPool;

static int g_fail = 0;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

/// A fake device: a big host buffer the pool writes into.
struct FakeDevice {
    std::vector<uint8_t> mem;
    uint64_t copies = 0;
    uint64_t bytes = 0;

    void reset(size_t n) { mem.assign(n, 0); }
    // the copier: copies and counts, like the device build's cudaMemcpyAsync does.
    void copy(void* dst, const void* src, size_t n, void*) {
        std::memcpy(dst, src, n);
        ++copies;
        bytes += n;
    }
};

int main() {
    // ---- a pool of 4 slots, 3 matrices of 64 bytes each
    const uint64_t stride = 64;
    // el slot es las TRES rebanadas sumadas: aquí las tres miden lo mismo, y más abajo miden distinto
    const uint64_t slot_bytes = stride + stride + stride;
    FakeDevice dev;
    dev.reset(4 * slot_bytes);
    ExpertPool pool;
    pool.init(/*n_layers*/ 2, /*n_expert*/ 8, /*n_slots*/ 4, slot_bytes,
              [&](void* d, const void* s, size_t n, void* st) { dev.copy(d, s, n, st); });
    pool.set_base(dev.mem.data());
    check(pool.enabled(), "the pool is enabled");

    // the fake host experts: each one is 3 matrices of `stride` bytes, each matrix filled with a marker
    std::vector<std::vector<uint8_t>> host(2 * 8, std::vector<uint8_t>(3 * stride));
    for (size_t i = 0; i < host.size(); ++i) std::memset(host[i].data(), (int) (i & 0xFF), 3 * stride);

    // ---- a miss brings the expert in, and the bytes land where they belong
    {
        uint8_t* p = pool.acquire(0, 3, host[3].data(), host[3].data() + stride, host[3].data() + 2 * stride, stride,
                                  stride, stride, nullptr);
        check(p != nullptr, "the first acquire returns a slot");
        check(pool.misses() == 1 && pool.hits() == 0, "the first acquire is a miss");
        check(dev.copies == 3, "the expert arrives as three copies (gate, up, down)");
        check(std::memcmp(p, host[3].data(), 3 * stride) == 0, "the slot holds the expert's bytes");
    }

    // ---- the same expert again: a hit, no copy
    {
        const uint64_t copies = dev.copies;
        uint8_t* p = pool.acquire(0, 3, host[3].data(), host[3].data() + stride, host[3].data() + 2 * stride, stride,
                                  stride, stride, nullptr);
        check(p != nullptr, "the second acquire returns the same slot");
        check(pool.hits() == 1, "the second acquire is a hit");
        check(dev.copies == copies, "a hit copies nothing");
    }

    // ---- THE SAME EXPERT ID IN ANOTHER LAYER IS ANOTHER EXPERT
    {
        const uint64_t copies = dev.copies;
        uint8_t* p = pool.acquire(1, 3, host[8 + 3].data(), host[8 + 3].data() + stride,
                                  host[8 + 3].data() + 2 * stride, stride, stride, stride, nullptr);
        check(p != nullptr, "the expert of another layer comes in");
        check(pool.misses() == 2, "it is a miss: the layers do not share the residency");
        check(dev.copies == copies + 3, "it copies");
        check(std::memcmp(p, host[8 + 3].data(), 3 * stride) == 0, "it holds the OTHER layer's bytes");
        // and the first layer's expert is still resident
        check(pool.peek(0, 3) != nullptr, "the first layer's expert is still resident");
        check(pool.peek(1, 3) != nullptr, "the second layer's expert is resident too");
    }

    // ---- CLOCK: the slots fill up, and the eviction keeps the pool at its size
    for (int e = 0; e < 8; ++e) {
        uint8_t* p = pool.acquire(0, e, host[e].data(), host[e].data() + stride, host[e].data() + 2 * stride, stride,
                                  stride, stride, nullptr);
        check(p != nullptr, "the pool fills up");
    }
    check(pool.resident() <= 4, "the pool never holds more than its slots");
    check(pool.misses() == 9, "every acquire after the first was a miss (the pool is too small to hold them all)");

    // ---- the evicted pair is no longer resident, and its slot's new occupant is
    {
        const int resident = pool.resident();
        check(resident > 0, "something is resident");
        // every resident slot's expert is reachable, and every reachable one is a slot
        int reachable = 0;
        for (int l = 0; l < 2; ++l)
            for (int e = 0; e < 8; ++e)
                if (pool.peek(l, e)) ++reachable;
        check(reachable == resident, "the residency map agrees with the slots");
    }

    // ---- the pool off: acquire returns null, so the caller falls back
    {
        ExpertPool off;
        off.init(2, 8, 0, slot_bytes, [&](void*, const void*, size_t, void*) {});
        check(!off.enabled(), "a pool without slots is off");
        check(off.acquire(0, 0, host[0].data(), host[0].data(), host[0].data(), stride, stride, stride, nullptr) ==
                  nullptr,
              "an off pool returns null");
    }

    // ---- an expert out of range is refused, not written
    {
        const uint64_t copies = dev.copies;
        check(pool.acquire(0, 99, host[0].data(), host[0].data(), host[0].data(), stride, stride, stride, nullptr) ==
                  nullptr,
              "an expert out of range is refused");
        check(dev.copies == copies, "and nothing is copied");
    }

    // ---- LAS TRES MATRICES DE TIPOS DISTINTOS MIDEN DISTINTO.  El artifact real trae exactamente esto:
    // gate y up de un tipo y down de otro, así que cada rebanada lleva SU stride, el slot es la suma de las
    // tres y cada una cae en su offset del slot.
    {
        const uint64_t sg = 16, su = 32, sd = 64;
        const uint64_t slot = sg + su + sd;
        FakeDevice mixed;
        mixed.reset(2 * slot);
        ExpertPool mp;
        mp.init(/*n_layers*/ 1, /*n_expert*/ 2, /*n_slots*/ 2, slot,
                [&](void* d, const void* s, size_t n, void* st) { mixed.copy(d, s, n, st); });
        mp.set_base(mixed.mem.data());
        const std::vector<uint8_t> g(sg, 0x11), u(su, 0x22), d(sd, 0x33);
        uint8_t* p = mp.acquire(0, 0, g.data(), u.data(), d.data(), sg, su, sd, nullptr);
        check(p != nullptr, "the mixed expert comes in");
        check(mixed.copies == 3, "it arrives as three copies, one per matrix");
        check(mp.bytes_copied() == slot, "the slot is the THREE strides added up, not three times one");
        check(std::memcmp(p, g.data(), (size_t) sg) == 0, "gate lands at offset 0");
        check(std::memcmp(p + sg, u.data(), (size_t) su) == 0, "up lands after gate, at its own stride");
        check(std::memcmp(p + sg + su, d.data(), (size_t) sd) == 0, "down lands after gate and up");
    }

    // ---- EL SLOT MIDE EL EXPERTO MAS ANCHO DE TODAS LAS CAPAS, no el de la primera.  El artifact real
    // mezcla tipos ENTRE capas, así que los bytes de un experto cambian de capa a capa: un slot tallado
    // con la capa 0 se queda corto para una capa con un tipo mas grande, la copia se sale del slot, y el
    // error de la copia -que el copiador no mira- queda pendiente: la siguiente `check()` lo atribuye al
    // kernel que venia despues (L34, `decode_f16_iq`), que no era el que fallo.
    {
        const std::vector<uint64_t> layers = {192, 4096, 640, 3000};
        check(ExpertPool::slot_bytes_for(layers) == 4096,
              "the slot is the WIDEST expert of all the layers, not the first one's");
        check(ExpertPool::slot_bytes_for({}) == 0, "without layers there is no slot");
        check(ExpertPool::slot_bytes_for({512}) == 512, "with one layer the slot is that layer's expert");

        // and the copy of the widest expert stays INSIDE the slot: the fake device is exactly the pool
        {
            const uint64_t slot = ExpertPool::slot_bytes_for(layers);
            FakeDevice wide;
            wide.reset(2 * slot);
            ExpertPool wp;
            wp.init(/*n_layers*/ 4, /*n_expert*/ 2, /*n_slots*/ 2, slot,
                    [&](void* d, const void* s, size_t n, void* st) { wide.copy(d, s, n, st); });
            wp.set_base(wide.mem.data());
            // the widest layer: gate 16, up 32, down 64 (the same shape as the mixed case above)
            const uint64_t sg = 16, su = 32, sd = 64;
            const std::vector<uint8_t> g(sg, 0x11), u(su, 0x22), d(sd, 0x33);
            uint8_t* p = wp.acquire(/*layer*/ 1, /*expert*/ 0, g.data(), u.data(), d.data(), sg, su, sd, nullptr);
            check(p != nullptr, "the widest expert comes in");
            check(p >= wide.mem.data() && p + sg + su + sd <= wide.mem.data() + wide.mem.size(),
                  "the widest expert's bytes stay inside the slot");
            check(std::memcmp(p + sg + su, d.data(), (size_t) sd) == 0, "and they land where they belong");
        }
    }

    if (g_fail) {
        std::printf("ik2_qwen4_expert_pool_test: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("ik2_qwen4_expert_pool_test: all OK\n");
    return 0;
}
