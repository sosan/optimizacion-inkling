// src/ik2/ik2_qwen4_expert_pool.cuh - the VRAM pool of the ROUTED experts.
//
// WHY.  A qwen4exp MoE layer holds 256 experts and a token runs 8 of them, so a token of a 40-layer model
// names 320 experts, and each one is THREE matrices (gate, up, down) that live QUANTIZED in the mmapped
// GGUF.  Without a pool, every group copies its expert over PCIe from pageable host memory - a staging copy
// that blocks, of ~1.3 MB per expert, 320 times per token.  That is the dominant cost of the MoE, and it is
// pure waste: the same experts come back on the next token.
//
// THE POOL.  A fixed set of slots on the device, each one expert's three matrices contiguous.  A slot is a
// CACHE of the host copy, and the host copy (the mmapped file) stays the backing store: an eviction drops
// the slot and nothing is lost, so there is no need to write anything back.
//
// THE EVICTION is CLOCK (second chance): a rotating hand over the slots; a slot whose reference bit is set
// gets a second chance and the bit is cleared, otherwise it goes.  CLOCK is O(1) per touch - an LRU with a
// list would shift ~1000 entries on every one of the 320 touches of a token - and it approximates LRU well
// enough for a cache whose entries are all the same size and all the same cost to rebuild.
//
// WHY THE COPY IS A HOOK.  The pool's logic (which slot, when to evict, what the counters say) is host-only
// and a host test checks it; the copy itself is a CUDA call, so it arrives as a std::function the device
// build installs.

#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ik2::qwen4 {

/// The device pool of the routed experts.
class ExpertPool {
public:
    /// Copies `bytes` from a host pointer to a device one.  The device build installs a cudaMemcpyAsync;
    /// a host test installs a memcpy.  `stream` is the caller's stream.
    using Copier = std::function<void(void* dst, const void* src, size_t bytes, void* stream)>;

    ExpertPool() = default;
    ~ExpertPool() { release(); }
    ExpertPool(const ExpertPool&) = delete;
    ExpertPool& operator=(const ExpertPool&) = delete;

    /// The pool of `n_slots` slots of `slot_bytes` each.  `n_layers` and `n_expert` size the residency map.
    ///
    /// The slot bytes are the device allocation; the copier is what fills it.  The allocation is the
    /// caller's (the model owns the device memory policy), so this only carves the bookkeeping.
    void init(int n_layers, int n_expert, int n_slots, uint64_t slot_bytes, Copier copier) {
        release();
        n_layers_ = n_layers;
        n_expert_ = n_expert;
        n_slots_ = n_slots;
        slot_bytes_ = slot_bytes;
        copier_ = std::move(copier);
        slot_of_.assign((size_t) n_layers * (size_t) n_expert, -1);
        expert_of_slot_.assign((size_t) n_slots, -1);
        layer_of_slot_.assign((size_t) n_slots, -1);
        ref_bit_.assign((size_t) n_slots, 0);
        hand_ = 0;
        hits_ = misses_ = bytes_copied_ = 0;
    }

    /// Whether the pool can hold anything.
    bool enabled() const { return n_slots_ > 0 && slot_bytes_ > 0 && static_cast<bool>(copier_); }

    /// The bytes a slot must hold: the WIDEST expert of all the layers, not the first one's.
    ///
    /// WHY THE WIDEST.  The routed experts' types vary BY LAYER (the artifact mixes them: some layers
    /// bring the `down` of a different type than the rest), so the three strides -and with them the
    /// expert's size- differ from layer to layer.  A slot sized for the first layer is too narrow for a
    /// layer with a wider expert: the copy runs past the end of the slot, and the error of that copy -
    /// which the copier does not look at- stays pending and gets blamed on the NEXT kernel that happens
    /// to check, which is not the one that failed.
    ///
    /// `layer_slots` is each layer's expert size in bytes (its three strides added up).  Returns 0 when
    /// there is no layer, so the caller leaves the pool off.
    static uint64_t slot_bytes_for(const std::vector<uint64_t>& layer_slots) {
        uint64_t widest = 0;
        for (const uint64_t s : layer_slots)
            if (s > widest) widest = s;
        return widest;
    }
    int n_slots() const { return n_slots_; }
    uint64_t slot_bytes() const { return slot_bytes_; }

    /// The device bytes of the expert (layer, expert), brought in if it is not resident.
    ///
    /// `gate`, `up` and `down` are the host pointers to the expert's three matrices and each is `stride_X`
    /// bytes long: las tres pueden medir DISTINTO, porque el artifact real las trae de tipos distintos, así
    /// que cada una trae SU stride.  Se copian al slot contiguamente - la misma disposición que espera el
    /// desquantizador (gate, luego up, luego down), con up en `stride_gate` y down en
    /// `stride_gate + stride_up`.  El slot tiene que medir las tres sumadas.
    ///
    /// Returns nullptr when the pool is off: the caller then falls back to copying into its own scratch.
    uint8_t* acquire(int layer, int expert, const uint8_t* gate, const uint8_t* up, const uint8_t* down,
                     uint64_t stride_gate, uint64_t stride_up, uint64_t stride_down, void* stream) {
        if (!enabled()) return nullptr;
        if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return nullptr;
        const size_t key = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
        const int slot = slot_of_[key];
        if (slot >= 0) {
            ref_bit_[(size_t) slot] = 1;   // the second chance
            ++hits_;
            return slot_ptr(slot);
        }
        ++misses_;
        const int victim = pick_victim_();
        if (victim < 0) return nullptr;
        uint8_t* dst = slot_ptr(victim);
        // las tres matrices, contiguas, en el orden en que las lee el desquantizador, cada una con su stride
        copier_(dst, gate, (size_t) stride_gate, stream);
        copier_(dst + stride_gate, up, (size_t) stride_up, stream);
        copier_(dst + stride_gate + stride_up, down, (size_t) stride_down, stream);
        bytes_copied_ += stride_gate + stride_up + stride_down;
        // the slot now holds this expert: the residency of the pair it used to hold is what has to be
        // cleared, and the pair is (layer, expert) - the layer matters, because the same expert id in
        // another layer is another expert.
        const int old_layer = layer_of_slot_[(size_t) victim];
        const int old_expert = expert_of_slot_[(size_t) victim];
        if (old_expert >= 0 && old_layer >= 0)
            slot_of_[(size_t) old_layer * (size_t) n_expert_ + (size_t) old_expert] = -1;
        expert_of_slot_[(size_t) victim] = expert;
        layer_of_slot_[(size_t) victim] = layer;
        slot_of_[key] = victim;
        return dst;
    }

    /// The device bytes of an expert already in the pool, or nullptr.
    uint8_t* peek(int layer, int expert) const {
        if (!enabled()) return nullptr;
        if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return nullptr;
        const int slot = slot_of_[(size_t) layer * (size_t) n_expert_ + (size_t) expert];
        return slot >= 0 ? slot_ptr(slot) : nullptr;
    }

    /// The counters, for the engine's log.
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t bytes_copied() const { return bytes_copied_; }
    int resident() const {
        int n = 0;
        for (int s = 0; s < n_slots_; ++s) if (expert_of_slot_[(size_t) s] >= 0) ++n;
        return n;
    }

    /// Releases the bookkeeping.  The device memory is the caller's.
    void release() {
        n_layers_ = n_expert_ = n_slots_ = 0;
        slot_bytes_ = 0;
        copier_ = nullptr;
        slot_of_.clear();
        expert_of_slot_.clear();
        layer_of_slot_.clear();
        ref_bit_.clear();
        hand_ = 0;
    }

    /// The device base of the pool: the slot at index i is at `base + i * slot_bytes`.
    void set_base(void* base) { base_ = base; }
    void* base() const { return base_; }

private:
    uint8_t* slot_ptr(int slot) const { return (uint8_t*) base_ + (size_t) slot * slot_bytes_; }

    /// CLOCK: the hand walks the slots; a referenced slot gets its bit cleared and a second chance.
    int pick_victim_() {
        if (n_slots_ <= 0) return -1;
        for (int i = 0; i < n_slots_; ++i) {
            const int s = hand_;
            hand_ = (hand_ + 1) % n_slots_;
            if (ref_bit_[(size_t) s]) {
                ref_bit_[(size_t) s] = 0;
                continue;
            }
            return s;
        }
        // every slot was referenced: take the one under the hand (the clock's worst case).
        const int s = hand_;
        hand_ = (hand_ + 1) % n_slots_;
        return s;
    }

    int n_layers_ = 0, n_expert_ = 0, n_slots_ = 0;
    uint64_t slot_bytes_ = 0;
    void* base_ = nullptr;
    Copier copier_;
    std::vector<int> slot_of_;         // (layer, expert) -> slot, -1 if not resident
    std::vector<int> expert_of_slot_;  // slot -> expert
    std::vector<int> layer_of_slot_;   // slot -> layer
    std::vector<uint8_t> ref_bit_;
    int hand_ = 0;
    uint64_t hits_ = 0, misses_ = 0, bytes_copied_ = 0;
};

}  // namespace ik2::qwen4
