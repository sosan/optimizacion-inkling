// ik2_tier.cuh - tiered expert-slot store (port of seppia's tier::Store / tier::Slab, DESIGN.md "Tiered
// expert residency"): a pinned host slab (tier 0) + a device VRAM pool (tier 1) + an optional disk tier
// (tier 2, off by default).  An expert lives in exactly one tier; tier 0 is the source of truth for copies
// up (copy_in reads it), tier 1 is what the kernels read.  Eviction is LRU within the tier that has room
// pressure, and a tier-1 eviction parks the expert into tier 0 (never drops it: the GGUF host copy is the
// backing store).  Pure C++ (no CUDA calls) so tests/ik2_tier_test.cpp builds without nvcc.
//
// Env (all optional, 0/absent = feature off):
//   IK2_TIER_SLAB_GB   pinned host slab size in GiB (default 0 = off; the whole GGUF host copy already
//                      serves as tier 0, the slab is a hot subset for copy_in locality)
//   IK2_TIER_VRAM_GB   device pool cap in GiB (default 0 = off; 0 means "all free VRAM after weights+KV")
//   IK2_TIER_DISK_PATH dir for tier-2 files (default off)
//   IK2_TIER_LRU_DEBUG 1 = log every move to stderr
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "ik2_kv.cuh"   // kv::Format (the Fingerprint's)

namespace ik2 { namespace tier {

struct ExpertRec {
    uint64_t key = 0;          // (layer, expert) packed
    size_t bytes = 0;          // expert bytes (all roles)
    int tier = 0;              // 0 host slab, 1 device, 2 disk
    uint64_t last_use = 0;     // logical clock (monotonic counter), for LRU
    // tier-0/1 payload pointers are owned by the caller (Pool/Layer); the store only tracks residency
    const uint8_t* host_ptr = nullptr;   // tier 0 source (pinned slab or GGUF host copy)
    uint8_t* dev_ptr = nullptr;          // tier 1 destination (slot in the VRAM pool)
};

class ExpertStore {
public:
    // caps in bytes; 0 = unlimited (tier disabled when its cap is 0 and it is not the default tier)
    ExpertStore(size_t slab_bytes, size_t vram_bytes, const std::string& disk_dir = "")
        : slab_cap_(slab_bytes), vram_cap_(vram_bytes), disk_dir_(disk_dir) {}

    bool enabled() const { return slab_cap_ > 0 || vram_cap_ > 0 || !disk_dir_.empty(); }

    // Register an expert.  tier 0 by default (host only).  Returns false if bytes > vram_cap_ (can never
    // be resident) - caller should keep it host-only permanently.
    bool add(uint64_t key, size_t bytes, const uint8_t* host_ptr, uint8_t* dev_ptr) {
        if (recs_.count(key)) return false;
        ExpertRec r;
        r.key = key; r.bytes = bytes; r.host_ptr = host_ptr; r.dev_ptr = dev_ptr;
        r.tier = 0;
        recs_[key] = r;
        lru0_.push_back(key);
        if (slab_cap_ > 0) slab_used_ += bytes;   // registered into the pinned slab
        return bytes <= vram_cap_ || vram_cap_ == 0;
    }

    // Ensure the expert is in tier 1 (device).  Moves it up from tier 0/2, evicting LRU tier-1 experts
    // (which park to tier 0, or tier 2 if the disk tier is on and the slab is full) until it fits.
    // Returns the device pointer, or nullptr if it cannot be made resident (bytes > vram_cap_).
    uint8_t* ensure_device(uint64_t key) {
        auto it = recs_.find(key);
        if (it == recs_.end()) return nullptr;
        ExpertRec& r = it->second;
        r.last_use = ++clock_;
        if (r.tier == 1) { touch1_(key); return r.dev_ptr; }
        if (vram_cap_ > 0 && r.bytes > vram_cap_) return nullptr;
        // make room
        while (vram_used_ + r.bytes > vram_cap_ && vram_cap_ > 0) {
            if (!evict_one_()) break;
        }
        if (vram_cap_ > 0 && vram_used_ + r.bytes > vram_cap_) return nullptr;  // nothing evictable
        if (r.tier == 2) load_from_disk_(r);       // tier 2 -> tier 0 first (payload), then up
        erase0_(key);                              // leave the slab: tier 0's copy, or the one load_from_disk_ just filled
        if (slab_cap_ > 0) slab_used_ -= r.bytes;
        r.tier = 1;
        vram_used_ += r.bytes;
        lru1_.push_back(key);
        log_(key, "up->1");
        return r.dev_ptr;
    }

    // Park an expert out of tier 1 into tier 0 (slab) or tier 2 (disk) if the slab is full.
    void park(uint64_t key) {
        auto it = recs_.find(key);
        if (it == recs_.end() || it->second.tier != 1) return;
        ExpertRec& r = it->second;
        r.last_use = ++clock_;
        vram_used_ -= r.bytes;
        erase1_(key);
        if (slab_cap_ == 0 || slab_used_ + r.bytes <= slab_cap_) {
            r.tier = 0;
            if (slab_cap_ > 0) slab_used_ += r.bytes;
            lru0_.push_back(key);
        } else {
            r.tier = 2; save_to_disk_(r); lru2_.push_back(key);
        }
        log_(key, r.tier == 0 ? "park->0" : "park->2");
    }

    int tier_of(uint64_t key) const {
        auto it = recs_.find(key);
        return it == recs_.end() ? -1 : it->second.tier;
    }
    size_t vram_used() const { return vram_used_; }
    size_t vram_cap() const { return vram_cap_; }
    size_t slab_used() const { return slab_used_; }
    size_t slab_cap() const { return slab_cap_; }
    size_t count() const { return recs_.size(); }
    size_t count_in(int t) const {
        size_t n = 0;
        for (auto& kv : recs_) if (kv.second.tier == t) ++n;
        return n;
    }

    // ---- hooks the engine wires to real memory ops (default no-ops; tests override) ----
    // copy host_ptr -> dev_ptr (the Pool::copy_in path, TMA when IK2_TMA_H2D=1)
    std::function<void(const ExpertRec&)> copy_up;
    // tier 2 payload moves (disk read/write of the expert bytes)
    std::function<void(const ExpertRec&)> save_to_disk;
    std::function<void(ExpertRec&)> load_from_disk;

private:
    bool evict_one_() {
        if (lru1_.empty()) return false;
        uint64_t k = lru1_.front();
        auto it = recs_.find(k);
        if (it == recs_.end()) { lru1_.pop_front(); return true; }
        park(k);
        return true;
    }
    void touch1_(uint64_t key) { erase1_(key); lru1_.push_back(key); }
    void erase0_(uint64_t key) {
        auto i = std::find(lru0_.begin(), lru0_.end(), key);
        if (i != lru0_.end()) lru0_.erase(i);
    }
    void erase1_(uint64_t key) {
        auto i = std::find(lru1_.begin(), lru1_.end(), key);
        if (i != lru1_.end()) lru1_.erase(i);
    }
    void save_to_disk_(const ExpertRec& r) { if (save_to_disk) save_to_disk(r); }
    void load_from_disk_(ExpertRec& r) {
        if (load_from_disk) load_from_disk(r);
        r.tier = 0;
        if (slab_cap_ > 0) slab_used_ += r.bytes;
        lru0_.push_back(r.key);
    }
    void log_(uint64_t key, const char* what) {
        if (debug_) std::fprintf(stderr, "[tier] key=%llu %s (vram %.2f/%.2f GiB slab %.2f/%.2f GiB)\n",
                                (unsigned long long) key, what, vram_used_ / 1073741824.0,
                                vram_cap_ / 1073741824.0, slab_used_ / 1073741824.0, slab_cap_ / 1073741824.0);
    }

    size_t slab_cap_, vram_cap_;
    std::string disk_dir_;
    size_t slab_used_ = 0, vram_used_ = 0;
    uint64_t clock_ = 0;
    bool debug_ = false;
    std::unordered_map<uint64_t, ExpertRec> recs_;
    std::deque<uint64_t> lru0_, lru1_, lru2_;

public:
    void set_debug(bool d) { debug_ = d; }
};

// ---- fit_ctx: VRAM budget for --max-context (port of seppia's gpu::fit_ctx) ----
// Given fixed costs (weights, activations, scratch) and per-position KV bytes per layer, returns the
// largest context that fits in vram_bytes, clamped to [min_ctx, max_ctx].  KV bytes/pos/layer for the
// ik2 formats: f16 = 2*KV*D*2, fp8 = 2*KV*D*1, int8 = 2*KV*D*1, turbo6 = 2*98*KV (ik2_turbo6.h).
struct FitInput {
    size_t vram_bytes;        // total device memory usable for KV+weights
    size_t fixed_bytes;       // weights + activations + scratch (everything not KV)
    size_t kv_bytes_per_pos;  // summed over layers: 2 * row_bytes(KV, D) per layer
    long min_ctx = 4096;
    long max_ctx = 1 << 20;
};
inline long fit_ctx(const FitInput& in) {
    if (in.kv_bytes_per_pos == 0) return in.max_ctx;
    size_t avail = in.vram_bytes > in.fixed_bytes ? in.vram_bytes - in.fixed_bytes : 0;
    long c = (long) (avail / in.kv_bytes_per_pos);
    if (c < in.min_ctx) c = in.min_ctx;
    if (c > in.max_ctx) c = in.max_ctx;
    return c;
}

// ============================================================================================
// The upstream tier::Store contract (DESIGN.md "5.3 KV Storage Tier", include/seppia/tier.h): the store of
// PARKED CONVERSATIONS - the KV of a finished conversation kept in host RAM (and optionally on disk) so a later
// request can resume from its prefix.  This is a different thing from the ExpertStore above (the engine's MoE
// expert residency), and it is the seam's actual contract: Kind / Location / HostMode / Fingerprint / Entry /
// Meta / PrefixMatch / Usage / Stats / Settings.
//
// The device half (the spans of device memory a park / restore moves, and the per-entry cuda::Event fence) lives
// in the engine; here is the host half: the entries, the prefix matching and the byte accounting.
// ============================================================================================

// Where a store keeps its entries (upstream's Kind).
enum class StoreKind : uint8_t { host_ram, disk, host_and_disk };

// Where one entry currently lives (upstream's Location).
enum class Location : uint8_t { host_ram, disk };

// How the host budget is decided (upstream's HostMode).
enum class HostMode : uint8_t { auto_size, fixed_bytes, disabled };

// The identity of what is parked: the model, the policy, the edits and the drafter that produced it.  An entry is
// only reusable under the same fingerprint (upstream's Fingerprint).
struct Fingerprint {
    uint64_t model_hash = 0;
    uint64_t policy_hash = 0;
    uint64_t edit_hash = 0;
    uint64_t drafter_hash = 0;
    kv::Format kv_format = kv::Format::int8;
    uint32_t layout_version = 3;

    constexpr bool operator==(const Fingerprint&) const noexcept = default;

    // The fingerprint serialized field by field (the DESIGN.md "Fingerprint (serialized field-by-field)"): the
    // hashes in order, then the format and the layout version.  Two fingerprints match iff these bytes match.
    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> out;
        out.reserve(4 * sizeof(uint64_t) + sizeof(uint32_t) + 1);
        for (uint64_t h : {model_hash, policy_hash, edit_hash, drafter_hash}) {
            for (int i = 0; i < 8; ++i) out.push_back((uint8_t) (h >> (8 * i)));
        }
        out.push_back((uint8_t) kv_format);
        for (int i = 0; i < 4; ++i) out.push_back((uint8_t) (layout_version >> (8 * i)));
        return out;
    }
};

// What is parked: the conversation's tokens, the drafter's context and the runtime's metadata (upstream's Entry).
struct Entry {
    std::vector<int32_t> tokens;
    std::vector<int32_t> drafter_context;
    std::vector<int32_t> runtime_metadata;
    bool warmed_prefix = false;
};

// An entry's metadata (upstream's Meta).
struct Meta {
    uint64_t id = 0;
    Entry entry;
    size_t payload_bytes = 0;
    Location resident = Location::host_ram;
};

// A prefix match (upstream's PrefixMatch).
struct PrefixMatch {
    uint64_t id = 0;
    int matched_tokens = 0;
    Location resident = Location::host_ram;
};

// One tier's usage (upstream's Usage).
struct Usage {
    int slots_used = 0;
    size_t used_bytes = 0;
    size_t budget_bytes = 0;
};

// Both tiers' usage (upstream's Stats).
struct Stats {
    std::optional<Usage> host;
    std::optional<Usage> disk;
};

// The store's settings (upstream's tier::Settings).
struct Settings {
    HostMode host_mode = HostMode::auto_size;
    size_t host_budget_bytes = 0;
    std::optional<std::filesystem::path> disk_dir;
    std::optional<size_t> disk_budget_bytes;
    int min_park_tokens = 256;
};

inline constexpr size_t k_default_disk_budget_bytes = size_t{16} << 30;

// The host half of upstream's tier::Store: the parked entries, their prefixes and their byte accounting.
// The device spans (what a park / restore moves) are the engine's; this keeps the payloads as byte blobs.
class ParkStore {
public:
    ParkStore(const Settings& settings, const Fingerprint& fingerprint)
        : settings_(settings), fingerprint_(fingerprint) {
        disk_budget_ = settings.disk_budget_bytes.value_or(k_default_disk_budget_bytes);
        if (settings_.host_mode == HostMode::disabled) host_budget_ = 0;
        else if (settings_.host_mode == HostMode::fixed_bytes) host_budget_ = settings_.host_budget_bytes;
    }

    StoreKind kind() const noexcept {
        const bool host = host_budget_ > 0;
        const bool disk = settings_.disk_dir.has_value() && disk_budget_ > 0;
        if (host && disk) return StoreKind::host_and_disk;
        if (disk) return StoreKind::disk;
        return StoreKind::host_ram;
    }

    const Fingerprint& fingerprint() const noexcept { return fingerprint_; }

    // park(): store an entry's payload.  A new entry supersedes the ones it is a strict prefix of (the DESIGN.md
    // "full-entry strict-prefix superseding").  Returns the entry's id, or 0 when it was not parked (the entry is
    // shorter than min_park_tokens, or no budget).
    uint64_t park(const Entry& entry, const std::vector<uint8_t>& payload) {
        if (static_cast<int>(entry.tokens.size()) < settings_.min_park_tokens) return 0;
        // supersede the entries this one extends (they are strict prefixes of it)
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (is_strict_prefix(it->second.entry.tokens, entry.tokens)) {
                remove_locked(it);
                it = entries_.begin();   // the map changed: restart
                continue;
            }
            ++it;
        }
        const uint64_t id = next_id_++;
        Item item;
        item.entry = entry;
        item.payload = payload;
        item.bytes = payload.size();
        item.resident = host_budget_ > 0 ? Location::host_ram : Location::disk;
        entries_[id] = std::move(item);
        recount();
        return id;
    }

    // find_prefix(): the longest parked entry that is a prefix of the prompt (upstream's find_prefix).
    std::optional<PrefixMatch> find_prefix(const std::vector<int32_t>& prompt, int min_tokens) const {
        std::optional<PrefixMatch> best;
        for (const auto& [id, item] : entries_) {
            const int matched = common_prefix_len(item.entry.tokens, prompt);
            if (matched < min_tokens) continue;
            if (!best || matched > best->matched_tokens) {
                best = PrefixMatch{id, matched, item.resident};
            }
        }
        return best;
    }

    // meta(): an entry's metadata (upstream's meta()).
    std::shared_ptr<const Meta> meta(uint64_t id) const {
        auto it = entries_.find(id);
        if (it == entries_.end()) return nullptr;
        auto m = std::make_shared<Meta>();
        m->id = id;
        m->entry = it->second.entry;
        m->payload_bytes = it->second.bytes;
        m->resident = it->second.resident;
        return m;
    }

    // restore_bytes(): the entry's payload (upstream's restore_bytes()).
    bool restore_bytes(uint64_t id, std::vector<uint8_t>& out) const {
        auto it = entries_.find(id);
        if (it == entries_.end()) return false;
        out = it->second.payload;
        return true;
    }

    void remove(uint64_t id) {
        auto it = entries_.find(id);
        if (it == entries_.end()) return;
        remove_locked(it);
        recount();
    }

    void clear() {
        entries_.clear();
        recount();
    }

    // stats(): the usage of both tiers (upstream's stats()).
    Stats stats() const {
        Stats s;
        if (host_budget_ > 0) {
            Usage u;
            u.budget_bytes = host_budget_;
            for (const auto& [id, item] : entries_)
                if (item.resident == Location::host_ram) { ++u.slots_used; u.used_bytes += item.bytes; }
            s.host = u;
        }
        if (settings_.disk_dir.has_value() && disk_budget_ > 0) {
            Usage u;
            u.budget_bytes = disk_budget_;
            for (const auto& [id, item] : entries_)
                if (item.resident == Location::disk) { ++u.slots_used; u.used_bytes += item.bytes; }
            s.disk = u;
        }
        return s;
    }

    size_t count() const noexcept { return entries_.size(); }

private:
    struct Item {
        Entry entry;
        std::vector<uint8_t> payload;
        size_t bytes = 0;
        Location resident = Location::host_ram;
    };

    static bool is_strict_prefix(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
        if (a.size() >= b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) return false;
        return true;
    }

    static int common_prefix_len(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
        const size_t n = a.size() < b.size() ? a.size() : b.size();
        size_t i = 0;
        while (i < n && a[i] == b[i]) ++i;
        return (int) i;
    }

    void remove_locked(std::map<uint64_t, Item>::iterator it) {
        if (it->second.resident == Location::host_ram) {
            if (host_used_ >= it->second.bytes) host_used_ -= it->second.bytes;
        } else {
            if (disk_used_ >= it->second.bytes) disk_used_ -= it->second.bytes;
        }
        entries_.erase(it);
    }

    void recount() {
        host_used_ = 0;
        disk_used_ = 0;
        for (const auto& [id, item] : entries_) {
            if (item.resident == Location::host_ram) host_used_ += item.bytes;
            else disk_used_ += item.bytes;
        }
    }

    Settings settings_;
    Fingerprint fingerprint_;
    std::map<uint64_t, Item> entries_;
    uint64_t next_id_ = 1;
    size_t host_budget_ = 0;
    size_t disk_budget_ = 0;
    size_t host_used_ = 0;
    size_t disk_used_ = 0;
};

}}  // namespace ik2::tier
