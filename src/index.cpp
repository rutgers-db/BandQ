#include "bandq.hpp"

#include <omp.h>
#include <xmmintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "banded_internal.hpp"
#include "coarse.hpp"
#include "cpu_check.hpp"
#include "kernel_avx512.hpp"
#include "layout.hpp"
#include "lut.hpp"
#include "topk.hpp"

namespace bandq {

namespace {

constexpr unsigned kLocateShift = 10;
constexpr char kIndexMagic[8] = {'F', 'S', 'A', 'Q', 'I', 'D', 'X', '\0'};
constexpr std::uint32_t kLittleEndianTag = 0x01020304u;

constexpr std::size_t kCoarseBatch = 8;

int resolve_max_threads(int requested) noexcept {
    if (requested > 0) return requested;
    return std::max(1, omp_get_max_threads());
}

struct WorkerWorkspace {
    detail::QueryLutWorkspace lut;
    detail::DynSurvivorBuf sbuf;
    std::vector<float> centred_queries;           // [kCoarseBatch * active_dim]
    std::vector<float> coarse_dists;              // [kCoarseBatch * padded_nlist]
    std::vector<std::uint64_t> coarse_heap;       // [nlist + 1]
    std::vector<std::uint32_t> probe_lists;       // [kCoarseBatch * nlist]
    std::vector<float> probe_keys;                // [kCoarseBatch * nlist]

    std::vector<std::uint64_t> heap_storage;      // [2 * (cap_topk + 1)]
    std::vector<std::uint64_t> pendings[2];
    std::vector<float> list_coarse_cache;         // [nlist]

    std::size_t cap_topk = 0;

    void init(const detail::CompiledLayout& layout, const detail::CoarseEngine& coarse, std::size_t init_topk = 256) {
        lut.init(layout);
        sbuf.ensure(2048);
        centred_queries.resize(kCoarseBatch * coarse.active_dim());
        coarse_dists.resize(kCoarseBatch * coarse.padded_nlist());
        coarse_heap.resize(coarse.nlist() + 1);
        probe_lists.resize(kCoarseBatch * coarse.nlist());
        probe_keys.resize(kCoarseBatch * coarse.nlist());
        pendings[0].reserve(1024);
        pendings[1].reserve(1024);
        list_coarse_cache.resize(coarse.nlist(), 0.0f);
        ensure_topk(init_topk);
    }

    void ensure_topk(std::size_t top_k) {
        if (top_k <= cap_topk) return;
        cap_topk = std::max(top_k, cap_topk * 2);
        heap_storage.resize(2 * (cap_topk + 1));
    }
};

// Thread-safe RAII workspace pool:
//   - Zero heap allocations on the single-caller hot path (reuses pre-warmed workspaces).
//   - Dynamically allocates extra workspaces if multiple application threads call `search()`
//     concurrently, returning them to the pool upon completion up to `max_retained`.
class WorkspacePool {
public:
    void prewarm(int count, const detail::CompiledLayout& layout, const detail::CoarseEngine& coarse) {
        max_retained_ = static_cast<std::size_t>(std::max(1, count)) * 2;
        std::vector<std::unique_ptr<WorkerWorkspace>> tmp(static_cast<std::size_t>(count));
        #pragma omp parallel for num_threads(count) schedule(static, 1)
        for (int t = 0; t < count; ++t) {
            auto ws = std::make_unique<WorkerWorkspace>();
            ws->init(layout, coarse, 256);
            tmp[static_cast<std::size_t>(t)] = std::move(ws);
        }
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& ws : tmp) free_.push_back(std::move(ws));
    }

    void acquire(std::size_t count,
                 const detail::CompiledLayout& layout,
                 const detail::CoarseEngine& coarse,
                 std::vector<std::unique_ptr<WorkerWorkspace>>& out) {
        out.clear();
        out.reserve(count);
        {
            std::lock_guard<std::mutex> lk(mu_);
            const std::size_t take = std::min(count, free_.size());
            for (std::size_t i = 0; i < take; ++i) {
                out.push_back(std::move(free_.back()));
                free_.pop_back();
            }
        }
        while (out.size() < count) {
            auto ws = std::make_unique<WorkerWorkspace>();
            ws->init(layout, coarse, 256);
            out.push_back(std::move(ws));
        }
    }

    void release(std::vector<std::unique_ptr<WorkerWorkspace>>& held) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& ws : held) {
            if (ws && free_.size() < max_retained_) {
                free_.push_back(std::move(ws));
            }
        }
        held.clear();
    }

private:
    std::mutex mu_;
    std::vector<std::unique_ptr<WorkerWorkspace>> free_;
    std::size_t max_retained_ = 64;
};

class WorkspaceLease {
public:
    WorkspaceLease(WorkspacePool& pool,
                   std::size_t count,
                   const detail::CompiledLayout& layout,
                   const detail::CoarseEngine& coarse)
        : pool_(pool) {
        pool_.acquire(count, layout, coarse, held_);
    }
    ~WorkspaceLease() { pool_.release(held_); }

    WorkspaceLease(const WorkspaceLease&) = delete;
    WorkspaceLease& operator=(const WorkspaceLease&) = delete;

    WorkerWorkspace& operator[](std::size_t i) noexcept { return *held_[i]; }

private:
    WorkspacePool& pool_;
    std::vector<std::unique_ptr<WorkerWorkspace>> held_;
};

// Binary serialization helpers
template <class T>
void write_pod(std::ostream& out, const T& v) {
    out.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

template <class T>
T read_pod(std::istream& in) {
    T v{};
    if (!in.read(reinterpret_cast<char*>(&v), sizeof(T))) {
        throw std::runtime_error("bandq: unexpected EOF while loading index");
    }
    return v;
}

template <class T>
void write_vec(std::ostream& out, const std::vector<T>& v) {
    const auto n = static_cast<std::uint64_t>(v.size());
    write_pod(out, n);
    if (n > 0) out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
}

template <class T>
std::vector<T> read_vec(std::istream& in) {
    const auto n = static_cast<std::size_t>(read_pod<std::uint64_t>(in));
    std::vector<T> v(n);
    if (n > 0 && !in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T)))) {
        throw std::runtime_error("bandq: unexpected EOF while loading vector payload");
    }
    return v;
}

template <class T>
void write_aligned(std::ostream& out, const detail::AlignedBuffer<T>& b) {
    const auto n = static_cast<std::uint64_t>(b.size());
    write_pod(out, n);
    if (n > 0) out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(n * sizeof(T)));
}

template <class T>
detail::AlignedBuffer<T> read_aligned(std::istream& in) {
    const auto n = static_cast<std::size_t>(read_pod<std::uint64_t>(in));
    detail::AlignedBuffer<T> b(n);
    if (n > 0 && !in.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(n * sizeof(T)))) {
        throw std::runtime_error("bandq: unexpected EOF while loading aligned buffer");
    }
    return b;
}

}  // namespace

struct Index::Impl {
    Metric metric = Metric::L2;
    std::size_t dim = 0;
    std::size_t nlist = 0;
    std::size_t total_vectors = 0;
    int default_threads = 1;

    detail::CoarseEngine coarse;
    detail::CompiledLayout layout;
    std::vector<detail::PackedList> lists;
    std::vector<VectorId> slot_to_id;
    std::vector<std::uint32_t> list_slot_offsets;   // [nlist + 1]
    std::vector<std::uint32_t> block_to_list;       // Fast O(1) slot -> (list, row) locator

    mutable WorkspacePool pool;

    Impl() = default;

    Impl(detail::CodebookSpec&& spec, detail::EncodedDatabase&& db, int threads)
        : metric(spec.metric),
          dim(spec.dim),
          nlist(spec.nlist),
          default_threads(resolve_max_threads(threads)),
          coarse((detail::ensure_cpu_supports_avx512_bandq(), spec)),
          layout(detail::build_compiled_layout(spec, db, coarse.rotated_centroids(), default_threads)) {
        init_from_database(spec, db);
        spec = detail::CodebookSpec{};
        db = detail::EncodedDatabase{};
    }

    void init_from_database(const detail::CodebookSpec& spec, detail::EncodedDatabase& db) {
        coarse.set_anchor(layout.raw_anchor);

        lists.resize(nlist);
        list_slot_offsets.resize(nlist + 1, 0);

        std::size_t total_padded = 0;
        for (std::size_t l = 0; l < nlist; ++l) {
            total_vectors += db.lists[l].size();
            const std::size_t padded = (db.lists[l].size() + detail::kTileSize - 1) & ~(detail::kTileSize - 1);
            list_slot_offsets[l] = static_cast<std::uint32_t>(total_padded);
            total_padded += padded;
        }
        list_slot_offsets[nlist] = static_cast<std::uint32_t>(total_padded);
        if (total_padded > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max() - 1)) {
            throw std::overflow_error("bandq: total packed slots exceed uint32_t capacity");
        }

        slot_to_id.assign(total_padded, kInvalidId);
        std::exception_ptr pack_err;
        #pragma omp parallel for num_threads(default_threads) schedule(dynamic, 1)
        for (std::size_t l = 0; l < nlist; ++l) {
            try {
                const std::uint32_t base = list_slot_offsets[l];
                lists[l] = detail::pack_list(spec, layout, db.lists[l],
                                             coarse.rotated_centroids() + l * layout.active_dim,
                                             base, slot_to_id.data() + base);
                db.lists[l] = detail::EncodedList{};
            } catch (...) {
                #pragma omp critical
                {
                    if (!pack_err) pack_err = std::current_exception();
                }
            }
        }
        if (pack_err) std::rethrow_exception(pack_err);

        coarse.clear_build_temporaries();
        rebuild_locator();
        pool.prewarm(default_threads, layout, coarse);
    }

    void rebuild_locator() {
        const std::size_t total_padded = list_slot_offsets.empty() ? 0 : list_slot_offsets.back();
        block_to_list.resize((total_padded >> kLocateShift) + 1, 0);
        for (std::size_t b = 0, l = 0; b < block_to_list.size(); ++b) {
            const std::uint32_t pos = static_cast<std::uint32_t>(b << kLocateShift);
            while (l + 1 < nlist && list_slot_offsets[l + 1] <= pos) ++l;
            block_to_list[b] = static_cast<std::uint32_t>(l);
        }
    }

    struct LocatedSlot {
        std::size_t list;
        std::size_t row;
    };

    [[gnu::always_inline]] LocatedSlot locate(std::uint32_t slot) const noexcept {
        std::size_t l = block_to_list[slot >> kLocateShift];
        while (l + 1 < nlist && list_slot_offsets[l + 1] <= slot) ++l;
        return LocatedSlot{l, static_cast<std::size_t>(slot - list_slot_offsets[l])};
    }

    [[gnu::always_inline]] void prefetch_candidate(LocatedSlot loc, std::size_t rescore_rows, bool full_exact) const noexcept {
        const detail::PackedList& pl = lists[loc.list];
        const std::size_t tile = loc.row / detail::kTileSize;
        const std::uint8_t* head = pl.head_codes.data() + tile * layout.head_pairs * detail::kTileSize;
        const std::size_t rescore_pairs = full_exact ? layout.pair_count : (rescore_rows / 2);
        const std::size_t head_pf = std::min(layout.head_pairs, rescore_pairs);
        for (std::size_t p = 0; p < head_pf; p += 2) {
            _mm_prefetch(reinterpret_cast<const char*>(head + p * detail::kTileSize), _MM_HINT_T0);
        }
        if (rescore_pairs > layout.head_pairs && layout.tail_pairs > 0) {
            const std::size_t tail_bytes = std::min(layout.tail_pairs, rescore_pairs - layout.head_pairs);
            const std::uint8_t* tail = pl.tail_codes.data() + loc.row * layout.tail_pairs;
            for (std::size_t off = 0; off < tail_bytes; off += 64) {
                _mm_prefetch(reinterpret_cast<const char*>(tail + off), _MM_HINT_T0);
            }
        }
    }

    void finish_query_output(const SearchOptions& options,
                             const detail::QueryLutWorkspace& lw,
                             detail::TopKHeap& topk,
                             std::vector<std::uint64_t>& pend,
                             const float* list_coarse,
                             VectorId* out_ids,
                             float* out_scores) const noexcept {
        if (options.refine_lut) {
            const std::uint64_t cut = detail::TopKHeap::pack(topk.threshold(), 0xffffffffU);
            std::size_t keep = 0;
            for (std::size_t i = 0; i < pend.size(); ++i) {
                if (pend[i] <= cut) pend[keep++] = pend[i];
            }
            pend.resize(keep);
            std::sort(pend.begin(), pend.end());

            topk.clear();
            const bool full_exact = lw.rescore_rows >= layout.padded_rows;
            if (!pend.empty()) {
                prefetch_candidate(locate(static_cast<std::uint32_t>(pend[0])), lw.rescore_rows, full_exact);
            }
            for (std::size_t i = 0; i < pend.size(); ++i) {
                const detail::Candidate cand = detail::TopKHeap::unpack(pend[i]);
                if (!(cand.key <= topk.threshold())) break;
                if (i + 1 < pend.size()) {
                    prefetch_candidate(locate(static_cast<std::uint32_t>(pend[i + 1])), lw.rescore_rows, full_exact);
                }
                const LocatedSlot loc = locate(cand.id);
                const float exact_or_part = full_exact
                    ? detail::rescore_exact_avx512(lists[loc.list], layout, lw.float_lut.data(),
                                                   loc.row, list_coarse[loc.list])
                    : detail::rescore_partial_avx512(lists[loc.list], layout, lw.err_lut.data(),
                                                     loc.row, lw.rescore_rows, cand.key, lw.rescore_margin);
                topk.push(exact_or_part, cand.id);
            }
        }

        topk.sort_ascending();
        const std::size_t found = topk.size();
        for (std::size_t r = 0; r < found; ++r) {
            const detail::Candidate c = detail::TopKHeap::unpack(topk.raw()[r]);
            out_ids[r] = slot_to_id[c.id];
            out_scores[r] = (metric == Metric::L2) ? c.key : -c.key;
        }
        const float missing = (metric == Metric::L2)
            ? std::numeric_limits<float>::infinity()
            : -std::numeric_limits<float>::infinity();
        for (std::size_t r = found; r < options.top_k; ++r) {
            out_ids[r] = kInvalidId;
            out_scores[r] = missing;
        }
    }

    void search_few_queries(const float* queries, std::size_t num_queries,
                            const SearchOptions& options, std::size_t eff_nprobe,
                            int threads, WorkspaceLease& lease,
                            VectorId* out_ids, float* out_scores) const {
        WorkerWorkspace& ws0 = lease[0];
        ws0.ensure_topk(options.top_k);
        coarse.transform_queries(queries, num_queries, layout.rot_anchor.data(), ws0.centred_queries.data());
        coarse.search_coarse_batch(queries, num_queries, eff_nprobe,
                                   ws0.coarse_dists.data(), ws0.coarse_heap.data(),
                                   ws0.probe_lists.data(), ws0.probe_keys.data());

        for (std::size_t q = 0; q < num_queries; ++q) {
            detail::QueryLutWorkspace& lw = ws0.lut;
            detail::build_query_lut_avx512(layout, ws0.centred_queries.data() + q * layout.active_dim, lw);
            detail::quantize_stages_avx512(layout, options, lw);

            const std::uint32_t* p_lists = ws0.probe_lists.data() + q * eff_nprobe;
            const float* p_keys = ws0.probe_keys.data() + q * eff_nprobe;
            if (options.refine_lut && lw.rescore_rows >= layout.padded_rows) {
                for (std::size_t p = 0; p < eff_nprobe; ++p) ws0.list_coarse_cache[p_lists[p]] = p_keys[p];
            }

            const int use_t = (eff_nprobe >= 8) ? threads : 1;
            if (use_t == 1) {
                detail::TopKHeap topk(ws0.heap_storage.data(), options.top_k);
                std::vector<std::uint64_t>& pend = ws0.pendings[0];
                pend.clear();
                for (std::size_t p = 0; p < eff_nprobe; ++p) {
                    const detail::PackedList& pl = lists[p_lists[p]];
                    if (pl.real_size == 0) continue;
                    detail::scan_list_avx512(pl, layout, lw, p_keys[p], topk,
                                             options.refine_lut ? &pend : nullptr, ws0.sbuf);
                }
                finish_query_output(options, lw, topk, pend, ws0.list_coarse_cache.data(),
                                    out_ids + q * options.top_k, out_scores + q * options.top_k);
            } else {
                detail::TopKHeap base_topk(ws0.heap_storage.data(), options.top_k);
                std::vector<std::uint64_t>& base_pend = ws0.pendings[0];
                base_pend.clear();
                const std::size_t warm = std::min<std::size_t>(2, eff_nprobe);
                for (std::size_t p = 0; p < warm; ++p) {
                    const detail::PackedList& pl = lists[p_lists[p]];
                    if (pl.real_size == 0) continue;
                    detail::scan_list_avx512(pl, layout, lw, p_keys[p], base_topk,
                                             options.refine_lut ? &base_pend : nullptr, ws0.sbuf);
                }

                #pragma omp parallel num_threads(use_t)
                {
                    const int tid = omp_get_thread_num();
                    WorkerWorkspace& tws = lease[static_cast<std::size_t>(tid)];
                    tws.ensure_topk(options.top_k);
                    detail::TopKHeap local_topk(tws.heap_storage.data() + (tid == 0 ? (options.top_k + 1) : 0), options.top_k);
                    for (std::size_t i = 0; i < base_topk.size(); ++i) {
                        const detail::Candidate c = detail::TopKHeap::unpack(base_topk.raw()[i]);
                        local_topk.push(c.key, c.id);
                    }
                    std::vector<std::uint64_t>& local_pend = tws.pendings[tid == 0 ? 1 : 0];
                    local_pend.clear();

                    #pragma omp for schedule(dynamic, 1) nowait
                    for (std::size_t p = warm; p < eff_nprobe; ++p) {
                        const detail::PackedList& pl = lists[p_lists[p]];
                        if (pl.real_size == 0) continue;
                        detail::scan_list_avx512(pl, layout, lw, p_keys[p], local_topk,
                                                 options.refine_lut ? &local_pend : nullptr, tws.sbuf);
                    }

                    #pragma omp critical
                    {
                        for (std::size_t i = 0; i < local_topk.size(); ++i) {
                            const detail::Candidate c = detail::TopKHeap::unpack(local_topk.raw()[i]);
                            const std::size_t clist = locate(c.id).list;
                            bool from_warm = false;
                            for (std::size_t wp = 0; wp < warm; ++wp) {
                                if (clist == p_lists[wp]) { from_warm = true; break; }
                            }
                            if (!from_warm) base_topk.push(c.key, c.id);
                        }
                        if (options.refine_lut && !local_pend.empty()) {
                            const std::uint64_t cut = detail::TopKHeap::pack(base_topk.threshold(), 0xffffffffU);
                            for (std::uint64_t pk : local_pend) {
                                if (pk <= cut) base_pend.push_back(pk);
                            }
                        }
                    }
                }

                finish_query_output(options, lw, base_topk, base_pend, ws0.list_coarse_cache.data(),
                                    out_ids + q * options.top_k, out_scores + q * options.top_k);
            }
        }
    }

    void search(const float* queries, std::size_t num_queries,
                const SearchOptions& options,
                VectorId* out_ids, float* out_scores,
                int req_threads) const {
        if (options.top_k == 0) throw std::invalid_argument("bandq: top_k must be >= 1");
        if (options.nprobe == 0) throw std::invalid_argument("bandq: nprobe must be >= 1");
        if (num_queries == 0) return;
        if (!queries || !out_ids || !out_scores) {
            throw std::invalid_argument("bandq: null query or output buffer");
        }

        const int threads = req_threads <= 0 ? default_threads : req_threads;
        const std::size_t T = static_cast<std::size_t>(threads);
        const std::size_t eff_nprobe = std::min(options.nprobe, nlist);

        if (total_vectors == 0) {
            const float missing = (metric == Metric::L2)
                ? std::numeric_limits<float>::infinity()
                : -std::numeric_limits<float>::infinity();
            std::fill_n(out_ids, num_queries * options.top_k, kInvalidId);
            std::fill_n(out_scores, num_queries * options.top_k, missing);
            return;
        }

        WorkspaceLease lease(pool, T, layout, coarse);

        if (num_queries <= 2 && threads > 1) {
            search_few_queries(queries, num_queries, options, eff_nprobe, threads, lease, out_ids, out_scores);
            return;
        }

        const std::size_t base_step = (threads == 1 || num_queries >= T * 16) ? kCoarseBatch : 1;
        std::atomic<std::size_t> cursor{0};

        #pragma omp parallel num_threads(threads)
        {
            const int tid = omp_get_thread_num();
            WorkerWorkspace& ws = lease[static_cast<std::size_t>(tid)];
            ws.ensure_topk(options.top_k);

            for (;;) {
                std::size_t q_beg = cursor.load(std::memory_order_relaxed);
                std::size_t step = 0;
                for (;;) {
                    if (q_beg >= num_queries) { step = 0; break; }
                    const std::size_t rem = num_queries - q_beg;
                    step = std::min(base_step, rem);
                    if (threads > 1 && rem <= T * 4) step = 1;
                    if (cursor.compare_exchange_weak(q_beg, q_beg + step, std::memory_order_relaxed)) break;
                }
                if (step == 0) break;

                coarse.transform_queries(queries + q_beg * dim, step,
                                         layout.rot_anchor.data(), ws.centred_queries.data());
                coarse.search_coarse_batch(queries + q_beg * dim, step, eff_nprobe,
                                           ws.coarse_dists.data(), ws.coarse_heap.data(),
                                           ws.probe_lists.data(), ws.probe_keys.data());

                for (std::size_t b = 0; b < step; ++b) {
                    const std::size_t q = q_beg + b;
                    detail::build_query_lut_avx512(layout, ws.centred_queries.data() + b * layout.active_dim, ws.lut);
                    detail::quantize_stages_avx512(layout, options, ws.lut);

                    const std::uint32_t* p_lists = ws.probe_lists.data() + b * eff_nprobe;
                    const float* p_keys = ws.probe_keys.data() + b * eff_nprobe;
                    if (options.refine_lut && ws.lut.rescore_rows >= layout.padded_rows) {
                        for (std::size_t p = 0; p < eff_nprobe; ++p) ws.list_coarse_cache[p_lists[p]] = p_keys[p];
                    }

                    detail::TopKHeap topk(ws.heap_storage.data(), options.top_k);
                    std::vector<std::uint64_t>& pend = ws.pendings[0];
                    pend.clear();

                    for (std::size_t p = 0; p < eff_nprobe; ++p) {
                        const detail::PackedList& pl = lists[p_lists[p]];
                        if (pl.real_size == 0) continue;
                        if (p + 1 < eff_nprobe) {
                            const detail::PackedList& next_pl = lists[p_lists[p + 1]];
                            if (next_pl.real_size > 0) {
                                _mm_prefetch(reinterpret_cast<const char*>(next_pl.meta.data()), _MM_HINT_T1);
                                _mm_prefetch(reinterpret_cast<const char*>(next_pl.head_codes.data()), _MM_HINT_T1);
                            }
                        }
                        detail::scan_list_avx512(pl, layout, ws.lut, p_keys[p], topk,
                                                 options.refine_lut ? &pend : nullptr, ws.sbuf);
                    }

                    finish_query_output(options, ws.lut, topk, pend, ws.list_coarse_cache.data(),
                                        out_ids + q * options.top_k, out_scores + q * options.top_k);
                }
            }
        }
    }

    void save(const std::string& path) const {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("bandq: cannot open output file for Index::save: " + path);

        out.write(kIndexMagic, sizeof(kIndexMagic));
        write_pod(out, kLittleEndianTag);

        write_pod(out, static_cast<std::uint8_t>(metric));
        write_pod(out, static_cast<std::uint64_t>(dim));
        write_pod(out, static_cast<std::uint64_t>(nlist));
        write_pod(out, static_cast<std::uint64_t>(total_vectors));

        // CoarseEngine state
        write_pod(out, static_cast<std::uint64_t>(coarse.active_dim()));
        write_pod(out, static_cast<std::uint8_t>(coarse.identity_rot() ? 1 : 0));
        write_vec(out, coarse.raw_anchor());
        write_aligned(out, coarse.rot_panels());
        write_aligned(out, coarse.cent_panels());
        write_aligned(out, coarse.cent_shifted_norm2());

        // CompiledLayout state
        write_pod(out, static_cast<std::uint64_t>(layout.num_rows));
        write_pod(out, static_cast<std::uint64_t>(layout.padded_rows));
        write_pod(out, static_cast<std::uint64_t>(layout.pair_count));
        write_pod(out, static_cast<std::uint64_t>(layout.head_pairs));
        write_pod(out, static_cast<std::uint64_t>(layout.tail_pairs));
        for (int k = 0; k < 3; ++k) write_pod(out, layout.octant_coords[k]);
        write_pod(out, layout.z_mean);
        write_pod(out, layout.z_var);
        write_vec(out, layout.raw_anchor);
        write_vec(out, layout.rot_anchor);
        write_vec(out, layout.rows);
        write_aligned(out, layout.row_probs);
        write_vec(out, layout.row_nn_corr);
        write_vec(out, layout.head_var_scale);
        write_vec(out, layout.tail_var_scale);
        write_vec(out, layout.ckpt_pairs);
        write_aligned(out, layout.transposed_weights);
        write_vec(out, layout.scattered_coords);

        // Packed database state
        write_vec(out, list_slot_offsets);
        write_vec(out, slot_to_id);
        for (std::size_t l = 0; l < nlist; ++l) {
            const detail::PackedList& pl = lists[l];
            write_pod(out, static_cast<std::uint64_t>(pl.real_size));
            write_pod(out, static_cast<std::uint64_t>(pl.tile_count));
            write_aligned(out, pl.meta);
            write_aligned(out, pl.head_codes);
            write_aligned(out, pl.tail_codes);
        }

        if (!out.good()) {
            throw std::runtime_error("bandq: I/O error while writing index to: " + path);
        }
    }

    static std::unique_ptr<Impl> load(const std::string& path, int threads) {
        detail::ensure_cpu_supports_avx512_bandq();
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("bandq: cannot open index file for Index::load: " + path);

        char magic[8];
        if (!in.read(magic, sizeof(magic)) || std::memcmp(magic, kIndexMagic, sizeof(kIndexMagic)) != 0) {
            throw std::runtime_error("bandq: invalid file magic in Index::load: " + path);
        }
        const auto endian = read_pod<std::uint32_t>(in);
        if (endian != kLittleEndianTag) {
            throw std::runtime_error("bandq: endianness mismatch in Index::load: " + path);
        }

        auto impl = std::make_unique<Impl>();
        impl->default_threads = resolve_max_threads(threads);
        const auto m_raw = read_pod<std::uint8_t>(in);
        impl->metric = (m_raw == 0) ? Metric::L2 : Metric::InnerProduct;
        impl->dim = static_cast<std::size_t>(read_pod<std::uint64_t>(in));
        impl->nlist = static_cast<std::size_t>(read_pod<std::uint64_t>(in));
        impl->total_vectors = static_cast<std::size_t>(read_pod<std::uint64_t>(in));

        const auto active_dim = static_cast<std::size_t>(read_pod<std::uint64_t>(in));
        const bool id_rot = read_pod<std::uint8_t>(in) != 0;
        auto c_raw_anchor = read_vec<float>(in);
        auto c_rot_panels = read_aligned<float>(in);
        auto c_cent_panels = read_aligned<float>(in);
        auto c_cent_norm2 = read_aligned<double>(in);
        impl->coarse.restore_serialized(impl->dim, active_dim, impl->nlist, impl->metric, id_rot,
                                        std::move(c_raw_anchor), std::move(c_rot_panels),
                                        std::move(c_cent_panels), std::move(c_cent_norm2));

        impl->layout.dim = impl->dim;
        impl->layout.active_dim = active_dim;
        impl->layout.num_rows = static_cast<std::size_t>(read_pod<std::uint64_t>(in));
        impl->layout.padded_rows = static_cast<std::size_t>(read_pod<std::uint64_t>(in));
        impl->layout.pair_count = static_cast<std::size_t>(read_pod<std::uint64_t>(in));
        impl->layout.head_pairs = static_cast<std::size_t>(read_pod<std::uint64_t>(in));
        impl->layout.tail_pairs = static_cast<std::size_t>(read_pod<std::uint64_t>(in));
        for (int k = 0; k < 3; ++k) impl->layout.octant_coords[k] = read_pod<std::uint32_t>(in);
        impl->layout.z_mean = read_pod<float>(in);
        impl->layout.z_var = read_pod<float>(in);
        impl->layout.raw_anchor = read_vec<float>(in);
        impl->layout.rot_anchor = read_vec<float>(in);
        impl->layout.rows = read_vec<detail::CompiledRow>(in);
        impl->layout.row_probs = read_aligned<float>(in);
        impl->layout.row_nn_corr = read_vec<float>(in);
        impl->layout.head_var_scale = read_vec<float>(in);
        impl->layout.tail_var_scale = read_vec<float>(in);
        impl->layout.ckpt_pairs = read_vec<std::uint32_t>(in);
        impl->layout.transposed_weights = read_aligned<float>(in);
        impl->layout.scattered_coords = read_vec<std::uint32_t>(in);

        impl->list_slot_offsets = read_vec<std::uint32_t>(in);
        impl->slot_to_id = read_vec<VectorId>(in);
        if (impl->list_slot_offsets.size() != impl->nlist + 1) {
            throw std::runtime_error("bandq: corrupted list_slot_offsets in Index::load");
        }
        impl->lists.resize(impl->nlist);
        for (std::size_t l = 0; l < impl->nlist; ++l) {
            detail::PackedList pl;
            pl.real_size = static_cast<std::size_t>(read_pod<std::uint64_t>(in));
            pl.tile_count = static_cast<std::size_t>(read_pod<std::uint64_t>(in));
            pl.slot_base = impl->list_slot_offsets[l];
            pl.meta = read_aligned<detail::TileMeta>(in);
            pl.head_codes = read_aligned<std::uint8_t>(in);
            pl.tail_codes = read_aligned<std::uint8_t>(in);
            impl->lists[l] = std::move(pl);
        }

        impl->rebuild_locator();
        impl->pool.prewarm(impl->default_threads, impl->layout, impl->coarse);
        return impl;
    }
};

Index::Index(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

Index::Index(detail::CodebookSpec&& spec, detail::EncodedDatabase&& db, int num_threads)
    : impl_(std::make_unique<Impl>(std::move(spec), std::move(db), num_threads)) {}

Index Index::build(const float* data, std::size_t num_vectors, std::size_t dim,
                   const float* centroids, std::size_t nlist,
                   const VectorId* cluster_ids,
                   const BuildOptions& options,
                   int num_threads,
                   BuildStats* out_stats) {
    const auto t_tot0 = std::chrono::steady_clock::now();
    BuildStats local_stats{};
    auto [spec, db] = detail::encode_banded_aq(data, num_vectors, dim,
                                               centroids, nlist, cluster_ids,
                                               options, num_threads, &local_stats);
    const auto t_pack0 = std::chrono::steady_clock::now();
    Index idx(std::move(spec), std::move(db), num_threads);
    local_stats.pack_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_pack0).count();
    local_stats.total_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_tot0).count();
    if (out_stats) *out_stats = local_stats;
    return idx;
}

Index::~Index() = default;
Index::Index(Index&&) noexcept = default;
Index& Index::operator=(Index&&) noexcept = default;

void Index::save(const std::string& path) const {
    impl_->save(path);
}

Index Index::load(const std::string& path, int num_threads) {
    return Index(Impl::load(path, num_threads));
}

void Index::search(const float* queries, std::size_t num_queries,
                   const SearchOptions& options,
                   VectorId* out_ids, float* out_scores,
                   int num_threads) const {
    impl_->search(queries, num_queries, options, out_ids, out_scores, num_threads);
}

SearchResult Index::search(const float* queries, std::size_t num_queries,
                           const SearchOptions& options,
                           int num_threads) const {
    SearchResult res;
    res.num_queries = num_queries;
    res.top_k = options.top_k;
    res.ids.resize(num_queries * options.top_k);
    res.scores.resize(num_queries * options.top_k);
    if (num_queries > 0) {
        impl_->search(queries, num_queries, options, res.ids.data(), res.scores.data(), num_threads);
    }
    return res;
}

std::size_t Index::num_vectors() const noexcept { return impl_->total_vectors; }
std::size_t Index::dim() const noexcept { return impl_->dim; }
std::size_t Index::num_tables() const noexcept { return impl_->layout.num_rows; }
std::size_t Index::total_bits() const noexcept { return impl_->layout.num_rows * 4; }
std::size_t Index::nlist() const noexcept { return impl_->nlist; }
Metric Index::metric() const noexcept { return impl_->metric; }

}  // namespace bandq
