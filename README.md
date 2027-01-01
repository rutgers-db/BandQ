# BandQ

C++20 implementation of **BandQ: Banded Quantization and Hybrid-Layout Progressive SIMD Scans for ANNS**.

BandQ searches IVF indexes using squared L2 distance or inner product.
The builder learns overlapping 4-bit codebooks on rotated residuals.
At query time, the AVX-512 kernel scans the first tables across a tile of
vectors, then reads the remaining codes only for surviving candidates.
The scan layout is computed during index construction.

- [Build and run the examples](#quickstart)
- [Implementation guide](#repository-layout)
- [Benchmark results and hardware](docs/benchmarks.md)

## Prerequisites

- **Hardware**: x86-64 CPU supporting **AVX-512 VBMI + VNNI** (Intel Ice Lake / Sapphire Rapids / Emerald Rapids or newer; AMD Zen 4 / EPYC Genoa or newer). Runtime CPUID checks report a descriptive error on unsupported CPUs.
- **Build Toolchain**: Linux, CMake $\ge 3.20$, C++20 compiler (GCC $\ge 11$ or Clang $\ge 14$), and OpenMP (zero external C++ library dependencies).
- **Optional Python Helper**: Python $\ge 3.9$ with `numpy` and `faiss-cpu` (used only by `python/prepare_ivf.py` to export offline k-means IVF centroids and assignments, matching the RaBitQ / SAQ benchmark protocol).

## Quickstart

### 1. Build & Run Unit Tests

```bash
git clone https://github.com/rutgers-db/BandQ.git
cd BandQ
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure -V
```

On CPUs without AVX-512 VBMI and VNNI, CTest runs the file I/O test
and reports the index suite as skipped. A full validation requires both tests to pass.

### 2. Build & Benchmark via CLI (`.fvecs`/`.ivecs` or `.fbin`/`.ibin`)

The example assumes the three SIFT files are in the repository root.
Install the optional dependencies with `python3 -m pip install numpy faiss-cpu`
if you need to generate IVF partitions.

Both classic `.fvecs`/`.ivecs` (SIFT, GIST) and modern `.fbin`/`.ibin` (Cohere, OpenAI, BigANN) formats are auto-detected by file extension. For Cosine similarity on unnormalized embeddings, L2-normalize base and query vectors beforehand and pass `--metric ip`.

```bash
# Step 1 (once per dataset): Export coarse IVF-1024 centroids & cluster IDs via FAISS k-means
python3 python/prepare_ivf.py \
    --base sift_base.fvecs \
    --out-prefix ivf/sift1024 \
    --nlist 1024 --metric l2 --threads 24

# Step 2: Train Banded-AQ codebooks, encode base vectors, and save `.bandq` index on CPU
#   Optional query-prior flags for bit allocation:
#     --query-prior id       (default: assumes queries follow base distribution)
#     --query-prior iso      (zero-assumption uniform directional weights)
#     --train-queries q.fbin (learns directional weights from training queries for OOD workloads)
./build/build_index \
    --base sift_base.fvecs \
    --centroids ivf/sift1024_centroids.fvecs \
    --cids ivf/sift1024_cids.ivecs \
    --bits 512 --beam 32 --metric l2 --threads 24 \
    --out sift_512b.bandq

# Step 3: Evaluate Recall@100 & QPS across nprobe (with optional two-stage raw-vector reranking)
OMP_PROC_BIND=close OMP_PLACES=cores ./build/bench_e2e \
    --index sift_512b.bandq \
    --queries sift_query.fvecs \
    --gt sift_groundtruth.ivecs \
    --nprobes 10,20,50,100,200 --threads 24 --repeats 5 \
    --rerank 200,400 --base sift_base.fvecs
```

The builder writes a single index file. Existing `.fsaq` files from the
paper artifact use the same binary format. The benchmark runs reranking
only at the last value of `--nprobes`. Omit `--rerank` and `--base` for
compressed-domain search alone.

### 3. C++20 API

To embed BandQ, use `add_subdirectory(BandQ)` and link your target to
`BandQ::bandq`. Set `BANDQ_BUILD_TESTS` and `BANDQ_BUILD_BENCH` to `OFF`
for a library-only build. The example assumes row-major float arrays.

```cpp
#include "bandq.hpp"

// Build from N vectors and nlist centroids, each of dimension D.
bandq::SearchResult example(const float* data, std::size_t N, std::size_t D,
                            const float* centroids, std::size_t nlist,
                            const float* queries, std::size_t num_queries) {
    bandq::BuildOptions bopt;
    bopt.total_bits = 512;
    bopt.metric = bandq::Metric::L2;
    auto index = bandq::Index::build(data, N, D, centroids, nlist, nullptr, bopt, /*num_threads=*/24);
    index.save("index.bandq");

    // Load and run thread-safe batch or single-query search
    auto loaded = bandq::Index::load("index.bandq", /*num_threads=*/24);
    bandq::SearchOptions sopt;
    sopt.top_k = 100;
    sopt.nprobe = 64;
    return loaded.search(queries, num_queries, sopt, /*num_threads=*/24);
}
```

## Repository Layout

| Path | Description |
| :--- | :--- |
| `include/bandq.hpp` | Single-header public C++20 API (`BuildOptions`, `BuildStats`, `SearchOptions`, `Index`) |
| `src/pca.{hpp,cpp}` | Self-contained Householder + SIMD Wilkinson eigensolver and SPD Cholesky routines |
| `src/quantizer.cpp` | Banded-AQ ($t=5$ + 4-bit coset LUTs) topology planner, Walsh init, and Cholesky trainer |
| `src/encoder_avx512.cpp` | Precomputed $16\times 16$ Gram-table AVX-512 M-algorithm base encoder |
| `src/coarse.{hpp,cpp}` | Shared `8x32` ZMM panel GEMM for residual projection, query rotation, and IVF probing |
| `src/layout.{hpp,cpp}` | Centroid centring, LUT variance ordering, empirical $S_{\text{tile}}/S_{\text{vec}}$ layout solver, and 3D Gray-octant tile packing |
| `src/lut.{hpp,cpp}` | AVX-512 query float LUT construction, dynamic-range `uint8` stage quantization, and conditional tail bounds |
| `src/kernel_avx512.{hpp,cpp}` | VBMI + VNNI 2-tile head scan, in-register `16x8`/`8x8` dynamic survivor re-tiling, and partial/exact rescoring |
| `src/index.cpp` | Thread-safe `WorkspacePool`, pure query-centric OpenMP scheduler, and `.bandq` serialization |
| `bench/build_index.cpp` | Standalone index builder CLI (`.fvecs`/`.fbin` $\to$ `.bandq`) |
| `bench/bench_e2e.cpp` | End-to-end Recall@K and QPS benchmark CLI (with optional exact raw-vector reranking) |
| `python/prepare_ivf.py` | Offline FAISS k-means script exporting `<prefix>_centroids.*` and `<prefix>_cids.*` |
| `tests/test_index.cpp` | Brute-force reference oracle, serialization, concurrency, I/O, and builder test suite |

## License

Released under the [MIT License](LICENSE).
