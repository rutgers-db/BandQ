#!/usr/bin/env python3
"""Offline FAISS IVF partition preparation (`prepare_ivf.py`).

Matches the standard RaBitQ / SAQ benchmark protocol: runs FAISS k-means on `base`
(`.fvecs` or `.fbin`) and exports coarse centroids and cluster IDs.
"""
import argparse
import os
import time
import numpy as np
import faiss


def read_vectors(path: str) -> np.ndarray:
    if path.endswith(".fbin"):
        with open(path, "rb") as f:
            n, d = np.fromfile(f, dtype=np.uint32, count=2)
            return np.fromfile(f, dtype=np.float32).reshape(int(n), int(d))
    d = int(np.fromfile(path, dtype=np.int32, count=1)[0])
    return np.fromfile(path, dtype=np.float32).reshape(-1, d + 1)[:, 1:].copy()


def write_fvecs(path: str, arr: np.ndarray) -> None:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    n, d = arr.shape
    out = np.empty((n, d + 1), dtype=np.int32)
    out[:, 0] = d
    out[:, 1:] = arr.view(np.int32)
    out.tofile(path)


def write_fbin(path: str, arr: np.ndarray) -> None:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    n, d = arr.shape
    with open(path, "wb") as f:
        np.array([n, d], dtype=np.uint32).tofile(f)
        arr.tofile(f)


def write_ivecs(path: str, arr: np.ndarray) -> None:
    arr = np.ascontiguousarray(arr, dtype=np.int32)
    if arr.ndim == 1:
        arr = arr[:, None]
    n, d = arr.shape
    out = np.empty((n, d + 1), dtype=np.int32)
    out[:, 0] = d
    out[:, 1:] = arr
    out.tofile(path)


def write_ibin(path: str, arr: np.ndarray) -> None:
    arr = np.ascontiguousarray(arr, dtype=np.int32)
    if arr.ndim == 1:
        arr = arr[:, None]
    n, d = arr.shape
    with open(path, "wb") as f:
        np.array([n, d], dtype=np.uint32).tofile(f)
        arr.tofile(f)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train coarse IVF centroids and cluster IDs via FAISS k-means.")
    ap.add_argument("--base", required=True, help="Input base vectors (.fvecs or .fbin)")
    ap.add_argument("--out-prefix", required=True, help="Output prefix (<prefix>_centroids.*, <prefix>_cids.*)")
    ap.add_argument("--nlist", type=int, default=1024, help="Number of IVF clusters (default: 1024)")
    ap.add_argument("--niter", type=int, default=20, help="K-means iterations (default: 20)")
    ap.add_argument("--metric", choices=["l2", "ip"], default="l2", help="Distance metric (l2 or spherical ip)")
    ap.add_argument("--threads", type=int, default=0, help="FAISS OpenMP threads (0 = default)")
    ap.add_argument("--seed", type=int, default=1234, help="Random seed")
    args = ap.parse_args()

    if args.threads > 0:
        faiss.omp_set_num_threads(args.threads)

    t0 = time.perf_counter()
    base = read_vectors(args.base)
    n, d = base.shape

    spherical = (args.metric == "ip")
    km = faiss.Kmeans(d, args.nlist, niter=args.niter, seed=args.seed, spherical=spherical, verbose=False)
    km.train(base)
    centroids = km.centroids.copy()

    index = faiss.IndexFlatIP(d) if args.metric == "ip" else faiss.IndexFlatL2(d)
    index.add(centroids)
    _, labels = index.search(base, 1)
    cids = labels[:, 0].astype(np.int32)

    out_dir = os.path.dirname(args.out_prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    use_bin = args.base.endswith(".fbin")
    cent_path = f"{args.out_prefix}_centroids.{'fbin' if use_bin else 'fvecs'}"
    cids_path = f"{args.out_prefix}_cids.{'ibin' if use_bin else 'ivecs'}"
    if use_bin:
        write_fbin(cent_path, centroids)
        write_ibin(cids_path, cids)
    else:
        write_fvecs(cent_path, centroids)
        write_ivecs(cids_path, cids)

    elapsed = time.perf_counter() - t0
    print(f"ivf_prepared n={n} dim={d} nlist={args.nlist} metric={args.metric} time_s={elapsed:.2f}")
    print(f"  centroids: {cent_path}")
    print(f"  cids:      {cids_path}")


if __name__ == "__main__":
    main()
