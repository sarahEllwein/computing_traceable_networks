from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import numpy.linalg as la
from numpy.typing import NDArray

def truncation_index(vector: np.ndarray, bound: float) -> int:
    vector = np.asarray(vector)
    l = len(vector)
    norm_vector = np.cumsum(vector[::-1] ** 2)
    for i in range(l - 1, -1, -1):
        if norm_vector[i] <= bound**2:
            return l - i - 1
    return l  # no truncation: all singular values are significant


def _robust_svd(C):
    # in case numpy's svd fails
    try:
        return la.svd(C, full_matrices=False)
    except la.LinAlgError:
        from scipy.linalg import svd as _scipy_svd
        return _scipy_svd(C, full_matrices=False, lapack_driver="gesvd")


def delta_svd(C, delta):
    # delta truncated SVD
    U, s, Vt = _robust_svd(C)
    rnew = truncation_index(s, delta)
    U = U[:, :rnew]
    s = s[:rnew]
    Vt = Vt[:rnew, :]
    return U, s, Vt


def truncated_svd(M, r):
    U, S, Vh = la.svd(M, full_matrices=False)
    return U[:, :r], S[:r], Vh[:r, :]

def k_mode_unfold(T, k):
    shape = T.shape
    d = len(shape)
    left = 1
    right = 1
    for j in range(k + 1):
        left *= shape[j]
    for j in range(k + 1, d):
        right *= shape[j]
    return T.reshape(left, right)


def qr(A: NDArray) -> Tuple[NDArray, NDArray]:
    # Thin QR factorization
    Q, R = la.qr(A, mode="reduced")
    return Q, R


def mode_product(core: NDArray, M: NDArray, mode: int) -> NDArray:
    # Tensor k mode product
    res = np.tensordot(M, core, axes=(1, mode))
    axes = list(range(1, mode+1)) + [0] + list(range(mode+1, res.ndim))
    return np.transpose(res, axes)


def _seq_best_order(cores):
    import itertools
    d = len(cores)
    edge_sz = {}
    for a in range(d):
        for b in range(a + 1, d):
            edge_sz[(a, b)] = cores[a].shape[b]
    phys = [cores[k].shape[k] for k in range(d)]

    def peak(order):
        p = 0
        absorbed = set()
        for k in order:
            absorbed.add(k)
            size = 1
            for j in absorbed:
                size *= phys[j]
            for (a, b), sz in edge_sz.items():
                if (a in absorbed) != (b in absorbed):
                    size *= sz
            p = max(p, size)
            if p > 1e12:
                return p
        return p

    best = min(itertools.permutations(range(d)), key=peak)
    return list(best), peak(best)


def gtn_to_dense(cores):
    # contract cores one at a time
    d = len(cores)
    order, _ = _seq_best_order(cores)
    nid = 0
    edge = {}
    for a in range(d):
        for b in range(a + 1, d):
            edge[(a, b)] = nid; nid += 1
    phys = {k: nid + k for k in range(d)}

    def idx(k):
        return [phys[k] if ax == k else edge[(min(k, ax), max(k, ax))]
                for ax in range(d)]

    def drop_unkept(x, labels, keep):
        # axes whose label is not kept are size-1 (absent edges); remove them
        dropped = [i for i, l in enumerate(labels) if l not in keep]
        assert all(x.shape[i] == 1 for i in dropped)
        x = x.reshape([n for i, n in enumerate(x.shape) if i not in dropped])
        return x, [l for l in labels if l in keep]

    absorbed = set()
    acc, acc_idx = None, None
    for k in order:
        absorbed.add(k)
        keep = {phys[j] for j in absorbed}
        for (a, b), bid in edge.items():
            if (a in absorbed) != (b in absorbed):
                keep.add(bid)
        core, cidx = cores[k], idx(k)
        if acc is None:
            acc, acc_idx = drop_unkept(core, cidx, keep)
        else:
            shared = [l for l in cidx if l in acc_idx]
            res = np.tensordot(acc, core, axes=([acc_idx.index(l) for l in shared],
                                                [cidx.index(l) for l in shared]))
            labels = [l for l in acc_idx if l not in shared] + [l for l in cidx if l not in shared]
            acc, acc_idx = drop_unkept(res, labels, keep)
    perm = [acc_idx.index(phys[k]) for k in range(d)]
    return np.transpose(acc, perm).squeeze()


class GtnDenseExceeded(RuntimeError):
    """Raised when the DoF of a GTN exceeds the dense DoF."""


__all__ = [
    # decomposition and contraction
    "gtn_svd",
    "gtn_svd_ada",
    "fctn_svd",
    "gtn_to_dense",
    # traceable-path layout, addition, rounding
    "traceable_path",
    "reorder_gtn",
    "gtn_add",
    "gtn_round",
    "gtn_fro_norm",
    # metrics
    "gtn_ranks",
    "compute_df",
    "rel_l2",
    # linear-algebra primitives
    "delta_svd",
    "truncated_svd",
    "split_rank",
    "k_mode_unfold",
    "qr",
    "mode_product",
]


def prime_factors(n):
    factors = []
    # Handle even factors first to allow skipping even numbers in the loop
    while n % 2 == 0:
        factors.append(2)
        n //= 2
    
    # Check odd numbers from 3 up to sqrt(n)
    for i in range(3, int(math.sqrt(n)) + 1, 2):
        while n % i == 0:
            factors.append(i)
            n //= i
            
    # If n is still > 1, the remaining n must be prime
    if n > 1:
        factors.append(n)
    return factors


def split_rank(rank, k):
    # split rank rule (Algorithm 2 of FCTN-SVD), adapted to GTN-SVD

    # Initialize rank vector r
    r = [1]*k

    # Compute prime factors of rank(X, delta)
    a = prime_factors(rank)
    dim = len(a)

    if dim <= k:
        r[:dim] = a
    else:
        r = a[:k]
        a = np.flip(a[k:])
        dim = len(a)
        while dim > k:  
            r = r * a[:k]
            a = a[k:]
            dim = len(a)
        r[k-dim:] *= a
    return r


def gtn_svd_ada(X, rm, eps):
    dim = np.diag(rm)
    d = len(dim)
    G = [None] * d
    new_rm = rm.copy()

    ## Compute deltas
    ks = np.arange(d-1) + 1
    delta = np.sqrt(2*(d-ks))/np.sqrt(d*(d-1)) * la.norm(X) * eps

    ## Compute first core
    Xk = k_mode_unfold(X, 0)
    U, S, Vt = delta_svd(Xk, delta[0])
    
    # Split ranks
    n_splits = sum(rm[0,:] < 0)
    if n_splits == 0:
        raise ValueError('Every mode (except last) must have ranks for truncation.')
    rs = split_rank(len(S), n_splits)

    # Reshape
    rs_idx = 0
    new_shape = new_rm[0, :]
    for idx in range(len(new_shape)):
        if new_shape[idx] < 0:
            new_shape[idx] = rs[rs_idx]
            rs_idx += 1
    G[0] = U.reshape(*new_shape)
    
    # update rank adjacency matrix
    new_rm[0,:] = new_shape
    new_rm[:,0] = new_shape

    # Permute axis of remaining tensor
    Xk = (np.diag(S) @ Vt).reshape(new_shape[1:].tolist() + list(dim[1:]))
    permute_idx = []
    for i in range(d - 1):
        permute_idx.append(i)
        permute_idx.append(i + d - 1)
    Xk = np.transpose(Xk, permute_idx)
    
    # Compute cores between
    for k in range(1, d - 1):
        # Reshape
        row_entries = new_rm[k, :k + 1]
        row = int(np.prod(row_entries))
        col_entries = np.concatenate(
            (new_rm[k + 1:, :k].flatten(), np.array(dim[k + 1:]))
        )
        col = int(np.prod(col_entries))
        Xk = Xk.reshape(row, col)

        # Compression and rank split
        U, S, Vt = delta_svd(Xk, delta[k])
        n_splits = sum(rm[k,k+1:] < 0)
        if n_splits == 0:
            raise ValueError('Every mode (except last) must have ranks for truncation.')
        rs = split_rank(len(S), n_splits)

        # Reshape
        rs_idx = 0
        new_shape = new_rm[k, :]
        for idx in range(len(new_shape)):
            if new_shape[idx] < 0:
                new_shape[idx] = rs[rs_idx]
                rs_idx += 1
        G[k] = U.reshape(*new_shape)
        new_rm[k,:] = new_shape
        new_rm[:,k] = new_shape

        # Reshape and permute right core
        new_shape = new_rm[k, k + 1:].tolist()
        for j in range(k + 1, d):
            new_shape += [int(np.prod(new_rm[j, :k]))]
            new_shape += [dim[j]]

        Xk = np.diag(S) @ Vt
        Xk = Xk.reshape(*new_shape)

        permute_idx = []
        n = d - k - 1
        for i in range(n):
            permute_idx.extend([n + 2 * i, i, n + 2 * i + 1])

        Xk = np.transpose(Xk, permute_idx)

    G[-1] = Xk.reshape(new_rm[-1, :])
    return G


def fctn_svd(X, eps, verbose=True):
    def log(*args):
        if verbose:
            print(*args)

    def check(cond, msg):
        if verbose:
            print(f"    [{'ok' if cond else 'FAIL'}] {msg}")

    def svd_report(A, U, S, Vt, tol):
        r = len(S)
        log(f"[compress] A {A.shape} -> U {U.shape}, S ({r},), Vt {Vt.shape}")
        log(f"           sigma_1 = {S[0]:.3e}, sigma_r = {S[-1]:.3e}, "
            f"rank {r} / max {min(A.shape)}")
        # truncation error: explicit if small, else from energy (less precise near eps ~ 1e-8)
        if A.size <= 1e7:
            err = la.norm(A - (U * S) @ Vt)
            how = "explicit"
        else:
            err = np.sqrt(max(la.norm(A)**2 - np.sum(S**2), 0.0))
            how = "energy"
        log(f"           ||A - U S Vt||_F = {err:.3e} ({how}), delta = {tol:.3e}")
        check(err <= tol * (1 + 1e-8) or how == "energy", "truncation error <= delta")
        check(np.allclose(U.T @ U, np.eye(r), atol=1e-10), "U has orthonormal columns")

    def rank_report(rs, r, n_edges):
        log(f"[split]    rank {r} -> {rs}")
        check(len(rs) == n_edges, f"len(rs) == {n_edges}")
        check(int(np.prod(rs)) == r, f"prod(rs) == {r}")
        check(all(type(x) is int for x in rs), "rs entries are Python ints")

    def rm_report(k):
        log(f"[rm] after core {k}:\n{rm}")
        check(np.array_equal(rm, rm.T), "rm symmetric")
        check(np.array_equal(np.diag(rm), np.array(dim)), "diag(rm) == dim")

    dim = X.shape
    d = len(dim)
    G = [None] * d

    # Track ranks
    rm = np.ones((d, d), dtype=int)
    np.fill_diagonal(rm, dim)

    ## Compute deltas
    ks = np.arange(d-1) + 1
    delta = np.sqrt(2*(d-ks))/np.sqrt(d*(d-1)) * la.norm(X) * eps

    log(f"=== fctn_svd: d = {d}, dim = {dim}, eps = {eps:.1e}, ||X||_F = {la.norm(X):.6e}")
    log(f"delta = {delta}")
    check(np.isclose(np.sum(delta**2), (eps * la.norm(X))**2),
          "sum delta_k^2 == (eps ||X||_F)^2")

    ## Compute first core
    log("\n--- k = 0 ---")
    Xk = k_mode_unfold(X, 0)
    source = "unfold(X, 0)"
    log(f"[reshape] {source} -> {Xk.shape}")
    check(Xk.shape == (dim[0], X.size // dim[0]), "first unfolding is n_0 x prod(rest)")

    U, S, Vt = delta_svd(Xk, delta[0])
    svd_report(Xk, U, S, Vt, delta[0])

    ## Split ranks
    rs = split_rank(len(S), d-1)
    rank_report(rs, len(S), d - 1)

    ## Reshape
    new_shape = [dim[0]] + rs
    check(U.size == int(np.prod(new_shape)), f"U.size {U.size} == prod{new_shape}")
    G[0] = U.reshape(*new_shape)
    log(f"[core] G[0].shape = {G[0].shape}")

    # update rank adjacency matrix
    rm[0,:] = new_shape
    rm[:,0] = new_shape
    rm_report(0)

    # Remainder after core 0, as in gtn_svd_ada:
    # S Vt -> (r_{0,1},...,r_{0,d-1}, n_1,...,n_{d-1}), then interleave to
    # (r_{0,1}, n_1, r_{0,2}, n_2, ...).
    Xk = (np.diag(S) @ Vt).reshape(rs + list(dim[1:]))
    permute_idx = []
    for i in range(d - 1):
        permute_idx.append(i)
        permute_idx.append(i + d - 1)
    Xk = np.transpose(Xk, permute_idx)
    log(f"[remainder] S Vt -> {Xk.shape}   (r_0_j, n_j) per j >= 1")
    source = "permuted S Vt from k = 0"

    # Compute cores between
    for k in range(1, d - 1):
        log(f"\n--- k = {k} ---")

        # Reshape
        row = 1
        for core in G[:k]:
            row *= core.shape[k]
        row *= dim[k]
        col_entries = np.concatenate(
            (rm[k + 1:, :k].flatten(), np.array(dim[k + 1:]))
        )
        col = int(np.prod(col_entries))
        log(f"[reshape] source: {source}, shape {Xk.shape}, size {Xk.size}")
        log(f"          row = {row} (prod rm[{k}, :{k+1}] = {int(np.prod(rm[k, :k+1]))}), "
            f"col = {col} from {col_entries.tolist()}")
        check(row == int(np.prod(rm[k, :k+1])), "row == r_{0,k} ... r_{k-1,k} n_k")
        check(Xk.size == row * col, f"Xk.size {Xk.size} == row*col {row * col}")
        Xk = Xk.reshape(row, col)

        # Compression and rank split
        U, S, Vt = delta_svd(Xk, delta[k])
        svd_report(Xk, U, S, Vt, delta[k])
        rs = [int(r) for r in split_rank(len(S), d - k - 1)]
        rank_report(rs, len(S), d - k - 1)

        # Reshape
        new_shape = rm[k, :k+1].tolist() + rs
        check(U.size == int(np.prod(new_shape)), f"U.size {U.size} == prod{new_shape}")
        G[k] = U.reshape(*new_shape)
        log(f"[core] G[{k}].shape = {G[k].shape}")
        rm[k,:] = new_shape
        rm[:,k] = new_shape
        rm_report(k)

        # Reshape and permute right core
        new_shape = rm[k, k + 1:]
        for j in range(k + 1, d):
            new_shape = np.append(new_shape, [int(np.prod(rm[j, :k]))])
            new_shape = np.append(new_shape, [dim[j]])

        Xk = np.diag(S) @ Vt
        log(f"[remainder] S Vt {Xk.shape} -> {new_shape.tolist()}")
        check(Xk.size == int(np.prod(new_shape)), "S Vt size matches remainder shape")
        Xk = Xk.reshape(*new_shape)

        permute_idx = []
        n = d - k - 1
        for i in range(n):
            permute_idx.extend([n + 2 * i, i, n + 2 * i + 1])

        check(sorted(permute_idx) == list(range(3 * n)), f"permute_idx is a permutation: {permute_idx}")
        Xk = np.transpose(Xk, permute_idx)
        expected = []
        for j in range(k + 1, d):
            expected += [int(np.prod(rm[j, :k])), int(rm[k, j]), dim[j]]
        log(f"[permute] -> {Xk.shape}   (P_j, r_k_j, n_j) per j > {k}")
        check(list(Xk.shape) == expected, f"permuted shape == {expected}")
        source = f"permuted S Vt from k = {k}"

    log(f"\n--- last core ---")
    log(f"[reshape] source: {source}, shape {Xk.shape} -> {rm[-1, :].tolist()}")
    check(Xk.size == int(np.prod(rm[-1, :])), "remainder size == prod rm[-1, :]")
    G[-1] = Xk.reshape(rm[-1, :])

    dof = sum(core.size for core in G)
    log(f"\n=== done: shapes {[core.shape for core in G]}")
    log(f"    DoF = {dof:,} ({dof / X.size:.2%} of full)")
    return G


def _trunc_pad_svd(M, r):
    """Truncate SVD to rank r; ZERO-PAD up to r if fewer singular values exist.
    Lets gtn_svd realize edges whose TARGET rank (from rm) exceeds the natural rank."""
    U, S, Vt = truncated_svd(M, r)
    k = U.shape[1]
    if k < r:
        U = np.pad(U, ((0, 0), (0, r - k)))
        S = np.pad(S, (0, r - k))
        Vt = np.pad(Vt, ((0, r - k), (0, 0)))
    return U, S, Vt


# GTN-SVD for fixed rank
def gtn_svd(X, rm):

    dim = np.diag(rm)
    N = len(dim)
    G = [None] * N

    # Compute first core
    Xk = k_mode_unfold(X, 0)
    rk = int(np.prod(rm[0, 1:]))
    U, S, Vt = _trunc_pad_svd(Xk, rk)
    G[0] = U.reshape(*rm[0, :])

    # Permute axis of remaining tensor
    Xk = (np.diag(S) @ Vt).reshape(rm[0, 1:].tolist() + list(dim[1:]))
    permute_idx = []
    for i in range(N-1):
        permute_idx.append(i)
        permute_idx.append(i + N - 1)
    Xk = np.transpose(Xk, permute_idx)

    # Compute cores between
    for k in range(1, N-1):
        # Reshape
        row_entries = rm[k, :k+1]
        row = int(np.prod(row_entries))

        col_entries = np.concatenate(
            (rm[k+1:, :k].flatten(), np.array(dim[k+1:]))
        )
        col = int(np.prod(col_entries))

        Xk = Xk.reshape(row, col)

        # Compression and core creation
        rk = int(np.prod(rm[k, k+1:]))
        U, S, Vt = _trunc_pad_svd(Xk, rk)
        G[k] = U.reshape(*rm[k, :])

        # Reshape and permute
        new_shape = rm[k, k+1:].tolist()
        for j in range(k+1, N):
            new_shape += [int(np.prod(rm[j, :k]))]
            new_shape += [dim[j]]

        Xk = np.diag(S) @ Vt
        Xk = Xk.reshape(*new_shape)

        permute_idx = []
        n = N - k - 1
        for i in range(n):
            permute_idx.extend([n + 2*i, i, n + 2*i + 1])

        Xk = np.transpose(Xk, permute_idx)

    # Compute final core
    G[-1] = Xk.reshape(*rm[-1, :])
    return G

# Traceable ordering
def traceable_path(rm):
    # Find a traceable path through the GTN graph encoded by rm
    d = rm.shape[0]
    adj = [[j for j in range(d) if j != i and rm[i, j] != 1] for i in range(d)]

    def extend(path, visited):
        if len(path) == d:
            return list(path)
        nbrs = [j for j in adj[path[-1]] if j not in visited]
        nbrs.sort(key=lambda j: sum(1 for k in adj[j] if k not in visited))
        for j in nbrs:
            visited.add(j); path.append(j)
            res = extend(path, visited)
            if res is not None:
                return res
            path.pop(); visited.remove(j)
        return None

    for s in sorted(range(d), key=lambda i: len(adj[i])):
        res = extend([s], {s})
        if res is not None:
            return res, list(zip(res[:-1], res[1:]))
    return None, None


def reorder_gtn(tg, new_core_order):
    # Reorder cores of a GTN under permutation
    p = list(new_core_order)
    return [tg[p[k]].transpose(p) for k in range(len(p))]


def gtn_add(tg1, tg2, rm):
    # GTN addition for traceable-ordered GTNs
    d = len(tg1)
    assert len(tg2) == d, "GTN must have the same number of cores"
    assert rm.shape == (d, d), f"rm shape {rm.shape} != ({d},{d})"
    out = []
    for i in range(d):
        c1, c2 = tg1[i], tg2[i]
        path_ax = [j for j in range(d)
                    if j != i and rm[i, j] != 1 and abs(j - i) == 1]
        skip_ax  = [j for j in range(d)
                    if j != i and rm[i, j] != 1 and abs(j - i) > 1]

        new_shape = list(c1.shape)
        for ax in path_ax:
            new_shape[ax] = c1.shape[ax] + c2.shape[ax]
        for ax in skip_ax:
            new_shape[ax] = max(c1.shape[ax], c2.shape[ax])
        for ax in range(d):
            if ax not in path_ax and ax not in skip_ax:
                assert c1.shape[ax] == c2.shape[ax], (
                    f"core {i} axis {ax} non-edge size mismatch: "
                    f"{c1.shape[ax]} vs {c2.shape[ax]}"
                )

        new_core = np.zeros(new_shape, dtype=np.result_type(c1, c2))

        s1 = [slice(None)] * d
        s2 = [slice(None)] * d
        for ax in path_ax:
            s1[ax] = slice(0, c1.shape[ax])
            s2[ax] = slice(c1.shape[ax], c1.shape[ax] + c2.shape[ax])
        for ax in skip_ax:
            s1[ax] = slice(0, c1.shape[ax])
            s2[ax] = slice(0, c2.shape[ax])

        new_core[tuple(s1)] = c1
        new_core[tuple(s2)] = c2
        out.append(new_core)
    return out


def gtn_round(tg, rm, eps, *, verbose: bool = False):
    #GTN-Round: recompress the path edges of a traceable-ordered GTN 
    # to relative tolerance eps (QR sweep, then truncated-SVD sweep)
    d = len(tg)
    G = [c.copy() for c in tg]

    skip_edges = [(a, b) for a in range(d) for b in range(a + 2, d)
                  if rm[a, b] != 1]

    norm = float(gtn_fro_norm(G))
    if norm == 0.0:
        return G

    n_trunc = (d - 1) + len(skip_edges)
    delta = eps * norm / np.sqrt(n_trunc)

    if verbose:
        print(f"\n{'=' * 78}")
        print(f"  gtn_round  trace   d={d}, eps={eps:.0e}")
        print(f"  ||T|| = {norm:.4e}   n_trunc = {n_trunc}   delta = {delta:.4e}")
        print(f"  initial core shapes:")
        for i, c in enumerate(G):
            print(f"    core[{i}]: {tuple(c.shape)}")

    # right-to-left QR sweep along the path
    if verbose:
        print(f"\n{'-' * 78}")
        print(f"  STEP 1: right-to-left QR sweep   (k = {d-1} down to 1)")
        print(f"  orthogonalises core[k] w.r.t. its path-left axis (axis k-1)")
        print(f"  introduces NO error")
        print(f"{'-' * 78}")
    for k in range(d - 1, 0, -1):
        ax = k - 1
        c = G[k]
        perm = [ax] + [i for i in range(c.ndim) if i != ax]
        Cp = np.transpose(c, perm)
        pre = Cp.shape
        A = Cp.reshape(pre[0], -1)
        Q, R = qr(A.T)
        r_new = Q.shape[1]
        Cp_new = Q.T.reshape((r_new,) + pre[1:])
        inv = [0] * c.ndim
        for i, p in enumerate(perm):
            inv[p] = i
        G[k] = np.transpose(Cp_new, inv)
        before_left = G[k - 1].shape
        G[k - 1] = mode_product(G[k - 1], R, mode=k)
        if verbose:
            print(f"\n[QR k={k}]  working on core[{k}], path-left axis = {ax}")
            print(f"    before                : {tuple(c.shape)}")
            print(f"    permute axis {ax}→front : {pre}")
            print(f"    reshape to matrix     : ({pre[0]}, {A.shape[1]})")
            print(f"    qr(matrix.T)          : Q={Q.shape}, R={R.shape}")
            print(f"    new path-left rank   : {r_new}  (was {pre[0]})")
            print(f"    reshape Q.T back      : {(r_new,) + pre[1:]}")
            print(f"    unpermute             : {tuple(G[k].shape)}")
            print(f"    push R into core[{k-1}] via mode_product on axis {k}")
            print(f"      core[{k-1}] before  : {before_left}")
            print(f"      core[{k-1}] after   : {tuple(G[k-1].shape)}")

    if verbose:
        print(f"\n  shapes after QR sweep:")
        for i, c in enumerate(G):
            print(f"    core[{i}]: {tuple(c.shape)}")

    # left-to-right delta-SVD sweep along the path
    if verbose:
        print(f"\n{'-' * 78}")
        print(f"  STEP 2: left-to-right delta-SVD sweep   (k = 0 to {d-2})")
        print(f"  compresses the path-right axis (axis k+1) of core[k]")
        print(f"  truncates each SVD at delta = {delta:.4e}")
        print(f"{'-' * 78}")
    for k in range(d - 1):
        ax = k + 1
        c = G[k]
        perm = [i for i in range(c.ndim) if i != ax] + [ax]
        Cp = np.transpose(c, perm)
        pre = Cp.shape
        A = Cp.reshape(-1, pre[-1])
        U, s, Vt = delta_svd(A, delta)
        r_new = len(s)
        Cp_new = U.reshape(pre[:-1] + (r_new,))
        inv = [0] * c.ndim
        for i, p in enumerate(perm):
            inv[p] = i
        G[k] = np.transpose(Cp_new, inv)
        push = (np.diag(s) @ Vt) if r_new > 0 else np.zeros((0, pre[-1]))
        before_right = G[k + 1].shape
        G[k + 1] = mode_product(G[k + 1], push, mode=k)
        if verbose:
            print(f"\n[SVD k={k}]  working on core[{k}], path-right axis = {ax}")
            print(f"    before                : {tuple(c.shape)}")
            print(f"    permute axis {ax}→back  : {pre}")
            print(f"    reshape to matrix     : ({A.shape[0]}, {pre[-1]})")
            print(f"    delta_svd(matrix, δ)  : U={U.shape}, s=({len(s)},), Vt={Vt.shape}")
            print(f"    truncated rank        : {r_new}  (was {pre[-1]})")
            print(f"    reshape U back        : {pre[:-1] + (r_new,)}")
            print(f"    unpermute             : {tuple(G[k].shape)}")
            print(f"    push (diag(s)@Vt) into core[{k+1}] on axis {k}")
            print(f"      core[{k+1}] before  : {before_right}")
            print(f"      core[{k+1}] after   : {tuple(G[k+1].shape)}")

    if verbose:
        print(f"\n  final core shapes (after both sweeps):")
        for i, c in enumerate(G):
            print(f"    core[{i}]: {tuple(c.shape)}")
        print(f"{'=' * 78}\n")

    return G


## Frobenius norm
def gtn_fro_norm(tg):
    # Frobenius norm of a GTN tensor
    d = len(tg)
    nid = 0
    phys = {}
    for k in range(d):
        phys[k] = nid; nid += 1
    bra_edge, ket_edge = {}, {}
    for a in range(d):
        for b in range(a + 1, d):
            bra_edge[(a, b)] = nid; nid += 1
            ket_edge[(a, b)] = nid; nid += 1

    def _idx(k, edge_map):
        out = []
        for ax in range(d):
            if ax == k:
                out.append(phys[k])                      # shared bra<->ket
            else:
                out.append(edge_map[(min(k, ax), max(k, ax))])
        return out

    args = []
    for k in range(d):                                   # bra layer
        args += [tg[k], _idx(k, bra_edge)]
    for k in range(d):                                   # ket layer (conj)
        args += [np.conj(tg[k]), _idx(k, ket_edge)]
    args.append([])                                      # scalar output

    path, _ = np.einsum_path(*args, optimize=("greedy", 2 ** 62))
    val = np.einsum(*args, optimize=path)
    return float(np.sqrt(np.abs(np.asarray(val))))


def gtn_ranks(cores, rm):
    # rank dict for a traceable-ordered GTN, keyed by (i, j)
    d = len(cores)
    return {(i, j): int(cores[i].shape[j])
            for i in range(d) for j in range(i + 1, d) if rm[i, j] != 1}


## Metrics

def rel_l2(u, v):
    # Relative L2 error ||u - v|| / ||v|| on flattened arrays
    denom = la.norm(v.ravel())
    return la.norm((u - v).ravel()) / denom if denom > 0 else 0.0


def compute_df(cores):
    # Total degrees of freedom in a list of cores
    return int(sum(c.size for c in cores))

