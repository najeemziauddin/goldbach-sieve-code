"""Q(n,M;L) = V/(L D) for all 1<=L<M, for selected n, at z = 19 and z = 23 (double precision, not certified).
V(L) = sum_{|h|<L}(L-|h|)(C(h)/M - D^2) computed as V(L) = sum_{m<L} (g(0) + 2 G(m)), G(m)=sum_{1<=h<=m} g(h),
with g = C/M - D^2 centred to limit cancellation."""
import numpy as np, sys, random, time
from math import prod, gcd
def C_of(n, ps, h):
    C = np.ones(len(h), dtype=np.float64)
    for r in ps:
        b = (h % r == 0)
        if n % r == 0: C *= np.where(b, r-1, r-2)
        else: C *= np.where(b, r-2, r-4 + ((2*n-h) % r == 0) + ((2*n+h) % r == 0))
    return C
for z, ns in ((19, None), (23, [1, 2, 4, 8, 16])):
    ps = [p for p in (3,5,7,11,13,17,19,23) if p <= z]; M = prod(ps)
    if ns is None:
        random.seed(2); ns = [1, 2, 4] + random.sample(range(M), 12)
    t0 = time.time(); best = (0, None, None); bestL2 = (0, None, None)
    for n in ns:
        h = np.arange(M, dtype=np.int64); C = C_of(n, ps, h); del h
        A = C[0]; D = A/M; g = C/M - D*D; del C
        G = np.cumsum(g[1:]); inc = g[0] + 2*np.concatenate([[0.0], G[:-1]]); del G
        V = np.cumsum(inc)[:M-1]; del inc          # V[L-1] = V(L), L=1..M-1
        L = np.arange(1, M, dtype=np.float64); Q = V/(L*D); del V, L
        i = int(Q.argmax()); j = int(Q[1:].argmax()) + 1
        if Q[i] > best[0]: best = (Q[i], n, i+1)
        if Q[j] > bestL2[0]: bestL2 = (Q[j], n, j+1)
        print(f"  z={z} n={n} gcd={gcd(n,M)}: max Q={Q[i]:.6f} at L={i+1} (1-D={1-D:.6f}); max_(L>=2) Q={Q[j]:.6f} at L={j+1}", flush=True)
        del Q
    print(f"z={z} M={M}: over {len(ns)} n: max Q = {best[0]:.6f} (n={best[1]}, L={best[2]}); max over L>=2 = {bestL2[0]:.6f} (n={bestL2[1]}, L={bestL2[2]}); {time.time()-t0:.0f}s")
