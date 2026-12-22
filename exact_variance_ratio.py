"""Exact test of Conjecture 5.2: Q(n,M;L) = V(n,M;L)/(L D(n,M)) for M = 3*5*...*z.
C_n(h) comes from the exact product formula (Theorem 4.1, itself checked against brute force below).
M^2 V = M*S(L) - L^2|A|^2 with S(L) = sum_{|h|<L}(L-|h|)C_n(h), all in exact integers (int64 for z<=13).
z<=13: every n mod M and every 1<=L<M (exhaustive, exact).
z=17: a sample of n (all gcd classes + random), float64 screening, maximiser re-checked with Python integers."""
import numpy as np, itertools, random, sys
from math import prod, gcd
from fractions import Fraction as F
P = [3, 5, 7, 11, 13, 17]

def C_of(n, ps, h):
    C = np.ones_like(h)
    for r in ps:
        a = n % r == 0; b = h % r == 0
        gen = r - 4 + ((2*n - h) % r == 0) + ((2*n + h) % r == 0)
        C *= np.where(a & b, r-1, np.where(a ^ b, r-2, np.where(a, 0, gen))) if a else np.where(b, r-2, gen)
    return C

# brute-force check of the formula
ps = [3, 5, 7]; M = 105; h = np.arange(M)
ok = all(np.array_equal(C_of(n, ps, h), [sum(1 for k in range(M) if all(gcd(x % M, M) == 1 for x in (n-k, n+k, n-k-hh, n+k+hh))) for hh in range(M)]) for n in range(0, M, 4))
print("C_n(h) formula vs brute force:", ok)

def S_all(C, M):   # S(L) for L=1..M-1, exact integers
    L = np.arange(1, M, dtype=object if M > 20000 else np.int64)
    Cx = C.astype(L.dtype)
    c1 = np.concatenate([[0], np.cumsum(Cx[1:])]).astype(L.dtype)
    hc = np.concatenate([[0], np.cumsum(np.arange(1, M, dtype=L.dtype) * Cx[1:])]).astype(L.dtype)
    return L, L*Cx[0] + 2*(L*c1[L-1] - hc[L-1])

L2max = []
for j in range(1, 6):
    ps = P[:j]; M = prod(ps); h = np.arange(M, dtype=np.int64)
    best = (F(0), None, None); best2 = (F(0), None, None); atL1 = True; over1 = 0
    for n in range(M):
        C = C_of(n, ps, h); A = int(C[0])
        L, S = S_all(C, M)
        num = M*S - L*L*A*A; den = M*L*A          # Q = num/den exactly
        i = int(np.argmax(num.astype(float)/den.astype(float)))
        q = F(int(num[i]), int(den[i]))
        over1 += int(np.sum(num > den))
        if q > best[0]: best = (q, n, int(L[i]))
        if M > 3:                                   # maximum over L >= 2 (L = 1 gives Q = 1 - D automatically)
            i2 = 1 + int(np.argmax(num[1:].astype(float)/den[1:].astype(float)))
            q2 = F(int(num[i2]), int(den[i2]))
            if q2 > best2[0]: best2 = (q2, n, int(L[i2]))
    q, n, Lm = best
    print(f"z={ps[-1]:2d} M={M:6d} exhaustive: max Q = {q} = {float(q):.6f} at n={n} (gcd(n,M)={gcd(n,M)}), L={Lm}; #(n,L) with Q>1: {over1}")
    if best2[1] is not None: L2max.append((ps[-1], best2))

print("-- restricted to L >= 2 (exhaustive, exact) --")
for z, (q2, n2, L2) in L2max:
    print(f"z={z:2d}: max_(n, L>=2) Q = {float(q2):.6f} at n={n2} (gcd={gcd(n2, prod(P[:P.index(z)+1]))}), L={L2}")

# z = 17 sample
ps = P; M = prod(ps); h = np.arange(M, dtype=np.int64); random.seed(0)
ns = sorted(set([d for d in range(1, M) if M % d == 0] + [0] + random.sample(range(M), 120)))
best = (0.0, None, None)
for n in ns:
    C = C_of(n, ps, h).astype(np.float64); A = C[0]
    L = np.arange(1, M, dtype=np.float64)
    c1 = np.concatenate([[0], np.cumsum(C[1:])]); hc = np.concatenate([[0], np.cumsum(np.arange(1, M)*C[1:])])
    S = L*C[0] + 2*(L*c1[:-1][:M-1] - hc[:-1][:M-1])
    Q = (M*S - L*L*A*A)/(M*L*A); i = int(Q.argmax())
    if Q[i] > best[0]: best = (Q[i], n, i+1)
q, n, Lm = best
C = [int(x) for x in C_of(n, ps, h)]; A = C[0]
S = Lm*C[0] + 2*sum((Lm-k)*C[k] for k in range(1, Lm))
print(f"z=17 M={M} sample of {len(ns)} n: max Q = {float(F(M*S - Lm*Lm*A*A, M*Lm*A)):.6f} (exact re-check) at n={n} (gcd={gcd(n,M)}), L={Lm}")
