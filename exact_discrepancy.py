"""Exact integer computation of E_M(s) = R_M(2s) - 2s*D(s,M) for M = 3*5*...*z,
by inclusion-exclusion (no floating point):
  R_M(2s) = sum_{d|M} mu(d) * #{1<=a<=2s-1 : a(2s-a) == 0 mod d}
and M*E_M(s) = M*R_M(2s) - 2s*|A(s,M)| is an exact integer.
Usage: python3 exact_discrepancy.py ZMAX [half]
'half' restricts to 1<=s<M/2 (sufficient by Theorem 3.3); otherwise all 0<=s<M,
and the odd symmetry is checked independently. Also cross-checks against brute force for small M."""
import sys, itertools, hashlib
import numpy as np
from math import prod, gcd
P = [3, 5, 7, 11, 13, 17, 19, 23]

def exact_ME(ps, s):
    M = prod(ps); s = s.astype(np.int64); X = 2*s - 1
    R = np.zeros_like(s)
    for j in range(len(ps)+1):
        for sub in itertools.combinations(ps, j):
            d = prod(sub); mu = (-1)**j
            e = {r: (d//r) * pow(d//r, -1, r) % d for r in sub}   # CRT idempotents
            for choice in itertools.product((0, 1), repeat=j):     # per prime: root 0 or root 2s
                c = np.zeros_like(s); valid = np.ones(len(s), bool)
                for r, ch in zip(sub, choice):
                    if ch:
                        valid &= (2*s) % r != 0      # root 2s coincides with 0 when r | s
                        c = (c + (2*s % d) * e[r]) % d
                cnt = np.floor_divide(X - c, d) - np.floor_divide(-c, d)
                cnt[X < 1] = 0
                R += mu * np.where(valid, cnt, 0)
    A = np.ones_like(s)
    for r in ps: A *= np.where(s % r == 0, r-1, r-2)
    return M*R - 2*s*A, R, A

def brute(ps, s):
    M = prod(ps); return sum(1 for a in range(1, 2*s) if gcd(a*(2*s-a), M) == 1)

zmax = int(sys.argv[1]); half = len(sys.argv) > 2
print("brute-force cross-check:", all(exact_ME([3,5,7,11], np.array([s]))[1][0] == brute([3,5,7,11], s) for s in range(0, 1155, 7)))
for j in range(1, len(P)+1):
    ps = P[:j]
    if ps[-1] > zmax: break
    M = prod(ps)
    s = np.arange(1, (M+1)//2) if (half and M > 10**6) else np.arange(M)
    ME = np.concatenate([exact_ME(ps, s[i:i+2_000_000])[0] for i in range(0, len(s), 2_000_000)])
    i = int(np.abs(ME).argmax()); mx = abs(int(ME[i]))
    odd = "n/a (half range)" if len(s) < M else bool(np.all(ME[1:] == -ME[1:][::-1]) and ME[0] == 0)
    h = hashlib.sha256(ME.tobytes()).hexdigest()[:16]
    print(f"z={ps[-1]:2d} M={M:9d} max|E| = {mx}/{M} = {mx/M:.6f} at s={int(s[i])}  rms={np.sqrt((ME.astype(float)**2).mean())/M:.4f}  odd-symmetry check: {odd}  sha256[:16]={h}")
