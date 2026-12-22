"""Numerical checks for the candidate theorems in new_theorems.tex.
Run: python3 verify_theorems.py   (needs numpy; ~1-2 min)"""
import numpy as np, itertools, random, cmath
from math import gcd, prod
from fractions import Fraction as F

def adm(n, M): return [k for k in range(M) if gcd((n-k) % M, M) == 1 and gcd((n+k) % M, M) == 1]
def R(two_n, M): return sum(1 for a in range(1, two_n) if gcd(a, M) == 1 and gcd(two_n-a, M) == 1)
def D(n, ps): return prod(F(r-(1 if n % r == 0 else 2), r) for r in ps)

print("== Theorems 1-3 (exact, rational arithmetic) ==")
for ps in [[3], [3, 5], [3, 5, 7], [5, 7], [3, 11, 13], [3, 5, 7, 11]]:
    M = prod(ps)
    dil = all(sorted(u*k % M for k in adm(n, M)) == adm(u*n % M, M)
              for n in range(M) for u in range(1, M) if gcd(u, M) == 1) if M < 600 else "skipped"
    red = all(R(2*n, M) == 2*(n//M)*len(adm(n % M, M)) + R(2*(n % M), M) for n in range(1, 3*M+7))
    E = lambda n: R(2*n, M) - 2*n*D(n, ps)
    per = all(E(n) == E(n % M) for n in range(1, 2*M+5))
    odd = all(E(s) == -E(M-s) for s in range(1, M))
    print(ps, "Thm1 dilation:", dil, "| Thm2 reduction:", red, "| Thm3 periodic:", per, "odd:", odd, "E(0)=0:", E(M) == 0)

print("== Theorem 4 (pair correlation) and variance identity ==")
for ps in [[3, 5, 7], [3, 5, 7, 11]]:
    M = prod(ps); bad = 0; badV = 0
    for n in range(0, M, max(1, M//25)):
        f = np.array([1 if gcd((n-k) % M, M) == 1 and gcd((n+k) % M, M) == 1 else 0 for k in range(M)])
        C = [int((f*np.roll(f, -h)).sum()) for h in range(M)]
        for h in range(M):
            p = 1
            for r in ps:
                a, b = n % r == 0, h % r == 0
                p *= r-1 if a and b else (r-2 if a != b else r-4+((2*n-h) % r == 0)+((2*n+h) % r == 0))
            bad += C[h] != p
        Dn = f.mean(); cs = np.concatenate([[0], np.cumsum(np.concatenate([f, f]))])
        for L in (1, 7, 30, M//2):
            N = cs[np.arange(M)+L]-cs[np.arange(M)]
            V = ((N-L*Dn)**2).mean()
            Vf = sum((L-abs(h))*C[h % M] for h in range(-L+1, L))/M - L*L*Dn*Dn
            fh = np.fft.fft(f); xi = np.arange(1, M)
            ker = np.abs(np.array([sum(cmath.exp(2j*cmath.pi*l*x/M) for l in range(1, L+1)) for x in xi]))**2
            Vs = (np.abs(fh[1:])**2*ker).sum()/M**2
            badV += abs(V-Vf) > 1e-9 or abs(V-Vs) > 1e-6
    print(ps, "C(h) mismatches:", bad, "| variance identity mismatches:", badV)

print("== Theorem 5 (moments over n of |A(n,M)|) ==")
for ps in [[3, 5, 7], [3, 5, 7, 11], [5, 13]]:
    M = prod(ps); s = [len(adm(n, M)) for n in range(M)]; m1 = F(sum(s), M)
    ok2 = F(sum(x*x for x in s), M)/m1**2 == prod(1+F(1, (r-1)**3) for r in ps)
    okh = all(F(sum(s[n]*s[(n+h) % M] for n in range(M)), M)/m1**2 ==
              prod((1+F(1, (r-1)**3)) if h % r == 0 else (1-F(1, (r-1)**4)) for r in ps) for h in range(1, M))
    print(ps, "second moment:", ok2, "| shifted correlation:", okh)

def E_fft(ps):
    M = prod(ps); u = np.ones(2*M+1); u[0] = 0
    for r in ps: u[::r] = 0
    L = 1 << int(np.ceil(np.log2(4*M+2)))
    fu = np.fft.rfft(u, L); c = np.rint(np.fft.irfft(fu*fu, L))
    s = np.arange(M); Dn = np.ones(M)
    for r in ps: Dn *= np.where(s % r == 0, (r-1)/r, (r-2)/r)
    return c[2*s]-2*s*Dn

print("== Conjecture A data: max_n |E_M(n)| for primorial-type M = 3*5*...*z ==")
P = [3, 5, 7, 11, 13, 17, 19]
for j in range(1, 8):
    E = E_fft(P[:j]); m = np.abs(E).max()
    print("z=%2d j=%d M=%8d max|E|=%7.3f rms=%6.3f 2^(j-1)=%3d Thm-bound 3^j=%d" % (P[j-1], j, prod(P[:j]), m, np.sqrt((E**2).mean()), 2**(j-1), 3**j))
print("counterexample for non-consecutive primes [11,31,37,97]: max|E| =", round(np.abs(E_fft([11, 31, 37, 97])).max(), 3), "> 2^3")

print("== Conjecture B data: max over n, 1<=L<M of V(n,M;L)/(L*D(n,M)) ==")
for ps in ([3, 5, 7], [3, 5, 7, 11], [3, 5, 7, 11, 13]):
    M = prod(ps); worst = 0
    for n in (range(M) if M < 2000 else range(0, M, 97)):
        k = np.arange(M); u = np.ones(M)
        for r in ps: u[((n-k) % r == 0) | ((n+k) % r == 0)] = 0
        Dn = u.mean(); C = np.rint(np.fft.ifft(np.abs(np.fft.fft(u))**2).real)/M
        Ls = np.arange(1, M); c1 = np.concatenate([[0], np.cumsum(C[1:])]); hc = np.concatenate([[0], np.cumsum(np.arange(1, M)*C[1:])])
        V = Ls*C[0]+2*(Ls*c1[Ls-1]-hc[Ls-1]) - Ls**2*Dn**2
        worst = max(worst, (V/(Ls*Dn)).max())
    print(ps, round(worst, 4))
