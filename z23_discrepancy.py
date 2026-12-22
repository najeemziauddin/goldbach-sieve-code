"""z = 23 (M = 111546435): max over 1 <= s < M/2 of |E_M(s)| (sufficient by Theorem 3.3).
R_M(2s) = sum_{a=1}^{2s-1} u(a)u(2s-a) is obtained by a length-2^28 float64 FFT convolution and rounded.
Checks (numerical evidence, not a rigorous certificate): (i) the observed max distance of the FFT output to the nearest integer is reported
(must be << 1/2); (ii) a standard a-priori bound for FFT convolution error,
|err| <= c * eps * log2(N) * ||u||_2^2 with c = 10 (generous), is reported; (iii) the argmax and
2000 random s are re-checked exactly by integer inclusion-exclusion (exact_discrepancy.exact_ME)."""
import numpy as np, time, random, hashlib, importlib.util, sys
from math import prod, log2
ps = [3,5,7,11,13,17,19,23]; M = prod(ps); t0 = time.time()
u = np.ones(M, dtype=np.float64); u[0] = 0
for r in ps: u[::r] = 0
norm2 = float(u.sum())
N = 1 << 28
fu = np.fft.rfft(u, N); del u
fu *= fu
c = np.fft.irfft(fu, N); del fu
c = c[:M]                                   # c[m] = sum_{a+b=m, 0<=a,b<M} u(a)u(b); for m=2s<M this is R_M(2s)
half = (M+1)//2; s = np.arange(1, half, dtype=np.int64)
cs = c[2*s]; del c
R = np.rint(cs); dev = float(np.abs(cs - R).max()); del cs
R = R.astype(np.int64)
A = np.ones_like(s)
for r in ps: A *= np.where(s % r == 0, r-1, r-2)
ME = M*R - 2*s*A
i = int(np.abs(ME).argmax())
print(f"z=23 M={M}: max|E| = {abs(int(ME[i]))}/{M} = {abs(int(ME[i]))/M:.6f} at s={int(s[i])}; rms={np.sqrt((ME.astype(float)**2).mean())/M:.4f}")
print(f"FFT certification: max |c - round(c)| = {dev:.3e}; a-priori bound 10*eps*log2(N)*||u||^2 = {10*2.22e-16*28*norm2:.3e}")
print("sha256[:16] of M*E array:", hashlib.sha256(ME.tobytes()).hexdigest()[:16], f" time {time.time()-t0:.0f}s")
spec = importlib.util.spec_from_file_location("ed", "exact_discrepancy.py"); src = open("exact_discrepancy.py").read().split("def brute")[0]
ns = {}; exec(src, ns)
random.seed(1); idx = [i] + random.sample(range(len(s)), 2000)
chk = ns["exact_ME"](ps, s[idx])[0]
print("exact inclusion-exclusion re-check of argmax + 2000 random s:", bool(np.array_equal(chk, ME[idx])))
for k in (2**7, 2**6+16, 2**6):
    print(f"  count of s with |E|>{k/2:g}: {int(np.sum(np.abs(ME) > k*M//2))}" if False else "", end="")
print("2^(j-1) =", 2**7, "; max|E| / 2^(j-1) =", round(abs(int(ME[i]))/M/2**7, 4))
