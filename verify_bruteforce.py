# Independent brute-force check of Lemma 4.14 and Theorem 4.15: survivors enumerated directly, V from windows.
import numpy as np
from math import gcd, prod
def V_all(n, M):
    k = np.arange(M)
    f = np.array([gcd((n-x)%M, M)==1 and gcd((n+x)%M, M)==1 for x in range(M)], dtype=np.int64)
    D = f.sum()/M
    ff = np.concatenate([f, f, f])
    cs = np.concatenate([[0], np.cumsum(ff)])
    out = {}
    for L in range(1, 2*M):
        N = cs[np.arange(M)+L] - cs[np.arange(M)]      # windows (x, x+L] shifted by 1 ok (periodic)
        out[L] = ((N - L*D)**2).mean()
    return out, D
worst = 0; bad = 0; checked = 0
for ps in ([3,5,7],[3,5,11],[3,7,13],[5,7,11],[3,5,7,11],[3,5,23],[3,11,17],[5,13],[3,29,31]):
    M = prod(ps)
    for n in range(M):
        V, D = V_all(n, M)
        for L in range(1, 2*M):
            PiL = prod(r/(r-2) for r in ps if 5 <= r <= L and n % r)
            ratio = V[L]/(max(2, PiL)*L*D)
            worst = max(worst, ratio); bad += ratio > 1+1e-12; checked += 1
print("Thm 4.15 brute force: cases", checked, "violations", bad, "max ratio %.4f" % worst)
# Lemma 4.14 with V' and c' also by brute force
mism = 0
for ps, r in (([3,5],7), ([3,7],11), ([5,7],3), ([3,5,7],13)):
    Mp = prod(ps); M = Mp*r
    for n in range(0, M, max(1, M//40)):
        Vp, Dp = V_all(n, Mp); V, D = V_all(n, M)
        fp = np.array([gcd((n-x)%Mp, Mp)==1 and gcd((n+x)%Mp, Mp)==1 for x in range(Mp)], dtype=float)
        cp = np.array([(fp*np.roll(fp, -h)).sum()/Mp for h in range(Mp)])
        nu = 1 if n % r == 0 else 2
        for L in range(1, min(2*M-1, 3*Mp)):
            hh = np.arange(-L+1, L); w = L-np.abs(hh); cc = cp[hh % Mp]
            P0 = (w*cc*(hh % r == 0)).sum()
            Ppm = (w*cc*(((hh-2*n) % r == 0) | ((hh+2*n) % r == 0))).sum() if nu == 2 else 0
            Vprime = Vp[L] if L < 2*Mp else None
            if Vprime is None: continue
            pred = (1-2*nu/r)*Vprime + (nu*P0+Ppm)/r - (nu/r)**2*L*L*Dp*Dp
            mism += abs(pred - V[L]) > 1e-8
print("Lemma 4.14 brute force mismatches:", mism)
