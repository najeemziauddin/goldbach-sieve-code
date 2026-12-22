"""Checks Theorem thm:pointwiseL: V(n,M;L) <= max(2, Pi_L(n,M)) L D(n,M), over all n and L, for several moduli."""
import numpy as np
from math import prod
def C_of(n, ps, h):
    C = np.ones(len(h))
    for r in ps:
        b = (h % r == 0)
        C *= np.where(b, r-1, r-2) if n % r == 0 else np.where(b, r-2, r-4 + ((2*n-h) % r == 0) + ((2*n+h) % r == 0))
    return C
def Vall(C, M):
    A=C[0]; D=A/M; g=C/M-D*D; G=np.cumsum(g[1:]); inc=g[0]+2*np.concatenate([[0.0],G[:-1]]); return np.cumsum(inc)[:M-1], D
tests=[[3,5,7,11],[3,5,7,11,13],[3,5,7,101],[3,5,103,107],[3,7,11,13,17],[3,5,7,31,37]]
for ps in tests:
    M=prod(ps); h=np.arange(M); L=np.arange(1,M); worst=0; worst_old=0
    ns=range(M) if M<20000 else range(0,M,7)
    for n in ns:
        V,D=Vall(C_of(n,ps,h),M)
        PiL=np.ones(M-1)
        for r in ps:
            if r>=5 and n%r: PiL*=np.where(L>=r, r/(r-2), 1.0)
        Pi=prod(r/(r-2) for r in ps if r>=5 and n%r)
        worst=max(worst,(V/(L*D*np.maximum(2,PiL))).max()); worst_old=max(worst_old,(V/(L*D*Pi)).max())
    print(ps,'max V/(L D max(2,Pi_L)) = %.4f   (old bound ratio %.4f)'%(worst,worst_old))
