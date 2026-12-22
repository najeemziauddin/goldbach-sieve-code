"""Checks the exact class-averaged variance identity and the bound E_g V <= L D_g (Theorem thm:class)."""
import numpy as np, itertools
from math import prod, gcd
def C_of(n, ps, h):
    C = np.ones(len(h))
    for r in ps:
        b = (h % r == 0)
        C *= np.where(b, r-1, r-2) if n % r == 0 else np.where(b, r-2, r-4 + ((2*n-h) % r == 0) + ((2*n+h) % r == 0))
    return C
def Vall(C, M):
    A=C[0]; D=A/M; g=C/M-D*D; G=np.cumsum(g[1:]); inc=g[0]+2*np.concatenate([[0.0],G[:-1]]); return np.cumsum(inc)[:M-1], D
for ps in ([3,5,7],[3,5,7,11],[5,7,11],[3,5,7,11,13]):
    M=prod(ps); h=np.arange(M); L=np.arange(1,M)
    classes={}
    for n in range(M): classes.setdefault(gcd(n,M),[]).append(n)
    worst=0; errmax=0
    for g,ns in classes.items():
        Vs=[]; 
        for n in ns:
            V,D=Vall(C_of(n,ps,h),M); Vs.append(V)
        EV=np.mean(Vs,axis=0)
        # exact formula
        x={r:((r-1)/r if g%r==0 else (r-2)/r) for r in ps}
        y={r:((r-2)/r if g%r==0 else (r-2)*(r-3)/(r*(r-1))) for r in ps}
        pred=np.zeros(M-1)
        for j in range(1,len(ps)+1):
            for T in itertools.combinations(ps,j):
                d=prod(T); a=prod(x[r]-y[r] for r in T)*prod(y[r] for r in ps if r not in T)
                fr=(L/d)%1; pred+=a*d*fr*(1-fr)
        errmax=max(errmax,np.abs(EV-pred).max())
        worst=max(worst,(EV/(L*D)).max())
    print(ps,'class-average formula max err %.2e'%errmax,' max over classes,L of E_g V/(L D_g) = %.4f'%worst)
