"""Checks the averaged-variance identity (Theorem thm:avg), the uniform pointwise bound (Theorem thm:pointwise) and the Fejer lemma (lem:fejer) of manuscript.tex. Run: python3 verify_manuscript.py"""
import numpy as np
from math import prod
def Vall(u,M):
    D=u.mean(); C=np.rint(np.fft.ifft(np.abs(np.fft.fft(u))**2).real)/M
    Ls=np.arange(1,3*M); Cx=np.concatenate([C,C,C])
    c1=np.concatenate([[0],np.cumsum(Cx[1:])]); hc=np.concatenate([[0],np.cumsum(np.arange(1,3*M)*Cx[1:])])
    S=Ls*C[0]+2*(Ls*c1[Ls-1]-hc[Ls-1]); return Ls, S-Ls**2*D**2, D
for ps in ([3,5,7],[3,5,7,11],[5,7,11],[3,5,7,11,13]):
    M=prod(ps); k=np.arange(M); Vs=[]; worst=0
    for n in range(M):
        u=np.ones(M)
        for r in ps: u[((n-k)%r==0)|((n+k)%r==0)]=0
        Ls,V,D=Vall(u,M); Vs.append(V)
        bound=Ls*D*prod(r/(r-2) for r in ps if r>=5 and n%r)
        worst=max(worst,(V/bound).max())
    EV=np.mean(Vs,axis=0)
    P=prod(((r-2)/r)**2 for r in ps)
    divs=[prod(c) for j in range(1,len(ps)+1) for c in __import__('itertools').combinations(ps,j)]
    f=lambda d: prod((2*r-3)/(r-2)**2 for r in ps if d%r==0)
    pred=np.array([P*sum(f(d)*d*((L/d)%1)*(1-(L/d)%1) for d in divs) for L in Ls])
    Dbar=prod(((r-1)/r)**2 for r in ps)
    print(ps,'avg exact formula err %.2e'%np.abs(EV-pred).max(),'| max avgV/(L(Dbar-P)) %.4f'%(EV/(Ls*(Dbar-P))).max(),'| pointwise max V/bound %.4f'%worst)
# unimodal lemma check
import random
bad=0
for _ in range(20000):
    L=random.randint(1,60); d=random.randint(1,150); c=random.randint(0,d-1)
    s=sum(L-abs(h) for h in range(-L+1,L) if (h-c)%d==0); e=s-L*L/d
    bad+= not (-L-1e-9<=e<=L+1e-9)
print('tent lemma violations',bad)
