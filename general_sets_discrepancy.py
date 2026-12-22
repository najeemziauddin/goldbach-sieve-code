import numpy as np, itertools
from math import prod
def E_of(ps):
    M=prod(ps); u=np.ones(M+1); u[0]=0
    for r in ps: u[::r]=0
    L=1<<int(np.ceil(np.log2(2*M+2))); fu=np.fft.rfft(u,L); c=np.rint(np.fft.irfft(fu*fu,L))
    s=np.arange((M+1)//2); D=np.ones(len(s))
    for r in ps: D*=np.where(s%r==0,(r-1)/r,(r-2)/r)
    return c[2*s]-2*s*D
P=[p for p in range(3,140) if all(p%q for q in range(2,p))]
for j,lim in ((1,140),(2,140),(3,60),(4,32)):
    best=(0,None)
    for T in itertools.combinations([p for p in P if p<lim],j):
        if prod(T)>3e6: continue
        m=np.abs(E_of(list(T))).max()
        if m>best[0]: best=(m,T)
    print(j,'sup max|E| =',round(best[0],4),'at',best[1],' 2^(j-1)=',2**(j-1))
