import numpy as np, sys
from math import gcd
def maxQ(M):
    best=(0,None); best2=(0,None)
    k=np.arange(M)
    for n in range(M):
        f=((np.gcd(n-k,M)==1)&(np.gcd(n+k,M)==1)).astype(float)
        D=f.sum()/M
        F=np.fft.rfft(f); C=np.fft.irfft(np.abs(F)**2,M)/M   # C(h)/M
        C=np.round(C*M)/M
        # V(L)=sum_{|h|<L}(L-|h|)C(h) - L^2 D^2 ; S1(L)=sum_{|h|<L}C, S2=sum_{|h|<L}|h|C
        L=np.arange(1,M)
        Cs=np.concatenate([[C[0]],2*C[1:M-1]])  # C(-h)=C(h); h=0..M-2
        h=np.arange(M-1)
        A=np.cumsum(Cs); B=np.cumsum(h*Cs)
        V=L*A[L-1]-B[L-1]-L**2*D**2
        Q=V/(L*D)
        i=Q.argmax(); 
        if Q[i]>best[0]: best=(Q[i],(n,L[i]))
        j=Q[1:].argmax()+1
        if Q[j]>best2[0]: best2=(Q[j],(n,L[j]))
    return best,best2
for M in map(int,sys.argv[1:]):
    print(M,maxQ(M),flush=True)
