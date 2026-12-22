"""Checks the exact prime-adding identity (Lemma lem:addprime) for several M = M'r, many n and all L < 3M'."""
import numpy as np
from math import prod
exec(open('verify_pointwise_L.py').read().split('tests=')[0])
bad=0
for ps,r in (([3,5,7],11),([3,5,7,11],13),([3,5,11],7),([5,7],3)):
    Mp=prod(ps); M=Mp*r; hp=np.arange(Mp); h=np.arange(M)
    for n in range(0,M,max(1,M//60)):
        Cp=C_of(n,ps,hp); Vp,Dp=Vall(Cp,Mp); c=Cp/Mp
        V,D=Vall(C_of(n,ps+[r],h),M)
        nu=1 if n%r==0 else 2
        for L in range(1,min(M-1,3*Mp)):
            hh=np.arange(-L+1,L); w=L-np.abs(hh); cc=c[hh%Mp]
            P0=(w*cc*(hh%r==0)).sum(); Ppm=(w*cc*(((hh-2*n)%r==0)|((hh+2*n)%r==0))).sum() if nu==2 else 0
            Vp_L=(w*cc).sum()-L*L*Dp*Dp
            pred=(1-2*nu/r)*Vp_L+(nu*P0+Ppm)/r-(nu/r)**2*L*L*Dp*Dp
            bad+=abs(pred-V[L-1])>1e-7
print('prime-adding identity mismatches:',bad)
