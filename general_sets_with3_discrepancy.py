import numpy as np, itertools, sys
sys.argv=['x']; exec(open('general_sets_discrepancy.py').read().split("P=[p")[0])
P=[p for p in range(5,400) if all(p%q for q in range(2,p))]
for j,lim,cap in ((2,400,1e9),(3,120,4e6),(4,50,4e6),(5,30,4e6)):
    best=(0,None); cnt=0
    for T in itertools.combinations([p for p in P if p<lim],j-1):
        S=[3]+list(T)
        if prod(S)>cap: continue
        cnt+=1; m=np.abs(E_of(S)).max()
        if m>best[0]: best=(m,S)
    print(j,cnt,'sets containing 3: sup max|E| =',round(best[0],4),'at',best[1],' 2^(j-1)=',2**(j-1))
