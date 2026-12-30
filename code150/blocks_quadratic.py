"""Quadratic obstructions after eliminating first variations at exceptional cycle bases."""
from pathlib import Path
from collections import defaultdict
from itertools import product
def rank_mod(A,p=1009):
    n=len(A)
    B=[[v%p for v in row] for row in A]
    h=0
    for j in range(n):
        k=next((i for i in range(h,n) if B[i][j]),None)
        if k is None: continue
        B[k],B[h]=B[h],B[k]
        r=B[h]
        inv=pow(r[j],-1,p)
        for i in range(h+1,n):
            if not B[i][j]:continue
            b=(B[i][j]*inv)%p
            B[i]=[(x-b*y)%p for x,y in zip(B[i],r)]
        h+=1
    return h
def verify(index,c,d):
    m=6
    N=m*m
    f=[divmod(index//(12**j)%12,6) for j in range(m)]
    P=[m*j+((1-2*f[j][0])*i+f[j][1])%m for i,j in product(range(m),repeat=2)]
    X=[[N]*N for _ in range(N)]
    neg=[N]*(N+1)
    offset=count=0
    pairs=[[] for _ in range(N+1)]
    for s in range(N):
        if X[s][s]!=N:continue
        cycle=[s]
        while P[cycle[-1]]!=s:cycle.append(P[cycle[-1]])
        n=len(cycle);count+=1
        for a in range(n):
            neg[offset+a]=offset+(-a)%n
            for b in range(n):
                X[cycle[(a+b)%n]][cycle[b]]=offset+a
                pairs[offset+a].append((offset+b,offset+(a-b)%n))
        offset+=n
    assert offset==N and count==c
    E=[]; G=[[] for _ in range(N+1)]
    inv=[P.index(i) for i in range(N)]
    fs=list(product(range(m),repeat=2))
    for i,j in fs:
        t=P[m*i+j]%m
        at={(a,b):X[inv[m*j+(t+a)%m]][m*i+(j+b)%m] for a,b in fs}
        for a,b in fs:
            u=at[a,b];v=neg[at[(-a)%m,(-b)%m]]
            conv=[(at[r,s],at[(a-r)%m,(b-s)%m]) for r,s in fs if at[r,s]!=N and at[(a-r)%m,(b-s)%m]!=N]
            if u==v==N and not conv:continue
            k=len(E)
            E.append((u,v,conv))
            G[u].append((v,k,-1));G[v].append((u,k,1))
    color={};tree=[];cnt=-1
    for r in [N]+list(range(N)):
        if r in color:continue
        color[r]=cnt;cnt+=1
        stack=[r]
        while stack:
            a=stack.pop()
            for b,k,sgn in G[a]:
                if b not in color:
                    tree.append((a,b,k,sgn))
                    color[b]=color[a];stack.append(b)
    assert cnt==d
    # Each edge specifies the potential difference as a quadratic polynomial.
    rhs=[]
    for u,v,conv in E:
        R=defaultdict(int)
        for terms,b in ((pairs[u],1),(pairs[v],1),(conv,-2)):
            for a1,a2 in terms:
                i,j=sorted((color[a1],color[a2]))
                if i>=0:R[i,j]+=b
        rhs.append({ij:b for ij,b in R.items() if b})
    pot=[{} for _ in range(N+1)]
    for a,b,k,sgn in tree:
        r=pot[a].copy()
        for ij,value in rhs[k].items():r[ij]=r.get(ij,0)+sgn*value
        pot[b]=r
    # Any linear combination of the inconsistency polynomials must vanish.
    best=-1
    for seed in (2,5,17,43):
        Q=[[0]*d for _ in range(d)]
        for k,(u,v,_) in enumerate(E):
            w=pow(seed,k,1009)
            for poly,sign in ((rhs[k],1),(pot[u],-1),(pot[v],1)):
                for (i,j),a in poly.items():
                    Q[i][j]+=sign*w*a
                    Q[j][i]+=sign*w*a
        rank=rank_mod(Q)
        best=max(best,rank)
        if d-(best+1)//2<=21:break
    return best,d-(best+1)//2,seed
if __name__=='__main__':
    assert __debug__
    for line in Path(__file__).with_name('blocks_cpu.txt').read_text().splitlines():
        if line.startswith('case '):
            n,id,c,d=map(int,line.split()[1:])
            assert n==6
            print(id,c,d,*verify(id,c,d))
