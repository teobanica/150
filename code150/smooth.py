"""Exact checks of the extremizers and the dimension accounting in Sections 1 and 3.

Only Python standard library. A phase vector on a block labelled (i,j)
is the character a -> exp(2 pi i a j / m), divided by sqrt(m).
In these coordinates each coefficient exchanges two character lines,
or fixes one line on the diagonal. We check the physical products by root
counts, without using a numerical eigensolver.
"""
from itertools import product
from collections import Counter
from functools import lru_cache
from math import isqrt

def square(m):
    N=m*m
    cells=list(product(range(m),repeat=2))
    labels=[(i,j) for i,j in cells if i<=j]
    def color(i,j):
        return (min(i,j),max(i,j))
    matrices={x:{} for x in labels}
    for u,v in product(cells,repeat=2):
        (i,a),(j,b)=u,v
        matrices[color(i,j)][u,v]=(a*j-i*b)%m
    assert len(labels)==(N+m)//2
    assert sum(map(len,matrices.values()))==N*N
    for (i,j),A in matrices.items():
        rank=1+(i!=j)
        assert len(A)==rank*N
        for u in cells:
            degree=sum((u,v) in A for v in cells)
            assert degree==sum((v,u) in A for v in cells)
            assert degree==m*int(u[0] in (i,j))
        for (u,v),e in A.items():
            assert (A[v,u]+e)%m==0
    # A_x A_y is zero for x != y. For x=y we verify that
    # the sum of squares over x is m^2 I in unnormalized coordinates.
    def cancels(hist):
        if not hist: return True
        # A coset of a nontrivial cyclic subgroup sums to zero,
        # including at composite m.
        return any(all(hist.get(i,0)==hist.get((i+d)%m,0)
                       for i in range(m)) for d in range(1,m))
    for u,v in product(cells,repeat=2):
        terms={}
        for w in cells:
            x,y=color(u[0],w[0]),color(w[0],v[0])
            h=terms.setdefault((x,y),Counter())
            h[(matrices[x][u,w]+matrices[y][w,v])%m]+=1
        diag=Counter()
        for (x,y),h in terms.items():
            if x!=y: assert cancels(h)
            else: diag.update(h)
        if u==v: assert diag==Counter({0:N})
        else: assert cancels(diag)
    print(f'm={m} N={N} dimension={len(labels)} rank1={m} rank2={len(labels)-m} exact square identities passed')

def loss(r):
    return min(2,(r+1)//2)

@lru_cache(None)
def minloss(n):
    return min((loss(r)+minloss(n-r) for r in range(1,n+1)),default=0)

def accounting():
    for M in range(5,257):
        assert all(loss(r)+minloss(M-r)>2 for r in range(2,M))
    print('All first-row splits, residual sizes 5..256 checked for the dimension loss.')
    for N in range(2,257):
        for mass in [N]+([N-isqrt(N)] if N==isqrt(N)**2 else []):
            u=(mass-1)//2
            jump=1+2*(u*u//N)
            crossing=mass*mass//(2*N)
            assert max(jump,crossing)<=N//2
            if N==9 and mass==6:
                assert max(jump,crossing)<=3
                print('N=9, g=3, residual crossing bound',crossing,'jump bound',jump)
    print('Integer cut estimates passed, N=2..256.')
if __name__=='__main__':
    for m in range(2,9): square(m)
    accounting()
