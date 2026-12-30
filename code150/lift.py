"""Exact physical-coordinate checks of the oriented block construction.

The diagonal blocks use independent scalar multiples of the normalized
Fourier matrix. Every off-diagonal pair carries r distinct variables.
The raw matrix has common normalization 1/(m sqrt(r)), suppressed below.
A labeled term (v,e) means t_v times a root of unity with exponent e.
"""
from functools import lru_cache
from itertools import product
from math import lcm

def divide(a,b):
    a=list(a)
    q=[0]*max(0,len(a)-len(b)+1)
    for i in range(len(q)-1,-1,-1):
        x=q[i]=a[i+len(b)-1]
        for j,c in enumerate(b):
            a[i+j]-=c*x
    return q, a[:len(b)-1]

@lru_cache(None)
def phi(n):
    a=[-1]+[0]*(n-1)+[1]
    for i in range(1,n):
        if n%i==0:
            a,left=divide(a,phi(i))
            assert not any(left)
    return a

def check(m,r):
    L=lcm(m,r)
    N=m*m*r
    labels=list(product(range(m), range(m), range(r)))
    def entry(u,v):
        i,a,x=u
        j,b,y=v
        e=(a*j-i*b)*(L//m)
        if i==j:
            key=(i,i,0)
        elif i<j:
            key=(i,j,x)
        else:
            key=(j,i,y)
        e+= (1 if i<=j else -1)*x*y*(L//r)
        return key,e%L
    A=[[entry(u,v) for v in labels] for u in labels]
    d=len({key for row in A for key,e in row})
    assert d==m+r*m*(m-1)//2
    one=(None,None)
    def add(D,key,e,c):
        if key not in D: D[key]=[0]*L
        D[key][e%L]+=c
    for i,j in product(range(N),repeat=2):
        gram,comm={},{}
        for k in range(N):
            a,e=A[i][k]
            b,f=A[j][k]
            c,g=A[k][j]
            add(gram,one if a==b else (a,b), e-f, 1)
            # Independent sets of formal labels t and s in the two matrices.
            add(comm,(a,c),e+g,1)
            add(comm,(c,a),e+g,-1)
        if i==j: add(gram,one,0,-N)
        for D in gram,comm:
            for poly in D.values():
                if any(divide(poly,phi(L))[1]):
                    raise ArithmeticError((i,j,D))
    print(f'm={m} r={r} N={N} scalar-diagonal parameters={d} exact Gram and two-table commutator passed')

if __name__=='__main__':
    for m,r in [(2,2),(2,3),(2,4),(2,5),(2,7),(3,2),(3,3),(4,2)]:
        check(m,r)
