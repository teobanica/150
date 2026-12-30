"""Exact arithmetic for the three intervals in the weighted estimate in Section 7. Printed decimals are for convenience only."""
def weighted_integral():
    # W'(x)/(2x)-1 in the paper, as a Laurent polynomial.
    from fractions import Fraction as F
    a=F(3,32)
    co={-1:-2*a**3/3,0:3*a**2+a**4/2,1:-4*a-3*a**3,
        2:F(5,3)+6*a*a,3:-5*a,4:F(3,2)}
    def u(x):
        val=sum(c*x**i for i,c in co.items())
        assert val==(x-a)**2*(1+2*(x-a)/(3*x)+x*(x-a)+(x-a)**2/2)
        return val
    def log_upper(t):
        # log((1+t)/(1-t)) with a geometric tail.
        return 2*sum(t**j/j for j in range(1,12,2))+2*t**13/(13*(1-t*t))
    log2,log43=F(6932,10000),F(2877,10000)
    assert log_upper(F(1,3))<log2 and log_upper(F(1,7))<log43
    ends=(a,4*a,8*a,F(1))
    for b,c,L,n in zip(ends,ends[1:],(2*log2,log2,log43),(677,262,60)):
        l,h=u(b),u(c)
        assert 1+l+h-co[0]>0
        bound=((1+l+h-co[0])*L -
               sum(v*(c**j-b**j)/j for j,v in co.items() if j))/(2*(1+l)*(1+h))
        assert bound<F(n,1000)
        print('Upper integral bound on', b,c,':',float(bound))
    W=1+2*(1-a)**3/3+F(2,3)*(1-a)**4
    assert W*F(1024,1281)==F(3060593,1967616)
    assert 1-F(2,7)*(1-F(15,122))==F(320,427)

if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    weighted_integral()
