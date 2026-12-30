"""Rational upper certificate for the reciprocal integral. Standard library only."""
from fractions import Fraction as F
from math import isqrt
if not __debug__: raise SystemExit("Please enable assertions")
a=F(1,7)
lam=F(7,4)
def W(x):return x*x+F(2,3)*x*(x-a)**3+(x-a)**4/6+x*x*(x-a)**4/2
def Wp(x):
    return 2*x+F(2,3)*(x-a)**2*(4*x-a)+F(2,3)*(x-a)**3+x*(x-a)**3*(3*x-a)
n=2048
grid=10**8
def upper_round(x):
    return -(-x.numerator*grid//x.denominator)
h=(1-a)/n
num=sum(upper_round(1/Wp(a+j*h)) for j in range(n))
upper=h*num/grid
print('intervals',n,'sum_of_ceilings',num,'upper_integral',upper)
assert upper < F(806,1000)
root_lo=F(14142,10000)
root_hi=F(14143,10000)
assert root_lo**2<2<root_hi**2
main=(1-a/2-lam*a*a-a*F(806,1000))/(2+root_hi+lam/2)
err=lam*W(F(1))/(2+root_lo+lam/2)
print('lower_rate',main,'upper_offset',err)
assert main>F(1813,10000)
assert err<F(73,100)
print('PASS. The deficit is at least 0.1813 N - 0.73.')
