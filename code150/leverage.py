"""Rational certificates for the improved prefix integral."""
from fractions import Fraction as F
if not __debug__: raise SystemExit('run with assertions enabled')
a=F(1,8)
lam=F(2)
def W(x):return x*x+F(2,3)*x*(x-a)**3+(x-a)**4/6+x*x*(x-a)**4/2
def Wp(x):return 2*x+F(2,3)*(x-a)**2*(4*x-a)+F(2,3)*(x-a)**3+x*(x-a)**3*(3*x-a)
n=2048;h=(1-a)/n
total=sum(-(-10**8//Wp(a+i*h)) for i in range(n))
I=h*total/10**8
print('sum of ceilings',total,'integral upper bound',I)
assert I<F(861,1000)
rate=(1-a/2-lam*a*a-a*F(861,1000))*F(2,7)
offset=lam*W(F(1))*F(2,7)
print('rate',rate,'offset',offset)
assert rate>F(22817,100000)
assert offset<F(105,100)
print("PASS. Deficit > 0.22817 N - 1.05.")
