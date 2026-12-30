"""Piecewise quadratic weights. All bounds are rational."""
from math import isqrt
from fractions import Fraction as F
if not __debug__:raise SystemExit("Enable assertions")
n=4096
D=10**6
R=10**10
a=F(1,8)
w=D*(n//8)**2
upper=0
for j in range(n//8,n):
    A=j*j*(n*n-j*j)
    B=n*D*j**3//4-n*n*w
    C=-(n*j*D)**2//64
    if j*20<19*n:
        k=(isqrt(B*B-4*A*C)-B)//(2*A)
    assert k>=D and A*k*k+B*k+C<=0
    upper+=(R*D+2*j*k-1)//(2*j*k)
    w+=k*(2*j+1)
W=F(w,n*n*D)
I=F(upper,R)
rate=F(2,7)*(1-a/2-2*a*a-a*I)
offset=F(4,7)*W
print('grid',n,'scale',D,'sum',upper,'final',w)
print('I upper',I,'W(1)',W)
print('deficit lower coefficient',rate,'offset',offset)
assert rate>F(23090,100000)
assert offset<F(675,100)
print('PASS. Deficit > 0.2309 N - 6.75 with zero offset for nonminimal columns.')
