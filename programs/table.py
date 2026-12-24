# The 256 squared masses M^2 = c1 K(K+1)+c2 K'(K'+1)+s^2(c1 T1^2+c2 T2^2)+2 sqrt(c1 c2) s ch T1 T2 at one point, supertraces, and a comparison
# at c1 = c2 with (5.14), (5.15) of arXiv:1307.4389.
import sys, math, collections
F=[(0,0,1)]*2+[(1,1,-1)]*2+[(2,0,1),(0,2,1)]            # (2K,2R,sign); the second factor has the same list for (2K',2L)
def states():
    for K,R,x in F:
        for Kp,L,y in F:
            for k in range(-K,K+1,2):
                for r in range(-R,R+1,2):
                    for kp in range(-Kp,Kp+1,2):
                        for l in range(-L,L+1,2): yield K*(K+2)/4,Kp*(Kp+2)/4,(k+l)/2,(kp+r)/2,x*y
def table(c1,c2,s2,e=1):                                # s2 = sinh^2
    w=2*e*math.sqrt(c1*c2)*math.sqrt(s2*(1+s2)); t=collections.Counter()
    for C,Cp,T1,T2,x in states(): t[(round(c1*C+c2*Cp+s2*(c1*T1**2+c2*T2**2)+w*T1*T2,9)+0.0,x)]+=1
    return t
t=table(3,1,3.0); st=lambda f:sum(x*n*f(m) for (m,x),n in t.items())
bos={0:11,2:5,3:30,5:8,6:21,8:3,9:6,11:2,12:16,14:2,15:8,17:2,24:2,27:8,32:2,42:2}
fer={.75:20,2.25:16,4.25:12,6.75:24,8.25:16,10.25:8,12.75:8,14.25:4,18.75:8,22.25:4,32.25:4,36.75:4}
a=t==collections.Counter({**{(float(m),1):n for m,n in bos.items()},**{(m,-1):n for m,n in fer.items()}}); print('list of masses at (3,1), sinh^2 = 3, as printed in the paper:',a)
p=[st(lambda m:m**k) for k in range(5)]; h=st(lambda m:math.exp(-m/2)); s=st(lambda m:m*m*math.log(m) if m>0 else 0.)
print('supertraces of M^0,2,4,6,8:',p,'| Str exp(-M^2/2) = %.6f | Str M^4 ln M^2 = %.6f'%(h,s)); b=max(map(abs,p[:4]))<1e-6 and abs(p[4]-146893.5)<1e-6 and abs(h+.106803)<1e-6 and abs(s+22.293200)<1e-6
c=2/3; ph=1.3; sh=(ph-1/ph)/2; old=collections.Counter()
for C,Cp,T1,T2,x in states(): old[(round(c*(C+Cp)+(ph**2-1)/6*(T1+T2)**2+(1/ph**2-1)/6*(T1-T2)**2,9)+0.0,x)]+=1
d=table(c,c,sh*sh)==old; e=table(c,c,sh*sh*1.01)!=old; print('formula of arXiv:1307.4389 at equal parameters agrees:',d,'| control, another value of the modulus, differs:',e)
v=3/8-8*math.exp(-2.5)+361/8*math.exp(-10); print('3/8-8e^(-5/2)+(361/8)e^(-10) = %.6f'%v); f=abs(v+.279631)<1e-6
ok=a and b and d and e and f; print('RESULT ALL CHECKS PASSED' if ok else 'RESULT A CHECK DID NOT CLOSE'); sys.exit(0 if ok else 1)
