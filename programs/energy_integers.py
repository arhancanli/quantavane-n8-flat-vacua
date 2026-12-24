# Signs of two explicit functions of (d,y), all bounds in integers of 180 bits; no boxes, no floating point in any bound.
# Method: polynomials in (d,y) with integer coefficients, truncated logarithm and exponential with an explicit remainder,
# exact splitting of the logarithm for the terms with m=0, sign of the final polynomial by its Bernstein coefficients.
# a=1+d, b=1-d, q=y d^2, m=T1+T2, n=T1-T2. For each of 256 states (spins K,R and K',L of four SU(2), T1=K_1+L_1, T2=K'_1+R_1):
#   N = 4q(a^2 C+b^2 C')+(1-q)^2(a^2 T1^2+b^2 T2^2)+2(1-q^2)ab T1 T2, C=K(K+1), C'=K'(K'+1);  for m=0: N=d^2 nu,
#   nu = n^2(1-y)(1-d^2 y)+4y(a^2 C+b^2 C').   S = Str N^2 ln N,  H = Str exp(-t'N).
# Parts: N self-test against 60-digit values, H, V (sign of S), C four controls that must fail. Usage: energy_integers.py [parts]
import sys, math, time
from fractions import Fraction as Q
import numpy as np
SB=180; ONE=1<<SB
def fdown(x): return (x.numerator*ONE)//x.denominator
def fup(x): return -((-x.numerator*ONE)//x.denominator)
def ln_iv(c):                       # rational enclosure of ln c as integers / 2^SB
    c=Q(c); assert c>0; k=0
    while c>Q(3,2): c/=2; k+=1
    while c<Q(3,4): c*=2; k-=1
    def atl(x):                     # 2 atanh(x), |x|<=1/3
        lo=0; hi=0; p=x; x2=x*x; j=0
        while j<130:
            t=2*p/(2*j+1); lo+=fdown(t); hi+=fup(t); p*=x2; j+=1
            if p.denominator.bit_length()>900: p=Q((p.numerator<<400)//p.denominator,1<<400)   # error < 2^-400, covered by the padding below
        r=1<<12                     # tail < 2*3^-261 and rounding < 2^-390: far below 2^12 ulp
        return lo-r,hi+r
    a=atl((c-1)/(c+1)); b=atl(Q(1,3))
    return (a[0]+k*(b[0] if k>=0 else b[1]), a[1]+k*(b[1] if k>=0 else b[0]))
def exp_iv(x):                      # e^x, rational x, as integers / 2^SB
    x=Q(x); k=0
    while abs(x)>Q(1,2): x/=2; k+=1
    lo=hi=0; p=Q(1)
    for j in range(60):
        lo+=fdown(p); hi+=fup(p); p=p*x/(j+1)
    lo-=2; hi+=2
    for _ in range(k): lo=(lo*lo)>>SB; hi=-((-hi*hi)>>SB)
    return lo,hi
DD,DY=14,12                         # degrees kept
class TM:                           # sum c[i,j] D^i E^j / 2^SB  +- e/2^SB  on |D|<=1, |E|<=1
    __slots__=('c','e')
    def __init__(s,c,e=0): s.c=c; s.e=e
    @staticmethod
    def const(x): x=Q(x); c=np.zeros((1,1),dtype=object); c[0,0]=fdown(x); return TM(c,1)
    @staticmethod
    def ivl(lo,hi): c=np.zeros((1,1),dtype=object); c[0,0]=(lo+hi)//2; return TM(c,(hi-lo)//2+2)
    def norm(s): return int(sum(abs(v) for v in s.c.flat))+s.e
    def __add__(s,o):
        if not isinstance(o,TM): o=TM.const(o)
        n=(max(s.c.shape[0],o.c.shape[0]),max(s.c.shape[1],o.c.shape[1])); r=np.zeros(n,dtype=object)
        r[:s.c.shape[0],:s.c.shape[1]]+=s.c; r[:o.c.shape[0],:o.c.shape[1]]+=o.c
        return TM(r,s.e+o.e)
    __radd__=__add__
    def __neg__(s): return TM(-s.c,s.e)
    def __sub__(s,o): return s+(-o if isinstance(o,TM) else -Q(o))
    def __mul__(s,o):
        if not isinstance(o,TM):
            o=Q(o); p,q=o.numerator,o.denominator
            r=s.c*p
            r=np.array([[v//q for v in row] for row in r],dtype=object).reshape(r.shape)
            return TM(r,(s.e*abs(p))//q+1+r.size)
        a,b=(s,o) if s.c.size<=o.c.size else (o,s)
        r=np.zeros((a.c.shape[0]+b.c.shape[0]-1,a.c.shape[1]+b.c.shape[1]-1),dtype=object)
        for i in range(a.c.shape[0]):
            for j in range(a.c.shape[1]):
                v=a.c[i,j]
                if v: r[i:i+b.c.shape[0],j:j+b.c.shape[1]]+=v*b.c
        na=a.norm()-a.e; nb=b.norm()-b.e
        e=((na*b.e+nb*a.e+a.e*b.e)>>SB)+1
        r=np.array([[v>>SB for v in row] for row in r],dtype=object).reshape(r.shape); e+=r.size
        if r.shape[0]>DD+1 or r.shape[1]>DY+1:
            e+=int(sum(abs(v) for v in r[DD+1:,:].flat))+int(sum(abs(v) for v in r[:DD+1,DY+1:].flat)); r=r[:DD+1,:DY+1]
        return TM(r,e)
    __rmul__=__mul__
    def rng(s):                     # crude range, rational
        c0=s.c[0,0]; r=s.norm()-abs(c0); return Q(c0-r,ONE),Q(c0+r,ONE)
class Fail(Exception): pass
def tm_ln(f,J=16):
    lo,hi=f.rng()
    if lo<=0: raise Fail('ln of an expression not known to be positive')
    c=Q(round((lo+hi)/2*1024),1024) if (lo+hi)>Q(1,50) else (lo+hi)/2
    v=(f-c)*(1/c); rho=Q(v.norm(),ONE)
    if rho>=Q(9,10): raise Fail('rho %.3f'%float(rho))
    r=TM.ivl(*ln_iv(c)); p=v
    for j in range(1,J+1):
        r=r+p*Q((-1)**(j-1),j)
        if j<J: p=p*v
    r.e+=fup(rho**(J+1)/((J+1)*(1-rho)))+1
    return r
def tm_exp(f,J=22):                 # exp(f)
    lo,hi=f.rng(); c=Q(round((lo+hi)/2*1024),1024); v=f-c; X=Q(v.norm(),ONE)
    if X>8: raise Fail('exp range')
    r=TM.const(1); p=TM.const(1)
    for j in range(1,J+1): p=p*v*Q(1,j); r=r+p
    r.e+=fup(X**(J+1)/math.factorial(J+1)/(1-X/(J+2)))+1
    return r*TM.ivl(*exp_iv(c))
def bern_max(f):                    # exact bounds of the polynomial on the square with the remainder, rational (max, min)
    def tob(A):                     # along axis 0: monomials on [-1,1] to Bernstein on [0,1]; numerators and the common denominator
        k=A.shape[0]-1; L=1
        for i in range(k+1): L=L*math.comb(k,i)//math.gcd(L,math.comb(k,i))
        T=[[0]*(k+1) for _ in range(k+1)]
        for p in range(k+1):        # x^p=(2s-1)^p
            for r in range(p+1):
                cf=math.comb(p,r)*2**r*(-1)**(p-r)
                for i in range(r,k+1): T[i][p]+=cf*math.comb(i,r)*(L//math.comb(k,r))
        B=np.zeros(A.shape,dtype=object)
        for i in range(k+1):
            for p in range(k+1):
                if T[i][p]: B[i]+=T[i][p]*A[p]
        return B,L
    B,L1=tob(f.c); B,L2=tob(B.T)
    return Q(int(max(B.flat)),L1*L2*ONE)+Q(f.e,ONE), Q(int(min(B.flat)),L1*L2*ONE)-Q(f.e,ONE)
# ---------------------------------------------------------------- states
def states(blk=None):
    # Lambda(2x2) as (twice spin1, twice spin2, fermion parity, multiplicity)
    blk=blk or [(0,0,1,2),(1,1,-1,2),(2,0,1,1),(0,2,1,1)]
    w={}; tot=0
    for (K,R,s1,g1) in blk:
        for (Kp,L,s2,g2) in blk:
            for k in range(-K,K+1,2):
                for r in range(-R,R+1,2):
                    for kp in range(-Kp,Kp+1,2):
                        for l in range(-L,L+1,2):
                            t1=k+l; t2=kp+r                 # 2T1, 2T2
                            key=(K*(K+2),Kp*(Kp+2),t1,t2)   # 4C,4C'
                            if t1+t2<0 or (t1+t2==0 and t1<0): key=(key[0],key[1],-t1,-t2)
                            w[key]=w.get(key,0)+s1*s2*g1*g2; tot+=g1*g2
    return {k:v for k,v in w.items() if v},tot
def pmul(a,b):
    if a.size>b.size: a,b=b,a
    r=np.zeros((a.shape[0]+b.shape[0]-1,a.shape[1]+b.shape[1]-1),dtype=object)
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            if a[i,j]: r[i:i+b.shape[0],j:j+b.shape[1]]+=a[i,j]*b
    return r
def padd(a,b):
    r=np.zeros((max(a.shape[0],b.shape[0]),max(a.shape[1],b.shape[1])),dtype=object)
    r[:a.shape[0],:a.shape[1]]+=a; r[:b.shape[0],:b.shape[1]]+=b; return r
def P(dic):
    r=np.zeros((max(k[0] for k in dic)+1,max(k[1] for k in dic)+1),dtype=object)
    for k,v in dic.items(): r[k]+=v
    return r
A_=P({(0,0):1,(1,0):1}); B_=P({(0,0):1,(1,0):-1}); A2=pmul(A_,A_); B2=pmul(B_,B_); QQ=P({(2,1):1})
def N4(key):                                 # 4N, with N=4q(a^2C+b^2C')+(1-q)^2(a^2T1^2+b^2T2^2)+2(1-q^2)ab T1T2
    C4,Cp4,t1,t2=key; one=P({(0,0):1}); q2=pmul(QQ,QQ)
    r=pmul(QQ,padd(A2*C4,B2*Cp4))*4
    m1=padd(one,-QQ); r=padd(r,pmul(pmul(m1,m1),padd(A2*(t1*t1),B2*(t2*t2))))
    return padd(r,pmul(padd(one,-q2),pmul(A_,B_))*(2*t1*t2))
def selftest(w):
    ok=[]
    for k in range(4):
        tot=np.zeros((1,1),dtype=object)
        for key,g in w.items():
            p=P({(0,0):1})
            for _ in range(k): p=pmul(p,N4(key))
            tot=padd(tot,p*g)
        ok.append(not any(tot.flat))
    lt=True                                  # light states: 4N = 4 d^2 nu
    for (C4,Cp4,t1,t2) in w:
        if t1+t2: continue
        nu=padd(pmul(P({(0,0):1,(0,1):-1}),P({(0,0):1,(2,1):-1}))*(t1*t1),pmul(P({(0,1):1}),padd(A2*C4,B2*Cp4)))
        lt&=not any(padd(N4((C4,Cp4,t1,t2)),-pmul(P({(2,0):4}),nu)).flat)
    return ok,lt
def ev(p,d,y):                               # exact polynomial at Taylor models (Horner)
    r=None
    for i in range(p.shape[0]-1,-1,-1):
        row=None
        for j in range(p.shape[1]-1,-1,-1):
            row=TM.const(p[i,j]) if row is None else row*y+p[i,j]
        r=row if r is None else r*d+row
    return r
def tms(d0,d1,y0,y1):
    d=np.zeros((2,1),dtype=object); d[0,0]=fdown((d0+d1)/2); d[1,0]=fdown((d1-d0)/2)
    y=np.zeros((1,2),dtype=object); y[0,0]=fdown((y0+y1)/2); y[0,1]=fdown((y1-y0)/2)
    return TM(d,2),TM(y,2)
# ---------------------------------------------------------------- first panel: exact in d, divided by d^4
def heavy_first(w,h,J,kind,tp=None):
    """'log': sum over m!=0 of w N^2 ln N; 'exp': all m, w exp(-tp N). Exact polynomials divided by d^4 and a bound of the remainder/d^4 on 0<d<=h, 0<=y<=1."""
    cls={}; rem=Q(0)
    for key,g in w.items():
        m=(key[2]+key[3])//2
        if m==0 and kind=='log': continue
        U=N4(key).copy(); U[0,0]-=4*m*m                    # 4(N-m^2)
        assert not any(U[0,:]), 'U not divisible by d'
        c=sum(Q(int(sum(abs(v) for v in U[i,:])))*h**(i-1) for i in range(1,U.shape[0]))/4   # |N-m^2|<=c d
        S=cls.setdefault(m,{'main':np.zeros((1,1),dtype=object),'sq':np.zeros((1,1),dtype=object),'den':None})
        if kind=='log':
            c/=m*m; x=c*h
            if x>=Q(95,100): raise Fail('first panel too wide')
            n4=N4(key); Nmax=sum(Q(int(sum(abs(v) for v in n4[i,:])))*h**i for i in range(n4.shape[0]))/4
            rem+=abs(g)*Nmax**2*c**(J+1)*h**(J-3)/((J+1)*(1-x))
            lc=math.lcm(*range(1,J+1)); den=lc*(4*m*m)**J*16
            p=U; tot=np.zeros((1,1),dtype=object)
            for j in range(1,J+1):
                tot=padd(tot,p*((-1)**(j-1)*(lc//j)*(4*m*m)**(J-j)))
                if j<J: p=pmul(p,U)
            NN=pmul(n4,n4); S['main']=padd(S['main'],pmul(tot,NN)*g); S['sq']=padd(S['sq'],NN*g); S['den']=den
        else:
            x=c*h*tp; assert x<J
            rem+=abs(g)*(c*tp)**(J+1)*h**(J-3)/math.factorial(J+1)/(1-x/(J+2))*Q(exp_iv(-tp*m*m)[1],ONE)
            f=math.factorial(J); den=f*(4*tp.denominator)**J; p=P({(0,0):1}); tot=np.zeros((1,1),dtype=object)
            for j in range(0,J+1):
                tot=padd(tot,p*((-tp.numerator)**j*(f//math.factorial(j))*(4*tp.denominator)**(J-j)))
                if j<J: p=pmul(p,U)
            S['main']=padd(S['main'],tot*g); S['den']=den
    out=[]
    for m,S in sorted(cls.items()):
        for nm in ('main','sq') if kind=='log' else ('main',):
            p=S[nm]
            if any(p[:4,:].flat): raise Fail('class m=%d: the supertrace does not start at d^4'%m)
            out.append((m,nm,p[4:,:],S['den'] if nm=='main' else 16))
    return out,rem
def ev_first(parts,rem,d,y,kind,tp=None):
    tot=TM.const(0)
    for m,nm,p,den in parts:
        if not any(p.flat): continue
        L=[[Q(int(v),den) for v in row] for row in p]; r=None
        for i in range(len(L)-1,-1,-1):
            row=None
            for j in range(len(L[i])-1,-1,-1):
                if row is None:
                    if L[i][j]==0 and j>0: continue
                    row=TM.const(L[i][j])
                else: row=row*y+L[i][j]
            r=row if r is None else r*d+row
        if kind=='log' and nm=='sq': r=r*TM.ivl(*ln_iv(m*m))
        if kind=='exp': r=r*TM.ivl(*exp_iv(-tp*m*m))
        tot=tot+r
    tot.e+=fup(rem)+1
    return tot
# ---------------------------------------------------------------- light states, upper bound of sum w nu^2 (ln d^2 + ln nu)
def upper_ln1m(x,k):                 # polynomial upper bound of ln(1-x), 0<=x<1: -(x+..+x^k/k)
    r=TM.const(0); p=x
    for j in range(1,k+1): r=r-p*Q(1,j); p=p*x
    return r
def light(w,d,y,d0,d1,y0,y1):
    one=TM.const(1); d2=d*d; a=one+d; b=one-d; a2=a*a; b2=b*b
    L=TM.const(0); Lam=TM.const(0)
    if y1>1: raise Fail('y>1: nu<0 occurs, ln not defined')
    for (C4,Cp4,t1,t2),g in w.items():
        if t1+t2: continue
        n2=t1*t1; e4=a2*Q(C4)+b2*Q(Cp4)                          # n=T1-T2=t1, e4=4(a^2C+b^2C')
        nu=(one-y)*(one-d2*y)*Q(n2)+y*e4; nu2=nu*nu; L=L+nu2*Q(g)
        if C4==0 and Cp4==0:
            if n2==0: continue
            if g<0: raise Fail('sign')
            lnu=TM.ivl(*ln_iv(n2))+upper_ln1m(y,6)+upper_ln1m(d2*y,2)
        elif n2==0:
            if g<0: raise Fail('sign')
            lnu=upper_ln1m(one-y,6)+tm_ln(e4)
        else: lnu=tm_ln(nu)
        Lam=Lam+nu2*lnu*Q(g)
    if bern_max(L)[1]<0: raise Fail('Str_light nu^2 not positive')
    if d0==0: lnd=TM.ivl(*ln_iv(d1*d1))                          # ln d^2 <= ln d1^2
    else:                                                       # ln(1+x)<=x-x^2/2+x^3/3
        dc=(d0+d1)/2; x=(d-dc)*(1/dc); lnd=TM.ivl(*ln_iv(dc*dc))+(x-x*x*Q(1,2)+x*x*x*Q(1,3))*Q(2)
    return L*lnd+Lam
def heavy_panel(w,d,y):
    tot=TM.const(0)
    for key,g in w.items():
        if key[2]+key[3]==0: continue
        N=ev(N4(key),d,y)*Q(1,4); tot=tot+N*N*tm_ln(N)*Q(g)
    return tot
def runpieces(f,dgrid,ygrid,maxdepth):
    cov=[]; st={'worst':None,'bad':0}
    def do(d0,d1,y0,y1,depth):
        up=None; why=''
        try: up=f(d0,d1,y0,y1)
        except Fail as x: why=str(x)
        if up is not None and up<0:
            cov.append((d0,d1,y0,y1)); st['worst']=up if st['worst'] is None else max(st['worst'],up); return
        if y1>1 or depth>=maxdepth:
            st['bad']+=1
            if st['bad']<=6: print('   open piece d[%s,%s] y[%s,%s] bound %s %s'%(d0,d1,y0,y1,None if up is None else '%.4g'%float(up),why),flush=True)
            return
        if d0==0 or depth%2==0: ym=(y0+y1)/2; do(d0,d1,y0,ym,depth+1); do(d0,d1,ym,y1,depth+1)
        else: dm=(d0+d1)/2; do(d0,dm,y0,y1,depth+1); do(dm,d1,y0,y1,depth+1)
    for i in range(len(dgrid)-1):
        for j in range(len(ygrid)-1): do(dgrid[i],dgrid[i+1],ygrid[j],ygrid[j+1],0)
    return st['bad'],st['worst'],cov
def modelS(w,first,d0,d1,y0,y1):     # upper model of S/d^4 (d0=0) or of S (d0>0)
    d,y=tms(d0,d1,y0,y1)
    if d0==0: return ev_first(first[0],first[1],d,y,'log')+light(w,d,y,d0,d1,y0,y1)
    d2=d*d; return heavy_panel(w,d,y)+d2*d2*light(w,d,y,d0,d1,y0,y1)
def modelH(w,first,tp,d0,d1,y0,y1):  # two-sided model of H/d^4 (d0=0) or of H (d0>0)
    d,y=tms(d0,d1,y0,y1)
    if d0==0: return ev_first(first[0],first[1],d,y,'exp',tp)
    t=TM.const(0)
    for key,g in w.items(): t=t+tm_exp(ev(N4(key),d,y)*(-tp/4))*Q(g)
    return t
def val(f,D,E): return Q(int(sum(int(f.c[i,j])*(Q(D)**i*Q(E)**j) for i in range(f.c.shape[0]) for j in range(f.c.shape[1]))*2**40),ONE*2**40)
def part1(w,dgrid,ygrid,J=14,maxdepth=5):
    first=heavy_first(w,dgrid[1],J,'log') if dgrid[0]==0 else None
    def f(d0,d1,y0,y1):
        up=bern_max(modelS(w,first,d0,d1,y0,y1))[0]
        return up if d0==0 else up/(d1**4 if up<0 else d0**4)
    return runpieces(f,dgrid,ygrid,maxdepth)
def part2(w,tp,dgrid,ygrid,J=16,maxdepth=4):
    first=heavy_first(w,dgrid[1],J,'exp',tp) if dgrid[0]==0 else None
    def f(d0,d1,y0,y1):
        up=bern_max(modelH(w,first,tp,d0,d1,y0,y1))[0]
        return up if d0==0 else up/(d1**4 if up<0 else d0**4)
    return runpieces(f,dgrid,ygrid,maxdepth)
def covered(cov,D0,D1,Y0,Y1):       # exact: the pieces tile the rectangle (inside, pairwise disjoint interiors, area)
    if not cov: return False
    ar=sum((b-a)*(d-c) for a,b,c,d in cov)
    ins=all(a>=D0 and b<=D1 and c>=Y0 and d<=Y1 for a,b,c,d in cov)
    dis=all(min(p[1],r[1])<=max(p[0],r[0]) or min(p[3],r[3])<=max(p[2],r[2]) for i,p in enumerate(cov) for r in cov[:i])
    return ins and dis and ar==(D1-D0)*(Y1-Y0)
def num(w,d,y,tp=None):             # plain 60-digit values, for comparison only
    import decimal as D
    D.getcontext().prec=60; s=D.Decimal(0)
    for key,g in w.items():
        p=N4(key); v=sum(Q(int(p[i,j]))*d**i*y**j for i in range(p.shape[0]) for j in range(p.shape[1]))/4
        x=D.Decimal(v.numerator)/D.Decimal(v.denominator)
        if tp is None:
            if v<0: return 'N<0'
            if v>0: s+=g*x*x*x.ln()
        else: s+=g*(-D.Decimal(tp.numerator)/D.Decimal(tp.denominator)*x).exp()
    return float(s/(D.Decimal(d.numerator)/D.Decimal(d.denominator))**4)
DEND=Q(268,1000); assert (2-DEND)**2<3       # 268/1000 > 2-sqrt3
DG=[Q(0),Q(8,100),Q(12,100),Q(16,100),Q(20,100),Q(235,1000),DEND]; YG=[Q(0),Q(1,4),Q(1,2),Q(3,4),Q(1)]
def run(mode):
    t0=time.time(); w,tot=states()
    st=selftest(w); good=tot==256 and all(st[0]) and st[1]
    print('START',mode,time.strftime('%H:%M:%S'),'states',tot,'signed classes up to sign',len(w),'| Str N^k=0 (k<4) as polynomials, light N=d^2 nu:',st,flush=True)
    code=1; fl=lambda x: '%.3f'%float(x) if x is not None else '-'
    if mode=='N':
        for d in (Q(1,1000),Q(1,100),Q(5,100),Q(1,10),Q(2,10),Q(2679,10000),Q(35,100),Q(5,10),Q(7,10),Q(9,10)):
            print('d',float(d),'S/d^4 at y=0,.25,.5,.75,.9,1:',[num(w,d,y) if isinstance(num(w,d,y),str) else round(num(w,d,y),2) for y in (Q(0),Q(1,4),Q(1,2),Q(3,4),Q(9,10),Q(1))],'H/d^4 at y=.15,.9,1:',[round(num(w,d,y,Q(5,2) if d<Q(15,100) else Q(2)),2) for y in (Q(15,100),Q(9,10),Q(1))],flush=True)
        # self-test: the models used in the proof against 60-digit values at points of the pieces
        ok=True; pts=[(D,E) for D in (Q(-1),Q(-1,3),Q(1,2),Q(1)) for E in (Q(-1),Q(1,5),Q(1))]
        f1=heavy_first(w,DG[1],14,'log'); f2=heavy_first(w,Q(5,100),16,'exp',Q(5,2))
        for (d0,d1,y0,y1) in [(DG[0],DG[1],Q(0),Q(1,4)),(DG[0],DG[1],Q(3,4),Q(1)),(DG[1],DG[2],Q(0),Q(1,4)),(DG[3],DG[4],Q(1,2),Q(3,4)),(DG[5],DG[6],Q(3,4),Q(1))]:
            f=modelS(w,f1,d0,d1,y0,y1); df=[]
            for D,E in pts:
                if d0==0 and D!=1: continue          # there ln d^2 is replaced by its largest value
                dd=(d0+d1)/2+(d1-d0)/2*D; yy=(y0+y1)/2+(y1-y0)/2*E; u=val(f,D,E)+Q(f.e,ONE)
                df.append(float(u/(1 if d0==0 else dd**4))-num(w,dd,yy))
            good1=min(df)>-1e-6 and max(df)<40; ok&=good1; print('self-test S, piece',float(d0),float(d1),float(y0),float(y1),': (upper model - value)/d^4 between %.2e and %.2e'%(min(df),max(df)),good1,flush=True)
        for (d0,d1,tp) in [(Q(0),Q(5,100),Q(5,2)),(Q(1,10),Q(15,100),Q(5,2)),(Q(24,100),DEND,Q(2))]:
            f=modelH(w,f2,tp,d0,d1,Q(9,10),Q(1)); df=[]
            for D,E in pts:
                dd=(d0+d1)/2+(d1-d0)/2*D; yy=Q(19,20)+E/20
                if dd==0: continue
                df.append((abs(float(val(f,D,E)/(1 if d0==0 else dd**4))-num(w,dd,yy,tp)),float(Q(f.e,ONE)/(1 if d0==0 else dd**4))))
            good1=all(a<=b+1e-6 for a,b in df); ok&=good1; print('self-test H, piece',float(d0),float(d1),': largest difference/d^4 %.2e, allowed error/d^4 %.2e'%(max(a for a,b in df),max(b for a,b in df)),good1,flush=True)
        print('PART self-test:','PASSED' if ok else 'FAILED'); code=0 if ok else 1
    if mode=='V':
        b,x,c=part1(w,DG,YG); ok=good and b==0 and covered(c,Q(0),DEND,Q(0),Q(1)); code=0 if ok else 1
        print('PART V: S<0 for 0<d<=268/1000 , 0<=y<=1:','CLOSED' if ok else 'OPEN','| pieces',len(c),'| largest upper bound of S/d^4',fl(x),'| open',b,'| %.0f s'%(time.time()-t0))
    if mode=='H':
        g1=[Q(0),Q(5,100),Q(1,10),Q(15,100)]; g2=[Q(15,100),Q(18,100),Q(21,100),Q(24,100),DEND]; yg=[Q(9,10),Q(1)]
        b1,x1,c1=part2(w,Q(5,2),g1,yg); b2,x2,c2=part2(w,Q(2),g2,yg)
        ok=good and b1==0 and b2==0 and covered(c1,g1[0],g1[-1],yg[0],yg[1]) and covered(c2,g2[0],DEND,yg[0],yg[1]); code=0 if ok else 1
        print("PART H: H<0 for 0<d<=268/1000, 9/10<=y<=1, t'=5/2 (d<=3/20), 2 (d>=3/20):",'CLOSED' if ok else 'OPEN','| pieces',len(c1)+len(c2),'| largest upper bounds of H/d^4',fl(x1),fl(x2),'| %.0f s'%(time.time()-t0))
    if mode=='C':
        nofail=[]
        def ctl(name,fn):
            try: r=fn()
            except Fail as x: r='REFUSED (%s)'%x
            if r=='CLOSED': nofail.append(name)
            print('PART control',name,':',r,'| fails as it must:',r!='CLOSED',flush=True)
        def run1(w,dg,yg):
            s=selftest(w)
            b,x,c=part1(w,dg,yg,maxdepth=1); return 'CLOSED' if b==0 and covered(c,dg[0],dg[-1],yg[0],yg[-1]) else 'open pieces %d (Str N^k=0: %s)'%(b,s[0])
        wm,_=states([(0,0,1,2),(1,1,-1,2),(2,0,1,1),(0,2,1,2)]); ctl('1 wrong multiplicity (one more (0,1)), at d=0',lambda:run1(wm,DG[:2],[Q(0),Q(1)]))
        ctl('2 range 9/20<=d<=1/2 (N<0 occurs)',lambda:run1(w,[Q(45,100),Q(50,100)],[Q(0),Q(1)]))
        ctl('3 range 1<=y<=11/10 (nu<0 occurs)',lambda:run1(w,[Q(16,100),Q(20,100)],[Q(1),Q(11,10)]))
        def h2(yg,d0,d1):
            b,x,c=part2(w,Q(5,2),[d0,d1],yg,maxdepth=1); return 'CLOSED' if b==0 and covered(c,d0,d1,yg[0],yg[1]) else 'open pieces %d'%b
        ctl('4 H<0 for 1/10<=y<=2/10, 1/10<=d<=11/100',lambda:h2([Q(1,10),Q(2,10)],Q(1,10),Q(11,100)))
        code=0 if not nofail else 1
        print('PART controls:','ALL FAIL AS THEY MUST' if not nofail else 'DID NOT FAIL: %s'%nofail)
    print('END',time.strftime('%H:%M:%S'),'code',code,flush=True); return code
if __name__=='__main__':
    codes=[run(m) for m in (sys.argv[1:] or ['N','H','V','C'])]
    print('RESULT ALL CHECKS PASSED' if not any(codes) else 'RESULT OPEN PARTS LEFT'); sys.exit(1 if any(codes) else 0)
