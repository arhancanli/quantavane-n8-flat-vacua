# Signs of two explicit functions of (d,y) by covering the range with boxes. Floating point numbers with explicit error bounds
# and a padding of 1e-9 for rounding (not directed rounding); near d = 0 integer Taylor polynomials.
# a = 1+d, b = 1-d, q = y d^2, 0 < d <= 0.26795 > 2-sqrt3, 0 <= y <= 1. For each of 256 states (spins K,R and K',L of four SU(2), T1=K_1+L_1, T2=K'_1+R_1):
#   N = 4q(a^2 C+b^2 C')+(1-q)^2(a^2 T1^2+b^2 T2^2)+2(1-q^2)ab T1 T2, C=K(K+1), C'=K'(K'+1).
# (I) S = Str N^2 ln N on the whole range.  (II) H = Str exp(-t'N) for 9/10 <= y <= 1 at the t' printed.  Last: a control that must stay open.
import numpy as np, sys
from math import log, exp, factorial, sqrt
DM=.26795; assert DM>2-sqrt(3)
# ---- states: (4C,4C',2T1,2T2) -> signed multiplicity
F1=[(1,0,0,0)]*2+[(-1,3,i,j) for i in(1,-1) for j in(1,-1)]*2+[(1,8,i,0) for i in(2,0,-2)]+[(1,0,0,j) for j in(2,0,-2)]
st={}
for s,k,k3,r3 in F1:
    for s2,kp,kp3,l3 in F1: key=(k,kp,k3+l3,kp3+r3); st[key]=st.get(key,0)+s*s2
if '-t' not in sys.argv: assert sum(abs(v) for v in st.values())==256
# ---- 4N as an integer polynomial in d (0..6), y (0..2)
def mul(A,B):
    o=np.zeros((A.shape[0]+B.shape[0]-1,A.shape[1]+B.shape[1]-1),dtype=object); o[:]=0
    for (i,j),v in np.ndenumerate(A):
        if v: o[i:i+B.shape[0],j:j+B.shape[1]]+=v*B
    return o
def pol(*t):
    o=np.zeros((7,3),dtype=object); o[:]=0
    for i,j,v in t: o[i,j]+=v
    return o
A2=pol((0,0,1),(1,0,2),(2,0,1)); B2=pol((0,0,1),(1,0,-2),(2,0,1)); AB=pol((0,0,1),(2,0,-1)); q=pol((2,1,1)); m1=pol((0,0,1),(2,1,-2),(4,2,1)); m2=pol((0,0,1),(4,2,-1))
cut=lambda X:X[:7,:3] if not X[7:].any() and not X[:,3:].any() else 1/0
def N4(k):
    c,cp,u,v=k; return 4*cut(mul(q,A2*c+B2*cp))+cut(mul(m1,A2*(u*u)+B2*(v*v)))+cut(mul(m2,AB))*(2*u*v)
keys=[k for k in st if st[k]!=0]; mult=np.array([st[k] for k in keys]); P4=[N4(k) for k in keys]; P=np.array([(p/4).astype(float) for p in P4])   # exact in binary
zero=np.array([not p.any() for p in P4])
for k in range(4):                         # exact supertraces
    tot=0
    for m,p in zip(mult,P4):
        r=np.array([[1]],dtype=object)
        for _ in range(k): r=mul(r,p)
        z=np.zeros((25,9),dtype=object); z[:]=0; z[:r.shape[0],:r.shape[1]]=r; tot=tot+int(m)*z
    assert not tot.any()
print('distinct',len(keys),'states; Str N^0,1,2,3 = 0 identically in d, y (exact); zero states:',int(mult[zero].sum()))
i_=np.arange(7); j_=np.arange(3)
D=lambda Q,a,b:np.array([[[Q[s,i+a,j+b]*np.prod([i+a-x for x in range(a)])*np.prod([j+b-x for x in range(b)]) if i+a<7 and j+b<3 else 0. for j in range(3)] for i in range(7)] for s in range(len(Q))])
Pd,Py,Pdd,Pdy,Pyy=[D(P,a,b) for a,b in((1,0),(0,1),(2,0),(1,1),(0,2))]
ev=lambda Q,d,y:np.einsum('sij,bi,bj->bs',Q,d[:,None]**i_,y[:,None]**j_)
g=lambda N:np.where(N>0,N*N*np.log(np.where(N>0,N,1)),0.)
def boxes(d,h,y,k,mode,t=None):            # upper bound of the sum on |d'-d|<=h, |y'-y|<=k, 0<=y'<=1
    N=ev(P,d,y); G=ev(Pd,d,y); Y=ev(Py,d,y); H,K=h[:,None],k[:,None]
    q2=ev(abs(Pdd),d+h,y+k)*H*H+2*ev(abs(Pdy),d+h,y+k)*H*K+ev(abs(Pyy),d+h,y+k)*K*K      # sup of |second differential|
    dN=abs(G)*H+abs(Y)*K+q2; lo=np.maximum(N-dN,0); hi=N+dN; f1=abs(G)*H+abs(Y)*K+q2      # |first differential| anywhere on the box <= f1
    if mode=='S':
        cen=(lo>.5*hi)|zero; L=np.maximum(abs(np.log(np.where(cen&~zero,lo,1))),abs(np.log(np.where(cen&~zero,hi,1))))
        lg=np.log(np.where(cen&~zero,N,1)); g1=2*N*lg+N; err=.5*((2*L+3)*f1**2+(2*hi*L+hi)*q2)
        val=g(N); lo_g=np.where(hi<.6,g(hi),-1/(2*np.e)); hi_g=np.where(hi<.6,g(lo),np.maximum(np.maximum(g(lo),g(hi)),0)); rest=np.where(mult>0,mult*hi_g,mult*lo_g)
    else:
        cen=np.ones_like(lo,bool); val=np.exp(-t*N); g1=-t*val; err=.5*(t*t*np.exp(-t*lo)*f1**2+t*np.exp(-t*lo)*q2); rest=0
    w=np.where(cen,mult,0)
    up=(w*val).sum(1)+abs((w*g1*G).sum(1))*h+abs((w*g1*Y).sum(1))*k+(abs(w)*err).sum(1)+np.where(cen,0,rest).sum(1)+1e-9
    return up/np.where(up<0,(d+h)**4,(d-h)**4),(mult*val).sum(1)/d**4
def cover(d0,d1,y0,y1,mode,t=None,c=.05,ny=40,rounds=7):
    nodes=[d0]
    while nodes[-1]<d1: nodes.append(min(d1,nodes[-1]*(1+2*c*nodes[-1])))
    nodes=np.array(nodes); yn=np.linspace(y0,y1,ny+1); assert nodes[0]==d0 and nodes[-1]==d1 and yn[0]==y0 and yn[-1]==y1
    L=[(a,b,u,v) for a,b in zip(nodes[:-1],nodes[1:]) for u,v in zip(yn[:-1],yn[1:])]; tot=0; worst=top=float('-inf')
    for r in range(rounds):
        L=np.array(L); bad=[]; tot+=len(L)
        for z in range(0,len(L),4000):
            a,b,u,v=L[z:z+4000].T; up,ce=boxes((a+b)/2,(b-a)/2*(1+1e-9)+1e-15,(u+v)/2,(v-u)/2*(1+1e-9)+1e-15,mode,t); ok=up<-1e-3; top=max(top,ce.max())
            if ok.any(): worst=max(worst,up[ok].max())
            for a_,b_,u_,v_ in L[z:z+4000][~ok]: m,n=(a_+b_)/2,(u_+v_)/2; bad+=[(a_,m,u_,n),(m,b_,u_,n),(a_,m,n,v_),(m,b_,n,v_)]
        if not bad: break
        L=bad
        if len(L)>60000: break
    else: pass
    left=len(bad)
    print('  %s d in [%g,%g] y in [%g,%g]%s: boxes %d, LEFT %d, largest certified upper bound of (sum)/d^4: %.2f, largest value at the centres %.2f'%(mode,d0,d1,y0,y1,'' if t is None else " t'=%g"%t,tot,left,worst,top)); return left
def small(d1,y0,y1,mode,t=None,K=9,ny=400):      # 0 < d <= d1: exact Taylor polynomials in classes of |T1+T2| = n, everything O(d^4)
    cl={}
    for k,m,p in zip(keys,mult,P4): cl.setdefault(abs(k[2]+k[3]),[]).append((int(m),p,k))
    yy=np.linspace(y0,y1,ny+1); yc=(yy[1:]+yy[:-1])/2; hy=(yy[1]-yy[0])/2*(1+1e-9); A=np.zeros(ny); err=np.zeros(ny); lead=lambda c:sum(float(c[j])*yc**j for j in range(len(c)))+sum(abs(float(c[j]))*j for j in range(len(c)))*hy
    B=None
    for n2,L in cl.items():                      # n2 = 2|n|, 4N = n2^2 + e, e = O(d)
        if n2==0 and mode=='S':                  # terms with T1+T2 = 0: N = d^2 nu, S/d^4 = Str nu^2 ln nu + ln d^2 Str nu^2
            tot=0; up=np.zeros(ny)
            for m,p,k in L:
                if not p.any(): continue
                assert not p[:2].any(); tot=tot+m*mul(p,p); nu=p[2:]/4; c0=nu[0].astype(float); hiN=sum(abs(nu[i].astype(float)).sum()*d1**i for i in range(1,5)); mid=sum(c0[j]*yc**j for j in range(3)); wd=sum(abs(c0[j])*j for j in range(3))*hy+hiN
                l,h=np.maximum(mid-wd,0),mid+wd; mn=np.where(h<.6,g(h),np.where(l>.61,g(l),-1/(2*np.e))); mx=np.where(l>1,g(h),np.maximum(g(l),g(h))); up+=m*(mx if m>0 else mn)
            assert not tot[:4].any(); b0=tot[4]; yv=np.linspace(0,1,5); print('  Str_light nu^2 at d=0, coefficients in y:',[x/16 for x in b0[:5]]); corr=sum(abs(tot[i].astype(float)).sum()*d1**(i-4) for i in range(5,len(tot)))/16
            Bl=sum(float(b0[j])/16*yc**j for j in range(len(b0)))-sum(abs(float(b0[j]))/16*j for j in range(len(b0)))*hy-corr; assert Bl.min()>0; A+=up; B=Bl; continue
        n=n2*n2/4; emax=0
        pw=[(m,np.array([[1]],dtype=object)) for m,p,k in L]; es=[]
        for m,p,k in L: e=p.copy(); assert e[0,0]==n2*n2 and not e[0,1:].any(); e[0,0]=0; es.append(e)
        for k in range(K+1):
            Q=np.zeros((6*K+7,2*K+3),dtype=object); Q[:]=0
            for i,(m,r) in enumerate(pw): Q[:r.shape[0],:r.shape[1]]+=m*r
            assert not Q[:4].any()              # exact: every class is O(d^4)
            if mode=='S': co=(n*n*log(n) if n!=1 else 0)*(k==0)+(2*n*log(n)+n)*(k==1)+(log(n)+1.5)*(k==2)+(0 if k<3 else 2*(-1)**(k+1)/(k*(k-1)*(k-2))*n**(2-k))
            else: co=exp(-t*n)*(-t)**k/factorial(k)
            co/=4**k
            if co: l0=lead(Q[4]); l1=-lead(-Q[4]); A+=np.maximum(co*l0,co*l1); err+=abs(co)*sum(float(sum(abs(x) for x in Q[i]))*d1**(i-4) for i in range(5,len(Q)))
            pw=[(m,mul(r,e)) for (m,r),e in zip(pw,es)] if k<K else pw
        for (m,_),e in zip(pw,es):
            x=sum(float(sum(abs(v) for v in e[i]))*d1**i for i in range(1,7))/4
            if mode=='S': r=x/n; assert r<.5; err+=abs(m)*n*n*2*r**(K+1)/((K+1)*K*(K-1))/(1-r)/d1**4
            else: err+=abs(m)*exp(-t*n)*(t*x)**(K+1)/factorial(K+1)*exp(t*x)/d1**4
    tot=A+err if mode!='S' else A+err+B*log(d1*d1); i=tot.argmax()
    print('  %s 0<d<=%g y in [%g,%g]%s: upper bound of (sum)/d^4 on %d y-intervals, largest %.2f (error part %.2f)'%(mode,d1,y0,y1,'' if t is None else " t'=%g"%t,ny,tot[i],err[i]),'CLOSED' if tot[i]<0 else 'OPEN'); return tot[i]>=0
if __name__=='__main__':
    d1=.02; dS=.005; bad=0
    print('(I) Str N^2 ln N'); bad+=small(dS,0.,1.,'S',ny=2000); bad+=cover(dS,DM,0.,1.,'S')
    print("(II) Str exp(-t'N)"); bad+=small(d1/2,.9,1.,'H',2.5,K=10); bad+=cover(d1/2,.15,.9,1.,'H',2.5,ny=8); bad+=cover(.15,DM,.9,1.,'H',2.,ny=8)
    print('Control, y in [0.1,0.2], must stay open'); ctl=cover(.1,.11,.1,.2,'H',2.5,ny=4,rounds=2)
    print('open parts',int(bad),'| control open:',ctl>0); ok=not bad and ctl>0
    print('RESULT ALL CHECKS PASSED' if ok else 'RESULT OPEN PARTS LEFT'); sys.exit(0 if ok else 1)
