# Three-forms f on R^{6,6} in the frame E_a, g'_a (positive), E'_a, g_a (negative), with E and E' mixed by boosts; polynomial identities in integers.
# (A) the quadratic form 3|f_{+--}|^2-|f_{---}|^2 for three boosts, closed form. (B) one boost: a 12x12 matrix quadratic in f. (C) one boost: the
# 64x64 matrix U^T U + W^T W, where U and W are the parts of f_{MNP} Gamma^{MNP}/6 with an odd and an even number of positive directions.
import sys, numpy as np, itertools as it, sympy as sp
s2=np.array([[0,1],[-1,0]]);s1=np.array([[0,1],[1,0]]);s3=np.diag([1,-1]);I=np.eye(2,dtype=int)
def kr(l):
    r=np.array([[1]])
    for m in l: r=np.kron(r,m)
    return r
P=[kr([s3]*k+[s1]+[I]*(5-k)) for k in range(6)]; M=[kr([s3]*k+[s2]+[I]*(5-k)) for k in range(6)]   # 6 symmetric squares +1, 6 antisymmetric squares -1
G=P+M; Id=np.eye(64,dtype=int)
assert all(((G[i]@G[j]+G[j]@G[i])==(2*(i==j)*(1 if i<6 else -1))*Id).all() for i in range(12) for j in range(12))
E,gp,Ep,g=P[:3],P[3:],M[:3],M[3:]
C1,C2,t1,t2,s,c=sp.symbols('C1 C2 t1 t2 s c'); X=sp.symbols('x1:4')
# structure constants at the vacuum, basis order E(0-2) gp(3-5) Ep(6-8) g(9-11)
f0={}
def put(tr,v):
    for p in it.permutations(range(3)):
        sg=round(np.linalg.det(np.eye(3)[list(p)])); f0[tuple(tr[i] for i in p)]=sg*v
put((0,1,2),C1); put((9,10,11),2*t1); put((6,7,8),-C2); put((3,4,5),2*t2)
for a in range(3):
    b,d=(a+1)%3,(a+2)%3; put((a,9+b,9+d),-C1); put((6+a,3+b,3+d),C2)
def boosted(cs,sn):                     # E_a -> c E_a + s E'_a , E'_a -> s E_a + c E'_a
    out={}
    def exp(i): 
        if i<3: return [(i,cs[i]),(i+6,sn[i])]
        if 6<=i<9: return [(i-6,sn[i-6]),(i,cs[i-6])]
        return [(i,1)]
    for tr in it.permutations(range(12),3):
        v=0
        for x in it.product(*[exp(i) for i in tr]):
            k=tuple(z[0] for z in x)
            if k in f0: v+=f0[k]*x[0][1]*x[1][1]*x[2][1]
        if v!=0: out[tr]=sp.expand(v)
    return out
pl=set(range(6))
# (A)
cs=sp.symbols('c1:4');sn=sp.symbols('s1:4'); f=boosted(cs,sn)
S={k:0 for k in range(4)}
for tr,v in f.items(): S[sum(i in pl for i in tr)]+=v**2
red=lambda e:sp.expand(sp.expand(e).subs({cs[a]**2:1+sn[a]**2 for a in range(3)}))
V=red(S[1]/3-S[0]/3); Vb=red(S[2]/3-S[3]/3)
u=[sn[a]**2 for a in range(3)]; e2=u[0]*u[1]+u[0]*u[2]+u[1]*u[2]; e3=u[0]*u[1]*u[2]
tgt=2*((C1**2+C2**2)*(e2+2*e3)-4*C1*C2*cs[0]*cs[1]*cs[2]*sn[0]*sn[1]*sn[2])
vac={t1:0}
def vacuum(e): return sp.expand(sp.expand(e).subs({t1**2:C1**2-1,t2**2:C2**2-1}).subs(C2**2,4-C1**2))
A_ok=[vacuum(V-tgt),vacuum(V-Vb),vacuum(red(S[3]-S[2]+S[1]-S[0]))]==[0,0,0] and vacuum(V-tgt-8*C1*C2*cs[0]*cs[1]*cs[2]*sn[0]*sn[1]*sn[2])!=0
print('(A) V(diag x) - closed form =',vacuum(V-tgt),'| second form of V agrees:',vacuum(V-Vb),'| f.f =',vacuum(red(S[3]-S[2]+S[1]-S[0])))
# (B)
f=boosted((c,1,1),(s,0,0)); r1=lambda e:sp.expand(sp.expand(e).subs(c**2,1+s**2))
m=sp.zeros(12,12)
for p in range(12):
    for q in range(p,12): m[p,q]=m[q,p]=r1(sum(f.get((p,A,i),0)*f.get((q,A,i),0) for A in range(6) for i in range(6,12)))
want=sp.diag(0,C1**2*s**2,C1**2*s**2, 2*C2**2,2*C2**2+C2**2*s**2,2*C2**2+C2**2*s**2, 0,C2**2*s**2,C2**2*s**2, 2*C1**2,2*C1**2+C1**2*s**2,2*C1**2+C1**2*s**2)
B_ok=(m-want).expand()==sp.zeros(12,12)
print('(B) 12x12 block = (c1 C2(K)+c2 C2(K\')+s^2(c1 T1^2+c2 T2^2))/4, off-diagonal (dV on SO(6,6)) zero:',(m-want).expand()==sp.zeros(12,12))
# (C)
def cl(sel):
    d={}
    for tr,v in f.items():
        if tr[0]<tr[1]<tr[2] and sum(i in pl for i in tr) in sel:
            for mon,co in sp.Poly(v,C1,C2,t1,t2,s,c).terms(): d[mon]=d.get(mon,0)+int(co)*(G[tr[0]]@G[tr[1]]@G[tr[2]])
    return d
def sq(d,o):
    for a,x in d.items():
        for b,y in d.items():
            k=[p+q for p,q in zip(a,b)]; z=x.T@y
            if k[5]==2: k2=k.copy(); k2[5]=0; o[tuple(k2)]=o.get(tuple(k2),0)+z; k2=k2.copy(); k2[4]+=2; o[tuple(k2)]=o.get(tuple(k2),0)+z
            else: o[tuple(k)]=o.get(tuple(k),0)+z
o={}; sq(cl((3,1)),o); sq(cl((0,2)),o)
# generators (times 2i): rotation of the 2-3 plane; T1 = E and g, T2 = E' and g'
tE,tg,tEp,tgp=E[1]@E[2],g[1]@g[2],Ep[1]@Ep[2],gp[1]@gp[2]
res=[]
for e1,e2_,e in it.product((1,-1),repeat=3):
    A1=tE+e1*tg; A2=tEp+e2_*tgp          # T = A/(2i): T^2 = -A A/4, T1 T2 = -A1 A2/4
    F={(2,0,0,0,0,0):4*Id,(0,2,0,0,0,0):4*Id,(0,0,2,0,0,0):4*Id,(0,0,0,2,0,0):4*Id,(2,0,0,0,2,0):-2*A1@A1,(0,2,0,0,2,0):-2*A2@A2,(1,1,0,0,1,1):-4*e*A1@A2}
    bad=max(int(abs(o.get(k,0*Id)-F.get(k,0*Id)).max()) for k in set(o)|set(F)); res.append((bad,e1,e2_,e))
print('(C) (4,4) block: U^T U + W^T W - [4(C1^2+C2^2+t1^2+t2^2) + 8 s^2 (C1^2 T1^2 + C2^2 T2^2) + 16 s c C1 C2 T1 T2], largest entry for the 8 sign choices:',sorted(res))
# rotation of E and g by the same angle must leave f invariant, by opposite angles must not
def inv(rot):
    R=np.eye(12,dtype=int)
    for (a,b,sg) in rot: R[a,a]=R[b,b]=0;R[a,b]=sg;R[b,a]=-sg
    bad=0
    for tr in it.permutations(range(12),3):
        v=0; im=[[(j,int(R[i,j])) for j in range(12) if R[i,j]] for i in tr]
        for x in it.product(*im): v+=f0.get(tuple(z[0] for z in x),0)*x[0][1]*x[1][1]*x[2][1]
        bad|=sp.expand(v-f0.get(tr,0))!=0
    return not bad
i1,i2=inv([(1,2,1),(10,11,1)]),inv([(1,2,1),(10,11,-1)]); print('rotation of E and g by the same angle leaves f invariant:',i1,'| by opposite angles:',i2)
ok=A_ok and B_ok and sum(r[0]==0 for r in res)==1 and i1 and not i2
print('RESULT ALL CHECKS PASSED' if ok else 'RESULT A CHECK DID NOT CLOSE'); sys.exit(0 if ok else 1)
