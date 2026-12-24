# Embedding tensors of maximal supergravity that are invariant under SO(3)xSO(3), 8 = (2,2)+(2,2): the 28 tensors, the potential
# and the quadratic constraint, from 56x56 matrices of E7(7) in the SL(8) basis. Integers in floating point numbers, exact below 2^53.
import itertools as it, numpy as np
P=list(it.combinations(range(8),2)); ix={}
for n,(a,b) in enumerate(P): ix[a,b]=(n,1); ix[b,a]=(n,-1)
def par(p):
    if len(set(p))<len(p): return 0
    s=1; p=list(p)
    for i in range(len(p)):
        while p[i]!=sorted(p)[i]: j=sorted(p).index(p[i]); p[i],p[j]=p[j],p[i]; s=-s
    return s
def sl(M):                                # x^{ab} -> M^a_c x^{cb} + M^b_c x^{ac}
    m=np.zeros((28,28))
    for a,b in P:
        for c in range(8):
            if c!=b: k,s=ix[c,b]; m[ix[a,b][0],k]+=s*M[a,c]
            if c!=a: k,s=ix[a,c]; m[ix[a,b][0],k]+=s*M[b,c]
    return np.block([[m,np.zeros((28,28))],[np.zeros((28,28)),-m.T]])
def S4(q):                                # delta y_{ab} = Sigma_{abcd} x^{cd}, delta x^{ab} = (dual Sigma)^{abcd} y_{cd}, sums over c<d
    m=np.zeros((56,56)); r=tuple(z for z in range(8) if z not in q); e=par(q+r)
    for a,b in P:
        for c,d in P:
            if set((a,b,c,d))==set(q): m[28+ix[a,b][0],ix[c,d][0]]=par(tuple(q.index(z) for z in (a,b,c,d)))
            if set((a,b,c,d))==set(r): m[ix[a,b][0],28+ix[c,d][0]]=e*par(tuple(r.index(z) for z in (a,b,c,d)))
    return m
u=lambda i,j:np.outer(np.eye(8)[i],np.eye(8)[j])
T=[sl(u(i,j)) for i in range(8) for j in range(8) if i!=j]+[sl(u(i,i)-u(i+1,i+1)) for i in range(7)]+[S4(q) for q in it.combinations(range(8),4)]
Om=np.block([[np.zeros((28,28)),np.eye(28)],[-np.eye(28),np.zeros((28,28))]]); cm=lambda a,b:a@b-b@a
def tens(th,xi):                          # X_{ab} = E(a,.)th_b - (a<->b) ; X^{ab} dual with xi
    X=np.zeros((56,56,56))
    for n,(a,b) in enumerate(P):
        X[n]=sl(np.outer(np.eye(8)[a],th[b])-np.outer(np.eye(8)[b],th[a])); X[28+n]=sl(np.outer(xi[b],np.eye(8)[a])-np.outer(xi[a],np.eye(8)[b]))
    return X
act=lambda g,X:np.einsum('pq,mqn->mpn',g,X)-np.einsum('mpq,qn->mpn',X,g)-np.einsum('nm,npq->mpq',g,X)
def is912(X): Y=np.einsum('pq,mqn->mpn',Om,X); return not (Y-Y.transpose(0,2,1)).any() and not (Y+Y.transpose(1,2,0)+Y.transpose(2,0,1)).any()
d=lambda *v:np.diag(np.array(v,float)); O=np.zeros((8,8)); I3=d(1,1,1,0,0,0,0,0); J3=d(0,0,0,1,1,1,0,0)
def sl3():                                # units of sl(3) commuting with so(3)_{012}+so(3)_{345}; indices 0,1 of sl(3) = directions 7,6 (dual), 2 by Sigma
    best=None
    for s in it.product((1,-1),repeat=3):
        g={(0,1):-s[0]*sl(u(7,6)),(1,0):-s[0]*sl(u(6,7)),(0,2):S4((3,4,5,6)),(2,0):None}
        g[1,2]=cm(g[1,0],g[0,2])
        g[2,1]=s[1]*S4((0,1,2,6)); g[2,0]=cm(g[2,1],g[1,0]); h=cm(g[0,2],g[2,0])
        if not (cm(h,g[0,2])==2*g[0,2]).all(): continue
        k=cm(g[1,2],g[2,1]); g[0,0]=h; g[1,1]=k
        def M(A): return sum(A[i,j]*g[i,j] for i in range(3) for j in range(3) if (i,j)!=(2,2))
        m=lambda i,j:np.outer(np.eye(3)[i],np.eye(3)[j])-(i==j)*np.outer(np.eye(3)[2],np.eye(3)[2])
        ks=[k for k in g]
        if all((cm(g[a],g[b])==M(cm(m(*a),m(*b)))).all() for a in ks for b in ks): return g
if __name__=='__main__':
    import sys
    g=sl3(); print('sl(3) found:',g is not None)
    B={}                                  # basis: name -> tensor, normalised as in the lemma up to a = -sqrt3 a', b = sqrt3 b', c = sqrt3 c', d = -sqrt3 d'
    for n,t in (('a',tens(I3,O)),('b',tens(J3,O)),('c',tens(O,J3)),('d',tens(O,I3))):
        B[n,2]=t
        for i in (0,1): B[n,i]=act(g[i,2],t) if n in 'ac' else -act(g[2,i],t)          # vector: E_i2 e_2 = e_i ; covector: E_2i f_2 = -f_i
    for n,t,t2 in (('X',tens(O,u(7,7)),tens(O,u(6,6))),('Y',tens(u(6,6),O),tens(u(7,7),O))):
        B[n,0,1]=t; E=lambda i,j,Z:act(g[i,j],Z)
        B[n,0,2]=-E(1,2,t); B[n,2,1]=E(2,0,t); B[n,0,0]=E(1,0,t)*-1         # [E12,E01]=-E02 ; [E20,E01]=E21 ; [E10,E01]=E11-E00
        B[n,1,0]=E(1,0,B[n,0,0])/2 ; B[n,1,2]=E(1,0,B[n,0,2]); B[n,2,0]=-E(1,0,B[n,2,1]); B[n,1,1]=E(1,2,B[n,2,1])   # [E10,E00-E11]=2E10 ; [E10,E02]=E12 ; [E10,E21]=-E20 ; [E12,E21]=E11-E22
        print(n,'21 entry of the lemma: seed equals',[s for s in (1,-1) if (B[n,1,0]==s*t2).all()])
    K=[('a',i) for i in range(3)]+[('b',i) for i in range(3)]+[('c',i) for i in range(3)]+[('d',i) for i in range(3)]+[(n,i,j) for n in 'XY' for i in range(3) for j in range(3) if (i,j)!=(2,2)]
    TT=np.array([B[k] for k in K]); print('28 tensors:',len(K),'in the 912:',all(is912(t) for t in TT),'rank',np.linalg.matrix_rank(TT.reshape(28,-1)[:, ::7]))
    F=TT.reshape(28,-1); V=F@F.T+7*np.einsum('imab,jmba->ij',TT,TT,optimize=True)            # 672 V
    # formula of the lemma as a 28x28 matrix, a = -r a', b = r b', c = r c', d = -r d', r = sqrt3
    def split(v):
        a,b,c,e=[v[3*i:3*i+3] for i in range(4)]; r=3**.5; X=np.zeros((3,3)); Y=np.zeros((3,3))
        for k,z in zip(K[12:],v[12:]): W=X if k[0]=='X' else Y; W[k[1],k[2]]+=z; W[2,2]-=z*(k[1]==k[2] and 0)
        # diagonal basis elements are E00-E11 (00) and E11-E22 (11)
        for W,o in ((X,12),(Y,20)):
            p,q=v[o],v[o+4]; W[0,0]=p; W[1,1]=q-p; W[2,2]=-q
        return X,-r*a,r*b,r*c,-r*e,Y
    ax=lambda M:np.array([M[1,2]-M[2,1],M[2,0]-M[0,2],M[0,1]-M[1,0]])/2**.5
    def Vf(v,sg=1):
        X,a,b,c,e,Y=split(v); s=lambda M:((M+M.T)**2).sum()/4
        return .25*(s(X)+s(Y))-(a@a+b@b+c@c+e@e)/8+.75*(a@b+c@e)+sg*6**.5/4*(ax(X)@(e-c)+ax(Y)@(a-b))
    I28=np.eye(28); quadm=lambda f:np.array([[(f(I28[i]+I28[j])-f(I28[i])-f(I28[j]))/2 for j in range(28)] for i in range(28)]); W=quadm(Vf); Wc=quadm(lambda v:Vf(v,-1))
    print('POTENTIAL: max |672 V - 672 x formula| over the 28x28 matrix: %.1e'%abs(V-672*W).max(),' largest entry %.0f, entries integer: %s'%(abs(V).max(),(V==np.round(V)).all()))
    TA=np.array(T); Th=np.einsum('imab,cab->imc',TT,TA,optimize=True)         # tr(X_M t^T): injective linear image of Theta_M^alpha
    rows=[]; mon=[(i,j) for i in range(28) for j in range(i,28)]; iu=np.triu_indices(133,1)
    for i,j in mon: L=Th[i].T@Om@Th[j]; L=L if i==j else L+Th[j].T@Om@Th[i]; rows.append(L[iu])
    R=np.array(rows).T; R=R[abs(R).sum(1)>0]; p=1000003; R=np.unique(np.round(R).astype(np.int64),axis=0); RF=R.astype(float); R=R%p
    def rk(M):
        M=M.copy()%p; r=0
        for c in range(M.shape[1]):
            nz=np.nonzero(M[r:,c])[0]
            if not len(nz): continue
            k=r+nz[0]; M[[r,k]]=M[[k,r]]; M[r]=M[r]*pow(int(M[r,c]),-1,p)%p; o=np.nonzero(M[:,c])[0]; o=o[o!=r]; M[o]=(M[o]-np.outer(M[o,c],M[r]))%p; r+=1
            if r==M.shape[0]: break
        return r,M[:r]
    r1,Rb=rk(R)
    def Qf(v):                            # all equations of (Q), rational after the factor sqrt3: a c, b d, a d, c b products carry 3; X a carries sqrt3 (divide)
        X,a,b,c,e,Y=split(v); r=3**.5; out=[]
        XX=np.outer(X.ravel(),Y.ravel()); out+=list((XX-XX.T)[np.triu_indices(9,1)])
        out+=list(np.cross(a,c))+list(np.cross(b,e))
        for M in (X,Y): out+=[*(M@a/r),*(M@c/r),*(M.T@b/r),*(M.T@e/r)]
        out+=list((np.outer(a,e)-np.outer(c,b)).ravel())+list(3*(X@Y-(np.outer(a,e)-a@e*np.eye(3))/3).ravel()); return np.array(out)
    qd=[Qf(I28[i]) for i in range(28)]; cols=[]
    for i,j in mon: cols.append(qd[i] if i==j else Qf(I28[i]+I28[j])-qd[i]-qd[j])
    Qm=np.array(cols).T; assert abs(Qm-np.round(Qm)).max()<1e-9; Qm=np.round(Qm).astype(np.int64)
    r2,_=rk(Qm); r3,_=rk(np.vstack([Rb,Qm%p])); r0=np.linalg.matrix_rank(RF)
    print('CONSTRAINT: rank of locality mod p',r1,' (floating point %d)'%r0,' rank of (Q)',r2,' rank of both together',r3)
    ok=(g is not None) and len(K)==28 and all(is912(t) for t in TT) and abs(V-672*W).max()<1e-9 and (V==np.round(V)).all() and r1==r2==r3==76
    ctl=abs(V-672*Wc).max()>1; print('control, sign of the last term of the potential reversed, differs:',ctl)
    print('RESULT ALL CHECKS PASSED' if ok and ctl else 'RESULT A CHECK DID NOT CLOSE'); sys.exit(0 if ok and ctl else 1)
