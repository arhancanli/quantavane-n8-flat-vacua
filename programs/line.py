# A family of embedding tensors B4 with parameters (A1,B1,A2,B2), relations A1 B2 = B1 A2 and A1^2+B1^2+A2^2+B2^2+12 A1 B2 = 0, moved along
# exp(phi n) with a non-compact generator n of E7(7). Computed: the potential and its 70 first derivatives as Laurent polynomials in
# e^phi whose coefficients are quadratic forms in the parameters, reduced with the two relations. Integers in floating point numbers, exact below 2^53.
# Control: the same with another generator, where the result must not vanish.
import sys
from sector import *
g=sl3()
def fambasis():
    a2,b2,c2,d2=tens(I3,O),tens(J3,O),tens(O,J3),tens(O,I3); X01=tens(O,u(7,7)); Y01=tens(u(6,6),O)
    X12=act(g[1,0],-act(g[1,2],X01)); Y12=act(g[1,0],-act(g[1,2],Y01))      # -[E12,E01] = E02, [E10,E02] = E12
    a0=act(g[0,2],a2); c0=act(g[0,2],c2)
    # X = cos Z, Y = -sin Z, a = r z1 cos e_0, c = r z1 sin e_0, b = -r z2 cos e_2, d = -r z2 sin e_2; tensors a = -r a', b = r b', c = r c', d = -r d'
    return [X01-a0, -Y01+c0, X12-b2, -Y12+d2]      # coefficients A1 = z1 cos, B1 = z1 sin, A2 = z2 cos, B2 = z2 sin
B4=fambasis()
bil=lambda A,C:(A*C).sum()+7*np.einsum('mpq,mqp->',A,C)
def nc(M): return M+M.T
def N33(i,k):                                      # i in 012, k in 345: four noncompact generators of type (3,3)
    i1,i2=[(1,2),(2,0),(0,1)][i]; k1,k2=[(4,5),(5,3),(3,4)][k-3]
    sg=lambda t:S4(tuple(sorted(t)))*par(t)
    return [nc(sl(u(i,k))),nc(sg((i1,i2,k1,k2))),nc(sg((i1,i2,k,6))),nc(sg((i1,i2,k,7)))]
def member(t,m): v=np.array([1,t,m,m*t]); v=v/np.sqrt(v@v); return np.tensordot(v,np.array(B4),1),v
def mroot(t,big=False): k=12*t/(1+t*t); return -(k+(1 if big else -1)*np.sqrt(max(k*k-4,0)))/2
cop=[N33(0,3)[r] for r in range(4)]
def red(Q):                               # Q[(i,j)] arrays, i<=j in order A1,B1,A2,B2 ; returns the remaining coefficients
    r=dict(Q); r[0,3]=r[0,3]+r.pop((1,2)); s=r.pop((0,0)); 
    for k in ((1,1),(2,2),(3,3)): r[k]=r[k]-s
    r[0,3]=r[0,3]-12*s; return max(float(abs(x).max()) for x in r.values())
def quad(f,U,W):                          # polar form over pairs of weights
    return {(i,j):f(U[i],W[j]) if i==j else f(U[i],W[j])+f(U[j],W[i]) for i in range(4) for j in range(i,4)}
NCg=[nc(x) for x in T if nc(x).any()]; NCm=np.array(NCg).reshape(len(NCg),-1)
def grad(A,C):                            # d/dn of bil(X,X) polarised: bil(act(n,A),C)+bil(act(n,C),A) for all generators n
    r=0
    for X,Y in ((A,C),(C,A)):
        G=np.einsum('mqr,mpr->pq',X,Y,optimize=True)-np.einsum('mpr,mpq->rq',X,Y,optimize=True)-np.einsum('npq,mpq->nm',X,Y,optimize=True)
        G=G+7*(np.einsum('mqr,mrp->pq',X,Y,optimize=True)-np.einsum('mqr,mrp->pq',Y,X,optimize=True)-np.einsum('npq,mqp->nm',X,Y,optimize=True)); r=r+G
    return NCm@r.ravel()
X0,_=member(.2,mroot(.2)); nt=NCg[5]; assert abs(grad(X0,X0)[5]-2*bil(act(nt,X0),X0))<1e-9; rnd=np.random.default_rng(0); pass
assert abs(grad(B4[0],B4[2])[7]-bil(act(NCg[7],B4[0]),B4[2])-bil(act(NCg[7],B4[2]),B4[0]))<1e-9
biggest={}
for sgn_ in (1,-1):
    n=(cop[1]+sgn_*cop[2])/2; ad=[act(n,b) for b in B4]; ad2=[act(n,b) for b in ad]
    if any(abs(act(n,b)-a).any() for a,b in zip(ad,ad2)): print('n sign',sgn_,'weights are not 0,+-1'); continue
    Wt={0:[b-a2 for b,a2 in zip(B4,ad2)],1:[(a2+a)/2 for a,a2 in zip(ad,ad2)],-1:[(a2-a)/2 for a,a2 in zip(ad,ad2)]}
    def total(f):                         # Laurent coefficients e^{k phi}, k = -2..2, reduced; max per k
        out={}
        for k in range(-2,3):
            S=None
            for a in (-1,0,1):
                b=k-a
                if abs(b)>1: continue
                q=quad(f,Wt[a],Wt[b]); S=q if S is None else {z:S[z]+q[z] for z in S}
            out[k]=S
        return out
    v=total(lambda A,C:np.array(bil(A,C))); print('n sign',sgn_,'| EXACT 672 V along the line, coefficient of e^{k phi}:',[red(v[k]) for k in v],end=' ')
    G=total(lambda A,C:grad(A,C)/2); print('| 672 dV (all 70 directions):',[red(G[k]) for k in G]); 
    biggest[sgn_]=max([red(v[k]) for k in v]+[red(G[k]) for k in G])
ok=biggest.get(1)==0 and biggest.get(-1,0)>0
print('largest coefficient:',biggest); print('RESULT ALL CHECKS PASSED' if ok else 'RESULT A CHECK DID NOT CLOSE'); sys.exit(0 if ok else 1)
