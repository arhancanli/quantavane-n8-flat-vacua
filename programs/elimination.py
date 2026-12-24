# An elimination in three unknowns K, M, l > 0, done in two ways (solving a linear equation; a resultant), for two signs sg.
# W1 = 1-2M+l M/K, W2 = M-2+l K, W1 = -sg K W2, C = W1^2/(12 M l K), 3C(lam p+r)+lam r+3p-2 lam p = 0 with lam = sg l, p = 1+M, r = l(K+M/K).
import sys, sympy as sp
K,M,l=sp.symbols('K M l',positive=True); ok=True
for sg in (-1,1):
    W1=1-2*M+l*M/K; W2=M-2+l*K; lam=sg*l; p=1+M; r=l*(K+M/K)
    E=(4*K**2*M+K**2-sg*6*K*M+M**2+4*M)**2; lin=(K+sg)*(K+sg*M)
    cond=lambda w:3*W1**2/(12*M*l*K)*(lam*p+r)+w*lam*r+3*p-2*lam*p
    so=sp.solve(sp.Eq(W1,-sg*K*W2),l); e=sp.factor(sp.together(cond(1).subs(l,so[0]))); want=lin*E/(4*M*(K**3+sg*M)**2)
    a=len(so)==1 and sp.simplify(e-want)==0; c=sp.simplify(sp.together(cond(-1).subs(l,so[0]))-want)!=0
    e1=sp.expand(sp.numer(sp.together(K*W2+sg*W1))); e2=sp.expand(sp.numer(sp.together(cond(1)))); R=sp.factor(sp.resultant(e1,e2,l)); q=sp.simplify(R/(K**4*lin*E)); b=q.is_number and q!=0
    print('sign',sg,'| l =',sp.factor(so[0]),'| condition =',e,'| as expected:',a,'| resultant =',R,'| as expected:',b,'| control with a wrong sign differs:',c); ok&=bool(a and b and c)
W1=l-1; s1=sp.factor(sp.expand(sp.simplify(3*W1**2/(12*l)*(-2*l+2*l)-2*l**2+6+4*l))); print('K = M = 1, sign -1:',s1); ok&=sp.expand(s1+2*(l-3)*(l+1))==0
di=sp.factor(sp.discriminant((4*M+1)*K**2-6*M*K+M**2+4*M,K)); print('discriminant of (4M+1)K^2-6MK+M^2+4M in K:',di); ok&=sp.expand(di+16*M*(M+1)**2)==0
print('RESULT ALL CHECKS PASSED' if ok else 'RESULT A CHECK DID NOT CLOSE'); sys.exit(0 if ok else 1)
