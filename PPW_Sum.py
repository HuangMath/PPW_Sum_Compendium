"""Exact comparison for the Dirichlet eigenvalue sum.
Run with Python 3.11 or later, NumPy, and the path of a new directory.
The directory retains the modules, coefficient tables and verification output.
"""
import argparse
from pathlib import Path
import subprocess
import sys

def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    root=parser.parse_args().directory.resolve()
    root.mkdir()
    for filename,source in modules.items():
        (root/filename).write_text(source,encoding="utf-8")
    subprocess.run([sys.executable,"-Bu",str(root/"run.py")],cwd=root,check=True)

modules={}

modules['angle.py']=r'''"""Certified bounds from linear interpolation on a uniform grid."""
from functools import lru_cache
from math import comb
import numpy as np

@lru_cache(None)
def samples(d, N):
    return np.array([[comb(d,k)*i**k*(N-i)**(d-k) for k in range(d+1)]
                     for i in range(N+1)], dtype=object)

def enclosure(p, N, sign):
    """Grid values plus sign times the interpolation error, in units 1/(8*N**d)."""
    d = len(p)-1
    assert d >= 2 and all(type(x) is int for x in p)
    curvature = d*(d-1)*max(abs(a-2*b+c) for a,b,c in zip(p,p[1:],p[2:]))
    t = 8*(samples(d,N) @ np.asarray(p, dtype=object)) + sign * curvature * N**(d-2)
    assert all(type(x) is int for x in t)
    return t

def positive(v, obj, stats):
    st = stats['angle']
    if obj is None:
        st['single'] += 1
        return min(v)>0
    h, D, W = obj
    d = len(v)-1
    assert d in (12,14) and len(h)==5 and len(D)==len(W)==7 and min(h+D)>0
    for k in range(12):
        N = 1 << k
        lower = enclosure(D,N,-1)
        if min(lower)<=0:
            continue
        # p/q is an upper bound for the positive part of W/D.
        p, q = 0, 1
        for a,b in zip(enclosure(W,N,1),lower):
            if a*q > b*p:
                p, q = a,b
        margin = q*enclosure(v,N,-1) - p*N**(d-4)*enclosure(h,N,1)
        assert all(type(x) is int for x in margin)
        if min(margin)>0:
            st[k] += 1
            return True
    return False

'''

modules['arithmetic.py']=r'''from math import isqrt
from fractions import Fraction as F
import sys
import numpy as np
if not __debug__:raise SystemExit('Run without -O')
B=D=10**32
K=64
def rd(n,d=D):
    return (2*n+d)//(2*d)




def ceildiv(x,y):
    return -(-x//y)

def flip(a):
    return np.concatenate((a[:0:-1],2*a[:1],a[1:]),axis=0)

def reflect(a):
    return flip(flip(a).T).T

def norm(a):
    return int(np.abs(a).sum())

def trim(a):
    r,c=np.nonzero(a)
    if not len(r):return np.zeros((1,1),object)
    return a[:int(r.max())+1,:int(c.max())+1]

def smallconv(a,b):
    if a.size>b.size:a,b=b,a
    n,m=(a.shape[0]+b.shape[0]-1,a.shape[1]+b.shape[1]-1)
    out=np.zeros((n,m),object)
    for (i,j),v in np.ndenumerate(a):
        if v:out[i:i+b.shape[0],j:j+b.shape[1]]+=v*b
    return out[n//2:,m//2:].copy()

def conv(a,b):
    if min(a.size,b.size)<64:return smallconv(a,b)
    n,m=map(lambda x,y:x+y-1,a.shape,b.shape)
    i,j=n//2,m//2
    w=(1+(norm(a)*norm(b)).bit_length()+7)//8
    c=1<<(8*w-1)
    def pack(p):
        # Encode signed rows in base 2^(8w), with half a digit bias.
        gap=bytes(w*(m-p.shape[1]))
        val=gap.join(b''.join((x+c).to_bytes(w,'little') for x in row) for row in p)
        bias=gap.join([c.to_bytes(w,'little')*p.shape[1]]*p.shape[0])
        return int.from_bytes(val,'little')-int.from_bytes(bias,'little')
    val=(pack(a)*pack(b))+int.from_bytes(c.to_bytes(w,'little')*(m*n),'little')
    s=val.to_bytes(w*m*n,'little')
    return np.array([[int.from_bytes(s[k:k+w],'little')-c for k in range((m*r+j)*w,m*(r+1)*w,w)]for r in range(i,n)],object)

def make(v):
    if isinstance(v,P):return v
    assert isinstance(v,int)
    return P(np.array([[v*B]],object))

class P:
    def __init__(self,a,e=0):
        assert a.dtype==object and isinstance(e,int) and e>=0
        if max(a.shape)>K:
            p=a[:K,:K].copy()
            e+=norm(a)-norm(p);a=p
        self.a=trim(a);self.e=int(e)
        self.n=norm(self.a)
    def upper(self):return F(self.n+self.e,B)
    def lower(self):return F(2*self.a[0,0]-self.n-self.e,B)
    def __neg__(self):
        return P(-self.a,self.e)
    def __add__(self,y):
        y=make(y)
        out=np.zeros(tuple(map(max,zip(self.a.shape,y.a.shape))),object)
        for p in (self.a,y.a):out[:p.shape[0],:p.shape[1]]+=p
        return P(out,self.e+y.e)
    __radd__=__add__
    def __sub__(self,y):return self+-y
    def __rsub__(self,y):return -self+y
    def __truediv__(self,n):
        assert isinstance(n,int) and n>0
        p=(self.a+n//2)//n
        return P(p,ceildiv(self.e+norm(p*n-self.a),n))
    def __mul__(self,y):
        if isinstance(y,int):return P(self.a*y,self.e*abs(y))
        assert isinstance(y,P)
        a=conv(reflect(self.a),reflect(y.a))
        a[1:,:]*=2
        a[:,1:]*=2
        p=(a+8*B)//(16*B)
        e=ceildiv(16*(self.e*(y.n+y.e)+self.n*y.e)+norm(a-p*(16*B)),16*B)
        return P(p,e)
    __rmul__=__mul__
    def __pow__(self,k):
        assert isinstance(k,int) and k>0
        if k==1:return self
        w=self**(k//2)
        return w*w if k%2==0 else self*(w*w)
    def dz(self):
        assert self.e==0
        a=self.a
        b=np.zeros_like(a)
        for j in range(1,a.shape[1]):
            b[:,j-1::-2]+=(4*j)*a[:,j,None]
        b[:,0]//=2
        return P(b)
    def edge(self,z):
        assert z in (0,1)
        a=self.a.copy()
        if not z:a[:,1::2]*=-1
        return P(a.sum(axis=1,keepdims=True),self.e)

'''

modules['bounds.py']=r'''"""Spectral parameters and the two polynomials in (x,5s)."""
import numpy as np
from fractions import Fraction as F
from math import comb,gcd,lcm,ceil
from pathlib import Path
import json
import arithmetic as V
from finite import inputs,inv

def finite_rows(data):
    V.K=32
    eps=F(1,10**22)
    for n in range(2,125):
        # The fourth branch in inputs is selected by the argument 5.
        # The isolated evaluation at n=5 is obtained by the same bisection.
        lam,L,M=inputs(data,n,edge=True,single=True)
        m=F(1,n)
        a=V.make(n*n)/4+2*n-12*L
        C=V.make(n+5)-12*(M-L)
        assert 0<a.lower()-eps and a.upper()+eps<5000
        assert n+5<C.lower()-2*eps and C.upper()+2*eps<150
        R=4*(a.upper()+eps)/(n*(C.lower()-2*eps))
        assert R<F(3,2)
        s=(1-lam*lam)*inv(2*lam,2)
        q=(5*s-1)*inv(1+3*s,2)
        c=s*s*(14-3*q-7*q*q)/6
        lo=c.lower()
        assert 0<lo and c.upper()<1
        A=n+1+F(n+4,n-1)
        B=(n+1)*R+2
        if n==2:
            d=(1+lo)/(2*(1+lo/4))
        else:
            u=F(7,5)-F(9,50*n)
            U=(B*B/(4*(n+1))+R-1)/(n+4)+F(100001,10**9)
            assert U<F(49,100) and U<u*u-1
            d=u*u*(1+lo*(u*u-1))/(1+lo*U)-1
        assert d>B/(2*A) and A*d*d-B*d-R+1>0
    print('Finite axis bounds: 123 rows')

class Poly:
    def __init__(self,a,d=1):
        if isinstance(a,int):a=np.array([[a]],object)
        self.a=V.trim(a)
        self.d=d
    def __add__(self,q):
        if isinstance(q,int):q=Poly(q)
        d=lcm(self.d,q.d)
        a=np.zeros(tuple(map(max,self.a.shape,q.a.shape)),object)
        for p in (self,q):
            i,j=p.a.shape
            a[:i,:j]+=p.a*(d//p.d)
        return Poly(a,d)
    __radd__=__add__
    def __neg__(self):return Poly(-self.a,self.d)
    def __sub__(self,q):return self+-q
    def __rsub__(self,q):return -self+q
    def __mul__(self,q):
        if isinstance(q,int):return Poly(self.a*q,self.d)
        a,b=self.a,q.a
        if a.size>b.size:a,b=b,a
        c=np.zeros(tuple(i+j-1 for i,j in zip(a.shape,b.shape)),object)
        m,n=b.shape
        for (i,j),v in np.ndenumerate(a):
            if v:c[i:i+m,j:j+n]+=v*b
        return Poly(c,self.d*q.d)
    __rmul__=__mul__
    def __truediv__(self,i):return Poly(self.a,self.d*i)
    def dx(self):
        return Poly(self.a[1:]*np.arange(1,len(self.a),dtype=object)[:,None],self.d)
    def edge(self):return Poly(self.a.sum(axis=0,keepdims=True),self.d)
    def cheb(self):
        def mat(n):
            return np.array([[(1+int(j>0))*4**(n-i-1)*comb(2*i,i-j) if j<=i else 0 for i in range(n)]for j in range(n)],object)
        n,m=self.a.shape
        return mat(n)@self.a@mat(m).T,self.d*4**(n+m-2)
    def check(self,k,lim):
        pieces=[np.zeros_like(self.a) for _ in range(k+1)]
        for (i,j),v in np.ndenumerate(self.a):
            if v:
                l=min(k,j)
                assert i+l>=k and i<=98
                pieces[l][i+l-k,j-l]=v
        bound=F(0)
        for l,a in enumerate(pieces):
            p,d=Poly(a,self.d).cheb()
            bound+=F(abs(p).sum(),d)*F(61,20)**l
        print('Residual',self.a.shape,ceil(10**15*bound))
        assert bound<lim

def high_rows(raw):
    def matrix(n):
        a=np.zeros((n,n),object)
        a[0,0]=1
        a[1,:2]=[-1,2]
        for i in range(2,n):
            a[i]=-2*a[i-1]-a[i-2]
            a[i,1:]+=4*a[i-1,:-1]
        return a
    def table(t):
        p=np.array(t,object)
        if len(p.shape)==1:p=p[:,None]
        a,b=p.shape
        return Poly(matrix(a).T@p@(matrix(b) if b>1 else np.ones((1,1),object)),10**15)
    x=Poly(np.array([[0],[1]],object))
    s=Poly(np.array([[0,1]],object),5)
    v=1-x
    d=2-x
    A=x*x-4*s*s*v
    def full(k,a,b,*c):
        z=(2+x)*k/8+x*x*table(a)+x*s*table(b)+s*s*table(c)
        p,r=z.cheb()
        print('Chebyshev bounds',k,p[0,0]*400*10**15//r,abs(p).sum()*400*10**15//r)
        if k==1:
            assert z.a.shape[0]<=32 and 1000*p[0,0]>234*r
            assert 1000*abs(p).sum()<322*r
        else:assert 2*p[0,0]>abs(p).sum() and 4*abs(p).sum()<3*r
        return z
    p=full(1,*raw[0])
    q=full(2,*raw[1])
    h=x+8*s*v*p
    k=x+4*s*v*q
    I=8*s+24*p.edge()
    E=6*(s+q.edge())
    b=8*x*A*(p-x*v*p.dx())+16*d*A*h*p+4*d*v*(1-16*v*p*p)-(I-8*s)*d*h*h
    t=d*h*(k*(6*s*x+4*x*x*q)+(s-E)*k*k)+A*h*(2*x*(q-x*v*q.dx())-s*d)+4*v*d*k*(1-8*v*p*q)
    assert len(b.a)<=67
    b.check(2,F(11,10**12))
    t.check(3,F(66,10**12))
    J=E-s
    def interval(z):
        a,r=z.cheb()
        return F(2*a[0,0]-abs(a).sum(),r),F(abs(a).sum(),r)
    assert 5<interval(I)[0] and interval(I)[1]<6
    assert interval(J)[1]<4
    a,r=J.cheb()
    u,v,w=a[0,:3]
    assert w>0 and F(u-w-abs(a[0,3:]).sum(),r)-F(v*v,8*w*r)>F(3871,1000)
    assert interval((2-14*s/5)*(1+s*s*J)-I+J)[0]>F(1,50)
    print('High-dimensional endpoints')

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    high_rows(json.loads((root/'high_ball.json').read_text()))
    finite_rows(np.load(root/'finite_input.npy',allow_pickle=True))
'''

modules['common.py']=r'''import numpy as np
if not __debug__:raise SystemExit('Run without -O')

def solve(M,B):
    n=len(M)
    assert type(B) is int and B>0 and n>0
    assert M.shape==(n,n+1) and M.dtype==object and all(type(x) is int for x in M.flat)
    M=M.copy()
    def rd(a,d):return (a+d//2)//d
    for k in range(n):
        j=k+int(abs(M[k:,k]).argmax())
        M[[k,j]]=M[[j,k]]
        if M[k,k]<0:M[k]*=-1
        assert type(M[k,k]) is int and M[k,k]>0
        M[k,k+1:]=rd(B*M[k,k+1:],M[k,k])
        M[k+1:,k+1:]-=rd(M[k+1:,k,None]*M[k,None,k+1:],B)
    assert M.dtype==object and all(type(x) is int for x in M.flat)
    s=np.zeros(n,object)
    for k in reversed(range(n)):
        s[k]=M[k,-1]-rd(M[k,k+1:n]@s[k+1:],B)
        assert type(s[k]) is int
    return s
'''

modules['finite.py']=r'''from math import comb
from fractions import Fraction as F
import numpy as np
import arithmetic as V
P,make,up,rd=V.P,V.make,V.ceildiv,V.rd
B=10**32
def err(x,e):
    return P(x.a,x.e+up(e.numerator*B,e.denominator))

def inv(a,den=1):
    z=make(1)/den
    for i in range(14):
        r=1-a*z
        if i>=4 and r.n<B//10**21:break
        z=P((z+z*r).a)
    w=1-a*z
    assert w.n+w.e<B
    return P(z.a,up((w.n+w.e)*z.n,B-w.n-w.e))

class A:
    def __init__(self,*x):self.b=list(map(make,x))
    def elevate(self,n):
        v=self.b
        for k in range(len(v),n+1):
            v=[v[0]]+[(i*v[i-1]+(k-i)*v[i])/k for i in range(1,k)]+[v[-1]]
        return v
    def __add__(x,y):
        if not isinstance(y,A):return A(*[p+y for p in x.b])
        n=max(len(x.b),len(y.b))-1
        return A(*[u+v for u,v in zip(x.elevate(n),y.elevate(n))])
    __radd__=__add__
    def __neg__(x):return A(*[-p for p in x.b])
    def __sub__(x,y):return x+-y
    def __rsub__(x,y):return -x+y
    def __mul__(x,y):
        if not isinstance(y,A):return A(*[p*y for p in x.b])
        m,n=len(x.b)-1,len(y.b)-1
        v=[make(0)]*(m+n+1)
        for i,a in enumerate(x.b):
            for j,b in enumerate(y.b):
                v[i+j]=v[i+j]+(comb(m,i)*comb(n,j))*(a*b)
        return A(*[u/comb(m+n,k)for k,u in enumerate(v)])
    __rmul__=__mul__
    def __truediv__(x,k):return A(*[p/k for p in x.b])
    def half(x):
        u=x.elevate(6)
        l=[u[0]];r=[u[-1]]
        for _ in range(6):
            u=[(p+q)/2 for p,q in zip(u,u[1:])]
            l.append(u[0]);r.append(u[-1])
        return l+r[-2::-1]

def integ(p):
    a=p.a
    b=np.zeros_like(a)
    r=np.zeros(a.shape[0],object)
    defect=0
    for i in range(a.shape[1]-1,-1,-1):
        w=a[:,i]-(2 if i else 1)*r
        b[:,i]=(w+(i+2)//2)//(i+2)
        r+=i*b[:,i]
        defect+=V.norm(w-(i+2)*b[:,i])
    return P(b,up(p.e+defect,2))

def expand(l,z,sig):
    D=1-l*l+l*l*z
    g=D+l*l*z
    b=integ(D*g*sig)
    w=D/2+z*b
    t=z*D
    a=z*w
    e=make(1)
    for i in range(22,2,-1):e=1+(a*e)/i
    p=b+w*w*(e/2)
    f=1+t/2+z*z*p
    return p,f

def inputs(raw,k,edge=False,single=False):
    assert raw.shape==(3,64,64) and raw.dtype==object
    c=raw
    if k==5 and not single:
        X=P(np.array([[0],[B]],object))
        l=(6968+1232*X)/10000
        d=np.zeros((64,64),object)
        d[0,0]=1;d[1,:2]=[117,308]
        for i in range(1,63):
            y=d[i]
            d[i+1]=234*y-425**2*d[i-1]
            d[i+1,1:]+=308*y[:-1];d[i+1,:-1]+=308*y[1:]
            d[i+1,1]+=308*y[0]
        for i in range(64):d[i]*=425**(63-i)
        H=425**63
        def select(u):
            y=d.T@u
            q=rd(y,H)
            return P(q,up(V.norm(y-H*q),H))
    else:
        T=10**34
        a,b=-T,T
        while b-a>1:
            i=(a+b)//2
            u,v=65*T+17*i,100*T
            if (2*u*v)**3<=k*(v*v-u*u)**3:a=i
            else:b=i
        X=P(np.array([[a//100]],object),2)
        l=(65+17*X)/100
        p=[1,a]
        for i in range(2,64):p.append(2*a*p[-1]-T*T*p[-2])
        p=np.array([q*T**(63-i)for i,q in enumerate(p)],object)
        H=T**63
        def select(u):
            y=p@u
            q=rd(y,H)
            return P(q[None,:],up(V.norm(y-H*q),H)+up(63**2*V.norm(u),T))
    L,L2,Hbar=map(select,c)
    if edge:return l,L.edge(0),L2.edge(0)
    z=(1+P(np.array([[0,B]],object)))/2
    f,_=expand(l,z,L2-L)
    phi=f*inv(1-l*l+l*l*z)**2
    return l,L,L2,phi,Hbar

params=[[-179, 0, 193, -118, 1000], [1006, -340, -596, 291, 500], [-123, -210, 298, -149, 500], [0, -19500, -1500, 0, 113460], [-5472, 30000, -38304, 0, 113460], [53900, -66500, 0, 12600, 113460], [-14175, 30984, 2100, 4200, 113460], [112536, -72210, 14442, -29400, 113460], [-5472, 18642, -5472, 1824, 113460], [57768, -136500, 28884, 0, 113460]]

def setup(data,dim):
    l,L,L2,phi,H=inputs(data,dim)
    X=P(np.array([[0],[B]],object));Y=P(np.array([[0,B]],object))
    one=make(1)
    z=(1+Y)/2
    s=(1-l*l)*inv(2*l,2);ss=s*s;m=s*ss
    iv=inv(s);iv2=iv*iv;n=iv*iv2
    t=z*(1-l*l+l*l*z);r=1-t
    T=s+l*z;Ig=inv(1+T,2);Iv=inv(T)**2
    q=(5*s-1)*inv(1+3*s,2)
    de,d2,d3,d4,d5,d6,d7,d8,d10,d11=[(a+b*q+c*(2*q*q-1)+d*(4*q**3-3*q))/denom for a,b,c,d,denom in params]
    de=ss*(-179+193*(2*q*q-1)-118*(4*q**3-3*q))/1000;c=ss*(14-3*q-7*q*q)/6
    al=ss*(53*one/54-(2-q+7*q*q)/12)
    az=inv(1+80*ss,64 if dim<5 else 20);bz=inv(1+180*ss,128 if dim<5 else 40)/40
    uz=az*t;qz=(1-uz)*(1-7*uz+8*uz*uz)
    ze=(1+9*qz*qz)*bz;ze1=18*qz*(-8+30*uz-24*uz*uz)*az*bz
    eps=F(1,10**16)
    sig=L2-L
    am2=one/4+2*m-12*m*m*L.edge(0)
    cm=1+m*(5-12*sig.edge(0))
    R0=4*am2*inv(cm,3)
    U=err(((1+m)*R0**2/4+2*m*R0+m*m*inv(1+m)-m)*inv(1+4*m,2 if dim<5 else 1)+1000000005*one/10**13,F(51,10**14))
    lg=n/4+t*L;lg2=(n+2)/4+t*L2
    f=1+t/2+t*t*phi;fp=err(-f*(one/2+t*sig),eps)
    G=1-r*(one/4+(2+t)*phi+t*t*phi*phi)
    Z0=2*t*G*lg+f*f*(1-2*r*sig)
    A0=err(-2*G-Z0,eps)
    mrB=err(2*(lg-r*f*f*lg2+t*G)+cm-(n*am2+cm)*t*t*G,eps)
    eta=err(H+2*Z0-r*n*t*G*ze/2,eps)
    cm=err(cm,eps);am=err(n*am2,eps)
    lg=err(lg,eps);G=err(G,eps);f=err(f,eps)
    R=ss*r*Iv
    Rd=-ss*t*Iv*(1+r*Iv);Td=t*T*Iv/2
    Gd=-A0-4*G-2*t*lg*G
    sh=1+n*t*t*G*Ig*Ig/4
    shd=n*t*t*Ig*Ig*(2*G+Gd-2*G*Ig*Td)/4
    ah=iv+n*T*t*G*Ig/2
    ahd=n*t*Ig*(Td*G*Ig+T*(G+Gd))/2
    ms=d4+R*(d5+(2*R-1)*d6);ys=d7+R*d8;os=d10+R*d11
    Z=sh*ms;xi=ah*ys;om=sh*os
    Zd=shd*ms+sh*Rd*(d5+(4*R-1)*d6)
    xid=ahd*ys+ah*Rd*d8;omd=shd*os+sh*Rd*d11
    DZ=-2*Zd-(6+4*t*lg)*Z
    K0=-r*ze*t*A0+(r*ze1-n*ze/2)*t*t*G
    p0=-ze*(2*A0+n*t*G/2+eta)+2*t*G*ze1
    gam0=(-ze*(2*A0+eta)+2*t*G*ze1)*iv2
    gam2=-ze*ze*n*t*r*G*iv2/4
    if dim==2:U=one/4
    Vu=U-m*inv(1-m)
    print("finite section",dim,"U and difference",U.lower()*10**6//1,Vu.lower()*10**6//1,flush=True)
    assert U.lower()>=F(1,4) if dim<5 else U.lower()>F(1,4) and Vu.lower()>F(18,100)
    u=A(7*one/10,49*one/40) if dim==2 else A(0,(70-9*m)/50)
    j=u*u;e=j-1;e2=e*e;M=1+u;M2=M*M
    h=e2*(m*inv(1-m))
    W=e*om+xi
    DW=-2*(e*omd+xid)-W*(6+4*t*lg)
    nu=(M*d3+d2)*ss
    dh=M*al+(u-1)*nu;xj=1+(u-1)*dh
    fj=xj+u*(f-1);Hj=1+e*c;gn=dh+f-1;bn=nu-(f-1)/2;k0=al+(f-1)/2
    d1=2*mrB+r*(4*m*fp*(al-one/2)-cm*((1+c)*f*f+2*(al-one/2)*f))
    dd=M2*mrB+((u+one/2-M2)*f+(j+u+1)*gn+bn)*(4*m*fp*r)-(Hj*gn*gn+2*(bn+M*gn*c)*f)*(cm*r)
    tn=j*(gn*gn+2*bn*f+M2*(t*Z))
    F0=(-j*W*(ze*r)+p0)*iv2
    F2=(-(j*Z+A0+eta)*ze+t*G*ze1)*iv2
    gam=j*j*gam2+gam0
    rs0=(j*DW*m-Hj*fj*fj*(cm*de))*(r*G)+2*e*(e*Z+eta)*W*(m*r)+(t*A0+t*xi+am*t*t*G*(c+de)+2*f*k0+t*eta+K0)*G
    rs1=W*W*(m*r)+(t*om+am*t*t*G*c*de)*G
    rs2=(dd-M2*d1+j*M2*(m*r*DZ))*G+M2*(e*Z+eta)*(e*Z+eta)*(m*r)+M2*(j*(ze*t*t*G)+K0)*(r*G)
    N0=gam*rs0+e2*F0*F2*(ss*r*t*G/2)
    N1=gam*((t*om+am*t*t*G*c*de)*G)+W*W*(gam0*m*r)+(-j*W*(2*ze*r)+p0)*(p0*t*G*iv2/4)
    N2=gam*(rs2+tn*(m*G))+M2*e2*F2*F2*(ss*r*r*t*G/4)
    dd=(u-1)*(u-1)
    A1=M2*(N0+h*N1)*(m*m)+N2*(m*(1-m))
    A2=(N0*U+dd*N2)*m
    A3=A2+N1*(m*U*U)
    ep=j*(dh*dh+2*nu)+M2*(2*al)
    E1=1-(1+h*de)*Hj*xj*xj*cm+dd*ep*m
    E2=1-Hj*xj*xj*(cm*(1+de*U))+dd*ep*m
    b=u.b[-1]
    return [A1,A2,A3],tn,M2,[E1,E2],ep,[b,m,U,G,gam0,gam2]
'''

modules['high.py']=r'''from pathlib import Path
import sys,json
import numpy as np
import arithmetic as V
from subdivision import positive_denominator
from finite import A,params
if not __debug__:raise SystemExit('Keep assertions enabled')
HERE=Path(__file__).resolve().parent
B=V.B=V.D=1<<50
V.K=32
P,make,up=V.P,V.make,V.ceildiv

def norm(x):return x.n+x.e
def fixed(a,b):return make(a)/b
def pay(x,b):return P(x.a,x.e+up(B*b,10**9))
def root(a):
    z=make(1);x=P(a.a)
    for i in range(10):
        w=1-x*z*z
        if i>=4 and norm(w)<B//10**9:break
        z=P((z+z*w/2).a)
    f=P((x*z).a)
    den=2*f.a[0,0]-f.n
    assert den>0
    return P(f.a,up(norm(f*f-a)*B,den))

def inv(a,start=0,lower=0):
    z=fixed(1,start)if start else fixed(B,norm(a))
    x=P(a.a)
    for i in range(12):
        r=1-x*z
        if i>=4 and norm(r)<B//10**9:break
        z=P((z+z*r).a)
    e=norm(1-a*z)
    if lower:return P(z.a,up(e*B,lower))
    assert e<B
    return P(z.a,up(e*z.n,B-e))

def axis(j):
    a=np.array([[B//2,B//2]],object)
    return P(a if j else a.T)

def cpoly(v,m):
    # On the actual parameter set only, |v|<=1 and |U_j(v)|<=j+1.
    z=[make(1),v]
    for _ in range(2,m):
        r=2*v*P(z[-1].a)-P(z[-2].a)
        z.append(P(r.a,2*z[-1].e-z[-2].e+r.e))
        assert z[-1].e>=z[-2].e
    return z

def inner(row,p,den=10**15):
    assert len(row)<=len(p)
    return sum((p[i]*c/den for i,c in enumerate(row)if c),make(0))

def expr(rows,p,q,den=10**15):
    assert len(rows)<=len(p)
    return sum((p[i]*inner(row,q,den)for i,row in enumerate(rows)),make(0))

def rawball(balls,x,s,h):
    X=cpoly(2*x-1,32);Z=cpoly(10*s-1,14);H=cpoly(2*h-1,24)
    D=[make(0),make(1)]
    for i in range(2,32):D.append(D[-2]+2*X[i-1])
    out=[];roots=[]
    for j,tab in enumerate(balls[:2],1):
        c,d,*w=tab
        a=inner(c,X);b=inner(d,X)
        p=j*(fixed(1,4)+x/8)+x*x*a+x*s*b+s*s*expr(w,X,Z)
        da=inner([2*i*t for i,t in enumerate(c)],D)
        db=inner([2*i*t for i,t in enumerate(d)],D)
        dw=expr([[2*i*t for t in row]for i,row in enumerate(w)],D,Z)
        dx=fixed(j,8)+2*x*a+x*x*da+s*b+x*s*db+s*s*dw
        out.extend((p,-x*dx))
        ones=[make(1)]*32
        roots.append(fixed(3*j,8)+inner(c,ones)+s*inner(d,ones)+s*s*expr(w,ones,Z))
    return out+[1+s*s*(8*s+24*roots[0]),1+s*s*(5*s+6*roots[1]),expr(balls[2],X,H)]

def wpoly(chart,a,b,der=False):
    A0=cpoly(2*a-1,24);B0=cpoly(2*b-1,24)
    def value(tab):return expr(tab,A0,B0,10**9)
    W=value(chart)
    if not der:return W
    # Differentiate the unscaled integer table; dz uses no division with remainder.
    C=np.array(chart,object)
    assert C.shape==(24,24)
    return W,value(P(C.T).dz().a.T.tolist()),value(P(C).dz().a.tolist())

def jumps(charts):
    y=axis(0);tau=root(fixed(2,3));one=make(1)
    J21=(wpoly(charts[1],y,one)-wpoly(charts[0],y,one))*2/3
    J13=(wpoly(charts[0],one,y)-wpoly(charts[2],(1-tau)*2500/459,6*tau*y/5))*2/3
    print('jumps',*(up(norm(z)*10**9,B)for z in [J21,J13]))

def dump(u):
    i,j=np.nonzero(u.a)
    print(u.e,len(i),*(v for x,y in zip(i,j)for v in (x,y,u.a[x,y])))

def generate(mode,box,i,j,balls,charts):
    assert mode in (0,1,2)and box in (1,2,3)and i in (0,1)and j in (0,1)
    A0=(i+axis(0))/2;B0=(j+axis(1))/2
    if box==1:
        vh=fixed(2,3);v=A0*vh;x=1-v;s=A0*B0/5;zh=B0*inv(5*x);z=A0*zh
    if box==2:
        vh=2*B0/3;v=A0*vh;x=1-v;s=A0/5;zh=inv(5*x);z=A0*zh
    if box==3:
        tau=1-A0*459/2500;v=tau*tau;vh=v;x=1-v;z=B0*inv(2*tau);zh=z;s=x*z
    gs=2-x;Gs=1+z*gs;ss=s*s;t=4*z*z*v;r=1-t
    h=40*z*inv(33-25*x)
    raw=rawball(balls,x,s,h)
    print('ball',box,'errs',*(p.e for p in raw),file=sys.stderr)
    p,dp,q,dq,di,gi,K=raw
    H0=1+8*z*v*p
    ar=-x*x*x/2+4*v*v*p*inv(H0,2)
    bb=x*x*x/8+v*v*(p+v*dp)*inv(gs*H0*H0,8)
    yf=inv(1+4*z*v*q,2)
    t0=4*(q+z)*yf
    t1=z*yf+r*(q+v*dq)*yf*yf*inv(gs)
    # The nominal ratio is used only for V_*.
    ratio=di*inv(gi)
    fine=200 if mode==2 else 1
    ar,bb,di,gi=[pay(a,fine)for a in (ar,bb,di,gi)]
    yf,t0,xt,kg=[pay(a,200)for a in (yf,t0,x*t1,K)]
    fk=1-4*z*v*kg;f2=1+t*fk;ff=root(f2)
    h0=16*(z+r*kg);h1=f2*t0
    h26=x*x*x*x*x*(f2*xt+x*z*z*v*yf*h1)
    b0=h0*ar-x*x*x*h1
    bc=x*x*x*h0*bb-h26
    b1=x*x*x*ar*h1+bc
    par=(5*s-1)*inv(1+3*s)
    alpha=fixed(53,54)-(2-par+7*par*par)/12
    c=(14-3*par-7*par*par)/6
    rh=4*v*fk*inv(1+ff);k=x*x*alpha+rh/2
    ly=x*x*x*x*x*x*z*yf
    le=ly*r*yf*f2
    lj=2*ly*(2*f2+(ss*alpha-fixed(1,2))*ff)+gi*x*x*x*(x*x*c*f2+2*ff*k)
    gamma=inv(1+80*ss,4);amp=inv(1+180*ss,8)/40
    ut=t*gamma;qp=(1-ut)*(1-7*ut+8*ut*ut)
    ze=(1+9*qp*qp)*amp;zt=18*qp*(-8+30*ut-24*ut*ut)*gamma*amp
    change=4*ze*z*v*v*b0+r*x*x*x*z*zt*v*v*h0-2*ze*v*v*v*h0-ze*x*x*x*z*v*v*h0
    J=2*le-lj-2*(1+ze)*bc+2*ze*ar*(b0-x*x*x*h1)-change-2*x*x*x*z*z*v*zt*b0
    C2=zh*x*x*x*inv(2*gs);C1=vh-2*zh*ar+C2*(5-4*x)
    if mode<2:
        for item in (C1,C2,J):dump(item)
        if mode==0:return
    W,Wa,Wb=wpoly(charts[box-1],A0,B0,True)
    if box==1:vd=x*(A0*Wa-B0*Wb-W)
    if box==2:vd=x*B0*Wb
    if box==3:vd=(v+x/2)*B0*Wb-x*tau*Wa*1250/459
    bound=up(norm(C1*W+C2*vd-J)*10**9,B)
    print('residual',str(box)+str(i)+str(j),bound,file=sys.stderr)
    assert bound<=100000
    if mode==1:return
    de,d2,d3,d4,d5,d6,d7,d8,d10,d11=[(a+b*par+c2*(2*par*par-1)+d*(4*par*par*par-3*par))/den for a,b,c2,d,den in params]
    m=s*ss
    Vstar=(((1+m)*ratio+2*m)*((1+m)*ratio+2*m)*inv(4*(1+m))+m*(ratio-1))*inv(1+4*m)+fixed(1,10**6)
    vr=inv(Vstar)
    Xv=pay(vh*W,9000)
    U=pay(zh*W-(1-ze)*b0,9000)
    a0=Xv+change
    a2=a0+2*b1-h0*ar*ar-le+lj
    zdiv=18*qp*(-8+30*ut-24*ut*ut)*gamma*inv(1+9*qp*qp,8,B)
    q0=b0-zdiv*x*x*x*z*z*v*h0
    P0=-2*q0-U
    rad=r*x*x*inv(gs*gs);XX=2*rad-1;xd=-8*v*(1+ss)*x*x*inv(gs*gs*gs)
    Ig=inv(Gs*Gs);Iy=inv(2*Gs)
    AM=4*x*x*x+v*v*h0*Ig
    AY=4*x*x+gs*v*h0*Iy
    AMd=-12*x*x*x*v+v*v*(4*gs*h1-3*v*h0)*Ig-4*v*v*v*z*h0*inv(Gs*Gs*Gs)
    AYd=-8*x*x*v+v*(x*v*h0+gs*(4*gs*h1-(x+3*v)*h0))*Iy-v*v*gs*z*h0*Ig
    ms=d4+rad*(d5+XX*d6);ys=d7+rad*d8;os=d10+rad*d11
    mm=AM*ms;ym=AY*ys;om=AM*os
    md=AMd*ms+AM*xd*((d5+XX*d6)/2+rad*d6)
    yd=AYd*ys+AY*xd*d8/2;od=AMd*os+AM*xd*d11/2
    # Angular Bernstein coefficients, with scalar products on the right.
    u=A(0,fixed(99,70));j=u*u;e=j-1;Au=1+u;AA=Au*Au
    Z=e*z*om+ym;Zd=e*z*(v*om+od)+yd;S=e*z*mm+U
    num=Au*d3+d2;Gj=(Au*alpha+(u-1)*num)*(x*x)+rh
    bj=num*(x*x)-rh/2;fj0=(u-1)*z*z*Gj+ff;Hj=e*(ss*c)+1
    L2=((u+fixed(1,2))*ff+((j+u+1)*Gj+bj)*(z*z))*(-2*x*x*x*x*x*x*z*yf*ff)-(Hj*z*z*Gj*Gj+(bj+Gj*(ss*c)*Au)*(2*ff))*(gi*x*x*x)
    F0=-(j*r*Z)+P0;F2=-(j*z*mm)-q0-U
    G=(2-j*(ze*r)*j)*(vh*h0)+4*zh*P0
    I4=inv(4*gs);Ih=inv(h0)
    v0=-(e*r*v*om)+(2*x*x*x*ff*k+a0+ze*x*x*x*z*v*v*h0+di*x*x*v*v*h0*(c+de)/4+4*z*v*v*ym)
    v0=v0+(2*j*(Z*ar-(Z*(x+4*v)+Zd)*(x*x*x)*I4)+2*e*S*Z*Ih)*r
    v1=Z*r*Z*Ih+(di*x*x*x*x*z*z*v*v*h0*c*de/4+v*om)
    v2=(j+1)*(ze*x*x*x*z*v*v*h0)+a2-v*mm+2*j*z*(ar*mm-x*x*x*((x+5*v)*mm+md)*I4)+S*S*Ih
    E=e*e*vr
    Pc=t*t*(6*t-1)*(6*t-1)/10
    lower=G*(AA*(v2-m*Pc)+L2)+AA*ze*vh*r*e*e*F2*F2
    add=fixed(107,10**6);dd=(u-1)*(u-1)
    p0=G*((v0+r*Pc+add)-Hj*(r*gi*de*x*x*x*x*x)*fj0*fj0+dd*vr*r*(AA*v2+L2))+e*(ze*vh*r)*e*F2*(2*F0+E*r*F2)
    p1=(G*v1+F0*(ze*vh)*F0)*Vstar
    K=j*(AA*(v*mm)+(Gj*Gj*z*z+bj*(2*ff))*(x*x*x))
    assert len(K.b)==7 and norm(K.b[0])==norm(K.b[1])==0
    Tstar=K.b[6]*4900/28561
    residual=K-AA*Tstar
    shifted=p0+G*Tstar
    assert len(G.b)==5 and len(residual.b)==7
    for obj,d in ((lower,10),(shifted+p1,12),(shifted,12)):
        assert len(obj.b)<=d+1
        for a in obj.elevate(d):dump(a)
    for i in (0,2,3,4,5):dump(residual.b[i])
    positive_denominator(2*vh*h0+4*zh*P0-vh*h0*ze*r*96059601/24010000)
    dump(2*vh*h0+4*zh*P0)
    dump(vh*h0*ze*r*96059601/24010000)

if __name__=='__main__':
    mode,*key=map(int,sys.argv[1:])
    balls=json.loads((HERE/'high_ball.json').read_text())
    charts=json.loads((HERE/'charts.json').read_text())if mode else None
    if key:generate(mode,*key,balls,charts)
    else:
        assert mode==1
        jumps(charts)
'''

modules['high_ball.py']=r'''from pathlib import Path
from fractions import Fraction as F
from math import isqrt
import json,sys
import numpy as np
if not __debug__:raise SystemExit('Run without -O')
G=10**64
U=10**15
def rd(a,d=G):return (a+d//2)//d
def angles():
    q=G//2
    for _ in range(6):q=isqrt((G+q)*G//2)
    a=[G,q]
    for _ in range(2,96):a.append(rd(2*q*a[-1])-a[-2])
    a.append(0);a+=[-v for v in a[-2::-1]];a+=a[-2:0:-1]
    assert len(a)==384
    return a
cos=angles()
def coeff(m,j,k):return cos[(96//m*(2*j+1)*k)%384]
def points(m):return [rd(G+coeff(m,j,1),2)for j in range(m)]
def matrix(m):
    return np.array([[(1+int(k>0))*coeff(m,j,k)for j in range(m)]for k in range(m)],object)
def dct(v):
    n,m=v.shape
    return rd(matrix(n)@v@matrix(m).T,n*m*G*G)
def quo(a,m):
    a=list(a)
    q=[0]*(len(a)-1)
    for i in range(len(a)-1,0,-1):
        q[i-1]=a[i]*m*(1+int(i>1))
        a[i-1]-=q[i-1]//m
        if i>1:a[i-2]-=q[i-1]//(2*m)
    return q
def pqtable(a):
    c=dct(a)
    p=[sum((-1)**j*v for j,v in enumerate(row))for row in c]
    q=[sum((-1)**(j+1)*10*j*j*v for j,v in enumerate(row))for row in c]
    L=[quo(quo(p,2),2)[:30],quo(q,2)[:31]]+[quo(quo(row,10),10)for row in c[:32]]
    return [[rd(x*U)for x in row]for row in L]
def PQ():
    grid=points(48)
    A=np.empty((48,16),object);B=np.empty_like(A)
    for j in range(16):
        a=rd(G+coeff(16,j,1),10)
        n=F(G**3,a**3)
        s=F(a,G)
        m=(16*G+a-1)//a
        vals=[]
        for d in (n,n+2):
            p=(4*G*d.denominator)//d.numerator
            def L(b,k):
                u=2*G+k*p
                for h in range(k-1,-1,-1):
                    u=2*G+h*p-b//u
                    if u<=0:return 0
                return u
            v,h=G,2*G
            while h-v>1:
                t=(v+h)//2
                if L(t*G,m)>0:v=t
                else:h=t
            def H(x):
                r=1-F(4*a*a*(G-x),x*x*G)
                b=v*G*r.numerator//r.denominator
                y=L(b,m if r>=0 else 8192)
                assert y>0
                return F(v,y)
            vals.append([H(x)for x in grid])
        for i in range(48):
            X=F(grid[i],G);v=1-X
            h=vals[0][i]
            y=vals[1][i]
            f=h-s*X*X/v;g=((n+2)*y-n*h)/2
            assert 2000*f>1 and 2000*g>1
            for tab,k,r in [(A,1,f),(B,2,g)]:
                z=k*X*(1/r-1)/(8*s*v)-k*(F(1,4)+X/8)
                tab[i,j]=rd(z.numerator*G,z.denominator)
    return pqtable(A),pqtable(B)

def check(q,k):
    import arithmetic as V
    saved=V.K
    try:
        V.K=32
        bounds_N(q,k,V)
    finally:
        V.K=saved

def bounds_N(q,k,V):
    B=V.B
    assert B==V.D==10**32 and U==10**15 and B%U==0 and V.K==32
    x=V.P(np.array([[B//2],[B//2]],object))
    h=V.P(np.array([[B//2,B//2]],object))
    def tab(r):return V.P(np.array(r,object)*(B//U))
    def col(r):return tab([[v]for v in r])
    q0,q1,*q2=q
    assert len(q0)==30 and len(q1)==31 and np.shape(q2)==(32,14) and np.shape(k)==(24,24)
    v=1-x;d=2-x;mu=(33-25*x)/40;z=mu*h;s=x*z
    j=10*s-1
    t=[V.make(1),j]
    for _ in range(2,14):t.append(2*j*t[-1]-t[-2])
    Q=V.make(1)/2+x/4+x*x*col(q0)+x*s*col(q1)+s*s*sum(a*col(b)for a,b in zip(t,zip(*q2),strict=True))
    K=tab(k)
    assert K.e==0
    Kh=K.dz()
    Kx=V.P(V.P(K.a.T).dz().a.T)
    S=1+4*z*v*Q
    N=d*mu*(Q-z+4*z*z*v*K)-S*(mu*(3-x)*K+v*(h*(mu-25*x/40)*Kh-mu*x*Kx))
    print('N norm',N.n,'radius',N.e,'upper times 5e15 ceil',V.ceildiv(5*10**15*(N.n+N.e),B))
    assert 5*10**9*(N.n+N.e)<16*B

def values():
    from select_high import select_K
    p,q=PQ()
    k=select_K(q)
    check(q,k)
    out=[p,q,k]
    assert [len(a)for a in out]==[34,34,24]
    assert all(type(x)is int for a in out for row in a for x in row)
    return out

if __name__=='__main__':
    dest=Path(__file__).with_name('high_ball.json')
    with dest.open('x')as stream:json.dump(values(),stream,separators=(',',':'))
    print('PASS high integer selection and new K continuous residual')
'''

modules['interior.py']=r'''from pathlib import Path
from fractions import Fraction as F
from math import comb, ceil, floor
from functools import lru_cache
from itertools import product
from collections import Counter, defaultdict
import json, subprocess, sys
import angle as A
if not __debug__: raise SystemExit('Run without -O')
HERE = Path(__file__).resolve().parent
Q = 1 << 50

KEYS = ['F'+k for k in ('200','300','301','400','401','500','501')] + [''.join(k) for k in product('HR','123','01','01')]

def columns(key,tgt):
    if key[0]=='F':
        return (tgt/'finite'/f'{key[1:]}.ctr').read_text().splitlines(keepends=True)[1:]
    lines=(tgt/'high'/f'model_{key[1:]}.txt').read_text().splitlines(keepends=True)
    assert len(lines)==44
    return lines[:11] if key[0]=='R' else lines[11:]

def endpoint(i,d):
    lam=F(717,1250)+F(154*i,625*2**d)
    return F(7,5)-F(9,50)*((1-lam*lam)/(2*lam))**3

@lru_cache(None)
def finite_shape(k,idx,ix,dx,raw):
    a=F(7,10) if k==2 else F(0)
    if k==5: lo,hi=endpoint(ix,dx),endpoint(ix+1,dx)
    else: lo=hi=F(49,40) if k==2 else F(7,5)-F(9,50*k)
    assert a<lo<=hi<F(7,5)
    z=(1+a)/(1+hi)-1
    den=[floor(Q*(1+2*z*(6-i)/6+z*z*comb(6-i,2)/15)) for i in range(7)]
    if idx:
        r=min((4*Q)//5,max(0,raw))
        h=[ceil(Q-r+2*r*hi*hi*comb(i,2)/6-r*lo**4*comb(i,4)) for i in range(5)]
        assert 5*min(h)>=Q
    else:
        z=(1+a)/(1+lo)-1
        h=[ceil(Q*(1+2*z*(4-i)/4+z*z*comb(4-i,2)/6)) for i in range(5)]
    assert min(den+h)>0
    return h,den

def vectors(key,side,values,ix,dx,ext=None):
    if key[0]=='R':
        assert not side and len(values)==11
        return [-v for v in values],None
    if key[0]=='H':
        assert len(side)==2 and len(values)==31
        g=max(1,side[0]);drop=min(g-1,max(0,side[1]))
        h=[g]*4+[g-drop]
        den=[Q*(24500+11550*i+3267*comb(i,2)) for i in range(7)]
        p=[max(a,b) for a,b in zip(values[:13],values[13:26],strict=True)]
        b0,b2,b3,b4,b5=values[26:]
        w=[24500*b0,36050*b0,24500*b2,24500*b3,24500*b4,24500*b5,0]
    else:
        assert key[0]=='F'
        k,idx=int(key[1]),int(key[3]);assert len(side)==idx
        h,den=finite_shape(k,idx,ix,dx,side[0] if idx else 0)
        cut=26 if idx else 15
        p=[max(a,b) for a,b in zip(values[:13],values[13:26],strict=True)] if idx else values[:cut]
        p=[v+11259000 for v in p]
        w=[0]*(7+cut-len(values))+values[cut:]
    assert len(h)==5 and len(den)==len(w)==7 and min(h+den)>0
    return [-v for v in p],(h,den,w)

def accumulate(dst,src):
    for name,ctr in src.items():dst[name].update(ctr)

def run(key,ext,fp,tgt=None):
    import numpy as np
    from subdivision import restrict
    cols=columns(key,tgt)
    a=int(key[0]in'HR' or key[1]=='5')
    ns=2 if key[0]=='H' else int(key[3])if key[0]=='F' else 0
    nc=len(cols)-ns
    data=[]
    for line in cols:
        e,n,*t=map(int,line.split())
        assert len(t)==3*n and e>=0
        M=np.zeros((32,32),object)
        for i,j,c in zip(t[::3],t[1::3],t[2::3]):
            assert 0<=i<32 and 0<=j<32 and c!=0 and M[i,j]==0
            M[i,j]=c
        data.append((M,e))
    def corners(p,e):
        b=p[:a+1,:2]
        e+=abs(p).sum()-abs(b).sum()
        m=np.zeros((2,2),object)
        m[:b.shape[0],:b.shape[1]]=b
        return [e+m[0,0]+u*m[1,0]+v*m[0,1]+u*v*m[1,1] for u in ((-1,1) if a else (0,)) for v in (-1,1)]
    stat=Counter()
    angles=defaultdict(Counter)
    def visit(t,ix,dx,iy,dy):
        stat['nodes']+=1
        side=[]
        for i,(p,e) in enumerate(t[nc:]):
            c=p[0,0]
            rad=abs(p).sum()-abs(c)+e
            side.append(c+rad if i==0 and ns==2 else c-rad)
        raw=list(map(list,zip(*(corners(p,e) for p,e in t[:nc]))))
        here=defaultdict(Counter)
        if all(A.positive(*vectors(key,side,row,ix,dx),here) for row in raw):
            accumulate(angles,here)
            stat['leaves']+=1
            stat['roots']+=len(raw)
            fp.write(json.dumps([key,ix,dx,iy,dy,side,raw],separators=(',',':'))+'\n')
            return
        ax=0 if a and dx<=dy else 1
        assert (dx,dy)[ax]<8
        for k in (0,1):
            visit(restrict(t,ax,2*k-1),*( (2*ix+k,dx+1,iy,dy) if ax==0 else (ix,dx,2*iy+k,dy+1) ))
    visit(data,0,0,0,0)
    assert stat['nodes']==2*stat['leaves']-1
    return (stat['leaves'],stat['roots'],sum(angles['angle'][i] for i in range(11)),angles['angle'][11],angles['angle']['single'])

def coverage(dst):
    width=256
    mask={k:[0]*width for k in KEYS}
    minima=defaultdict(lambda:1<<120);maxima=Counter();ord=Counter();hits=Counter()
    clipped=Counter()
    for l in (dst/'leaves.jsonl').open():
        key,x,dx,y,dy,side,rows=json.loads(l)
        assert 0<=dx<=8 and 0<=dy<=8
        if max(dx,dy)==8:hits[key]+=1
        bit=((1<<(width>>dx))-1)<<(x*(width>>dx))
        for i in range(y*(width>>dy),(y+1)*(width>>dy)):
            assert mask[key][i]&bit==0
            mask[key][i]|=bit
        if key[0]=='F'and side:
            maxima[key]=max(maxima[key],side[0])
            clipped['finite']+=int(side[0]>(4*Q)//5)
        if key[0]=='H':
            clipped['high']+=int(side[0]<1 or max(0,side[1])>max(1,side[0])-1)
        for vals in rows:
            v,obj=vectors(key,side,vals,x,dx)
            if obj:
                h,d,w=obj
                label=key[0]+(key[3]if key[0]=='F'else'')
                minima[label+'h']=min(minima[label+'h'],min(h))
                minima[label+'D']=min(minima[label+'D'],min(d))
            else:assert key[0]=='R'
            ord[key]+=1
    assert all(z==(1<<width)-1 for v in mask.values()for z in v)
    return dict(roots=ord,clipped=clipped,minima=minima,maxima=maxima,eight=hits)

def main(tgt,out):
    out.mkdir()
    rows=[]
    with (out/'leaves.jsonl').open('x') as stream:
        for key in KEYS:
            c=run(key,None,stream,tgt)
            rows.append(c)
            print(key,c,flush=True)
    cv=coverage(out)
    print('coverage',cv)
    assert not any(cv['clipped'].values())
    total=tuple(map(sum,zip(*rows)))
    print('radial rectangles, corners, coarser, finest, single',total)
    assert total==(1489,5824,5146,10,668)

if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
'''

modules['model_finite.py']=r'''from pathlib import Path
from fractions import Fraction as F
import sys
import numpy as np
import arithmetic as V
import finite as A
B=10**32
Q=1<<50
def emit(x,e,f):
    # Exact payment on the common high-dimensional projection grid.
    scaled=x*Q
    a=(scaled+B//2)//B
    if a.shape[-2:]==(1,1):assert len(a.shape)==3
    errs=-(-(e*Q+abs(scaled-B*a).sum(axis=(1,2)))//B)
    for u,h in zip(a,errs):
        i,j=np.nonzero(u)
        f.write(f'{h} {len(i)} '+ ' '.join(f'{p} {q} {u[p,q]}'for p,q in zip(i,j))+'\n')
    return max(errs),max(errs+abs(a).sum(axis=(1,2)))

def cap(t):
    return t.elevate(6)

def pack(cols):
    nx,ny=(max(p.a.shape[j]for p in cols)for j in (0,1))
    X=np.zeros((len(cols),nx,ny),object)
    for i,p in enumerate(cols):X[i,:p.a.shape[0],:p.a.shape[1]]=p.a
    return X,np.array([p.e for p in cols],object)

def create(k,s):
    main,tn,D,out,ep,par=s
    b,m,U,G,g0,g2=par
    assert U.lower()>F(1,k) if k in [3,4] else U.lower()>=F(1,4)
    from subdivision import positive_denominator
    positive_denominator(g0+4*g2)
    K=cap(tn)
    if k>2:assert all(z.n+z.e==0 for z in K[:2])
    for idx in range(2 if k>2 else 1):
        S=(m*G*g0)*(m*m if not idx else U*A.inv((1+b)**2,4))
        W=[v*S for v in (K if k==2 else K[2:])]
        bases=main[1:]if idx else main[:1]
        P=[z for f in bases for z in f.b]
        assert len(P)==(26 if idx else 15)
        name=f'{k}0{idx}'
        aux=[m*A.inv(U)]if idx else[]
        X,E=pack(P+W+aux)
        plan='unused'
        with open(name+'.ctr','w')as f:
            print(len(X),len(aux),plan,file=f)
            fee,norm=emit(X,E,f)
        print(name,'P W aux',len(P),len(W),len(aux),'fee and norm',fee,norm,flush=True)

if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    V.B=B;V.K=32
    data=np.load(Path(sys.argv[1]),allow_pickle=True)
    assert data.shape==(3,64,64)
    for k in (2,3,4,5):create(k,A.setup(data,k))
'''

modules['run.py']=r'''from pathlib import Path
from itertools import product
from concurrent.futures import ThreadPoolExecutor
import json,os,subprocess,sys,time
if not __debug__:raise SystemExit('Run without -O')
HERE=Path(__file__).resolve().parent
ENV=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(HERE)+os.pathsep+os.environ.get("PYTHONPATH",""),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
def run(args,cwd=HERE,output=None):
    print('running',*map(str,args),flush=True)
    if output is None:return subprocess.run(args,cwd=cwd,env=ENV,check=True)
    with output.open('x')as stream:
        return subprocess.run(args,cwd=cwd,env=ENV,stdout=stream,stderr=subprocess.STDOUT,check=True)
def finite():
    run([sys.executable,'-Bu',str(HERE/'select_finite.py'),'--save',str(HERE/'finite_input.npy')],output=HERE/'finite_source.log')
    run([sys.executable,'-Bu',str(HERE/'model_finite.py'),str(HERE/'finite_input.npy')],cwd=HERE/'bounds/finite',output=HERE/'finite_bounds.log')
def high_stage(mode,folder):
    def one(key):
        key=''.join(key)
        name=('model_'if mode==2 else'')+key
        with (folder/(name+'.txt')).open('x')as out,(folder/(name+'.log')).open('x')as log:
            subprocess.run([sys.executable,'-Bu',str(HERE/'high.py'),str(mode),*key],cwd=HERE,env=ENV,stdout=out,stderr=log,check=True)
        lines=(folder/(name+'.txt')).read_text().splitlines()
        assert len(lines)==(44 if mode==2 else 3)
        if mode==1:assert (folder/(name+'.txt')).read_bytes()==(HERE/'centres'/(key+'.txt')).read_bytes()
        log=(folder/(name+'.log')).read_text().splitlines()
        if mode:return int(next(s.split()[-1]for s in log if s.startswith('residual ')))
    with ThreadPoolExecutor(2)as pool:
        return list(pool.map(one,product('123','01','01')))
def high():
    run([sys.executable,'-Bu',str(HERE/'high_ball.py')],output=HERE/'high_ball.log')
    base=json.loads((HERE/'high_ball.json').read_text());assert len(base)==3
    high_stage(0,HERE/'centres')
    run([sys.executable,'-Bu',str(HERE/'select_high.py'),str(HERE/'charts.json')],output=HERE/'high_selection.log')
    charts=json.loads((HERE/'charts.json').read_text());assert len(charts)==3
    fine=high_stage(1,HERE/'fine')
    result=subprocess.run([sys.executable,'-Bu',str(HERE/'high.py'),'1'],cwd=HERE,env=ENV,text=True,stdout=subprocess.PIPE,check=True)
    (HERE/'fine/jumps.log').write_text(result.stdout)
    tag,*jumps=result.stdout.split();assert tag=='jumps'and len(jumps)==2
    bound=2*max(fine)+sum(map(int,jumps))
    assert bound<9000
    print('true high compensation bound in units 1e-9',bound,flush=True)
    high_stage(2,HERE/'bounds/high')
def main():
    for name in ('bounds','centres','fine','checks','finite_input.npy','high_ball.json','charts.json'):
        assert not (HERE/name).exists(),('Use a fresh extraction directory',name)
    for name in ('bounds/finite','bounds/high','centres','fine'):(HERE/name).mkdir(parents=True)
    started=time.monotonic()
    with ThreadPoolExecutor(2)as pool:
        jobs=[pool.submit(f)for f in (finite,high)]
        for job in jobs:job.result()
    run([sys.executable,'-Bu',str(HERE/'bounds.py')],output=HERE/'parameters.log')
    run([sys.executable,'-Bu',str(HERE/'interior.py'),str(HERE/'bounds'),str(HERE/'checks')],output=HERE/'inner.log')
    print('PASS radial enclosures and univariate sign tests, seconds',round(time.monotonic()-started,3),flush=True)
if __name__=='__main__':main()
'''

modules['select_finite.py']=r'''from pathlib import Path
from math import isqrt,factorial
from fractions import Fraction as F
import argparse
import numpy as np
from common import solve
import arithmetic as V
import finite as J
if not __debug__:raise SystemExit('Run without -O')
B=10**32
N=64
def rd(a,d=B):
    return (a+d//2)//d

def cosine():
    c=0
    for _ in range(6):c=isqrt((B+c)*B//2)
    y=[B,c]
    for _ in range(2,N):y.append(rd(2*c*y[-1])-y[-2])
    y.append(0)
    y+=[-v for v in y[-2::-1]]
    y+=y[-2:0:-1]
    assert len(y)==4*N
    z=np.array([[y[(2*j+1)*k%(4*N)]for j in range(N)]for k in range(N)],object)
    f=z.copy();f[1:]*=2
    return z,f

def series(d):
    M=150
    x=[(i+1)*(4*i*B+2*d) for i in range(M+1)]
    y=[4*(i+1)*(i+2) for i in range(M+1)]
    def trial(a):
        t=[B]*(M+1);r=0
        for i in reversed(range(1,M+1)):
            p=x[i]-y[i]*r
            if p<=0:return None
            t[i]=r=a*B//p
        return t if 4*r<d else None
    lo,hi=0,B<<14
    while hi-lo>1:
        mid=(lo+hi)//2
        if trial(mid) is not None:lo=mid
        else:hi=mid
    t=trial(lo)
    assert t is not None
    for i in range(2,M+1):t[i]=rd(t[i-1]*t[i])
    return t

def evaluate(p,x):
    t=0
    for v in reversed(p):t=v+rd(t*x)
    return t

def pair():
    z,f=cosine()
    a=np.empty((2,N,N),object)
    for i,u in enumerate(z[1]):
        l=rd(65*B+17*u,100)
        h=B-rd(l*l);s=rd(h*B,2*l)
        nu=rd(B**4,s**3)
        for m,d in enumerate((nu,nu+2*B)):
            p=series(d)
            pt=[(k+1)*w for k,w in enumerate(p[1:])]
            for j,v in enumerate(z[1]):
                y=rd(B+v,2);t=rd(y*(h+rd((B-h)*y)))
                den=evaluate(p,t)
                assert min(den,t)>0
                e=rd(evaluate(pt,t)*B,den)
                a[m,i,j]=rd((4*e-d)*B,4*t)
    c=rd(f@a@f.T,(N*B)**2)
    assert all(type(x) is int for x in c.flat)
    return c

def compensation(aa,bb,cc):
    z,f=cosine()
    def nodes(p):
        m,n=p.shape
        assert m<=N and n<=N and p.dtype==object
        return rd(z[:m].T@p@z[:n],B*B)
    a,b,c=map(nodes,(aa,bb,cc))
    C=z.T
    Y=np.zeros_like(C)
    h=C[:,0].copy()
    for j in range(1,N):
        Y[:,j]=j*(h+C[:,j])
        h+=2*C[:,j]
    g=np.empty((N,N),object)
    for i in range(N):
        M=rd(a[i,:,None]*Y+b[i,:,None]*C)
        g[i]=solve(np.hstack((M,c[i,:,None])),B)
    H=rd(f@g,N*B)
    assert all(type(x) is int for x in H.flat)
    return H

def ric(l,h,t,g,r,d,n,n2,L,L2,X,Z):
    print('edge sign',10**6*(h*(L-L2).edge(0)).lower()//1,flush=True)
    assert (h*(L-L2).edge(0)).lower()>F(86,1000)
    assert L.upper()<54 and L2.upper()<54 and (L2-L).upper()<F(61,50)
    for p,m in [(L,n),(L2,n2)]:
        pos=m/4+d*p.edge(1)
        dec=-h**5*(5-3*X)*(10+Z)*(g*p+t*p.dz())
        R=(4*(12*d*d*(r*p-p.edge(0))-2*m*d*t*t*p+4*d*d*r*t*t*p**2)-m*m*t)*g+16*d*d*r*t*p.dz()
        print('Ric',10**6*pos.lower()//1,10**6*dec.lower()//1,R.n,R.e,flush=True)
        assert pos.lower()>F(18,100) and dec.lower()>F(6,100)
        assert R.upper()<4*F(32,100)**7/10**22

def generate():
    c=pair()
    V.B=B=10**32
    assert B==V.D
    V.K=64
    P,make=V.P,V.make
    L,L2=map(P,c)
    X=P(np.array([[0],[B]],object));Z=P(np.array([[0,B]],object))
    l=(65+17*X)/100
    z=(1+Z)/2
    h=1-l*l;d=h**3;D2=d*d
    g=h+2*l*l*z;t=z*(h+l*l*z);r=1-t
    n=8*l**3;n2=n+2*d
    lo=F(32,100);llo=F(48,100)
    ric(l,h,t,g,r,d,n,n2,L,L2,X,Z)
    sigma=L2-L;delta=make(1)/2+t*sigma
    D=h+l*l*z
    p,f=J.expand(l,z,sigma)
    print("delta f upper * 1e6",*[-(-10**6*u.upper()//1) for u in (delta,f)],flush=True)
    assert delta.upper()+F(16,10**22)<F(3,5) and f.upper()<F(8,5)
    assert 2*F(3,5)**23/factorial(23)<F(1,10**22)
    A=h*(D*D*(make(1)/2-r/4)-r*((2+t)*p+z*z*p*p))
    u=l*l*(1-z);w=make(1);a=u
    for i in range(6):
        w=w+(i+2)*a
        a=a*u
    s=A*w
    print("weighted G * 1e6",10**6*s.lower()//1,-(-10**6*s.upper()//1),flush=True)
    assert s.lower()>F(56,1000) and s.upper()<F(428,1000)
    E=n/4+d*t*L;E2=n2/4+d*t*L2
    C=n+d*(5-12*sigma.edge(0))
    V1=2*l+3*h;U=5*h-2*l
    Dc=48*l*l*V1*V1
    an=h*h*(106*V1*V1/9-2*V1*V1+U*V1-7*U*U)
    cn=2*h*h*(14*V1*V1-3*U*V1-7*U*U)
    Rz=l*l+20*h*h;u=t*l*l
    Dz=40*(l*l+45*h*h)*Rz**6
    q3=(Rz-u)*(Rz*Rz-7*u*Rz+8*u*u)
    zn=l*l*(Rz**6+9*q3*q3)
    f2=f*f
    RHS=4*Dc*(r*(f*E2)**2-E**2-d*f2*E2)+D2*(Dc-2*an)*f*delta+d*C*((Dc-2*an)*f-(Dc+cn)*f2)/2
    cc=g*(RHS*Dz+n*n*(1-r*f2)*zn*Dc/4)
    # Form the selection matrix from exactly these finite source centers.
    aa=d*Dc*Dz*d*D
    bb=d*Dc*Dz*g*(3*d+2*t*E)
    h0=compensation(aa.a,bb.a,cc.a)
    data=np.vstack((c,h0[None,:,:]))
    print('nonzero',*[np.count_nonzero(x)for x in [*c,h0]],'norm H numerator',V.norm(h0),flush=True)
    assert V.norm(h0)<39*V.D
    H=P(h0)
    RH=d*Dc*Dz*(d*t*H.dz()+g*(3*d+2*t*E)*H)-cc
    low=lo**7*60*40*5*F(5,2)**6
    assert low>1000
    print('RH',RH.n,RH.e,'scaled ceiling 1e23',-(-10**23*RH.upper()//1000),flush=True)
    assert RH.upper()<F(8,10**17)*1000
    print('PASS finite 64 x 64 at 1e-32',flush=True)
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--save',type=Path,required=True)
    arg=p.parse_args()
    data=generate()
    assert data.shape==(3,64,64) and all(type(v)is int for v in data.flat)
    with arg.save.open('xb')as out:np.save(out,data,allow_pickle=True)
'''

modules['select_high.py']=r'''from pathlib import Path
from math import isqrt,lcm
from fractions import Fraction as F
from itertools import product
import json,sys
import numpy as np
from common import solve
if not __debug__:raise SystemExit('Run without -O')
here=Path(__file__).resolve().parent
Q=1<<50
N=24
def rd(n,d=Q):return (n+d//2)//d
def cheb(x,n):
    c=[Q,x]
    for k in range(2,n):c.append(rd(2*x*c[-1])-c[-2])
    return np.array(c,object)
def gauss():
    x=Q//2
    for _ in range(4):x=isqrt((Q+x)*Q//2)
    T=cheb(x,48)
    X=[rd(Q+v,2)for v in T[1::2]]
    assert len(X)==N and X==sorted(X,reverse=True) and 0<min(X)<max(X)<Q
    return X
X=gauss()
T=np.array([cheb(2*x-Q,N)for x in X],object)
D=np.zeros_like(T)
for k in range(1,N):
    D[:,k]=2*k*((k%2)*T[:,0]+2*T[:,1+k%2:k:2].sum(axis=1))
def load(k):
    z=np.zeros((3,N,N),object)
    for i,j in product(range(2),repeat=2):
        P=np.zeros((3,32,32),object)
        path=here/'centres'/f'{k}{i}{j}.txt'
        for h,row in enumerate(path.read_text().splitlines()):
            e,n,*p=map(int,row.split())
            assert 3*n==len(p)
            for a,b,v in zip(p[::3],p[1::3],p[2::3]):P[h,a,b]=v
        a=[h for h,x in enumerate(X)if int(2*x>Q)==i]
        b=[h for h,x in enumerate(X)if int(2*x>Q)==j]
        A=np.array([cheb(4*X[h]-(2*i+1)*Q,32)for h in a],object)
        B=np.array([cheb(4*X[h]-(2*j+1)*Q,32)for h in b],object)
        z[:,np.array(a)[:,None],b]=rd(A@P@B.T,Q*Q)
    return z
def kron(x,y):return np.multiply.outer(x,y).reshape(-1)
def select_K(q):
    B=Q;U=10**15
    assert B==2**50 and len(X)==24
    q0,q1,*q2=q
    M=np.empty((576,577),object)
    cp=np.array([cheb(2*x-B,32)for x in X],object)
    r0=cp[:,:30]@np.array(q0,object)
    r1=cp[:,:31]@np.array(q1,object)
    r2=cp@np.array(q2,object)
    for i,x in enumerate(X):
        v=B-x;d=2*B-x;A=33*B-25*x
        for j,h in enumerate(X):
            row=i*24+j
            z=rd(A*h,40*B);s=rd(x*z);t=rd(4*z*z*v,B**2)
            f=rd(r2[i]@cheb(10*s-B,14))
            qb=B//2+rd(x,4)+rd(x*x*r0[i]+x*s*r1[i]+s*s*f,B**2*U)
            S=B+rd(4*z*v*qb,B**2)
            ax=-v*x*A*S
            ah=v*h*(33*B-50*x)*S
            a0=B*((3*B-x)*A*S-d*A*t)
            M[row,:-1]=rd(ax*kron(D[i],T[j])+ah*kron(T[i],D[j])+a0*kron(T[i],T[j]),B**5*128)
            M[row,-1]=rd(d*A*(qb-z),B**2*128)
    print('matrix',M.shape,'max',np.abs(M).max(),flush=True)
    out=rd(U*solve(M,Q)).reshape(24,24)
    print('nonzero',np.count_nonzero(out),'l1',np.abs(out).sum(),'max',np.abs(out).max(),flush=True)
    return out.tolist()


def select(k,prev):
    # Three cleared coefficients of W, W_a and W_b in the respective box.
    c1,c2,J=load(k)
    A=np.empty((N*N,N*N+1),object)
    tau=isqrt(2*Q*Q//3)
    a0=rd(2500*(Q-tau),459)
    for i,j in product(range(N),repeat=2):
        p=i*N+j
        a,b=F(X[i],Q),F(X[j],Q)
        if k==1 and j==0:
            A[p,:-1]=kron(T[i],np.full(N,1,object))
            A[p,-1]=rd(T[i]@prev.sum(axis=1))
            continue
        if k==3 and i==0:
            y=rd(6*tau*X[j],5*Q)
            A[p,:-1]=rd(kron(cheb(2*a0-Q,N),cheb(2*y-Q,N)))
            A[p,-1]=rd(T[j]@prev.sum(axis=0))
            continue
        if k==1:
            x=1-2*a/3
            terms=(-x,x*a,-x*b)
        if k==2:
            x=1-2*a*b/3
            terms=(0,0,x*b)
        if k==3:
            t=1-459*a/2500
            v=t*t
            x=1-v
            terms=(0,-1250*x*t/459,(v+x/2)*b)
        r=[F(c2[i,j])*u for u in terms]
        r[0]+=c1[i,j]
        d=lcm(*(t.denominator for t in r))
        u,v,w=(int(d*t)for t in r)
        row=u*kron(T[i],T[j])+v*kron(D[i],T[j])+w*kron(T[i],D[j])
        A[p,:-1]=rd(row,d*Q*Q)
        A[p,-1]=J[i,j]
    out=solve(A,Q).reshape(N,N)
    print('chart',k,'integer nodes',N*N,'matrix bound',np.abs(A).max(),'size solution',np.abs(out).max(),flush=True)
    return out
def run():
    b=select(2,None)
    a=select(1,b)
    c=select(3,a)
    out=rd(np.array((a,b,c),object)*10**9)
    for x in out:
        print('nonzero',np.count_nonzero(x),'l1',np.abs(x).sum(),'sup',np.abs(x).max(),flush=True)
    return out.tolist()
if __name__=='__main__':
    x=run()
    target=Path(sys.argv[1])
    with target.open('x')as f:json.dump(x,f,separators=(',',':'))
'''

modules['subdivision.py']=r'''"""Restriction of Chebyshev polynomials to either half of an interval."""
import numpy as np
from functools import lru_cache
D=1<<31
@lru_cache(None)
def matrix(n,sg):
    assert n<=32
    a=np.zeros((n,n),object)
    a[0,0]=D
    if n>1:a[1,:2]=[sg*D//2,D//2]
    for i in range(1,n-1):
        a[i+1]=sg*a[i]-a[i-1]
        for j in range(i+1):
            x=a[i,j]
            assert x%2==0
            a[i+1,j+1]+=x//2
            a[i+1,abs(j-1)]+=x//2
    return a.T

def restrict(data,axis,sg):
    out=[]
    for a,e in data:
        m=matrix(a.shape[axis],sg)
        p=m@a if axis==0 else a@m.T
        q=(p+D//2-(p<0).astype(object))//D
        assert q.dtype==object
        charge=(int(np.count_nonzero(q*D-p))+1)//2
        rows,cols=q.nonzero()
        if len(rows):q=q[:rows.max()+1,:cols.max()+1]
        else:q=q[:1,:1]
        out.append((q,e+charge))
    return out

def positive_denominator(p):
    def check(data,k):
        a,e=data[0]
        if 2*a[0,0]>abs(a).sum()+e:return 1
        assert k<16, (a[0,0],abs(a).sum(),e)
        ax=k%2 if a.shape[0]>1 else 1
        return sum(check(restrict(data,ax,sg),k+1) for sg in (-1,1))
    count=check([(p.a,p.e)],0)
    import sys
    print("positive denominator",count,file=sys.stderr)
'''

if __name__=="__main__":
    main()
