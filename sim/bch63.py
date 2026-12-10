import numpy as np
def polymul(a,b):
    r=np.zeros(len(a)+len(b)-1,dtype=np.int64)
    for i,x in enumerate(a):
        if x: r[i:i+len(b)]^=b
    return r
def polydiv(a,b):
    a=a.copy(); q=np.zeros(max(len(a)-len(b)+1,1),dtype=np.int64)
    for i in range(len(a)-len(b),-1,-1):
        if a[i+len(b)-1]: q[i]=1; a[i:i+len(b)]^=b
    return q,a
def build():
    n=63; exp=[1]
    for _ in range(n-1):
        v=exp[-1]<<1
        if v&64: v^=0b1000011
        exp.append(v)
    def minpoly(k):
        coset=sorted({(k*2**j)%n for j in range(6)})
        # polynomial prod (x - a^c) over GF(64), coefficients in GF(64) -> must end binary
        log={v:i for i,v in enumerate(exp)}
        def mul(a,b): return 0 if a==0 or b==0 else exp[(log[a]+log[b])%n]
        p=[1]
        for c in coset:
            r=[0]*(len(p)+1)
            for i,co in enumerate(p):
                r[i+1]^=co; r[i]^=mul(co,exp[c])
            p=r
        assert all(x in (0,1) for x in p); return np.array(p,dtype=np.int64)
    g=np.array([1],dtype=np.int64)
    for k in (1,3,5): g=polymul(g,minpoly(k))
    assert len(g)-1==18
    xn=np.zeros(64,dtype=np.int64); xn[0]=1; xn[63]=1
    h,rem=polydiv(xn,g); assert not rem.any(); h=h[:46]
    k=45; hr=h[::-1]
    H=np.zeros((18,63),dtype=np.int64)
    for i in range(18): H[i,i:i+46]=hr
    G=np.zeros((45,63),dtype=np.int64)
    for i in range(45): G[i,i:i+19]=g
    assert not ((G@H.T)%2).any()
    return H,G
if __name__=='__main__':
    H,G=build(); print(H.sum(1), H.sum(), np.linalg.matrix_rank(H))
