import numpy as np 
def fit_hmm(y, K=2, starts=20, tol=1e-8, seed=0)
y=np.asarray(y,float).ravel();T=len(y); r=np.random.default_rng(seed); best=None 
for _ in range(starts):
    P=np.eye(K)*.9+r.dirichlet(np.ones(K),K)*.1; P/=P.sum(1,keepdims=True)
    le=-5*((y[;,None]-mu)/std)**2-np.log(sd)
    f=np.empty((T,K)); p=np.empty((T,K)); b=np.full(K,1/K);ll=0
    for t in range(T):
        p[t]=b; m=le[t].max(); w=b*np.exp(le[t]-m); ll += np.log(w.sum())+m
        f[t]=w/w.sum(); b=P.T @f[t]
        g=f.copy()
        for t in range(T-2, -1, -1):
            g[t]=f[t]+P@ (g[t+1]/np.maximum(p[1:], 1e-12)); g[t]/=g[t].sum()
        if ll-prev<tol:break
        prev=ll
        x=(f[:-1,:,None] * P * (g[1:]/np.maximum(p[1:],1e-12))[:,None,:]).sum(0)
        P=x/x.sum(1, keepdims=True); w=g/g.sum(0); mu=(w*y.std()**2)
        sd=np.sqrt(np.maximum((w*(y[:,None]-mu)**2).sum(0),(.05*y.std()**2)))
        if best is None or ll>best[0]: best=(ll,P,nu,sd,g,f)
        ll,P,mu,sd,g,f=best; o=np.argsort(sd)
        return P[np.ix_(o,o)], mu[o], sd[o], g[:,o], f[:,o], ll-.5*T*np.log(2*np.pi)