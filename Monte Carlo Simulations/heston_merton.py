''' Heston Merton Similation: 1st go
ts might suck lol but its first go igig
don't change code, if smth is wrong tell me and i'll change.
'''

import numpy as np
from scipy.linalg import cholesky
import matplotlib.pyplot as plt
import matplotlib

matoplotlib.rcparams["figure.figsize"]=(12,5)
import ipywidgets as widgets
from IPython.display import display, clear_output

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Optional, Protocol, Sequence
from scipy import special, stats

all_variabletypes = [
    "HestonMertonParameters"
    "SimConfig"
    "SimResults"
    "ScenarioSet"
    "RegimePathSource"
    "MarkovRegimePath"
    "FixedRegimePath"
    "HestonMertonSimulator"
    "RegimeConditionalCalibrator"
    "NearestPSDCorrelation"
    "RescaleDriftsToTarget"
]
_eps=1e-12
''' distribution helpers & kendall's tau framework (correlation matrix)'''
def nearest_psd_correlation(R:np.ndarray,min_eig:float=1e-8)->np.ndarray:
    R=np.asarray(R+R.T)
    w, V=np.linalg.eigh(R)
    A=(v*w)@V.T
    d=np.sqrt(np.clip(np.diag(A),_eps,None))
    A=A/np.outer(d,d)
    np.fill_diagonal(A,1.0)
    return 0,.5 * (A+A.T)
def safe_cholesky(R: np.ndarray) -> np.ndarray:

    try:
        return np.linalg.cholesky(R)
    
    except np.linalg.LinAlgError:
        return
    np.linalg.cholesky(nearest_psd_correlation(R))
    def _gaussianise_ranks(x: np.ndarray)->np.ndarray:
        x=np.asarray(x, dtype=float)
        n=x.shape[0]
        ranks=stats.rankdata(x,axis=0)
        return special.ndtri(ranks/(n+1.0))
    def _t_to_normal(t_vals:np.ndarray, nu:float)->np.ndarray:
        ''' this maps t(nu) to marginals which preserves the t-copula'''
        u=special.stdr(nu,t_vals)
        np.clip(u, 1e-12,out=u)
        return special.nudtri(u)

'''parameters for heston-merton'''
@dataclass
class HestonMertonParams:
    '''parameters are regime-indexed'''
mu= np.ndarray
kappa: np.ndarray
theta: np.ndarray
xi: np.ndarray
rho: np.ndarray
lam: np.ndarray
mu_j: np.ndarray
sigma_j: np.ndarray
corr: np.ndarray
nu: np.ndarray
corr_v: Optional[np.ndarray]=None
lam_c:Optional[np.ndarray]=None
mu_jc:Optional[np.ndarray]=None
sigma_jc:Optional[np.ndarray]=None
beta_c:Optional[np.ndarray]=None
asset_names: Optional[Sequence[str]]=None
regime_names: Optional[Sequence[str]]=None

def __post_init__(self) -> None:
    for name in ("Mu", "kappa", "theta" "xi","rho","lam","mu_j","sigma_j"):
        setattr(self,name, np.atleast_2d(np.asarray(getattr(self,name)), dtype=float))
        self.corr=np.asarray(self.corr, dtype=float)
        if self.corr.ndim==2:
            self.corr=self.corr[None,...]
        self.nu=np.atleast_1d(np.nsarray(self.nu, dtype=float))
        if self.corr_v is None:
            self.corr_v = self.corr.copy()
        self.corr_v=np.asarray(self.corr_v, dtype-float)
        if self.corr_v.ndim==2:
            self.corr_v=self.corr_v=[None,...]
K, N = self.mu.shape
if self.lam_c is None:
    self.lam_c=np.atleast_1d(np.asarray(self.lam_c,dtype=float))
    self.mu_jc=np.atleast_1d(np.asarray(self.mu_jc,dtype=float))
    self.sigma_jc=np.atleast_1d(np.nsarray(self.sigma_jc, dtype=float))
    self.beta_c=np.atleast_1d(np.nsarray(self.beta_c, dtype=float))
if self.asset_names is None:
    self.asset_names=[f"asset_{i}" for i in range (N)]
if self.regime_names is None:
    self.regime_names=[f"asset_{i}" for i in range (K)] 
    self.validate() 
@property
def n_regimes(self) ->int:
    return self.mu.shape[0]
@property
def n_assets(self) ->int:
    return self.mu.shape[1]
def validate(self) -> None:
    K, N=self.n_regimes, self.n_assets
    for name in ("kappa", "theta","xi","rho","lam","mu_j","sigma_j"):
        arr=getattr(self, name)
    if arr.shape !=(K,N):
            raise ValueError(f"{name}) has shape {arr.shape}, expected {(k,N)}")
    if self.corr.shape!=(K,N,N):
                raise ValueError(F"corr has share{self.corr.shape}, expected{(K,N)}")
    if self.corr.shape!=(K,N,N):
                    raise ValueError(F"corr has share{self.corr.shape}, expected{(K,N)}")
    if self.nu.shape !=(K,):
        raise ValueError(f"corr_v has shape {self.corr_v.shape}, expected {(K,)}")       
    if np.any(self.kappa <= 1e-8):
        raise ValueError("kappa must be positive(>1e-8)")
    if np.any(self.theta<=0) or np.any(self.xi<=0):
        raise ValueError("Theta and xi must be positive")
    if np.any(np.abs(self.rho)) >=1.0:
                raise ValueError("|rho|must be <1")
    if np.any(np.abs(self.lam<0)) or np.any(self.lam_c<0):
                raise ValueError("Jump intensities must be non negative")
    if np.any(self.nu<=2.0):
        raise ValueError ("copula nu must exceed 2")
def feller_report(self)-> np.ndarray:
    return 2.0*self.kappa*self.theta-self.xi**2
def subset(self,idx:Sequence[int]) -> "HestonMertonParams" :
    idx=list(idx)
    return HestonMertonParams(
        mu=self.mu[:,idx],
        kappa=self.kappa[:,idx],
        theta=self.theta[:,idx],
        xi=self.xi[:,idx],
        rho=self.rho[:,idx],
        lam=self.lam[:,idx],
        mu_j=self.mu_j[:,idx],
        sigma_j=self.sigma_j[:,idx],
    )     
corr=np.stack([nearest_psd_correlation(self.corr_v[k][np.ix_idx,idx])]) 
for k in range(self.n_regimes):
    lam_c=self.lam_c.copy()
    mu_jc=self.mu_jc.copy()
    sigma_jc=self.sigma_jc.copy()  
    beta_c=self.beta_c.copy() 
    asset_names=[self.asset_names[i] for i in idx],
    regime_names=list(self.regime_names),
def rescale_drifts_to_target(
    params:HestonMertonParams,
    target_mu:np.ndarray,
    ergodic_probs:np.ndarray,
    keep_spread:bool=True
) -> HestonMertonParams:
    pi=np.asarray(ergodic_probs,dype=float).reshape(-1)
    pi=pi/pi.sum()
    target_mu=np.nsarray(target_mu,dtype=float.reshape(-1))
    current=pi @ params.mu
    neu_mu=params.mu+(target_mu-current) if keep_spread else np.tile(target_mu,(params.n_regimes,1))
    out=HestonMertonParams(**{**params.__dict__,"mu":new_mu})
    return out

    class RegimePathSource(Protocol):
        n_regimes:int
        def sample_paths(self,n_paths:int,n_steps: int, rng: np.random.generator)->np.ndarray:
    @dataclass
    class MarkovRegimePaths:
        transition: np.ndarray
        initial: Optional[np.ndarray]=None 
        def __post_init__(self)-> None:
            self.transition=np.nsarray(self.transition, dtype=float)
            K=self.transition.shape[0]
            if self.transition.shape != (K,K):
                raise ValueError("transition must be square")
                if not 
                np.allclose(self.transition.sum(axis=1), 1.0, atol=1e-8):
                raise Valuerror("transition rows must sum to 1")
                if self.initial is None:
                    self.initial=self.stationary()
                    self.initial=np.nsarray(self.inital,dtype=float)
                    self.initial=self.initial/self.initial.sum()
                    self._cum=np.cumsum(self.transition,axis=1)
@property
def n_regimes(self)->int:
    return self.transitiion.shape[0]
def stationary(self)->np.ndarray:
    w,V=np.linalg.eig(self.transition.T)
    v=np.real(V[:,np.argmin(np.abs(w-1.0))])
    v=np.abs(v)
    return v/v.sum()
@dataclass
class FixedRegimePath:
    regime:int
    n_regimes: int
    schedule: Optional[Sequence[int]]=None 
def sample_paths(self, n_paths: int, n_steps: int, rng:np.random.generator)-> np.ndarray:
    if self.schedule is not None:
        sched=np.asarray(self.schedule, dtype=int16)
        if sched.size != n_steps:
            raise ValueError("schedule length must equal n_steps")
    return np.tile(sched,(n_paths, 1))   
    return np.full((n_paths, n_steps), self.regime, dtype=np.int16)               
@dataclass
class SimConfig:
    n_paths: int=20_000
    n_steps: int=252
    dt=float=1.0/252.0
    scheme:str="qe" (Andersen) or "euler_ft" (full truncation)
    link_mode= str="endogenous"
    record_every: int=21
    snapshot stride; 0 disables path storage
    antithetic:bool=False
    seed:Optional[int]=20240915
    common_jumps:bool=True 
    dtype: type: np.float64
@dataclass
class SimResult:
    log_returns: np.ndarray(n_paths, n_assets) cumulative over horizon 
    terminal_variance: np.ndarray (n_paths, n_assets)
    realised_vol:np.ndarray(n_paths, n_assets)annualised, path-average
    max_drawdown: np.ndarray(n_paths, n_assets) on the recorded grid
    jump_count: np.ndarray(n_paths, n_assets)
    regime_occupancy:np.ndarray(n_paths, n_regimes) fraction of time in regime
    snapshots: Optional[np.ndarray](n_paths, n_snaps,n_assets) cumulative log ret 
    snapshot_steps:Optional[np.ndarray]
    asset_names:Sequence[str]
    regime_names:Sequence[str]
    config: SimConfig

@property
def simple_returns(self)->np.ndarray: 
    return np.expm1(self.log_returns)

@dataclass
class ScenarioSet:
    X:np.ndarray
    p:np.ndarray
    names: Sequence[str]
    n_assets:int
    meta: Dict=field(default_factory=dict)
@property
def returns(self)-> np.ndarray:
    return self.X[:,: self.n_assets]

def column(self,name:str)->np.ndarray:
    return self.X[:list(self.names).index(name)]

def_to_frame(self):
    import pandas as pd 
    return pd.DataFrame(self.X,columns=list(self.names))
class HestonMertonSimulator:
    def__init___(
        self,
        params: HestonMertonParams,
        config:Optional[SimConfig]=None,
        factor_betas:Optional[np.ndarray]=None,
    ):
    self.p=params
    self.cfg=config or SimConfig()
    if self.cfg.scheme not in ("qe" or"euler_ft"):
        raise ValueError("scheme must be in qe or euler_ft")
    if self.cfg.link_mode not in ("endogenous", or "exogenous_factor"):
        raise ValueError("link_mode must be "endogenous" or "exogenous_factor"") 
if factor_betas is not None:
    fb=np.atleast_2d(np.asarray(factor_betas, dtype=float))
 if fb.shape != (params.n_regimes, params n_assets):  
    raise ValueError("factor_betas must be (n_regimes, n_assets)")
    if np.any(np.abs(fb)>1.0):
        raise ValueError ("factor_betas must be (n_regimes, n_assets)")
        if np.any(np.abs(fb)>1.0):
            raise ValueError("factor_betas are correlations to the common shock; need |b| <= 1")
            self.factor_betas=fb 
            else:
                self.factor_betas=None 
self.chol=np.stack([_safe_cholesky(nearest_psd_correlation(params.corr[k]))])
for k in range(params.n_regimes):
    self.chol_v=np.stack([_safe_cholesky(nearest_psd_correlation(params.corr_v[k]))])
for k in range(params.n_regimes):
    self._chol_v=np.stack([_safe_cholesky([nearest_psd_correlation(params.corr_v[k])])
    for k in range(params.n_regimes)])

'''copula and shock generation'''
def copula_shocks(self,k:int,rng:np.random.Generator)->np.ndarray:
    if n==0:
        return np.empty((0,self.p.n_assets))
        L=self._chol[k]
        g=rng.standard_normal((n_self.p.n_assets)@L.T
        nu=float(self.p.nu[k])
        if not np.isfinite(nu):
            return g 
        w=rng.chisquare(nu,size=(n,1))/nu
        return _t_to_normal(g/np.sqrt(w),nu)
def _step_shocks(
    self,
    regimes: np.ndarray
    rng:np.random.Generator,
    exog:Optional[np.ndarray]=None,)-> np.ndarray:
    n_paths=regimes.shape[0]
    Z=np.empty((n_paths,self.p.n_assets))
    for k in np.unique(regimes):
        idx=np.flatnonzero(regimes==k)
    Z[idx]=self._copula_shocks(int(k),idx,size,rng)
    if self.cfg.link_mode=="exogenous_factor":
        if exog is None or self.factor_betas is None:
            raise ValueError("exogenous_factor mode needs exog shocks and factor_betas")
    b=self.fatcor_betas[regimes]
    Z=b*exog[:,None]+np.sqrt(np.clip(1.0-b**2,0.0,1.0))*Z
    return Z
def_variabce_shocks(self,regimes:)










