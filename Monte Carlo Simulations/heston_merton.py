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

