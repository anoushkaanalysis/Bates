from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Protocol, Sequence

import numpy as np
from scipy import special, stats

__all__ = [
    "HestonMertonParams",
    "SimConfig",
    "SimResult",
    "ScenarioSet",
    "RegimePathSource",
    "MarkovRegimePaths",
    "FixedRegimePath",
    "HestonMertonSimulator",
    "RegimeConditionalCalibrator",
    "nearest_psd_correlation",
    "rescale_drifts_to_target",
]

_EPS = 1e-12


def nearest_psd_correlation(R: np.ndarray, min_eig: float = 1e-8) -> np.ndarray:
    R = np.asarray(R, dtype=float)
    R = 0.5 * (R + R.T)
    w, V = np.linalg.eigh(R)
    w = np.clip(w, min_eig, None)
    A = (V * w) @ V.T
    d = np.sqrt(np.clip(np.diag(A), _EPS, None))
    A = A / np.outer(d, d)
    np.fill_diagonal(A, 1.0)
    return 0.5 * (A + A.T)


def _safe_cholesky(R: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.cholesky(R)
    except np.linalg.LinAlgError:
        return np.linalg.cholesky(nearest_psd_correlation(R))


def _gaussianize_ranks(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    n = x.shape[0]
    ranks = stats.rankdata(x, axis=0)
    return special.ndtri(ranks / (n + 1.0))


def _t_to_normal(t_vals: np.ndarray, nu: float) -> np.ndarray:
    u = special.stdtr(nu, t_vals)
    np.clip(u, 1e-12, 1.0 - 1e-12, out=u)
    return special.ndtri(u)


@dataclass
class HestonMertonParams:
    mu: np.ndarray
    kappa: np.ndarray
    theta: np.ndarray
    xi: np.ndarray
    rho: np.ndarray
    lam: np.ndarray
    mu_j: np.ndarray
    sigma_j: np.ndarray
    corr: np.ndarray
    nu: np.ndarray
    corr_v: Optional[np.ndarray] = None
    lam_c: Optional[np.ndarray] = None
    mu_jc: Optional[np.ndarray] = None
    sigma_jc: Optional[np.ndarray] = None
    beta_c: Optional[np.ndarray] = None
    asset_names: Optional[Sequence[str]] = None
    regime_names: Optional[Sequence[str]] = None

    def __post_init__(self) -> None:
        for name in ("mu", "kappa", "theta", "xi", "rho", "lam", "mu_j", "sigma_j"):
            setattr(self, name, np.atleast_2d(np.asarray(getattr(self, name), dtype=float)))
        self.corr = np.asarray(self.corr, dtype=float)
        if self.corr.ndim == 2:
            self.corr = self.corr[None, ...]
        self.nu = np.atleast_1d(np.asarray(self.nu, dtype=float))
        if self.corr_v is None:
            self.corr_v = self.corr.copy()
        self.corr_v = np.asarray(self.corr_v, dtype=float)
        if self.corr_v.ndim == 2:
            self.corr_v = self.corr_v[None, ...]

        K, N = self.mu.shape
        if self.lam_c is None:
            self.lam_c = np.zeros(K)
        if self.mu_jc is None:
            self.mu_jc = np.zeros(K)
        if self.sigma_jc is None:
            self.sigma_jc = np.zeros(K)
        if self.beta_c is None:
            self.beta_c = np.ones(N)
        self.lam_c = np.atleast_1d(np.asarray(self.lam_c, dtype=float))
        self.mu_jc = np.atleast_1d(np.asarray(self.mu_jc, dtype=float))
        self.sigma_jc = np.atleast_1d(np.asarray(self.sigma_jc, dtype=float))
        self.beta_c = np.atleast_1d(np.asarray(self.beta_c, dtype=float))

        if self.asset_names is None:
            self.asset_names = [f"asset_{i}" for i in range(N)]
        if self.regime_names is None:
            self.regime_names = [f"regime_{k}" for k in range(K)]
        self.validate()

    @property
    def n_regimes(self) -> int:
        return self.mu.shape[0]

    @property
    def n_assets(self) -> int:
        return self.mu.shape[1]

    def validate(self) -> None:
        K, N = self.n_regimes, self.n_assets
        for name in ("kappa", "theta", "xi", "rho", "lam", "mu_j", "sigma_j"):
            arr = getattr(self, name)
            if arr.shape != (K, N):
                raise ValueError(f"{name} has shape {arr.shape}, expected {(K, N)}")
        if self.corr.shape != (K, N, N):
            raise ValueError(f"corr has shape {self.corr.shape}, expected {(K, N, N)}")
        if self.corr_v.shape != (K, N, N):
            raise ValueError(f"corr_v has shape {self.corr_v.shape}, expected {(K, N, N)}")
        if self.nu.shape != (K,):
            raise ValueError(f"nu has shape {self.nu.shape}, expected {(K,)}")
        if np.any(self.kappa <= 1e-8):
            raise ValueError("kappa must be strictly positive (>1e-8)")
        if np.any(self.theta <= 0) or np.any(self.xi <= 0):
            raise ValueError("theta and xi must be strictly positive")
        if np.any(np.abs(self.rho) >= 1.0):
            raise ValueError("|rho| must be < 1")
        if np.any(self.lam < 0) or np.any(self.lam_c < 0):
            raise ValueError("jump intensities must be non-negative")
        if np.any(self.nu <= 2.0):
            raise ValueError("copula nu must exceed 2")

    def feller_report(self) -> np.ndarray:
        return 2.0 * self.kappa * self.theta - self.xi**2

    def subset(self, idx: Sequence[int]) -> "HestonMertonParams":
        idx = list(idx)
        return HestonMertonParams(
            mu=self.mu[:, idx],
            kappa=self.kappa[:, idx],
            theta=self.theta[:, idx],
            xi=self.xi[:, idx],
            rho=self.rho[:, idx],
            lam=self.lam[:, idx],
            mu_j=self.mu_j[:, idx],
            sigma_j=self.sigma_j[:, idx],
            corr=np.stack([nearest_psd_correlation(self.corr[k][np.ix_(idx, idx)])
                           for k in range(self.n_regimes)]),
            nu=self.nu.copy(),
            corr_v=np.stack([nearest_psd_correlation(self.corr_v[k][np.ix_(idx, idx)])
                             for k in range(self.n_regimes)]),
            lam_c=self.lam_c.copy(),
            mu_jc=self.mu_jc.copy(),
            sigma_jc=self.sigma_jc.copy(),
            beta_c=self.beta_c[idx],
            asset_names=[self.asset_names[i] for i in idx],
            regime_names=list(self.regime_names),
        )


def rescale_drifts_to_target(
    params: HestonMertonParams,
    target_mu: np.ndarray,
    ergodic_probs: np.ndarray,
    keep_spread: bool = True,
) -> HestonMertonParams:
    pi = np.asarray(ergodic_probs, dtype=float).reshape(-1)
    pi = pi / pi.sum()
    target_mu = np.asarray(target_mu, dtype=float).reshape(-1)
    current = pi @ params.mu
    new_mu = params.mu + (target_mu - current) if keep_spread else np.tile(target_mu, (params.n_regimes, 1))
    out = HestonMertonParams(**{**params.__dict__, "mu": new_mu})
    return out


class RegimePathSource(Protocol):
    n_regimes: int

    def sample_paths(self, n_paths: int, n_steps: int, rng: np.random.Generator) -> np.ndarray:
        ...


@dataclass
class MarkovRegimePaths:
    transition: np.ndarray
    initial: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.transition = np.asarray(self.transition, dtype=float)
        K = self.transition.shape[0]
        if self.transition.shape != (K, K):
            raise ValueError("transition must be square")
        if not np.allclose(self.transition.sum(axis=1), 1.0, atol=1e-8):
            raise ValueError("transition rows must sum to 1")
        if self.initial is None:
            self.initial = self.stationary()
        self.initial = np.asarray(self.initial, dtype=float)
        self.initial = self.initial / self.initial.sum()
        self._cum = np.cumsum(self.transition, axis=1)

    @property
    def n_regimes(self) -> int:
        return self.transition.shape[0]

    def stationary(self) -> np.ndarray:
        w, V = np.linalg.eig(self.transition.T)
        v = np.real(V[:, np.argmin(np.abs(w - 1.0))])
        v = np.abs(v)
        return v / v.sum()

    def sample_paths(self, n_paths: int, n_steps: int, rng: np.random.Generator) -> np.ndarray:
        out = np.empty((n_paths, n_steps), dtype=np.int16)
        state = rng.choice(self.n_regimes, size=n_paths, p=self.initial)
        for t in range(n_steps):
            u = rng.random(n_paths)
            state = (u[:, None] > self._cum[state]).sum(axis=1)
            out[:, t] = state
        return out


@dataclass
class FixedRegimePath:
    regime: int
    n_regimes: int
    schedule: Optional[Sequence[int]] = None

    def sample_paths(self, n_paths: int, n_steps: int, rng: np.random.Generator) -> np.ndarray:
        if self.schedule is not None:
            sched = np.asarray(self.schedule, dtype=np.int16)
            if sched.size != n_steps:
                raise ValueError("schedule length must equal n_steps")
            return np.tile(sched, (n_paths, 1))
        return np.full((n_paths, n_steps), self.regime, dtype=np.int16)


@dataclass
class SimConfig:
    n_paths: int = 20_000
    n_steps: int = 252
    dt: float = 1.0 / 252.0
    scheme: str = "qe"
    link_mode: str = "endogenous"
    record_every: int = 21
    antithetic: bool = False
    seed: Optional[int] = 20240915
    common_jumps: bool = True
    dtype: type = np.float64


@dataclass
class SimResult:
    log_returns: np.ndarray
    terminal_variance: np.ndarray
    realized_vol: np.ndarray
    max_drawdown: np.ndarray
    jump_count: np.ndarray
    regime_occupancy: np.ndarray
    snapshots: Optional[np.ndarray]
    snapshot_steps: Optional[np.ndarray]
    asset_names: Sequence[str]
    regime_names: Sequence[str]
    config: SimConfig

    @property
    def simple_returns(self) -> np.ndarray:
        return np.expm1(self.log_returns)


@dataclass
class ScenarioSet:
    X: np.ndarray
    p: np.ndarray
    names: Sequence[str]
    n_assets: int
    meta: Dict = field(default_factory=dict)

    @property
    def returns(self) -> np.ndarray:
        return self.X[:, : self.n_assets]

    def column(self, name: str) -> np.ndarray:
        return self.X[:, list(self.names).index(name)]

    def to_frame(self):
        import pandas as pd

        return pd.DataFrame(self.X, columns=list(self.names))


class HestonMertonSimulator:
    def __init__(
        self,
        params: HestonMertonParams,
        config: Optional[SimConfig] = None,
        factor_betas: Optional[np.ndarray] = None,
    ):
        self.p = params
        self.cfg = config or SimConfig()
        if self.cfg.scheme not in ("qe", "euler_ft"):
            raise ValueError("scheme must be 'qe' or 'euler_ft'")
        if self.cfg.link_mode not in ("endogenous", "exogenous_factor"):
            raise ValueError("link_mode must be 'endogenous' or 'exogenous_factor'")

        if factor_betas is not None:
            fb = np.atleast_2d(np.asarray(factor_betas, dtype=float))
            if fb.shape != (params.n_regimes, params.n_assets):
                raise ValueError("factor_betas must be (n_regimes, n_assets)")
            if np.any(np.abs(fb) > 1.0):
                raise ValueError("factor_betas are correlations to the common shock; need |b| <= 1")
            self.factor_betas = fb
        else:
            self.factor_betas = None

        self._chol = np.stack([_safe_cholesky(nearest_psd_correlation(params.corr[k]))
                               for k in range(params.n_regimes)])
        self._chol_v = np.stack([_safe_cholesky(nearest_psd_correlation(params.corr_v[k]))
                                 for k in range(params.n_regimes)])

    def _copula_shocks(self, k: int, n: int, rng: np.random.Generator) -> np.ndarray:
        if n == 0:
            return np.empty((0, self.p.n_assets))
        L = self._chol[k]
        g = rng.standard_normal((n, self.p.n_assets)) @ L.T
        nu = float(self.p.nu[k])
        if not np.isfinite(nu):
            return g
        w = rng.chisquare(nu, size=(n, 1)) / nu
        return _t_to_normal(g / np.sqrt(w), nu)

    def _step_shocks(
        self,
        regimes: np.ndarray,
        rng: np.random.Generator,
        exog: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        n_paths = regimes.shape[0]
        Z = np.empty((n_paths, self.p.n_assets))
        for k in np.unique(regimes):
            idx = np.flatnonzero(regimes == k)
            Z[idx] = self._copula_shocks(int(k), idx.size, rng)
        if self.cfg.link_mode=="exogenous_factor":
            if exog=none or self.factor_betas is None:
                raise ValueError: "exogenous factor_mode needs factor_betas"
                b=self.factor_betas[regimes]
                Z = b * exog[:, None] + np.sqrt(np.clip(1.0 - b**2, 0.0, 1.0)) * Z
        return Z

    def _variance_shocks(self, regimes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n_paths = regimes.shape[0]
        Xv = np.empty((n_paths, self.p.n_assets))
        for k in np.unique(regimes):
            idx = np.flatnonzero(regimes == k)
            Xv[idx] = rng.standard_normal((idx.size, self.p.n_assets)) @ self._chol_v[int(k)].T
        return Xv

    def simulate(
        self,
        regime_source: RegimePathSource,
        v0: Optional[np.ndarray] = None,
        exog_factor: Optional[np.ndarray] = None,
        regime_paths: Optional[np.ndarray] = None,

    ) -> SimResult:
        cfg, P = self.cfg, self.p
        rng = np.random.default_rng(cfg.seed)
        n_paths, n_steps, dt = cfg.n_paths, cfg.n_steps, cfg.dt
        N, K = P.n_assets, P.n_regimes

        if regime_paths is None:
            regime_paths = regime_source.sample_paths(n_paths, n_steps, rng)
        regime_paths = np.asarray(regime_paths)
        if regime_paths.shape != (n_paths, n_steps):
            raise ValueError(f"regime_paths must be {(n_paths, n_steps)}, got {regime_paths.shape}")

        if exog_factor is not None:
            exog_factor = _gaussianize_ranks(np.asarray(exog_factor, dtype=float))

        if v0 is None:
            v = P.theta[regime_paths[:, 0]].copy()
        else:
            v0 = np.asarray(v0, dtype=float)
            v = np.tile(v0, (n_paths, 1)) if v0.ndim == 1 else v0.copy()
        v = np.clip(v, 1e-10, None)

        logS = np.zeros((n_paths, N), dtype=cfg.dtype)

