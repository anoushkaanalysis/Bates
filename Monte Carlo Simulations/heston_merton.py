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

        var_integral = np.zeros((n_paths, N), dtype=cfg.dtype)
        jump_count = np.zeros((n_paths, N), dtype=np.int32)
        occupancy = np.zeros((n_paths, K), dtype=np.float32)

        record = cfg.record_every and cfg.record_every > 0
        snap_steps = (np.arange(cfg.record_every - 1, n_steps, cfg.record_every)
                      if record else np.array([], dtype=int))
        if record and snap_steps[-1] != n_steps - 1:
            snap_steps = np.append(snap_steps, n_steps - 1)
        snapshots = (np.empty((n_paths, snap_steps.size, N), dtype=np.float32)
                     if record else None)
        run_max = np.zeros((n_paths, N), dtype=cfg.dtype)
        max_dd = np.zeros((n_paths, N), dtype=cfg.dtype)
        snap_ptr = 0

        sqrt_dt = np.sqrt(dt)

        for t in range(n_steps):
            r = regime_paths[:, t]
            mu = P.mu[r]
            kappa = P.kappa[r]
            theta = P.theta[r]
            xi = P.xi[r]
            rho = P.rho[r]
            lam = P.lam[r]
            mu_j = P.mu_j[r]
            sig_j = P.sigma_j[r]

            exog_t = exog_factor[:, t] if exog_factor is not None else None
            Z = self._step_shocks(r, rng, exog_t)

            jump = np.zeros((n_paths, N))
            comp = np.zeros((n_paths, N))
            if np.any(lam > 0):
                n_j = rng.poisson(lam * dt)
                jump += n_j * mu_j + np.sqrt(n_j) * sig_j * rng.standard_normal((n_paths, N))
                comp += lam * (np.exp(mu_j + 0.5 * sig_j**2) - 1.0)
                jump_count += n_j
            if cfg.common_jumps and np.any(P.lam_c > 0):
                lam_c = P.lam_c[r][:, None]
                mu_jc = P.mu_jc[r][:, None]
                sig_jc = P.sigma_jc[r][:, None]
                n_c = rng.poisson(lam_c * dt)
                y_c = n_c * mu_jc + np.sqrt(n_c) * sig_jc * rng.standard_normal((n_paths, 1))
                b = P.beta_c[None, :]
                jump += b * y_c
                comp += lam_c * (np.exp(b * mu_jc + 0.5 * (b * sig_jc) ** 2) - 1.0)
                jump_count += (n_c * (b != 0)).astype(np.int32)

            Xv = self._variance_shocks(r, rng)
            if cfg.scheme == "qe":
                v_new = self._qe_variance(v, kappa, theta, xi, dt, Xv)
                K0 = -rho * kappa * theta * dt / xi
                g = 0.5
                K1 = g * dt * (kappa * rho / xi - 0.5) - rho / xi
                K2 = g * dt * (kappa * rho / xi - 0.5) + rho / xi
                K3 = g * dt * (1.0 - rho**2)
                K4 = g * dt * (1.0 - rho**2)
                incr = ((mu - comp) * dt + K0 + K1 * v + K2 * v_new
                        + np.sqrt(np.clip(K3 * v + K4 * v_new, 0.0, None)) * Z + jump)
                var_integral += 0.5 * (v + v_new) * dt
                v = v_new
            else:
                vp = np.clip(v, 0.0, None)
                Zv = rho * Z + np.sqrt(1.0 - rho**2) * Xv
                incr = ((mu - comp - 0.5 * vp) * dt + np.sqrt(vp * dt) * Z + jump)
                v = v + kappa * (theta - vp) * dt + xi * np.sqrt(vp) * sqrt_dt * Zv
                var_integral += vp * dt

            logS += incr
            run_max = np.maximum(run_max, logS)
            max_dd = np.minimum(max_dd, logS - run_max)

            if record and snap_ptr < snap_steps.size and t == snap_steps[snap_ptr]:
                snapshots[:, snap_ptr, :] = logS
                snap_ptr += 1

        horizon = n_steps * dt
        realized_vol = np.sqrt(np.clip(var_integral, 0.0, None) / horizon)
        for k in range(K):
            occupancy[:, k] = (regime_paths == k).sum(axis=1)
        occupancy /= n_steps

        return SimResult(
            log_returns=logS,
            terminal_variance=np.clip(v, 0.0, None),
            realized_vol=realized_vol,
            max_drawdown=np.expm1(max_dd),
            jump_count=jump_count,
            regime_occupancy=occupancy,
            snapshots=snapshots,
            snapshot_steps=snap_steps if record else None,
            asset_names=P.asset_names,
            regime_names=P.regime_names,
            config=cfg,
        )

    @staticmethod
    def _qe_variance(v, kappa, theta, xi, dt, Xv, psi_c: float = 1.5):
        E = np.exp(-kappa * dt)
        m = theta + (v - theta) * E
        m = np.clip(m, 1e-14, None)
        s2 = (v * xi**2 * E * (1.0 - E) / kappa
              + theta * xi**2 * (1.0 - E) ** 2 / (2.0 * kappa))
        psi = np.clip(s2 / m**2, 1e-10, 1e10)

        Zv = Xv
        Uv = special.ndtr(Xv)

        inv_psi = 2.0 / np.maximum(psi, 1e-10)
        disc = np.clip(inv_psi * (inv_psi - 1.0), 0.0, None)
        b2 = np.clip(inv_psi - 1.0 + np.sqrt(disc), 0.0, None)
        a = m / (1.0 + b2)
        v_quad = a * (np.sqrt(b2) + Zv) ** 2

        p_atom = np.clip((psi - 1.0) / (psi + 1.0), 0.0, 1.0 - 1e-12)
        beta = (1.0 - p_atom) / m
        v_exp = np.where(Uv <= p_atom, 0.0,
                         np.log(np.clip((1.0 - p_atom) / np.maximum(1.0 - Uv, 1e-14), 1.0, None))
                         / np.maximum(beta, 1e-14))

        return np.where(psi <= psi_c, v_quad, v_exp)

    def to_scenario_set(
        self,
        res: SimResult,
        weights_for_market: Optional[np.ndarray] = None,
        include_aux: bool = True,
    ) -> ScenarioSet:
        N = res.log_returns.shape[1]
        cols = [np.expm1(res.log_returns)]
        names = list(res.asset_names)

        if include_aux:
            w = (np.full(N, 1.0 / N) if weights_for_market is None
                 else np.asarray(weights_for_market, dtype=float))
            w = w / w.sum()
            mkt = np.expm1(res.log_returns) @ w
            cols += [
                mkt[:, None],
                res.realized_vol.mean(axis=1, keepdims=True),
                res.max_drawdown.min(axis=1, keepdims=True),
                res.jump_count.sum(axis=1, keepdims=True).astype(float),
                res.regime_occupancy.astype(float),
            ]
            names += ["_mkt_return", "_avg_realized_vol", "_worst_drawdown", "_jump_count"]
            names += [f"_occ_{nm}" for nm in res.regime_names]

        X = np.hstack(cols)
        n = X.shape[0]
        return ScenarioSet(
            X=X,
            p=np.full(n, 1.0 / n),
            names=names,
            n_assets=N,
            meta={
                "horizon_years": res.config.n_steps * res.config.dt,
                "scheme": res.config.scheme,
                "link_mode": res.config.link_mode,
                "seed": res.config.seed,
                "engine": "heston_merton_v1",
            },
        )


class RegimeConditionalCalibrator:
    def __init__(
        self,
        returns,
        gamma,
        dt: float = 1.0 / 252.0,
        rv_window: int = 21,
        jump_threshold: float = 4.0,
        shrink_n0: float = 250.0,
    ):
        try:
            import pandas as pd

            if isinstance(returns, pd.DataFrame):
                self.asset_names = list(returns.columns)
                returns = returns.to_numpy(dtype=float)
            else:
                self.asset_names = None
        except ImportError:
            self.asset_names = None

        self.r = np.asarray(returns, dtype=float)
        self.gamma = np.asarray(gamma, dtype=float)
        if self.gamma.shape[0] != self.r.shape[0]:
            raise ValueError("returns and gamma must have the same number of rows")
        self.dt = dt
        self.rv_window = rv_window
        self.c = jump_threshold
        self.shrink_n0 = shrink_n0
        self.T, self.N = self.r.shape
        self.K = self.gamma.shape[1]
        if self.asset_names is None:
            self.asset_names = [f"asset_{i}" for i in range(self.N)]

    def _bipower_sigma(self) -> np.ndarray:
        a = np.abs(self.r)
        bp = (np.pi / 2.0) * a[1:] * a[:-1]
        bp = np.vstack([bp[:1], bp])
        w = self.rv_window
        csum = np.cumsum(np.vstack([np.zeros((1, self.N)), bp]), axis=0)
        roll = np.full_like(bp, np.nan)
        roll[w - 1:] = (csum[w:] - csum[:-w]) / w
        roll[: w - 1] = roll[w - 1]
        return np.sqrt(np.clip(roll, 1e-14, None))

    def _split_jumps(self):
        sig = self._bipower_sigma()
        is_jump = np.abs(self.r) > self.c * sig
        diffusive = np.where(is_jump, 0.0, self.r)
        return diffusive, is_jump, sig

    def _realized_variance(self, diffusive: np.ndarray) -> np.ndarray:
        w = self.rv_window
        x2 = diffusive**2
        csum = np.cumsum(np.vstack([np.zeros((1, self.N)), x2]), axis=0)
        rv = np.full_like(x2, np.nan)
        rv[w - 1:] = (csum[w:] - csum[:-w]) / w / self.dt
        rv[: w - 1] = rv[w - 1]
        return np.clip(rv, 1e-8, None)

    @staticmethod
    def _wmean(x, w, axis=0):
        w = w / np.clip(w.sum(), _EPS, None)
        return np.nansum(x * w.reshape(-1, *([1] * (x.ndim - 1))), axis=axis)

    def fit(
        self,
        mu: Optional[np.ndarray] = None,
        enforce_feller: bool = False,
        min_nu: float = 3.0,
        max_nu: float = 30.0,
    ) -> HestonMertonParams:
        diffusive, is_jump, _ = self._split_jumps()
        rv = self._realized_variance(diffusive)
        K, N, dt, w = self.K, self.N, self.dt, self.rv_window

        theta = np.zeros((K, N))
        kappa = np.zeros((K, N))
        xi = np.zeros((K, N))
        rho = np.zeros((K, N))
        lam = np.zeros((K, N))
        mu_j = np.zeros((K, N))
        sig_j = np.zeros((K, N))

        idx = np.arange(w - 1, self.T, w)
        rv_no = rv[idx]
        g_no = self.gamma[idx]
        d_rv = np.diff(rv, axis=0)

        for k in range(K):
            gk = self.gamma[:, k]
            theta[k] = self._wmean(rv, gk)

            x, y = rv_no[:-1], rv_no[1:]
            wk = g_no[1:, k]
            step = w * dt
            for i in range(N):
                b_raw, a = self._wls(x[:, i], y[:, i], wk)

                v_bar = max(self._wmean(x[:, i], wk), 1e-10)
                noise_var = 2.0 * v_bar**2 / w
                var_x = max(self._wmean((x[:, i] - self._wmean(x[:, i], wk)) ** 2, wk), 1e-14)
                reliability = float(np.clip((var_x - noise_var) / var_x, 0.2, 1.0))
                b = float(np.clip(b_raw / reliability, 1e-4, 0.999))
                kappa[k, i] = -np.log(b) / step

                resid = y[:, i] - (a + b_raw * x[:, i])
                scale = np.sqrt(np.clip(x[:, i] * step, 1e-12, None))
                gross = self._wmean((resid / scale) ** 2, wk)
                noise_share = self._wmean(2.0 * x[:, i] * (1.0 + b**2) / (w**2 * dt), wk)
                xi[k, i] = np.sqrt(max(gross - noise_share, 1e-4))

            gk2 = gk[1:]
            for i in range(N):
                rho[k, i] = self._wcorr(diffusive[1:, i], d_rv[:, i], gk2)
            rho[k] = np.clip(rho[k], -0.95, 0.95)

            for i in range(N):
                mask = is_jump[:, i]
                wj = gk[mask]
                n_eff = wj.sum()
                lam[k, i] = n_eff / max(gk.sum(), _EPS) / dt
                if n_eff > 2.0:
                    jr = self.r[mask, i]
                    m1 = self._wmean(jr, wj)
                    m2 = self._wmean((jr - m1) ** 2, wj)
                    mu_j[k, i] = m1
                    sig_j[k, i] = np.sqrt(max(m2, 1e-8))
                else:
                    mu_j[k, i] = 0.0
                    sig_j[k, i] = max(np.sqrt(theta[k, i] * dt) * 3.0, 1e-4)

        kappa = np.clip(kappa, 0.5, 50.0)
        theta = np.clip(theta, 1e-6, None)
        xi = np.clip(xi, 1e-3, None)
        if enforce_feller:
            cap = np.sqrt(2.0 * kappa * theta) * 0.99
            xi = np.minimum(xi, cap)

        corr, nu = self._fit_copula(diffusive, rv, min_nu, max_nu)
        lam_c, mu_jc, sig_jc, beta_c = self._fit_common_jumps(is_jump, diffusive)

        if mu is None:
            mu = np.zeros((K, N))
        mu = np.atleast_2d(np.asarray(mu, dtype=float))
        if mu.shape == (1, N) and K > 1:
            mu = np.tile(mu, (K, 1))

        return HestonMertonParams(
            mu=mu, kappa=kappa, theta=theta, xi=xi, rho=rho,
            lam=lam, mu_j=mu_j, sigma_j=sig_j,
            corr=corr, nu=nu,
            lam_c=lam_c, mu_jc=mu_jc, sigma_jc=sig_jc, beta_c=beta_c,
            asset_names=self.asset_names,
        )

    def _fit_copula(self, diffusive, rv, min_nu, max_nu):
        u_std = diffusive / np.sqrt(np.clip(rv * self.dt, 1e-14, None))
        labels = self.gamma.argmax(axis=1)
        K, N = self.K, self.N

        pooled = self._tau_corr(u_std)
        corr = np.zeros((K, N, N))
        nu = np.zeros(K)
        for k in range(K):
            m = labels == k
            n_k = int(m.sum())
            if n_k < max(3 * N, 30):
                corr[k] = pooled
                nu[k] = 8.0
                continue
            Rk = self._tau_corr(u_std[m])
            d = n_k / (n_k + self.shrink_n0)
            corr[k] = nearest_psd_correlation(d * Rk + (1.0 - d) * pooled)
            nu[k] = self._profile_nu(u_std[m], corr[k], min_nu, max_nu)
        return corr, nu

    @staticmethod
    def _tau_corr(u: np.ndarray) -> np.ndarray:
        N = u.shape[1]
        R = np.eye(N)
        for i in range(N):
            for j in range(i + 1, N):
                tau = stats.kendalltau(u[:, i], u[:, j]).statistic
                if not np.isfinite(tau):
                    tau = 0.0
                R[i, j] = R[j, i] = np.sin(np.pi * tau / 2.0)
        return nearest_psd_correlation(R)

    @staticmethod
    def _profile_nu(u: np.ndarray, R: np.ndarray, min_nu: float, max_nu: float) -> float:
        n, d = u.shape
        ranks = stats.rankdata(u, axis=0) / (n + 1.0)
        Rinv = np.linalg.inv(R)
        _, logdet = np.linalg.slogdet(R)
        best, best_ll = 8.0, -np.inf
        for nu in np.arange(min_nu, max_nu + 1.0, 1.0):
            x = stats.t.ppf(ranks, nu)
            q = np.einsum("ij,jk,ik->i", x, Rinv, x)
            ll = n * (special.gammaln((nu + d) / 2.0)
                      + (d - 1) * special.gammaln(nu / 2.0)
                      - d * special.gammaln((nu + 1) / 2.0)
                      - 0.5 * logdet)
            ll += (-(nu + d) / 2.0 * np.log1p(q / nu)).sum()
            ll += ((nu + 1) / 2.0 * np.log1p(x**2 / nu)).sum()
            if ll > best_ll:
                best_ll, best = ll, float(nu)
        return best

    def _fit_common_jumps(self, is_jump, diffusive):
        K, N = self.K, self.N
        frac = is_jump.mean(axis=1)
        co = frac >= max(0.5, 2.0 / N)
        lam_c = np.zeros(K)
        mu_jc = np.zeros(K)
        sig_jc = np.zeros(K)
        cross = np.where(is_jump, self.r, np.nan)
        for k in range(K):
            gk = self.gamma[:, k]
            wj = gk[co]
            n_eff = wj.sum()
            lam_c[k] = n_eff / max(gk.sum(), _EPS) / self.dt
            if n_eff > 2.0:
                y = np.nanmean(cross[co], axis=1)
                y = np.where(np.isfinite(y), y, 0.0)
                m1 = self._wmean(y, wj)
                mu_jc[k] = m1
                sig_jc[k] = np.sqrt(max(self._wmean((y - m1) ** 2, wj), 1e-8))
            else:
                mu_jc[k], sig_jc[k] = 0.0, 1e-3
        if co.sum() >= 3:
            avg = np.nanmean(self.r[co], axis=0)
            avg = np.where(np.isfinite(avg), avg, 0.0)
            pooled = float(np.mean(avg))
            if abs(pooled) < 1e-8:
                beta_c = np.ones(N)
            else:
                beta_c = np.clip(avg / pooled, -2.0, 3.0)
        else:
            beta_c = np.ones(N)
        return lam_c, mu_jc, sig_jc, beta_c

    @staticmethod
    def _wls(x, y, w):
        w = np.asarray(w, dtype=float)
        w = w / max(w.sum(), _EPS)
        xm, ym = (w * x).sum(), (w * y).sum()
        cov = (w * (x - xm) * (y - ym)).sum()
        var = (w * (x - xm) ** 2).sum()
        b = cov / max(var, _EPS)
        return b, ym - b * xm

    @staticmethod
    def _wcorr(x, y, w):
        w = np.asarray(w, dtype=float)
        w = w / max(w.sum(), _EPS)
        xm, ym = (w * x).sum(), (w * y).sum()
        cxy = (w * (x - xm) * (y - ym)).sum()
        cxx = (w * (x - xm) ** 2).sum()
        cyy = (w * (y - ym) ** 2).sum()
        return float(cxy / max(np.sqrt(cxx * cyy), _EPS))


def diagnostics(res: SimResult, params: HestonMertonParams, target_mu=None):
    import pandas as pd

    r = res.simple_returns
    lr = res.log_returns
    horizon = res.config.n_steps * res.config.dt
    out = pd.DataFrame(
        {
            "E[R] ann": (1.0 + r.mean(axis=0)) ** (1.0 / horizon) - 1.0,
            "vol ann": lr.std(axis=0, ddof=1) / np.sqrt(horizon),
            "skew(log)": stats.skew(lr, axis=0),
            "exc kurt(log)": stats.kurtosis(lr, axis=0),
            "VaR 95": np.percentile(r, 5, axis=0),
            "CVaR 95": np.array([r[r[:, i] <= np.percentile(r[:, i], 5), i].mean()
                                 for i in range(r.shape[1])]),
            "med maxDD": np.median(res.max_drawdown, axis=0),
            "E[jumps]": res.jump_count.mean(axis=0),
            "min Feller": params.feller_report().min(axis=0),
        },
        index=list(res.asset_names),
    )
    if target_mu is not None:
        out["target E[R]"] = np.asarray(target_mu, dtype=float)
        out["drift err"] = out["E[R] ann"] - out["target E[R]"]
    return out


def realized_correlation(res: SimResult, params: Optional[HestonMertonParams] = None,
                         regime: Optional[int] = None):
    import pandas as pd

    emp = np.corrcoef(res.log_returns.T)
    df = pd.DataFrame(emp, index=list(res.asset_names), columns=list(res.asset_names))
    if params is None or regime is None:
        return df
    tgt = pd.DataFrame(params.corr[regime], index=list(res.asset_names),
                       columns=list(res.asset_names))
    iu = np.triu_indices_from(emp, k=1)
    print(f"input off-diag mean {tgt.to_numpy()[iu].mean():.3f} | "
          f"realised {emp[iu].mean():.3f} | "
          f"ratio {emp[iu].mean() / max(tgt.to_numpy()[iu].mean(), 1e-9):.3f}")
    return df


def max_attainable_correlation(params: HestonMertonParams, regime: int):
    import pandas as pd

    P = params
    k = regime
    idio = P.lam[k] * (P.mu_j[k] ** 2 + P.sigma_j[k] ** 2)
    cj = float(P.lam_c[k] * (P.mu_jc[k] ** 2 + P.sigma_jc[k] ** 2))
    var = P.theta[k] + idio + P.beta_c**2 * cj
    shared = np.sqrt(np.outer(P.theta[k], P.theta[k])) + np.outer(P.beta_c, P.beta_c) * cj
    M = shared / np.sqrt(np.outer(var, var))
    np.fill_diagonal(M, 1.0)
    return pd.DataFrame(np.clip(M, -1, 1), index=list(P.asset_names), columns=list(P.asset_names))


def solve_copula_for_target_correlation(
    params: HestonMertonParams,
    regime: int,
    target_corr: np.ndarray,
    n_pilot: int = 10_000,
    n_steps: int = 252,
    dt: float = 1.0 / 252.0,
    max_iter: int = 6,
    tol: float = 0.01,
    damping: float = 1.0,
    move_corr_v: bool = True,
    seed: int = 1234,
    verbose: bool = True,
) -> HestonMertonParams:
    target = nearest_psd_correlation(np.asarray(target_corr, dtype=float))
    iu = np.triu_indices(params.n_assets, k=1)

    ceiling = max_attainable_correlation(params, regime).to_numpy()
    infeasible = target[iu] > ceiling[iu] + 1e-9
    if verbose and infeasible.any():
        print(f"  feasibility: {infeasible.sum()} of {iu[0].size} pairs above the analytic "
              f"ceiling; worst gap {np.max(target[iu] - ceiling[iu]):.3f}. "
              f"Cut idiosyncratic jump variance or raise the common-jump loadings.")

    R = params.corr[regime].copy()
    Rv = params.corr_v[regime].copy()
    prev_err = np.inf
    stalls = 0
    src = FixedRegimePath(regime, params.n_regimes)
    cfg = SimConfig(n_paths=n_pilot, n_steps=n_steps, dt=dt, scheme="qe",
                    record_every=0, seed=seed)

    for it in range(max_iter):
        trial = HestonMertonParams(**{
            **params.__dict__,
            "corr": np.where(np.arange(params.n_regimes)[:, None, None] == regime,
                             R[None], params.corr),
            "corr_v": np.where(np.arange(params.n_regimes)[:, None, None] == regime,
                               Rv[None], params.corr_v),
        })
        res = HestonMertonSimulator(trial, cfg).simulate(src, v0=params.theta[regime])
        emp = np.corrcoef(res.log_returns.T)
        err = target[iu] - emp[iu]
        max_err = np.abs(err).max()
        if verbose:
            print(f"  iter {it}: mean realised {emp[iu].mean():.3f} "
                  f"target {target[iu].mean():.3f} max|err| {max_err:.3f}")
        if max_err < tol:
            break
        if prev_err - max_err < 1e-3:
            stalls += 1
            if stalls >= 2:
                if verbose:
                    print("  stalled: no further improvement, stopping at the model's ceiling.")
                break
        else:
            stalls = 0
        prev_err = max_err
        upd = np.zeros_like(R)
        upd[iu] = damping * err
        upd = upd + upd.T
        R = nearest_psd_correlation(np.clip(R + upd, -0.99, 0.99))
        if move_corr_v:
            Rv = nearest_psd_correlation(np.clip(Rv + upd, -0.99, 0.99))

    if np.abs(R[iu]).max() > 0.985:
        print("  WARNING: copula correlation pinned at the bound. The target realised "
              "correlation is unreachable given the idiosyncratic jump intensity.")

    out_corr = params.corr.copy()
    out_corr_v = params.corr_v.copy()
    out_corr[regime] = R
    out_corr_v[regime] = Rv
    return HestonMertonParams(**{**params.__dict__, "corr": out_corr, "corr_v": out_corr_v})


def fit_drift_offsets(
    sim: "HestonMertonSimulator",
    regime_source: RegimePathSource,
    target_mu: np.ndarray,
    n_pilot: int = 20_000,
    **sim_kwargs,
) -> HestonMertonParams:
    cfg = sim.cfg
    pilot_cfg = SimConfig(**{**cfg.__dict__, "n_paths": n_pilot, "record_every": 0})
    pilot = HestonMertonSimulator(sim.p, pilot_cfg, sim.factor_betas)
    res = pilot.simulate(regime_source, **sim_kwargs)
    T = pilot_cfg.n_steps * pilot_cfg.dt

    realised = np.log(np.mean(np.exp(res.log_returns), axis=0))
    c = (np.asarray(target_mu, dtype=float) * T - realised) / T
    return HestonMertonParams(**{**sim.p.__dict__, "mu": sim.p.mu + c})


def tail_dependence(res: SimResult, q: float = 0.05) -> np.ndarray:
    r = res.log_returns
    n, N = r.shape
    thr = np.percentile(r, q * 100, axis=0)
    below = r < thr
    M = np.eye(N)
    for i in range(N):
        for j in range(N):
            if i != j:
                denom = below[:, i].sum()
                M[i, j] = below[below[:, i], j].sum() / max(denom, 1)
    return M


def _demo():
    import pandas as pd

    rng = np.random.default_rng(7)
    names = ["MSFT", "JNJ", "XOM", "JPM", "AGG", "GLD"]
    N, K = len(names), 3
    regime_names = ["expansion", "slowdown", "crisis"]

    theta = np.array([
        [0.14**2, 0.11**2, 0.20**2, 0.17**2, 0.05**2, 0.13**2],
        [0.22**2, 0.15**2, 0.28**2, 0.26**2, 0.07**2, 0.16**2],
        [0.42**2, 0.26**2, 0.48**2, 0.55**2, 0.11**2, 0.24**2],
    ])
    kappa = np.array([[4.0] * N, [5.0] * N, [8.0] * N])
    xi = np.sqrt(2 * kappa * theta) * np.array([[0.7]] * K)
    rho = np.array([[-0.65, -0.45, -0.50, -0.70, -0.10, 0.05]] * K)
    lam = np.array([[0.8] * N, [1.5] * N, [4.0] * N])
    daily_sig = np.sqrt(theta / 252.0)
    mu_j = -1.5 * daily_sig
    sig_j = 3.0 * daily_sig
    mu = np.array([
        [0.13, 0.08, 0.10, 0.12, 0.035, 0.04],
        [0.05, 0.05, 0.03, 0.02, 0.045, 0.07],
        [-0.18, -0.06, -0.20, -0.28, 0.055, 0.15],
    ])

    base = np.array([
        [1.00, 0.45, 0.40, 0.55, -0.15, 0.05],
        [0.45, 1.00, 0.35, 0.40, 0.05, 0.10],
        [0.40, 0.35, 1.00, 0.45, -0.10, 0.20],
        [0.55, 0.40, 0.45, 1.00, -0.20, 0.00],
        [-0.15, 0.05, -0.10, -0.20, 1.00, 0.30],
        [0.05, 0.10, 0.20, 0.00, 0.30, 1.00],
    ])

    def blend(R, toward, w):
        eq = np.full_like(R, toward)
        np.fill_diagonal(eq, 1.0)
        return nearest_psd_correlation((1 - w) * R + w * eq)

    corr = np.stack([base, blend(base, 0.55, 0.35), blend(base, 0.85, 0.75)])
    corr_v = np.stack([blend(base, 0.70, 0.50), blend(base, 0.75, 0.60), blend(base, 0.90, 0.80)])
    nu = np.array([12.0, 8.0, 4.0])

    params = HestonMertonParams(
        mu=mu, kappa=kappa, theta=theta, xi=xi, rho=rho,
        lam=lam, mu_j=mu_j, sigma_j=sig_j, corr=corr, corr_v=corr_v, nu=nu,
        lam_c=np.array([0.3, 0.8, 3.0]),
        mu_jc=np.array([-0.02, -0.035, -0.07]),
        sigma_jc=np.array([0.02, 0.04, 0.07]),
        beta_c=np.array([1.1, 0.6, 1.2, 1.4, -0.2, -0.3]),
        asset_names=names, regime_names=regime_names,
    )

    print("analytic correlation ceiling in crisis (jump-block feasibility):")
    print(max_attainable_correlation(params, 2).round(2), "\n")

    print("Feller 2*kappa*theta - xi^2 (min over regimes):")
    print(pd.Series(params.feller_report().min(axis=0), index=names).round(4), "\n")

    Pm = np.array([
        [0.985, 0.013, 0.002],
        [0.030, 0.955, 0.015],
        [0.010, 0.070, 0.920],
    ])
    src = MarkovRegimePaths(Pm)
    print("stationary regime probs:", np.round(src.stationary(), 3), "\n")

    view = np.array([0.095, 0.065, 0.070, 0.080, 0.040, 0.055])
    params = rescale_drifts_to_target(params, view, src.stationary())

    cfg = SimConfig(n_paths=20_000, n_steps=252, scheme="qe", record_every=21, seed=42)
    sim = HestonMertonSimulator(params, cfg)
    params = fit_drift_offsets(sim, src, view, n_pilot=20_000)
    sim = HestonMertonSimulator(params, cfg)
    res = sim.simulate(src)

    print("=== base case (unconditional) ===")
    print(diagnostics(res, params, target_mu=np.expm1(view)).round(4), "\n")

    print("wiring test: single-regime correlation pass-through (crisis)")
    probe = HestonMertonSimulator(params, SimConfig(n_paths=10_000, n_steps=252,
                                                    scheme="qe", record_every=0, seed=99))
    res_probe = probe.simulate(FixedRegimePath(2, 3), v0=params.theta[2])
    realized_correlation(res_probe, params, regime=2)

    print("\ninverting the copula so REALISED crisis correlation matches the target:")
    target_crisis = params.corr[2].copy()
    params = solve_copula_for_target_correlation(
        params, regime=2, target_corr=target_crisis, n_pilot=6_000, max_iter=3)
    sim = HestonMertonSimulator(params, cfg)
    res_probe2 = HestonMertonSimulator(
        params, SimConfig(n_paths=10_000, n_steps=252, scheme="qe", record_every=0, seed=99)
    ).simulate(FixedRegimePath(2, 3), v0=params.theta[2])
    print("after solve: ", end="")
    realized_correlation(res_probe2, HestonMertonParams(**{**params.__dict__,
                                                          "corr": np.where(
                                                              np.arange(3)[:, None, None] == 2,
                                                              target_crisis[None], params.corr)}),
                         regime=2)
    res = sim.simulate(src)
    print()

    ss = sim.to_scenario_set(res)
    print("scenario matrix:", ss.X.shape, "| prior sums to", round(ss.p.sum(), 10))
    print("columns:", list(ss.names), "\n")

    stress_src = FixedRegimePath(regime=2, n_regimes=3)
    res_s = sim.simulate(stress_src, v0=params.theta[2])
    print("=== stress: crisis regime held for 12m ===")
    print(diagnostics(res_s, params).round(4), "\n")

    print("lower 5% tail co-exceedance, base:")
    print(pd.DataFrame(tail_dependence(res), index=names, columns=names).round(2), "\n")
    print("lower 5% tail co-exceedance, crisis:")
    print(pd.DataFrame(tail_dependence(res_s), index=names, columns=names).round(2))


if __name__ == "__main__":
    _demo()


