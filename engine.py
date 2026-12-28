## Market Simulation, Portfolio Optimization, Monte Carlo and Stress Tests
import numpy as np
from scipy.optimize import minimize

DAYS = 252
ASSETS = ["Tech Equity","Blue-Chip Equity", "Sovereign Bonds", "Gold", "Crypto", "Commodities", "Real Estate", "EM Equity"]
MU = [.13, .09, .04, .06, .25, .06, .08, .10]
VOL = [.28, .17, .07, .15, .70, .22, .19, .23]
_UPPER = [.75, -.30, .02, .60, .20, .55, .65,
          -.30, .05, .25, .30, .65, .70,
          .25, -.05, -.20, .20, -.05,
          .10, .35, .10, .15,
          .20, .20, .30,
          .20, .40,
          .45]
CORR = np.eye(8)
CORR[np.triu_indices(8, 1)] = _UPPER
CORR = np.maximum(CORR, CORR.T) + np.minimum(CORR, CORR.T) - np.diag(np.ones(8))

# Per asset, same order as ASSETS: day-one jump, annual drift change, vol multiplier
SCENARIOS = {
    "Calm market": None,
    "Market crash": dict(
        jump=[-.25, -.18, .04, .03, -.40, -.15, -.20, -.25],
        drift=[-.15, -.10, .02, .03, -.30, -.10, -.10, -.15],
        vol=[2, 1.8, 1.2, 1.3, 1.8, 1.5, 1.7, 1.8]),
    "Inflation shock": dict(
        jump=[-.12, -.07, -.10, .08, -.15, .15, -.10, -.08],
        drift=[-.10, -.05, -.06, .06, -.10, .12, -.06, -.05],
        vol=[1.4, 1.3, 1.8, 1.3, 1.3, 1.4, 1.4, 1.4]),
    "Correlation breakdown": dict(
        jump=[-.08, -.07, -.05, -.06, -.15, -.07, -.08, -.09],
        drift=[-.05] * 8,
        vol=[1.5] * 8),
}

# Listed stocks: (expected return, volatility, correlation loading on Tech Equity).
# NVIDIA, Apple, Microsoft and Alphabet volatilities are Parkinson estimates from 52-week ranges:
# 118.27-242.95, 242.60-360.82 347.88-558.04 and 259.17-407.75. Everything else is an assumption.
STOCKS = {"NVIDIA": (.18, .43, .85), "SpaceX": (.15, .60, .6),
          "Anthropic": (.18, .70, .65), "Apple": (.12, .24, .75),
          "Microsoft": (.13, .28, .8), "Alphabet": (.13, .27, .75),
          "Tesla": (.12, .50, .6)}

def repair_corr(c):
    ##Return the closest usable (positive definite) correlation matrix.
    vals, vecs = np.linalg.eigh(c)
    if vals.min() > 1e-6:
        return c, False
    c = (vecs * np.clip(vals, 1e-4, None)) @ vecs.T
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d), True

def stress(name, idx, mu, vol, corr):
    ##Apply a scenario. idx maps the chosen assets into the 8-asset tables.
    s = SCENARIOS[name]
    if s is None:
        return mu, vol, corr, np.zeros(len(mu))
    c = corr.copy()
    names = [ASSETS[i] for i in idx]
    risky = np.array([n not in ("Sovereign Bonds", "Gold") for n in names])
    eq_bond = np.array([("Equity" in n) or n in ("Sovereign Bonds", "Real Estate")
                       for n in names])
    eq_bond = eq_bond | np.isin(names, list(STOCKS))
    if name == "Market crash":
        m = np.outer(risky, risky)
        c[m] = .2 * c[m] + .8 * .85
    elif name == "Inflation shock":
        c[np.outer(eq_bond, eq_bond)] = .6
    else:
        c = .2 * c + .8 * .9
    np.fill_diagonal(c, 1)
    return (mu + np.array(s["drift"])[idx], vol * np.array(s["vol"])[idx],
            repair_corr(c)[0], np.array(s["jump"])[idx])

## How strongly each asset (ASSETS order) reacts to a market-wide jump
SENSITIVITY = [1, .75, -.15, -.1, 1.6, .6, .8, 1]

def simulate(mu, vol, corr, days, paths=1, df=5, seed=42, merton=None):
    ##Daily log returns, shape (paths, days, assets). df=None gives Gaussian tails.
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((paths, days, len(mu))) @ np.linalg.cholesky(corr).T
    if df:  ##Shared chi-square draw: assets have extreme days together
        z *= np.sqrt((df - 2) / rng.chisquare(df, (paths, days, 1)))
    r = (mu - .5 * vol**2) / DAYS + vol / np.sqrt(DAYS) * z
    if merton:  ##Merton jump-diffusion: Poisson events shared by all assets
        lam, size, sens = merton
        m, s = size * sens, abs(size) / 3 * sens
        jrng = np.random.default_rng(seed + 1)
        n = jrng.poisson(lam / DAYS, (paths, days, 1))
        r += n * m + np.sqrt(n) * s * jrng.standard_normal((paths, days, 1))
        r -= lam * np.expm1(m + .5 * s**2) / DAYS  ##Keeps expected return at mu
    return r

def stats(w, mu, cov, rf):
    ret, risk = w @ mu, np.sqrt(w @ cov @ w)
    return ret, risk, (ret - rf) / risk

def _solve(fun, n, cap, extra=()):
    res = minimize(fun, np.full(n, 1 / n), method="SLSQP", bounds=[(0, cap)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}, *extra],
                   options={"maxiter": 500, "ftol": 1e-10})
    w = np.clip(res.x, 0, None)
    return w / w.sum()

def risk_parity(cov):
    ##Equal risk contribution, using the convex log-barrier formulation.
    n = len(cov)
    scaled = cov / np.mean(np.diag(cov))
    res = minimize(lambda x: .5 * x @ scaled @ x - np.log(x).sum() / n,
                   np.ones(n) / np.sqrt(np.diag(scaled)) / n,
                   jac=lambda x: scaled @ x - 1 / (n * x),
                   bounds=[(1e-8, None)] * n, method="L-BFGS-B",
                   options={"ftol": 1e-12, "gtol": 1e-9})
    return res.x / res.x.sum()

def optimise(mu, cov, rf, cap, risk_aversion):
    n = len(mu)
    return {
        "Equal weight": np.full(n, 1 / n),
        "Markowitz mean-variance": _solve(
            lambda w: .5 * risk_aversion * w @ cov @ w - w @ mu, n, cap),
        "Maximum Sharpe": _solve(lambda w: -stats(w, mu, cov, rf)[2], n, cap),
        "Global minimum variance": _solve(lambda w: w @ cov @ w * 100, n, cap),
        "Risk parity": risk_parity(cov),
    }

def frontier(mu, cov, cap, points=40):
    n = len(mu)
    low = _solve(lambda w: w @ cov @ w * 100, n, cap) @ mu
    high, left = 0, 1.0
    for m in np.sort(mu)[::-1]:  ##Best return reachable under the cap
        take = min(cap, left)
        high, left = high + take * m, left - take
    return np.array([
        _solve(lambda w: w @ cov @ w * 100, n, cap,
               [{"type": "eq", "fun": lambda w, t=t: w @ mu - t}])
        for t in np.linspace(low, high, points)])


def monte_carlo(w, mu, vol, corr, jump, days, paths, df, merton=None, seed=7):
    ##Buy-and-hold portfolio value paths, starting at 1.
    growth = np.exp(np.cumsum(simulate(mu, vol, corr, days, paths, df, seed, merton), axis=1))
    values = (growth * (1 + jump)) @ w
    return np.hstack([np.ones((paths, 1)), values])

def risk_metrics(values, level=.95, rf=0.0):
    loss = 1 - values[:, -1]
    var = np.quantile(loss, level)
    drawdown = 1 - values / np.maximum.accumulate(values, axis=1)
    excess = values[:, 1:] / values[:, :-1] - 1 - rf / DAYS
    annual = excess.mean() * np.sqrt(DAYS)
    downside = np.sqrt(np.mean(np.minimum(excess, 0)**2))
    return {"Median return": np.median(-loss), "VaR": var,
            "CVaR": loss[loss >= var].mean(),
            "Chance of loss": (loss > 0).mean(),
            "Median max drawdown": np.median(drawdown.max(axis=1)),
            "Severe max drawdown (95th pct)": np.quantile(drawdown.max(axis=1), .95),
            "Sharpe ratio": annual / excess.std(),
            "Sortino ratio": annual / downside}

##Add the stocks to every table. They share Tech Equity's scenario and jump profile.
_load = np.r_[np.ones(8), [v[2] for v in STOCKS.values()]]
_base = list(range(8)) + [0] * len(STOCKS)
CORR = CORR[np.ix_(_base, _base)] * np.outer(_load, _load)
np.fill_diagonal(CORR, 1)
ASSETS += list(STOCKS)
MU += [v[0] for v in STOCKS.values()]
VOL += [v[1] for v in STOCKS.values()]
SENSITIVITY += [SENSITIVITY[0]] * len(STOCKS)
for _s in filter(None, SCENARIOS.values()):
    for _values in _s.values():
        _values.extend([_values[0]] * len(STOCKS))