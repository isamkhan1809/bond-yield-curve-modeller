"""
Yield curve mathematics: Nelson-Siegel fitting and bond price analytics.
"""

import numpy as np
from scipy.optimize import minimize
from typing import Tuple


# ---------------------------------------------------------------------------
# Nelson-Siegel Model
# ---------------------------------------------------------------------------

def _nelson_siegel_curve(t: np.ndarray, beta0: float, beta1: float, beta2: float, tau: float) -> np.ndarray:
    """Vectorised Nelson-Siegel yield for array of maturities t."""
    t = np.asarray(t, dtype=float)
    tau = max(tau, 1e-6)
    factor = (1 - np.exp(-t / tau)) / (t / tau)
    curve = beta0 + beta1 * factor + beta2 * (factor - np.exp(-t / tau))
    return curve


def fit_nelson_siegel(tenors: np.ndarray, yields: np.ndarray) -> dict:
    """
    Fit the Nelson-Siegel model to observed (tenor, yield) pairs.

    Parameters
    ----------
    tenors : array-like of float
        Maturities in years (e.g. [0.083, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30]).
    yields : array-like of float
        Observed yields in percent.

    Returns
    -------
    dict with keys beta0, beta1, beta2, tau
    """
    tenors = np.asarray(tenors, dtype=float)
    yields = np.asarray(yields, dtype=float)

    def objective(params):
        b0, b1, b2, tau = params
        fitted = _nelson_siegel_curve(tenors, b0, b1, b2, tau)
        return np.sum((fitted - yields) ** 2)

    # Initial guess: flat curve at long-end yield, mild slope, zero curvature
    long_yield = float(yields[-1]) if len(yields) > 0 else 4.0
    short_yield = float(yields[0]) if len(yields) > 0 else 5.0
    x0 = [long_yield, short_yield - long_yield, 0.0, 1.5]
    bounds = [
        (0.0, 15.0),   # beta0: long-run level
        (-15.0, 15.0), # beta1: slope
        (-15.0, 15.0), # beta2: curvature
        (0.1, 30.0),   # tau: decay factor
    ]

    result = minimize(objective, x0, method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": 2000, "ftol": 1e-12})

    b0, b1, b2, tau = result.x
    return {"beta0": b0, "beta1": b1, "beta2": b2, "tau": tau}


def nelson_siegel_yield(t: float, params: dict) -> float:
    """
    Compute Nelson-Siegel yield for a single maturity t (years).

    Parameters
    ----------
    t : float
        Maturity in years.
    params : dict
        Output of fit_nelson_siegel (keys: beta0, beta1, beta2, tau).

    Returns
    -------
    float
        Yield in percent.
    """
    return float(
        _nelson_siegel_curve(
            np.array([t]),
            params["beta0"],
            params["beta1"],
            params["beta2"],
            params["tau"],
        )[0]
    )


# ---------------------------------------------------------------------------
# Bond Price Analytics
# ---------------------------------------------------------------------------

def compute_duration(
    coupon_rate: float,
    ytm: float,
    maturity: float,
    face: float = 1000.0,
    frequency: int = 2,
) -> Tuple[float, float]:
    """
    Compute Macaulay Duration and Modified Duration for a fixed-coupon bond.

    Parameters
    ----------
    coupon_rate : float
        Annual coupon rate in percent (e.g. 5.0 for 5 %).
    ytm : float
        Yield to maturity in percent (e.g. 4.5 for 4.5 %).
    maturity : float
        Years to maturity.
    face : float
        Face (par) value. Default 1000.
    frequency : int
        Coupon payments per year. Default 2 (semi-annual).

    Returns
    -------
    (macaulay_duration, modified_duration) in years
    """
    c = (coupon_rate / 100) / frequency * face
    y = (ytm / 100) / frequency
    n = int(round(maturity * frequency))

    if n <= 0:
        return 0.0, 0.0

    periods = np.arange(1, n + 1)
    cash_flows = np.full(n, c)
    cash_flows[-1] += face

    discount_factors = (1 + y) ** (-periods)
    pv_cash_flows = cash_flows * discount_factors
    price = pv_cash_flows.sum()

    if price <= 0:
        return 0.0, 0.0

    macaulay = (periods * pv_cash_flows).sum() / price / frequency
    modified = macaulay / (1 + y)
    return macaulay, modified


def price_change_from_yield_shift(
    duration: float,
    convexity: float,
    yield_shift_bps: float,
) -> float:
    """
    Approximate percentage price change from a yield shift using
    duration-convexity approximation.

    Parameters
    ----------
    duration : float
        Modified duration (years).
    convexity : float
        Convexity (years²). Pass 0 for duration-only approximation.
    yield_shift_bps : float
        Yield shift in basis points (e.g. 100 for +100 bps).

    Returns
    -------
    float
        Approximate percentage price change (e.g. -4.5 means -4.5 %).
    """
    dy = yield_shift_bps / 10000.0
    pct_change = -duration * dy + 0.5 * convexity * dy ** 2
    return pct_change * 100.0  # convert to percent


def compute_convexity(
    coupon_rate: float,
    ytm: float,
    maturity: float,
    face: float = 1000.0,
    frequency: int = 2,
) -> float:
    """
    Compute convexity of a fixed-coupon bond.

    Parameters
    ----------
    Same signature as compute_duration.

    Returns
    -------
    float
        Convexity in years².
    """
    c = (coupon_rate / 100) / frequency * face
    y = (ytm / 100) / frequency
    n = int(round(maturity * frequency))

    if n <= 0:
        return 0.0

    periods = np.arange(1, n + 1)
    cash_flows = np.full(n, c)
    cash_flows[-1] += face

    discount_factors = (1 + y) ** (-periods)
    pv_cash_flows = cash_flows * discount_factors
    price = pv_cash_flows.sum()

    if price <= 0:
        return 0.0

    convexity = (periods * (periods + 1) * pv_cash_flows).sum()
    convexity /= price * (1 + y) ** 2 * frequency ** 2
    return convexity
