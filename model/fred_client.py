"""
FRED API client for fetching US Treasury yield data.
"""

import pandas as pd
from datetime import datetime, timedelta
from typing import Optional

TENOR_SERIES = {
    "1M": "DGS1MO",
    "3M": "DGS3MO",
    "6M": "DGS6MO",
    "1Y": "DGS1",
    "2Y": "DGS2",
    "3Y": "DGS3",
    "5Y": "DGS5",
    "7Y": "DGS7",
    "10Y": "DGS10",
    "20Y": "DGS20",
    "30Y": "DGS30",
}

SAMPLE_YIELD_DATA = {
    "1M": 5.27,
    "3M": 5.32,
    "6M": 5.28,
    "1Y": 5.05,
    "2Y": 4.62,
    "3Y": 4.41,
    "5Y": 4.28,
    "7Y": 4.30,
    "10Y": 4.35,
    "20Y": 4.62,
    "30Y": 4.51,
}


def fetch_yield_curve(api_key: Optional[str]) -> dict:
    """
    Fetch the most recent US Treasury yield curve from FRED.
    Returns a dict mapping tenor label to yield (%).
    Falls back to sample data if api_key is None or empty.
    """
    if not api_key:
        return SAMPLE_YIELD_DATA.copy()

    try:
        from fredapi import Fred
        fred = Fred(api_key=api_key)
        result = {}
        for tenor, series_id in TENOR_SERIES.items():
            try:
                series = fred.get_series(series_id)
                series = series.dropna()
                if not series.empty:
                    result[tenor] = float(series.iloc[-1])
            except Exception:
                pass
        if result:
            return result
        return SAMPLE_YIELD_DATA.copy()
    except Exception:
        return SAMPLE_YIELD_DATA.copy()


def fetch_historical_spread(
    api_key: Optional[str],
    start: str = "2000-01-01",
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch historical 2Y and 10Y yields and compute 2Y-10Y spread.
    Also fetches USREC recession indicator.
    Returns a DataFrame with columns: date, yield_2y, yield_10y, spread, recession.
    Falls back to generated sample data if api_key is missing.
    """
    if end is None:
        end = datetime.today().strftime("%Y-%m-%d")

    if not api_key:
        return _sample_historical_spread(start, end)

    try:
        from fredapi import Fred
        fred = Fred(api_key=api_key)

        y2 = fred.get_series("DGS2", observation_start=start, observation_end=end)
        y10 = fred.get_series("DGS10", observation_start=start, observation_end=end)
        rec = fred.get_series("USREC", observation_start=start, observation_end=end)

        df = pd.DataFrame({"yield_2y": y2, "yield_10y": y10})
        df = df.dropna()
        df["spread"] = df["yield_10y"] - df["yield_2y"]

        rec = rec.reindex(df.index, method="ffill").fillna(0)
        df["recession"] = rec.values

        df.index.name = "date"
        df = df.reset_index()
        return df
    except Exception:
        return _sample_historical_spread(start, end)


def fetch_historical_curve(api_key: Optional[str], date: str) -> dict:
    """
    Fetch yield curve for a specific historical date.
    Returns dict mapping tenor label to yield.
    Falls back to perturbed sample data if api_key missing.
    """
    if not api_key:
        import numpy as np
        rng = abs(hash(date)) % 1000
        np.random.seed(rng)
        noise = np.random.uniform(-0.5, 0.5, len(SAMPLE_YIELD_DATA))
        return {
            tenor: max(0.01, val + n)
            for (tenor, val), n in zip(SAMPLE_YIELD_DATA.items(), noise)
        }

    try:
        from fredapi import Fred
        fred = Fred(api_key=api_key)
        target = pd.Timestamp(date)
        window_start = (target - timedelta(days=7)).strftime("%Y-%m-%d")
        window_end = target.strftime("%Y-%m-%d")

        result = {}
        for tenor, series_id in TENOR_SERIES.items():
            try:
                series = fred.get_series(
                    series_id,
                    observation_start=window_start,
                    observation_end=window_end,
                )
                series = series.dropna()
                if not series.empty:
                    result[tenor] = float(series.iloc[-1])
            except Exception:
                pass
        if result:
            return result
        return SAMPLE_YIELD_DATA.copy()
    except Exception:
        return SAMPLE_YIELD_DATA.copy()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _sample_historical_spread(start: str, end: str) -> pd.DataFrame:
    """Generate plausible synthetic 2Y/10Y spread data for demo mode."""
    import numpy as np

    dates = pd.date_range(start=start, end=end, freq="B")
    n = len(dates)
    np.random.seed(42)

    # Rough synthetic yields
    y10 = 4.0 + np.cumsum(np.random.normal(0, 0.01, n))
    y10 = np.clip(y10, 0.5, 8.0)
    spread = np.sin(np.linspace(0, 4 * 3.14159, n)) * 1.5 + 0.3
    spread += np.random.normal(0, 0.05, n)
    y2 = y10 - spread

    # Simple recession flag: inversion periods (spread < -0.3) shifted forward ~6 months
    recession = (spread < -0.3).astype(float)

    df = pd.DataFrame(
        {
            "date": dates,
            "yield_2y": y2,
            "yield_10y": y10,
            "spread": spread,
            "recession": recession,
        }
    )
    return df
