"""
backend/utils/carbon.py
Live carbon intensity fetching from the UK National Grid API with
time-of-day fallback, and CO₂ mass calculation helpers.
"""

import requests
from datetime import datetime


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_CARBON_API_URL = "https://api.carbonintensity.org.uk/intensity"
_REQUEST_TIMEOUT_S = 3

# Time-of-day fallback values (gCO₂/kWh) when API is unreachable
_PEAK_INTENSITY    = 280.0   # 17:00 – 21:00 (high demand)
_SOLAR_INTENSITY   = 150.0   # 10:00 – 16:00 (solar generation)
_DEFAULT_INTENSITY = 214.0   # all other hours


def get_live_carbon_intensity() -> float:
    """
    Fetch the current carbon intensity (gCO₂eq/kWh) from the UK National
    Grid ESO API. Falls back to a time-of-day estimate on any failure.
    """
    try:
        resp = requests.get(
            _CARBON_API_URL,
            headers={"Accept": "application/json"},
            timeout=_REQUEST_TIMEOUT_S,
        )
        if resp.status_code == 200:
            actual = resp.json()["data"][0]["intensity"]["actual"]
            if actual is not None:
                return float(actual)
    except Exception:
        pass

    # Time-of-day fallback
    hour = datetime.now().hour
    if 10 <= hour <= 16:
        return _SOLAR_INTENSITY
    if 17 <= hour <= 21:
        return _PEAK_INTENSITY
    return _DEFAULT_INTENSITY


def calc_co2(energy_mwh: float, intensity_gco2_per_kwh: float) -> float:
    """
    Convert energy (mWh) + carbon intensity (gCO₂/kWh) to grams of CO₂.

    Formula:
        energy_mWh → energy_kWh  (÷ 1 000 000)  ... wait, mWh = 1e-3 Wh = 1e-6 kWh
        co2_g = energy_kWh * intensity_gco2_per_kwh
    """
    energy_kwh = energy_mwh / 1_000_000.0   # mWh → kWh  (1 kWh = 1 000 000 mWh)
    # NOTE: the original server used energy_wh*intensity/1000 which is equivalent.
    # We keep the same numeric result by using:  energy_mwh * intensity / 1e9
    return energy_mwh * intensity_gco2_per_kwh / 1_000_000.0
