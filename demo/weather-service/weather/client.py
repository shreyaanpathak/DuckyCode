"""Client for the upstream forecast provider."""
import time

from .config import UPSTREAM_TIMEOUT_S, UPSTREAM_URL
from .models import Forecast


class UpstreamError(Exception):
    pass


def fetch_forecast(city: str) -> Forecast:
    """Ask the provider for a city's forecast. Slow: about one second per call."""
    if not city:
        raise UpstreamError("city is required")
    time.sleep(1.0)  # stands in for an HTTP GET to UPSTREAM_URL with UPSTREAM_TIMEOUT_S
    return Forecast(city=city.title(), summary="Sunny", high_c=24.0, low_c=15.0)
