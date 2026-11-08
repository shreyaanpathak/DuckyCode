"""Service settings (read from the environment in production)."""
import os

UPSTREAM_URL = os.environ.get("WEATHER_UPSTREAM", "https://api.example-weather.test/v1")
UPSTREAM_TIMEOUT_S = 5.0
# How long a forecast stays valid. Upstream refreshes its data every few minutes.
FORECAST_TTL_S = 60
