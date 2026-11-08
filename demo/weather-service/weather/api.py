"""Request handlers: what the web framework calls for each route."""
from .client import UpstreamError, fetch_forecast


def get_forecast(city: str) -> tuple[int, dict]:
    """GET /forecast?city=<city>  ->  (status code, JSON body)"""
    try:
        forecast = fetch_forecast(city.strip().lower())
    except UpstreamError as e:
        return 502, {"error": str(e)}
    return 200, forecast.to_json()


def health() -> tuple[int, dict]:
    """GET /health"""
    return 200, {"ok": True}
