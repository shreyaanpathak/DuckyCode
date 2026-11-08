from weather.api import get_forecast, health


def test_health():
    assert health() == (200, {"ok": True})


def test_forecast_shape():
    status, body = get_forecast("Boston")
    assert status == 200
    assert set(body) == {"city", "summary", "high", "low"}
