# Weather Service

A tiny HTTP-style service that answers "what's the forecast for <city>?".

- `weather/api.py`    request handlers (what callers use)
- `weather/client.py` talks to the upstream forecast provider (slow: ~1 s per call)
- `weather/models.py` the `Forecast` data type
- `weather/config.py` settings
- `tests/`            unit tests

Known issue: every request goes upstream, so popular cities are slow and we hit the provider's rate limit.
