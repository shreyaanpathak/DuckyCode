"""Weather service: looking up a forecast is slow, so we want to cache recent answers."""
import time


def fetch_forecast(city):
    time.sleep(1)  # pretend this is a slow network call
    return f"Sunny in {city}"


# TODO: cache recent forecasts so repeated lookups are instant
