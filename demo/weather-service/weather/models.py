"""Data types shared by the client and the API."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Forecast:
    city: str
    summary: str
    high_c: float
    low_c: float

    def to_json(self) -> dict:
        return {"city": self.city, "summary": self.summary, "high": self.high_c, "low": self.low_c}
