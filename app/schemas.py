"""Request and response models. Pydantic rejects bad input with a 422 before it reaches the model."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from fraud.features import CATEGORIES

Category = Literal[tuple(CATEGORIES)]  # type: ignore[valid-type]

EXAMPLE = {
    "trans_date_trans_time": "2020-06-21T23:15:00",
    "category": "shopping_net",
    "amt": 912.5,
    "gender": "F",
    "lat": 40.71,
    "long": -73.99,
    "city_pop": 1_500_000,
    "dob": "1962-04-12",
    "merch_lat": 41.12,
    "merch_long": -74.31,
}


class Transaction(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [EXAMPLE]})

    trans_date_trans_time: datetime = Field(
        description="When the transaction happened (local time)"
    )
    category: Category = Field(description="Merchant category")
    amt: float = Field(gt=0, le=1_000_000, description="Amount in USD")
    gender: Literal["F", "M"]
    lat: float = Field(ge=-90, le=90, description="Card holder latitude")
    long: float = Field(ge=-180, le=180, description="Card holder longitude")
    city_pop: int = Field(ge=0, description="Population of the card holder's city")
    dob: date = Field(description="Card holder date of birth")
    merch_lat: float = Field(ge=-90, le=90)
    merch_long: float = Field(ge=-180, le=180)

    @model_validator(mode="after")
    def check_age(self) -> Transaction:
        age_years = (self.trans_date_trans_time.date() - self.dob).days / 365.25
        if not 10 <= age_years <= 120:
            raise ValueError(f"card holder age {age_years:.1f} is outside 10-120 years")
        return self


class Prediction(BaseModel):
    fraud_probability: float = Field(description="Model score between 0 and 1")
    is_fraud: bool = Field(description="True when the score is at or above the threshold")
    threshold: float
    model_version: str
    latency_ms: float


class BatchRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: list[Prediction]


class Health(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None = None
