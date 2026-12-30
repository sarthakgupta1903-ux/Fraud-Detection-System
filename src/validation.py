from pydantic import BaseModel, Field, ConfigDict
from typing import Literal


class Transaction(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    hour: int = Field(ge=0, le=23)

    day_of_week: int = Field(ge=0, le=6)

    amount_usd: float = Field(gt=0)

    merchant_category: Literal[
        "Gaming",
        "Travel",
        "Utilities",
        "Restaurants",
        "Groceries",
        "Electronics",
        "Luxury",
        "Digital Goods"
    ]

    payment_method: Literal[
        "Wallet Balance",
        "Card",
        "Bank Transfer"
    ]

    device_type: Literal[
        "Mobile",
        "Desktop",
        "Tablet"
    ]

    is_new_device: Literal[0, 1]

    account_age_days: int | None = Field(ge=0)

    txns_last_24h: int = Field(ge=0)

    avg_amount_30d: float = Field(gt=0)

    failed_logins_24h: int = Field(ge=0)

    distance_from_home_km: float | None = Field(ge=0)

    is_international: Literal[0, 1]

    country_mismatch: Literal[0, 1]

    ip_risk_score: float | None = Field(ge=0, le=100)

    is_first_time_merchant: Literal[0, 1]