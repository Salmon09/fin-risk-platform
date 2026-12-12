"""Pydantic v2 schema the LLM output must satisfy. Validation errors drive the self-correction loop."""
from enum import Enum

from pydantic import BaseModel, Field, field_validator, model_validator


class CovenantType(str, Enum):
    MAX_LEVERAGE = "max_leverage_ratio"              # Debt / EBITDA <= x
    MIN_INTEREST_COVERAGE = "min_interest_coverage"  # EBITDA / Interest >= x
    MIN_FIXED_CHARGE_COVERAGE = "min_fixed_charge_coverage"
    MIN_LIQUIDITY = "min_liquidity"                  # cash + availability >= $x
    MIN_NET_WORTH = "min_net_worth"
    MAX_CAPEX = "max_capex"
    OTHER = "other"


class Comparator(str, Enum):
    LTE = "<="
    GTE = ">="


class TestFrequency(str, Enum):
    QUARTERLY = "quarterly"
    ANNUAL = "annual"
    MONTHLY = "monthly"
    ONGOING = "ongoing"


class Covenant(BaseModel):
    type: CovenantType
    comparator: Comparator
    threshold: float = Field(description="Numeric limit, e.g. 3.5 for 3.50:1.00, or a dollar amount")
    unit: str = Field(pattern=r"^(ratio|usd)$")
    test_frequency: TestFrequency
    source_quote: str = Field(min_length=15, max_length=600,
                              description="Verbatim sentence from the agreement")

    @field_validator("threshold")
    @classmethod
    def positive(cls, v):
        if v <= 0:
            raise ValueError("threshold must be positive")
        return v

    @model_validator(mode="after")
    def consistent(self):
        if self.type == CovenantType.MAX_LEVERAGE and self.comparator != Comparator.LTE:
            raise ValueError("max_leverage_ratio must use '<='")
        if self.type in (CovenantType.MIN_INTEREST_COVERAGE, CovenantType.MIN_FIXED_CHARGE_COVERAGE,
                         CovenantType.MIN_LIQUIDITY, CovenantType.MIN_NET_WORTH) \
                and self.comparator != Comparator.GTE:
            raise ValueError(f"{self.type.value} must use '>='")
        if self.unit == "ratio" and self.threshold > 50:
            raise ValueError("ratio threshold > 50 is implausible; did you put a dollar amount in a ratio?")
        if self.type in (CovenantType.MIN_LIQUIDITY, CovenantType.MIN_NET_WORTH, CovenantType.MAX_CAPEX) \
                and self.unit != "usd":
            raise ValueError(f"{self.type.value} must have unit 'usd'")
        return self


class CovenantExtraction(BaseModel):
    borrower: str = Field(min_length=2)
    covenants: list[Covenant] = Field(min_length=1)
