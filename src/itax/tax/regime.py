"""Deterministic old-vs-new regime calculator for a resident individual (below 60).

LLMs are unreliable at multi-step arithmetic, so the numbers come from here and the aligned
model only *explains* them. Statutory anchors (Income-tax Act, 2025):
  s.202(1)  new-regime slabs        s.156  rebate (incl. marginal relief at ₹12 lakh)
  s.19      standard deduction       s.22(2) self-occupied home-loan interest cap ₹2 lakh
  s.123     Schedule XV savings, ₹1.5 lakh   s.126 health insurance
Old-regime slabs, surcharge and cess are set by the annual Finance Act; the values below are
the rates in force for 2025-26 and must be re-checked against each new Finance Act.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from pydantic import BaseModel, Field, NonNegativeInt

Slabs = list[tuple[float, float]]  # (upper bound of slab, rate)

NEW_SLABS: Slabs = [
    (4_00_000, 0.00),
    (8_00_000, 0.05),
    (12_00_000, 0.10),
    (16_00_000, 0.15),
    (20_00_000, 0.20),
    (24_00_000, 0.25),
    (float("inf"), 0.30),
]
OLD_SLABS: Slabs = [(2_50_000, 0.00), (5_00_000, 0.05), (10_00_000, 0.20), (float("inf"), 0.30)]
SURCHARGE_OLD: Slabs = [
    (50_00_000, 0.0),
    (1_00_00_000, 0.10),
    (2_00_00_000, 0.15),
    (5_00_00_000, 0.25),
    (float("inf"), 0.37),
]
SURCHARGE_NEW: Slabs = [
    (50_00_000, 0.0),
    (1_00_00_000, 0.10),
    (2_00_00_000, 0.15),
    (float("inf"), 0.25),
]
CESS = 0.04


class TaxInput(BaseModel):
    salary: NonNegativeInt = Field(0, description="Gross salary")
    other_income: NonNegativeInt = Field(0, description="Interest, rent (net), etc.")
    professional_tax: NonNegativeInt = Field(0, le=2_500)
    home_loan_interest_self_occupied: NonNegativeInt = 0
    sec123_investments: NonNegativeInt = Field(0, description="Schedule XV items (old 80C)")
    sec126_health_insurance: NonNegativeInt = Field(0, description="Old 80D, already within limits")


@dataclass
class RegimeResult:
    regime: str
    gross_income: int
    deductions: dict[str, int]
    taxable_income: int
    tax_on_slabs: int
    rebate_s156: int
    surcharge: int
    cess: int
    total_tax: int


def slab_tax(income: float, slabs: Slabs) -> float:
    tax, lower = 0.0, 0.0
    for upper, rate in slabs:
        if income <= lower:
            break
        tax += (min(income, upper) - lower) * rate
        lower = upper
    return tax


def surcharge_with_relief(income: float, tax: float, slabs: Slabs, base: Slabs) -> float:
    """Surcharge, capped so crossing a threshold never costs more than the extra income."""
    lower = 0.0
    for upper, rate in slabs:
        if income <= upper:
            if rate == 0:
                return 0.0
            sur = tax * rate
            prev_rate = next(r for u, r in slabs if u == lower)
            at_threshold = slab_tax(lower, base) * (1 + prev_rate)
            return max(0.0, min(sur, at_threshold + (income - lower) - tax))
        lower = upper
    raise AssertionError("unreachable")


def rebate_s156(income: float, tax: float, new_regime: bool) -> float:
    if new_regime:
        if income <= 12_00_000:
            return min(tax, 60_000)
        return max(0.0, tax - (income - 12_00_000))  # s.156(2)(b) marginal relief
    return min(tax, 12_500) if income <= 5_00_000 else 0.0


def compute(inp: TaxInput, new_regime: bool) -> RegimeResult:
    gross = inp.salary + inp.other_income
    d: dict[str, int] = {}
    if inp.salary:
        d["s.19 standard deduction"] = min(inp.salary, 75_000 if new_regime else 50_000)
    if not new_regime:
        if inp.professional_tax:
            d["s.19 professional tax"] = inp.professional_tax
        if inp.home_loan_interest_self_occupied:
            d["s.22(2) home-loan interest"] = min(inp.home_loan_interest_self_occupied, 2_00_000)
        if inp.sec123_investments:
            d["s.123 Schedule XV"] = min(inp.sec123_investments, 1_50_000)
        if inp.sec126_health_insurance:
            d["s.126 health insurance"] = inp.sec126_health_insurance
    taxable = max(0, gross - sum(d.values()))
    taxable = round(taxable / 10) * 10  # total income rounded to nearest ₹10

    slabs = NEW_SLABS if new_regime else OLD_SLABS
    tax = slab_tax(taxable, slabs)
    rebate = rebate_s156(taxable, tax, new_regime)
    after_rebate = tax - rebate
    sur = surcharge_with_relief(
        taxable, after_rebate, SURCHARGE_NEW if new_regime else SURCHARGE_OLD, slabs
    )
    cess = (after_rebate + sur) * CESS
    total = round((after_rebate + sur + cess) / 10) * 10
    return RegimeResult(
        "new (s.202(1))" if new_regime else "old (opted out under s.202(4))",
        gross,
        d,
        taxable,
        round(tax),
        round(rebate),
        round(sur),
        round(cess),
        total,
    )


def compare(inp: TaxInput) -> dict[str, object]:
    new, old = compute(inp, True), compute(inp, False)
    better = "new" if new.total_tax <= old.total_tax else "old"
    return {
        "new_regime": asdict(new),
        "old_regime": asdict(old),
        "recommended": better,
        "savings": abs(new.total_tax - old.total_tax),
    }
