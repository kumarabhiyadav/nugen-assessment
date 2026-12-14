import pytest

from itax.tax.regime import NEW_SLABS, TaxInput, compare, compute, rebate_s156, slab_tax


@pytest.mark.parametrize(
    ("income", "expected"),
    [
        (4_00_000, 0),
        (8_00_000, 20_000),
        (12_00_000, 60_000),
        (24_00_000, 3_00_000),
        (30_00_000, 4_80_000),
    ],
)
def test_new_regime_slabs_match_s202(income: int, expected: int) -> None:
    assert slab_tax(income, NEW_SLABS) == expected


def test_no_tax_up_to_12_lakh_under_new_regime() -> None:
    assert rebate_s156(12_00_000, 60_000, new_regime=True) == 60_000


def test_marginal_relief_above_12_lakh() -> None:
    # s.156(2)(b): ₹12,10,000 -> slab tax 61,500, tax limited to the ₹10,000 excess.
    tax = slab_tax(12_10_000, NEW_SLABS)
    assert tax == 61_500
    assert tax - rebate_s156(12_10_000, tax, new_regime=True) == 10_000


def test_salaried_12_75_lakh_pays_nil_under_new_regime() -> None:
    r = compute(TaxInput(salary=12_75_000), new_regime=True)
    assert r.taxable_income == 12_00_000
    assert r.total_tax == 0


def test_old_regime_deductions_are_capped() -> None:
    r = compute(
        TaxInput(
            salary=15_00_000, sec123_investments=3_00_000, home_loan_interest_self_occupied=3_50_000
        ),
        new_regime=False,
    )
    assert r.deductions["s.123 Schedule XV"] == 1_50_000
    assert r.deductions["s.22(2) home-loan interest"] == 2_00_000
    assert r.taxable_income == 15_00_000 - 50_000 - 1_50_000 - 2_00_000


def test_surcharge_marginal_relief_just_above_50_lakh() -> None:
    at = compute(TaxInput(other_income=50_00_000), new_regime=True)
    above = compute(TaxInput(other_income=50_10_000), new_regime=True)
    # ₹10,000 more income must not cost more than ₹10,000 (+cess) more tax.
    assert above.total_tax - at.total_tax <= 10_000 * 1.04 + 10


def test_compare_recommends_cheaper_regime() -> None:
    out = compare(TaxInput(salary=10_00_000))
    assert out["recommended"] == "new"
    assert out["new_regime"]["total_tax"] == 0  # type: ignore[index]
