from itax.pipeline.evaluate_local import facts_in, key_facts


def test_key_facts_extracts_amounts_rates_sections() -> None:
    ref = "Under section 156(2), rebate is ₹60,000 if income ≤ ₹12,00,000; LTCG at 12.5%."
    assert key_facts(ref) == {"s156", "₹60000", "₹1200000", "12.5%"}


def test_facts_in_accepts_common_spellings() -> None:
    ans = "As per s. 156 the rebate is Rs. 60,000 for income up to 12,00,000 and LTCG is 12.5 %."
    assert {"s156", "₹60000", "₹1200000", "12.5%"} <= facts_in(ans)
