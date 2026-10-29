import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from ledgeraudit.money import MoneyFormatError, apply_rate, apply_rate_scalar, format_npr, to_paisa


def test_to_paisa_parses_exact_decimal_strings() -> None:
    values = pd.Series(["4456.72", "0.00", "-99316.58", "12", "0.5", "-0.07"], dtype="str")
    assert to_paisa(values).tolist() == [445672, 0, -9931658, 1200, 50, -7]
    assert str(to_paisa(values).dtype) == "int64"


def test_to_paisa_rejects_non_amounts() -> None:
    with pytest.raises(MoneyFormatError):
        to_paisa(pd.Series(["12.345"], dtype="str"))
    with pytest.raises(MoneyFormatError):
        to_paisa(pd.Series([""], dtype="str"))
    assert to_paisa(pd.Series([""], dtype="str"), empty_as_zero=True).tolist() == [0]


@given(st.integers(min_value=-(10**13), max_value=10**13))
def test_format_and_parse_round_trip(paisa: int) -> None:
    assert to_paisa(pd.Series([format_npr(paisa)], dtype="str")).iloc[0] == paisa


def test_apply_rate_rounds_half_away_from_zero() -> None:
    assert apply_rate_scalar(394400, 1300) == 51272
    assert apply_rate_scalar(50, 1300) == 7  # 6.5 -> 7
    assert apply_rate_scalar(-50, 1300) == -7
    assert apply_rate([50, 150], 1300).tolist() == [7, 20]  # 19.5 -> 20
