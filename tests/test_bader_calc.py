import numpy as np
import pytest

from scimulib.site_properties_utils import (
    calculate_bader_net_charges,
    sum_bader_magnetic_moments,
    sum_bader_net_charges,
)
from scimulib.exceptions import (
    BaderCalculationError,
    ChargeNeutralityError,
    InvalidValenceValueError,
    MagneticMomentMismatchError,
    MissingValenceElementError,
    SizeMismatchError,
)


def test_calculate_bader_net_charges():
    np.testing.assert_allclose(
        calculate_bader_net_charges(
            ["A", "B"],
            [2.0, 3.0],
            {"A": 1.0, "B": 4.0},
        ),
        [-1.0, 1.0],
    )


@pytest.mark.parametrize("value", [-1.0, True])
def test_calculate_bader_net_charges_rejects_invalid_valence(value):
    with pytest.raises(InvalidValenceValueError):
        calculate_bader_net_charges(["A"], [1.0], {"A": value})


@pytest.mark.parametrize(
    ("calculate", "error_type"),
    [
        (lambda: calculate_bader_net_charges(["A"], [], {"A": 1.0}), SizeMismatchError),
        (lambda: calculate_bader_net_charges(["A"], [1.0], {}), MissingValenceElementError),
        (lambda: sum_bader_net_charges(["A"], [1.0]), ChargeNeutralityError),
        (
            lambda: sum_bader_magnetic_moments(["A"], [1.0], 0.0),
            MagneticMomentMismatchError,
        ),
    ],
)
def test_bader_calculation_errors_are_specific_and_share_family(calculate, error_type):
    with pytest.raises(BaderCalculationError) as caught:
        calculate()
    assert type(caught.value) is error_type


def test_sum_bader_net_charges_sums_the_validated_numeric_values():
    assert sum_bader_net_charges(["A", "B"], ["1", "-1"]) == {
        "A": 1.0,
        "B": -1.0,
    }


def test_sum_bader_magnetic_moments_uses_absolute_tolerance():
    with pytest.raises(MagneticMomentMismatchError):
        sum_bader_magnetic_moments(
            ["Fe"],
            [1_000_000.5],
            total_magnetic_moment=1_000_000.0,
            atol=0.1,
        )


def test_bader_sums_validate_total_once_when_type_groups_overlap():
    types = [["surface", "cluster"], ["surface"]]
    assert sum_bader_net_charges(["Au", "O"], [0.5, -0.5], type=types) == {
        "surface": {"Au": 0.5, "O": -0.5},
        "cluster": {"Au": 0.5},
    }
    assert sum_bader_magnetic_moments(["Au", "O"], [1, 2], 3, type=types) == {
        "surface": {"Au": 1.0, "O": 2.0},
        "cluster": {"Au": 1.0},
    }


@pytest.mark.parametrize(
    "sum_values",
    [
        lambda values: sum_bader_net_charges(["A", "B"], values),
        lambda values: sum_bader_magnetic_moments(["A", "B"], values, 0.0),
    ],
)
def test_bader_sums_reuse_site_property_validation(sum_values):
    with pytest.raises(SizeMismatchError):
        sum_values([0.0])
    with pytest.raises(ValueError, match="non-finite"):
        sum_values([0.0, float("nan")])
    with pytest.raises(ValueError, match="1D"):
        sum_values([[0.0], [0.0]])


@pytest.mark.parametrize("atol", [-1.0, float("nan"), float("inf"), True])
def test_bader_sums_reject_invalid_tolerance(atol):
    with pytest.raises(ValueError, match="Absolute tolerance"):
        sum_bader_net_charges(["A"], [0.0], atol=atol)

    with pytest.raises(ValueError, match="Absolute tolerance"):
        sum_bader_magnetic_moments(["Fe"], [0.0], 0.0, atol=atol)
