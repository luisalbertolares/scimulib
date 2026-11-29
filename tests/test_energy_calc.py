import subprocess
import sys

import pytest

import scimulib.exceptions as exceptions
from scimulib.energy_calc import (
    _calculate_energy_difference,
    calculate_adsorption_energy,
    calculate_cohesive_energy,
    calculate_mixing_cohesive_energy,
    calculate_strain_mixing_energy,
    calculate_vacancy_formation_energy,
)
from scimulib.exceptions import (
    EnergyCalculationError,
    MissingReferenceError,
    ScimulibError,
    StoichiometryError,
)


@pytest.mark.parametrize(
    "module",
    [
        "scimulib.scimulib",
        "scimulib.validation_utils",
        "scimulib.energy_calc",
        "scimulib.abinitio_parser",
    ],
)
def test_module_imports_do_not_depend_on_import_order(module):
    result = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_energy_reference_and_stoichiometry_errors_have_shared_base():
    assert issubclass(EnergyCalculationError, ScimulibError)
    assert issubclass(MissingReferenceError, ScimulibError)
    assert issubclass(StoichiometryError, ScimulibError)
    assert not issubclass(MissingReferenceError, EnergyCalculationError)
    assert not issubclass(StoichiometryError, EnergyCalculationError)
    assert MissingReferenceError("missing", {"O", "Fe"}).missing_species == ["Fe", "O"]


@pytest.mark.parametrize(
    ("error_type", "existing_base"),
    [
        (exceptions.MissingDataError, ValueError),
        (exceptions.MissingGeometryError, ValueError),
        (exceptions.MismatchedGeometryError, ValueError),
        (exceptions.NonPeriodicGeometryError, TypeError),
        (exceptions.MissingSitePropertyError, ValueError),
        (exceptions.VasprunError, exceptions.VaspExtractionError),
        (exceptions.OszicarError, exceptions.VaspExtractionError),
        (exceptions.OutcarError, exceptions.VaspExtractionError),
        (exceptions.PotcarError, exceptions.VaspExtractionError),
        (exceptions.AcfError, exceptions.BaderExtractionError),
        (exceptions.SizeMismatchError, exceptions.BaderCalculationError),
        (exceptions.MissingValenceElementError, exceptions.BaderCalculationError),
        (exceptions.InvalidValenceValueError, exceptions.BaderCalculationError),
        (exceptions.ChargeNeutralityError, exceptions.BaderCalculationError),
        (exceptions.MagneticMomentMismatchError, exceptions.BaderCalculationError),
    ],
)
def test_custom_exceptions_keep_existing_bases_and_share_scimulib_base(error_type, existing_base):
    assert issubclass(error_type, existing_base)
    with pytest.raises(ScimulibError):
        raise error_type("test")


def test_cohesive_energy_validates_atomic_counts_and_calculates_per_atom():
    assert calculate_cohesive_energy(
        total_energy=-17,
        atomic_energies={"X": -5, "Y": -4},
        atomic_counts={"X": 2, "Y": 1},
    ) == pytest.approx(1)

    for counts in ({}, {"X": 0}, {"X": -1}, {"X": 1.5}, {"X": True}):
        with pytest.raises(StoichiometryError):
            calculate_cohesive_energy(-5, {"X": -3}, counts)


def test_adsorption_energy_accepts_mapping_of_adsorbate_energies():
    assert calculate_adsorption_energy(
        -20, -10, {"H2": -3, "O": -2}
    ) == pytest.approx(-5)


@pytest.mark.parametrize(
    ("defective_energy", "references", "coefficients"),
    [
        (0.0, {"reference": 1e308, "second": 1e308}, {"reference": 1, "second": 1}),
        (0.0, {"reference": 1e308}, {"reference": 2}),
        (1e308, {"reference": -1e308}, {"reference": 1}),
    ],
)
def test_energy_difference_rejects_overflow(defective_energy, references, coefficients):
    with pytest.raises(EnergyCalculationError):
        _calculate_energy_difference(
            defective_energy,
            references,
            coefficients,
        )


@pytest.mark.parametrize("count", [0, -1, 1.5, True])
def test_vacancy_energy_requires_positive_integer_count(count):
    with pytest.raises(StoichiometryError):
        calculate_vacancy_formation_energy(-10, -12, -1, count)


def test_mixing_cohesive_energy_validates_inputs():
    assert calculate_mixing_cohesive_energy(-6, 3) == pytest.approx(2)

    for count in (0, -1, 1.5, True):
        with pytest.raises(StoichiometryError):
            calculate_mixing_cohesive_energy(-6, count)

    with pytest.raises(EnergyCalculationError):
        calculate_mixing_cohesive_energy(float("nan"), 3)
