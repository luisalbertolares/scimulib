from pathlib import Path

import numpy as np
import pytest

from scimulib.abinitio_parser import BaderParser
from scimulib.exceptions import AcfError, BaderExtractionError


# Path of the test output files from VASP (Au7Co6 cluster)
TEST_DIRECTORY = Path(__file__).parent
DATA_DIRECTORY = TEST_DIRECTORY / "test_data" / "Au7Co6"

# np array for expected charges and magnetic moments
bader_charges = np.array([
    11.155531,
    11.188453,
    11.144737,
    11.110426,
    11.172038,
    11.312841,
    11.312844,
    8.226238,
    8.905799,
    8.921268,
    8.846117,
    8.867026,
    8.836679
])

bader_magnetic_moments = np.array([
    0.024969,
    0.078398,
    0.078382,
    0.025017,
    0.053099,
    0.159327,
    0.159328,
    1.900855,
    2.104810,
    2.099021,
    2.109633,
    2.102573,
    2.104588
])

def test_bader_charges_and_magnetic_moments():
    if (
        (
            not (DATA_DIRECTORY / "ACF.dat").is_file()
            and not (DATA_DIRECTORY / "ACF_charge.dat").is_file()
        )
        or not (DATA_DIRECTORY / "ACF_mag.dat").is_file()
    ):
        pytest.skip("Bader parser integration data is not available.")
    parser = BaderParser(DATA_DIRECTORY, expected_atoms=13)
    charges = parser.get_charges()
    magnetic_moments = parser.get_magnetic_moments()

    assert np.allclose(charges, bader_charges, atol=1e-6)
    assert np.allclose(magnetic_moments, bader_magnetic_moments, atol=1e-6)


@pytest.mark.parametrize(
    ("method", "filename"),
    [("get_charges", "ACF.dat"), ("get_magnetic_moments", "ACF_mag.dat")],
)
@pytest.mark.parametrize("malformed", [False, True])
def test_bader_extraction_preserves_cause(tmp_path, method, filename, malformed):
    if malformed:
        (tmp_path / filename).write_text("invalid", encoding="utf-8")
    parser = BaderParser(tmp_path)

    with pytest.raises(BaderExtractionError) as caught:
        getattr(parser, method)()

    expected_cause = AcfError if malformed else FileNotFoundError
    assert isinstance(caught.value.__cause__, expected_cause)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_acf_parser_rejects_nonfinite_values(tmp_path, value):
    acf_path = tmp_path / "ACF.dat"
    acf_path.write_text(
        f"header one\nheader two\n1 A 0 0 {value} 1 1\n"
        "footer one\nfooter two\nfooter three\nfooter four\n",
        encoding="utf-8",
    )

    with pytest.raises(AcfError, match="Non-finite"):
        BaderParser.parse_acf_file(acf_path)


@pytest.mark.parametrize(
    ("column_index", "expected_atoms"),
    [(1.5, None), (True, None), (4, 1.5), (4, True)],
)
def test_acf_parser_rejects_noninteger_indices(column_index, expected_atoms):
    with pytest.raises(ValueError):
        BaderParser.parse_acf_file(
            DATA_DIRECTORY / "ACF_charge.dat",
            column_index=column_index,
            expected_atoms=expected_atoms,
        )