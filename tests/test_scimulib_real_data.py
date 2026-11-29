import numpy as np
from pathlib import Path
from pymatgen.core import Lattice, Structure
import pytest
from scimulib.scimulib import ChemicalEntity, Nanocluster, MetalOxide, SupportedSystem
from math import isclose

# Path of the test output files from VASP (Au7Co6 cluster)
TEST_DIRECTORY = Path(__file__).parent
DATA_DIRECTORY = TEST_DIRECTORY / "test_data"
if not (DATA_DIRECTORY / "Au7Co6" / "vasprun.xml").is_file():
    pytest.skip("VASP and Bader integration data is not available.", allow_module_level=True)

Au7Co6_DIR = DATA_DIRECTORY / "Au7Co6"
Au1_DIR = DATA_DIRECTORY / "Au1"
Co1_DIR = DATA_DIRECTORY / "Co1"
Au13_DIR = DATA_DIRECTORY / "Au13"
Co13_DIR = DATA_DIRECTORY / "Co13"
Au13_frozen_DIR = DATA_DIRECTORY / "Au13_frozen"
Co13_frozen_DIR = DATA_DIRECTORY / "Co13_frozen"
TiO2_x_DIR = DATA_DIRECTORY / "TiO2-x"
TiO2_DIR = DATA_DIRECTORY / "TiO2"
Au7Co6_TiO2_x_DIR = DATA_DIRECTORY / "Au7Co6_TiO2-x"
Au7Co6_TiO2_DIR = DATA_DIRECTORY / "Au7Co6_TiO2"
Au13_TiO2_x_DIR = DATA_DIRECTORY / "Au13_TiO2-x"
Co13_TiO2_x_DIR = DATA_DIRECTORY / "Co13_TiO2-x"
Au13_TiO2_x_frozen_DIR = DATA_DIRECTORY / "Au13_TiO2-x_frozen"
Co13_TiO2_x_frozen_DIR = DATA_DIRECTORY / "Co13_TiO2-x_frozen"
o2_DIR = DATA_DIRECTORY / "O2"
Ti_DIR = DATA_DIRECTORY / "Ti"
o_DIR = DATA_DIRECTORY / "O"

#In the following section, we test Nanocluster instances and methods created from real data
Au1 = ChemicalEntity.from_vasp(
    name="Au1",
    directory=Au1_DIR
)

Co1 = ChemicalEntity.from_vasp(
    name="Co1",
    directory=Co1_DIR
)

Ti1 = ChemicalEntity.from_vasp(
    name="Ti1",
    directory=Ti_DIR
)

o1 = ChemicalEntity.from_vasp(
    name="O1",
    directory=o_DIR
)

Au13 = Nanocluster.from_vasp(
    name="Au13",
    directory=Au13_DIR
)

Co13 = Nanocluster.from_vasp(
    name="Co13",
    directory=Co13_DIR
)

Au13_frozen = Nanocluster.from_vasp(
    name="Au13_frozen",
    directory=Au13_frozen_DIR
)

Co13_frozen = Nanocluster.from_vasp(
    name="Co13_frozen",
    directory=Co13_frozen_DIR
)

Au7Co6 = Nanocluster.from_vasp(
    name="Au7Co6",
    directory=Au7Co6_DIR,
    atomic_references={"Au": Au1, "Co": Co1},
    relaxed_references={"Au": Au13, "Co": Co13},
    frozen_references={"Au": Au13_frozen, "Co": Co13_frozen}
)

o2 = ChemicalEntity.from_vasp(
    name="O2",
    directory=o2_DIR
)

TiO2 = MetalOxide.from_vasp(
    name="TiO2",
    directory=TiO2_DIR
)

TiO2_x = MetalOxide.from_vasp(
    name="TiO2-x",
    directory=TiO2_x_DIR,
    pristine_reference=TiO2,
    oxygen_reference=o2
)

Au13_TiO2_x = SupportedSystem.from_vasp(
    name="Au13_TiO2_x",
    directory=Au13_TiO2_x_DIR,
    nanocluster=Au13,
    surface=TiO2_x
)

Co13_TiO2_x = SupportedSystem.from_vasp(
    name="Co13_TiO2_x",
    directory=Co13_TiO2_x_DIR,
    nanocluster=Co13,
    surface=TiO2_x
)

Au13_TiO2_x_frozen = ChemicalEntity.from_vasp(
    name="Au13_TiO2_x_frozen",
    directory=Au13_TiO2_x_frozen_DIR
)

Co13_TiO2_x_frozen = ChemicalEntity.from_vasp(
    name="Co13_TiO2_x_frozen",
    directory=Co13_TiO2_x_frozen_DIR
)

Au7Co6_TiO2 = SupportedSystem.from_vasp(
    name="Au7Co6_TiO2",
    directory=Au7Co6_TiO2_DIR,
    nanocluster=Au7Co6,
    surface=TiO2
)

Au7Co6_TiO2_x = SupportedSystem.from_vasp(
    name="Au7Co6_TiO2_x",
    directory=Au7Co6_TiO2_x_DIR,
    nanocluster=Au7Co6,
    surface=TiO2_x,
    atomic_references={"Au": Au1, "Co": Co1, "Ti": Ti1, "O": o1},
    relaxed_references={"Au": Au13_TiO2_x, "Co": Co13_TiO2_x},
    frozen_references={"Au": Au13_TiO2_x_frozen, "Co": Co13_TiO2_x_frozen},
    pristine_reference=Au7Co6_TiO2,
    oxygen_reference=o2
)

# This test checks the properties of the ChemicalEntity instance created from real data

def test_nanocluster_properties():
    assert isclose(Au7Co6.cohesive_energy(), 3.39, abs_tol=0.01)
    assert isclose(Au7Co6.ideal_cohesive_energy(), 3.30, abs_tol=0.01)
    assert isclose(Au7Co6.mix_cohesive_energy(), 0.09, abs_tol=0.01)
    assert isclose(Au7Co6.mixing_energy(), -1.12, abs_tol=0.01)
    assert isclose(Au7Co6.strain_mixing_energy(), 9.80, abs_tol=0.01)
    assert isclose(Au7Co6.interaction_mixing_energy(), -10.92, abs_tol=0.01)
    
    bader_charge = Au7Co6.sum_bader_net_charges
    sum_bader_charge_expected = {'Au': -1.40, 'Co': 1.40}
    assert bader_charge == pytest.approx(sum_bader_charge_expected, abs=1e-2)   

    bader_magmom = Au7Co6.sum_bader_magnetic_moments
    sum_bader_magmom_expected = {'Au': 0.58, 'Co': 12.42}
    assert bader_magmom == pytest.approx(sum_bader_magmom_expected, abs=1e-2)

def test_metal_oxide_properties():
    assert isclose(TiO2_x.vacancy_formation_energy(), 3.25, abs_tol=0.01)

def test_supported_system_properties():
    assert isclose(Au7Co6_TiO2_x.adsorption_energy(), -12.26, abs_tol=0.01)
    assert isclose(Au7Co6_TiO2_x.vacancy_formation_energy(), 3.10, abs_tol=0.01)
    assert isclose(Au7Co6_TiO2_x.cohesive_energy(), 6.71, abs_tol=0.01)
    assert isclose(Au7Co6_TiO2_x.ideal_cohesive_energy(), 6.69, abs_tol=0.01)
    assert isclose(Au7Co6_TiO2_x.mix_cohesive_energy(), 0.01, abs_tol=0.01)
    assert isclose(Au7Co6_TiO2_x.mixing_energy(), -1.83, abs_tol=0.01)
    assert isclose(Au7Co6_TiO2_x.strain_mixing_energy(), 11.67, abs_tol=0.01)
    assert isclose(Au7Co6_TiO2_x.interaction_mixing_energy(), -13.50, abs_tol=0.01)

    bader_charge = Au7Co6_TiO2_x.sum_bader_net_charges
    tio2_charge = bader_charge.pop('Ti') + bader_charge.pop('O')
    bader_charge['TiO2'] = tio2_charge
    sum_bader_charge_expected = {'Au': -1.77, 'Co': 2.24, 'TiO2': -0.47}
    assert bader_charge == pytest.approx(sum_bader_charge_expected, abs=1e-2)

    bader_magmom = Au7Co6_TiO2_x.sum_bader_magnetic_moments
    sum_bader_magmom_expected = {'Au': 0.61, 'Co': 11.25, 'TiO2': 0.66}
    tio2_magmom = bader_magmom.pop('Ti') + bader_magmom.pop('O')
    bader_magmom['TiO2'] = tio2_magmom
    assert bader_magmom == pytest.approx(sum_bader_magmom_expected, abs=1e-2)

