from __future__ import annotations
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

from scimulib.exceptions import EnergyCalculationError, StoichiometryError
from scimulib.references import (
    Entry, ReferenceSpec, Refs, stored_keys_in_target, single_species, key_in_composition, 
    same_atom_count, keys_cover_target, select_target_species, keys_within, keys_cover,
    same_geometry, same_geometry_nonperiodic
)
from pymatgen.core import Element

if TYPE_CHECKING:
    from scimulib.scimulib import ChemicalEntity, SupportedSystem


def check_pymatgen_imports():
    """
    Checks if the required pymatgen classes are available. Raises ImportError if not.
    """
    try:
        from pymatgen.io.vasp.outputs import Vasprun, Oszicar
        from pymatgen.core import Structure, Lattice
    except ImportError as e:
        raise ImportError(
            "The 'pymatgen' library is required for VASP parsing. "
            "Please install it via 'pip install pymatgen'."
        ) from e
    

def _validate_finite_reference_energy(energy: float, label: str) -> None:
    """Require a reference energy to be finite.

    Args:
        energy: Energy value to validate.
        label: Reference kind included in the error message.

    Raises:
        EnergyCalculationError: If `energy` is not finite.
    """
    if not math.isfinite(energy):
        raise EnergyCalculationError(f"{label} reference energy must be finite.")


def _infer_oxygen_vacancies(
    pristine: Mapping[str, float], defective: Mapping[str, float]
) -> int:
    """Infer the number of oxygen vacancies from pristine and defective formulas.

    Args:
        pristine: Composition of the oxide before oxygen removal.
        defective: Composition of the oxide after oxygen removal.

    Returns:
        The positive integer difference in oxygen counts.

    Raises:
        StoichiometryError: If the defective composition has no positive integer
            oxygen deficit relative to the pristine composition.
    """
    difference = pristine.get("O", 0) - defective.get("O", 0)
    if difference <= 0 or not float(difference).is_integer():
        raise StoichiometryError("The number of oxygen vacancies must be a positive integer.")
    return int(difference)


def _validate_vacancy_count(num_vacancies: int) -> None:
    """Require a positive integer number of vacancies."""
    if (
        isinstance(num_vacancies, bool)
        or not isinstance(num_vacancies, int)
        or num_vacancies <= 0
    ):
        raise StoichiometryError("The number of vacancies must be a positive integer.")


def _validate_oxygen_reference(oxygen: ChemicalEntity) -> None:
    """Require the oxygen reference to be an O2 chemical entity.

    Args:
        oxygen: Entity used as the molecular oxygen reference.

    Raises:
        TypeError: If `oxygen` is not a `ChemicalEntity`.
        MissingGeometryError: If the entity has no geometry from which to read
            its composition.
        StoichiometryError: If its composition is not exactly O2.
    """
    from scimulib.scimulib import ChemicalEntity

    if not isinstance(oxygen, ChemicalEntity):
        raise TypeError("Oxygen must be a ChemicalEntity.")
    if oxygen.composition != {"O": 2}:
        raise StoichiometryError("The oxygen reference must represent an O2 molecule.")


def _check_multimetallic(cluster: ChemicalEntity) -> None:
    """Require a cluster to contain at least two distinct metallic elements.

    Args:
        cluster: Nanocluster whose species are checked.

    Raises:
        MissingGeometryError: If the cluster has no geometry.
        StoichiometryError: If fewer than two species are metallic.
    """
    if sum(Element(symbol).is_metal for symbol in cluster.symbols) < 2:
        raise StoichiometryError(
            "Stored monometallic cluster references require a multimetallic nanocluster."
        )


def _stored_need_multimetallic_target(refs: Refs) -> None:
    """Require a multimetallic target when it has stored cluster references.

    Args:
        refs: Reference-validation context for the target cluster.

    Raises:
        MissingGeometryError: If the target has no geometry.
        StoichiometryError: If stored cluster references are used with a target
            containing fewer than two metallic species.
    """
    if refs.stored:
        _check_multimetallic(refs.target)


def _nanocluster_species(system: SupportedSystem) -> set[str]:
    """Return the distinct element symbols in a supported system's nanocluster.

    Args:
        system: Supported system whose nanocluster is inspected.

    Returns:
        The set of element symbols in the nanocluster.

    Raises:
        MissingGeometryError: If the nanocluster has no geometry.
    """
    return set(system.nanocluster.symbols)


def _stored_need_multimetallic_nanocluster(refs: Refs) -> None:
    """Require a multimetallic nanocluster when supported references are stored.

    Args:
        refs: Reference-validation context for a supported system.

    Raises:
        MissingGeometryError: If the target nanocluster has no geometry.
        StoichiometryError: If stored supported references are used with a
            nanocluster containing fewer than two metallic species.
    """
    if refs.stored:
        _check_multimetallic(refs.target.nanocluster)


def _supported_composition(entry: Entry) -> None:
    """Require a supported reference to hold the support plus one cluster species.

    Args:
        entry: Supported-system entity reference being validated.

    Raises:
        MissingGeometryError: If a component or reference lacks a geometry
            needed to determine its composition.
        StoichiometryError: If the reference composition differs from the
            expected support-plus-cluster composition.
    """
    system = entry.target
    expected = dict(system.surface.composition)
    expected[entry.key] = expected.get(entry.key, 0) + sum(system.nanocluster.composition.values())
    if entry.composition != expected:
        raise StoichiometryError(
            f"Supported reference '{entry.key}' has composition "
            f"{entry.composition}, expected {expected}."
        )


_RELAXED_CLUSTER = ReferenceSpec(
    "cluster",
    key_rules=(_stored_need_multimetallic_target, stored_keys_in_target),
    entity_rules=(single_species, key_in_composition, same_atom_count),
    set_rules=(keys_cover_target,),
    select=select_target_species,
)
_FROZEN_CLUSTER = _RELAXED_CLUSTER.extended("frozen cluster", same_geometry_nonperiodic)

_SUPPORTED_RELAXED = ReferenceSpec(
    "supported cluster",
    key_rules=(
        _stored_need_multimetallic_nanocluster,
        keys_within(_nanocluster_species),
        keys_cover(_nanocluster_species),
    ),
    entity_rules=(_supported_composition,),
)
_SUPPORTED_FROZEN = _SUPPORTED_RELAXED.extended("frozen supported cluster", same_geometry)

