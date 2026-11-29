from collections.abc import Iterable, Sequence
import numpy as np

from scimulib.exceptions import (
    ChargeNeutralityError, InvalidValenceValueError, MagneticMomentMismatchError,
    MissingValenceElementError, SizeMismatchError
)


def calculate_bader_net_charges(
    species_list: np.ndarray | list[str] | tuple[str, ...],
    bader_charges: np.ndarray | list[float] | tuple[float, ...],
    valence_electrons: dict[str, float]
) -> np.ndarray:
    """
    Calculate the Bader net charge for each atom given its species and Bader charge from ACF.dat.

    The net charge is computed as `valence_electrons - bader_charges`, following
    the standard chemical convention where positive values indicate electron
    depletion (cations) and negative values indicate electron accumulation (anions).

    Args:
        species_list (array_like): A 1D array-like sequence of element symbols (e.g., 'Ti', 'O')
            whose ordering matches `bader_charges` from ACF.dat.
        bader_charges (array_like): A 1D array-like sequence of Bader electron
            counts (e.g., from ACF.dat), with the same length and atomic
            ordering as `species_list`.
        valence_electrons (dict): Mapping of element symbols (e.g., 'Ti', 'O')
            to their number of valence electrons as floats (e.g., ZVAL values
            from the pseudopotential).

    Returns:
        numpy.ndarray: A 1D float array containing the Bader net charge for each
        atom in `species_list`.

    Raises:
        ValueError: If `bader_charges` or `species_list` is not a 1D array. Additionally, 
            if `bader_charges` contains non-finite values (NaN or inf).
        SizeMismatchError: If the length of `species_list` does not match the 
            length of `bader_charges`.
        InvalidValenceValueError: If any value in `valence_electrons` is not a
            finite, non-negative real number.
        MissingValenceElementError: If any element present in `species_list` is
            missing from `valence_electrons`.
    """
    species_list = np.asarray(species_list, dtype=str)
    if species_list.ndim != 1:
        raise ValueError(
            f"The list of atom species in the geometry must be a 1D array, "
            f"got {species_list.ndim}D."
        )

    bader_charges = np.asarray(bader_charges, dtype=float)
    if bader_charges.ndim != 1:
        raise ValueError(
            f"The Bader charges must be a 1D array, got {bader_charges.ndim}D."
        )

    if not np.all(np.isfinite(bader_charges)):
        raise ValueError(
            "The Bader charges contains non-finite values (NaN or inf)."
        )

    if len(species_list) != len(bader_charges):
        raise SizeMismatchError(
            f"Size mismatch: the number of atoms is {len(species_list)}, "
            f"but the Bader charges array has {len(bader_charges)} elements."
        )

    for element, value in valence_electrons.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not np.isfinite(value)
            or value < 0
        ):
            raise InvalidValenceValueError(
                f"Valence value for '{element}' ({value!r}) must be finite and non-negative."
            )

    missing_elements = set(species_list) - set(valence_electrons.keys())

    if missing_elements:
        raise MissingValenceElementError(
            f"The following species are missing from the valence electron dictionary: "
            f"{sorted(missing_elements)}"
        )

    valence_array = np.array([valence_electrons[el] for el in species_list], dtype=float)

    return valence_array - bader_charges


def _normalize_site_types(site_types: Sequence | np.ndarray, n_atoms: int):
    """
    Normalize per-atom site type labels into a list of deduplicated tag tuples.

    Converts heterogeneous per-atom type annotations—such as a 1D sequence of
    strings, a 2D NumPy array of labels, or a ragged sequence of iterables—into
    a uniform representation. Duplicate labels assigned to the same atom are
    removed while preserving insertion order to prevent double-counting during
    property aggregation. Atoms assigned `None` or an empty iterable receive an
    empty tuple `()`.

    Args:
        site_types (array_like): Per-atom type annotations whose first dimension
            matches `n_atoms`. Supported formats include:
            - A 1D sequence or array of strings or `None` (one entry per atom).
            - A 2D array of shape `(n_atoms, n_tags)`.
            - A sequence of 1D iterables assigning zero, one, or multiple
              labels to each atom.
        n_atoms (int): Total number of atoms in the geometry, used to validate
            the length of `site_types` along axis 0.

    Returns:
        list[tuple[str, ...]]: A list of length `n_atoms` where each entry is a
        tuple of unique string labels associated with that atom.

    Raises:
        ValueError: If `site_types` is a scalar string or bytes object, if a
            NumPy array input is not 1D or 2D, or if any per-atom entry is not
            `None`, a string, or a 1D iterable of strings.
        SizeMismatchError: If the number of entries along axis 0 of
            `site_types` does not match `n_atoms`.
    """
    if isinstance(site_types, (str, bytes)):
        raise ValueError(
            "The type argument must be a 1D or 2D sequence per atom, got a scalar string."
        )

    if isinstance(site_types, np.ndarray):
        if site_types.ndim not in (1, 2):
            raise ValueError(
                f"The type array must be 1D or 2D, got {site_types.ndim}D."
            )
        if site_types.shape[0] != n_atoms:
            raise SizeMismatchError(
                f"Size mismatch: the type array has {site_types.shape[0]} elements, "
                f"but the number of atoms in the geometry is {n_atoms}."
            )
        if site_types.ndim == 2:
            return [
                tuple(dict.fromkeys(str(t) for t in row if t is not None))
                for row in site_types
            ]
        if site_types.dtype != object:
            return [(str(t),) for t in site_types]

    if not isinstance(site_types, Sequence):
        site_types = list(site_types)

    if len(site_types) != n_atoms:
        raise SizeMismatchError(
            f"Size mismatch: the type sequence has {len(site_types)} elements, "
            f"but the number of atoms in the geometry is {n_atoms}."
        )

    normalized = []
    for item in site_types:
        if item is None:
            normalized.append(())
        elif isinstance(item, (str, bytes, np.str_)):
            normalized.append((str(item),))
        elif isinstance(item, Iterable):
            items_list = list(item)
            if any(
                isinstance(sub, Iterable) and not isinstance(sub, (str, bytes, np.str_))
                for sub in items_list
            ):
                raise ValueError(
                    "Per-atom type entries must be 1D sequences of labels."
                )
            normalized.append(
                tuple(dict.fromkeys(str(t) for t in items_list if t is not None))
            )
        else:
            raise ValueError(
                f"Each element in type must be None, a string, or a sequence of strings, "
                f"got {type(item).__name__}."
            )

    return normalized


def sum_site_property_by_species(
    species_list: Sequence[str] | np.ndarray,
    site_property: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    property_name: str ="site property",
    type: Sequence | np.ndarray | None = None,
):
    """
    Sum an atomic site property for each species present in a Pymatgen geometry.

    Supports both scalar properties per atom (e.g., Bader charges or magnetic
    moments as a 1D array) and multi-dimensional properties per atom (e.g.,
    projected density of states with shape `(n_atoms, n_energies)` or
    `(n_atoms, n_spins, n_energies)`), summing along `axis=0`.

    If `type` labels are provided and at least one atom has an active label,
    the sums are grouped into a nested dictionary by type and then by species
    symbol. Each atom may carry a single type label or multiple type labels,
    allowing an atom to contribute to several groupings simultaneously. If
    `type` is `None` or contains no active labels across all atoms (e.g., all
    `None` or empty sequences), a flat dictionary grouped solely by species
    symbol is returned.

    Args:
        species_list (array_like): A 1D array-like sequence of species symbols
            whose ordering matches `site_property`.
        site_property (array_like): An array-like object of shape `(n_atoms,)`
            or `(n_atoms, ...)` containing the atomic property values along
            `axis=0`.
        property_name (str, optional): Name of the property being summed, used
            in error messages. Defaults to `"site property"`.
        type (array_like, optional): Per-atom type annotations matching
            `species_list` along `axis=0`. Can be a 1D sequence of strings or
            `None`, a 2D array of shape `(n_atoms, n_tags)`, or a sequence of 1D
            iterables assigning zero, one, or multiple labels to each atom.
            Defaults to `None`.

    Returns:
        dict: `{species_symbol: sum_value}` when `type` is `None` or contains no
            active labels, or `{type_name: {species_symbol: sum_value}}` when at 
            least one type label is present. `sum_value` is a Python `float` if 
            `site_property` is 1D, or a `np.ndarray` of shape `site_property.shape[1:]` 
            otherwise.

    Raises:
        ValueError: If `species_list` is not 1D, if `site_property` has fewer
            than 1 dimension or contains non-finite values, or if `type` has an
            invalid dimensionality or element type.
        SizeMismatchError: If the length along `axis=0` of `species_list`,
            `site_property`, and `type` (when provided) do not match.
    """
    species_arr = np.asarray(species_list, dtype=str)
    if species_arr.ndim != 1:
        raise ValueError(
            f"The list of atom species in the geometry must be a 1D array, "
            f"got {species_arr.ndim}D."
        )

    prop_arr = np.asarray(site_property, dtype=float)
    if prop_arr.ndim < 1:
        raise ValueError(
            f"The {property_name} array must be at least 1D, got {prop_arr.ndim}D."
        )

    if not np.all(np.isfinite(prop_arr)):
        raise ValueError(
            f"The {property_name} array contains non-finite values (NaN or inf)."
        )

    n_atoms = len(species_arr)
    if prop_arr.shape[0] != n_atoms:
        raise SizeMismatchError(
            f"Size mismatch: The number of atoms in the geometry is {n_atoms}, "
            f"but the {property_name} array has {prop_arr.shape[0]} elements along axis 0."
        )

    is_scalar_prop = prop_arr.ndim == 1
    result = {}

    atom_types = _normalize_site_types(type, n_atoms) if type is not None else []
    unique_types = list(dict.fromkeys(t for tags in atom_types for t in tags))

    if unique_types:
        for t in unique_types:
            type_mask = np.array([t in tags for tags in atom_types], dtype=bool)
            result[t] = {}
            for sp in dict.fromkeys(species_arr[type_mask]):
                mask = type_mask & (species_arr == sp)
                total = prop_arr[mask].sum(axis=0)
                result[t][sp] = float(total) if is_scalar_prop else total
    else:
        for sp in dict.fromkeys(species_arr):
            mask = species_arr == sp
            total = prop_arr[mask].sum(axis=0)
            result[sp] = float(total) if is_scalar_prop else total

    return result


def _validate_bader_tolerance(atol: float) -> None:
    """Require a finite, non-negative absolute tolerance."""
    if (
        isinstance(atol, (bool, np.bool_))
        or not isinstance(atol, (int, float, np.integer, np.floating))
        or not np.isfinite(atol)
        or atol < 0
    ):
        raise ValueError(
            f"Absolute tolerance must be finite and non-negative, got {atol!r}."
        )


def sum_bader_net_charges(
    species_list: Sequence[str] | np.ndarray,
    net_charges: Sequence[float] | np.ndarray,
    *,
    atol: float = 1e-2,
    type: Sequence | np.ndarray | None = None,
) -> dict[str, float] | dict[str, dict[str, float]]:
    """Sum net Bader charges by species and require charge neutrality."""
    _validate_bader_tolerance(atol)
    charges = np.asarray(net_charges, dtype=float)
    if charges.ndim != 1:
        raise ValueError(f"Net Bader charges must be 1D, got {charges.ndim}D.")
    summed = sum_site_property_by_species(
        species_list, charges, property_name="Net Bader charges", type=type
    )
    total_charge = float(np.sum(charges))
    if not np.isfinite(total_charge) or abs(total_charge) > atol:
        raise ChargeNeutralityError(
            f"Net Bader charges sum to {total_charge}, exceeding absolute "
            f"tolerance {atol}."
        )
    return summed


def sum_bader_magnetic_moments(
    species_list: Sequence[str] | np.ndarray,
    magnetic_moments: Sequence[float] | np.ndarray,
    total_magnetic_moment: float,
    *,
    atol: float = 1e-2,
    type: Sequence | np.ndarray | None = None,
) -> dict[str, float] | dict[str, dict[str, float]]:
    """Sum Bader moments by species and validate against the total moment."""
    _validate_bader_tolerance(atol)
    moments = np.asarray(magnetic_moments, dtype=float)
    if moments.ndim != 1:
        raise ValueError(f"Bader magnetic moments must be 1D, got {moments.ndim}D.")
    summed = sum_site_property_by_species(
        species_list, moments, property_name="Bader magnetic moments", type=type
    )
    if (
        isinstance(total_magnetic_moment, (bool, np.bool_))
        or not isinstance(
            total_magnetic_moment, (int, float, np.integer, np.floating)
        )
        or not np.isfinite(total_magnetic_moment)
    ):
        raise ValueError("Total magnetic moment must be a finite number.")

    summed_moment = float(np.sum(moments))
    if (
        not np.isfinite(summed_moment)
        or abs(summed_moment - total_magnetic_moment) > atol
    ):
        raise MagneticMomentMismatchError(
            f"Bader magnetic moments sum to {summed_moment}, but the total magnetic "
            f"moment is {total_magnetic_moment} (absolute tolerance {atol})."
        )
    return summed
