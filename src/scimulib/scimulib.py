from __future__ import annotations
import logging
from pathlib import Path
from typing import Any, Literal
from collections.abc import Mapping, Sequence
import matplotlib.pyplot as plt

import numpy as np

from pymatgen.core import Molecule, Structure
from pymatgen.analysis.molecule_matcher import MoleculeMatcher
from pymatgen.analysis.structure_matcher import StructureMatcher

from scimulib.validation_utils import (
    _RELAXED_CLUSTER, _FROZEN_CLUSTER, _SUPPORTED_RELAXED, _SUPPORTED_FROZEN, 
    check_pymatgen_imports, _validate_finite_reference_energy, _validate_vacancy_count, 
    _validate_oxygen_reference, _infer_oxygen_vacancies
)
from scimulib.references import (
    ATOMIC, MASS_BALANCE, check_mass_balance,
)
from scimulib.exceptions import (
    VaspExtractionError, BaderExtractionError, 
    MissingDataError, MissingGeometryError, NonPeriodicGeometryError, MissingSitePropertyError,
    MissingReferenceError, StoichiometryError, MismatchedDataError
)
from scimulib.abinitio_parser import VaspParser, BaderParser
from scimulib.site_properties_utils import (
    calculate_bader_net_charges, sum_bader_magnetic_moments,
    sum_bader_net_charges, sum_site_property_by_species
)
from scimulib.energy_calc import (
    calculate_cohesive_energy, calculate_ideal_cohesive_energy, calculate_mixing_energy,
    calculate_strain_mixing_energy, calculate_interact_mixing_energy,
    calculate_vacancy_formation_energy, calculate_adsorption_energy
)
from scimulib.visualization_utils import AxesMode, LabelMode, RenderStyle, build_py3dmol_view
from scimulib.plot_utils import plot_scalar_site_property


class ChemicalEntity:
    """
    A class representing a chemical entity, encapsulating its name, total energy, 
    net magnetic moment, and geometric structure. It also stores any additional 
    site properties extracted from the calculation.

    Optional reference mappings are copied, but entity references remain live:
    their current geometry and energy are checked when used. Method arguments
    override stored references for the same element only for that call.

    For example: `entity.cohesive_energy()` can use references supplied with
    `atomic_references={"Au": atom, "Cu": -2.0}` at construction.
    """

    def __init__(
            self, 
            name: str, 
            total_energy: float | None = None, 
            net_magnetic_moment: float | None = None,
            geometry: Structure | Molecule | None = None,
            valence_electrons: dict[str, float] | None = None,
            *,
            atomic_references: Mapping[str, ChemicalEntity | float] | None = None,
    ):
        """
        Initializes a ChemicalEntity instance.

        Attributes:
            name (str): The name of the chemical entity.
            total_energy (float | None): The total energy of the chemical entity.
            net_magnetic_moment (float | None): The net magnetic moment of the chemical entity.
            geometry (Structure | Molecule | None): The geometric structure of the
                chemical entity. A copy is stored so later changes to the supplied
                object do not change this entity.
            valence_electrons (dict[str, float], optional): The valence electrons of each element in the 
                chemical entity. Defaults to an empty dictionary.
            atomic_references: Optional element-to-isolated-atom references or
                total energies. They may be supplemented or overridden in a call.

        Raises:
            ValueError: If energy, magnetic moment, and geometry are all None.
        """
        check_pymatgen_imports()

        self.name = name
        self.total_energy = total_energy
        self.net_magnetic_moment = net_magnetic_moment
        self.geometry = geometry
        self.valence_electrons = valence_electrons

        if (
            self._total_energy is None
            and self._structure is None 
            and self._net_magmom is None
        ):
            raise ValueError(
                f"Cannot create a {self.__class__.__name__} instance. "
                "At least one property must be provided."
            )
        self._atomic_references = ATOMIC.store(self, atomic_references)

    def __repr__(self):
        """Return a concise representation with the name, formula, and energy."""
        return (
            f"{self.__class__.__name__} (name={self.name}, "
            f"formula={self._structure.composition.formula if self._structure else 'N/A'}, "
            f"total_energy={self._total_energy if self._total_energy is not None else 'N/A'})"
        )

    # --- Factory Method ---
    # Factory method for constructing instances from external data sources
    @classmethod
    def from_vasp(cls, directory: str | Path, name: str | None = None, **references: Any):
        """
        Constructs an instance of the class from a VASP calculation directory.

        This factory method extracts the total energy, net magnetic moment, and 
        geometric structure from the VASP output files located in the specified 
        directory using `VaspParser`. Aditionally, it attempts to extract Bader 
        charges and magnetic moments using `BaderParser` and adds them as site 
        properties to the structure if available. A name for the chemical entity 
        can be provided; if not, the directory name will be used as the default 
        name.

        Extraction failures are logged and unavailable properties are omitted.
        The entity can be created with partial data as long as at least one of
        energy, magnetic moment, or geometry is available. Accessing a missing
        property later raises the corresponding missing-data exception, but can 
        be added later with add_site_property method.

        Additionally, references to atomic or other relevant entities can be provided
        through the `**references` argument, which are used to perform additional 
        computations. The expected reference types for different classes are detailed 
        below.

            ChemicalEntity:
                - `atomic_references`: A mapping from element symbols to isolated
                    atom `ChemicalEntity` references or their energies.
            Nanocluster:
                - `atomic_references`: As for `ChemicalEntity`.
                - `relaxed_references`: A mapping from element symbols to relaxed
                    monometallic `Nanocluster` references or their energies.
                - `frozen_references`: A mapping from element symbols to frozen
                    monometallic `Nanocluster` references or their energies; entity
                    references must share the target cluster's geometry.
            Surface:
                - `atomic_references`: As for `ChemicalEntity`.
            MetalOxide:
                - `atomic_references`: As for `ChemicalEntity`.
                - `pristine_reference`: A pristine `MetalOxide` for vacancy
                    calculations.
                - `oxygen_reference`: A `ChemicalEntity` representing an O2
                    molecule for vacancy calculations.
            SupportedSystem:
                - `nanocluster` and `surface`: Required component instances of
                    `Nanocluster` and `Surface`, respectively.
                - `atomic_references`: As for `ChemicalEntity`.
                - `relaxed_references`: A mapping from nanocluster element symbols
                    to relaxed `SupportedSystem` references or their energies.
                - `frozen_references`: A mapping from nanocluster element symbols
                    to frozen `SupportedSystem` references or their energies;
                    entity references must share the target system's geometry.
                - `pristine_reference`: A pristine `SupportedSystem` for vacancy
                    calculations.
                - `oxygen_reference`: A `ChemicalEntity` representing an O2
                    molecule for vacancy calculations.

        Args:
            directory (str | Path): The path to the directory containing the VASP 
                calculation output files (e.g., OUTCAR, vasprun.xml).
            name (str, optional): An optional name for the chemical entity. If not
                provided, the name will default to the directory name.
            **references: Optional reference arguments accepted by the class
                constructor.

        Returns:
            cls: An initialized instance of the class containing the parsed VASP data.

        Raises:
            ValueError: If energy, magnetic moment, and geometry could not be
                extracted from the provided directory.

        """
        entity_name = name if name is not None else Path(directory).name

        vasp_parser = VaspParser(directory=directory)

        try:
            total_energy = vasp_parser.get_total_energy()
        except VaspExtractionError as e:
            logging.warning(
                f"{cls.__name__} '{entity_name}': {e}"
            )
            total_energy = None

        try:
            net_magnetic_moment = vasp_parser.get_net_magmom()
        except VaspExtractionError as e:
            logging.warning(
                f"{cls.__name__} '{entity_name}': {e}"
            )
            net_magnetic_moment = None

        try:
            structure = vasp_parser.get_structure()
        except VaspExtractionError as e:
            logging.warning(
                f"{cls.__name__} '{entity_name}': {e}"
            )
            structure = None

        try:
            valence_electrons = vasp_parser.get_valence_electrons()
        except VaspExtractionError as e:
            logging.warning(
                f"{cls.__name__} '{entity_name}': {e}"
            )
            valence_electrons = {}

        bader_parser = BaderParser(
            directory=directory, 
            expected_atoms=len(structure) if structure is not None else None
        )
        try:
            bader_charges = bader_parser.get_charges()
            if structure is not None:
                structure.add_site_property("bader_charge", bader_charges)
            else:
                logging.warning(
                    f"{cls.__name__} '{entity_name}': Structure is None, cannot add Bader charges."
                )
        except BaderExtractionError as e:
            log = logging.debug if isinstance(e.__cause__, FileNotFoundError) else logging.warning
            log(
                f"{cls.__name__} '{entity_name}': {e}"
            )

        try:
            bader_magmom = bader_parser.get_magnetic_moments()
            if structure is not None:
                structure.add_site_property("bader_magmom", bader_magmom)
            else:
                logging.warning(
                    f"{cls.__name__} '{entity_name}': Structure is None, cannot add Bader magnetic moments."
                )
        except BaderExtractionError as e:
            log = logging.debug if isinstance(e.__cause__, FileNotFoundError) else logging.warning
            log(
                f"{cls.__name__} '{entity_name}': {e}"
            )

        return cls(
            name=entity_name,
            total_energy=total_energy,
            net_magnetic_moment=net_magnetic_moment,
            geometry=structure,
            valence_electrons=valence_electrons,
            **references,
        )

    # --- Property Getters and Setters ---
    # In this part, we define property getters and setters for the chemical entity's attributes.
    @property
    def name(self) -> str:
        """Returns the name of the chemical entity."""
        if self._name is None:
            raise MissingDataError(
                f"Name is not available on this "
                f"{self.__class__.__name__} instance."
            )
        return self._name

    @name.setter
    def name(self, value: str):
        """Sets the name of the chemical entity."""
        if not isinstance(value, str) or not value.strip():
            raise TypeError("Name must be a non-empty string.")
        self._name = value

    @property
    def total_energy(self) -> float:
        """
        Returns the total energy of the chemical entity or raises 
        MissingDataError if not available.
        """
        if self._total_energy is None:
            raise MissingDataError(
                f"Energy is not available on this "
                f"{self.__class__.__name__} instance."
            )
        return self._total_energy

    @total_energy.setter
    def total_energy(self, value: float | None):
        """Sets the total energy of the chemical entity."""
        if value is not None and not isinstance(value, (float, int)):
            raise TypeError("Total energy must be a float or None.")
        self._total_energy = value

    @property
    def net_magnetic_moment(self) -> float:
        """
        Returns the net magnetic moment of the chemical entity or raises 
        MissingDataError if not available.
        """
        if self._net_magmom is None:
            raise MissingDataError(
                f"Net magnetic moment is not available on this "
                f"{self.__class__.__name__} instance."
            )
        return self._net_magmom

    @net_magnetic_moment.setter
    def net_magnetic_moment(self, value: float | None):
        """Sets the net magnetic moment of the chemical entity."""
        if value is not None and not isinstance(value, (float, int)):
            raise TypeError("Net magnetic moment must be a float or None.")
        self._net_magmom = value

    @property
    def geometry(self) -> Structure | Molecule:
        """
        Returns a clean geometric structure 
        (only species, coords, and lattice if applicable).
        """      
        if isinstance(self._structure, Structure):
            return Structure(
                self._structure.lattice.copy(),
                self._structure.species,
                self._structure.frac_coords.copy(),
            )

        if isinstance(self._structure, Molecule):
            return Molecule(
                self._structure.species,
                self._structure.cart_coords.copy(),
            )

        raise MissingGeometryError(
            f"Geometry is not available on this "
            f"{self.__class__.__name__} instance."
        )

    @geometry.setter
    def geometry(self, object: Structure | Molecule | None):
        """Sets the geometric structure of the chemical entity."""
        if object is not None and not isinstance(object, (Structure, Molecule)):
            raise TypeError("Geometry must be a Structure, Molecule, or None.")
        self._structure = object.copy() if object is not None else None
        self._bader_net_charges_calculated = False

    @property
    def valence_electrons(self) -> dict[str, float]:
        """
        Returns the valence electrons of each element in the chemical entity, 
        if available.
        """
        if not self._valence_electrons:
            raise MissingDataError(
                f"Valence electrons are not available on this "
                f"{self.__class__.__name__} instance."
            )
        return self._valence_electrons.copy()

    @valence_electrons.setter
    def valence_electrons(self, value: dict[str, float] | None):
        """Sets the valence electrons of each element in the chemical entity."""
        if value is not None and not isinstance(value, dict):
            raise TypeError("Valence electrons must be a dictionary or None.")
        self._valence_electrons = value.copy() if value is not None else {}
        if self._bader_net_charges_calculated and self._structure is not None:
            self._structure.remove_site_property("bader_net_charge")
            self._bader_net_charges_calculated = False

    @property
    def atomic_references(self) -> dict[str, ChemicalEntity | float]:
        """Stored isolated-atom references, keyed by element."""
        return self._atomic_references.copy()

    # Although this method is not a setter, we add it in this section since 
    # it allows adding site properties to the structure.
    def add_site_property(self, name: str, values: Sequence[Any]):
        """
        Adds a site property to the structure.

        Args:
            name (str): The name of the site property to add.
            values (Sequence[Any]): The values of the site property 
                for each site in the structure.

        Raises:
            ValueError: If the site property already exists.
            TypeError: If the values are not a valid sequence.
        """
        # Validate the site property values.
        self._valid_site_property(values)
        if name in self._require_geometry.site_properties:
            raise ValueError(f"Site property '{name}' already exists in instance.")
        self._require_geometry.add_site_property(name, values)

    @property
    def available_site_properties(self) -> list[str]:
        """Returns a list of available site properties for the structure, if available."""
        site_properties = list(self._require_geometry.site_properties.keys())
        print("Available site properties:")
        for i, prop in enumerate(site_properties):
            print(f"  [{i}] {prop}")
        return site_properties

    # --- Geometric and Compositional Attributes ---
    # Here we define property getters for geometric and compositional attributes 
    # (i.e. completely derived from the underlying geometry).
    @property
    def fractional_coords(self) -> np.ndarray:
        """
        Returns the fractional coordinates of the structure as a
        numpy array, if available.
        """
        return self._require_periodic.frac_coords.copy()

    @property
    def cartesian_coords(self) -> np.ndarray:
        """
        Returns the Cartesian coordinates of the structure as a 
        numpy array, if available.
        """
        return self._require_geometry.cart_coords.copy()

    @property
    def symbols(self) -> tuple[str, ...]:
        """Returns the chemical symbols of the atoms in the structure, if available."""
        return self._require_geometry.symbol_set

    @property
    def atomic_symbols(self) -> list[str]:
        """Returns the atomic symbols of the chemical entity, if available."""
        return [site.species_string for site in self._require_geometry]

    @property
    def composition(self) -> dict[str, float]:
        """Returns the composition of the chemical entity, if available."""
        return self._require_geometry.composition.get_el_amt_dict()

    @property
    def atomic_fractions(self) -> dict[str, float]:
        """Returns the atomic fractions of each element in the chemical entity, if available."""
        comp = self.composition
        total = sum(comp.values())
        return {el: amt / total for el, amt in comp.items()}

    # --- Geometry Calculation Methods ---
    # In this section, we define methods that calculate derived properties from 
    # the geometry, such as distances, angles, and coordination numbers.
    def has_same_geometry(
        self,
        other: "ChemicalEntity",
        ltol: float = 0.01,
        stol: float = 0.01,
        angle_tol: float = 1.0,
        mol_tol: float = 0.01,
        ignore_species: bool = False,
        ignore_periodicity: bool = False,
    ) -> bool:
        """
        Determine whether two geometries match within the specified tolerances.

        Args:
            other (ChemicalEntity): The other entity to compare with.
            ltol (float): Lattice tolerance for structure comparison.
            stol (float): Site tolerance for structure comparison.
            angle_tol (float): Angle tolerance for structure comparison.
            mol_tol (float): Tolerance for molecule comparison.
            ignore_species (bool): Whether to compare positions without regard
                to the species or their distribution.
            ignore_periodicity (bool): Compare as molecules, converting any
                Structure from its Cartesian coordinates and ignoring its cell.
                Clusters split across periodic boundaries must be reconstructed
                before comparison. Defaults to False.

        Returns:
            bool: True if the geometries are considered the same, False otherwise.

        Raises:
            TypeError: If the geometries are of incompatible or unsupported types.
        """
        geom_a = self._require_geometry
        geom_b = other._require_geometry

        if ignore_periodicity:
            if isinstance(geom_a, Structure):
                geom_a = Molecule([site.species for site in geom_a], geom_a.cart_coords)
            if isinstance(geom_b, Structure):
                geom_b = Molecule([site.species for site in geom_b], geom_b.cart_coords)

        if isinstance(geom_a, Structure) and isinstance(geom_b, Structure):
            matcher = StructureMatcher(ltol=ltol, stol=stol, angle_tol=angle_tol)
            if ignore_species:
                geom_a = geom_a.copy()
                geom_b = geom_b.copy()
                for structure in (geom_a, geom_b):
                    for index in range(len(structure)):
                        structure.replace(index, "H")
            return bool(matcher.fit(geom_a, geom_b))

        if isinstance(geom_a, Molecule) and isinstance(geom_b, Molecule):
            if ignore_species:
                geom_a = geom_a.copy()
                geom_b = geom_b.copy()
                for molecule in (geom_a, geom_b):
                    for site in molecule:
                        site.species = "H"
            matcher = MoleculeMatcher(tolerance=mol_tol)
            return bool(matcher.fit(geom_a, geom_b))

        if type(geom_a) is not type(geom_b):
            raise TypeError(
                f"Cannot compare geometries of different types: "
                f"{type(geom_a).__name__} and {type(geom_b).__name__}."
            )

        raise TypeError(
            f"Unsupported geometry type: {type(geom_a).__name__}. "
            "Expected pymatgen Structure or Molecule."
        )

    # --- Bader Analysis Properties ---
    # Here we define property getters for Bader analysis attributes.
    @property
    def bader_charges(self) -> np.ndarray:
        """Returns the Bader charges as a numpy array, if available."""
        return self._require_site_property("bader_charge")

    @property
    def bader_net_charges(self) -> np.ndarray:
        """Returns the net Bader charges as a numpy array, if available."""
        if "bader_net_charge" in self._require_geometry.site_properties:
            return np.array(self._require_geometry.site_properties["bader_net_charge"])
        
        bader_net_charges = calculate_bader_net_charges(
            species_list=self.atomic_symbols,
            bader_charges=self.bader_charges,
            valence_electrons=self.valence_electrons
        )
        self._require_geometry.add_site_property("bader_net_charge", bader_net_charges)
        self._bader_net_charges_calculated = True
        return np.array(bader_net_charges)

    @property
    def bader_magnetic_moments(self) -> np.ndarray:
        """Returns the Bader magnetic moments as a numpy array, if available."""
        return self._require_site_property("bader_magmom")

    # --- Summed Site Properties Analysis ---
    # These methods allow summing site properties by species, optionally grouped by a type key. 
    # There are provided convenience methods for Bader charges and magnetic moments.
    def sum_site_property(
            self, 
            property_name: str, 
            by_type: bool = True
    ) -> dict[str, float | np.ndarray] | dict[str, dict[str, float | np.ndarray]]:
        """
        Sums a site property by species, optionally grouped by a type key. 

        Args:
            property_name (str): The name of the site property to sum.
            by_type (bool): Whether to group sites by type using the "type" site property.
    
        Returns:
            dict[str, float | np.ndarray] | dict[str, dict[str, float | np.ndarray]]: 
                A dictionary mapping species to the summed values, or a nested dictionary 
                if grouped by type.

        Raises:
            MissingGeometryError: If the entity has no geometry.
            MissingSitePropertyError: If the specified site property does not exist.
        """
        site_types = (
            self._require_geometry.site_properties.get("type") 
            if by_type else None
        )
        return sum_site_property_by_species(
            species_list=self.atomic_symbols,
            site_property=self._require_site_property(property_name),
            property_name=property_name,
            type=site_types
        )

    @property
    def sum_bader_net_charges(self) -> dict[str, float] | dict[str, dict[str, float]]:
        """Sum the stored net Bader charges by species and, if defined, by type.

        Returns:
            dict[str, float] | dict[str, dict[str, float]]: 
                A species-to-sum mapping, nested by type when grouping is available.

        Raises:
            MissingGeometryError: If the entity has no geometry.
            MissingSitePropertyError: If net Bader charges are not stored. Access
                `bader_net_charges` first to calculate and store them if needed.
        """
        net_charges = self.bader_net_charges
        site_types = self._require_geometry.site_properties.get("type")
        return sum_bader_net_charges(
            self.atomic_symbols,
            net_charges,
            type=site_types,
        )

    @property
    def sum_bader_magnetic_moments(self) -> dict[str, float] | dict[str, dict[str, float]]:
        """Sum Bader magnetic moments by species and, if defined, by type.

        Returns:
            dict[str, float] | dict[str, dict[str, float]]: 
                A species-to-sum mapping, nested by type when grouping is available.

        Raises:
            MissingGeometryError: If the entity has no geometry.
            MissingSitePropertyError: If Bader magnetic moments are not stored.
        """
        site_types = self._require_geometry.site_properties.get("type")
        return sum_bader_magnetic_moments(
            self.atomic_symbols,
            self.bader_magnetic_moments,
            self.net_magnetic_moment,
            type=site_types,
        )

    # --- Energy Calculation Methods ---
    # The following methods correspond to energy calculations and related properties
    def cohesive_energy(
        self,
        **named_atoms: ChemicalEntity | float,
    ) -> float:
        """Calculates the cohesive energy from isolated atomic references.

        Atomic references are passed by element symbol, as single-atom
        `ChemicalEntity` instances or numeric energies.
        Omitted elements use `atomic_references` stored at construction; supplied
        elements override them for this call without changing the stored mapping.

        Args:
            **named_atoms: Keyword arguments mapping atomic symbols (e.g., 'Au', 'O')
                to either a `ChemicalEntity` instance or its total energy as a float.

        Returns:
            float: The cohesive energy per atom, typically in eV/atom.

        Raises:
            StoichiometryError: If an entity reference is not a single atom or
                does not match its element symbol.
            MissingReferenceError: If atomic references are missing for any species
                present in the structure.
        """
        filtered_energies = ATOMIC.resolve(
            self, named_atoms, stored=self._atomic_references
        )

        return calculate_cohesive_energy(
            total_energy=self.total_energy,
            atomic_energies=filtered_energies,
            atomic_counts=self.composition,
        )

    # --- Visualization Methods ---
    # The following methods allow visualization of the structure and site 
    # properties using py3Dmol.
    def visualize(
        self,
        *,
        width: int = 600,
        height: int = 450,
        style: RenderStyle = "ball_and_stick",
        repeat: tuple[int, int, int] = (1, 1, 1),
        show_unit_cell: bool = True,
        element_colors: Mapping[str, str] | None = None,
        axes: AxesMode | bool | None = "auto",
        axes_length: float = 2.0,
        hover_labels: bool | LabelMode = True,
        index_base: Literal[0, 1] = 0,
    ) -> Any:
        """
        Creates an interactive py3Dmol viewer of the entity's geometry.

        Args:
            width: Viewer canvas width in pixels. Defaults to 600.
            height: Viewer canvas height in pixels. Defaults to 450.
            style: Molecular rendering preset (`'ball_and_stick'`, `'spacefill'`,
                or `'stick'`). Defaults to `'ball_and_stick'`.
            repeat: Supercell replication factors `(nx, ny, nz)` applied when the
                underlying geometry is a periodic `Structure`. Defaults to `(1, 1, 1)`.
            show_unit_cell: Whether to draw the unit cell bounding box for periodic
                `Structure` objects. Defaults to True.
            element_colors: Optional mapping from element symbols to CSS or hex
                color strings that overrides the default Jmol colors.
            axes: Reference axes fixed in the viewer's lower-right corner. `'auto'`
                shows lattice directions for periodic structures and Cartesian
                directions for molecules. `False` or `None` hides the overlay.
                Defaults to `'auto'`.
            axes_length: Scale factor for the overlay arrows. Defaults to 2.0.
            hover_labels: Controls interactive mouseover tooltips on atoms. Defaults
                to True.
            index_base: Starting index for site numbering (`0` for Python/Pymatgen,
                `1` for VASP/VESTA). Defaults to 0.

        Returns:
            A `py3Dmol.view` instance.
        """
        return build_py3dmol_view(
            self._require_geometry,
            width=width,
            height=height,
            style=style,
            repeat=repeat,
            show_unit_cell=show_unit_cell,
            element_colors=element_colors,
            axes=axes,
            axes_length=axes_length,
            hover_labels=hover_labels,
            index_base=index_base,
        )

    def visualize_site_property(
        self,
        *,
        property: str | Sequence[float] | np.ndarray,
        width: int = 600,
        height: int = 450,
        style: RenderStyle = "ball_and_stick",
        repeat: tuple[int, int, int] = (1, 1, 1),
        show_unit_cell: bool = True,
        axes: AxesMode | bool | None = "auto",
        axes_length: float = 2.0,
        hover_labels: bool | LabelMode = True,
        index_base: Literal[0, 1] = 0,
        property_name: str | None = None,
        cmap: str = "viridis",
        vmin: float | None = None,
        vmax: float | None = None,
        symmetric_clim: bool = False,
        value_format: str = ".2f",
    ) -> Any:
        """Visualizes a per-atom property as colors with an accompanying colorbar.

        Args:
            property: A `site_properties` key (for example, `'charge'`) or a
                1D sequence/NumPy array containing one value per site.
            width: Viewer canvas width in pixels. Defaults to 600.
            height: Viewer canvas height in pixels. Defaults to 450.
            style: Molecular rendering preset (`'ball_and_stick'`, `'spacefill'`,
                or `'stick'`). Defaults to `'ball_and_stick'`.
            repeat: Supercell replication factors for periodic structures.
                Defaults to `(1, 1, 1)`.
            show_unit_cell: Whether to draw the unit cell for periodic structures.
                Defaults to True.
            axes: Reference axes in the lower-right corner. `'auto'` shows lattice
                directions for periodic structures and Cartesian directions for
                molecules. `False` or `None` hides the overlay. Defaults to `'auto'`.
            axes_length: Scale factor for the overlay arrows. Defaults to 2.0.
            hover_labels: Controls interactive mouseover tooltips on atoms.
                Defaults to True.
            index_base: Starting index for site numbering, `0` or `1`. Defaults to 0.
            property_name: Colorbar title and tooltip prefix. Defaults to the
                `property` name when a site property key is passed.
            cmap: Matplotlib colormap name. Defaults to `'viridis'`.
            vmin: Minimum value for color scale normalization.
            vmax: Maximum value for color scale normalization.
            symmetric_clim: If True and `vmin`/`vmax` are None, centers color limits
                symmetrically around zero.
            value_format: Format specifier for property values. Defaults to `'.2f'`.

        Returns:
            A `ColorbarView` containing the viewer and color scale.
        """
        if property is None:
            raise ValueError("'property' is required for property visualization.")
        if isinstance(property, str):
            prop_values = self._require_site_property(property)
            resolved_name = property if property_name is None else property_name
        else:
            prop_values = property
            resolved_name = property_name

        return build_py3dmol_view(
            self._require_geometry,
            width=width,
            height=height,
            style=style,
            repeat=repeat,
            show_unit_cell=show_unit_cell,
            axes=axes,
            axes_length=axes_length,
            hover_labels=hover_labels,
            index_base=index_base,
            property_values=prop_values,
            property_name=resolved_name,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            symmetric_clim=symmetric_clim,
            value_format=value_format,
        )

    def visualize_bader_net_charge(
        self,
        *,
        width: int = 800,
        height: int = 600,
        style: RenderStyle = "ball_and_stick",
        repeat: tuple[int, int, int] = (1, 1, 1),
        show_unit_cell: bool = True,
        axes: AxesMode | bool | None = "auto",
        axes_length: float = 2.0,
        hover_labels: bool | LabelMode = True,
        index_base: Literal[0, 1] = 0,
        cmap: str = "viridis",
        vmin: float | None = None,
        vmax: float | None = None,
        symmetric_clim: bool = False,
        value_format: str = ".2f",
    ) -> Any:
        """
        Visualize the Bader net charge on the structure.

        Args:
            width: Width of the viewer in pixels.
            height: Height of the viewer in pixels.
            style: Molecular rendering preset. Defaults to `'ball_and_stick'`.
            repeat: Supercell replication factors. Defaults to `(1, 1, 1)`.
            show_unit_cell: Whether to show the unit cell.
            axes: Axes mode. Defaults to `'auto'`, which displays lattice
                directions externally for periodic structures.
            axes_length: Length of the axes.
            hover_labels: Whether to show hover labels.
            index_base: Base index for site labels.
            cmap: Matplotlib colormap name. Defaults to `'viridis'`.
            vmin: Minimum value for color scale normalization.
            vmax: Maximum value for color scale normalization.
            symmetric_clim: If True and `vmin`/`vmax` are None, centers color limits
                symmetrically around zero.
            value_format: Format specifier for property values. Defaults to `'.2f'`.
        """
        return self.visualize_site_property(
            property='bader_net_charge',
            property_name='Bader Net Charge',
            width=width,
            height=height,
            style=style,
            repeat=repeat,
            show_unit_cell=show_unit_cell,
            axes=axes,
            axes_length=axes_length,
            hover_labels=hover_labels,
            index_base=index_base,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            symmetric_clim=symmetric_clim,
            value_format=value_format,
        )

    def visualize_bader_magnetic_moment(
        self,
        *,
        width: int = 800,
        height: int = 600,
        style: RenderStyle = "ball_and_stick",
        repeat: tuple[int, int, int] = (1, 1, 1),
        show_unit_cell: bool = True,
        axes: AxesMode | bool | None = "auto",
        axes_length: float = 2.0,
        hover_labels: bool | LabelMode = True,
        index_base: Literal[0, 1] = 0,
        cmap: str = "viridis",
        vmin: float | None = None,
        vmax: float | None = None,
        symmetric_clim: bool = False,
        value_format: str = ".2f",
    ) -> Any:
        """
        Visualize Bader magnetic moments on the sites.

        Args:
            width: Width of the viewer in pixels.
            height: Height of the viewer in pixels.
            style: Molecular rendering preset. Defaults to `'ball_and_stick'`.
            repeat: Supercell replication factors. Defaults to `(1, 1, 1)`.
            show_unit_cell: Whether to show the unit cell.
            axes: Axes mode. Defaults to `'auto'`, which displays lattice
                directions externally for periodic structures.
            axes_length: Length of the axes.
            hover_labels: Whether to show hover labels.
            index_base: Base index for site labels.
            cmap: Matplotlib colormap name. Defaults to `'viridis'`.
            vmin: Minimum value for color scale normalization.
            vmax: Maximum value for color scale normalization.
            symmetric_clim: If True and `vmin`/`vmax` are None, centers color limits
                symmetrically around zero.
            value_format: Format specifier for property values. Defaults to `'.2f'`.
        """
        return self.visualize_site_property(
            property='bader_magmoms',
            property_name='Bader Magnetic Moments',
            width=width,
            height=height,
            style=style,
            repeat=repeat,
            show_unit_cell=show_unit_cell,
            axes=axes,
            axes_length=axes_length,
            hover_labels=hover_labels,
            index_base=index_base,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            symmetric_clim=symmetric_clim,
            value_format=value_format,
        )

    # --- Plotting Methods ---
    # This section contains public plotting methods for site properties.

    def plot_site_property(
        self,
        property_name: str,
        *,
        by_type: bool = True,
        sum_by_type: bool = False,
        element_colors: Mapping[str, str] | None = None,
        type_colors: Mapping[str, str] | Sequence[str] | None = None,
        decimals: int = 2,
        ylabel: str | None = None,
        title: str | None = None,
        figsize: tuple[float, float] = (4.8, 4.5),
        ax: plt.Axes | None = None,
        show: bool = True,
    ) -> tuple[plt.Figure, plt.Axes]:
        """
        Sum and plot a scalar atomic site property as a signed bar chart.

        Computes per-species or type-grouped sums for `property_name` via
        `sum_site_property` and delegates chart creation to the module-level
        `plot_site_property` function. Only 1D site properties (one scalar
        value per atom) are supported.

        When `by_type` is `True` and "type" is present in `site_properties` 
        and contains active labels, the plot layout depends on `sum_by_type`:
        - If `sum_by_type` is `True`, all species within each type group are
          summed into a single bar per group, colored using `type_colors` (or
          `DEFAULT_TYPE_COLORS` for unspecified groups) and shown in the
          legend.
        - If `sum_by_type` is `False`, groups are labeled along the bottom
          x-axis and individual species bars are plotted side-by-side within
          each group, colored using `element_colors` merged with
          `DEFAULT_ELEMENT_COLORS`.

        If `by_type` is `False` or `type_key` is `None` or contains no active 
        labels, a single contiguous cluster of bars grouped by element is plotted.

        Args:
            property_name (str): Name of the 1D scalar site property to sum
                and plot.
            by_type (bool, optional): Whether to group atoms by type if "type" is 
                present in `site_properties`. Defaults to `True`.
            sum_by_type (bool, optional): Whether to sum all species within
                each type group when `type_key` groupings exist. Defaults to
                `False`.
            element_colors (Mapping[str, str], optional): Custom mapping from
                element symbols to Matplotlib colors. Any element missing from
                this mapping falls back to `DEFAULT_ELEMENT_COLORS`. Defaults to
                `None`.
            type_colors (Mapping[str, str] or Sequence[str], optional): Custom
                colors for type groups when `sum_by_type` is `True`. Accepts
                either a `{type_name: color}` mapping or an ordered sequence of
                colors. Missing entries fall back to `DEFAULT_TYPE_COLORS`.
                Defaults to `None`.
            decimals (int, optional): Number of decimal places for bar value
                annotations. Defaults to `2`.
            ylabel (str, optional): Label for the y-axis. Defaults to `None`.
            title (str, optional): Title for the axes. Defaults to `None`.
            figsize (tuple[float, float], optional): Figure size `(width, height)`
                in inches when `ax` is `None`. Defaults to `(4.8, 4.5)`.
            ax (matplotlib.axes.Axes, optional): Existing axes to draw on,
                useful for multi-panel figures or insets. If `None`, a new
                figure and axes are created. Defaults to `None`.
            show (bool, optional): Whether to render the figure immediately via
                `plt.show()`. Set to `False` when populating multiple subplots
                with an external `ax`. Defaults to `True`.

        Returns:
            tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: The figure
            and axes containing the bar chart.

        Raises:
            ValueError: If `property_name` is not a 1D scalar site property,
                contains non-finite values, or has no values to plot.
        """
        summed = self.sum_site_property(property_name, by_type=by_type)
        fig, ax = plot_scalar_site_property(
            summed_property=summed,
            property_name=property_name,
            sum_by_type=sum_by_type,
            element_colors=element_colors,
            type_colors=type_colors,
            decimals=decimals,
            ylabel=ylabel,
            title=title,
            figsize=figsize,
            ax=ax,
        )
        if show:
            plt.show()
        return fig, ax

    def plot_bader_net_charges(
        self,
        *,
        by_type: bool = True,
        sum_by_type: bool = False,
        element_colors: Mapping[str, str] | None = None,
        type_colors: Mapping[str, str] | Sequence[str] | None = None,
        decimals: int = 2,
        ylabel: str | None = "Bader net charge (a.u.)",
        title: str | None = "Bader net charges",
        figsize: tuple[float, float] = (4.8, 4.5),
        ax: plt.Axes | None = None,
        show: bool = True,
    ) -> tuple[plt.Figure, plt.Axes]:
        """
        Sum and plot atomic Bader net charges as a signed bar chart.

        Uses the `"bader_net_charge"` site property and delegates summation
        and figure creation to `plot_scalar_site_property` with preconfigured
        chart styling (`ylabel="Bader net charge (|e|)"`,
        `title="Bader net charges"`, `decimals=2`, and `figsize=(4.8, 4.5)`).

        When `by_type` is `True` and "type" is present in `site_properties` 
        and contains active labels, the chart layout is controlled by `sum_by_type`:
        - If `sum_by_type` is `True`, all species within each type group are
          summed into a single bar per group, colored using `type_colors` (or
          `DEFAULT_TYPE_COLORS` for unspecified groups) and displayed in the
          legend.
        - If `sum_by_type` is `False`, groups are labeled along the bottom
          x-axis and individual species bars are plotted side-by-side within
          each group, colored using `element_colors` merged with
          `DEFAULT_ELEMENT_COLORS`.

        If `type_key` is `None` or contains no active labels, a single
        contiguous cluster of bars grouped by element is plotted.

        Args:
            by_type (bool, optional): Whether to group atoms by type if "type" is
                present in `site_properties`. Defaults to `True`.
            sum_by_type (bool, optional): Whether to sum all species within
                each type group when `type_key` groupings exist. Defaults to
                `False`.
            element_colors (Mapping[str, str] | None, optional): Custom mapping
                from element symbols to Matplotlib colors. Any element missing
                from this dictionary falls back to `DEFAULT_ELEMENT_COLORS`.
                Defaults to `None`.
            type_colors (Mapping[str, str] | Sequence[str] | None, optional):
                Custom mapping or ordered sequence of type-group colors when
                `sum_by_type` is `True`. Missing entries fall back to
                `DEFAULT_TYPE_COLORS`. Defaults to `None`.
            decimals (int, optional): Decimal places for bar annotations.
            ylabel (str | None, optional): Y-axis label.
            title (str | None, optional): Chart title.
            figsize (tuple[float, float], optional): Figure size when `ax` is `None`.
            ax (plt.Axes | None, optional): Existing axes to draw on, useful
                for multi-panel figures or insets. If `None`, a new figure and
                axes are created. Defaults to `None`.
            show (bool, optional): Whether to render the figure immediately via
                `plt.show()`. Set to `False` when populating multiple subplots
                with an external `ax`. Defaults to `True`.

        Returns:
            tuple[plt.Figure, plt.Axes]: The figure and axes containing the
            Bader net charge bar chart.

        Raises:
            ValueError: If `"bader_net_charge"` is not a 1D scalar site
                property, contains non-finite values, or has no values to plot.
        """
        self.bader_net_charges
        return self.plot_site_property(
            property_name="bader_net_charge",
            by_type=by_type,
            sum_by_type=sum_by_type,
            element_colors=element_colors,
            type_colors=type_colors,
            decimals=decimals,
            ylabel=ylabel,
            title=title,
            figsize=figsize,
            ax=ax,
            show=show,
        )

    def plot_bader_magnetic_moments(
        self,
        *,
        by_type: bool = True,
        sum_by_type: bool = False,
        element_colors: Mapping[str, str] | None = None,
        type_colors: Mapping[str, str] | Sequence[str] | None = None,
        decimals: int = 2,
        ylabel: str | None = r"Bader magnetic moment ($\mu_\mathrm{B}$)",
        title: str | None = "Bader magnetic moments",
        figsize: tuple[float, float] = (4.8, 4.5),
        ax: plt.Axes | None = None,
        show: bool = True,
    ) -> tuple[plt.Figure, plt.Axes]:
        """
        Sum and plot atomic Bader magnetic moments as a signed bar chart.

        Uses the `"bader_magmom"` site property and delegates summation and
        figure creation to `plot_scalar_site_property` with preconfigured
        chart styling (`ylabel="Bader magnetic moment ($\\mu_\\mathrm{B}$)"`,
        `title="Bader magnetic moments"`, `decimals=2`, and
        `figsize=(4.8, 4.5)`).

        When `by_type` is `True` and "type" is present in `site_properties`
        and contains active labels, the chart layout is controlled by `sum_by_type`:
        - If `sum_by_type` is `True`, all species within each type group are
          summed into a single bar per group, colored using `type_colors` (or
          `DEFAULT_TYPE_COLORS` for unspecified groups) and displayed in the
          legend.
        - If `sum_by_type` is `False`, groups are labeled along the bottom
          x-axis and individual species bars are plotted side-by-side within
          each group, colored using `element_colors` merged with
          `DEFAULT_ELEMENT_COLORS`.

        If `type_key` is `None` or contains no active labels, a single
        contiguous cluster of bars grouped by element is plotted.

        Args:
            by_type (bool, optional): Whether to group atoms by type if "type" is
                present in `site_properties`. Defaults to `True`.
            sum_by_type (bool, optional): Whether to sum all species within
                each type group when `type_key` groupings exist. Defaults to
                `False`.
            element_colors (Mapping[str, str] | None, optional): Custom mapping
                from element symbols to Matplotlib colors. Any element missing
                from this dictionary falls back to `DEFAULT_ELEMENT_COLORS`.
                Defaults to `None`.
            type_colors (Mapping[str, str] | Sequence[str] | None, optional):
                Custom mapping or ordered sequence of type-group colors when
                `sum_by_type` is `True`. Missing entries fall back to
                `DEFAULT_TYPE_COLORS`. Defaults to `None`.
            decimals (int, optional): Decimal places for bar annotations.
            ylabel (str | None, optional): Y-axis label.
            title (str | None, optional): Chart title.
            figsize (tuple[float, float], optional): Figure size when `ax` is `None`.
            ax (plt.Axes | None, optional): Existing axes to draw on, useful
                for multi-panel figures or insets. If `None`, a new figure and
                axes are created. Defaults to `None`.
            show (bool, optional): Whether to render the figure immediately via
                `plt.show()`. Set to `False` when populating multiple subplots
                with an external `ax`. Defaults to `True`.

        Returns:
            tuple[plt.Figure, plt.Axes]: The figure and axes containing the
            Bader magnetic moment bar chart.

        Raises:
            ValueError: If `"bader_magmom"` is not a 1D scalar site property,
                contains non-finite values, or has no values to plot.
        """
        return self.plot_site_property(
            property_name="bader_magmom",
            by_type=by_type,
            sum_by_type=sum_by_type,
            element_colors=element_colors,
            type_colors=type_colors,
            decimals=decimals,
            ylabel=ylabel,
            title=title,
            figsize=figsize,
            ax=ax,
            show=show,
        )

    # --- Private Helper Methods ---
    # This last section contains private helper methods, which includes:
    #   - Validation of geometry existence and periodicity
    #   - Validation of site properties
    # Reference validation lives in `scimulib.references` as declarative specs.
    @property
    def _require_geometry(self) -> Structure | Molecule:
        """Returns the underlying geometry or raises MissingGeometryError."""
        if self._structure is None:
            raise MissingGeometryError(
                f"Cannot access to geometric properties and methods: no geometry is set on "
                f"this {self.__class__.__name__} instance."
            )
        return self._structure

    @property
    def _require_periodic(self) -> Structure:
        """Returns the underlying periodic geometry or raises NonPeriodicGeometryError."""
        geometry = self._require_geometry
        if not isinstance(geometry, Structure):
            raise NonPeriodicGeometryError(
                f"Periodic property or method is not available: {self.__class__.__name__} "
                f"holds a non-periodic '{type(geometry).__name__}' object."
            )
        return geometry

    def _require_site_property(self, property_name: str) -> np.ndarray:
        """Ensures that the specified site property exists and returns it as a numpy array."""
        geometry = self._require_geometry
        if property_name not in geometry.site_properties:
            raise MissingSitePropertyError(
                f"Site property '{property_name}' is not available on this "
                f"{self.__class__.__name__} instance."
            )
        return np.array(geometry.site_properties[property_name], dtype=float)

    def _valid_site_property(self, property: Sequence[Any]):
        """Validates that the site property is a sequence and has the correct 
        length matching the number of sites."""
        geometry = self._require_geometry
        if not isinstance(property, Sequence) or isinstance(property, (str, bytes)):
            raise TypeError(
                f"Site property must be a sequence (list, tuple, etc.), got {type(property).__name__}."
            )
        if len(property) != len(geometry.sites):
            raise MismatchedDataError(
                f"Site property length {len(property)} does not match the number of sites "
                f"{len(geometry.sites)} in this {self.__class__.__name__} instance."
            )


class Nanocluster(ChemicalEntity):
    """
    A non-periodic atomic aggregate, such as a nanoparticle model.

    A periodic `Structure` assigned as geometry is converted to a `Molecule`
    using its Cartesian coordinates.
    """
    def __init__(
            self, 
            name: str, 
            total_energy: float | None = None, 
            net_magnetic_moment: float | None = None,
            geometry: Molecule | None = None, 
            valence_electrons: dict[str, int] | None = None,
            *,
            atomic_references: Mapping[str, ChemicalEntity | float] | None = None,
            relaxed_references: Mapping[str, ChemicalEntity | float] | None = None,
            frozen_references: Mapping[str, ChemicalEntity | float] | None = None,
    ):
        """
        Initializes a nanocluster.

        Args:
            name: Non-empty name of the nanocluster.
            total_energy: Total energy, or None if unavailable.
            net_magnetic_moment: Net magnetic moment, or None if unavailable.
            geometry: A `Molecule`, `Structure`, or None. Structures are converted
                to molecules using Cartesian coordinates.
            valence_electrons: Element symbols mapped to valence-electron counts,
                or None if unavailable.
            atomic_references: Isolated atoms or their energies, keyed by element.
            relaxed_references: Relaxed monometallic clusters or their energies.
            frozen_references: Frozen monometallic clusters or their energies.
                Cluster references are only accepted for systems containing at
                least two metallic elements. Numeric energies cannot be checked
                for cluster size, composition, or geometry.
        """
        super().__init__(name=name, total_energy=total_energy,
                         net_magnetic_moment=net_magnetic_moment,
                         geometry=geometry, valence_electrons=valence_electrons,
                         atomic_references=atomic_references)
        self._relaxed_references = _RELAXED_CLUSTER.store(self, relaxed_references)
        self._frozen_references = _FROZEN_CLUSTER.store(self, frozen_references)

    @ChemicalEntity.geometry.setter
    def geometry(self, object: Structure | Molecule | None):
        """Sets the nanocluster geometry, converting a `Structure` to a `Molecule`."""
        if isinstance(object, Structure):
            object = Molecule(
                species=object.species,
                coords=object.cart_coords,
                site_properties=object.site_properties
            )
        elif object is not None and not isinstance(object, Molecule):
            raise TypeError("Geometry must be a Structure, Molecule, or None.")
        
        ChemicalEntity.geometry.fset(self, object)

    @property
    def relaxed_references(self) -> dict[str, ChemicalEntity | float]:
        """Stored relaxed monometallic references, keyed by element."""
        return self._relaxed_references.copy()

    @property
    def frozen_references(self) -> dict[str, ChemicalEntity | float]:
        """Stored frozen monometallic references, keyed by element."""
        return self._frozen_references.copy()

    def ideal_cohesive_energy(
        self, **named_clusters: tuple[ChemicalEntity | float, ChemicalEntity | float]
    ) -> float:
        """
        Calculates the composition-weighted ideal cohesive energy.

        Missing elements use stored relaxed cluster and atomic references.
        A supplied pair overrides both references for its element for this call.

        Args:
            **named_clusters: Element symbols mapped to `(cluster, atom)` pairs.
                Each reference may be a `ChemicalEntity` or a numeric total energy.
                Entity cluster references must be monometallic and have the same
                atom count as this nanocluster; entity atom references must contain
                one atom of one species.

        Returns:
            float: Ideal cohesive energy in eV/atom.

        Raises:
            MissingGeometryError: If this nanocluster or an entity reference lacks
                the geometry needed to determine its composition or atom count.
            MissingDataError: If an entity reference has no total energy.
            MissingReferenceError: If cluster or atom references do not cover all
                elements in the nanocluster.
            StoichiometryError: If an entity reference is not monometallic, has the
                wrong cluster size, or is not a single-atom atomic reference.
            IndexError: If a reference pair has fewer than two entries.
            TypeError: If a pair cannot be indexed or a reference cannot be
                converted to float.
            ValueError: If a reference cannot be converted to float.
        """
        mono_cluster_coh = {}

        mono_clusters = {
            name: pair[0] for name, pair in named_clusters.items()
        }
        atoms = {
            name: pair[1] for name, pair in named_clusters.items()
        }

        mono_clusters_refs = _RELAXED_CLUSTER.resolve(
            self, mono_clusters, stored=self._relaxed_references
        )
        atom_refs = ATOMIC.resolve(self, atoms, stored=self._atomic_references)

        total_atoms = len(self._require_geometry)
        for name, ref in mono_clusters_refs.items():
            mono_cluster_coh[name] = calculate_cohesive_energy(
                total_energy=ref,
                atomic_energies={name: atom_refs[name]},
                atomic_counts={name: total_atoms},
            )

        return calculate_ideal_cohesive_energy(
            mono_cohesive_energies=mono_cluster_coh,
            atomic_fractions=self.atomic_fractions
        )

    def mix_cohesive_energy(
        self, **named_clusters: tuple[ChemicalEntity | float, ChemicalEntity | float]
    ) -> float:
        """
        Calculates cohesive energy relative to the ideal value.

        Missing elements use the stored relaxed cluster and atomic references.

        Args:
            **named_clusters: Element symbols mapped to `(cluster, atom)` pairs,
                as accepted by `ideal_cohesive_energy`.

        Returns:
            float: Difference in cohesive energies, in eV/atom.

        Raises:
            MissingGeometryError: If this nanocluster or an entity reference lacks
                the geometry needed to validate the references.
            MissingDataError: If an entity reference has no total energy.
            MissingReferenceError: If references do not cover every element.
            StoichiometryError: If an entity reference is not monometallic, has an
                incorrect cluster size, or is not a single-atom atomic reference.
            IndexError: If a reference pair has fewer than two entries.
            TypeError: If a pair cannot be indexed or a reference cannot be
                converted to float.
            ValueError: If a reference cannot be converted to float.
        """
        ideal_coh = self.ideal_cohesive_energy(**named_clusters)
        atoms = {name: pair[1] for name, pair in named_clusters.items()}
        return self.cohesive_energy(**atoms) - ideal_coh

    def mixing_energy(self, **named_clusters: ChemicalEntity | float) -> float:
        """
        Calculates the mixing energy relative to relaxed monometallic clusters.

        Omitted elements use stored relaxed references; supplied elements override
        them for this call.

        Args:
            **named_clusters: Element symbols mapped to monometallic
                `ChemicalEntity` references or numeric total energies. Entity
                references must have the same number of atoms as this nanocluster.

        Returns:
            float: `E_alloy - sum(x_i * E_relaxed_i)`, in the energy units of the
            inputs (typically eV).

        Raises:
            MissingGeometryError: If this nanocluster or an entity reference lacks
                the geometry needed to validate the references.
            MissingDataError: If this nanocluster or an entity reference lacks a
                total energy.
            TypeError: If a keyword energy cannot be converted to float.
            ValueError: If a keyword energy cannot be converted to float.
            StoichiometryError: If an entity reference is not monometallic or has
                the wrong atom count, or if the atomic fractions are invalid.
            MissingReferenceError: If a monometallic reference is missing for any
                element in the nanocluster.
            KeyError: If entity references cover the elements but their keyword
                names do not include every element symbol.
            EnergyCalculationError: If the alloy or a used reference energy is
                non-finite.
        """
        cluster_refs = _RELAXED_CLUSTER.resolve(
            self, named_clusters, stored=self._relaxed_references
        )

        return calculate_mixing_energy(
            alloy_energy=self.total_energy,
            mono_energies=cluster_refs,
            atomic_fractions=self.atomic_fractions
        )
    
    def strain_mixing_energy(
        self, **named_clusters: tuple[ChemicalEntity | float, ChemicalEntity | float]
    ) -> float:
        """
        Calculates a composition-weighted difference between cluster references.

        Omitted elements use stored frozen and relaxed references. A supplied
        pair overrides both references for its element for this call.

        Args:
            **named_clusters: Element symbols mapped to `(frozen, relaxed)` pairs
                of `ChemicalEntity` references or numeric total energies. Entity
                references must be monometallic and match the nanocluster's atom
                count; frozen entity references must also match its geometry,
                ignoring periodicity.
                Geometry and atom counts cannot be checked for numeric references.

        Returns:
            float: `sum(x_i * (E_frozen_i - E_relaxed_i))`, in the energy
            units of the inputs (typically eV).

        Raises:
            MissingGeometryError: If this nanocluster or an entity reference lacks
                the geometry needed to validate the references.
            MissingDataError: If an entity reference lacks a total energy.
            MissingReferenceError: If a frozen or relaxed reference is missing for
                an element in the nanocluster.
            StoichiometryError: If an entity reference is not monometallic or has
                the wrong atom count, or if the atomic fractions are invalid.
            MismatchedGeometryError: If a frozen entity reference does not match
                this nanocluster's geometry.
            RuntimeError: If the molecule matcher cannot run, for example because
                the Open Babel Python bindings are unavailable.
            KeyError: If entity references cover the elements but their keyword
                names do not include every element symbol.
            IndexError: If a reference pair has fewer than two entries.
            TypeError: If a pair cannot be indexed or an energy cannot be converted
                to float.
            ValueError: If an energy cannot be converted to float.
            EnergyCalculationError: If a used reference energy is non-finite.
        """
        frozen_clusters = {
            name: pair[0] for name, pair in named_clusters.items()
        }
        relaxed_clusters = {
            name: pair[1] for name, pair in named_clusters.items()
        }
        
        frozen_refs = _FROZEN_CLUSTER.resolve(
            self, frozen_clusters, stored=self._frozen_references
        )
        relaxed_refs = _RELAXED_CLUSTER.resolve(
            self, relaxed_clusters, stored=self._relaxed_references
        )
        
        return calculate_strain_mixing_energy(
            frozen_energies=frozen_refs,
            relaxed_energies=relaxed_refs,
            atomic_fractions=self.atomic_fractions
        )

    def interaction_mixing_energy(self, **named_clusters: ChemicalEntity | float) -> float:
        """
        Attempts to calculate the interaction contribution to mixing energy.

        Omitted elements use stored frozen references; supplied elements override
        them for this call.

        Args:
            **named_clusters: Element symbols mapped to frozen monometallic
                `ChemicalEntity` references or numeric total energies. Entity
                references must match the nanocluster's atom count and geometry,
                ignoring periodicity;
                numeric references cannot be checked for either.

        Returns:
            float: Intended interaction contribution, `E_alloy - sum(x_i *
            E_frozen_i)`, in the energy units of the inputs (typically eV).

        Raises:
            MissingGeometryError: If this nanocluster or an entity reference lacks
                the geometry needed to validate the references.
            MissingDataError: If this nanocluster or an entity reference lacks a
                total energy.
            MissingReferenceError: If a frozen reference is missing for an element.
            StoichiometryError: If an entity reference is not monometallic or has
                the wrong atom count.
            MismatchedGeometryError: If a frozen entity reference does not match
                this nanocluster's geometry.
            RuntimeError: If the molecule matcher cannot run, for example because
                the Open Babel Python bindings are unavailable.
            KeyError: If entity references cover the elements but their keyword
                names do not include every element symbol.
            TypeError: If a keyword energy cannot be converted to float.
            ValueError: If a keyword energy cannot be converted to float.
        """
        frozen_refs = _FROZEN_CLUSTER.resolve(
            self, named_clusters, stored=self._frozen_references
        )

        return calculate_interact_mixing_energy(
            alloy_energy=self.total_energy,
            frozen_energies=frozen_refs,
            atomic_fractions=self.atomic_fractions
        )


class Surface(ChemicalEntity):
    """A periodic surface model representing a great variety of materials."""

    def __init__(
        self, 
        name: str, 
        total_energy: float | None = None, 
        net_magnetic_moment: float | None = None,
        geometry: Structure | None = None, 
        valence_electrons: dict[str, int] | None = None,
        *,
        atomic_references: Mapping[str, ChemicalEntity | float] | None = None,
    ):
        """
        Initializes a surface model.

        Attributes:
            name (str): The name of the surface model.
            total_energy (float | None): The total energy of the surface model.
            net_magnetic_moment (float | None): The net magnetic moment of the surface model.
            geometry (Structure | None): The geometry of the surface model.
            valence_electrons (dict[str, int] | None): The valence electrons of the 
                surface model.
            atomic_references: Isolated atoms or their energies, keyed by element.
        """
        super().__init__(name=name, total_energy=total_energy,
                         net_magnetic_moment=net_magnetic_moment,
                         geometry=geometry, valence_electrons=valence_electrons,
                         atomic_references=atomic_references)

        
class MetalOxide(Surface):
    """A periodic surface model representing a metal oxide."""

    def __init__(
        self, 
        name: str, 
        total_energy: float | None = None, 
        net_magnetic_moment: float | None = None,
        geometry: Structure | None = None, 
        valence_electrons: dict[str, int] | None = None,
        *,
        atomic_references: Mapping[str, ChemicalEntity | float] | None = None,
        pristine_reference: MetalOxide | None = None,
        oxygen_reference: ChemicalEntity | None = None,
    ):
        """
        Initializes a metal oxide surface model.

        Attributes:
            name (str): The name of the metal oxide surface model.
            total_energy (float | None): The total energy of the metal oxide surface model.
            net_magnetic_moment (float | None): The net magnetic moment of the metal oxide surface model.
            geometry (Structure | None): The geometry of the metal oxide surface model.
            valence_electrons (dict[str, int] | None): The valence electrons of the 
                metal oxide surface model.
            atomic_references: Isolated atoms or their energies, keyed by element.
            pristine_reference: Pristine oxide for vacancy calculations.
            oxygen_reference: O2 molecule for vacancy calculations.
                When both are provided, their mass balance is checked against
                the number of missing oxygen atoms inferred from the geometries.
        """
        super().__init__(name=name, total_energy=total_energy,
                         net_magnetic_moment=net_magnetic_moment,
                         geometry=geometry, valence_electrons=valence_electrons,
                         atomic_references=atomic_references)
        if pristine_reference is not None:
            if not isinstance(pristine_reference, MetalOxide):
                raise TypeError("Pristine must be a MetalOxide.")
            pristine_reference._require_geometry
            _validate_finite_reference_energy(pristine_reference.total_energy, "Pristine")
        if oxygen_reference is not None:
            _validate_oxygen_reference(oxygen_reference)
            _validate_finite_reference_energy(oxygen_reference.total_energy, "Oxygen")
        self._pristine_reference = pristine_reference
        self._oxygen_reference = oxygen_reference
        if pristine_reference is not None and oxygen_reference is not None:
            oxygen_difference = _infer_oxygen_vacancies(
                pristine_reference.composition, self.composition
            )
            check_mass_balance(
                pristine_reference,
                {"defective": self, "oxygen": oxygen_reference},
                coefficients={"defective": 1, "oxygen": oxygen_difference / 2},
            )

    @property
    def pristine_reference(self) -> MetalOxide | None:
        """Stored pristine oxide for vacancy calculations."""
        return self._pristine_reference

    @property
    def oxygen_reference(self) -> ChemicalEntity | None:
        """Stored O2 molecule for vacancy calculations."""
        return self._oxygen_reference

    def vacancy_formation_energy(
        self,
        *,
        pristine: MetalOxide | None = None,
        oxygen: ChemicalEntity | None = None,
        num_vacancies: int = 1
    ) -> float:
        """Calculate the total oxygen-vacancy formation energy.

        This instance is the defective oxide. `pristine` is the oxide before
        oxygen removal and `oxygen` is an O2 reference with its total molecular
        energy. All three energies must use the same units (typically eV).
        Omitted references use those stored on the instance; explicit references
        must be passed by keyword and override them for this call only. The
        vacancy count defaults to one even when references are stored, and must
        be specified for multiple vacancies.

        The result is E_defective - E_pristine + num_vacancies * E_O2 / 2.
        Entity geometries are required to validate the oxygen reference and
        the mass balance. The result is total energy, not energy per vacancy.

        Args:
            pristine: Pristine oxide, or None to use the stored reference.
            oxygen: O2 reference, or None to use the stored reference.
            num_vacancies: Positive number of oxygen vacancies represented.

        Returns:
            float: Total vacancy formation energy in the energy units of the inputs.

        Raises:
            TypeError: If either reference is not a chemical entity.
            MissingReferenceError: If the pristine oxide or O2 reference is missing.
            StoichiometryError: If the vacancy count, O2 reference, or mass
                balance is invalid.
            MissingGeometryError: If an entity lacks geometry.
            MissingDataError: If an entity lacks total energy.
            EnergyCalculationError: If an energy is non-finite.
        """
        pristine = pristine if pristine is not None else self._pristine_reference
        oxygen = oxygen if oxygen is not None else self._oxygen_reference
        if pristine is None or oxygen is None:
            raise MissingReferenceError("Pristine oxide and O2 references are required.")
        if not isinstance(pristine, MetalOxide) or not isinstance(oxygen, ChemicalEntity):
            raise TypeError("Pristine must be a MetalOxide and oxygen a ChemicalEntity.")
        _validate_vacancy_count(num_vacancies)
        _validate_oxygen_reference(oxygen)

        references = MASS_BALANCE.resolve(
            pristine,
            {"defective": self, "oxygen": oxygen},
            coefficients={"defective": 1, "oxygen": num_vacancies / 2},
        )
        return calculate_vacancy_formation_energy(
            defective_energy=references["defective"],
            pristine_energy=pristine.total_energy,
            defective_site_energy=references["oxygen"] / 2,
            num_vacancies=num_vacancies,
        )


class SupportedSystem(ChemicalEntity):
    """A nanocluster supported on a surface.

    The component geometries and the supported geometry must have identical
    combined compositions. Components and entity references remain live and
    are revalidated when used.

    Relaxed and frozen references are complete supported systems: each has the
    same surface composition and a monometallic cluster of the original size.
    Frozen entity references must also match the complete system geometry.
    Numeric references are total energies of those complete systems; their
    composition and geometry cannot be checked.

    Atomic, relaxed and frozen references may be stored or supplied to energy
    methods. Stored mappings may be partial; supplied values override them for
    one call, and live references are checked again when used. For oxygen
    vacancies, a pristine supported system and O2 can also be stored;
    otherwise O2 may come from the oxide surface.
    """

    def __init__(
        self,
        name: str,
        total_energy: float | None = None,
        net_magnetic_moment: float | None = None,
        geometry: Structure | Molecule | None = None,
        valence_electrons: dict[str, float] | None = None,
        *,
        nanocluster: Nanocluster,
        surface: Surface,
        atomic_references: Mapping[str, ChemicalEntity | float] | None = None,
        relaxed_references: Mapping[str, ChemicalEntity | float] | None = None,
        frozen_references: Mapping[str, ChemicalEntity | float] | None = None,
        pristine_reference: "SupportedSystem | None" = None,
        oxygen_reference: ChemicalEntity | None = None,
    ):
        """Create a supported system and validate its components and references.

        Args:
            name: Name of the supported system.
            total_energy: Total energy, or None if unavailable.
            net_magnetic_moment: Net magnetic moment, or None if unavailable.
            geometry: Combined geometry of the supported system.
            valence_electrons: Valence-electron counts keyed by element.
            nanocluster: Isolated nanocluster component.
            surface: Isolated surface component.
            atomic_references: Optional isolated-atom references keyed by element.
            relaxed_references: Optional relaxed supported references keyed by
                nanocluster species.
            frozen_references: Optional frozen supported references keyed by
                nanocluster species.
            pristine_reference: Optional pristine supported system for vacancy
                calculations.
            oxygen_reference: Optional O2 reference for vacancy calculations.

        Raises:
            TypeError: If a component or vacancy reference has an unsupported type.
            MissingGeometryError: If a required component or entity reference
                lacks geometry.
            MissingDataError: If a validated entity reference lacks total energy.
            MismatchedGeometryError: If a frozen reference does not match the
                supported-system geometry.
            StoichiometryError: If component or reference compositions do not
                balance, or the oxygen reference is not O2.
            EnergyCalculationError: If a stored vacancy reference energy is
                non-finite.
        """
        if not isinstance(nanocluster, Nanocluster):
            raise TypeError("Nanocluster must be a Nanocluster.")
        if not isinstance(surface, Surface):
            raise TypeError("Surface must be a Surface.")
        self._nanocluster = nanocluster
        self._surface = surface
        super().__init__(
            name, total_energy, net_magnetic_moment, geometry, valence_electrons,
            atomic_references=atomic_references,
        )
        self._validate_components()
        self._relaxed_references = _SUPPORTED_RELAXED.store(self, relaxed_references)
        self._frozen_references = _SUPPORTED_FROZEN.store(self, frozen_references)
        if pristine_reference is not None:
            if not isinstance(pristine_reference, SupportedSystem):
                raise TypeError("Pristine must be a SupportedSystem.")
            if not isinstance(pristine_reference.surface, MetalOxide):
                raise TypeError("Pristine must have a MetalOxide surface.")
            pristine_reference._validate_components()
            _validate_finite_reference_energy(pristine_reference.total_energy, "Pristine")
        if oxygen_reference is not None:
            _validate_oxygen_reference(oxygen_reference)
            _validate_finite_reference_energy(oxygen_reference.total_energy, "Oxygen")
        self._pristine_reference = pristine_reference
        self._oxygen_reference = oxygen_reference
        if pristine_reference is not None and oxygen_reference is not None:
            oxygen_difference = _infer_oxygen_vacancies(
                pristine_reference.surface.composition, self.surface.composition
            )
            self._validate_vacancy_composition(
                pristine_reference, oxygen_reference, oxygen_difference
            )

    @property
    def nanocluster(self) -> Nanocluster:
        """The isolated nanocluster used as a component reference."""
        return self._nanocluster

    @property
    def surface(self) -> Surface:
        """The isolated surface used as a component reference."""
        return self._surface

    @property
    def relaxed_references(self) -> dict[str, ChemicalEntity | float]:
        """Stored relaxed supported references, keyed by nanocluster element."""
        return self._relaxed_references.copy()

    @property
    def frozen_references(self) -> dict[str, ChemicalEntity | float]:
        """Stored frozen supported references, keyed by nanocluster element."""
        return self._frozen_references.copy()

    @property
    def pristine_reference(self) -> "SupportedSystem | None":
        """Stored pristine supported system for vacancy calculations."""
        return self._pristine_reference

    @property
    def oxygen_reference(self) -> ChemicalEntity | None:
        """Stored O2 reference for vacancy calculations."""
        return self._oxygen_reference

    @property
    def _mixing_atomic_fractions(self) -> dict[str, float]:
        """Return the atomic fractions of the nanocluster component."""
        return self.nanocluster.atomic_fractions

    def _validate_components(self) -> None:
        """Require the system composition to equal its surface and cluster parts.

        Raises:
            MissingGeometryError: If the supported system or a component lacks
                geometry.
            StoichiometryError: If the component compositions do not balance
                with the supported-system composition.
        """
        check_mass_balance(self, {"nanocluster": self.nanocluster, "surface": self.surface})

    def adsorption_energy(self) -> float:
        """Calculate the adsorption energy from the component energies.

        Returns:
            float: `E_supported - E_surface - E_nanocluster`, in the energy
            units of the inputs.

        Raises:
            MissingGeometryError: If the system or a component lacks geometry.
            MissingDataError: If a required total energy is unavailable.
            StoichiometryError: If the component compositions do not balance.
            EnergyCalculationError: If a required energy or the result is non-finite.
        """
        self._validate_components()
        return calculate_adsorption_energy(
            self.total_energy, self.surface.total_energy, self.nanocluster.total_energy
        )

    def cohesive_energy(self, **named_atoms: ChemicalEntity | float) -> float:
        """Calculate the cohesive energy per atom of the complete supported system.

        Args:
            **named_atoms: Atomic references or total energies keyed by element.
                Supplied references override those stored on the system.

        Returns:
            float: Cohesive energy per atom in the energy units of the inputs.

        Raises:
            MissingGeometryError: If a required geometry is unavailable.
            MissingDataError: If a required total energy is unavailable.
            MissingReferenceError: If an atomic reference is missing.
            StoichiometryError: If compositions or atomic references are invalid.
            EnergyCalculationError: If a required energy or the result is non-finite.
        """
        self._validate_components()
        return super().cohesive_energy(**named_atoms)

    def ideal_cohesive_energy(
        self,
        *,
        atomic_references: Mapping[str, ChemicalEntity | float] | None = None,
        **named_clusters: tuple[ChemicalEntity | float, ChemicalEntity | float],
    ) -> float:
        """Average complete-reference cohesive energies using cluster fractions.

        Pairs map cluster species to (supported monometallic reference, atom).
        Atomic references for surface species may be stored at construction or
        supplied through `atomic_references`; pairs override them for this call.

        Args:
            atomic_references: Atomic references or energies keyed by element.
            **named_clusters: Cluster element symbols mapped to `(cluster, atom)`
                pairs, each containing an entity reference or total energy.

        Returns:
            float: Composition-weighted ideal cohesive energy per atom.

        Raises:
            MissingGeometryError: If a required geometry is unavailable.
            MissingDataError: If a required total energy is unavailable.
            MissingReferenceError: If a cluster or atomic reference is missing.
            StoichiometryError: If component or reference compositions are invalid.
            EnergyCalculationError: If a required energy or the result is non-finite.
        """
        clusters = {name: pair[0] for name, pair in named_clusters.items()}
        atoms = dict(atomic_references) if atomic_references is not None else {}
        atoms.update({name: pair[1] for name, pair in named_clusters.items()})
        self._validate_components()
        cluster_refs = _SUPPORTED_RELAXED.resolve(
            self, clusters, stored=self._relaxed_references
        )
        atom_refs = ATOMIC.resolve(self, atoms, stored=self._atomic_references)
        surface_comp = self.surface.composition
        cluster_size = sum(self.nanocluster.composition.values())
        cohesive = {}
        for symbol, energy in cluster_refs.items():
            counts = dict(surface_comp)
            counts[symbol] = counts.get(symbol, 0) + cluster_size
            cohesive[symbol] = calculate_cohesive_energy(
                energy, atom_refs, counts
            )
        return calculate_ideal_cohesive_energy(cohesive, self._mixing_atomic_fractions)

    def mix_cohesive_energy(
        self,
        *,
        atomic_references: Mapping[str, ChemicalEntity | float] | None = None,
        **named_clusters: tuple[ChemicalEntity | float, ChemicalEntity | float],
    ) -> float:
        """Calculate complete-system cohesion minus the ideal cohesive energy.

        Args:
            atomic_references: Atomic references or energies keyed by element.
            **named_clusters: Cluster element symbols mapped to `(cluster, atom)`
                reference pairs, as accepted by `ideal_cohesive_energy`.

        Returns:
            float: Difference in cohesive energies per atom.

        Raises:
            MissingGeometryError: If a required geometry is unavailable.
            MissingDataError: If a required total energy is unavailable.
            MissingReferenceError: If an atomic or cluster reference is missing.
            StoichiometryError: If component or reference compositions are invalid.
            EnergyCalculationError: If a required energy or the result is non-finite.
        """
        atoms = dict(atomic_references) if atomic_references is not None else {}
        atoms.update({name: pair[1] for name, pair in named_clusters.items()})
        return self.cohesive_energy(**atoms) - self.ideal_cohesive_energy(
            atomic_references=atomic_references, **named_clusters
        )

    def mixing_energy(self, **named_clusters: ChemicalEntity | float) -> float:
        """Return mixing energy using relaxed complete-system references.

        References are keyed by nanocluster species and weighted by their
        nanocluster fractions; supplied values override stored references.

        Args:
            **named_clusters: Relaxed supported references or total energies
                keyed by nanocluster element.

        Returns:
            float: Mixing energy in the energy units of the inputs.

        Raises:
            MissingGeometryError: If a required geometry is unavailable.
            MissingDataError: If a required total energy is unavailable.
            MissingReferenceError: If a relaxed reference is missing.
            StoichiometryError: If component or reference compositions are invalid.
            EnergyCalculationError: If a required energy or the result is non-finite.
        """
        self._validate_components()
        cluster_refs = _SUPPORTED_RELAXED.resolve(
            self, named_clusters, stored=self._relaxed_references
        )
        return calculate_mixing_energy(
            alloy_energy=self.total_energy,
            mono_energies=cluster_refs,
            atomic_fractions=self._mixing_atomic_fractions,
        )

    def strain_mixing_energy(
        self, **named_clusters: tuple[ChemicalEntity | float, ChemicalEntity | float]
    ) -> float:
        """Return strain mixing energy using (frozen, relaxed) supported references.

        Entity references contain the complete support and monometallic
        cluster; frozen geometries must match the complete system.

        Args:
            **named_clusters: Nanocluster element symbols mapped to `(frozen,
                relaxed)` supported reference or total-energy pairs.

        Returns:
            float: Strain mixing energy in the energy units of the inputs.

        Raises:
            MissingGeometryError: If a required geometry is unavailable.
            MissingDataError: If a required total energy is unavailable.
            MissingReferenceError: If a frozen or relaxed reference is missing.
            StoichiometryError: If component or reference compositions are invalid.
            MismatchedGeometryError: If a frozen reference geometry does not match.
            EnergyCalculationError: If a required energy or the result is non-finite.
        """
        frozen_clusters = {name: pair[0] for name, pair in named_clusters.items()}
        relaxed_clusters = {name: pair[1] for name, pair in named_clusters.items()}
        self._validate_components()
        frozen_refs = _SUPPORTED_FROZEN.resolve(
            self, frozen_clusters, stored=self._frozen_references
        )
        relaxed_refs = _SUPPORTED_RELAXED.resolve(
            self, relaxed_clusters, stored=self._relaxed_references
        )
        return calculate_strain_mixing_energy(
            frozen_energies=frozen_refs,
            relaxed_energies=relaxed_refs,
            atomic_fractions=self._mixing_atomic_fractions,
        )

    def interaction_mixing_energy(self, **named_clusters: ChemicalEntity | float) -> float:
        """Calculate interaction mixing energy using frozen supported references.

        Args:
            **named_clusters: Frozen supported references or total energies keyed
                by nanocluster element. Supplied values override stored references.

        Returns:
            float: Interaction mixing energy in the energy units of the inputs.

        Raises:
            MissingGeometryError: If a required geometry is unavailable.
            MissingDataError: If a required total energy is unavailable.
            MissingReferenceError: If a frozen reference is missing.
            StoichiometryError: If component or reference compositions are invalid.
            MismatchedGeometryError: If a frozen reference geometry does not match.
            EnergyCalculationError: If a required energy or the result is non-finite.
        """
        self._validate_components()
        frozen_refs = _SUPPORTED_FROZEN.resolve(
            self, named_clusters, stored=self._frozen_references
        )
        return calculate_interact_mixing_energy(
            alloy_energy=self.total_energy,
            frozen_energies=frozen_refs,
            atomic_fractions=self._mixing_atomic_fractions,
        )

    def vacancy_formation_energy(
        self,
        *,
        pristine: "SupportedSystem | None" = None,
        oxygen: ChemicalEntity | None = None,
        num_vacancies: int = 1,
    ) -> float:
        """Return oxygen-vacancy formation energy relative to a pristine supported system.

        Omitted references use those stored on this instance. If no O2 is
        stored here, the reference stored on the defective oxide is used.
        Both supported systems must balance with `num_vacancies / 2` O2.

        Args:
            pristine: Pristine supported system, or None to use the stored reference.
            oxygen: O2 reference, or None to use a stored reference.
            num_vacancies: Positive number of oxygen vacancies represented.

        Returns:
            float: Total vacancy formation energy in the energy units of the inputs.

        Raises:
            TypeError: If the support or references have an incompatible type.
            MissingReferenceError: If the pristine system or O2 reference is missing.
            MissingGeometryError: If a required geometry is unavailable.
            MissingDataError: If a required total energy is unavailable.
            StoichiometryError: If the vacancy count or compositions are invalid.
            EnergyCalculationError: If a required energy or the result is non-finite.
        """
        if not isinstance(self.surface, MetalOxide):
            raise TypeError("Vacancy formation requires a MetalOxide surface.")
        pristine = pristine if pristine is not None else self.pristine_reference
        if pristine is None:
            raise MissingReferenceError("A pristine supported system is required.")
        if not isinstance(pristine, SupportedSystem):
            raise TypeError("Pristine must be a SupportedSystem.")
        if not isinstance(pristine.surface, MetalOxide):
            raise TypeError("Pristine must have a MetalOxide surface.")
        if oxygen is None:
            oxygen = self.oxygen_reference
        if oxygen is None:
            oxygen = self.surface.oxygen_reference
        if oxygen is None:
            raise MissingReferenceError("An O2 reference is required.")
        _validate_vacancy_count(num_vacancies)
        _validate_oxygen_reference(oxygen)
        self._validate_components()
        pristine._validate_components()
        self._validate_vacancy_composition(pristine, oxygen, num_vacancies)
        references = MASS_BALANCE.resolve(
            pristine,
            {"defective": self, "oxygen": oxygen},
            coefficients={"defective": 1, "oxygen": num_vacancies / 2},
        )
        return calculate_vacancy_formation_energy(
            defective_energy=references["defective"],
            pristine_energy=pristine.total_energy,
            defective_site_energy=references["oxygen"] / 2,
            num_vacancies=num_vacancies,
        )

    def _validate_vacancy_composition(
        self, pristine: "SupportedSystem", oxygen: ChemicalEntity, num_vacancies: int
    ) -> None:
        """Validate cluster consistency and surface mass balance for vacancies.

        Args:
            pristine: Pristine supported system used as the vacancy reference.
            oxygen: O2 entity used to balance the removed oxygen.
            num_vacancies: Number of oxygen vacancies represented.

        Raises:
            MissingGeometryError: If a required composition cannot be read.
            StoichiometryError: If cluster compositions differ or the defective
                surface plus oxygen does not balance with the pristine surface.
        """
        if self.nanocluster.composition != pristine.nanocluster.composition:
            raise StoichiometryError("Pristine and defective nanoclusters must have the same composition.")
        check_mass_balance(
            pristine.surface,
            {"defective": self.surface, "oxygen": oxygen},
            coefficients={"defective": 1, "oxygen": num_vacancies / 2},
        )
