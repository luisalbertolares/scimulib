import json
import re

import numpy as np
import pytest
from pymatgen.core import Lattice, Molecule, Structure

from scimulib.exceptions import MissingSitePropertyError
from scimulib.scimulib import ChemicalEntity
from scimulib.visualization_utils import build_py3dmol_view

pytest.importorskip("py3Dmol")


def _overlay_axes(view):
    match = re.search(r"const axes = (.*);", view._make_html())
    assert match is not None
    return json.loads(match.group(1))


def test_cartesian_overlay_is_independent_of_molecule_coordinates():
    molecule = Molecule(["C", "O"], [[10, 20, 30], [11, 20, 30]])
    view = build_py3dmol_view(molecule, axes_length=4, hover_labels=False)
    axes = _overlay_axes(view)

    assert [axis["label"] for axis in axes] == ["x", "y", "z"]
    np.testing.assert_allclose([axis["vector"] for axis in axes], np.eye(3) * 4)
    html = view._make_html()
    assert "setViewChangeCallback(updateAxes)" in html
    assert ").conjugate();" in html
    assert "right:0;bottom:0;pointer-events:none" in html
    assert ".addArrow(" not in html


def test_unit_cell_hides_internal_lattice_arrows_and_labels():
    structure = Structure(Lattice.cubic(4), ["C"], [[0, 0, 0]])
    html = build_py3dmol_view(structure, hover_labels=False)._make_html()

    assert '"astyle": {"hidden": true}' in html
    assert '"bstyle": {"hidden": true}' in html
    assert '"cstyle": {"hidden": true}' in html
    assert '"alabel": ""' in html
    assert '"blabel": ""' in html
    assert '"clabel": ""' in html
    assert '"stick"' in html


def test_default_overlay_is_external_cell_axes_for_structure():
    lattice = Lattice.from_parameters(3, 4, 5, 70, 80, 90)
    structure = Structure(lattice, ["C"], [[0, 0, 0]])
    view = build_py3dmol_view(structure, hover_labels=False)
    axes = _overlay_axes(view)

    assert [axis["label"] for axis in axes] == ["a", "b", "c"]
    assert ".addArrow(" not in view._make_html()


def test_cell_overlay_uses_normalized_lattice_directions_with_colorbar():
    lattice = Lattice([[2, 0, 0], [1, 2, 0], [0, 1, 3]])
    structure = Structure(lattice, ["C"], [[0, 0, 0]])
    view = build_py3dmol_view(
        structure, axes="cell", axes_length=3, property_values=[1]
    )
    axes = _overlay_axes(view.view)

    assert [axis["label"] for axis in axes] == ["a", "b", "c"]
    alpha, beta, gamma = np.deg2rad(lattice.angles)
    expected_c_x = np.cos(beta)
    expected_c_y = (np.cos(alpha) - expected_c_x * np.cos(gamma)) / np.sin(gamma)
    expected = np.array(
        [
            [1.0, 0.0, 0.0],
            [np.cos(gamma), np.sin(gamma), 0.0],
            [
                expected_c_x,
                expected_c_y,
                np.sqrt(1 - expected_c_x**2 - expected_c_y**2),
            ],
        ]
    ) * 3
    expected[np.isclose(expected, 0.0, atol=1e-12)] = 0.0
    np.testing.assert_allclose([axis["vector"] for axis in axes], expected)
    assert "setViewChangeCallback(updateAxes)" in view._repr_html_()


def test_axes_can_be_disabled_and_cell_requires_structure():
    molecule = Molecule(["C"], [[0, 0, 0]])
    view = build_py3dmol_view(molecule, axes=None, hover_labels=False)
    assert "Coordinate axes" not in view._make_html()
    hidden_view = build_py3dmol_view(
        molecule, axes=False, hover_labels=False
    )
    assert "Coordinate axes" not in hidden_view._make_html()
    with pytest.raises(ValueError, match="only be drawn for periodic Structure"):
        build_py3dmol_view(molecule, axes="cell")


def test_true_axes_uses_automatic_convention():
    structure = Structure(Lattice.cubic(4), ["C"], [[0, 0, 0]])
    structure_view = build_py3dmol_view(structure, axes=True, hover_labels=False)
    molecule_view = build_py3dmol_view(
        Molecule(["C"], [[0, 0, 0]]),
        axes=True,
        axes_length=2.5,
        hover_labels=False,
    )
    structure_axes = _overlay_axes(structure_view)
    molecule_axes = _overlay_axes(molecule_view)

    assert [axis["label"] for axis in structure_axes] == ["a", "b", "c"]
    assert [axis["label"] for axis in molecule_axes] == ["x", "y", "z"]
    np.testing.assert_allclose(
        [axis["vector"] for axis in molecule_axes], np.eye(3) * 2.5
    )


@pytest.fixture
def entity():
    structure = Structure(
        Lattice.cubic(4), ["C", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    structure.add_site_property("charge", [-0.5, 0.5])
    return ChemicalEntity("test", total_energy=0, net_magnetic_moment=0, geometry=structure)


def test_visualize_shows_geometry_and_accepts_custom_element_colors(entity):
    view = entity.visualize(element_colors={"C": "#123456"}, axes=None)
    html = view._make_html()
    assert "#123456" in html
    assert "linear-gradient" not in html
    with pytest.raises(TypeError, match="atom_property"):
        entity.visualize(atom_property="charge")


def test_visualize_site_property_maps_values_and_repeated_sites(entity):
    view = entity.visualize_site_property(
        property="charge", repeat=(2, 1, 1), value_format="+.1f"
    )
    html = view._repr_html_()
    assert "charge" in html
    expected_values = json.dumps(["-0.5", "-0.5", "+0.5", "+0.5"])
    assert json.dumps(expected_values)[1:-1] in html
    assert "linear-gradient" in html


def test_visualize_site_property_accepts_values_and_checks_invalid_inputs(entity):
    view = entity.visualize_site_property(
        property=np.array([1.0, 2.0]), property_name="Energy", cmap="plasma"
    )
    assert "Energy" in view._repr_html_()
    with pytest.raises(MissingSitePropertyError, match="missing"):
        entity.visualize_site_property(property="missing")
    with pytest.raises(ValueError, match="1D array of length 2"):
        entity.visualize_site_property(property=[1.0])
    with pytest.raises(ValueError, match="required"):
        entity.visualize_site_property(property=None)


@pytest.mark.parametrize(
    ("method_name", "property_name"),
    [
        ("visualize_bader_net_charge", "bader_net_charge"),
        ("visualize_bader_magnetic_moment", "bader_magmoms"),
    ],
)
def test_visualize_bader_helpers_match_site_property_api(
    entity, method_name, property_name
):
    entity._require_geometry.add_site_property(property_name, [-0.25, 0.75])

    view = getattr(entity, method_name)(
        repeat=(2, 1, 1),
        style="spacefill",
        axes=None,
    )

    assert "linear-gradient" in view._repr_html_()


@pytest.mark.parametrize(
    ("method_name", "property_name"),
    [
        ("plot_bader_net_charges", "bader_net_charge"),
        ("plot_bader_magnetic_moments", "bader_magmom"),
    ],
)
def test_plot_bader_helpers_accept_common_plot_options(
    entity, monkeypatch, method_name, property_name
):
    entity._require_geometry.add_site_property(property_name, [-0.25, 0.25])
    captured = {}

    def fake_plot_site_property(**kwargs):
        captured.update(kwargs)
        return "figure", "axes"

    monkeypatch.setattr(entity, "plot_site_property", fake_plot_site_property)
    result = getattr(entity, method_name)(
        by_type=False,
        sum_by_type=True,
        element_colors={"C": "black"},
        type_colors=["blue"],
        decimals=4,
        ylabel="Custom label",
        title="Custom title",
        figsize=(8, 6),
        ax="existing-axes",
        show=False,
    )

    assert result == ("figure", "axes")
    assert captured == {
        "property_name": property_name,
        "by_type": False,
        "sum_by_type": True,
        "element_colors": {"C": "black"},
        "type_colors": ["blue"],
        "decimals": 4,
        "ylabel": "Custom label",
        "title": "Custom title",
        "figsize": (8, 6),
        "ax": "existing-axes",
        "show": False,
    }
