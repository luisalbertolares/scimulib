from collections.abc import Mapping, Sequence
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


DEFAULT_ELEMENT_COLORS = {
    # Period 1
    "H": "#E8EEF2", "He": "#D6F5F5",
    # Period 2
    "Li": "#D7BCE8", "Be": "#C5E3A5", "B": "#E6CEAC", "C": "#9AA8B2",
    "N": "#8CC9F0", "O": "#D46359", "F": "#B8E994", "Ne": "#F9C6D0",
    # Period 3
    "Na": "#CBAEE0", "Mg": "#B7DC94", "Al": "#CFD8DC", "Si": "#D7CCC8", 
    "P": "#F8C291", "S": "#FFF08A", "Cl": "#A3E4A1", "Ar": "#C7E9F5",
    # Period 4
    "K": "#C09FD8", "Ca": "#A8D483", "Sc": "#D8E2DC", "Ti": "#C0C6CE",
    "V": "#B8C5D6", "Cr": "#A7C7E7", "Mn": "#D4A5C9", "Fe": "#E59F7E",
    "Co": "#FF7979", "Ni": "#99E17A", "Cu": "#F2AA84", "Zn": "#A8C6DF",
    "Ga": "#B0C4DE", "Ge": "#C5C8B8", "As": "#B9C9A8", "Se": "#F6B98E",
    "Br": "#E5988B", "Kr": "#BEE3F0",
    # Period 5
    "Rb": "#B591D0", "Sr": "#99CC73", "Y": "#CBE0DC", "Zr": "#88DCE0",
    "Nb": "#8ECAE6", "Mo": "#89B6D9", "Tc": "#C49BC6", "Ru": "#76C7C0",
    "Rh": "#09B5B1", "Pd": "#747474", "Ag": "#B3A2C7", "Cd": "#E8C39E",
    "In": "#B8B8D1", "Sn": "#A9B4C2", "Sb": "#B2C2B8", "Te": "#C8B89E",
    "I": "#C39BD3", "Xe": "#B4DCEA",
    # Period 6
    "Cs": "#AA83C8", "Ba": "#8BC364", "La": "#F7D1BA", "Ce": "#FCE19C",
    "Pr": "#F5C6AA", "Nd": "#F2BC9D", "Pm": "#EEB291", "Sm": "#EAA886",
    "Eu": "#E69F7C", "Gd": "#E8A7B8", "Tb": "#E39CAF", "Dy": "#DD92A6",
    "Ho": "#D7889D", "Er": "#D17F95", "Tm": "#CA778D", "Yb": "#C36F85",
    "Lu": "#BC687E", "Hf": "#9AD0E5", "Ta": "#90B8D8", "W": "#8FA8CC",
    "Re": "#9BB1D4", "Os": "#7D9EC8", "Ir": "#4E95D9", "Pt": "#E0F2F1",
    "Au": "#FFD966", "Hg": "#C5CBD3", "Tl": "#B5B2C8", "Pb": "#9FA8B8",
    "Bi": "#C4A7CB", "Po": "#BFA896", "At": "#B594B6", "Rn": "#AAD5E4",
    # Period 7
    "Fr": "#9F76C0", "Ra": "#7EB956", "Ac": "#C6C4EB", "Th": "#BCB9E6",
    "Pa": "#B2AFE0", "U": "#A8A5DA", "Np": "#9E9BD4", "Pu": "#9591CE",
    "Am": "#9E8EC9", "Cm": "#A88BC4", "Bk": "#B288BF", "Cf": "#BC85BA",
    "Es": "#C583B4", "Fm": "#CE81AE", "Md": "#D680A8", "No": "#DE80A2",
    "Lr": "#E5819C", "Rf": "#A8C4E0", "Db": "#98AED0", "Sg": "#959EC2",
    "Bh": "#A6A6CC", "Hs": "#8E9CC0", "Mt": "#8896B8", "Ds": "#9CA3AF",
    "Rg": "#D6B88D", "Cn": "#B8BEC6", "Nh": "#AEB3BE", "Fl": "#9BA2B0",
    "Mc": "#B89EC0", "Lv": "#AD96B5", "Ts": "#A88FA8", "Og": "#A0CEDE",
}

DEFAULT_TYPE_COLORS = (
    "#C2C2C2",
    "#F8D258",
    "#B4A5C7",
    "#00B8B0",
    "#F97272",
    "#5496D8",
    "#9AE075",
    "#F0A882",
    "#7D7D7D",
    "#E1F0EE",
)


def _darken_color(color, factor=0.72):
    """
    Return a slightly darker shade of a Matplotlib color for bar outlines.

    Args:
        color (str or tuple): Any valid Matplotlib color specification.
        factor (float, optional): Multiplicative scaling factor applied to
            the RGB channels. Defaults to `0.72`.

    Returns:
        tuple[float, float, float]: Scaled `(r, g, b)` color tuple.
    """
    r, g, b = mcolors.to_rgb(color)
    return (r * factor, g * factor, b * factor)


def _resolve_element_colors(species_list, user_colors=None):
    """
    Merge user-defined element colors with `DEFAULT_ELEMENT_COLORS`.

    Args:
        species_list (Sequence[str]): Ordered sequence of unique element
            symbols to assign colors to.
        user_colors (Mapping[str, str], optional): Custom mapping from element
            symbols to Matplotlib colors. Missing entries fall back to
            `DEFAULT_ELEMENT_COLORS`, and any remaining unknown elements use a
            pastel colormap. Defaults to `None`.

    Returns:
        dict[str, str]: Mapping from each species symbol in `species_list` to
        its resolved Matplotlib color.
    """
    palette = dict(DEFAULT_ELEMENT_COLORS)
    if user_colors:
        palette.update(user_colors)

    fallback_cmap = plt.get_cmap("Pastel1")
    resolved = {}
    for idx, sp in enumerate(species_list):
        if sp in palette:
            resolved[sp] = palette[sp]
        else:
            resolved[sp] = mcolors.to_hex(fallback_cmap(idx % fallback_cmap.N))
    return resolved


def _resolve_type_colors(type_names, user_colors=None):
    """
    Resolve colors for each type label from a mapping, sequence, or defaults.

    Args:
        type_names (Sequence[str]): Ordered sequence of type group names.
        user_colors (Mapping[str, str] or Sequence[str], optional): Custom
            colors specified either as a `{type_name: color}` mapping or as an
            ordered sequence of colors. Missing entries fall back to
            `DEFAULT_TYPE_COLORS`. Defaults to `None`.

    Returns:
        dict[str, str]: Mapping from each type name in `type_names` to its
        resolved Matplotlib color.
    """
    resolved = {}
    if isinstance(user_colors, Mapping):
        default_idx = 0
        for name in type_names:
            if name in user_colors:
                resolved[name] = user_colors[name]
            else:
                resolved[name] = DEFAULT_TYPE_COLORS[
                    default_idx % len(DEFAULT_TYPE_COLORS)
                ]
                default_idx += 1
    elif isinstance(user_colors, Sequence) and not isinstance(
        user_colors, (str, bytes)
    ):
        for idx, name in enumerate(type_names):
            if idx < len(user_colors):
                resolved[name] = user_colors[idx]
            else:
                resolved[name] = DEFAULT_TYPE_COLORS[idx % len(DEFAULT_TYPE_COLORS)]
    else:
        for idx, name in enumerate(type_names):
            resolved[name] = DEFAULT_TYPE_COLORS[idx % len(DEFAULT_TYPE_COLORS)]
    return resolved


def _validate_scalar_summed_property(summed_property, property_name):
    """
    Validate that `summed_property` contains finite scalar sums.

    Args:
        summed_property (Mapping): Flat `{species_symbol: scalar_sum}` or
            nested `{type_name: {species_symbol: scalar_sum}}` mapping produced
            by `sum_site_property_by_species`.
        property_name (str): Name of the property being plotted, used in
            error messages.

    Returns:
        bool: `True` if `summed_property` is grouped by type (`dict` of
        `dict`), or `False` if it is a flat mapping by species.

    Raises:
        ValueError: If `summed_property` is not a non-empty mapping, mixes
            grouped and ungrouped entries, contains empty group mappings, or
            holds non-scalar or non-finite values.
    """
    if not isinstance(summed_property, Mapping) or not summed_property:
        raise ValueError(
            f"No values available to plot for '{property_name}'."
        )

    is_mapping_flags = [
        isinstance(val, Mapping) for val in summed_property.values()
    ]
    if any(is_mapping_flags) and not all(is_mapping_flags):
        raise ValueError(
            f"Inconsistent structure in summed property for '{property_name}': "
            f"cannot mix grouped and ungrouped entries."
        )

    is_grouped = all(is_mapping_flags)
    inner_dicts = (
        list(summed_property.values()) if is_grouped else [summed_property]
    )

    for sp_dict in inner_dicts:
        if not sp_dict:
            raise ValueError(
                f"Empty species mapping found in summed property for '{property_name}'."
            )
        for sp, val in sp_dict.items():
            val_arr = np.asarray(val, dtype=float)
            if val_arr.ndim != 0:
                raise ValueError(
                    f"plot_site_property only supports scalar summed properties, "
                    f"got {val_arr.ndim}D values for species '{sp}' in '{property_name}'."
                )
            if not np.isfinite(val_arr):
                raise ValueError(
                    f"The summed property '{property_name}' contains non-finite values."
                )

    return is_grouped


def plot_scalar_site_property(
    summed_property,
    property_name="site property",
    sum_by_type=False,
    element_colors=None,
    type_colors=None,
    decimals=2,
    ylabel=None,
    title=None,
    figsize=(4.8, 4.5),
    ax=None,
):
    """
    Plot a pre-summed scalar atomic site property as a signed bar chart.

    Accepts the dictionary output produced by `sum_site_property_by_species`
    for 1D scalar site properties (one value per atom). When `summed_property`
    is grouped by type (`{type_name: {species_symbol: scalar_sum}}`), the plot
    layout depends on `sum_by_type`:
    - If `sum_by_type` is `True`, all species within each type group are
      summed into a single bar per group, colored using `type_colors` (or
      `DEFAULT_TYPE_COLORS` for any unspecified group) and shown in the
      legend.
    - If `sum_by_type` is `False`, groups are labeled along the bottom
      x-axis and individual species bars are plotted side-by-side within each
      group, colored using `element_colors` merged with
      `DEFAULT_ELEMENT_COLORS`.

    When `summed_property` is a flat dictionary (`{species_symbol: scalar_sum}`),
    a single contiguous cluster of bars grouped by element is plotted.

    Args:
        summed_property (Mapping): Output dictionary from
            `sum_site_property_by_species` mapping either species symbols to
            scalar sums or type labels to per-species scalar sum dictionaries.
        property_name (str, optional): Name of the property being plotted,
            used in error messages. Defaults to `"site property"`.
        sum_by_type (bool, optional): Whether to sum all species within each
            type group when `summed_property` is grouped by type. Defaults to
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
        ax (matplotlib.axes.Axes, optional): Existing axes to draw on. If
            `None`, a new figure and axes are created. Defaults to `None`.

    Returns:
        tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: The figure and
        axes containing the bar chart.

    Raises:
        ValueError: If `summed_property` is empty, malformed, or contains
            non-scalar or non-finite values.
    """
    is_grouped = _validate_scalar_summed_property(
        summed_property, property_name
    )

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    bar_positions = []
    bar_heights = []
    bar_colors = []
    legend_handles = []
    xticks = []
    xticklabels = []

    if not is_grouped:
        species_names = list(summed_property.keys())
        colors_map = _resolve_element_colors(species_names, element_colors)
        bar_width = 1.0

        for idx, sp in enumerate(species_names):
            bar_positions.append(idx * bar_width)
            bar_heights.append(float(summed_property[sp]))
            bar_colors.append(colors_map[sp])

        legend_handles = [
            Patch(
                facecolor=colors_map[sp],
                edgecolor=_darken_color(colors_map[sp]),
                linewidth=1.2,
                label=sp,
            )
            for sp in species_names
        ]

    elif sum_by_type:
        type_names = list(summed_property.keys())
        colors_map = _resolve_type_colors(type_names, type_colors)
        bar_width = 1.0

        for idx, t_name in enumerate(type_names):
            total_val = float(sum(summed_property[t_name].values()))
            bar_positions.append(idx * bar_width)
            bar_heights.append(total_val)
            bar_colors.append(colors_map[t_name])

        legend_handles = [
            Patch(
                facecolor=colors_map[t_name],
                edgecolor=_darken_color(colors_map[t_name]),
                linewidth=1.2,
                label=t_name,
            )
            for t_name in type_names
        ]

    else:
        type_names = list(summed_property.keys())
        all_species = list(
            dict.fromkeys(
                sp
                for sp_dict in summed_property.values()
                for sp in sp_dict.keys()
            )
        )
        colors_map = _resolve_element_colors(all_species, element_colors)

        bar_width = 0.85
        group_gap = 0.75
        cursor = 0.0

        for t_name in type_names:
            sp_dict = summed_property[t_name]
            n_bars = len(sp_dict)
            for j, (sp, val) in enumerate(sp_dict.items()):
                bar_positions.append(cursor + (j + 0.5) * bar_width)
                bar_heights.append(float(val))
                bar_colors.append(colors_map[sp])

            xticks.append(cursor + 0.5 * n_bars * bar_width)
            xticklabels.append(t_name)
            cursor += n_bars * bar_width + group_gap

        legend_handles = [
            Patch(
                facecolor=colors_map[sp],
                edgecolor=_darken_color(colors_map[sp]),
                linewidth=1.2,
                label=sp,
            )
            for sp in all_species
        ]

    edge_colors = [_darken_color(c) for c in bar_colors]
    bars = ax.bar(
        bar_positions,
        bar_heights,
        width=bar_width,
        color=bar_colors,
        edgecolor=edge_colors,
        linewidth=1.5,
        zorder=3,
    )

    ax.axhline(0.0, color="black", linewidth=1.2, zorder=4)

    for bar, val in zip(bars, bar_heights):
        is_positive = val >= 0.0
        ax.annotate(
            f"{val:.{decimals}f}",
            xy=(bar.get_x() + bar.get_width() / 2.0, val),
            xytext=(0, 5 if is_positive else -5),
            textcoords="offset points",
            ha="center",
            va="bottom" if is_positive else "top",
            fontsize=11,
            color="black",
            zorder=5,
        )

    min_val = min(0.0, min(bar_heights))
    max_val = max(0.0, max(bar_heights))
    y_span = (max_val - min_val) or 1.0
    pad_bottom = 0.18 * y_span if min_val < 0.0 else 0.05 * y_span
    pad_top = 0.18 * y_span if max_val > 0.0 else 0.05 * y_span
    ax.set_ylim(min_val - pad_bottom, max_val + pad_top)

    if xticks:
        ax.set_xticks(xticks)
        ax.set_xticklabels(xticklabels, fontsize=11)
        ax.tick_params(axis="x", length=0, pad=6)
    else:
        ax.set_xticks([])
        half_w = 0.5 * bar_width
        ax.set_xlim(
            min(bar_positions) - half_w - 0.35,
            max(bar_positions) + half_w + 0.35,
        )

    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=11)
    if title is not None:
        ax.set_title(title, fontsize=12)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.2)

    ax.legend(
        handles=legend_handles,
        loc="center left",
        bbox_to_anchor=(1.03, 0.5),
        frameon=False,
        fontsize=11,
        handlelength=1.8,
        handleheight=1.1,
    )

    fig.tight_layout()
    return fig, ax