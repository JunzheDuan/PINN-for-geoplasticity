import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


FIELD_FIGURE_SIZE = (2.8, 3.2)
FIELD_AXES_POSITION = (0.22, 0.095, 0.478, 0.837)
FIELD_COLORBAR_POSITION = (0.78, 0.205, 0.035, 0.615)


def padded_contour_levels(values, number_of_levels=60):
    values = np.asarray(values, dtype=np.float64)
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        raise ValueError("Contour values do not contain any finite entries.")
    value_min = float(np.min(finite_values))
    value_max = float(np.max(finite_values))
    span = value_max - value_min
    scale = max(abs(value_min), abs(value_max), 1.0)
    padding = max(span * 1.0e-9, np.spacing(scale) * 16.0)
    return np.linspace(
        value_min - padding,
        value_max + padding,
        int(number_of_levels),
    )


def create_field_figure(figure_number):
    figure = plt.figure(
        figure_number,
        figsize=FIELD_FIGURE_SIZE,
        dpi=600,
        constrained_layout=False,
    )
    figure.clear()
    axis = figure.add_axes(FIELD_AXES_POSITION)
    colorbar_axis = figure.add_axes(FIELD_COLORBAR_POSITION)
    return figure, axis, colorbar_axis


def configure_field_axis(axis, x_coordinates, y_coordinates):
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlim(float(np.min(x_coordinates)), float(np.max(x_coordinates)))
    axis.set_ylim(float(np.min(y_coordinates)), float(np.max(y_coordinates)))
    axis.margins(0.0)
    axis.set_xlabel(r"$x\;[\mathrm{m}]$", fontsize=9, labelpad=1)
    axis.set_ylabel(r"$y\;[\mathrm{m}]$", fontsize=9, labelpad=1)
    axis.tick_params(axis="both", labelsize=7, pad=1)


def add_field_colorbar(figure, contour, colorbar_axis, unit_title):
    colorbar = figure.colorbar(contour, cax=colorbar_axis)
    colorbar.ax.tick_params(labelsize=7, pad=1)
    colorbar.formatter = mticker.ScalarFormatter(useMathText=True)
    colorbar.formatter.set_powerlimits((0, 0))
    colorbar.locator = mticker.MaxNLocator(nbins=7)
    colorbar.update_ticks()

    offset_text = colorbar.ax.yaxis.get_offset_text()
    offset_text.set_x(1.0)
    offset_text.set_y(1.01)
    offset_text.set_fontsize(7)
    if unit_title:
        legend_unit = colorbar.ax.set_title(unit_title, fontsize=8, pad=2)
        legend_unit.set_position((0.5, 1.01))
    return colorbar
