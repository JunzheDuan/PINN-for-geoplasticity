"""Post-processing for PINN and COMSOL elastoplastic results."""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import pandas as pd
import tensorflow as tf

from combnet_initializer import initialize_model, load_case_namespace
from compare_with_COMSOL import load_comsol_case, match_comsol_to_mesh
from function import accu, load_object
from plotting_style import (
    add_field_colorbar,
    configure_field_axis,
    create_field_figure,
    padded_contour_levels,
)


PLOT_SOURCE = "PINN" # "PINN"  "COMSOL"
COMSOL_CASE = None  # None uses the case key stored in data_for_post_process.
COMSOL_RESULTS_DIR = Path("COMSOL_results")
PLOT_TIMES = [30.0]
PLOT_FIELDS = ("u", "v", "kappa", "xi", "mises_stress")

FIELD_METADATA = {
    "u": (r"u_x", r"$[\mathrm{m}]$"),
    "v": (r"u_y", r"$[\mathrm{m}]$"),
    "xi": (r"\xi^p", ""),
    "kappa": (r"\kappa^p", ""),
    "mises_stress": (r"\sigma_M", r"$[\mathrm{Pa}]$"),
    "backstress_xx": (r"X_{xx}", r"$[\mathrm{Pa}]$"),
    "backstress_yy": (r"X_{yy}", r"$[\mathrm{Pa}]$"),
    "backstress_xy": (r"X_{xy}", r"$[\mathrm{Pa}]$"),
    "backstress_zz": (r"X_{zz}", r"$[\mathrm{Pa}]$"),
}


def load_tensor(path: Path, dtype, fallback):
    if not path.exists():
        return fallback
    return tf.io.parse_tensor(tf.io.read_file(str(path)), out_type=dtype)


def previous_case_time(time_value, case_times):
    rounded_times = [round(float(value), 2) for value in case_times]
    rounded_time = round(float(time_value), 2)
    if rounded_time not in rounded_times:
        raise ValueError(f"Plot time {rounded_time:g} is not present in time_list.")
    index = rounded_times.index(rounded_time)
    return 0.0 if index == 0 else rounded_times[index - 1]


def tensor_scalar(value):
    return float(tf.convert_to_tensor(value).numpy())


def stress_at_gauss_points(
    physics,
    u,
    v,
    xi,
    eps_p_new,
):
    def expand_gp(field):
        return field[:, :, None] + tf.zeros(
            [tf.shape(field)[0], tf.shape(field)[1], tf.shape(physics.xy_gp)[1]],
            dtype=field.dtype,
        )

    ux, uy = physics.onet.fe_node_gradients(u)
    vx, vy = physics.onet.fe_node_gradients(v)
    eps_gp = physics.build_eps_3d(
        expand_gp(ux),
        expand_gp(vy),
        0.5 * expand_gp(uy + vx),
    )
    _, mu_gp, la_gp = physics._get_mechanical_coefficients_at_gps(xi)
    state_shape = tf.shape(eps_gp)[:-2]
    identity = tf.broadcast_to(
        tf.eye(3, dtype=eps_gp.dtype),
        tf.concat([state_shape, [3, 3]], axis=0),
    )
    return physics._elastic_stress_from_strain_like(
        eps_gp - tf.cast(eps_p_new, eps_gp.dtype),
        mu_gp,
        la_gp,
        identity,
    )


def variational_top_reaction_force(
    sigma_gp,
    integration_weights,
    coordinates,
    scale_length,
    stress_scale,
):
    coordinates = np.asarray(coordinates, dtype=np.float64)
    height_dimensionless = float(
        np.max(coordinates[:, 1]) - np.min(coordinates[:, 1])
    )
    if height_dimensionless <= 0.0:
        raise ValueError("The model height must be positive.")

    sigma_yy = tf.convert_to_tensor(sigma_gp)[0, :, :, 1, 1]
    weights = tf.cast(integration_weights[0], sigma_yy.dtype)
    internal_virtual_work = tf.reduce_sum(sigma_yy * weights)
    force_scale = float(stress_scale) * float(scale_length)
    return -float(internal_virtual_work.numpy()) * force_scale / (
        height_dimensionless * 1000.0
    )


def element_to_nodal(element_values, connectivity, number_of_nodes):
    sums = np.zeros(number_of_nodes, dtype=np.float64)
    counts = np.zeros(number_of_nodes, dtype=np.float64)
    for element, nodes in enumerate(np.asarray(connectivity, dtype=np.int64)):
        sums[nodes] += element_values[element]
        counts[nodes] += 1.0
    return sums / np.maximum(counts, 1.0)


def mises_stress_to_nodal(sigma_gp, connectivity, number_of_nodes, stress_scale):
    sigma = tf.convert_to_tensor(sigma_gp)[0]
    identity = tf.eye(3, dtype=sigma.dtype)
    mean_stress = tf.linalg.trace(sigma)[..., None, None] / 3.0
    deviatoric_stress = sigma - mean_stress * identity
    mises_gp = tf.sqrt(
        tf.maximum(
            1.5 * tf.reduce_sum(tf.square(deviatoric_stress), axis=(-2, -1)),
            tf.cast(0.0, sigma.dtype),
        )
    )
    element_values = np.asarray(tf.reduce_mean(mises_gp, axis=1))
    return element_to_nodal(
        element_values * float(stress_scale),
        connectivity,
        number_of_nodes,
    )


def backstress_components_to_nodal(
    backstress_gp,
    connectivity,
    number_of_nodes,
    stress_scale,
):
    backstress = tf.convert_to_tensor(backstress_gp)[0]
    component_indices = {
        "backstress_xx": (0, 0),
        "backstress_yy": (1, 1),
        "backstress_xy": (0, 1),
        "backstress_zz": (2, 2),
    }
    fields = {}
    for field_name, (row, column) in component_indices.items():
        element_values = np.asarray(
            tf.reduce_mean(backstress[..., row, column], axis=1)
        )
        fields[field_name] = element_to_nodal(
            element_values * float(stress_scale),
            connectivity,
            number_of_nodes,
        )
    return fields


def plot_field(fig_num, triangulation, values, field_name, time_value, source):
    latex, unit_title = FIELD_METADATA[field_name]
    source_label = r"\mathrm{FEM}" if source == "COMSOL" else r"\mathrm{PINN}"
    figure, axis, colorbar_axis = create_field_figure(fig_num)
    contour = axis.tricontourf(
        triangulation,
        np.asarray(values).reshape(-1),
        levels=padded_contour_levels(values),
        cmap="jet",
    )
    configure_field_axis(axis, triangulation.x, triangulation.y)
    add_field_colorbar(figure, contour, colorbar_axis, unit_title)
    axis.set_title(
        rf"${source_label}\;|\;{{{latex}}}(\boldsymbol{{x}}) \quad "
        rf"\mathrm{{at}} \; \tau={time_value:g}\,\mathrm{{s}}$",
        fontsize=9,
        pad=8,
    )
    figure.show()


if __name__ == "__main__":
    source = str(PLOT_SOURCE).strip().upper()
    if source not in {"PINN", "COMSOL"}:
        raise ValueError("PLOT_SOURCE must be either 'PINN' or 'COMSOL'.")
    unsupported_fields = set(PLOT_FIELDS) - set(FIELD_METADATA)
    if unsupported_fields:
        raise ValueError(
            f"Unsupported PLOT_FIELDS: {', '.join(sorted(unsupported_fields))}."
        )

    dtype = accu()
    data = load_object("data_for_post_process")
    globals().update(data)
    globals().update(load_case_namespace(numerical_case))
    comsol_case = numerical_case if COMSOL_CASE is None else COMSOL_CASE

    coordinates_physical = np.asarray(xy) * float(scale_L)
    triangulation = mtri.Triangulation(
        coordinates_physical[:, 0],
        coordinates_physical[:, 1],
        np.asarray(tris, dtype=np.int64),
    )
    energy_rows = []
    skipped_times = []
    plotted_field_count = 0
    figure_number = 2

    if source == "PINN":
        context = initialize_model(globals(), training=False, time=0.0)
        globals().update(context)
        zero_nodal = np.zeros(np.asarray(xy).shape[0], dtype=np.float64)
        zero_gp = tf.zeros([1, ne, n_gp], dtype=dtype)
        zero_tensor_gp = tf.zeros([1, ne, n_gp, 3, 3], dtype=dtype)

    for time_value in [round(value, 2) for value in PLOT_TIMES]:
        if source == "COMSOL":
            try:
                comsol_result = load_comsol_case(
                    comsol_case,
                    time_value,
                    COMSOL_RESULTS_DIR,
                    case_times=PLOT_TIMES,
                )
            except FileNotFoundError:
                skipped_times.append(time_value)
                continue
            fields = match_comsol_to_mesh(comsol_result, coordinates_physical)
            missing_fields = set(PLOT_FIELDS) - set(fields)
            if missing_fields:
                raise ValueError(
                    "COMSOL result is missing requested fields: "
                    f"{', '.join(sorted(missing_fields))}."
                )
            for field_name in PLOT_FIELDS:
                plot_field(
                    figure_number,
                    triangulation,
                    fields[field_name],
                    field_name,
                    time_value,
                    source,
                )
                figure_number += 1
                plotted_field_count += 1
            continue

        checkpoint = Path("record") / f"ckpt_{time_value:.2f}.weights.h5"
        if not checkpoint.exists():
            skipped_times.append(time_value)
            continue
        physics.load_weights(str(checkpoint))
        model.t = time_value
        u, v, xi = model(
            coordinate_input_data,
            var_bc_new=var_bc,
        )
        fields = {
            "u": np.asarray(u[0]) * scale_L * scale_ep,
            "v": np.asarray(v[0]) * scale_L * scale_ep,
            "xi": np.asarray(xi[0]) * scale_ep,
            "kappa": zero_nodal,
            "mises_stress": zero_nodal,
            "backstress_xx": zero_nodal,
            "backstress_yy": zero_nodal,
            "backstress_xy": zero_nodal,
            "backstress_zz": zero_nodal,
        }

        kappa_gp = load_tensor(
            Path("record") / f"kappa_prev_{time_value:.2f}.tfr", dtype, zero_gp
        )
        if tf.size(kappa_gp) > 0:
            element_values = np.asarray(tf.reduce_mean(kappa_gp[0], axis=-1))
            fields["kappa"] = element_to_nodal(
                element_values * float(scale_ep),
                tris,
                zero_nodal.size,
            )

        previous_time = previous_case_time(time_value, time_list)
        if previous_time == 0.0:
            kappa_prev = zero_gp
            eps_p_prev = zero_tensor_gp
            backstress_prev = zero_tensor_gp
        else:
            kappa_prev = load_tensor(
                Path("record") / f"kappa_prev_{previous_time:.2f}.tfr",
                dtype,
                zero_gp,
            )
            eps_p_prev = load_tensor(
                Path("record") / f"eps_p_prev_{previous_time:.2f}.tfr",
                dtype,
                zero_tensor_gp,
            )
            backstress_prev = load_tensor(
                Path("record") / f"backstress_prev_{previous_time:.2f}.tfr",
                dtype,
                zero_tensor_gp,
            )

        energy_output = physics(
            coordinate_input_data,
            var_bc_new=var_bc,
            eps_p_prev=eps_p_prev,
            kappa_prev=kappa_prev,
            backstress_prev=backstress_prev,
        )
        eps_p_current = load_tensor(
            Path("record") / f"eps_p_prev_{time_value:.2f}.tfr",
            dtype,
            energy_output["eps_p_new"],
        )
        backstress_current = load_tensor(
            Path("record") / f"backstress_prev_{time_value:.2f}.tfr",
            dtype,
            energy_output["backstress_new"],
        )
        sigma_gp = stress_at_gauss_points(
            physics,
            u,
            v,
            xi,
            eps_p_current,
        )
        fields["mises_stress"] = mises_stress_to_nodal(
            sigma_gp,
            tris,
            zero_nodal.size,
            scale_stress,
        )
        fields.update(
            backstress_components_to_nodal(
                backstress_current,
                tris,
                zero_nodal.size,
                scale_stress,
            )
        )
        energy_scale = tf.cast(scale_energy, dtype)
        energy_rows.append(
            {
                "Time": float(time_value),
                "Strain_Energy": tensor_scalar(
                    energy_output["E_elastic"] * energy_scale
                ),
                "Nonlocal_Energy": tensor_scalar(
                    energy_output["E_xi"] * energy_scale
                ),
                "External_Work": tensor_scalar(
                    energy_output["W_trac"] * energy_scale
                ),
                "Top_Reaction_Force_[kN]": variational_top_reaction_force(
                    sigma_gp,
                    physics.w_ref,
                    xy,
                    scale_L,
                    scale_stress,
                ),
                "Global_Max_Kappa": tensor_scalar(
                    tf.reduce_max(kappa_gp)
                ) * float(scale_ep),
                "Global_Max_Xi": tensor_scalar(
                    tf.reduce_max(xi)
                ) * float(scale_ep),
            }
        )

        for field_name in PLOT_FIELDS:
            plot_field(
                figure_number,
                triangulation,
                fields[field_name],
                field_name,
                time_value,
                source,
            )
            figure_number += 1
            plotted_field_count += 1

    if source == "PINN":
        energy_table = pd.DataFrame(
            energy_rows,
            columns=[
                "Time",
                "Strain_Energy",
                "Nonlocal_Energy",
                "External_Work",
                "Top_Reaction_Force_[kN]",
                "Global_Max_Kappa",
                "Global_Max_Xi",
            ],
        )
        output_path = Path("Energy_hist.xlsx")
        energy_table.to_excel(output_path, index=False)
        print("\n[Post-processing energy summary]")
        if energy_table.empty:
            print("  No matching checkpoints were found.")
        else:
            print(
                energy_table.to_string(
                    index=False,
                    formatters={
                        "Time": lambda value: f"{value:g}",
                        "Strain_Energy": lambda value: f"{value:.8e}",
                        "Nonlocal_Energy": lambda value: f"{value:.8e}",
                        "External_Work": lambda value: f"{value:.8e}",
                        "Top_Reaction_Force_[kN]": lambda value: f"{value:.8e}",
                        "Global_Max_Kappa": lambda value: f"{value:.8e}",
                        "Global_Max_Xi": lambda value: f"{value:.8e}",
                    },
                )
            )
        print(f"  Saved: {output_path.resolve()}")
    else:
        print(f"\n[COMSOL fields: {comsol_case}]")
        print(f"  Plotted {plotted_field_count} field panel(s).")
    if skipped_times:
        skipped_text = ", ".join(f"{value:g}" for value in skipped_times)
        missing_kind = "checkpoints" if source == "PINN" else "COMSOL results"
        print(f"  Skipped missing {missing_kind}: {skipped_text}")

    plt.show()
