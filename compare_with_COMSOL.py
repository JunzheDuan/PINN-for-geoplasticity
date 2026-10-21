"""COMSOL result loading and PINN/COMSOL field comparison utilities."""

from pathlib import Path
import re

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

from plotting_style import (
    add_field_colorbar,
    configure_field_axis,
    create_field_figure,
    padded_contour_levels,
)

COMSOL_RESULTS_DIR = Path("COMSOL_results")
COMSOL_CASE = "case1"
COMPARE_TIMES = [30.0]
COMPARE_FIELDS = ("u", "v", "kappa", "xi", "mises_stress")

FIELD_METADATA = {
    "u": (r"u_x", r"$[\mathrm{m}]$"),
    "v": (r"u_y", r"$[\mathrm{m}]$"),
    "kappa": (r"\kappa^p", ""),
    "xi": (r"\xi^p", ""),
    "mises_stress": (r"\sigma_M", r"$[\mathrm{Pa}]$"),
    "backstress_xx": (r"X_{xx}", r"$[\mathrm{Pa}]$"),
    "backstress_yy": (r"X_{yy}", r"$[\mathrm{Pa}]$"),
    "backstress_xy": (r"X_{xy}", r"$[\mathrm{Pa}]$"),
    "backstress_zz": (r"X_{zz}", r"$[\mathrm{Pa}]$"),
}

LEGACY_FIELD_ORDER = ("u", "v", "kappa", "xi", "mises_stress")

_RESULT_NAME = re.compile(
    r"^(?P<case>.+)_(?P<time>[+-]?(?:\d+(?:\.\d*)?|\.\d+))s\.txt$",
    re.IGNORECASE,
)
_COLUMN_SPEC = re.compile(
    r"(?P<expression>[A-Za-z_][A-Za-z0-9_.]*(?:\s+\([^)]*\))?)\s+"
    r"@\s*(?P<parameter>[A-Za-z_][A-Za-z0-9_]*)=(?P<value>[^\s]+)"
)
_PARAMETER_SPEC = re.compile(
    r"@\s*(?P<parameter>[A-Za-z_][A-Za-z0-9_]*)=(?P<value>[^\s]+)"
)
_DESCRIPTION_FIELD_ALIASES = {
    "u": "u",
    "v": "v",
    "kappa": "kappa",
    "xi": "xi",
    "sigma": "mises_stress",
    "mises": "mises_stress",
    "mises_stress": "mises_stress",
    "xxx": "backstress_xx",
    "xyy": "backstress_yy",
    "xxy": "backstress_xy",
    "xzz": "backstress_zz",
    "alpha_xx": "backstress_xx",
    "alpha_yy": "backstress_yy",
    "alpha_xy": "backstress_xy",
    "alpha_zz": "backstress_zz",
    "backstress_xx": "backstress_xx",
    "backstress_yy": "backstress_yy",
    "backstress_xy": "backstress_xy",
    "backstress_zz": "backstress_zz",
}


def parse_result_name(path):
    """Return ``(case_name, time)`` from ``case_name_time_s.txt``."""
    path = Path(path)
    match = _RESULT_NAME.match(path.name)
    if match is None:
        raise ValueError(
            f"Invalid COMSOL result name '{path.name}'. Expected '<case>_<time>s.txt'."
        )
    return match.group("case"), float(match.group("time"))


def available_comsol_results(results_dir=COMSOL_RESULTS_DIR):
    """Return COMSOL files as ``(case_name, optional_time, path)`` tuples."""
    results = []
    for path in Path(results_dir).glob("*.txt"):
        try:
            case_name, time_value = parse_result_name(path)
        except ValueError:
            case_name, time_value = path.stem, None
        results.append((case_name, time_value, path))
    return sorted(
        results,
        key=lambda item: (
            item[0].casefold(),
            float("-inf") if item[1] is None else item[1],
        ),
    )


def find_comsol_result(case_name, time_value, results_dir=COMSOL_RESULTS_DIR):
    """Locate either a time-specific file or one file containing all times."""
    results = available_comsol_results(results_dir)
    timed_matches = [
        path
        for found_case, found_time, path in results
        if found_case.casefold() == str(case_name).casefold()
        and found_time is not None
        and np.isclose(found_time, float(time_value), rtol=0.0, atol=1.0e-9)
    ]
    if len(timed_matches) == 1:
        return timed_matches[0]
    if len(timed_matches) > 1:
        raise ValueError(
            f"More than one COMSOL file matches case '{case_name}' at t={time_value:g}."
        )
    combined_matches = [
        path
        for found_case, found_time, path in results
        if found_case.casefold() == str(case_name).casefold() and found_time is None
    ]
    if len(combined_matches) == 1:
        return combined_matches[0]
    if len(combined_matches) > 1:
        raise ValueError(f"More than one combined COMSOL file matches '{case_name}'.")
    available = ", ".join(
        found_case if found_time is None else f"{found_case}@{found_time:g}s"
        for found_case, found_time, _ in results
    )
    raise FileNotFoundError(
        f"No COMSOL result for case '{case_name}' at t={float(time_value):g}s. "
        f"Available results: {available or 'none'}."
    )


def _field_name(expression):
    token = expression.split()[0].casefold()
    if token == "u" or token.endswith(".u"):
        return "u"
    if token == "v" or token.endswith(".v"):
        return "v"
    if "mises" in token:
        return "mises_stress"
    if "kappa" in token or token in {"epe", "solid.epe"}:
        return "kappa"
    if token == "xi" or "epenl" in token:
        return "xi"
    return None


def _description_field_order(description):
    if description is None:
        return None
    names = [name.strip().casefold() for name in description.split(",")]
    unknown = [name for name in names if name not in _DESCRIPTION_FIELD_ALIASES]
    if unknown:
        raise ValueError(
            "Unsupported COMSOL Description field names: "
            f"{', '.join(unknown)}."
        )
    field_order = [_DESCRIPTION_FIELD_ALIASES[name] for name in names]
    if not field_order:
        raise ValueError("COMSOL Description does not contain any field names.")
    if len(field_order) != len(set(field_order)):
        raise ValueError(
            "COMSOL Description contains duplicate field names."
        )
    return field_order


def _description_column_groups(header, field_order):
    matches = list(_PARAMETER_SPEC.finditer(header))
    field_count = len(field_order)
    if not matches or len(matches) % field_count != 0:
        raise ValueError(
            f"COMSOL header contains {len(matches)} parameterized data columns, "
            f"which is not divisible by the {field_count} Description fields."
        )

    groups = []
    for start in range(0, len(matches), field_count):
        group_matches = matches[start:start + field_count]
        keys = [
            (
                match.group("parameter").casefold(),
                float(match.group("value")),
            )
            for match in group_matches
        ]
        if any(key != keys[0] for key in keys[1:]):
            raise ValueError(
                "The COMSOL columns in one Description field group do not share "
                "the same parameter value."
            )
        groups.append(
            {
                "key": keys[0],
                "fields": {
                    field_name: 2 + start + offset
                    for offset, field_name in enumerate(field_order)
                },
            }
        )
    return groups


def _header_column_groups(path):
    header = None
    description = None
    with Path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.startswith("%"):
                break
            stripped = line.lstrip()
            if stripped.casefold().startswith("% description:"):
                description = stripped.split(":", 1)[1].strip()
            if line.lstrip().startswith("% X"):
                header = line
    if header is None:
        return []

    field_order = _description_field_order(description)
    if field_order is not None:
        return _description_column_groups(header, field_order)

    groups = []
    for column, match in enumerate(_COLUMN_SPEC.finditer(header), start=2):
        field_name = _field_name(match.group("expression"))
        if field_name is None:
            continue
        parameter = match.group("parameter")
        parameter_value = float(match.group("value"))
        key = (parameter.casefold(), parameter_value)
        if (
            not groups
            or groups[-1]["key"] != key
            or field_name in groups[-1]["fields"]
        ):
            groups.append({"key": key, "fields": {}})
        groups[-1]["fields"][field_name] = column
    return groups


def _select_column_group(groups, time_value, case_times):
    if len(groups) == 1:
        return groups[0]
    if not groups:
        raise ValueError("No time-dependent field columns were found in the COMSOL header.")

    parameter_name = groups[0]["key"][0]
    if parameter_name in {"t", "time", "tau"}:
        matches = [
            group
            for group in groups
            if np.isclose(group["key"][1], float(time_value), rtol=0.0, atol=1.0e-9)
        ]
        if len(matches) == 1:
            return matches[0]
    if parameter_name in {"disp", "displacement", "disp_corr"}:
        target_displacement = abs(float(time_value)) * 1.0e-6
        matches = [
            group
            for group in groups
            if np.isclose(
                group["key"][1],
                target_displacement,
                rtol=1.0e-10,
                atol=1.0e-15,
            )
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(
                f"More than one COMSOL column group has "
                f"{parameter_name}={target_displacement:.12g}."
            )

    if case_times is None:
        raise ValueError(
            "A multi-time COMSOL file requires case_times so its column groups can "
            "be aligned with the requested result times."
        )
    aligned_times = [float(value) for value in case_times]
    if (
        len(aligned_times) == len(groups) + 1
        and np.isclose(aligned_times[0], 0.0, rtol=0.0, atol=1.0e-12)
    ):
        aligned_times = aligned_times[1:]
    if len(aligned_times) != len(groups):
        raise ValueError(
            f"COMSOL contains {len(groups)} time groups, but the supplied result-time list "
            f"contains {len(aligned_times)} entries."
        )
    indices = [
        index
        for index, value in enumerate(aligned_times)
        if np.isclose(value, float(time_value), rtol=0.0, atol=1.0e-9)
    ]
    if len(indices) != 1:
        raise ValueError(
            f"Time {float(time_value):g} is not uniquely present in the supplied "
            "result times."
        )
    return groups[indices[0]]


def load_comsol_result(path, time_value=None, case_times=None):
    """Load one requested time from a single-time or multi-time COMSOL export."""
    path = Path(path)
    groups = _header_column_groups(path)
    if groups:
        group = _select_column_group(groups, time_value, case_times)
        field_order = tuple(
            name for name in FIELD_METADATA if name in group["fields"]
        )
        use_columns = [0, 1] + [group["fields"][name] for name in field_order]
        data = np.loadtxt(path, comments="%", usecols=use_columns, ndmin=2)
    else:
        data = np.loadtxt(path, comments="%", ndmin=2)
        field_order = LEGACY_FIELD_ORDER
    expected_columns = 2 + len(field_order)
    if data.shape[1] != expected_columns:
        raise ValueError(
            f"{path} has {data.shape[1]} selected columns; expected "
            f"{expected_columns}."
        )
    if not np.all(np.isfinite(data)):
        raise ValueError(f"{path} contains non-finite values.")
    result = {
        "x": data[:, 0],
        "y": data[:, 1],
    }
    result.update(
        {name: data[:, 2 + index] for index, name in enumerate(field_order)}
    )
    return result


def load_comsol_case(
    case_name,
    time_value,
    results_dir=COMSOL_RESULTS_DIR,
    case_times=None,
):
    path = find_comsol_result(case_name, time_value, results_dir)
    return load_comsol_result(path, time_value=time_value, case_times=case_times)


def comsol_triangulation(result):
    return mtri.Triangulation(result["x"], result["y"])


def match_comsol_to_mesh(result, mesh_xy, tolerance=None):
    """Map COMSOL nodal values to an existing mesh-node order."""
    source_xy = np.column_stack((result["x"], result["y"]))
    target_xy = np.asarray(mesh_xy, dtype=np.float64)
    if tolerance is None:
        span = max(
            float(np.ptp(target_xy[:, 0])),
            float(np.ptp(target_xy[:, 1])),
            np.finfo(np.float64).eps,
        )
        tolerance = 1.0e-6 * span

    try:
        from scipy.spatial import cKDTree

        distances, indices = cKDTree(source_xy).query(target_xy, k=1)
    except ImportError:
        delta = target_xy[:, None, :] - source_xy[None, :, :]
        distance_squared = np.sum(delta * delta, axis=-1)
        indices = np.argmin(distance_squared, axis=1)
        distances = np.sqrt(distance_squared[np.arange(target_xy.shape[0]), indices])

    if np.max(distances) > tolerance:
        raise ValueError(
            f"COMSOL-to-PINN mesh matching failed: maximum distance "
            f"{np.max(distances):.3e} exceeds tolerance {tolerance:.3e}."
        )
    return {
        field_name: np.asarray(result[field_name])[indices]
        for field_name in FIELD_METADATA
        if field_name in result
    }


def plot_comsol_field(figure_number, result, field_name, time_value, case_name):
    if field_name not in FIELD_METADATA:
        raise ValueError(f"Unsupported field '{field_name}'.")
    if field_name not in result:
        raise ValueError(f"COMSOL result does not contain field '{field_name}'.")
    latex, unit_title = FIELD_METADATA[field_name]
    triangulation = comsol_triangulation(result)
    figure, axis, colorbar_axis = create_field_figure(figure_number)
    contour = axis.tricontourf(
        triangulation,
        np.asarray(result[field_name]).reshape(-1),
        levels=padded_contour_levels(result[field_name]),
        cmap="jet",
    )
    configure_field_axis(axis, triangulation.x, triangulation.y)
    add_field_colorbar(figure, contour, colorbar_axis, unit_title)
    axis.set_title(
        rf"$\mathrm{{FEM}}\;|\;{{{latex}}}(\boldsymbol{{x}})\quad"
        rf"\mathrm{{at}}\;\tau={float(time_value):g}\,\mathrm{{s}}$",
        fontsize=9,
        pad=8,
    )
    figure.show()


def load_pinn_result(time_value):
    """Load one PINN checkpoint and return physical nodal fields."""
    import tensorflow as tf

    from combnet_initializer import initialize_model, load_case_namespace
    from function import accu, load_object
    from post_processing import (
        PLOT_TIMES,
        backstress_components_to_nodal,
        element_to_nodal,
        load_tensor,
        mises_stress_to_nodal,
        previous_case_time,
        stress_at_gauss_points,
    )

    namespace = load_object("data_for_post_process")
    namespace.update(load_case_namespace(namespace["numerical_case"]))
    namespace.update(initialize_model(namespace, training=False, time=0.0))

    dtype = accu()
    time_value = round(float(time_value), 2)
    checkpoint = Path("record") / f"ckpt_{time_value:.2f}.weights.h5"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing PINN checkpoint: {checkpoint}.")

    physics = namespace["physics"]
    model = namespace["model"]
    physics.load_weights(str(checkpoint))
    model.t = time_value
    u, v, xi = model(
        namespace["coordinate_input_data"],
        var_bc_new=namespace["var_bc"],
    )

    element_count = namespace["ne"]
    gp_count = namespace["n_gp"]
    zero_gp = tf.zeros([1, element_count, gp_count], dtype=dtype)
    zero_tensor_gp = tf.zeros([1, element_count, gp_count, 3, 3], dtype=dtype)
    previous_time = previous_case_time(time_value, namespace["time_list"])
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

    output = physics(
        namespace["coordinate_input_data"],
        var_bc_new=namespace["var_bc"],
        eps_p_prev=eps_p_prev,
        kappa_prev=kappa_prev,
        backstress_prev=backstress_prev,
    )
    eps_p_current = load_tensor(
        Path("record") / f"eps_p_prev_{time_value:.2f}.tfr",
        dtype,
        output["eps_p_new"],
    )
    kappa_current = load_tensor(
        Path("record") / f"kappa_prev_{time_value:.2f}.tfr",
        dtype,
        output["kappa_new"],
    )
    backstress_current = load_tensor(
        Path("record") / f"backstress_prev_{time_value:.2f}.tfr",
        dtype,
        output["backstress_new"],
    )
    sigma_gp = stress_at_gauss_points(
        physics,
        u,
        v,
        xi,
        eps_p_current,
    )

    connectivity = np.asarray(namespace["tris"], dtype=np.int64)
    number_of_nodes = np.asarray(namespace["xy"]).shape[0]
    scale_ep = float(namespace["scale_ep"])
    kappa_element = np.asarray(tf.reduce_mean(kappa_current[0], axis=-1))
    fields = {
        "u": np.asarray(u[0]).reshape(-1)
        * float(namespace["scale_L"])
        * scale_ep,
        "v": np.asarray(v[0]).reshape(-1)
        * float(namespace["scale_L"])
        * scale_ep,
        "kappa": element_to_nodal(
            kappa_element * scale_ep,
            connectivity,
            number_of_nodes,
        ),
        "xi": np.asarray(xi[0]).reshape(-1) * scale_ep,
        "mises_stress": mises_stress_to_nodal(
            sigma_gp,
            connectivity,
            number_of_nodes,
            namespace["scale_stress"],
        ),
    }
    fields.update(
        backstress_components_to_nodal(
            backstress_current,
            connectivity,
            number_of_nodes,
            namespace["scale_stress"],
        )
    )
    mesh_xy = np.asarray(namespace["xy"]) * float(namespace["scale_L"])
    triangulation = mtri.Triangulation(
        mesh_xy[:, 0],
        mesh_xy[:, 1],
        connectivity,
    )
    return fields, mesh_xy, triangulation, PLOT_TIMES


def plot_absolute_error(
    figure_number,
    triangulation,
    absolute_error,
    field_name,
    time_value,
):
    latex, unit_title = FIELD_METADATA[field_name]
    figure, axis, colorbar_axis = create_field_figure(figure_number)
    contour = axis.tricontourf(
        triangulation,
        np.asarray(absolute_error).reshape(-1),
        levels=padded_contour_levels(absolute_error),
        cmap="jet",
    )
    configure_field_axis(axis, triangulation.x, triangulation.y)
    add_field_colorbar(figure, contour, colorbar_axis, unit_title)
    axis.set_title(
        rf"$|\Delta{{{latex}}}(\boldsymbol{{x}})|\quad"
        rf"\mathrm{{at}}\;\tau={float(time_value):g}\,\mathrm{{s}}$",
        fontsize=9,
        pad=8,
    )
    figure.show()


if __name__ == "__main__":
    figure_number = 1
    for time_value in COMPARE_TIMES:
        pinn_fields, mesh_xy, triangulation, case_times = load_pinn_result(time_value)
        comsol_result = load_comsol_case(
            COMSOL_CASE,
            time_value,
            case_times=case_times,
        )
        comsol_fields = match_comsol_to_mesh(comsol_result, mesh_xy)
        print(f"\n[PINN versus COMSOL: {COMSOL_CASE}, t={float(time_value):g}s]")
        for field_name in COMPARE_FIELDS:
            if field_name not in pinn_fields:
                raise ValueError(f"PINN result does not contain field '{field_name}'.")
            if field_name not in comsol_fields:
                raise ValueError(
                    f"COMSOL result does not contain field '{field_name}'. "
                    "Add it to the COMSOL Description and export expressions."
                )
            difference = pinn_fields[field_name] - comsol_fields[field_name]
            absolute_error = np.abs(difference)
            difference_norm = np.linalg.norm(difference)
            reference_norm = np.linalg.norm(comsol_fields[field_name])
            if reference_norm > np.finfo(np.float64).eps:
                relative_l2_percent = 100.0 * difference_norm / reference_norm
            elif difference_norm <= np.finfo(np.float64).eps:
                relative_l2_percent = 0.0
            else:
                relative_l2_percent = np.inf
            print(
                f"  {field_name:<13} "
                f"relative L2={relative_l2_percent:.6e}%  "
                f"mean|e|={np.mean(absolute_error):.6e}  "
                f"max|e|={np.max(absolute_error):.6e}"
            )
            plot_absolute_error(
                figure_number,
                triangulation,
                absolute_error,
                field_name,
                time_value,
            )
            figure_number += 1
    plt.show()
