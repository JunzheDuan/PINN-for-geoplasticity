"""Initialization utilities for the elasto-plastic PINN only."""

from __future__ import annotations

import importlib
from typing import Any, Dict, Mapping, MutableMapping

import tensorflow as tf

from function import CombinedNetDP, Net_FNN, ONetDP, accu


def load_case_namespace(numerical_case: str) -> Dict[str, Any]:
    """Load the parameter module associated with a manuscript case number."""
    modules = {f"case{index}": f"case{index}" for index in range(1, 12)}
    key = str(numerical_case).strip().lower()
    if key not in modules:
        choices = ", ".join(modules)
        raise ValueError(
            f"Unsupported elasto-plastic case {numerical_case!r}; choose {choices}."
        )
    module = importlib.import_module(modules[key])
    return {name: getattr(module, name) for name in dir(module) if not name.startswith("_")}


def _network_config(ns: Mapping[str, Any], name: str, nodes: str, activation: str, initializer: str):
    saved = ns.get(name)
    if isinstance(saved, dict) and "nodes" in saved:
        return saved
    return {
        "nodes": ns[nodes],
        "activation": ns[activation],
        "kernel_initializer": ns[initializer],
    }


def initialize_model(
    ns: MutableMapping[str, Any], *, training: bool, time: float = 0.0
) -> Dict[str, Any]:
    """Build the coordinate PINN with exactly two learned fields: ``uv`` and ``xi``."""
    dtype = ns.get("float_accu", accu())
    tf.keras.backend.set_floatx("float64" if dtype == tf.float64 else "float32")

    trunk_cfg = _network_config(ns, "trunk_f", "ln_trunk", "trunk_activation", "trunk_kernel_initializer")
    head_displacement_cfg = _network_config(
        ns,
        "head_displacement_cfg",
        "head_displacement",
        "head_displacement_activation",
        "head_displacement_initializer",
    )
    head_xi_cfg = _network_config(ns, "head_xi_cfg", "head_xi", "head_xi_activation", "head_xi_initializer")

    trunk_uvxi = Net_FNN(trunk_cfg, ns["BatchNormalization_flag"], ns["seed"])
    head_displacement = Net_FNN(
        head_displacement_cfg, ns["BatchNormalization_flag"], ns["seed"]
    )
    head_xi = Net_FNN(head_xi_cfg, ns["BatchNormalization_flag"], ns["seed"])

    coordinate_input_data = tf.constant(ns["xy"], dtype=dtype)
    var_bc = ns["uv_bc"]

    model = ONetDP(
        trunk_uvxi,
        [head_displacement, head_xi],
        ns["boundary_pairs"],
        var_bc,
        ns["tris"],
        ns["int_order"],
        xy_ref=ns["xy"],
        training_mode=training,
        time=time,
        scale_L=ns.get("scale_L", 1.0),
        scale_ep=ns.get("scale_ep", 1.0),
        scale_stress=ns.get("scale_stress", 1.0),
        dimension=ns["dimension"],
        bc_input_units=ns.get("bc_input_units", "physical"),
    )
    model.build(coordinate_input_data.shape)
    model(coordinate_input_data, var_bc_new=var_bc)

    physics = CombinedNetDP(
        model,
        ns["xy"],
        ns["nu"],
        ns["l0"],
        ns["E"],
        ns["scale_L"],
        ns["scale_ep"],
        ns["plain_problem_type"],
        dp_alpha=ns.get("dp_alpha"),
        dp_beta=ns.get("dp_beta"),
        k_peak=ns.get("k_peak"),
        k_res=ns.get("k_res"),
        kappa_s=ns.get("kappa_s"),
        H_nl=ns.get("H_nl"),
        plastic_model=ns["plastic_model"],
        mc_friction_angle=ns.get("mc_friction_angle"),
        mc_dilation_angle=ns.get("mc_dilation_angle"),
        c0=ns.get("c0"),
        hb_params=ns.get("hb_params"),
        hardening_cfg=ns.get("hardening_cfg"),
        scale_stress=ns.get("scale_stress", 1.0),
        dtype=dtype,
    )

    element_count = int(ns["tris"].shape[0])
    gp_count = int(ns["int_order"])
    zero_gp = tf.zeros([1, element_count, gp_count], dtype=dtype)
    eps_p_prev = tf.zeros([1, element_count, gp_count, 3, 3], dtype=dtype)
    backstress_prev = tf.zeros_like(eps_p_prev)
    physics(
        coordinate_input_data,
        var_bc_new=var_bc,
        eps_p_prev=eps_p_prev,
        kappa_prev=zero_gp,
        backstress_prev=backstress_prev,
    )

    return {
        "model": model,
        "physics": physics,
        "trunk_f": trunk_cfg,
        "head_displacement_cfg": head_displacement_cfg,
        "head_xi_cfg": head_xi_cfg,
        "coordinate_input_data": coordinate_input_data,
        "var_bc": var_bc,
        "ne": element_count,
        "n_gp": gp_count,
    }


def make_postprocess_data(ns: Mapping[str, Any]) -> Dict[str, Any]:
    return {"numerical_case": ns["numerical_case"]}
