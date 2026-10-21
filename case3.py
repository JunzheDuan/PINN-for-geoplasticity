from function import *
import meshio

seed = 0
numerical_case = "case3"
np.random.seed(seed), tf.random.set_seed(seed)
# tf.config.run_functions_eagerly(True)
float_accu = accu()
if float_accu == tf.float64: tf.keras.backend.set_floatx('float64')
else: tf.keras.backend.set_floatx('float32')

WA_origin = 0.1
WB_origin = 0.2
rad_origin = 0.02
l0_origin = rad_origin / 2.0

nu = 0.3
E_lower_origin = 1.0e11
lx_origin, ly_origin = WA_origin, WB_origin

dp_friction_angle_origin = np.deg2rad(25.0)
dp_dilation_angle_origin = np.deg2rad(10.0)
dp_alpha = np.sqrt(3.0) * np.tan(dp_friction_angle_origin) / np.sqrt(9.0 + 12.0 * np.tan(dp_friction_angle_origin) ** 2)
dp_beta = np.sqrt(3.0) * np.tan(dp_dilation_angle_origin) / np.sqrt(9.0 + 12.0 * np.tan(dp_dilation_angle_origin) ** 2)
k_peak_origin = 4.0e6
k_res_origin = 0.3e6
kappa_s_origin = 0.001
sigma_ci_origin = 40.0e6
hb_yield_stress_origin = 0.0
s_HB = 0.296
mb_HB = 1.70-1
a_HB = 0.5
eps_HB = 1e-5
s_Q = 0.296
mb_Q = 0.0
a_Q = 1.0
# dimensionless hardening hook available for later experiments.
hb_hardening_modulus_origin = 0.0
G_equ_origin = E_lower_origin / (2.0 * (1.0 + nu))  #  Shear Modulus
H_nl_origin = 0.3 * G_equ_origin

scale_L = max(lx_origin, ly_origin)
scale_E = E_lower_origin
dimension = 2 # 2D problem
# DP scenario: use the initial yield stress divided by Young's modulus as the
# plastic-strain scale. This keeps the network epenl output on the order of
# the strain needed to first reach plasticity, instead of the much larger
# Helmholtz penalty scale.
scale_strength = k_peak_origin
scale_ep = scale_strength / scale_E
scale_stress = scale_E * scale_ep
scale_energy_dens = scale_E * scale_ep ** 2
scale_energy = scale_energy_dens * scale_L ** dimension

l_x, l_y = lx_origin / scale_L, ly_origin / scale_L
plain_problem_type = 'plain_strain'
l0 = l0_origin / scale_L
bc_input_units = "physical"
sigma_ci = sigma_ci_origin / scale_stress

C_kin_origin = 0.0
def isotropic_strength_physical(xi_p, kappa_p):
    return hb_yield_stress_origin + hb_hardening_modulus_origin * kappa_p

def isotropic_tangent_physical(xi_p, kappa_p):
    return tf.ones_like(kappa_p) * hb_hardening_modulus_origin

def kinematic_modulus_physical(xi_p, kappa_p):
    return tf.ones_like(kappa_p) * C_kin_origin

hardening_cfg = {
    "isotropic": {
        "law": isotropic_strength_physical,
        "tangent": isotropic_tangent_physical,
    },
    "kinematic": {
        "model": None,  # None or "linear_prager"
        "modulus": kinematic_modulus_physical,
    },
}
hb_params = {
    "sigma_ci": sigma_ci,
    "s_HB": s_HB,
    "mb_HB": mb_HB,
    "a_HB": a_HB,
    "eps_HB": eps_HB,
    "s_Q": s_Q,
    "mb_Q": mb_Q,
    "a_Q": a_Q,
    "h_kappa": 1.0,
    # Exact principal-stress active-set return controls. The loops stop updating
    # converged GP once the smooth-surface/edge residual is below the tolerance;
    # the iteration counts are only safety upper bounds.
    "newton_iters": 100,
    "return_tol": 1e-5,
    # Keep the local Newton solve strict, but allow a small validation band
    # when the final float32 state is re-evaluated for commit. This prevents a
    # single surface GP at the tolerance boundary from forcing time-step
    # bisection even though the global DOF residual is already converged.
    "return_accept_tol": 3e-5,
    "newton_damping": 0.5,
    "jacobian_regularization": 1e-7,
    "surface_flow_update": True,
    "edge_newton_iters": 100,
    "edge_newton_damping": 0.5,
    "edge_kkt_tol": 5e-4,
    "apex_tol": 1e-5,
    # Relative tolerance for deciding whether the smooth f13 return crossed
    # an edge. The absolute threshold is edge_tol * max(|stress components|,
    # sigma_ci, yield_stress, 1) in the current dimensionless stress units.
    "edge_tol": 1e-4,
}
# H_nl multiplies dimensionless (kappa - epenl) in both the Helmholtz energy
# and the implicit-gradient yield correction. The physical term contains
# H_nl_origin * (scale_ep * epenl)^2, hence this coefficient is
# H_nl_origin * scale_ep^2 / scale_energy_dens = H_nl_origin / scale_E here.
H_nl = H_nl_origin * scale_ep ** 2 / scale_energy_dens

mesh_file = "mesh_plasticity.nas"
mesh = meshio.read(mesh_file)  # import mesh
points = mesh.points  # (N, 3)
xy_origin = np.asarray(points[:,:-1], dtype=np.float32) # 2D
xy = xy_origin / scale_L
tris = None
for block in mesh.cells:
    if block.type.lower() in ("triangle", "tri", "tri3"):
        tris = block.data
        break
if np.min(tris) == 1:

    tris = tris - 1
elif np.min(tris) < 0:
    raise RuntimeError("Element connectivity contains negative indices.")
E = E_lower_origin / scale_E

nodes = [[0., 0.], [l_x, 0.], [l_x, l_y], [0., l_y]]
line_boundary_pairs = [[nodes[i], nodes[(i + 1) % len(nodes)]] for i in range(len(nodes))]
circle_boundary_tol = 1e-2 * l0
circle_boundary_pairs = [
    {
        "type": "circle",
        "center": [0.5 * l_x, 0.5 * l_y],
        "radius": rad_origin / scale_L,
        "tol": circle_boundary_tol,
        # Default signed=False in circle_xi, so the hard-constraint multiplier
        # remains non-negative for both circular holes and outer circular domains.
        "signed": False,
    }
]

# Grouped boundary naming. Straight edges are accessed by
# boundary_pairs["line"][i], and circular boundaries by
# boundary_pairs["circle"][i].
boundary_pairs = {
    "line": line_boundary_pairs,
    "circle": circle_boundary_pairs,
}

def make_boundary_entry(boundary_pairs, shape, index):
    """Return a tagged boundary object, not a raw endpoint pair."""
    return {
        "type": str(shape),
        "index": int(index),
        "geometry": boundary_pairs[shape][index],
    }

def flatten_boundary_pairs(boundary_pairs):
    """Flatten grouped boundaries while preserving the [line]/[circle] tag."""
    shape_order = []
    if "line" in boundary_pairs:
        shape_order.append("line")
    shape_order += [k for k in boundary_pairs.keys() if k != "line"]

    entries = []
    for shape in shape_order:
        for i in range(len(boundary_pairs[shape])):
            entries.append(make_boundary_entry(boundary_pairs, shape, i))
    return entries

def init_bc(boundary_pairs, default_kind="free", default_value=None):
    """
    Initialize BCs on all grouped boundaries.

    The stored Boundary keeps its shape label, e.g.
        {"type":"line", "index":0, "geometry": boundary_pairs["line"][0]}
        {"type":"circle", "index":0, "geometry": boundary_pairs["circle"][0]}
    instead of storing only [[x0,y0],[x1,y1]].
    """
    flat_boundaries = flatten_boundary_pairs(boundary_pairs) if isinstance(boundary_pairs, dict) else list(boundary_pairs)
    if default_value is None:
        default_value = [None, None]

    bc: dict[int, dict[str, object]] = {
        i: {
            "Boundary": flat_boundaries[i],
            "Condition": {"kind": default_kind, "value": default_value},
        }
        for i in range(len(flat_boundaries))
    }
    return bc

def top_disp_fun(_x, _y, t):
    return tf.reshape(-tf.cast(t, float_accu) * 1e-6, [1])

# uv: default all boundaries, including circle, are free.
uv_boundary_pairs = boundary_pairs
def build_uv_bc():
    uv_bc = init_bc(uv_boundary_pairs, default_kind="free", default_value=[None, None])
    # Because line boundaries are flattened first, the old ids are unchanged:
    # bid 0 = boundary_pairs["line"][0], bid 2 = boundary_pairs["line"][2].
    uv_bc[0]["Condition"] = {"kind": "Dirichlet", "value": [0.0, 0.0]}
    uv_bc[2]["Condition"] = {"kind": "Dirichlet", "value": [None, top_disp_fun]}
    uv_bc[4]["Condition"] = {"kind": "free", "value": [None, None]} # circle hole
    return uv_bc
uv_bc = build_uv_bc()


layer_width = 400
p_output = 1
layer_number1 = 3
sepa_flag = 1 if layer_number1 == 0 else 0
ln_trunk = [layer_width] * layer_number1
trunk_activation, trunk_kernel_initializer = ["relu"] * layer_number1, ["glorot_uniform"] * (1 - sepa_flag) + [
    "glorot_uniform"] * (layer_number1 - sepa_flag)

layer_number2 = [1, 1]
head_displacement = [layer_width] * layer_number2[0] + [dimension]
head_xi = [layer_width] * layer_number2[1] + [p_output]
head_displacement_activation = ["relu"] * layer_number2[0] + ["linear"]
head_displacement_initializer = ["glorot_uniform"] * len(head_displacement)
head_xi_activation = ["relu"] * layer_number2[1] + ["linear"]
head_xi_initializer = ["glorot_uniform"] * len(head_xi)


# The loading parameter t is stored in micrometers; top_disp_fun converts it to meters.
time_list = np.arange(0., 40.0 + 1e-12, 0.5).tolist()
prev_time = 0.0
keep_training_flag = [0, 0.] # False retrain; True keep training; from t = keep_training_flag[1]

int_order = '3'  # linear triangle default residual/training integration
# Options: "DP", "MC", "HB" (HB interface reserved).
plastic_model = "HB"
BatchNormalization_flag = 0


epochs = 2000
training_cfg = {
    "epochs": epochs,
    "initial_lr": 3e-4,
    "alpha": 1 / 30,
}
control_cfg = {"mode": "cosine_full"}
adam_cfg = {
    "beta_1": 0.85,
    "beta_2": 0.985,
    "epsilon": 1e-7,
    "amsgrad": True,
    "global_clipnorm": None,
}
