from function import *
import meshio

seed = 0
numerical_case = "case11"
np.random.seed(seed), tf.random.set_seed(seed)
# tf.config.run_functions_eagerly(True)
float_accu = accu()
if float_accu == tf.float64: tf.keras.backend.set_floatx('float64')
else: tf.keras.backend.set_floatx('float32')

WA_origin = 0.15
WB_origin = 0.30
rad_origin = 0.02
l0_origin = rad_origin / 2.0

nu = 0.25
E_lower_origin = 1.5e11
lx_origin, ly_origin = WA_origin, WB_origin

dp_friction_angle_origin = np.deg2rad(30.0)
dp_dilation_angle_origin = np.deg2rad(5.0)
dp_alpha = np.sqrt(3.0) * np.tan(dp_friction_angle_origin) / np.sqrt(9.0 + 12.0 * np.tan(dp_friction_angle_origin) ** 2)
dp_beta = np.sqrt(3.0) * np.tan(dp_dilation_angle_origin) / np.sqrt(9.0 + 12.0 * np.tan(dp_dilation_angle_origin) ** 2)
k_peak_origin = 2.0e6
G_equ_origin = E_lower_origin / (2.0 * (1.0 + nu))  #  Shear Modulus
H_nl_origin = 0.3 * G_equ_origin

# Keep the normalization scales used in Cases 1--9 and in the manuscript.
# They are deliberately independent of the new geometry and material values.
scale_L = 0.2
scale_E = 1.0e11
dimension = 2 # 2D problem
# Manuscript reference constitutive strength: 4 MPa.
scale_strength = 4.0e6
scale_ep = scale_strength / scale_E
scale_stress = scale_E * scale_ep
scale_energy_dens = scale_E * scale_ep ** 2
scale_energy = scale_energy_dens * scale_L ** dimension

l_x, l_y = lx_origin / scale_L, ly_origin / scale_L
plain_problem_type = 'plain_strain'
l0 = l0_origin / scale_L
bc_input_units = "physical"
# H_nl multiplies dimensionless (kappa - epenl) in both the Helmholtz energy
# and the implicit-gradient yield correction. The physical term contains
# H_nl_origin * (scale_ep * epenl)^2, hence this coefficient is
# H_nl_origin * scale_ep^2 / scale_energy_dens = H_nl_origin / scale_E here.
H_nl = H_nl_origin * scale_ep ** 2 / scale_energy_dens

# COMSOL uses linear mixed hardening. Its tangent-modulus inputs are
#   Et = 1/(1/E + 1/10 GPa) and Ek = 1/(1/E + 1/8 GPa),
# which correspond to the physical isotropic and Prager moduli below.
H_iso_origin = 10.0e9
C_kin_origin = 8.0e9
def isotropic_strength_physical(xi_p, kappa_p):
    del xi_p
    return k_peak_origin + H_iso_origin * kappa_p

def isotropic_tangent_physical(xi_p, kappa_p):
    del xi_p
    return tf.ones_like(kappa_p) * H_iso_origin

def kinematic_modulus_physical(xi_p, kappa_p):
    return tf.ones_like(kappa_p) * C_kin_origin

hardening_cfg = {
    "isotropic": {
        "law": isotropic_strength_physical,
        "tangent": isotropic_tangent_physical,
    },
    "kinematic": {
        "model": "linear_prager",  # COMSOL: LinearKinematicHardening
        "modulus": kinematic_modulus_physical,
    },
}

mesh_file = "mesh_plasticity_new_geo2.nas"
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

# Boundary segments follow the Case 11 polygon counter-clockwise. The body is
# a WA x WB rectangle with the upper-right triangle removed. The diagonal edge
# joins (WA, WB-WA/3) to (2*WA/3, WB).
right_top_y = (WB_origin - WA_origin / 3.0) / scale_L
nodes = [
    [0.0, 0.0],
    [l_x, 0.0],
    [l_x, right_top_y],
    [2.0 * l_x / 3.0, l_y],
    [0.0, l_y],
]
line_boundary_pairs = [
    [nodes[i], nodes[(i + 1) % len(nodes)]] for i in range(len(nodes))
]

# Grouped boundary naming. Straight edges are accessed by
# boundary_pairs["line"][i].
boundary_pairs = {
    "line": line_boundary_pairs,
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

    The stored Boundary keeps its line tag instead of storing only the raw
    endpoint pair [[x0,y0],[x1,y1]].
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

def diagonal_traction_fun(_x, _y, tau_s):
    """Equal negative x/y components of the 45-degree traction (Pa)."""
    traction_pa = tf.cast(tau_s, float_accu) * tf.cast(100.0e3, float_accu)
    value = -traction_pa / tf.cast(np.sqrt(2.0), float_accu)
    return tf.reshape(value, [1])


def top_displacement_y_fun(_x, _y, tau_s):
    """COMSOL disp = 1e-6 m/s * tau, applied in the negative y direction."""
    value = -tf.cast(tau_s, float_accu) * tf.cast(1.0e-6, float_accu)
    return tf.reshape(value, [1])

# Displacement/traction BCs: all boundaries are free unless overwritten below.
uv_boundary_pairs = boundary_pairs
def build_uv_bc():
    uv_bc = init_bc(uv_boundary_pairs, default_kind="free", default_value=[None, None])
    # Counter-clockwise Case 11 boundary IDs used here:
    #   0 bottom, 1 right, 2 diagonal, 3 top horizontal, 4 left.
    # COMSOL Boundary Load 1 on its boundary 1 is inactive; only the diagonal
    # Boundary Load 2 is retained here.
    uv_bc[0]["Condition"] = {"kind": "Dirichlet", "value": [0.0, 0.0]}
    uv_bc[2]["Condition"] = {
        "kind": "Traction",
        "value": [diagonal_traction_fun, diagonal_traction_fun],
    }
    uv_bc[3]["Condition"] = {
        "kind": "Dirichlet",
        "value": [None, top_displacement_y_fun],
    }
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


# COMSOL continuation parameter tau in seconds.
time_list = np.arange(0.5, 30.0 + 1e-12, 0.5).tolist()
prev_time = 0.0
keep_training_flag = [0, 0.5] # False: start at 0.5 s; True: resume from this checkpoint.

int_order = '3'  # linear triangle default residual/training integration
# Options: "DP", "MC", "HB" (HB interface reserved).
plastic_model = "DP"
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
