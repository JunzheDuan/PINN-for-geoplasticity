import os

USE_GPU = 0
if USE_GPU:
    GPU_ID = "0"  # "0" or "1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    os.environ["TF_CUDNN_DETERMINISTIC"] = "1"

    N = 20
    os.environ["OMP_NUM_THREADS"] = str(N)
    os.environ["MKL_NUM_THREADS"] = str(N)
    os.environ["KMP_BLOCKTIME"] = "0"
    os.environ["KMP_AFFINITY"] = "granularity=fine,compact,1,0"

    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(8)
    tf.config.threading.set_inter_op_parallelism_threads(2)

    all_gpus = tf.config.list_physical_devices("GPU")
    sel = all_gpus[int(GPU_ID)]
    tf.config.set_visible_devices(sel, "GPU")
    tf.config.experimental.set_memory_growth(sel, True)
else:
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    N = 20
    os.environ["OMP_NUM_THREADS"] = str(N)
    os.environ["MKL_NUM_THREADS"] = str(N)

    os.environ["KMP_BLOCKTIME"] = "0"
    os.environ["KMP_AFFINITY"] = "granularity=fine,compact,1,0"
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(12)  # N-8
    tf.config.threading.set_inter_op_parallelism_threads(2)

##strategy = tf.distribute.MirroredStrategy(devices=["/GPU:0", "/GPU:1"])
##print("GPUs in use:", strategy.num_replicas_in_sync)

# tf.config.set_soft_device_placement(True)
#tf.keras.mixed_precision.set_global_policy('mixed_float16')
import pickle
import numpy as np
import time as timelib


def accu(): return tf.float32
float_accu = accu()
if float_accu == tf.float64: tf.keras.backend.set_floatx('float64')
else: tf.keras.backend.set_floatx('float32')

def save_object(value, path):
    with open(path, "wb") as stream:
        pickle.dump(value, stream)

def load_object(path):
    with open(path, "rb") as stream:
        return pickle.load(stream)

class Net_FNN(tf.keras.Model):
    def __init__(self, layer_cfg, BatchNormalization_flag, seed=None):
        super(Net_FNN, self).__init__()
        self.BatchNormalization_flag = BatchNormalization_flag
        self.seed = seed
        self.__init_layers(layer_cfg)

    def __init_layers(self, layer_cfg):
        self.Layers = []
        nodes_list = layer_cfg['nodes']
        init_cfg = layer_cfg.get('kernel_initializer', ['glorot_normal']*len(nodes_list))
        activation = layer_cfg.get('activation', ['tanh']*len(nodes_list))
        self.layer_num = len(nodes_list)
        kernel_reg = None

        for i in range(self.layer_num):
            kernel_init = init_cfg[i]
            acti = activation[i]


            layer = tf.keras.layers.Dense(
                units=nodes_list[i],
                activation=acti,
                kernel_initializer=getattr(tf.keras.initializers, kernel_init)(seed=self.seed) if isinstance(kernel_init, str) else kernel_init,
                kernel_regularizer=kernel_reg,
            )
            self.Layers.append(layer)

            # BatchNormalization
            if i < self.layer_num - 1 and self.BatchNormalization_flag == 1:
                self.Layers.append(tf.keras.layers.BatchNormalization())

    def call(self, x):
        y = x
        for i, layer in enumerate(self.Layers):
            y = layer(y)
        return y

class ONet(tf.keras.Model):
    def __init__(self, trunk_uvxi, net_head,
                 boundary_pairs, var_bc, tris, int_order, xy_ref=None, training_mode = False, time = 0.0,
                 scale_L=1.0, scale_ep=1.0, scale_stress=1.0, dimension=2,
                 bc_input_units="physical"):
        super().__init__()
        self.trunk_uvxi = trunk_uvxi
        # boundary_pairs may be either the legacy list of straight boundary pairs,
        # or a grouped dictionary such as:
        #     {"line": [ [[x0,y0],[x1,y1]], ... ],
        #      "circle": [{"type": "circle", "center": [cx,cy], "radius": R}, ...]}
        # Internally, every boundary used by BC/cache/integration is converted to
        # a tagged object, e.g.
        #     {"type": "line", "index": 0, "geometry": [[x0,y0],[x1,y1]]}
        #     {"type": "circle", "index": 0, "geometry": {"center":..., "radius":...}}
        # so Dirichlet/Neumann logic can switch by boundary shape instead of
        # receiving only raw endpoint coordinates.
        self.boundary_groups = boundary_pairs if isinstance(boundary_pairs, dict) else {"line": boundary_pairs}
        self.boundary_pairs = flatten_boundary_groups(self.boundary_groups)
        self.uv_bc = var_bc
        self.t = time
        self.scale_L = tf.cast(scale_L, self.compute_dtype)
        self.scale_ep = tf.cast(scale_ep, self.compute_dtype)
        self.scale_stress = tf.cast(scale_stress, self.compute_dtype)
        self.bc_input_units = str(bc_input_units or "physical").strip().lower()
        self.dimension = int(dimension)
        if self.dimension < 2:
            raise ValueError("The current mechanics interface requires dimension >= 2.")
        self.training_mode = training_mode


        self.xy_ref = tf.convert_to_tensor(xy_ref, dtype=self.compute_dtype)


        xy_np = self.xy_ref.numpy()
        self.i1 = tf.constant(tris[:, 0], dtype=tf.int32)
        self.i2 = tf.constant(tris[:, 1], dtype=tf.int32)
        self.i3 = tf.constant(tris[:, 2], dtype=tf.int32)
        # plt.figure(figsize=(10, 10))


        # plt.ylim([0, 1])
        # plt.title("Zoom in at Interface")
        # plt.show()
        x_coords = tf.constant(xy_np[:, 0], dtype=self.compute_dtype)
        y_coords = tf.constant(xy_np[:, 1], dtype=self.compute_dtype)

        x1 = tf.gather(x_coords, self.i1)
        y1 = tf.gather(y_coords, self.i1)
        x2 = tf.gather(x_coords, self.i2)
        y2 = tf.gather(y_coords, self.i2)
        x3 = tf.gather(x_coords, self.i3)
        y3 = tf.gather(y_coords, self.i3)
        self.x1_tri = x1
        self.y1_tri = y1
        self.x2_tri = x2
        self.y2_tri = y2
        self.x3_tri = x3
        self.y3_tri = y3

        doubleA = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        A = 0.5 * tf.abs(doubleA)
        self.area = tf.cast(A, dtype=self.compute_dtype)  # [n_elem]



        twoA_pos = doubleA
        denom = tf.where(tf.abs(twoA_pos) > 0, twoA_pos, tf.ones_like(twoA_pos))

        dN1dx = (y2 - y3) / denom
        dN2dx = (y3 - y1) / denom
        dN3dx = (y1 - y2) / denom
        dN1dy = (x3 - x2) / denom
        dN2dy = (x1 - x3) / denom
        dN3dy = (x2 - x1) / denom


        self.dNdx = tf.stack([dN1dx, dN2dx, dN3dx], axis=-1)
        self.dNdy = tf.stack([dN1dy, dN2dy, dN3dy], axis=-1)
        self.dNdx = tf.cast(self.dNdx, self.compute_dtype)
        self.dNdy = tf.cast(self.dNdy, self.compute_dtype)

        self.lmbdas, w_ref = self._triangle_quadrature(int_order)  # (n_gp,3), (n_gp,)
        self.w_ref = self._assemble_weights(w_ref)
        x = xy_np[:, 0][None, :]  # (1,N)
        y = xy_np[:, 1][None, :]  # (1,N)
        x_gp = self.interpolate_at_gps([x])[0, ..., 0]  # (ne, n_gp)
        y_gp = self.interpolate_at_gps([y])[0, ..., 0]  # (ne, n_gp)
        self.xy_gp = tf.stack([x_gp, y_gp], axis=-1)
        self.head_displacement, self.head_xi = net_head

        self.dir_cache = None
        self.traction_cache = None

    def build(self, input_shapes):
        x_shape = input_shapes
        x_dim   = int(x_shape[-1])
        xy = tf.cast(self.xy_ref, self.compute_dtype)
        Xf = xy[:, 0]  # [N]
        Yf = xy[:, 1]  # [N]

        self.dir_cache, self.traction_cache = self.build_cache_from_bc(Xf, Yf, dtype=self.compute_dtype)


        dummy_x = tf.zeros([1, x_dim], dtype=tf.float32)
        trunk_features = self.trunk_uvxi(dummy_x)
        displacement = self.head_displacement(trunk_features)
        self.head_xi(trunk_features)
        if displacement.shape[-1] != self.dimension:
            raise ValueError(
                "The displacement head output size must equal dimension: "
                f"expected {self.dimension}, got {displacement.shape[-1]}."
            )
        super().build(input_shapes)


    def _triangle_quadrature(self, RULE):
        """
        """
        if RULE == "1":

            lmbdas = tf.constant([[1 / 3, 1 / 3, 1 / 3]], dtype=float_accu)
            w_ref = tf.constant([0.5], dtype=float_accu)
        elif RULE == "3":

            lmbdas = tf.constant([[0.5, 0.5, 0.0],
                                  [0.5, 0.0, 0.5],
                                  [0.0, 0.5, 0.5]], dtype=float_accu)
            w_ref = tf.constant([1 / 6, 1 / 6, 1 / 6], dtype=float_accu)  # sum=0.5
        elif RULE == "6":

            a = tf.cast(0.445948490915965, float_accu)
            b = tf.cast(0.091576213509771, float_accu)
            w1 = tf.cast(0.111690794839005, float_accu)
            w2 = tf.cast(0.054975871827661, float_accu)
            lmbdas = tf.stack([
                [a, a, 1 - 2 * a], [a, 1 - 2 * a, a], [1 - 2 * a, a, a],
                [b, b, 1 - 2 * b], [b, 1 - 2 * b, b], [1 - 2 * b, b, b]
            ], axis=0)
            w_ref = tf.stack([w1, w1, w1, w2, w2, w2], axis=0)  # sum=0.5
        else:
            raise ValueError("RULE must be '1' or '3' or '6'")
        return lmbdas, w_ref

    def _assemble_weights(self, w):
        """
        """
        dtype = w.dtype

        sum_w = tf.reduce_sum(w)
        is_half = tf.abs(sum_w - tf.cast(0.5, dtype)) < tf.cast(1e-12, dtype)

        A = tf.cast(self.area, dtype)[None, :, None]

        scale = tf.where(is_half, tf.cast(2.0, dtype) * A, A)

        ww = w[None, None, :]
        return scale * ww

    @tf.function(jit_compile=True)
    def interpolate_at_gps(self, fields):
        field_stack = tf.stack(fields, axis=-1)  # (B, N, F)

        f1 = tf.gather(field_stack, self.i1, axis=1)  # (B, ne, F)
        f2 = tf.gather(field_stack, self.i2, axis=1)  # (B, ne, F)
        f3 = tf.gather(field_stack, self.i3, axis=1)  # (B, ne, F)

        lam = self.lmbdas[None, None, :, :]  # (1, ne, n_gp, 3)


        f = tf.stack([f1, f2, f3], axis=-2)  # (B, ne, 3, F)
        f = f[:, :, None, :, :]  # (B, ne, 1, 3, F)
        vals_gp = tf.reduce_sum(lam[..., None] * f, axis=-2)  # (B, ne, n_gp, F)

        return vals_gp

    def fe_node_gradients(self, F):
        dtype_calc = float_accu
        def nodal_to_elem3(F_):
            f1 = tf.gather(F_, self.i1, axis=1)  # [B, ne]
            f2 = tf.gather(F_, self.i2, axis=1)
            f3 = tf.gather(F_, self.i3, axis=1)
            return tf.stack([f1, f2, f3], axis=-1)  # [B, ne, 3]
        Fe = tf.cast(nodal_to_elem3(F), dtype_calc)
        dNdx = tf.cast(self.dNdx, dtype_calc)[None, :, :]  # [1, ne, 3]
        dNdy = tf.cast(self.dNdy, dtype_calc)[None, :, :]
        Fx_e = tf.reduce_sum(Fe * dNdx, axis=-1)  # [B, ne]
        Fy_e = tf.reduce_sum(Fe * dNdy, axis=-1)
        out_dtype = F.dtype
        Fx_e = tf.cast(Fx_e, out_dtype)
        Fy_e = tf.cast(Fy_e, out_dtype)
        return Fx_e, Fy_e

    def build_cache_from_bc(self, xx, yy, dtype=None):
        if dtype is None:
            dtype = xx.dtype

        # =========================

        # =========================
        dirichlet_info = {"u": [], "v": []}

        for bid in sorted(self.uv_bc.keys()):
            pair = self.uv_bc[bid]["Boundary"]
            cond = self.uv_bc[bid]["Condition"]
            kind = str(cond["kind"]).strip("'\"")

            if kind != "Dirichlet":
                continue

            u_val, v_val = cond["value"]

            if u_val is not None:
                dirichlet_info["u"].append({
                    "boundary_id": bid,
                    "pair": pair,
                    "value": u_val
                })
            if v_val is not None:
                dirichlet_info["v"].append({
                    "boundary_id": bid,
                    "pair": pair,
                    "value": v_val
                })

        # =========================
        # 2) Dirichlet cache
        # =========================
        dir_cache = {}

        for field in ["u", "v"]:
            items = dirichlet_info[field]

            if len(items) == 0:
                dir_cache[field] = {
                    "boundary_ids": [],
                    "pairs": [],
                    "values": [],
                    "dist_flat": None
                }
                continue

            boundaries = [item["pair"] for item in items]
            dist_flat = boundary_adf(boundaries, xx, yy, eps=0.0)  # [n_dir, N]

            dir_cache[field] = {
                "boundary_ids": [item["boundary_id"] for item in items],
                "pairs": [item["pair"] for item in items],
                "values": [item["value"] for item in items],
                "dist_flat": tf.constant(dist_flat, dtype=dtype)
            }

        # =========================

        # =========================
        traction_cache = {
            "boundary_ids": [],
            "pairs": [],
            "values": []
        }

        for bid in sorted(self.uv_bc.keys()):
            cond = self.uv_bc[bid]["Condition"]
            kind = str(cond["kind"]).strip("'\"")
            if kind != "Traction":
                continue

            traction_cache["boundary_ids"].append(bid)
            traction_cache["pairs"].append(self.uv_bc[bid]["Boundary"])
            traction_cache["values"].append(cond["value"])

        # =========================

        # =========================
        return dir_cache, traction_cache

    def update_bc_cache_values(self, var_bc_new):
        uv_bc_new = var_bc_new

        dir_values = {"u": [], "v": []}
        traction_values = []

        # ---------------------------------
        # 1) update from uv_bc_new
        # ---------------------------------
        for bid in sorted(uv_bc_new.keys()):
            cond = uv_bc_new[bid]["Condition"]
            kind = str(cond["kind"]).strip("'\"")
            val = cond["value"]

            if kind == "Dirichlet":
                u_val, v_val = val
                if u_val is not None:
                    dir_values["u"].append(u_val)
                if v_val is not None:
                    dir_values["v"].append(v_val)

            elif kind == "Traction":
                traction_values.append(val)

        for field in ["u", "v"]:
            if self.dir_cache is not None and field in self.dir_cache:
                self.dir_cache[field]["values"] = dir_values[field]

        if self.traction_cache is not None:
            self.traction_cache["values"] = traction_values

    def _bc_value_scale(self, field=None, kind=None, dtype=None):
        dtype = dtype or self.compute_dtype
        units = self.bc_input_units
        if units in ("dimensionless", "nondim", "normalized", "normalised"):
            return tf.cast(1.0, dtype)
        if units not in ("physical", "origin", "dimensional"):
            raise ValueError(
                f"Unknown bc_input_units={self.bc_input_units!r}. "
                "Use 'physical' or 'dimensionless'."
            )

        field = str(field or "").lower()
        kind = str(kind or "").strip("'\"").lower()
        if kind == "dirichlet" and field in ("u", "v"):
            return tf.cast(self.scale_L * self.scale_ep, dtype)
        if kind == "traction":
            return tf.cast(self.scale_stress, dtype)
        return tf.cast(1.0, dtype)

    def _eval_bc_value(self, val, raw, xy, field=None, kind=None):
        xy_eval = tf.cast(xy, raw.dtype)
        if self.bc_input_units in ("physical", "origin", "dimensional"):
            xy_eval = xy_eval * tf.cast(self.scale_L, raw.dtype)
        x = xy_eval[:, 0]  # [N]
        y = xy_eval[:, 1]  # [N]
        t = tf.cast(self.t, raw.dtype)

        if callable(val):
            errors = []
            for args in ((x, y, t), (x, y), (t,), ()):
                try:
                    gv = val(*args)
                    break
                except TypeError as exc:
                    errors.append(str(exc))
            else:
                raise TypeError(
                    "BC callable must accept one of: (x, y, t), (x, y), (t), or (). "
                    f"Last errors: {errors[-2:]}"
                )
        else:
            gv = val

        gv = tf.convert_to_tensor(gv, dtype=raw.dtype)
        gv = gv / self._bc_value_scale(field=field, kind=kind, dtype=raw.dtype)

        B = tf.shape(raw)[0]
        N = tf.shape(raw)[1]

        if gv.shape.rank == 0:
            return tf.ones_like(raw) * gv
        elif gv.shape.rank == 1:
            return tf.cond(
                tf.equal(tf.shape(gv)[0], B),
                lambda: tf.broadcast_to(gv[:, tf.newaxis], [B, N]),
                lambda: tf.broadcast_to(gv[tf.newaxis, :], [B, N]),
            )
        elif gv.shape.rank == 2:
            tf.debugging.assert_equal(tf.shape(gv)[0], B, message="BC batch dim mismatch")
            tf.debugging.assert_equal(tf.shape(gv)[1], N, message="BC spatial dim mismatch")
            return gv
        else:
            raise ValueError(f"Unsupported BC value shape: {gv.shape}")

    def _get_dirichlet_stack(self, field, raw, xy):
        """
        field : 'u' / 'v'
        raw   : [B, N] or [B, nq]
        xy    : [N, 2] or [nq, 2]

        return: [n_dir, B, N] or [n_dir, B, nq]
        """
        info = self.dir_cache[field]
        vals = info["values"]

        g_list = []
        for val in vals:
            g = self._eval_bc_value(val, raw, xy, field=field, kind="Dirichlet")
            g_list.append(g)

        return tf.stack(g_list, axis=0)

    def _apply_dirichlet_hard_constraint(self, raw, field, x, alpha=2.0, eps=1e-6):
        info = self.dir_cache[field]
        dist_flat = info["dist_flat"]

        if dist_flat is None:
            return raw

        n_dir = len(info["boundary_ids"])


        if self.training_mode:
            tf.debugging.assert_equal(
                tf.shape(x)[0], tf.shape(self.xy_ref)[0],
                message="training inputs must have the same number of points as xy_ref"
            )
            d = tf.cast(dist_flat, raw.dtype)

        else:
            # Post-processing often evaluates exactly on xy_ref.
            # In that case, do not call eval_cached_field_on_points(),
            # because it builds an O(N_query * N_ref) distance matrix.
            same_num_points = (
                    x.shape.rank == 2
                    and self.xy_ref.shape.rank == 2
                    and x.shape[0] is not None
                    and self.xy_ref.shape[0] is not None
                    and x.shape[0] == self.xy_ref.shape[0]
            )

            use_cached_ref = False
            if same_num_points:
                try:
                    max_diff = tf.reduce_max(
                        tf.abs(tf.cast(x, self.xy_ref.dtype) - self.xy_ref)
                    )
                    use_cached_ref = bool(
                        (max_diff < tf.cast(1e-12, max_diff.dtype)).numpy()
                    )
                except Exception:
                    use_cached_ref = False

            if use_cached_ref:
                d = tf.cast(dist_flat, raw.dtype)
            else:
                d_list = [
                    tf.cast(self.eval_cached_field_on_points(dist_flat[i], x), raw.dtype)
                    for i in range(n_dir)
                ]
                d = tf.stack(d_list, axis=0)

        g_stack = self._get_dirichlet_stack(field, raw, x)  # [n_dir, B, N]

        if n_dir == 1:
            g = g_stack[0]
            return g + d[0][tf.newaxis, :] * raw

        P_list = []
        for i in range(n_dir):
            others = [d[j] for j in range(n_dir) if j != i]
            Pi = tf.reduce_prod(tf.stack(others, axis=0), axis=0)
            P_list.append(Pi)

        P = tf.stack(P_list, axis=0)
        denom = tf.reduce_sum(P, axis=0, keepdims=True) + tf.cast(eps, raw.dtype)
        s = P / denom

        bc_mix = tf.reduce_sum(s[:, tf.newaxis, :] * g_stack, axis=0)

        c = tf.cast(float(n_dir ** n_dir), raw.dtype)
        w = c * tf.reduce_prod(s, axis=0)
        w = tf.clip_by_value(w, 0.0, 1.0)
        w_alpha = tf.pow(w, tf.cast(alpha, raw.dtype))

        return (1.0 - w_alpha)[tf.newaxis, :] * bc_mix + w_alpha[tf.newaxis, :] * raw

    def locate_points_in_mesh(self, xy_query, tol=1e-6):
        """
        xy_query: [nq,2]
        return:
          elem_id: [nq] int32
          lmbda  : [nq,3]
        """
        xy_query = tf.cast(xy_query, self.compute_dtype)
        xq = xy_query[:, 0]
        yq = xy_query[:, 1]

        tol = tf.cast(tol, self.compute_dtype)

        x1 = tf.gather(self.xy_ref[:, 0], self.i1)[None, :]
        y1 = tf.gather(self.xy_ref[:, 1], self.i1)[None, :]
        x2 = tf.gather(self.xy_ref[:, 0], self.i2)[None, :]
        y2 = tf.gather(self.xy_ref[:, 1], self.i2)[None, :]
        x3 = tf.gather(self.xy_ref[:, 0], self.i3)[None, :]
        y3 = tf.gather(self.xy_ref[:, 1], self.i3)[None, :]

        den = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
        den = tf.where(tf.abs(den) > tol, den, tf.ones_like(den))

        l1 = ((y2 - y3) * (xq[:, None] - x3) + (x3 - x2) * (yq[:, None] - y3)) / den
        l2 = ((y3 - y1) * (xq[:, None] - x3) + (x1 - x3) * (yq[:, None] - y3)) / den
        l3 = 1.0 - l1 - l2

        inside = (l1 >= -tol) & (l2 >= -tol) & (l3 >= -tol)

        found = tf.reduce_any(inside, axis=1)
        tf.debugging.assert_equal(
            tf.reduce_all(found), True,
            message="Some query points are outside the mesh."
        )

        elem_id = tf.argmax(tf.cast(inside, tf.int32), axis=1, output_type=tf.int32)

        idx = tf.stack([tf.range(tf.shape(xq)[0], dtype=tf.int32), elem_id], axis=1)
        l1q = tf.gather_nd(l1, idx)
        l2q = tf.gather_nd(l2, idx)
        l3q = tf.gather_nd(l3, idx)

        lmbda = tf.stack([l1q, l2q, l3q], axis=1)
        return elem_id, lmbda

    def interpolate_nodal_field(self, F_flat, elem_id, lmbda):
        """
        F_flat : [N_ref]
        elem_id: [nq]
        lmbda  : [nq,3]
        return : [nq]
        """
        n1 = tf.gather(self.i1, elem_id)
        n2 = tf.gather(self.i2, elem_id)
        n3 = tf.gather(self.i3, elem_id)

        f1 = tf.gather(F_flat, n1)
        f2 = tf.gather(F_flat, n2)
        f3 = tf.gather(F_flat, n3)

        return lmbda[:, 0] * f1 + lmbda[:, 1] * f2 + lmbda[:, 2] * f3

    def eval_cached_field_on_points(self, F_flat, x_query, tol=1e-6):
        """
        F_flat : [N_ref]
        x_query: [nq, 2]
        return : [nq]

        """
        x_query = tf.cast(x_query, self.compute_dtype)  # [nq, 2]
        F_flat = tf.cast(F_flat, self.compute_dtype)  # [N_ref]
        xy_ref = tf.cast(self.xy_ref, self.compute_dtype)  # [N_ref, 2]
        tol = tf.cast(tol, self.compute_dtype)

        nq = tf.shape(x_query)[0]

        # -------------------------------------------------

        #    diff: [nq, N_ref, 2]
        # -------------------------------------------------
        diff = tf.abs(x_query[:, None, :] - xy_ref[None, :, :])
        point_match = tf.reduce_all(diff < tol, axis=-1)  # [nq, N_ref]

        is_node = tf.reduce_any(point_match, axis=1)  # [nq]
        node_id = tf.argmax(
            tf.cast(point_match, tf.int32),
            axis=1,
            output_type=tf.int32
        )  # [nq]


        out = tf.zeros([nq], dtype=self.compute_dtype)

        # -------------------------------------------------

        # -------------------------------------------------
        node_idx = tf.cast(tf.where(is_node)[:, 0], tf.int32)  # [m1]
        node_vals = tf.gather(F_flat, tf.gather(node_id, node_idx))

        out = tf.tensor_scatter_nd_update(
            out,
            tf.expand_dims(node_idx, axis=1),
            node_vals
        )

        # -------------------------------------------------

        # -------------------------------------------------
        interp_idx = tf.cast(tf.where(~is_node)[:, 0], tf.int32)  # [m2]

        def interp_fn():
            x_interp = tf.gather(x_query, interp_idx)  # [m2, 2]
            elem_id, lmbda = self.locate_points_in_mesh(x_interp, tol=tol)
            interp_vals = self.interpolate_nodal_field(F_flat, elem_id, lmbda)

            return tf.tensor_scatter_nd_update(
                out,
                tf.expand_dims(interp_idx, axis=1),
                interp_vals
            )

        def no_interp_fn():
            return out

        out = tf.cond(tf.size(interp_idx) > 0, interp_fn, no_interp_fn)
        return out

class ONetDP(ONet):
    """Elasto-plastic network with vector displacement and scalar xi fields."""
    output_fields = ("u", "v", "xi")
    def call(self, x, var_bc_new):
        self.update_bc_cache_values(var_bc_new)
        trunk_features = self.trunk_uvxi(x)
        displacement = self.head_displacement(trunk_features)
        xi_raw = self.head_xi(trunk_features)
        tf.debugging.assert_equal(
            tf.shape(displacement)[-1],
            self.dimension,
            message="Displacement output size must equal dimension.",
        )

        u = displacement[:, 0][tf.newaxis, :]
        v = displacement[:, 1][tf.newaxis, :]
        epenl_raw = tf.transpose(xi_raw[:, :1])
        beta = tf.cast(1e-3, epenl_raw.dtype)
        hard = tf.nn.relu(epenl_raw)
        leaky = tf.where(epenl_raw >= 0.0, epenl_raw, beta * epenl_raw)
        epenl = leaky + tf.stop_gradient(hard - leaky)
        var_out_u = self._apply_dirichlet_hard_constraint(u, field="u", x=x)
        var_out_v = self._apply_dirichlet_hard_constraint(v, field="v", x=x)
        return [var_out_u, var_out_v, epenl]


def line_xi(node_pairs, xx, yy, eps=0.):
    # choose one dtype from inputs
    dtype = xx.dtype
    eps = tf.cast(eps, dtype)
    node_pairs = tf.cast(node_pairs, dtype)

    xx = tf.tile(tf.expand_dims(xx, 0), [tf.shape(node_pairs)[0], 1])
    yy = tf.tile(tf.expand_dims(yy, 0), [tf.shape(node_pairs)[0], 1])
    x1, x2 = node_pairs[:, 0], node_pairs[:, 1]
    L  = tf.sqrt(tf.square(x2[:, 0:1] - x1[:, 0:1]) + tf.square(x2[:, 1:2] - x1[:, 1:2]))
    xc = (x1 + x2) / tf.cast(2.0, dtype)
    f  = ((xx - x1[:, 0:1]) * (x2[:, 1:2] - x1[:, 1:2]) - (yy - x1[:, 1:2]) * (x2[:, 0:1] - x1[:, 0:1])) / L
    t  = (tf.square(L / tf.cast(2.0, dtype)) -
          (tf.square(xx - xc[:, 0:1]) + tf.square(yy - xc[:, 1:2]))) / L
    xi = tf.sqrt(tf.square(f) + tf.square((tf.sqrt(tf.square(t) + tf.pow(f, 4) + eps) - t + eps) / tf.cast(2.0, dtype)))
    return 1 - tf.exp(-xi)


def _boundary_type(boundary):
    """Return normalized boundary shape name: line, circle, polyline, etc."""
    if isinstance(boundary, dict):
        return str(boundary.get("type", boundary.get("shape", "line"))).strip().lower()
    if _is_line_pair(boundary):
        return "line"
    return "polyline"


def _boundary_geometry(boundary):
    """
    Extract the actual geometry from a tagged boundary object.

    Supported tagged format used by init_bc():
        {"type": "line", "index": i, "geometry": [[x0,y0],[x1,y1]]}
        {"type": "circle", "index": i, "geometry": {"center":..., "radius":...}}

    Legacy untagged line/circle/polyline objects are also accepted.
    """
    if isinstance(boundary, dict):
        if "geometry" in boundary:
            geom = boundary["geometry"]
            if isinstance(geom, dict):
                merged = dict(geom)
                merged.setdefault("type", _boundary_type(boundary))
                if "index" in boundary:
                    merged.setdefault("index", boundary["index"])
                if "name" in boundary:
                    merged.setdefault("name", boundary["name"])
                return merged
            return geom
        if "pair" in boundary:
            return boundary["pair"]
        if "segment" in boundary:
            return boundary["segment"]
        if "segments" in boundary or "pairs" in boundary:
            return boundary
        if "center" in boundary and "radius" in boundary:
            return boundary
    return boundary


def make_boundary_entry(boundary_groups, shape, index):
    """Create one tagged BC boundary entry from boundary_groups[shape][index]."""
    shape = str(shape).strip().lower()
    geometry = boundary_groups[shape][index]
    return {
        "type": shape,
        "index": int(index),
        "geometry": geometry,
    }


def flatten_boundary_groups(boundary_groups):
    """
    Convert grouped boundaries to a flat tagged list, preserving line first.

    This makes the old line ids unchanged when the dict is ordered as
    {"line": ..., "circle": ...}, while still including circular boundaries
    in boundary quadrature packs for Natural/Traction terms.
    """
    if not isinstance(boundary_groups, dict):
        return list(boundary_groups)

    keys = []
    if "line" in boundary_groups:
        keys.append("line")
    keys += [k for k in boundary_groups.keys() if k != "line"]

    out = []
    for shape in keys:
        for i in range(len(boundary_groups[shape])):
            out.append(make_boundary_entry(boundary_groups, shape, i))
    return out


def _circle_dict(circle):
    """Return a circle dictionary from tagged or untagged circle boundary."""
    if isinstance(circle, dict) and "geometry" in circle and isinstance(circle["geometry"], dict):
        geom = dict(circle["geometry"])
        geom.setdefault("type", _boundary_type(circle))
        return geom
    if isinstance(circle, dict):
        return circle
    raise ValueError("Circle boundary must be a dictionary.")


def circle_xi(circle, xx, yy, eps=0.):
    """
    Approximate distance function for a circular boundary, following the
    first-order normalized ADF form used in the paper:

        xi_s(x) = (R^2 - ||x - x_c||^2) / (2R).

    For hard Dirichlet enforcement we need a non-negative multiplier before
    applying 1-exp(-xi). By default, the absolute value is used so the same
    function works for both outer circular boundaries and inner circular holes.
    Set {"signed": True} in the circle boundary dictionary if the signed ADF is
    explicitly desired.
    """
    circle = _circle_dict(circle)
    dtype = xx.dtype
    eps = tf.cast(eps, dtype)

    center = circle.get("center", circle.get("xc", None))
    radius = circle.get("radius", circle.get("R", None))
    if center is None or radius is None:
        raise ValueError("Circle boundary must provide 'center' and 'radius'.")

    center = tf.cast(tf.convert_to_tensor(center), dtype)
    radius = tf.cast(radius, dtype)
    radius = tf.maximum(radius, tf.cast(eps, dtype))

    dx = xx - center[0]
    dy = yy - center[1]
    signed_xi = (tf.square(radius) - tf.square(dx) - tf.square(dy)) / (tf.cast(2.0, dtype) * radius)

    if bool(circle.get("signed", False)):
        xi = signed_xi
    else:
        xi = tf.sqrt(tf.square(signed_xi) + eps)

    return 1.0 - tf.exp(-xi)


def _is_line_pair(boundary):
    try:
        arr = np.asarray(boundary, dtype=np.float64)
        return arr.shape == (2, 2)
    except Exception:
        return False


def _line_pair_from_boundary(boundary):
    btype = _boundary_type(boundary)
    geom = _boundary_geometry(boundary)
    if isinstance(geom, dict):
        pair = geom.get("pair", geom.get("segment", None))
        if pair is None and btype == "line" and _is_line_pair(geom):
            pair = geom
        if pair is None:
            raise ValueError(f"Line boundary must provide pair/segment: {boundary!r}")
        return pair
    if not _is_line_pair(geom):
        raise ValueError(f"Line boundary must be a 2x2 endpoint pair, got: {boundary!r}")
    return geom


def _combine_adf_values(xi_values, eps=0.):
    """Combine multiple ADF values using the same R-equivalence logic as xi_fn."""
    dtype = xi_values.dtype
    eps = tf.cast(eps, dtype)
    m = tf.cast(2.0, dtype)
    upper_bound = tf.pow(tf.cast(tf.shape(xi_values)[0], dtype), -1.0 / m)
    xi = 1.0 / tf.pow(
        tf.reduce_sum(1.0 / (tf.pow(xi_values, m) + eps), axis=0),
        1.0 / m,
    ) / upper_bound
    return xi


def boundary_adf(boundaries, xx, yy, eps=0.):
    """
    Build one ADF row per tagged boundary item.

    Supported boundary formats:
      1) tagged line:   {"type":"line", "index":i, "geometry": [[x0,y0],[x1,y1]]}
      2) tagged circle: {"type":"circle", "index":i, "geometry": {"center":..., "radius":...}}
      3) legacy straight segment: [[x0, y0], [x1, y1]]
      4) polyline/line_group: {"type":"polyline", "segments": [segment0, ...]}

    A polyline is treated as one boundary group, and its segment distances are
    combined by the same product/sum R-function logic used in xi_fn().
    """
    if isinstance(boundaries, dict) or not isinstance(boundaries, (list, tuple)):
        boundaries = [boundaries]

    d_rows = []
    for boundary in boundaries:
        btype = _boundary_type(boundary)
        geom = _boundary_geometry(boundary)

        if btype == "circle":
            d_rows.append(circle_xi(boundary, xx, yy, eps=eps))
        elif btype in ("polyline", "line_group", "segments"):
            segments = None
            if isinstance(geom, dict):
                segments = geom.get("segments", geom.get("pairs", None))
            if segments is None:
                segments = geom
            seg_xi = line_xi(tf.constant(segments, dtype=xx.dtype), xx, yy, eps=eps)
            d_rows.append(_combine_adf_values(seg_xi, eps=eps))
        elif btype == "line":
            pair = _line_pair_from_boundary(boundary)
            d_rows.append(line_xi(tf.constant([pair], dtype=xx.dtype), xx, yy, eps=eps)[0])
        elif _is_line_pair(geom):
            d_rows.append(line_xi(tf.constant([geom], dtype=xx.dtype), xx, yy, eps=eps)[0])
        else:
            # Treat a list of line segments as one grouped polyline boundary.
            seg_xi = line_xi(tf.constant(geom, dtype=xx.dtype), xx, yy, eps=eps)
            d_rows.append(_combine_adf_values(seg_xi, eps=eps))

    return tf.stack(d_rows, axis=0)

class CombinedNet(tf.keras.Model):
    def __init__(self, onet, xy, nu, l0, E, scale_L, scale_ep,
                 plain_problem_type, dp_alpha=None, dp_beta=None,
                 k_peak=None, k_res=None, kappa_s=None, H_nl=None,
                 plastic_model="DP", mc_friction_angle=None,
                 mc_dilation_angle=None, c0=None, hb_params=None,
                 hardening_cfg=None, scale_stress=None, **kwargs):
        super().__init__(**kwargs)
        self.onet = onet
        self.xy = xy
        self.nu = nu
        self.l0 = l0
        def ensure_material_field(val, N, dtype=float_accu):
            val = tf.convert_to_tensor(val, dtype=dtype)
            rank = len(val.shape)
            if rank == 0:
                val = tf.fill([1, N], val)
            elif rank == 1:
                val = val[None, :]
            elif rank == 2:
                pass
            else:
                raise ValueError(f"Unsupported shape: {val.shape}")
            return val
        N = xy.shape[0]
        self.E = ensure_material_field(E, N)

        self.E_gp = None

        self.scale_L = scale_L
        self.scale_ep = scale_ep
        self.plain_problem_type = plain_problem_type
        self.dp_alpha = dp_alpha
        self.dp_beta = dp_beta
        self.k_peak = k_peak
        self.k_res = k_res
        self.kappa_s = kappa_s
        self.H_nl = H_nl
        self.plastic_model = self._canonical_plastic_model(plastic_model)
        self.mc_friction_angle = mc_friction_angle
        self.mc_dilation_angle = mc_dilation_angle
        self.c0 = c0
        self.hb_params = hb_params
        self.hardening_cfg = hardening_cfg if isinstance(hardening_cfg, dict) else {}
        self.scale_stress = float(scale_stress) if scale_stress is not None else 1.0
        kin_cfg = self.hardening_cfg.get("kinematic", {})
        kin_model = kin_cfg.get("model", None) if isinstance(kin_cfg, dict) else None
        self.kinematic_hardening_model = self._canonical_kinematic_model(kin_model)
        self.plot_flag = 1

        self.i1 = onet.i1
        self.i2 = onet.i2
        self.i3 = onet.i3
        self.area = onet.area
        self.dNdx = onet.dNdx
        self.dNdy = onet.dNdy
        self.lmbdas = onet.lmbdas
        self.w_ref = onet.w_ref
        self.xy_gp = onet.xy_gp

        self.boundary_edges = self.extract_boundary_edges()  # [n_be, 2]
        self.ordered_boundary_nodes_cache = self.build_ordered_boundary_nodes_cache()
        self.boundary_quadrature_cache = self.build_boundary_quadrature_cache()
        self.global_boundary_pack = self.build_global_boundary_pack(rule="1")

    @staticmethod
    def _canonical_plastic_model(model):
        model = str(model or "DP").strip().lower()
        aliases = {
            "dp": "DP",
            "drucker_prager": "DP",
            "drucker-prager": "DP",
            "mc": "MC",
            "mohr_coulomb": "MC",
            "mohr-coulomb": "MC",
            "hb": "HB",
            "hoek_brown": "HB",
            "hoek-brown": "HB",
        }
        if model not in aliases:
            raise ValueError(
                f"Unknown plastic_model={model!r}. Use 'DP', 'MC', or reserved 'HB'."
            )
        return aliases[model]

    @staticmethod
    def _canonical_kinematic_model(model):
        if model is None or str(model).strip().lower() in ("", "none", "off"):
            return None
        model = str(model).strip().lower()
        if model not in ("linear_prager", "linear-prager", "prager"):
            raise ValueError(
                f"Unknown kinematic hardening model={model!r}. "
                "Currently supported: None or 'linear_prager'."
            )
        return "linear_prager"

    def _hardening_callable(self, family, key):
        cfg = self.hardening_cfg.get(family, {})
        return cfg.get(key, None) if isinstance(cfg, dict) else None

    def _isotropic_strength_and_slope(self, xi, kappa, fallback_value, fallback_slope=0.0):
        """Evaluate a pointwise physical-unit hardening law and its d/dkappa slope.

        The case callable receives physical strains ``(xi_p, kappa_p)`` and
        returns a physical stress. Its optional ``tangent`` returns Pa. Values
        are converted here to the dimensionless stress/strain convention used
        by the local return mapping.
        """
        dtype = kappa.dtype
        law = self._hardening_callable("isotropic", "law")
        tangent = self._hardening_callable("isotropic", "tangent")
        if not callable(law):
            return tf.cast(fallback_value, dtype), tf.cast(fallback_slope, dtype)

        strain_scale = tf.cast(self.scale_ep, dtype)
        stress_scale = tf.cast(self.scale_stress, dtype)
        xi_phys = tf.cast(xi, dtype) * strain_scale
        kappa_phys = tf.cast(kappa, dtype) * strain_scale
        value = tf.cast(law(xi_phys, kappa_phys), dtype) / stress_scale
        if callable(tangent):
            slope_phys = tf.cast(tangent(xi_phys, kappa_phys), dtype)
            slope = slope_phys * strain_scale / stress_scale
        else:
            with tf.GradientTape() as tape:
                tape.watch(kappa_phys)
                value_phys = tf.cast(law(xi_phys, kappa_phys), dtype)
            slope_phys = tape.gradient(
                tf.reduce_sum(value_phys), kappa_phys,
                unconnected_gradients=tf.UnconnectedGradients.ZERO,
            )
            slope = slope_phys * strain_scale / stress_scale
        return value, slope

    def _kinematic_modulus(self, xi, kappa):
        """Return C_kin* = C_kin physical * scale_ep / scale_stress."""
        if self.kinematic_hardening_model is None:
            return tf.zeros_like(kappa)
        modulus = self._hardening_callable("kinematic", "modulus")
        if modulus is None:
            raise ValueError(
                "linear_prager requires hardening_cfg['kinematic']['modulus']."
            )
        dtype = kappa.dtype
        strain_scale = tf.cast(self.scale_ep, dtype)
        stress_scale = tf.cast(self.scale_stress, dtype)
        xi_phys = tf.cast(xi, dtype) * strain_scale
        kappa_phys = tf.cast(kappa, dtype) * strain_scale
        value_phys = modulus(xi_phys, kappa_phys) if callable(modulus) else modulus
        return tf.cast(value_phys, dtype) * strain_scale / stress_scale

    def _get_mechanical_coefficients_at_gps(self, xi):
        xi_gp = self.onet.interpolate_at_gps([xi])[..., 0]

        if self.E_gp is None:
            la = self.E * self.nu / ((1 + self.nu) * (1 - 2 * self.nu))
            miu = self.E / (2 * (1 + self.nu))
            vals_gp = self.onet.interpolate_at_gps([miu, la])
            miu_gp = vals_gp[..., 0]
            la_gp = vals_gp[..., 1]
        else:
            E_gp = tf.cast(self.E_gp, xi_gp.dtype)
            if E_gp.shape.rank == 4:
                E_gp = tf.squeeze(E_gp, axis=-1)
            if E_gp.shape.rank == 3 and E_gp.shape[0] == 1:
                E_gp = tf.broadcast_to(E_gp, tf.shape(xi_gp))
            miu_gp = E_gp / (2 * (1 + self.nu))
            la_gp = E_gp * self.nu / ((1 + self.nu) * (1 - 2 * self.nu))
        return xi_gp, miu_gp, la_gp

    def call(self, xy, var_bc_new,
             eps_p_prev, kappa_prev, backstress_prev):
        U, V, xi = self.onet(xy, var_bc_new=var_bc_new)
        U = tf.cast(U, float_accu)
        V = tf.cast(V, float_accu)
        xi = tf.cast(xi, float_accu)

        def expand_gp(field):
            n_gp = tf.shape(self.xy_gp)[1]
            return field[:, :, None] + tf.zeros(
                [tf.shape(field)[0], tf.shape(field)[1], n_gp],
                dtype=field.dtype,
            )

        ux, uy = self.onet.fe_node_gradients(U)
        vx, vy = self.onet.fe_node_gradients(V)
        xi_x, xi_y = self.onet.fe_node_gradients(xi)
        exx_gp = expand_gp(ux)
        eyy_gp = expand_gp(vy)
        exy_gp = 0.5 * expand_gp(uy + vx)
        xi_x_gp = expand_gp(xi_x)
        xi_y_gp = expand_gp(xi_y)
        xi_gp, mu_gp, la_gp = self._get_mechanical_coefficients_at_gps(xi)
        eps_gp = self.build_eps_3d(exx_gp, eyy_gp, exy_gp)

        eps_p_prev = tf.cast(eps_p_prev, eps_gp.dtype)
        kappa_prev = tf.cast(kappa_prev, eps_gp.dtype)
        backstress_prev = tf.cast(backstress_prev, eps_gp.dtype)
        eps_p_new, kappa_new, backstress_new, return_info = self.plastic_return_mapping(
            eps_gp, eps_p_prev, kappa_prev, backstress_prev,
            mu_gp, la_gp, epenl_gp=xi_gp,
        )

        eps_e = eps_gp - tf.stop_gradient(eps_p_new)
        shape = tf.shape(kappa_new)
        identity = tf.broadcast_to(
            tf.eye(3, dtype=eps_gp.dtype), tf.concat([shape, [3, 3]], axis=0)
        )
        trace_e = tf.linalg.trace(eps_e)
        eps_dev = eps_e - (trace_e / 3.0)[..., None, None] * identity
        bulk_gp = la_gp + (2.0 / 3.0) * mu_gp
        elastic_density = (
            mu_gp * tf.reduce_sum(eps_dev * eps_dev, axis=[-2, -1])
            + 0.5 * bulk_gp * trace_e ** 2
        )

        H_nl = tf.cast(self.H_nl, eps_gp.dtype)
        local_density = 0.5 * H_nl * (tf.stop_gradient(kappa_new) - xi_gp) ** 2
        gradient_density = 0.5 * H_nl * self.l0 ** 2 * (
            xi_x_gp ** 2 + xi_y_gp ** 2
        )
        E_elastic = tf.reduce_mean(
            tf.reduce_sum(elastic_density * self.w_ref, axis=[1, 2])
        )
        E_xi = tf.reduce_mean(
            tf.reduce_sum(
                (local_density + gradient_density) * self.w_ref, axis=[1, 2]
            )
        )

        W_trac = tf.reduce_sum(U * 0.0 + V * 0.0)
        if self.onet.traction_cache and self.onet.traction_cache["boundary_ids"]:
            W_trac = self.compute_W_trac_callable_batched(
                U, V, self.onet.traction_cache
            )

        result = {
            "E_elastic": E_elastic,
            "E_xi": E_xi,
            "W_trac": W_trac,
            "kappa_new": kappa_new,
            "eps_p_new": eps_p_new,
            "backstress_new": backstress_new,
        }
        result.update(return_info)
        return result

    def pair_to_key(self, pair, ndigits=12):
        """
        Build a stable key for either legacy line pairs or tagged boundaries.
        Tagged keys preserve the shape label, so line[0] and circle[0] never
        collide even if their coordinates happen to overlap numerically.
        """
        if isinstance(pair, dict):
            btype = _boundary_type(pair)
            geom = _boundary_geometry(pair)
            if btype == "circle":
                c = np.asarray(geom.get("center", geom.get("xc")), dtype=np.float64)
                r = float(geom.get("radius", geom.get("R")))
                return ("circle", tuple(np.round(c, ndigits)), round(r, ndigits))
            if btype == "line":
                pair = _line_pair_from_boundary(pair)
            else:
                return (btype, repr(geom))

        p0 = tuple(np.round(np.asarray(pair[0], dtype=np.float64), ndigits))
        p1 = tuple(np.round(np.asarray(pair[1], dtype=np.float64), ndigits))
        return ("line", p0, p1)

    def build_ordered_boundary_nodes_cache(self):
        """
        line: open chain; circle: closed chain with start node repeated at the end.
        """
        from collections import defaultdict

        cache = {}

        for pair in self.onet.boundary_pairs:
            key = self.pair_to_key(pair)

            edge_nodes = self.get_edges_on_boundary_pair(pair)  # [n_edge, 2]
            edge_np = edge_nodes.numpy()

            if edge_np.shape[0] == 0:
                cache[key] = tf.constant([], dtype=tf.int32)
                continue

            adj = defaultdict(list)
            for a, b in edge_np:
                a = int(a)
                b = int(b)
                adj[a].append(b)
                adj[b].append(a)

            ends = [nid for nid, nbrs in adj.items() if len(nbrs) == 1]
            btype = _boundary_type(pair)
            closed_loop = (btype == "circle") or (len(ends) == 0)

            if closed_loop:
                # Closed chain: every node should have degree 2. Start from the
                # smallest node id for deterministic ordering and append it once
                # again at the end so the final arc/segment is integrated.
                start = min(adj.keys())
                ordered = [start]
                prev = -1
                cur = start
                while True:
                    nxts = [n for n in adj[cur] if n != prev]
                    if len(nxts) == 0:
                        break
                    # Deterministic choice at the first node of a closed loop.
                    nxt = min(nxts) if prev < 0 else nxts[0]
                    if nxt == start:
                        ordered.append(start)
                        break
                    if nxt in ordered:
                        raise ValueError(f"Boundary chain is self-intersecting or scenarioed for boundary={pair}")
                    ordered.append(nxt)
                    prev, cur = cur, nxt
                cache[key] = tf.constant(ordered, dtype=tf.int32)
                continue

            # Open chain: should have two endpoints.
            if len(ends) != 2:
                raise ValueError(f"Boundary edges do not form an open chain for boundary={pair}")

            xy_ref_np = self.onet.xy_ref.numpy()
            if _boundary_type(pair) == "line":
                p0 = np.array(_line_pair_from_boundary(pair)[0], dtype=np.float64)
                d0 = np.linalg.norm(xy_ref_np[ends[0]] - p0)
                d1 = np.linalg.norm(xy_ref_np[ends[1]] - p0)
                start = ends[0] if d0 <= d1 else ends[1]
            else:
                start = min(ends)

            ordered = [start]
            prev = -1
            cur = start

            while True:
                nxts = [n for n in adj[cur] if n != prev]
                if len(nxts) == 0:
                    break
                if len(nxts) > 1:
                    raise ValueError(f"Boundary chain is scenarioed for boundary={pair}")
                nxt = nxts[0]
                ordered.append(nxt)
                prev, cur = cur, nxt

            cache[key] = tf.constant(ordered, dtype=tf.int32)

        return cache

    def get_ordered_boundary_nodes_on_pair(self, pair):
        """
        """
        key = self.pair_to_key(pair)
        if key not in self.ordered_boundary_nodes_cache:
            raise KeyError(f"Boundary pair not found in cache: {pair}")
        return self.ordered_boundary_nodes_cache[key]

    def compute_W_trac_callable_batched(self, U_all, V_all, cache, rule="1"):
        """
        U_all, V_all: [B, N]
        """
        pack = self.global_boundary_pack_dict[str(rule)] if hasattr(self,
                                                                    "global_boundary_pack_dict") else self.global_boundary_pack
        B = tf.shape(U_all)[0]

        if pack["n_pair"] == 0:
            return tf.cast(0.0, float_accu)

        pair_node_ids = pack["pair_node_ids"]  # [P, Nmax]
        pair_node_mask = pack["pair_node_mask"]  # [P, Nmax]
        pair_tail_idx = pack["pair_tail_idx"]  # [P, Tmax]
        pair_tail_w = pack["pair_tail_w"]  # [P, Tmax]
        pair_tail_mask = pack["pair_tail_mask"]  # [P, Tmax]
        global_block_local_idx = pack["global_block_local_idx"]  # [Nb, k]
        global_block_w = pack["global_block_w"]  # [Nb, k]
        global_block_pair_id = pack["global_block_pair_id"]  # [Nb]

        U_pair = tf.gather(U_all, pair_node_ids, axis=1)  # [B, P, Nmax]
        V_pair = tf.gather(V_all, pair_node_ids, axis=1)  # [B, P, Nmax]
        xy_pair = tf.gather(self.onet.xy_ref, pair_node_ids)  # [P, Nmax, 2]


        pair_to_cache = {self.pair_to_key(pair): i for i, pair in enumerate(cache["pairs"])}

        tx_list = []
        ty_list = []
        for pid, pair in enumerate(self.onet.boundary_pairs):
            key = self.pair_to_key(pair)

            U_i = U_pair[:, pid, :]  # [B, Nmax]
            V_i = V_pair[:, pid, :]
            xy_i = xy_pair[pid, :, :]  # [Nmax, 2]

            if key not in pair_to_cache:
                tx_i = tf.zeros_like(U_i)
                ty_i = tf.zeros_like(V_i)
            else:
                cid = pair_to_cache[key]
                tx_val, ty_val = cache["values"][cid]
                tx_i = self.onet._eval_bc_value(tx_val, U_i, xy_i, field="u", kind="Traction") if tx_val is not None else tf.zeros_like(U_i)
                ty_i = self.onet._eval_bc_value(ty_val, V_i, xy_i, field="v", kind="Traction") if ty_val is not None else tf.zeros_like(V_i)

            tx_list.append(tx_i)
            ty_list.append(ty_i)

        tx_pair = tf.stack(tx_list, axis=1)  # [B, P, Nmax]
        ty_pair = tf.stack(ty_list, axis=1)  # [B, P, Nmax]

        node_mask = tf.cast(pair_node_mask[tf.newaxis, :, :], float_accu)
        f_pair = (tx_pair * U_pair + ty_pair * V_pair) * node_mask  # [B, P, Nmax]

        work = tf.zeros([B], dtype=float_accu)

        # ---- full blocks ----
        if global_block_local_idx.shape[0] > 0:
            f_block_base = tf.gather(f_pair, global_block_pair_id, axis=1)  # [B, Nb, Nmax]

            # selector_blk: [Nb, k, Nmax]
            selector_blk = tf.one_hot(
                global_block_local_idx,
                depth=tf.shape(f_block_base)[-1],
                dtype=self.compute_dtype
            )

            # [B, Nb, Nmax] x [Nb, k, Nmax] -> [B, Nb, k]
            f_blk = tf.einsum('bpn,pkn->bpk', tf.cast(f_block_base, self.compute_dtype), selector_blk)

            work_blk = tf.reduce_sum(
                f_blk * global_block_w[tf.newaxis, :, :],
                axis=-1
            )  # [B, Nb]

            work = work + tf.cast(tf.reduce_sum(work_blk, axis=1), float_accu)

        # ---- tails ----
        if pair_tail_idx.shape.rank == 2 and pair_tail_idx.shape[1] > 0:
            # selector_tail: [P, Tmax, Nmax]
            selector_tail = tf.one_hot(
                pair_tail_idx,
                depth=tf.shape(f_pair)[-1],
                dtype=self.compute_dtype
            )

            # [B, P, Nmax] x [P, Tmax, Nmax] -> [B, P, Tmax]
            f_tail = tf.einsum('bpn,ptn->bpt', tf.cast(f_pair, self.compute_dtype), selector_tail)

            tail_mask = tf.cast(pair_tail_mask[tf.newaxis, :, :], self.compute_dtype)
            work_tail = tf.reduce_sum(
                f_tail * pair_tail_w[tf.newaxis, :, :] * tail_mask,
                axis=-1
            )  # [B, P]

            work = work + tf.cast(tf.reduce_sum(work_tail, axis=1), float_accu)

        return tf.reduce_mean(work)

    def build_eps_3d(self, exx, eyy, exy):

        if self.plain_problem_type == 'plain_strain':
            ezz = tf.zeros_like(exx)
        elif self.plain_problem_type == 'plain_stress':

            ezz = -self.nu / (1.0 - self.nu) * (exx + eyy)
        else:
            ezz = tf.zeros_like(exx)

        zero = tf.zeros_like(exx)
        eps = tf.stack([
            tf.stack([exx, exy, zero], axis=-1),
            tf.stack([exy, eyy, zero], axis=-1),
            tf.stack([zero, zero, ezz], axis=-1),
        ], axis=-2)  # (...,3,3)
        return 0.5 * (eps + tf.linalg.matrix_transpose(eps))

    @tf.function
    def _plastic_return_without_kinematic(self, eps, eps_p_prev, kappa_prev, mu, la, epenl_gp=None):
        """Dispatch a return in effective-stress space without backstress evolution."""
        if self.plastic_model == "DP":
            return self.drucker_prager_return_mapping(
                eps,
                eps_p_prev,
                kappa_prev,
                mu,
                la,
                epenl_gp=epenl_gp,
            )
        if self.plastic_model == "MC":
            return self.mohr_coulomb_return_mapping(
                eps,
                eps_p_prev,
                kappa_prev,
                mu,
                la,
                epenl_gp=epenl_gp,
            )
        if self.plastic_model == "HB":
            return self.hoek_brown_return_mapping_exact(
                eps,
                eps_p_prev,
                kappa_prev,
                mu,
                la,
                epenl_gp=epenl_gp,
            )
        raise ValueError(f"Unsupported plastic_model={self.plastic_model!r}")

    def plastic_return_mapping(self, eps, eps_p_prev, kappa_prev,
                               backstress_prev, mu, la, epenl_gp=None):
        """Local return with optional linear Prager kinematic hardening.

        For ``linear_prager`` the existing DP/MC/HB return operates on the
        shifted stress ``eta = sigma - X``. The corresponding effective
        elastic operator is ``C_eff = C_el + (2/3) Ckin* I_sym``. Therefore
        ``mu_eff = mu + Ckin*/3`` and ``lambda_eff = lambda`` (equivalently
        ``K_eff = K + 2 Ckin*/9``). This incorporates COMSOL's linear Prager
        rule

            dX = (2/3) Ckin* d eps_p

        for the complete plastic-strain tensor in every surface/edge/apex
        equation. Retaining the volumetric part is essential for
        pressure-dependent, non-associated DP/MC/HB plasticity.
        """
        dtype = eps.dtype
        backstress_prev = tf.cast(backstress_prev, dtype)
        backstress_prev = tf.cast(0.5, dtype) * (
            backstress_prev + tf.linalg.matrix_transpose(backstress_prev)
        )
        I = tf.eye(3, dtype=dtype)
        I = tf.broadcast_to(I, tf.concat([tf.shape(kappa_prev), [3, 3]], axis=0))

        if self.kinematic_hardening_model is None:
            eps_p_new, kappa_new, info = self._plastic_return_without_kinematic(
                eps, eps_p_prev, kappa_prev, mu, la, epenl_gp=epenl_gp
            )
            if isinstance(info, dict):
                info["backstress_new"] = backstress_prev
                info["kinematic_model"] = tf.constant("none")
            return eps_p_new, kappa_new, backstress_prev, info

        xi = kappa_prev if epenl_gp is None else tf.stop_gradient(tf.cast(epenl_gp, dtype))
        ckin = self._kinematic_modulus(xi, kappa_prev)
        mu_eff = mu + ckin / tf.cast(3.0, dtype)
        la_eff = la

        sigma_trial = self._elastic_stress_from_strain_like(
            eps - eps_p_prev, mu, la, I
        )
        eta_trial = sigma_trial - backstress_prev
        pseudo_eps = eps_p_prev + self._elastic_strain_from_stress_like(
            eta_trial, mu_eff, la_eff, I
        )
        eps_p_new, kappa_new, info = self._plastic_return_without_kinematic(
            pseudo_eps, eps_p_prev, kappa_prev,
            mu_eff, la_eff, epenl_gp=epenl_gp,
        )

        deps_p = tf.cast(0.5, dtype) * (
            eps_p_new - eps_p_prev
            + tf.linalg.matrix_transpose(eps_p_new - eps_p_prev)
        )
        backstress_trial = backstress_prev + (
            tf.cast(2.0 / 3.0, dtype)
            * ckin[..., None, None]
            * deps_p
        )
        yielded = kappa_new > kappa_prev
        backstress_new = tf.where(
            yielded[..., None, None], backstress_trial, backstress_prev
        )
        if isinstance(info, dict):
            info["backstress_new"] = backstress_new
            info["kinematic_modulus"] = ckin
            info["kinematic_model"] = tf.constant("linear_prager")
        return eps_p_new, kappa_new, backstress_new, info

    def _elastic_stress_from_strain_like(self, strain_like, mu, la, I):
        """C:A for isotropic elasticity under the same plane-strain embedding."""
        dtype = strain_like.dtype
        K = la + tf.cast(2.0 / 3.0, dtype) * mu
        tr = tf.linalg.trace(strain_like)
        dev = strain_like - (tr / tf.cast(3.0, dtype))[..., None, None] * I
        return (
            tf.cast(2.0, dtype) * mu[..., None, None] * dev
            + K[..., None, None] * tr[..., None, None] * I
        )

    def mohr_coulomb_return_mapping(self, eps, eps_p_prev, kappa_prev, mu, la, epenl_gp=None):
        """Exact piecewise-linear MC surface/edge/apex active-set return.

        The local scenario order mirrors the HB implementation: every yielded GP
        first returns to f13, a violated principal-stress ordering requests the
        adjacent f23/f12 edge, and only an inadmissible edge falls back to the
        hydrostatic apex. The nonlocal variable is fixed during this local
        update, so the implicit-gradient strength correction remains local and
        linear in kappa.
        """
        dtype = eps.dtype
        zero = tf.cast(0.0, dtype)
        one = tf.cast(1.0, dtype)
        tiny = tf.cast(1e-12, dtype)
        friction_angle = tf.cast(
            self.mc_friction_angle if self.mc_friction_angle is not None else 0.0,
            dtype,
        )
        dilation_angle = tf.cast(
            self.mc_dilation_angle if self.mc_dilation_angle is not None else 0.0,
            dtype,
        )
        c0 = tf.cast(self.c0 if self.c0 is not None else 0.0, dtype)

        eps = 0.5 * (eps + tf.linalg.matrix_transpose(eps))
        eps_p_prev = 0.5 * (eps_p_prev + tf.linalg.matrix_transpose(eps_p_prev))
        kappa_prev = tf.cast(kappa_prev, dtype)

        tr_shape = tf.shape(kappa_prev)
        I = tf.eye(3, dtype=dtype)
        I = tf.broadcast_to(I, tf.concat([tr_shape, [3, 3]], axis=0))

        eps_e_trial = eps - eps_p_prev
        sigma_trial = self._elastic_stress_from_strain_like(eps_e_trial, mu, la, I)

        eigvals, eigvecs = tf.linalg.eigh(0.5 * (sigma_trial + tf.linalg.matrix_transpose(sigma_trial)))
        sp3 = eigvals[..., 0]
        sp2 = eigvals[..., 1]
        sp1 = eigvals[..., 2]
        n3 = eigvecs[..., :, 0]
        n2 = eigvecs[..., :, 1]
        n1 = eigvecs[..., :, 2]
        P3 = n3[..., :, None] * n3[..., None, :]
        P2 = n2[..., :, None] * n2[..., None, :]
        P1 = n1[..., :, None] * n1[..., None, :]

        def mc_coeffs(angle):
            s = tf.sin(angle)
            c = tf.maximum(tf.cos(angle), tiny)
            a1 = (tf.cast(1.0, dtype) + s) / (tf.cast(2.0, dtype) * c)
            a3 = (-tf.cast(1.0, dtype) + s) / (tf.cast(2.0, dtype) * c)
            return a1, a3

        f_a1, f_a3 = mc_coeffs(friction_angle)
        g_a1, g_a3 = mc_coeffs(dilation_angle)

        if epenl_gp is None:
            epenl_nonlocal = kappa_prev
        else:
            epenl_nonlocal = tf.cast(epenl_gp, dtype)
        epenl_nonlocal = tf.stop_gradient(tf.maximum(epenl_nonlocal, tf.cast(0.0, dtype)))
        H_yield = tf.cast(self.H_nl if self.H_nl is not None else 0.0, dtype)
        nonlocal_mismatch_trial = kappa_prev - epenl_nonlocal
        c_trial, c_slope_trial = self._isotropic_strength_and_slope(
            epenl_nonlocal, kappa_prev, c0, 0.0
        )
        strength_trial = c_trial + H_yield * nonlocal_mismatch_trial

        def c_from_flow(q1, q2, q3):
            lp2m = la + tf.cast(2.0, dtype) * mu
            return (
                lp2m * q1 + la * q2 + la * q3,
                la * q1 + lp2m * q2 + la * q3,
                la * q1 + la * q2 + lp2m * q3,
            )

        def stress_from_principal(s1, s2, s3):
            return (
                s1[..., None, None] * P1
                + s2[..., None, None] * P2
                + s3[..., None, None] * P3
            )

        def yield_value(a, b, kappa):
            c_value, _ = self._isotropic_strength_and_slope(
                epenl_nonlocal, kappa, c0, 0.0
            )
            return (
                f_a1 * a + f_a3 * b
                - c_value - H_yield * (kappa - epenl_nonlocal)
            )

        def equivalent_kappa_from_eps_p(eps_p_candidate):
            deps_p = tf.cast(0.5, dtype) * (
                eps_p_candidate - eps_p_prev
                + tf.linalg.matrix_transpose(eps_p_candidate - eps_p_prev)
            )
            tr = tf.linalg.trace(deps_p)
            dev = deps_p - (tr / tf.cast(3.0, dtype))[..., None, None] * I
            dkappa = tf.sqrt(tf.maximum(
                tf.cast(2.0 / 3.0, dtype)
                * tf.reduce_sum(dev * dev, axis=[-2, -1]),
                zero,
            ))
            return kappa_prev + dkappa

        # project makes kappa advance with this scaled plastic multiplier.
        h_kappa = tf.cast(2.0, dtype) * tf.cos(friction_angle)
        c13 = c_from_flow(g_a1, zero, g_a3)
        c23 = c_from_flow(zero, g_a1, g_a3)
        c12 = c_from_flow(g_a1, g_a3, zero)

        f13_trial = f_a1 * sp1 + f_a3 * sp3 - strength_trial
        f23_trial = f_a1 * sp2 + f_a3 * sp3 - strength_trial
        f12_trial = f_a1 * sp1 + f_a3 * sp2 - strength_trial
        yielded = f13_trial > zero

        # Smooth f13 return. Since MC is piecewise linear, this multiplier is
        # the exact solution of the local consistency equation.
        denom13 = (
            f_a1 * c13[0] + f_a3 * c13[2]
            + c_slope_trial * h_kappa
            + H_yield * h_kappa
        )
        denom13 = tf.maximum(denom13, tiny)
        gamma13 = tf.nn.relu(f13_trial) / denom13
        s1_surface = sp1 - gamma13 * c13[0]
        s2_surface = sp2 - gamma13 * c13[1]
        s3_surface = sp3 - gamma13 * c13[2]
        kappa_surface = kappa_prev + h_kappa * gamma13
        surface_residual = tf.abs(
            yield_value(s1_surface, s3_surface, kappa_surface)
        )

        stress_scale = tf.maximum(
            tf.maximum(tf.maximum(tf.abs(sp1), tf.abs(sp2)), tf.abs(sp3)),
            tf.maximum(tf.abs(c0), one),
        )
        edge_tol_rel = tf.cast(1e-5, dtype)
        return_tol_rel = tf.cast(1e-5, dtype)
        edge_tol = edge_tol_rel * stress_scale
        return_tol = return_tol_rel * stress_scale
        upper_edge_req = tf.logical_and(
            yielded, s2_surface > s1_surface + edge_tol
        )
        lower_edge_req = tf.logical_and(
            yielded, s2_surface < s3_surface - edge_tol
        )
        edge_ambiguous = tf.logical_and(upper_edge_req, lower_edge_req)

        def solve_two_surface_edge(
            f_trial_a, f_trial_b, grad_a, grad_b, flow_a, flow_b
        ):
            def dot_grad_c(grad, cvec):
                return grad[0] * cvec[0] + grad[1] * cvec[1] + grad[2] * cvec[2]

            hard_term = (c_slope_trial + H_yield) * h_kappa
            a11 = dot_grad_c(grad_a, flow_a) + hard_term
            a12 = dot_grad_c(grad_a, flow_b) + hard_term
            a21 = dot_grad_c(grad_b, flow_a) + hard_term
            a22 = dot_grad_c(grad_b, flow_b) + hard_term
            matrix = tf.stack([
                tf.stack([a11, a12], axis=-1),
                tf.stack([a21, a22], axis=-1),
            ], axis=-2)
            rhs = tf.stack([f_trial_a, f_trial_b], axis=-1)
            matrix_scale = tf.maximum(
                tf.reduce_max(tf.abs(matrix), axis=[-2, -1]), one
            )
            eye = tf.eye(2, batch_shape=tf.shape(kappa_prev), dtype=dtype)
            matrix = matrix + (
                tf.cast(1e-9, dtype) * matrix_scale
            )[..., None, None] * eye
            gamma = tf.linalg.solve(matrix, rhs[..., None])[..., 0]
            return gamma[..., 0], gamma[..., 1]

        # sigma1=sigma2: active surfaces f13 and f23.
        gamma_u13, gamma_u23 = solve_two_surface_edge(
            f13_trial,
            f23_trial,
            (f_a1, zero, f_a3),
            (zero, f_a1, f_a3),
            c13,
            c23,
        )
        s1_upper = sp1 - gamma_u13 * c13[0] - gamma_u23 * c23[0]
        s2_upper = sp2 - gamma_u13 * c13[1] - gamma_u23 * c23[1]
        s3_upper = sp3 - gamma_u13 * c13[2] - gamma_u23 * c23[2]
        kappa_upper = kappa_prev + h_kappa * (gamma_u13 + gamma_u23)
        upper_residual = tf.maximum(
            tf.maximum(
                tf.abs(yield_value(s1_upper, s3_upper, kappa_upper)),
                tf.abs(yield_value(s2_upper, s3_upper, kappa_upper)),
            ),
            tf.abs(s1_upper - s2_upper),
        )
        upper_ok = tf.logical_and(
            tf.logical_and(gamma_u13 >= -return_tol_rel, gamma_u23 >= -return_tol_rel),
            tf.logical_and(
                upper_residual <= return_tol,
                s2_upper >= s3_upper - edge_tol,
            ),
        )

        # sigma2=sigma3: active surfaces f13 and f12.
        gamma_l13, gamma_l12 = solve_two_surface_edge(
            f13_trial,
            f12_trial,
            (f_a1, zero, f_a3),
            (f_a1, f_a3, zero),
            c13,
            c12,
        )
        s1_lower = sp1 - gamma_l13 * c13[0] - gamma_l12 * c12[0]
        s2_lower = sp2 - gamma_l13 * c13[1] - gamma_l12 * c12[1]
        s3_lower = sp3 - gamma_l13 * c13[2] - gamma_l12 * c12[2]
        kappa_lower = kappa_prev + h_kappa * (gamma_l13 + gamma_l12)
        lower_residual = tf.maximum(
            tf.maximum(
                tf.abs(yield_value(s1_lower, s3_lower, kappa_lower)),
                tf.abs(yield_value(s1_lower, s2_lower, kappa_lower)),
            ),
            tf.abs(s2_lower - s3_lower),
        )
        lower_ok = tf.logical_and(
            tf.logical_and(gamma_l13 >= -return_tol_rel, gamma_l12 >= -return_tol_rel),
            tf.logical_and(
                lower_residual <= return_tol,
                s1_lower >= s2_lower - edge_tol,
            ),
        )

        upper_failed = tf.logical_and(upper_edge_req, tf.logical_not(upper_ok))
        lower_failed = tf.logical_and(lower_edge_req, tf.logical_not(lower_ok))
        apex_return = tf.logical_and(
            yielded,
            tf.logical_or(
                edge_ambiguous,
                tf.logical_or(upper_failed, lower_failed),
            ),
        )
        upper_active = tf.logical_and(
            tf.logical_and(upper_edge_req, upper_ok), tf.logical_not(apex_return)
        )
        lower_active = tf.logical_and(
            tf.logical_and(lower_edge_req, lower_ok), tf.logical_not(apex_return)
        )
        surface_active = tf.logical_and(
            yielded,
            tf.logical_not(tf.logical_or(
                apex_return, tf.logical_or(upper_active, lower_active)
            )),
        )

        # MC apex: sigma1=sigma2=sigma3=p_a with
        # p_a=[c0+H_nl(kappa-xi)]cot(xi). The equivalent kappa measure uses
        # only the deviatoric plastic increment, so it is independent of p_a
        # and the apex state can be constructed directly.
        sin_xi = tf.sin(friction_angle)
        sin_xi_safe = tf.where(
            tf.abs(sin_xi) > tiny,
            sin_xi,
            tf.sign(sin_xi + tiny) * tiny,
        )
        cot_xi = tf.cos(friction_angle) / sin_xi_safe
        p_apex_seed = strength_trial * cot_xi
        sigma_apex_seed = p_apex_seed[..., None, None] * I
        eps_p_apex_seed = eps - self._elastic_strain_from_stress_like(
            sigma_apex_seed, mu, la, I
        )
        kappa_apex = equivalent_kappa_from_eps_p(eps_p_apex_seed)
        c_apex, _ = self._isotropic_strength_and_slope(
            epenl_nonlocal, kappa_apex, c0, 0.0
        )
        strength_apex = c_apex + H_yield * (kappa_apex - epenl_nonlocal)
        p_apex = strength_apex * cot_xi
        sigma_apex = p_apex[..., None, None] * I
        eps_p_apex = eps - self._elastic_strain_from_stress_like(
            sigma_apex, mu, la, I
        )
        kappa_apex = equivalent_kappa_from_eps_p(eps_p_apex)

        s1_plastic = tf.where(
            upper_active,
            s1_upper,
            tf.where(lower_active, s1_lower, s1_surface),
        )
        s2_plastic = tf.where(
            upper_active,
            s2_upper,
            tf.where(lower_active, s2_lower, s2_surface),
        )
        s3_plastic = tf.where(
            upper_active,
            s3_upper,
            tf.where(lower_active, s3_lower, s3_surface),
        )
        kappa_plastic = tf.where(
            upper_active,
            kappa_upper,
            tf.where(lower_active, kappa_lower, kappa_surface),
        )
        s1_plastic = tf.where(apex_return, p_apex, s1_plastic)
        s2_plastic = tf.where(apex_return, p_apex, s2_plastic)
        s3_plastic = tf.where(apex_return, p_apex, s3_plastic)
        kappa_plastic = tf.where(apex_return, kappa_apex, kappa_plastic)

        sigma_plastic = stress_from_principal(
            s1_plastic, s2_plastic, s3_plastic
        )
        eps_p_plastic = eps - self._elastic_strain_from_stress_like(
            sigma_plastic, mu, la, I
        )
        eps_p_plastic = tf.cast(0.5, dtype) * (
            eps_p_plastic + tf.linalg.matrix_transpose(eps_p_plastic)
        )
        eps_p_new = tf.where(
            yielded[..., None, None], eps_p_plastic, eps_p_prev
        )
        kappa_new = tf.where(yielded, kappa_plastic, kappa_prev)

        apex_residual = tf.abs(
            p_apex * tf.tan(friction_angle)
            - c_apex - H_yield * (kappa_apex - epenl_nonlocal)
        )
        surface_residual_rel = surface_residual / stress_scale
        upper_residual_rel = upper_residual / stress_scale
        lower_residual_rel = lower_residual / stress_scale
        apex_residual_rel = apex_residual / stress_scale
        plastic_return_info = {
            "model": tf.constant("MC"),
            "yielded": yielded,
            "surface_active": surface_active,
            "edge_upper_requested": upper_edge_req,
            "edge_lower_requested": lower_edge_req,
            "edge_upper_active": upper_active,
            "edge_lower_active": lower_active,
            "edge_upper_failed": upper_failed,
            "edge_lower_failed": lower_failed,
            "apex_return": apex_return,
            "surface_residual_rel": surface_residual_rel,
            "edge_upper_kkt": upper_residual_rel,
            "edge_lower_kkt": lower_residual_rel,
            "apex_residual_rel": apex_residual_rel,
            "surface_converged": tf.logical_or(
                tf.logical_not(surface_active),
                surface_residual_rel <= return_tol_rel,
            ),
            "edge_upper_converged": tf.logical_or(
                tf.logical_not(upper_active),
                upper_residual_rel <= return_tol_rel,
            ),
            "edge_lower_converged": tf.logical_or(
                tf.logical_not(lower_active),
                lower_residual_rel <= return_tol_rel,
            ),
            "apex_stress_converged": tf.logical_or(
                tf.logical_not(apex_return),
                apex_residual_rel <= return_tol_rel,
            ),
            "return_tol": return_tol_rel,
            "edge_kkt_tol": return_tol_rel,
            "gamma_surface": gamma13,
            "kappa_new": kappa_new,
            "kappa_prev": kappa_prev,
            "epenl_gp": epenl_nonlocal,
            "isotropic_strength": c_trial,
            "isotropic_slope": c_slope_trial,
            "exact_active_set": tf.constant(True),
            "consistent_tangent_available": tf.constant(True),
        }
        return eps_p_new, kappa_new, plastic_return_info

    def _hb_param(self, name, default, dtype):
        params = self.hb_params if isinstance(self.hb_params, dict) else {}
        return tf.cast(params.get(name, default), dtype)

    def _hb_reg_positive_part(self, x, eps_reg):
        """Smooth positive-part regularization: 0.5*(x + sqrt(x^2 + eps^2))."""
        dtype = x.dtype
        return tf.cast(0.5, dtype) * (x + tf.sqrt(x * x + eps_reg * eps_reg))

    def _hb_reg_positive_derivative(self, x, eps_reg):
        """Derivative of _hb_reg_positive_part with respect to x."""
        dtype = x.dtype
        return tf.cast(0.5, dtype) * (
                tf.cast(1.0, dtype) + x / tf.sqrt(x * x + eps_reg * eps_reg)
        )

    def _elastic_strain_from_stress_like(self, stress_like, mu, la, I):
        """C^{-1}:sigma for isotropic elasticity under the same 3D plane-strain embedding.

        sigma = 2 mu e_dev + K tr(eps) I
        eps  = sigma_dev/(2 mu) + tr(sigma)/(9K) I
        """
        dtype = stress_like.dtype
        tiny = tf.cast(1e-12, dtype)

        K = la + tf.cast(2.0 / 3.0, dtype) * mu
        K = tf.maximum(K, tiny)
        mu = tf.maximum(mu, tiny)

        tr = tf.linalg.trace(stress_like)
        dev = stress_like - (tr / tf.cast(3.0, dtype))[..., None, None] * I

        return (
                dev / (tf.cast(2.0, dtype) * mu[..., None, None])
                + (tr / (tf.cast(9.0, dtype) * K))[..., None, None] * I
        )

    def hoek_brown_return_mapping_exact(self, eps, eps_p_prev, kappa_prev, mu, la, epenl_gp=None):
        """Coupled principal-stress HB surface/edge/apex return.

        Surface unknowns are (sigma1, sigma2, sigma3, dgamma, kappa). Edge
        unknowns add a second active multiplier. All state-dependent HB yield,
        potential, nonlocal-strength, and hardening terms are updated together
        in vectorized graph-compatible Newton loops.
        """
        dtype = eps.dtype
        zero = tf.cast(0.0, dtype)
        one = tf.cast(1.0, dtype)
        tiny = tf.cast(1e-12, dtype)

        sigma_ci = self._hb_param("sigma_ci", 1.0, dtype)
        s_hb = self._hb_param("s_HB", 1.0, dtype)
        mb_hb = self._hb_param("mb_HB", 1.0, dtype)
        a_hb = self._hb_param("a_HB", 0.5, dtype)
        eps_hb = self._hb_param("eps_HB", 1e-8, dtype)
        s_q = self._hb_param("s_Q", s_hb, dtype)
        mb_q = self._hb_param("mb_Q", mb_hb, dtype)
        a_q = self._hb_param("a_Q", a_hb, dtype)
        yield_stress = self._hb_param("yield_stress", 0.0, dtype)
        hardening_modulus = self._hb_param("hardening_modulus", 0.0, dtype)
        h_kappa = self._hb_param("h_kappa", 1.0, dtype)
        H_yield = tf.cast(self.H_nl if self.H_nl is not None else 0.0, dtype)

        params = self.hb_params if isinstance(self.hb_params, dict) else {}
        surface_iters = max(int(params.get("newton_iters", 30)), 0)
        edge_iters = max(int(params.get("edge_newton_iters", surface_iters)), 0)
        return_tol = tf.cast(params.get("return_tol", 1e-8), dtype)
        edge_kkt_tol = tf.cast(params.get("edge_kkt_tol", return_tol), dtype)
        edge_tol_rel = tf.cast(params.get("edge_tol", 1e-6), dtype)
        apex_tol_rel = tf.cast(params.get("apex_tol", 1e-8), dtype)
        surface_damping = tf.cast(params.get("newton_damping", 1.0), dtype)
        edge_damping = tf.cast(params.get("edge_newton_damping", 1.0), dtype)
        jacobian_regularization = tf.cast(params.get("jacobian_regularization", 1e-9), dtype)

        eps = tf.cast(0.5, dtype) * (eps + tf.linalg.matrix_transpose(eps))
        eps_p_prev = tf.cast(0.5, dtype) * (
            eps_p_prev + tf.linalg.matrix_transpose(eps_p_prev)
        )
        kappa_prev = tf.cast(kappa_prev, dtype)
        if epenl_gp is None:
            epenl_nonlocal = kappa_prev
        else:
            epenl_nonlocal = tf.cast(epenl_gp, dtype)
        epenl_nonlocal = tf.stop_gradient(tf.maximum(epenl_nonlocal, zero))

        tr_shape = tf.shape(kappa_prev)
        I = tf.eye(3, dtype=dtype)
        I = tf.broadcast_to(I, tf.concat([tr_shape, [3, 3]], axis=0))
        sigma_trial = self._elastic_stress_from_strain_like(
            eps - eps_p_prev, mu, la, I
        )
        sigma_trial = tf.cast(0.5, dtype) * (
            sigma_trial + tf.linalg.matrix_transpose(sigma_trial)
        )
        eigvals, eigvecs = tf.linalg.eigh(sigma_trial)
        sp3_b, sp2_b, sp1_b = eigvals[..., 0], eigvals[..., 1], eigvals[..., 2]
        n3, n2, n1 = eigvecs[..., :, 0], eigvecs[..., :, 1], eigvecs[..., :, 2]
        P3 = n3[..., :, None] * n3[..., None, :]
        P2 = n2[..., :, None] * n2[..., None, :]
        P1 = n1[..., :, None] * n1[..., None, :]

        sigma_ci_safe = tf.maximum(tf.abs(sigma_ci), tiny)
        stress_scale = tf.maximum(
            tf.maximum(tf.maximum(tf.abs(sp1_b), tf.abs(sp2_b)), tf.abs(sp3_b)),
            tf.maximum(tf.abs(sigma_ci), one),
        )
        kappa_scale = tf.maximum(
            tf.maximum(tf.abs(kappa_prev), tf.abs(epenl_nonlocal)),
            tf.cast(1e-6, dtype),
        )
        edge_tol = edge_tol_rel * stress_scale

        def reg_x_and_derivative(x):
            xr = tf.maximum(self._hb_reg_positive_part(x, eps_hb), tiny)
            dx = self._hb_reg_positive_derivative(x, eps_hb)
            return xr, dx

        def hb_yield_terms(s1):
            x = s_hb - mb_hb * s1 / sigma_ci_safe
            xr, dx = reg_x_and_derivative(x)
            power = sigma_ci * tf.pow(xr, a_hb)
            ky = one + a_hb * mb_hb * tf.pow(xr, a_hb - one) * dx
            return x, power, ky

        def hb_flow_terms(s1):
            x = s_q - mb_q * s1 / sigma_ci_safe
            xr, dx = reg_x_and_derivative(x)
            kg = one + a_q * mb_q * tf.pow(xr, a_q - one) * dx
            dkg = (
                (one - a_q) * a_q * mb_q * mb_q / sigma_ci_safe
                * tf.pow(xr, a_q - tf.cast(2.0, dtype)) * dx * dx
            )
            return x, kg, dkg

        def strength_and_slope(kappa):
            fallback = yield_stress + hardening_modulus * kappa
            iso, iso_slope = self._isotropic_strength_and_slope(
                epenl_nonlocal, kappa, fallback, hardening_modulus
            )
            return (
                iso + H_yield * (kappa - epenl_nonlocal),
                iso_slope + H_yield,
            )

        def strength(kappa):
            return strength_and_slope(kappa)[0]

        def yield_residual(s1, s3, kappa):
            _, power, _ = hb_yield_terms(s1)
            return s1 - s3 - power - strength(kappa)

        def c_from_flow(q1, q2, q3):
            lp2m = la + tf.cast(2.0, dtype) * mu
            return (
                lp2m * q1 + la * q2 + la * q3,
                la * q1 + lp2m * q2 + la * q3,
                la * q1 + la * q2 + lp2m * q3,
            )

        def stress_from_principal(s1, s2, s3):
            return (
                s1[..., None, None] * P1
                + s2[..., None, None] * P2
                + s3[..., None, None] * P3
            )

        def equivalent_kappa_from_eps_p(eps_p_candidate):
            deps_p = tf.cast(0.5, dtype) * (
                eps_p_candidate - eps_p_prev
                + tf.linalg.matrix_transpose(eps_p_candidate - eps_p_prev)
            )
            tr = tf.linalg.trace(deps_p)
            dev = deps_p - (tr / tf.cast(3.0, dtype))[..., None, None] * I
            dk = tf.sqrt(tf.maximum(
                tf.cast(2.0 / 3.0, dtype)
                * tf.reduce_sum(dev * dev, axis=[-2, -1]),
                zero,
            ))
            return kappa_prev + dk

        sigma_t_seed = s_hb * sigma_ci / mb_hb
        sigma_apex_seed = sigma_t_seed[..., None, None] * I
        eps_p_apex_seed = eps - self._elastic_strain_from_stress_like(
            sigma_apex_seed, mu, la, I
        )
        kappa_apex = equivalent_kappa_from_eps_p(eps_p_apex_seed)
        apex_power_base = (
            -H_yield * (kappa_apex - epenl_nonlocal) / sigma_ci
        )
        sigma_t = (
            sigma_ci
            / mb_hb
            * (s_hb - tf.pow(apex_power_base, one / a_hb))
        )

        f_trial = yield_residual(sp1_b, sp3_b, kappa_prev)
        yielded = f_trial > zero
        x_trial = s_hb - mb_hb * sp1_b / sigma_ci_safe

        # x_HB is dimensionless, so its apex tolerance must also be dimensionless.
        near_apex_trial = x_trial <= apex_tol_rel

        # Clausen-Damkilde apex admissibility planes in trial principal space.
        _, kg_t, _ = hb_flow_terms(sigma_t)
        kg_t = tf.minimum(kg_t, tf.cast(1e8, dtype))
        nu = tf.cast(self.nu, dtype)
        st = tf.stack([
            (one - nu) * kg_t - nu,
            nu * kg_t - nu,
            nu * kg_t - one + nu,
        ], axis=-1)

        def principal_stress_dir(b1, b2, b3):
            return tf.stack([
                (one - nu) * b1 + nu * b2 + nu * b3,
                nu * b1 + (one - nu) * b2 + nu * b3,
                nu * b1 + nu * b2 + (one - nu) * b3,
            ], axis=-1)

        ones = tf.ones_like(kg_t)
        edge_gen1 = principal_stress_dir(ones, ones, -tf.cast(2.0, dtype) / tf.maximum(kg_t, tiny))
        edge_gen2 = principal_stress_dir(-tf.cast(2.0, dtype) * ones, ones / tf.maximum(kg_t, tiny), ones / tf.maximum(kg_t, tiny))
        n_plane1 = tf.linalg.cross(st, edge_gen1)
        n_plane2 = tf.linalg.cross(edge_gen2, st)
        db = tf.stack([sp1_b - sigma_t, sp2_b - sigma_t, sp3_b - sigma_t], axis=-1)
        p1_apex = tf.reduce_sum(db * n_plane1, axis=-1)
        p2_apex = tf.reduce_sum(db * n_plane2, axis=-1)
        apex_plane_admissible = tf.logical_and(
            p1_apex >= -edge_tol,
            p2_apex >= -edge_tol,
        )
        # Trial stress is only a predictor. Every yielded GP must first attempt
        # a surface return; trial near-apex status cannot select the final scenario.
        apex_initial = tf.zeros_like(yielded, dtype=tf.bool)

        def surface_system(z, need_jacobian):
            s1, s2, s3, gamma, kappa = tf.unstack(z, axis=-1)
            _, hard_slope = strength_and_slope(kappa)
            _, _, ky = hb_yield_terms(s1)
            _, kg, dkg = hb_flow_terms(s1)
            c1, c2, c3 = c_from_flow(kg, zero, -one)
            dc1, dc2, dc3 = c_from_flow(dkg, zero, zero)
            residual = tf.stack([
                s1 - sp1_b + gamma * c1,
                s2 - sp2_b + gamma * c2,
                s3 - sp3_b + gamma * c3,
                yield_residual(s1, s3, kappa),
                kappa - kappa_prev - h_kappa * gamma,
            ], axis=-1)
            rel = tf.reduce_max(tf.stack([
                tf.abs(residual[..., 0]) / stress_scale,
                tf.abs(residual[..., 1]) / stress_scale,
                tf.abs(residual[..., 2]) / stress_scale,
                tf.abs(residual[..., 3]) / stress_scale,
                tf.abs(residual[..., 4]) / kappa_scale,
            ], axis=-1), axis=-1)
            if not need_jacobian:
                return residual, rel
            z0 = tf.zeros_like(s1)
            o1 = tf.ones_like(s1)
            jac = tf.stack([
                tf.stack([o1 + gamma * dc1, z0, z0, c1, z0], axis=-1),
                tf.stack([gamma * dc2, o1, z0, c2, z0], axis=-1),
                tf.stack([gamma * dc3, z0, o1, c3, z0], axis=-1),
                tf.stack([ky, z0, -o1, z0, -hard_slope * o1], axis=-1),
                tf.stack([z0, z0, z0, -h_kappa * o1, o1], axis=-1),
            ], axis=-2)
            return residual, rel, jac

        # Trial linearization gives a much better initial multiplier than zero.
        _, _, ky_trial = hb_yield_terms(sp1_b)
        _, kg_trial, _ = hb_flow_terms(sp1_b)
        c1_trial, c2_trial, c3_trial = c_from_flow(kg_trial, zero, -one)
        _, hard_slope_trial = strength_and_slope(kappa_prev)
        denom_trial = tf.maximum(
            ky_trial * c1_trial - c3_trial + hard_slope_trial * h_kappa,
            tiny,
        )
        gamma0 = tf.nn.relu(f_trial) / denom_trial
        surface_z0 = tf.stack([
            sp1_b - gamma0 * c1_trial,
            sp2_b - gamma0 * c2_trial,
            sp3_b - gamma0 * c3_trial,
            gamma0,
            kappa_prev + h_kappa * gamma0,
        ], axis=-1)
        surface_target = yielded
        _, surface_rel0 = surface_system(surface_z0, False)
        surface_active0 = tf.logical_and(surface_target, surface_rel0 > return_tol)
        surface_first0 = tf.where(
            tf.logical_and(surface_target, surface_rel0 <= return_tol),
            tf.ones_like(kappa_prev, dtype=tf.int32),
            tf.zeros_like(kappa_prev, dtype=tf.int32),
        )

        def surface_cond(i, z, active, first):
            return tf.logical_and(
                i < tf.cast(surface_iters, tf.int32),
                tf.reduce_any(active),
            )

        def surface_body(i, z, active, first):
            residual, rel, jac = surface_system(z, True)
            eye = tf.eye(5, batch_shape=tf.shape(kappa_prev), dtype=dtype)
            jac_solve = tf.where(
                active[..., None, None],
                jac + jacobian_regularization * eye,
                eye,
            )
            rhs = tf.where(active[..., None], -residual, tf.zeros_like(residual))
            delta = tf.linalg.solve(jac_solve, rhs[..., None])[..., 0]
            candidate = z + surface_damping * delta
            candidate = tf.stack([
                candidate[..., 0], candidate[..., 1], candidate[..., 2],
                tf.maximum(candidate[..., 3], zero),
                tf.maximum(candidate[..., 4], kappa_prev),
            ], axis=-1)
            finite = tf.reduce_all(tf.math.is_finite(candidate), axis=-1)
            candidate = tf.where(finite[..., None], candidate, z)
            _, candidate_rel = surface_system(candidate, False)
            accept = tf.logical_and(active, candidate_rel <= rel)
            # A half step is a cheap safeguard when the full Newton step grows.
            half = z + tf.cast(0.5, dtype) * surface_damping * delta
            half = tf.stack([
                half[..., 0], half[..., 1], half[..., 2],
                tf.maximum(half[..., 3], zero),
                tf.maximum(half[..., 4], kappa_prev),
            ], axis=-1)
            _, half_rel = surface_system(half, False)
            use_half = tf.logical_and(active, tf.logical_and(tf.logical_not(accept), half_rel < rel))
            z_new = tf.where(accept[..., None], candidate, tf.where(use_half[..., None], half, z))
            _, rel_new = surface_system(z_new, False)
            active_new = tf.logical_and(surface_target, rel_new > return_tol)
            newly = tf.logical_and(
                surface_target,
                tf.logical_and(first == 0, rel_new <= return_tol),
            )
            first_new = tf.where(newly, i + 1, first)
            return i + 1, z_new, active_new, first_new

        surface_i, surface_z, surface_active_iter, surface_first_conv = tf.while_loop(
            surface_cond,
            surface_body,
            (tf.constant(0, tf.int32), surface_z0, surface_active0, surface_first0),
            parallel_iterations=1,
            maximum_iterations=surface_iters,
        )
        _, surface_residual_rel = surface_system(surface_z, False)
        s1_surface, s2_surface, s3_surface, gamma_surface, kappa_surface = tf.unstack(surface_z, axis=-1)
        x_surface = s_hb - mb_hb * s1_surface / sigma_ci_safe
        near_apex_surface = x_surface <= apex_tol_rel
        # Final scenario checks use the returned state, never the elastic trial.
        near_apex = near_apex_surface

        upper_edge_req = tf.logical_and(
            yielded,
            s2_surface > s1_surface + edge_tol,
        )
        lower_edge_req = tf.logical_and(
            yielded,
            s2_surface < s3_surface - edge_tol,
        )

        def edge_system(z, upper, need_jacobian):
            s1, s2, s3, ga, gb, kappa = tf.unstack(z, axis=-1)
            _, hard_slope = strength_and_slope(kappa)
            _, _, ky = hb_yield_terms(s1)
            _, kg_a, dkg_a = hb_flow_terms(s1)
            ca = c_from_flow(kg_a, zero, -one)
            dca = c_from_flow(dkg_a, zero, zero)
            if upper:
                _, kg_b, dkg_b = hb_flow_terms(s2)
                cb = c_from_flow(zero, kg_b, -one)
                dcb = c_from_flow(zero, dkg_b, zero)
                edge_res = s1 - s2
            else:
                cb = c_from_flow(kg_a, -one, zero)
                dcb = c_from_flow(dkg_a, zero, zero)
                edge_res = s2 - s3
            residual = tf.stack([
                s1 - sp1_b + ga * ca[0] + gb * cb[0],
                s2 - sp2_b + ga * ca[1] + gb * cb[1],
                s3 - sp3_b + ga * ca[2] + gb * cb[2],
                yield_residual(s1, s3, kappa),
                edge_res,
                kappa - kappa_prev - h_kappa * (ga + gb),
            ], axis=-1)
            rel = tf.reduce_max(tf.stack([
                tf.abs(residual[..., 0]) / stress_scale,
                tf.abs(residual[..., 1]) / stress_scale,
                tf.abs(residual[..., 2]) / stress_scale,
                tf.abs(residual[..., 3]) / stress_scale,
                tf.abs(residual[..., 4]) / stress_scale,
                tf.abs(residual[..., 5]) / kappa_scale,
            ], axis=-1), axis=-1)
            if not need_jacobian:
                return residual, rel
            z0 = tf.zeros_like(s1)
            o1 = tf.ones_like(s1)
            if upper:
                edge_row = tf.stack([o1, -o1, z0, z0, z0, z0], axis=-1)
                col_s1 = (ga * dca[0], ga * dca[1], ga * dca[2])
                col_s2 = (gb * dcb[0], gb * dcb[1], gb * dcb[2])
            else:
                edge_row = tf.stack([z0, o1, -o1, z0, z0, z0], axis=-1)
                col_s1 = (
                    ga * dca[0] + gb * dcb[0],
                    ga * dca[1] + gb * dcb[1],
                    ga * dca[2] + gb * dcb[2],
                )
                col_s2 = (z0, z0, z0)
            jac = tf.stack([
                tf.stack([o1 + col_s1[0], col_s2[0], z0, ca[0], cb[0], z0], axis=-1),
                tf.stack([col_s1[1], o1 + col_s2[1], z0, ca[1], cb[1], z0], axis=-1),
                tf.stack([col_s1[2], col_s2[2], o1, ca[2], cb[2], z0], axis=-1),
                tf.stack([ky, z0, -o1, z0, z0, -hard_slope * o1], axis=-1),
                edge_row,
                tf.stack([z0, z0, z0, -h_kappa * o1, -h_kappa * o1, o1], axis=-1),
            ], axis=-2)
            return residual, rel, jac

        def solve_edge(req_mask, upper):
            edge_z0 = tf.stack([
                s1_surface, s2_surface, s3_surface,
                gamma_surface, tf.zeros_like(gamma_surface), kappa_surface,
            ], axis=-1)
            _, rel0 = edge_system(edge_z0, upper, False)
            active0 = tf.logical_and(req_mask, rel0 > edge_kkt_tol)
            first0 = tf.where(
                tf.logical_and(req_mask, rel0 <= edge_kkt_tol),
                tf.ones_like(kappa_prev, dtype=tf.int32),
                tf.zeros_like(kappa_prev, dtype=tf.int32),
            )

            def cond(i, z, active, first):
                return tf.logical_and(
                    i < tf.cast(edge_iters, tf.int32),
                    tf.reduce_any(active),
                )

            def body(i, z, active, first):
                residual, rel, jac = edge_system(z, upper, True)
                eye = tf.eye(6, batch_shape=tf.shape(kappa_prev), dtype=dtype)
                jac_solve = tf.where(
                    active[..., None, None],
                    jac + jacobian_regularization * eye,
                    eye,
                )
                rhs = tf.where(active[..., None], -residual, tf.zeros_like(residual))
                delta = tf.linalg.solve(jac_solve, rhs[..., None])[..., 0]
                candidate = z + edge_damping * delta
                candidate = tf.stack([
                    candidate[..., 0], candidate[..., 1], candidate[..., 2],
                    tf.maximum(candidate[..., 3], zero),
                    tf.maximum(candidate[..., 4], zero),
                    tf.maximum(candidate[..., 5], kappa_prev),
                ], axis=-1)
                finite = tf.reduce_all(tf.math.is_finite(candidate), axis=-1)
                candidate = tf.where(finite[..., None], candidate, z)
                _, candidate_rel = edge_system(candidate, upper, False)
                accept = tf.logical_and(active, candidate_rel <= rel)
                half = z + tf.cast(0.5, dtype) * edge_damping * delta
                half = tf.stack([
                    half[..., 0], half[..., 1], half[..., 2],
                    tf.maximum(half[..., 3], zero),
                    tf.maximum(half[..., 4], zero),
                    tf.maximum(half[..., 5], kappa_prev),
                ], axis=-1)
                _, half_rel = edge_system(half, upper, False)
                use_half = tf.logical_and(active, tf.logical_and(tf.logical_not(accept), half_rel < rel))
                z_new = tf.where(accept[..., None], candidate, tf.where(use_half[..., None], half, z))
                _, rel_new = edge_system(z_new, upper, False)
                active_new = tf.logical_and(req_mask, rel_new > edge_kkt_tol)
                newly = tf.logical_and(req_mask, tf.logical_and(first == 0, rel_new <= edge_kkt_tol))
                first_new = tf.where(newly, i + 1, first)
                return i + 1, z_new, active_new, first_new

            iters, z_final, active_final, first_final = tf.while_loop(
                cond,
                body,
                (tf.constant(0, tf.int32), edge_z0, active0, first0),
                parallel_iterations=1,
                maximum_iterations=edge_iters,
            )
            _, rel_final = edge_system(z_final, upper, False)
            return z_final, rel_final, iters, first_final, active_final

        upper_z, kkt_upper, upper_i, upper_first_conv, upper_active_iter = solve_edge(
            upper_edge_req, True
        )
        lower_z, kkt_lower, lower_i, lower_first_conv, lower_active_iter = solve_edge(
            lower_edge_req, False
        )
        s1_upper, s2_upper, s3_upper, _, _, kappa_upper = tf.unstack(upper_z, axis=-1)
        s1_lower, s2_lower, s3_lower, _, _, kappa_lower = tf.unstack(lower_z, axis=-1)

        # Active-set order: surface -> requested edge -> apex fallback. The
        # plane test can authorize apex only after a requested edge fails KKT.
        upper_edge_failed = tf.logical_and(
            upper_edge_req, kkt_upper > edge_kkt_tol
        )
        lower_edge_failed = tf.logical_and(
            lower_edge_req, kkt_lower > edge_kkt_tol
        )
        edge_failed = tf.logical_or(upper_edge_failed, lower_edge_failed)
        surface_order_valid = tf.logical_not(
            tf.logical_or(upper_edge_req, lower_edge_req)
        )
        surface_failed = tf.logical_and(
            tf.logical_and(yielded, surface_order_valid),
            surface_residual_rel > return_tol,
        )
        apex_from_near_failure = tf.logical_and(
            tf.logical_and(yielded, near_apex),
            tf.logical_or(surface_failed, edge_failed),
        )
        apex_from_edge_failure = tf.logical_and(
            yielded,
            tf.logical_and(
                tf.logical_not(near_apex),
                tf.logical_and(edge_failed, apex_plane_admissible),
            ),
        )
        apex_return = tf.logical_or(apex_from_near_failure, apex_from_edge_failure)
        apex_by_near = apex_from_near_failure
        # Compatibility name retained for existing diagnostics; this mask now
        # means plane-admissible *and* failed-edge, never plane alone.
        apex_by_plane = apex_from_edge_failure
        upper_edge_active = tf.logical_and(
            upper_edge_req, tf.logical_not(apex_return)
        )
        lower_edge_active = tf.logical_and(
            lower_edge_req, tf.logical_not(apex_return)
        )
        surface_valid = tf.logical_and(
            tf.logical_and(yielded, tf.logical_not(apex_return)),
            tf.logical_not(
                tf.logical_or(upper_edge_active, lower_edge_active)
            ),
        )

        s1_apex = tf.ones_like(sp1_b) * sigma_t
        s2_apex = tf.ones_like(sp2_b) * sigma_t
        s3_apex = tf.ones_like(sp3_b) * sigma_t

        s1_plastic = tf.where(upper_edge_active, s1_upper, tf.where(lower_edge_active, s1_lower, s1_surface))
        s2_plastic = tf.where(upper_edge_active, s2_upper, tf.where(lower_edge_active, s2_lower, s2_surface))
        s3_plastic = tf.where(upper_edge_active, s3_upper, tf.where(lower_edge_active, s3_lower, s3_surface))
        kappa_plastic = tf.where(upper_edge_active, kappa_upper, tf.where(lower_edge_active, kappa_lower, kappa_surface))
        s1_plastic = tf.where(apex_return, s1_apex, s1_plastic)
        s2_plastic = tf.where(apex_return, s2_apex, s2_plastic)
        s3_plastic = tf.where(apex_return, s3_apex, s3_plastic)
        kappa_plastic = tf.where(apex_return, kappa_apex, kappa_plastic)

        sigma_plastic = stress_from_principal(s1_plastic, s2_plastic, s3_plastic)
        eps_p_plastic = eps - self._elastic_strain_from_stress_like(
            sigma_plastic, mu, la, I
        )
        eps_p_plastic = tf.cast(0.5, dtype) * (
            eps_p_plastic + tf.linalg.matrix_transpose(eps_p_plastic)
        )
        eps_p_new = tf.where(yielded[..., None, None], eps_p_plastic, eps_p_prev)
        kappa_new = tf.where(yielded, kappa_plastic, kappa_prev)

        # Recompute every final residual from the accepted final state.
        _, surface_residual_rel = surface_system(surface_z, False)
        _, kkt_upper = edge_system(upper_z, True, False)
        _, kkt_lower = edge_system(lower_z, False, False)
        surface_converged = tf.logical_or(
            tf.logical_not(surface_valid), surface_residual_rel <= return_tol
        )
        edge_upper_converged = tf.logical_or(
            tf.logical_not(upper_edge_req), kkt_upper <= edge_kkt_tol
        )
        edge_lower_converged = tf.logical_or(
            tf.logical_not(lower_edge_req), kkt_lower <= edge_kkt_tol
        )
        surface_first_all = tf.where(
            tf.reduce_any(tf.logical_and(surface_valid, tf.logical_not(surface_converged))),
            tf.constant(-1, tf.int32), surface_i,
        )
        upper_first_all = tf.where(
            tf.reduce_any(tf.logical_and(upper_edge_req, tf.logical_not(edge_upper_converged))),
            tf.constant(-1, tf.int32), upper_i,
        )
        lower_first_all = tf.where(
            tf.reduce_any(tf.logical_and(lower_edge_req, tf.logical_not(edge_lower_converged))),
            tf.constant(-1, tf.int32), lower_i,
        )

        apex_stress_residual_rel = tf.maximum(
            tf.maximum(tf.abs(s1_plastic - sigma_t), tf.abs(s2_plastic - sigma_t)),
            tf.abs(s3_plastic - sigma_t),
        ) / tf.maximum(stress_scale, tiny)
        x_hb_final_abs = tf.abs(s_hb - mb_hb * s1_plastic / sigma_ci_safe)
        apex_power_base_final = (
            -H_yield * (kappa_plastic - epenl_nonlocal) / sigma_ci
        )
        sigma_t_final = (
            sigma_ci
            / mb_hb
            * (s_hb - tf.pow(apex_power_base_final, one / a_hb))
        )
        apex_equation_residual_rel = (
            tf.abs(s1_plastic - sigma_t_final)
            / tf.maximum(stress_scale, tiny)
        )
        delta_kappa = kappa_new - kappa_prev
        apex_stress_converged = tf.logical_or(
            tf.logical_not(apex_return), apex_stress_residual_rel <= return_tol
        )
        apex_x_converged = tf.logical_or(
            tf.logical_not(apex_return),
            apex_equation_residual_rel <= return_tol,
        )
        apex_kappa_monotone = tf.logical_or(
            tf.logical_not(apex_return), delta_kappa >= -return_tol
        )

        plastic_return_info = {
            "model": tf.constant("HB"),
            "yielded": yielded,
            "surface_active": surface_valid,
            "edge_upper_requested": upper_edge_req,
            "edge_lower_requested": lower_edge_req,
            "edge_upper_active": upper_edge_active,
            "edge_lower_active": lower_edge_active,
            "edge_upper_failed": upper_edge_failed,
            "edge_lower_failed": lower_edge_failed,
            "apex_return": apex_return,
            "near_apex": near_apex,
            "near_apex_trial": near_apex_trial,
            "near_apex_surface": near_apex_surface,
            "surface_failed": surface_failed,
            "apex_plane_admissible": apex_plane_admissible,
            "apex_by_near": apex_by_near,
            "apex_by_plane": apex_by_plane,
            "apex_by_edge_failure": apex_from_edge_failure,
            "apex_stress_residual_rel": apex_stress_residual_rel,
            "apex_equation_residual_rel": apex_equation_residual_rel,
            "x_hb_final_abs": x_hb_final_abs,
            "delta_kappa": delta_kappa,
            "apex_stress_converged": apex_stress_converged,
            "apex_x_converged": apex_x_converged,
            "apex_kappa_monotone": apex_kappa_monotone,
            "surface_residual_rel": surface_residual_rel,
            "kkt_upper": kkt_upper,
            "kkt_lower": kkt_lower,
            "edge_upper_kkt": kkt_upper,
            "edge_lower_kkt": kkt_lower,
            "x_hb_trial": x_trial,
            "x_hb_surface": x_surface,
            "gamma_surface": gamma_surface,
            "kappa_new": kappa_new,
            "kappa_prev": kappa_prev,
            "epenl_gp": epenl_nonlocal,
            "isotropic_strength": strength(kappa_new) - H_yield * (kappa_new - epenl_nonlocal),
            "surface_first_conv_iter": surface_first_conv,
            "edge_upper_first_conv_iter": upper_first_conv,
            "edge_lower_first_conv_iter": lower_first_conv,
            "surface_first_all_converged_iter": surface_first_all,
            "edge_upper_first_all_converged_iter": upper_first_all,
            "edge_lower_first_all_converged_iter": lower_first_all,
            "surface_iter_count": surface_i,
            "edge_upper_iter_count": upper_i,
            "edge_lower_iter_count": lower_i,
            "surface_converged": surface_converged,
            "edge_upper_converged": edge_upper_converged,
            "edge_lower_converged": edge_lower_converged,
            "return_tol": return_tol,
            "edge_kkt_tol": edge_kkt_tol,
            "apex_x_tol": apex_tol_rel,
            "surface_flow_update": tf.constant(True),
            "exact_active_set": tf.constant(True),
            "consistent_tangent_available": tf.constant(False),
        }
        return eps_p_new, kappa_new, plastic_return_info

    def drucker_prager_return_mapping(self, eps, eps_p_prev, kappa_prev, mu, la, epenl_gp=None):
        """Non-associated Drucker-Prager local update for the elasto-plastic scenario.

        The update is used in a incremental variational sense: the returned plastic
        strain is later wrapped in stop_gradient inside the incremental energy.
        This mirrors the sg[...] notation in the nonlocal plastic functional.

        Softening follows the implicit-gradient formulation:
            F = q + alpha I1 - k(epenl) - H_nl * (kappa - epenl),
            k = k_res + (k_peak - k_res) * exp(-epenl / kappa_s),
        where epenl is the nonlocal equivalent plastic strain field and kappa
        is the local equivalent plastic strain. self.H_nl is already the
        dimensionless coefficient acting on dimensionless kappa/epenl.
        """
        dtype = eps.dtype
        alpha = tf.cast(self.dp_alpha if self.dp_alpha is not None else 0.0, dtype)
        beta = tf.cast(self.dp_beta if self.dp_beta is not None else 0.0, dtype)
        k_peak = tf.cast(self.k_peak if self.k_peak is not None else 0.0, dtype)
        k_res = tf.cast(self.k_res if self.k_res is not None else k_peak, dtype)
        kappa_s = tf.cast(self.kappa_s if self.kappa_s is not None else 1.0, dtype)
        tiny = tf.cast(1e-12, dtype)

        eps = 0.5 * (eps + tf.linalg.matrix_transpose(eps))
        eps_p_prev = 0.5 * (eps_p_prev + tf.linalg.matrix_transpose(eps_p_prev))
        kappa_prev = tf.cast(kappa_prev, dtype)

        tr_shape = tf.shape(kappa_prev)
        I = tf.eye(3, dtype=dtype)
        I = tf.broadcast_to(I, tf.concat([tr_shape, [3, 3]], axis=0))

        eps_e_trial = eps - eps_p_prev
        tr_e = tf.linalg.trace(eps_e_trial)
        eps_e_dev = eps_e_trial - (tr_e / tf.cast(3.0, dtype))[..., None, None] * I
        K = la + tf.cast(2.0 / 3.0, dtype) * mu
        sigma_trial = (
            tf.cast(2.0, dtype) * mu[..., None, None] * eps_e_dev
            + K[..., None, None] * tr_e[..., None, None] * I
        )

        I1 = tf.linalg.trace(sigma_trial)
        s_trial = sigma_trial - (I1 / tf.cast(3.0, dtype))[..., None, None] * I
        s2 = tf.reduce_sum(s_trial * s_trial, axis=[-2, -1])
        q_trial = tf.sqrt(tf.maximum(tf.cast(1.5, dtype) * s2, tiny))

        if epenl_gp is None:
            epenl_softening = kappa_prev
        else:
            epenl_softening = tf.cast(epenl_gp, dtype)
        epenl_softening = tf.stop_gradient(tf.maximum(epenl_softening, tf.cast(0.0, dtype)))

        kappa_s_safe = tf.maximum(kappa_s, tiny)
        exp_soft = tf.exp(-epenl_softening / kappa_s_safe)
        fallback_strength = k_res + (k_peak - k_res) * exp_soft
        k_yield, isotropic_slope = self._isotropic_strength_and_slope(
            epenl_softening, kappa_prev, fallback_strength, 0.0
        )
        H_yield = tf.cast(self.H_nl if self.H_nl is not None else 0.0, dtype)
        nonlocal_mismatch_trial = kappa_prev - epenl_softening
        f_trial = q_trial + alpha * I1 - k_yield - H_yield * nonlocal_mismatch_trial

        # epenl is a separate nonlocal unknown. During this local return update
        # it is treated as fixed, while kappa increases by dgamma; the implicit
        # gradient correction therefore adds H_yield to the consistency slope.
        h_kappa = 1.
        denom = (
            tf.cast(3.0, dtype) * mu
            + tf.cast(9.0, dtype) * K * alpha * beta
            + isotropic_slope * h_kappa
            + H_yield * h_kappa
        )
        denom = tf.maximum(denom, tiny)
        dgamma = tf.nn.relu(f_trial) / denom

        flow_dev = tf.cast(1.5, dtype) * s_trial / q_trial[..., None, None]
        flow = flow_dev + beta * I
        deps_p = dgamma[..., None, None] * flow
        eps_p_trial = 0.5 * (
            eps_p_prev + deps_p + tf.linalg.matrix_transpose(eps_p_prev + deps_p)
        )
        kappa_trial = kappa_prev + dgamma * h_kappa

        yielded = f_trial > tf.cast(0.0, dtype)
        eps_p_new = tf.where(yielded[..., None, None], eps_p_trial, eps_p_prev)
        kappa_new = tf.where(yielded, kappa_trial, kappa_prev)
        eps_e_new = eps - eps_p_new

        tr_new = tf.linalg.trace(eps_e_new)
        eps_dev_new = eps_e_new - (tr_new / tf.cast(3.0, dtype))[..., None, None] * I
        elastic_density = (
            mu * tf.reduce_sum(eps_dev_new * eps_dev_new, axis=[-2, -1])
            + tf.cast(0.5, dtype) * K * tr_new ** 2
        )

        f_return = (
            q_trial - tf.cast(3.0, dtype) * mu * dgamma
            + alpha * (I1 - tf.cast(9.0, dtype) * K * beta * dgamma)
            - k_yield
            - H_yield * (kappa_trial - epenl_softening)
            - isotropic_slope * (kappa_trial - kappa_prev)
        )
        stress_scale = tf.maximum(
            tf.maximum(tf.abs(k_yield), tf.abs(q_trial) + tf.abs(alpha * I1)),
            tf.cast(1.0, dtype),
        )
        plastic_return_info = {
            "model": tf.constant("DP"),
            "yielded": yielded,
            "surface_active": yielded,
            "surface_residual_rel": tf.abs(f_return) / stress_scale,
            "surface_converged": tf.ones_like(yielded),
            "kappa_new": kappa_new,
            "kappa_prev": kappa_prev,
            "epenl_gp": epenl_softening,
            "isotropic_strength": k_yield,
            "isotropic_slope": isotropic_slope,
            "consistent_tangent_available": tf.constant(True),
        }
        return eps_p_new, kappa_new, plastic_return_info

    def extract_boundary_edges(self):
        """
        return:
            edge_nodes: [n_be, 2] int32
        """
        e12 = tf.sort(tf.stack([self.i1, self.i2], axis=1), axis=1)
        e23 = tf.sort(tf.stack([self.i2, self.i3], axis=1), axis=1)
        e31 = tf.sort(tf.stack([self.i3, self.i1], axis=1), axis=1)

        edges = tf.concat([e12, e23, e31], axis=0)  # [3*ne, 2]


        edges_np = edges.numpy()
        edges_view = np.ascontiguousarray(edges_np).view(
            np.dtype((np.void, edges_np.dtype.itemsize * 2))
        )
        _, idx, counts = np.unique(edges_view, return_index=True, return_counts=True)

        boundary_edges = edges_np[idx[counts == 1]]
        return tf.constant(boundary_edges, dtype=tf.int32)

    def get_edges_on_boundary_pair(self, pair, tol=1e-6):
        """
        Return boundary mesh edges for either a tagged line or tagged circle.

        line boundary:
            {"type":"line", "index":i, "geometry": [[xA,yA],[xB,yB]]}
        circle boundary:
            {"type":"circle", "index":i, "geometry": {"center":[cx,cy], "radius":R}}

        The default line tolerance accommodates float32 roundoff on the
        non-axis-aligned Case 10 boundary. For circle boundaries, an edge is selected when both end nodes lie on
        the circle within circle["tol"] if provided, otherwise a conservative
        tolerance based on the mesh scale is used.
        """
        tol = tf.cast(tol, self.compute_dtype)
        btype = _boundary_type(pair)

        edge_nodes = self.boundary_edges  # [n_be, 2]
        xy0 = tf.gather(self.onet.xy_ref, edge_nodes[:, 0])  # [n_be, 2]
        xy1 = tf.gather(self.onet.xy_ref, edge_nodes[:, 1])  # [n_be, 2]

        if btype == "circle":
            circle = _circle_dict(pair)
            center = tf.cast(tf.convert_to_tensor(circle.get("center", circle.get("xc"))), self.compute_dtype)
            radius = tf.cast(circle.get("radius", circle.get("R")), self.compute_dtype)
            radius = tf.maximum(radius, tf.cast(1e-12, self.compute_dtype))

            user_tol = circle.get("tol", None)
            if user_tol is None:
                # Tie the default tolerance to the model length scale instead
                # of a fixed absolute number; explicit circle["tol"] overrides it.
                user_tol = tf.maximum(
                    tf.cast(1e-8, self.compute_dtype),
                    tf.cast(1e-3, self.compute_dtype) * tf.cast(self.l0, self.compute_dtype)
                )
            ctol = tf.maximum(tol, tf.cast(user_tol, self.compute_dtype))

            r0 = tf.sqrt(tf.reduce_sum(tf.square(xy0 - center[None, :]), axis=1))
            r1 = tf.sqrt(tf.reduce_sum(tf.square(xy1 - center[None, :]), axis=1))
            mask = (tf.abs(r0 - radius) <= ctol) & (tf.abs(r1 - radius) <= ctol)
            idx = tf.cast(tf.where(mask)[:, 0], tf.int32)
            return tf.gather(edge_nodes, idx)

        # Legacy/tagged straight line segment.
        line_pair = _line_pair_from_boundary(pair)
        p0 = tf.cast(tf.constant(line_pair[0]), self.compute_dtype)  # [2]
        p1 = tf.cast(tf.constant(line_pair[1]), self.compute_dtype)  # [2]
        d = p1 - p0  # [2]
        L2 = tf.reduce_sum(d * d)


        def point_on_line(pt):
            v = pt - p0[None, :]  # [n_be, 2]
            cross = v[:, 0] * d[1] - v[:, 1] * d[0]  # [n_be]
            return tf.abs(cross) < tol

        on_line_0 = point_on_line(xy0)
        on_line_1 = point_on_line(xy1)


        def point_in_segment(pt):
            v = pt - p0[None, :]
            lam = tf.reduce_sum(v * d[None, :], axis=1) / (L2 + tol)
            return (lam >= -tol) & (lam <= 1.0 + tol)

        in_seg_0 = point_in_segment(xy0)
        in_seg_1 = point_in_segment(xy1)

        mask = on_line_0 & on_line_1 & in_seg_0 & in_seg_1
        idx = tf.cast(tf.where(mask)[:, 0], tf.int32)

        return tf.gather(edge_nodes, idx)

    def build_boundary_quadrature_cache(self):
        """
          - ordered node ids
          - block indices
          - block weights
          - optional tail indices
          - optional tail weights

            cache[(pair_key, rule_str)] = {
                "node_ids": tf.Tensor [n_node],
                "block_idx": tf.Tensor [n_blk, block_nodes],
                "block_w": tf.Tensor [n_blk, block_nodes],
            }
        """
        cache = {}

        for pair in self.onet.boundary_pairs:
            key = self.pair_to_key(pair)
            node_ids = self.get_ordered_boundary_nodes_on_pair(pair).numpy()

            xy_bd = self.onet.xy_ref.numpy()[node_ids] if len(node_ids) > 0 else np.zeros((0, 2), dtype=np.float64)

            if len(node_ids) <= 1:
                for rule_str in ["1", "2", "3"]:
                    cache[(key, rule_str)] = {
                        "node_ids": tf.constant(node_ids, dtype=tf.int32),
                        "block_idx": tf.constant([], shape=(0, 0), dtype=tf.int32),
                        "block_w": tf.constant([], shape=(0, 0), dtype=self.compute_dtype),
                        "tail_idx": tf.constant([], dtype=tf.int32),
                        "tail_w": tf.constant([], dtype=self.compute_dtype),
                    }
                continue

            seg_len = np.linalg.norm(xy_bd[1:] - xy_bd[:-1], axis=1)
            s = np.concatenate([[0.0], np.cumsum(seg_len)], axis=0)  # [n_node]
            n_node = len(node_ids)
            n_seg = n_node - 1

            for rule_str in ["1", "2", "3"]:
                if rule_str == "1":
                    block_nodes = 2
                elif rule_str == "2":
                    block_nodes = 3
                elif rule_str == "3":
                    block_nodes = 4
                else:
                    raise ValueError("rule must be '1', '2', or '3'")

                segs_per_block = block_nodes - 1
                n_blk = n_seg // segs_per_block
                rem_seg = n_seg % segs_per_block

                block_idx_list = []
                block_w_list = []

                for k in range(n_blk):
                    i0 = k * segs_per_block
                    idx = np.arange(i0, i0 + block_nodes, dtype=np.int32)
                    s_loc = s[idx]


                    m = len(s_loc)
                    A = np.vander(s_loc, N=m, increasing=True).T  # [m,m], A[k,j]=s_j^k
                    b = np.array([(s_loc[-1] ** (k + 1) - s_loc[0] ** (k + 1)) / (k + 1) for k in range(m)],
                                 dtype=np.float64)
                    A_reg = A + 1e-12 * np.eye(m)
                    w = np.linalg.solve(A_reg, b)

                    block_idx_list.append(idx)
                    block_w_list.append(w.astype(np.float64))

                if n_blk > 0:
                    block_idx = tf.constant(np.stack(block_idx_list, axis=0), dtype=tf.int32)  # [n_blk, block_nodes]
                    block_w = tf.constant(np.stack(block_w_list, axis=0),
                                          dtype=self.compute_dtype)  # [n_blk, block_nodes]
                else:
                    block_idx = tf.constant([], shape=(0, block_nodes), dtype=tf.int32)
                    block_w = tf.constant([], shape=(0, block_nodes), dtype=self.compute_dtype)

                if rem_seg == 0:
                    tail_idx = tf.constant([], dtype=tf.int32)
                    tail_w = tf.constant([], dtype=self.compute_dtype)
                else:
                    i0 = n_blk * segs_per_block
                    idx = np.arange(i0, n_node, dtype=np.int32)
                    s_loc = s[idx]

                    m = len(s_loc)
                    A = np.vander(s_loc, N=m, increasing=True).T
                    b = np.array([(s_loc[-1] ** (k + 1) - s_loc[0] ** (k + 1)) / (k + 1) for k in range(m)],
                                 dtype=np.float64)
                    A_reg = A + 1e-12 * np.eye(m)
                    w = np.linalg.solve(A_reg, b)

                    tail_idx = tf.constant(idx, dtype=tf.int32)
                    tail_w = tf.constant(w.astype(np.float64), dtype=self.compute_dtype)

                cache[(key, rule_str)] = {
                    "node_ids": tf.constant(node_ids, dtype=tf.int32),
                    "block_idx": block_idx,
                    "block_w": block_w,
                    "tail_idx": tail_idx,
                    "tail_w": tail_w,
                }

        return cache

    def get_boundary_quadrature_data(self, pair, rule="1"):
        key = self.pair_to_key(pair)
        rule_str = str(rule)
        if (key, rule_str) not in self.boundary_quadrature_cache:
            raise KeyError(f"Boundary quadrature cache not found for pair={pair}, rule={rule_str}")
        return self.boundary_quadrature_cache[(key, rule_str)]

    def build_global_boundary_pack(self, rule="1"):
        """
        """
        pair_list = list(self.onet.boundary_pairs)
        n_pair = len(pair_list)

        node_ids_list = []
        n_node_list = []
        tail_idx_list = []
        tail_w_list = []

        block_local_idx_list = []
        block_w_list = []
        block_pair_id_list = []

        max_n_node = 0
        max_tail = 0

        for pid, pair in enumerate(pair_list):
            quad = self.get_boundary_quadrature_data(pair, rule=rule)

            node_ids = quad["node_ids"].numpy()  # [n_node]
            block_idx = quad["block_idx"].numpy()  # [n_blk, k]
            block_w = quad["block_w"].numpy()  # [n_blk, k]
            tail_idx = quad["tail_idx"].numpy()  # [n_tail]
            tail_w = quad["tail_w"].numpy()  # [n_tail]

            node_ids_list.append(node_ids)
            n_node_list.append(len(node_ids))
            tail_idx_list.append(tail_idx)
            tail_w_list.append(tail_w)

            max_n_node = max(max_n_node, len(node_ids))
            max_tail = max(max_tail, len(tail_idx))

            if len(block_idx) > 0:
                block_local_idx_list.append(block_idx)
                block_w_list.append(block_w)
                block_pair_id_list.append(np.full((block_idx.shape[0],), pid, dtype=np.int32))

        # ---- pair-level padded node ids ----
        if max_n_node == 0:
            pair_node_ids = tf.constant([], shape=(0, 0), dtype=tf.int32)
            pair_node_mask = tf.constant([], shape=(0, 0), dtype=tf.bool)
        else:
            pair_node_ids_np = np.zeros((n_pair, max_n_node), dtype=np.int32)
            pair_node_mask_np = np.zeros((n_pair, max_n_node), dtype=bool)

            for pid, node_ids in enumerate(node_ids_list):
                n = len(node_ids)
                if n > 0:
                    pair_node_ids_np[pid, :n] = node_ids
                    pair_node_mask_np[pid, :n] = True

            pair_node_ids = tf.constant(pair_node_ids_np, dtype=tf.int32)  # [P, Nmax]
            pair_node_mask = tf.constant(pair_node_mask_np, dtype=tf.bool)  # [P, Nmax]

        # ---- pair-level padded tail ----
        if max_tail == 0:
            pair_tail_idx = tf.constant([], shape=(n_pair, 0), dtype=tf.int32)
            pair_tail_w = tf.constant([], shape=(n_pair, 0), dtype=self.compute_dtype)
            pair_tail_mask = tf.constant([], shape=(n_pair, 0), dtype=tf.bool)
        else:
            pair_tail_idx_np = np.zeros((n_pair, max_tail), dtype=np.int32)
            pair_tail_w_np = np.zeros((n_pair, max_tail), dtype=np.float64)
            pair_tail_mask_np = np.zeros((n_pair, max_tail), dtype=bool)

            for pid, (tail_idx, tail_w) in enumerate(zip(tail_idx_list, tail_w_list)):
                nt = len(tail_idx)
                if nt > 0:
                    pair_tail_idx_np[pid, :nt] = tail_idx
                    pair_tail_w_np[pid, :nt] = tail_w
                    pair_tail_mask_np[pid, :nt] = True

            pair_tail_idx = tf.constant(pair_tail_idx_np, dtype=tf.int32)  # [P, Tmax]
            pair_tail_w = tf.constant(pair_tail_w_np, dtype=self.compute_dtype)  # [P, Tmax]
            pair_tail_mask = tf.constant(pair_tail_mask_np, dtype=tf.bool)  # [P, Tmax]

        # ---- global block tensors ----
        if len(block_local_idx_list) == 0:
            global_block_local_idx = tf.constant([], shape=(0, 0), dtype=tf.int32)
            global_block_w = tf.constant([], shape=(0, 0), dtype=self.compute_dtype)
            global_block_pair_id = tf.constant([], dtype=tf.int32)
        else:
            global_block_local_idx = tf.constant(np.concatenate(block_local_idx_list, axis=0),
                                                 dtype=tf.int32)  # [Nb, k]
            global_block_w = tf.constant(np.concatenate(block_w_list, axis=0), dtype=self.compute_dtype)  # [Nb, k]
            global_block_pair_id = tf.constant(np.concatenate(block_pair_id_list, axis=0), dtype=tf.int32)  # [Nb]

        return {
            "rule": str(rule),
            "n_pair": n_pair,
            "pair_node_ids": pair_node_ids,  # [P, Nmax]
            "pair_node_mask": pair_node_mask,  # [P, Nmax]
            "pair_tail_idx": pair_tail_idx,  # [P, Tmax]
            "pair_tail_w": pair_tail_w,  # [P, Tmax]
            "pair_tail_mask": pair_tail_mask,  # [P, Tmax]
            "global_block_local_idx": global_block_local_idx,  # [Nb, k]
            "global_block_w": global_block_w,  # [Nb, k]
            "global_block_pair_id": global_block_pair_id,  # [Nb]
        }

class CombinedNetDP(CombinedNet):
    """Elasto-plastic physics processor for DP, MC, and HB materials."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


class CosineSchedule(tf.keras.optimizers.schedules.LearningRateSchedule):
    """Single-cycle cosine learning-rate schedule."""

    def __init__(self, initial_value, first_decay_steps, alpha=0.0,
                 dtype=float_accu, name="assignable_cosine_lr"):
        super().__init__()

        self.lr = tf.Variable(
            initial_value,
            trainable=False,
            dtype=dtype,
            name=name
        )

        self.first_decay_steps = tf.constant(
            first_decay_steps,
            dtype=dtype
        )

        self.alpha = tf.constant(alpha, dtype=dtype)

    def __call__(self, step):
        dtype = self.lr.dtype

        step = tf.cast(step, dtype)
        first_decay_steps = tf.maximum(
            tf.cast(self.first_decay_steps, dtype),
            tf.cast(1.0, dtype)
        )

        completed_fraction = step / first_decay_steps
        completed_fraction = completed_fraction - tf.floor(completed_fraction)

        cosine_decayed = tf.cast(0.5, dtype) * (
            tf.cast(1.0, dtype) + tf.cos(tf.constant(np.pi, dtype=dtype) * completed_fraction)
        )

        decayed = (
            (tf.cast(1.0, dtype) - self.alpha) * cosine_decayed
            + self.alpha
        )

        return self.lr * decayed

    def assign(self, value):
        self.lr.assign(tf.cast(value, self.lr.dtype))

    @property
    def value(self):
        return self.lr

class PINNTrainer:
    def __init__(self, physics, coordinates, scale_energy,
                 keep_training_flag, training_cfg, adam_cfg):
        self.physics = physics
        dtype = physics.compute_dtype
        self.coordinates = tf.cast(coordinates, dtype)
        self.var_bc = physics.onet.uv_bc
        self.scale_energy = tf.cast(scale_energy, dtype)
        self.keep_training_flag = keep_training_flag
        self.training_cfg = training_cfg
        self.adam_cfg = adam_cfg
        self.iteration = tf.Variable(0, trainable=False, dtype=tf.int64)

    def _zero_scalar_state(self):
        return tf.zeros(
            [
                1,
                tf.shape(self.physics.i1)[0],
                tf.shape(self.physics.lmbdas)[0],
            ],
            dtype=self.physics.compute_dtype,
        )

    def _zero_tensor_state(self):
        scalar = self._zero_scalar_state()
        return tf.zeros(
            tf.concat([tf.shape(scalar), [3, 3]], axis=0),
            dtype=self.physics.compute_dtype,
        )

    def _load_state(self, name, previous_time, fallback):
        path = f"record/{name}_{float(previous_time):.2f}.tfr"
        if previous_time != 0.0 and os.path.exists(path):
            return tf.io.parse_tensor(tf.io.read_file(path), out_type=float_accu)
        return fallback

    def _forward(self):
        return self.physics(
            self.coordinates,
            var_bc_new=self.var_bc,
            eps_p_prev=self.eps_p_prev,
            kappa_prev=self.kappa_prev,
            backstress_prev=self.backstress_prev,
        )

    @staticmethod
    def _scale_norm(gradients, target=1.0):
        gradients = list(gradients)
        gradient_norm = tf.linalg.global_norm(gradients)
        dtype = gradients[0].dtype
        scale = tf.cast(target, dtype) / (
            tf.cast(gradient_norm, dtype) + tf.cast(1e-12, dtype)
        )
        return [gradient * scale for gradient in gradients]

    def monolithic_loss(self):
        with tf.GradientTape() as tape:
            output = self._forward()
            strain_energy = output["E_elastic"] * self.scale_energy
            nonlocal_energy = output["E_xi"] * self.scale_energy
            external_work = output["W_trac"] * self.scale_energy
            loss = strain_energy + nonlocal_energy - external_work
        variables = self.physics.onet.trainable_variables
        gradients = tape.gradient(
            loss, variables, unconnected_gradients=tf.UnconnectedGradients.ZERO
        )
        gradients = self._scale_norm(gradients, target=1.0)
        return loss, strain_energy, nonlocal_energy, external_work, gradients

    @tf.function(reduce_retracing=True)
    def _train_graph(self, epochs):
        first_epoch = tf.constant(1, dtype=tf.int32)
        print_interval = tf.constant(500, dtype=tf.int32)

        def condition(epoch, loss):
            del loss
            return epoch < epochs

        def body(epoch, previous_loss):
            del previous_loss
            loss, strain_energy, nonlocal_energy, external_work, gradients = (
                self.monolithic_loss()
            )
            self.optimizer.apply_gradients(
                zip(gradients, self.physics.onet.trainable_variables)
            )
            completed_epoch = epoch + 1
            self.iteration.assign_add(1)

            should_print = tf.logical_or(
                tf.logical_or(
                    tf.equal(completed_epoch, first_epoch),
                    tf.equal(tf.math.floormod(completed_epoch, print_interval), 0),
                ),
                tf.equal(completed_epoch, epochs),
            )

            def print_loss():
                tf.print(
                    "Epoch", completed_epoch, "/", epochs,
                    "| strain_energy =", strain_energy,
                    "| nonlocal_energy =", nonlocal_energy,
                    "| external_work =", external_work,
                    "| loss =", loss,
                )
                return tf.constant(0, dtype=tf.int32)

            tf.cond(
                should_print,
                print_loss,
                lambda: tf.constant(0, dtype=tf.int32),
            )
            return completed_epoch, loss

        _, final_loss = tf.while_loop(
            condition,
            body,
            loop_vars=(
                tf.constant(0, dtype=tf.int32),
                tf.constant(0.0, dtype=self.physics.compute_dtype),
            ),
            parallel_iterations=1,
        )
        return final_loss

    def _train(self):
        epochs = int(self.training_cfg["epochs"])
        schedule = CosineSchedule(
            self.training_cfg["initial_lr"],
            epochs,
            self.training_cfg["alpha"],
            self.physics.compute_dtype,
            "cosine_lr",
        )
        self.optimizer = tf.keras.optimizers.Adam(
            learning_rate=schedule,
            name="adam_monolithic",
            **self.adam_cfg,
        )
        self.optimizer.build(self.physics.onet.trainable_variables)
        return self._train_graph(tf.constant(epochs, dtype=tf.int32))

    def _save_state(self, time_value):
        output = self._forward()
        time_text = f"{float(time_value):.2f}"
        tf.io.write_file(
            f"record/kappa_prev_{time_text}.tfr",
            tf.io.serialize_tensor(output["kappa_new"]),
        )
        tf.io.write_file(
            f"record/eps_p_prev_{time_text}.tfr",
            tf.io.serialize_tensor(output["eps_p_new"]),
        )
        tf.io.write_file(
            f"record/backstress_prev_{time_text}.tfr",
            tf.io.serialize_tensor(output["backstress_new"]),
        )
        return output

    def _print_plastic_summary(self, output, time_value):
        yielded = np.asarray(output["yielded"]).astype(bool).reshape(-1)
        total_count = int(yielded.size)
        plastic_count = int(np.count_nonzero(yielded))

        def mask(name):
            value = output.get(name)
            if value is None:
                return np.zeros(total_count, dtype=bool)
            value = np.asarray(value).astype(bool).reshape(-1)
            if value.size != total_count:
                return np.zeros(total_count, dtype=bool)
            return value

        surface = mask("surface_active") & yielded
        edge = (
            mask("edge_upper_active") | mask("edge_lower_active")
        ) & yielded
        apex = mask("apex_return") & yielded

        def percentage(active):
            if plastic_count == 0:
                return 0.0
            return 100.0 * int(np.count_nonzero(active)) / plastic_count

        model = output.get("model", self.physics.plastic_model)
        if hasattr(model, "numpy"):
            model = model.numpy()
        if isinstance(model, np.ndarray):
            model = model.reshape(-1)[0]
        if isinstance(model, bytes):
            model = model.decode("utf-8")

        plastic_ratio = (
            100.0 * plastic_count / total_count if total_count else 0.0
        )
        print(f"\n[Plastic summary | t={float(time_value):g}s | model={model}]")
        print(
            f"  Plastic Gauss points : {plastic_count} / {total_count} "
            f"({plastic_ratio:.2f}%)"
        )
        print("  Active sets (% of plastic points)")
        print(f"    Surface       : {percentage(surface):6.2f}%")
        print(f"    Edge          : {percentage(edge):6.2f}%")
        print(f"    Apex          : {percentage(apex):6.2f}%", flush=True)

    def fit(self, time_value, previous_time):
        os.makedirs("record", exist_ok=True)
        self.physics.onet.t = time_value
        self.kappa_prev = self._load_state(
            "kappa_prev", previous_time, self._zero_scalar_state()
        )
        self.eps_p_prev = self._load_state(
            "eps_p_prev", previous_time, self._zero_tensor_state()
        )
        self.backstress_prev = self._load_state(
            "backstress_prev", previous_time, self._zero_tensor_state()
        )

        self._forward()
        checkpoint_time = (
            self.keep_training_flag[1]
            if self.keep_training_flag[0]
            else previous_time
        )
        checkpoint = f"record/ckpt_{float(checkpoint_time):.2f}.weights.h5"
        if checkpoint_time != 0.0 and os.path.exists(checkpoint):
            self.physics.load_weights(checkpoint)

        start = timelib.time()
        loss = self._train()
        elapsed = timelib.time() - start
        output = self._save_state(time_value)
        self.physics.save_weights(
            f"record/ckpt_{float(time_value):.2f}.weights.h5"
        )
        self.keep_training_flag[0] = False
        tf.print(
            "Training complete:",
            "| t =", time_value,
            "| loss =", loss,
            "| seconds =", elapsed,
        )
        self._print_plastic_summary(output, time_value)


