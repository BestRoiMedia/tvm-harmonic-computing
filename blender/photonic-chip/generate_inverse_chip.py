import bpy
import bmesh
import math
import os
import numpy as np
from mathutils import Vector

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT_DIR, exist_ok=True)
BLEND_PATH = os.path.join(OUT_DIR, "inverse_photonic_chip.blend")
RENDER_HERO_PATH = os.path.join(OUT_DIR, "inverse_photonic_chip_hero.png")
RENDER_TOP_PATH = os.path.join(OUT_DIR, "inverse_photonic_chip_top.png")


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_render(samples=96, res_x=1600, res_y=1100):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    # Try Metal GPU on Apple Silicon, fall back gracefully to CPU
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        gpu_found = False
        for d in prefs.devices:
            if d.type == "METAL":
                d.use = True
                gpu_found = True
            else:
                d.use = False
        scene.cycles.device = "GPU" if gpu_found else "CPU"
    except Exception:
        scene.cycles.device = "CPU"

    # Color management for rich contrast & glow highlights
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = 0.15


def make_silicon_material():
    mat = bpy.data.materials.new("Crystalline_Silicon")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    bump = nt.nodes.new("ShaderNodeBump")

    lw.inputs["Blend"].default_value = 0.35
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.30, 0.35, 0.44, 1.0)
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = (0.58, 0.72, 0.90, 1.0)

    bsdf.inputs["Metallic"].default_value = 0.93
    bsdf.inputs["Roughness"].default_value = 0.16
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.55
        bsdf.inputs["Coat Roughness"].default_value = 0.06

    noise.inputs["Scale"].default_value = 35.0
    noise.inputs["Detail"].default_value = 4.0
    bump.inputs["Strength"].default_value = 0.015
    bump.inputs["Distance"].default_value = 0.01

    nt.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_substrate_material():
    mat = bpy.data.materials.new("SiO2_Substrate")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.018, 0.025, 0.042, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.12
    bsdf.inputs["Roughness"].default_value = 0.09
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.85
        bsdf.inputs["Coat Roughness"].default_value = 0.04
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_interposer_material():
    mat = bpy.data.materials.new("Dark_Ceramic_Interposer")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.032, 0.036, 0.045, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.65
    bsdf.inputs["Roughness"].default_value = 0.34
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_gold_material():
    mat = bpy.data.materials.new("Micro_Gold_Contact")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.94, 0.72, 0.28, 1.0)
    bsdf.inputs["Metallic"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = 0.18
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_emission_material(name, color_rgb, strength=14.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*color_rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.1
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*color_rgb, 1.0)
        bsdf.inputs["Emission Strength"].default_value = strength
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def compute_inverse_design_field(nx=320, ny=280, half_w=4.4, half_h=3.6):
    """
    Generate an authentic adjoint/inverse-design photonic silicon topology:
    - High-frequency multi-wavelength electromagnetic interference between 1 input port and 3 output ports
    - ~40-70 intricate organic resonant cavities, sinuous curved bridges, and teardrop voids (~55% fill factor)
    - Seamless connection into the left input waveguide and 3 right output waveguides
    """
    xs = np.linspace(-half_w, half_w, nx)
    ys = np.linspace(-half_h, half_h, ny)
    X, Y = np.meshgrid(xs, ys)

    # Distance from input port and 3 demultiplexed output ports
    in_pt = (-3.55, 0.0)
    out_pts = [(3.55, 2.0), (3.55, 0.0), (3.55, -2.0)]

    r_in = np.sqrt((X - in_pt[0]) ** 2 + (Y - in_pt[1]) ** 2 + 0.08)
    r_o0 = np.sqrt((X - out_pts[0][0]) ** 2 + (Y - out_pts[0][1]) ** 2 + 0.08)
    r_o1 = np.sqrt((X - out_pts[1][0]) ** 2 + (Y - out_pts[1][1]) ** 2 + 0.08)
    r_o2 = np.sqrt((X - out_pts[2][0]) ** 2 + (Y - out_pts[2][1]) ** 2 + 0.08)

    # Multi-wavelength adjoint interference fringes (realistic Stanford/SPINS-style organic labyrinth)
    w0 = np.cos(7.8 * (r_in + r_o0) - 0.5)
    w1 = np.cos(9.4 * (r_in + r_o1) + 0.7)
    w2 = np.cos(6.6 * (r_in + r_o2) + 1.9)

    # Domain-warped organic photonic-crystal modulation for sinuous coral-like channels
    wx = X + 0.28 * np.sin(2.1 * Y + 0.6 * X)
    wy = Y + 0.28 * np.cos(2.3 * X - 0.5 * Y)
    organic = (
        0.52 * np.sin(5.8 * wx) * np.cos(5.4 * wy)
        + 0.34 * np.cos(4.2 * (wx + wy) + 0.9 * np.sin(3.1 * (wx - wy)))
        + 0.26 * np.sin(6.8 * wy - 2.4 * wx)
    )

    core_field = 0.44 * w0 + 0.40 * w1 + 0.44 * w2 + 0.72 * organic

    # Smooth squircle design region envelope [-3.35, 3.35] x [-2.85, 2.85]
    rx = np.abs(X) / 3.35
    ry = np.abs(Y) / 2.85
    squircle = (rx**8 + ry**8) ** (1.0 / 8.0)
    design_mask = np.clip(1.0 - (squircle - 0.92) / 0.11, 0.0, 1.0)

    # Balanced threshold (~54% silicon / ~46% etched organic voids)
    field = (core_field + 0.10) * design_mask - (1.0 - design_mask) * 1.6

    # Gentle organic bias along the 3 routing corridors so ports connect smoothly without flooding cavities
    def bezier_bias(p0, p1, p2, width=0.22, strength=0.38):
        best = np.full_like(X, 1e9)
        for t in np.linspace(0.0, 1.0, 56):
            bx = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t**2 * p2[0]
            by = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t**2 * p2[1]
            d2 = (X - bx) ** 2 + (Y - by) ** 2
            best = np.minimum(best, d2)
        return strength * np.exp(-best / (2.0 * width**2))

    corridor_bias = (
        bezier_bias((-3.45, 0.0), (-0.4, 1.05), (3.45, 2.0), width=0.26, strength=0.34)
        + bezier_bias((-3.45, 0.0), (0.0, 0.0), (3.45, 0.0), width=0.24, strength=0.30)
        + bezier_bias((-3.45, 0.0), (-0.4, -1.05), (3.45, -2.0), width=0.26, strength=0.34)
    )
    field = field + corridor_bias * design_mask

    # Clean straight input waveguide (left) and 3 output waveguides (right)
    in_wg = np.where((X >= -4.22) & (X <= -3.10), 0.25 - np.abs(Y), -1.0)
    out_wg0 = np.where((X >= 3.10) & (X <= 4.22), 0.23 - np.abs(Y - 2.0), -1.0)
    out_wg1 = np.where((X >= 3.10) & (X <= 4.22), 0.23 - np.abs(Y - 0.0), -1.0)
    out_wg2 = np.where((X >= 3.10) & (X <= 4.22), 0.23 - np.abs(Y + 2.0), -1.0)

    field = np.maximum(field, in_wg * 3.5)
    field = np.maximum(field, out_wg0 * 3.5)
    field = np.maximum(field, out_wg1 * 3.5)
    field = np.maximum(field, out_wg2 * 3.5)

    # 3x3 separable Gaussian smoothing for crisp, manufacturable curvature
    for _ in range(2):
        padded = np.pad(field, 1, mode="edge")
        field = (
            padded[:-2, :-2]
            + 2 * padded[:-2, 1:-1]
            + padded[:-2, 2:]
            + 2 * padded[1:-1, :-2]
            + 4 * padded[1:-1, 1:-1]
            + 2 * padded[1:-1, 2:]
            + padded[2:, :-2]
            + 2 * padded[2:, 1:-1]
            + padded[2:, 2:]
        ) / 16.0

    # Strictly negative border so all marching-squares contours close cleanly
    field[0, :] = -1.0
    field[-1, :] = -1.0
    field[:, 0] = -1.0
    field[:, -1] = -1.0

    return xs, ys, field


def marching_squares_contours(xs, ys, field, level=0.0):
    """Extract closed contour loops from a 2D scalar field using Marching Squares."""
    ny, nx = field.shape
    segments = []

    def interp(p1, p2, v1, v2):
        dv = v2 - v1
        t = 0.5 if abs(dv) < 1e-12 else (level - v1) / dv
        t = max(0.0, min(1.0, t))
        return (p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1]))

    # Lookup table of edge pairs per 4-bit case (bottom-left, bottom-right, top-right, top-left)
    # Edges: 0=bottom, 1=right, 2=top, 3=left
    TABLE = {
        0: [],
        1: [(3, 0)],
        2: [(0, 1)],
        3: [(3, 1)],
        4: [(1, 2)],
        5: [(3, 2), (0, 1)],
        6: [(0, 2)],
        7: [(3, 2)],
        8: [(2, 3)],
        9: [(2, 0)],
        10: [(0, 3), (2, 1)],
        11: [(2, 1)],
        12: [(1, 3)],
        13: [(1, 0)],
        14: [(0, 3)],
        15: [],
    }

    for j in range(ny - 1):
        y0, y1 = ys[j], ys[j + 1]
        for i in range(nx - 1):
            v0 = field[j, i]
            v1 = field[j, i + 1]
            v2 = field[j + 1, i + 1]
            v3 = field[j + 1, i]
            idx = (
                (1 if v0 >= level else 0)
                | (2 if v1 >= level else 0)
                | (4 if v2 >= level else 0)
                | (8 if v3 >= level else 0)
            )
            edges = TABLE[idx]
            if not edges:
                continue
            x0, x1 = xs[i], xs[i + 1]
            pts = {
                0: interp((x0, y0), (x1, y0), v0, v1),
                1: interp((x1, y0), (x1, y1), v1, v2),
                2: interp((x1, y1), (x0, y1), v2, v3),
                3: interp((x0, y1), (x0, y0), v3, v0),
            }
            for e_a, e_b in edges:
                segments.append((pts[e_a], pts[e_b]))

    # Stitch segments into closed loops using quantized endpoints
    def key(p):
        return (round(p[0], 5), round(p[1], 5))

    adj = {}
    for a, b in segments:
        ka, kb = key(a), key(b)
        if ka == kb:
            continue
        adj.setdefault(ka, []).append((kb, b))
        adj.setdefault(kb, []).append((ka, a))

    visited_edges = set()
    loops = []

    for start_k, neighbors in adj.items():
        for next_k, next_pt in neighbors:
            edge = (start_k, next_k) if start_k < next_k else (next_k, start_k)
            if edge in visited_edges:
                continue
            loop = [start_k]
            visited_edges.add(edge)
            curr = next_k
            prev = start_k
            while curr != start_k:
                loop.append(curr)
                nxt = None
                for cand_k, _ in adj.get(curr, []):
                    e2 = (curr, cand_k) if curr < cand_k else (cand_k, curr)
                    if e2 not in visited_edges and cand_k != prev:
                        nxt = cand_k
                        visited_edges.add(e2)
                        break
                if nxt is None:
                    # Try closing edge back to start
                    e_close = (curr, start_k) if curr < start_k else (start_k, curr)
                    if e_close not in visited_edges:
                        visited_edges.add(e_close)
                    break
                prev, curr = curr, nxt
            if len(loop) >= 8:
                loops.append(loop)

    return loops


def smooth_loop(pts, iterations=3):
    arr = np.array(pts, dtype=np.float64)
    for _ in range(iterations):
        prev_p = np.roll(arr, 1, axis=0)
        next_p = np.roll(arr, -1, axis=0)
        arr = 0.5 * arr + 0.25 * (prev_p + next_p)
    # Decimate lightly if very dense to keep geometry crisp & lightweight
    if len(arr) > 40:
        arr = arr[::2]
    return arr


def build_inverse_silicon_core(mat_silicon, z_base=0.0):
    xs, ys, field = compute_inverse_design_field()
    loops = marching_squares_contours(xs, ys, field, level=0.0)

    curve_data = bpy.data.curves.new("Inverse_Silicon_Core_Curve", type="CURVE")
    curve_data.dimensions = "2D"
    curve_data.fill_mode = "BOTH"
    curve_data.extrude = 0.17
    curve_data.bevel_depth = 0.014
    curve_data.bevel_resolution = 3
    curve_data.resolution_u = 2

    kept = 0
    for loop in loops:
        sm = smooth_loop(loop, iterations=2)
        if len(sm) < 6:
            continue
        # Skip tiny speckle artifacts by bounding box
        span = (sm[:, 0].max() - sm[:, 0].min()) + (sm[:, 1].max() - sm[:, 1].min())
        if span < 0.08:
            continue
        spline = curve_data.splines.new("POLY")
        spline.points.add(len(sm) - 1)
        for idx, (x, y) in enumerate(sm):
            spline.points[idx].co = (float(x), float(y), 0.0, 1.0)
        spline.use_cyclic_u = True
        kept += 1

    obj = bpy.data.objects.new("Inverse_Silicon_Core", curve_data)
    obj.location = (0.0, 0.0, z_base + 0.18)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat_silicon)
    print(f"Created inverse-designed silicon core with {kept} organic contour loops.")
    return obj


def add_beveled_box(name, size, location, mat, bevel_width=0.04, bevel_segs=3):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    bm.to_mesh(mesh)
    bm.free()

    obj.location = Vector(location)
    if bevel_width > 0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel_width
        mod.segments = bevel_segs
        mod.limit_method = "ANGLE"
    for p in mesh.polygons:
        p.use_smooth = True
    obj.data.materials.append(mat)
    return obj


def build_grating_couplers(mat_silicon, z_top=0.0):
    """Add crisp nanophotonic grating couplers on the left input and 3 right outputs."""
    ports = [(-4.75, 0.0, True), (4.75, 2.0, False), (4.75, 0.0, False), (4.75, -2.0, False)]
    for idx, (px, py, is_in) in enumerate(ports):
        # Tapered waveguide pad
        add_beveled_box(
            f"Grating_Base_{idx}",
            size=(1.15, 0.72, 0.14),
            location=(px, py, z_top + 0.07),
            mat=mat_silicon,
            bevel_width=0.015,
            bevel_segs=2,
        )
        # Fine photonic grating ribs
        for g in range(7):
            gx = px - 0.36 + g * 0.12
            add_beveled_box(
                f"Grating_Rib_{idx}_{g}",
                size=(0.055, 0.66, 0.22),
                location=(gx, py, z_top + 0.18),
                mat=mat_silicon,
                bevel_width=0.008,
                bevel_segs=2,
            )


def build_gold_electrodes(mat_gold, z_top=0.0):
    """Add micro electro-optic gold tuning pads & traces along top and bottom borders."""
    for side_idx, sign in enumerate([-1.0, 1.0]):
        y_pad = sign * 4.55
        for i in range(6):
            x_pos = -3.0 + i * 1.2
            # Outer gold bond pad
            add_beveled_box(
                f"Gold_Pad_{side_idx}_{i}",
                size=(0.68, 0.68, 0.09),
                location=(x_pos, y_pad, z_top + 0.045),
                mat=mat_gold,
                bevel_width=0.015,
                bevel_segs=2,
            )
            # Thin trace running toward the inverse-designed core
            y_trace_mid = sign * 3.68
            add_beveled_box(
                f"Gold_Trace_{side_idx}_{i}",
                size=(0.11, 1.15, 0.06),
                location=(x_pos, y_trace_mid, z_top + 0.03),
                mat=mat_gold,
                bevel_width=0.008,
                bevel_segs=2,
            )
            # Micro contact tip near core boundary
            add_beveled_box(
                f"Gold_Tip_{side_idx}_{i}",
                size=(0.24, 0.24, 0.08),
                location=(x_pos, sign * 3.08, z_top + 0.04),
                mat=mat_gold,
                bevel_width=0.012,
                bevel_segs=2,
            )

    # Corner alignment fiducial marks (classic semiconductor lithography crosses)
    for cx in (-5.0, 5.0):
        for cy in (-4.55, 4.55):
            add_beveled_box(
                f"Fiducial_H_{cx}_{cy}",
                size=(0.45, 0.07, 0.05),
                location=(cx, cy, z_top + 0.025),
                mat=mat_gold,
                bevel_width=0.006,
                bevel_segs=1,
            )
            add_beveled_box(
                f"Fiducial_V_{cx}_{cy}",
                size=(0.07, 0.45, 0.05),
                location=(cx, cy, z_top + 0.025),
                mat=mat_gold,
                bevel_width=0.006,
                bevel_segs=1,
            )


def build_photonic_wave_path(name, points, mat, radius=0.055):
    curve_data = bpy.data.curves.new(name + "_Curve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = radius
    curve_data.bevel_resolution = 5
    curve_data.resolution_u = 16

    spline = curve_data.splines.new("NURBS")
    spline.points.add(len(points) - 1)
    for i, (x, y, z) in enumerate(points):
        spline.points[i].co = (x, y, z, 1.0)
    spline.use_endpoint_u = True

    obj = bpy.data.objects.new(name, curve_data)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def build_em_wave_floor(z_top=0.0):
    """Create a glowing electromagnetic standing-wave intensity layer inside the etched silicon cavities."""
    res_x, res_y = 512, 420
    half_w, half_h = 4.6, 3.6
    xs = np.linspace(-half_w, half_w, res_x)
    ys = np.linspace(-half_h, half_h, res_y)
    X, Y = np.meshgrid(xs, ys)

    # Distance to 3 curved photonic routing paths from input (-4.2, 0) to 3 right outputs
    def path_envelope(p0, p1, p2, width=0.58):
        best = np.full_like(X, 1e9)
        for t in np.linspace(0.0, 1.0, 64):
            bx = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t**2 * p2[0]
            by = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t**2 * p2[1]
            best = np.minimum(best, (X - bx) ** 2 + (Y - by) ** 2)
        return np.exp(-best / (2.0 * width**2))

    env_cyan = path_envelope((-4.2, 0.0), (-0.4, 1.15), (4.2, 2.0), width=0.68)
    env_violet = path_envelope((-4.2, 0.0), (0.0, 0.0), (4.2, 0.0), width=0.58)
    env_amber = path_envelope((-4.2, 0.0), (-0.4, -1.15), (4.2, -2.0), width=0.68)

    # Standing-wave interference ripples along each channel
    r_in = np.sqrt((X + 3.6) ** 2 + Y**2 + 0.1)
    ripple_c = 0.55 + 0.45 * np.cos(8.5 * r_in - 1.2 * Y) ** 2
    ripple_v = 0.55 + 0.45 * np.cos(10.0 * r_in) ** 2
    ripple_a = 0.55 + 0.45 * np.cos(7.2 * r_in + 1.2 * Y) ** 2

    # Soft mask inside the design area + waveguide ports
    mask_x = np.clip(1.0 - np.maximum(0.0, np.abs(X) - 4.1) / 0.45, 0.0, 1.0)
    mask_y = np.clip(1.0 - np.maximum(0.0, np.abs(Y) - 2.95) / 0.55, 0.0, 1.0)
    mask = mask_x * mask_y

    # RGB emission colors: Cyan (top), Violet (center), Amber (bottom)
    I_c = env_cyan * ripple_c * mask
    I_v = env_violet * ripple_v * mask
    I_a = env_amber * ripple_a * mask

    R = np.clip(0.08 * I_c + 0.65 * I_v + 1.00 * I_a, 0.0, 1.0)
    G = np.clip(0.88 * I_c + 0.22 * I_v + 0.52 * I_a, 0.0, 1.0)
    B = np.clip(1.00 * I_c + 1.00 * I_v + 0.06 * I_a, 0.0, 1.0)
    A = np.clip(np.maximum.reduce([I_c, I_v, I_a]) * 1.15, 0.0, 1.0)

    rgba = np.stack([R, G, B, A], axis=-1).astype(np.float32)

    img = bpy.data.images.new("EM_Wave_Field", width=res_x, height=res_y, alpha=True, float_buffer=True)
    img.pixels.foreach_set(rgba.ravel())
    img.pack()

    mat = bpy.data.materials.new("EM_Wave_Glow")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    emit = nt.nodes.new("ShaderNodeEmission")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    emit.inputs["Strength"].default_value = 3.2

    nt.links.new(tex.outputs["Color"], emit.inputs["Color"])
    nt.links.new(tex.outputs["Alpha"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    # Create thin glowing wave-field plane sitting just above the SiO2 wafer inside etched gaps
    mesh = bpy.data.meshes.new("EM_Wave_Plane_Mesh")
    obj = bpy.data.objects.new("EM_Wave_Field_Glow", mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    v0 = bm.verts.new((-half_w, -half_h, z_top + 0.018))
    v1 = bm.verts.new((half_w, -half_h, z_top + 0.018))
    v2 = bm.verts.new((half_w, half_h, z_top + 0.018))
    v3 = bm.verts.new((-half_w, half_h, z_top + 0.018))
    f = bm.faces.new((v0, v1, v2, v3))
    uv_layer = bm.loops.layers.uv.new("UVMap")
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for loop, uv in zip(f.loops, uvs):
        loop[uv_layer].uv = uv
    bm.to_mesh(mesh)
    bm.free()
    obj.data.materials.append(mat)
    return obj


def build_light_pulses(z_top=0.0):
    """Luminous photonic wave pulses routing from input through the organic core to 3 outputs."""
    build_em_wave_floor(z_top=z_top)
    z_mid = z_top + 0.24
    mat_cyan = make_emission_material("Wave_Cyan", (0.08, 0.90, 1.0), strength=14.0)
    mat_violet = make_emission_material("Wave_Violet", (0.70, 0.28, 1.0), strength=14.0)
    mat_amber = make_emission_material("Wave_Amber", (1.0, 0.56, 0.08), strength=14.0)
    mat_in = make_emission_material("Wave_Input", (0.75, 0.96, 1.0), strength=16.0)

    # Input beam into left grating coupler
    build_photonic_wave_path(
        "Beam_Input",
        [(-5.45, 0.0, z_mid), (-4.2, 0.0, z_mid), (-3.2, 0.0, z_mid)],
        mat_in,
        radius=0.052,
    )
    # Output beams emerging cleanly from right grating couplers
    build_photonic_wave_path(
        "Beam_Out_Cyan",
        [(3.2, 2.0, z_mid), (4.2, 2.0, z_mid), (5.45, 2.0, z_mid)],
        mat_cyan,
        radius=0.048,
    )
    build_photonic_wave_path(
        "Beam_Out_Violet",
        [(3.2, 0.0, z_mid), (4.2, 0.0, z_mid), (5.45, 0.0, z_mid)],
        mat_violet,
        radius=0.048,
    )
    build_photonic_wave_path(
        "Beam_Out_Amber",
        [(3.2, -2.0, z_mid), (4.2, -2.0, z_mid), (5.45, -2.0, z_mid)],
        mat_amber,
        radius=0.048,
    )


def build_studio_and_lights():
    # World dark ambient backdrop
    world = bpy.data.worlds.new("Photonic_Lab_World")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.012, 0.016, 0.026, 1.0)
    bg.inputs["Strength"].default_value = 0.6

    # Dark studio tabletop underneath the interposer
    mat_floor = bpy.data.materials.new("Studio_Floor")
    mat_floor.use_nodes = True
    bsdf = mat_floor.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.015, 0.018, 0.026, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.28
    bsdf.inputs["Metallic"].default_value = 0.15
    add_beveled_box("Studio_Floor", size=(80.0, 80.0, 0.2), location=(0.0, 0.0, -1.35), mat=mat_floor, bevel_width=0.0)

    def add_area_light(name, loc, target, energy, color, size_x, size_y):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.color = color
        ld.shape = "RECTANGLE"
        ld.size = size_x
        ld.size_y = size_y
        obj = bpy.data.objects.new(name, ld)
        obj.location = Vector(loc)
        direction = Vector(target) - obj.location
        obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(obj)
        return obj

    # Grazing cool key light from front-left (highlights all organic micro-bevels)
    add_area_light("Key_Light", (-9.0, -8.0, 8.5), (0.0, 0.0, 0.2), 1150.0, (0.82, 0.92, 1.0), 8.0, 5.0)
    # Warm rim light from back-right (sculpts metallic ridges & gold pads)
    add_area_light("Rim_Light", (9.5, 8.5, 6.0), (0.0, 0.0, 0.2), 900.0, (1.0, 0.84, 0.62), 7.0, 4.0)
    # Soft overhead fill light so top silicon facets catch clean metallic sheen
    add_area_light("Top_Fill", (1.5, -2.0, 12.0), (0.0, 0.0, 0.0), 420.0, (0.72, 0.84, 1.0), 10.0, 8.0)


def create_camera(name, loc, target, lens=65.0, dof_fstop=5.6):
    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = lens
    cam_data.dof.use_dof = True
    cam_data.dof.focus_distance = (Vector(target) - Vector(loc)).length
    cam_data.dof.aperture_fstop = dof_fstop
    cam_obj = bpy.data.objects.new(name, cam_data)
    cam_obj.location = Vector(loc)
    direction = Vector(target) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(cam_obj)
    return cam_obj


def main():
    clear_scene()
    setup_render(samples=96, res_x=1600, res_y=1100)

    mat_silicon = make_silicon_material()
    mat_substrate = make_substrate_material()
    mat_interposer = make_interposer_material()
    mat_gold = make_gold_material()

    # 1. Chip carrier interposer & dark SiO2 wafer die
    add_beveled_box("Chip_Interposer", size=(15.2, 13.4, 0.72), location=(0.0, 0.0, -0.88), mat=mat_interposer, bevel_width=0.12, bevel_segs=4)
    add_beveled_box("SiO2_Wafer_Die", size=(12.2, 10.8, 0.52), location=(0.0, 0.0, -0.26), mat=mat_substrate, bevel_width=0.05, bevel_segs=3)

    # 2. The AI Inverse-Designed Organic Silicon Waveguide Core
    build_inverse_silicon_core(mat_silicon, z_base=0.0)

    # 3. Precision Grating Couplers + Gold Micro-Electrodes
    build_grating_couplers(mat_silicon, z_top=0.0)
    build_gold_electrodes(mat_gold, z_top=0.0)

    # 4. Photonic Light/Wave Routing Trails
    build_light_pulses(z_top=0.0)

    # 5. Studio Lighting
    build_studio_and_lights()

    # 6. Hero 3/4 Macro Camera & Top-Down Microscope Camera
    cam_hero = create_camera("Camera_Hero", loc=(8.6, -13.2, 9.6), target=(0.0, -0.1, 0.0), lens=50.0, dof_fstop=8.0)
    cam_top = create_camera("Camera_Top", loc=(0.0, -0.01, 18.8), target=(0.0, 0.0, 0.0), lens=50.0, dof_fstop=16.0)

    bpy.context.scene.camera = cam_hero
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)
    print(f"Saved Blender file: {BLEND_PATH}")

    # Render Hero View
    bpy.context.scene.render.filepath = RENDER_HERO_PATH
    bpy.ops.render.render(write_still=True)
    print(f"Rendered hero image: {RENDER_HERO_PATH}")

    # Render Top-Down Lithography View
    bpy.context.scene.camera = cam_top
    bpy.context.scene.render.resolution_x = 1200
    bpy.context.scene.render.resolution_y = 1050
    bpy.context.scene.cycles.samples = 64
    bpy.context.scene.render.filepath = RENDER_TOP_PATH
    bpy.ops.render.render(write_still=True)
    print(f"Rendered top image: {RENDER_TOP_PATH}")

    # Restore hero camera as default in saved .blend
    bpy.context.scene.camera = cam_hero
    bpy.context.scene.render.resolution_x = 1600
    bpy.context.scene.render.resolution_y = 1100
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)


if __name__ == "__main__":
    main()
