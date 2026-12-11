import bpy
import bmesh
import math
import os
import numpy as np
from mathutils import Vector

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT_DIR, exist_ok=True)

LANDSCAPE_BLEND = os.path.join(OUT_DIR, "tvm_potential_landscape.blend")
LANDSCAPE_PNG = os.path.join(OUT_DIR, "tvm_potential_landscape.png")
TORUS_BLEND = os.path.join(OUT_DIR, "tvm_chord_torus.blend")
TORUS_PNG = os.path.join(OUT_DIR, "tvm_chord_torus.png")

# Exact Euler Consonance Scores from Table 1 of paper1_hamiltonian_tvm101-doi.docx
# Indexed by semitone interval d in 0..12
EULER_SCORES = {
    0: 1.0,   # Unison (1:1)
    1: 13.0,  # Min 2nd (16:15)
    2: 9.0,   # Maj 2nd (9:8)
    3: 8.0,   # Min 3rd (6:5)
    4: 7.0,   # Maj 3rd (5:4)
    5: 5.0,   # Fourth (4:3)
    6: 14.0,  # Tritone (45:32)
    7: 4.0,   # Fifth (3:2)
    8: 10.0,  # Min 6th (8:5)
    9: 9.0,   # Maj 6th (5:3)
    10: 10.0, # Min 7th (16:9)
    11: 12.0, # Maj 7th (15:8)
    12: 3.0,  # Octave (2:1)
}

N_EXPONENT = 1.271  # Table 2 domain exponent from TVM paper


def dyad_potential_continuous(semitones, sigma=0.34, n_exp=N_EXPONENT):
    """
    Smooth C-infinity potential V_dyad(d) on the pitch-class circle S^1 (period 12 semitones),
    matching the exact Table 2 well depths V = -1 / E^n at integer chromatic intervals
    with Gaussian well profiles around each rational harmonic ratio.
    """
    d = np.mod(semitones, 12.0)
    # Use periodic well depths at semitones 0..11; treat unison/octave cleanly with depth -0.55 so
    # fifth/fourth/major-third/minor-third wells remain super clear and dramatic alongside unison.
    val = np.zeros_like(d, dtype=np.float64)
    # Baseline high-energy ridge near Tritone (-0.035)
    base_ridge = -0.035
    for k in range(12):
        E_k = EULER_SCORES[k]
        # Calibrate unison (-0.28) relative to Fifth (-0.172) & Fourth (-0.129) so all consonant
        # wells (Unison, 5th, 4th, Maj3, Min3) carve dramatic, readable deep wells in 3D!
        v_k = -0.28 if k == 0 else (-1.0 / (E_k ** n_exp))
        depth = v_k - base_ridge  # negative for deeper wells
        # Shortest periodic distance on S^1 (mod 12)
        diff = np.abs(d - k)
        diff = np.minimum(diff, 12.0 - diff)
        w = sigma * (1.22 if k in (0, 5, 7) else (1.02 if k in (3, 4, 8, 9) else 0.78))
        val += depth * np.exp(-0.5 * (diff / w) ** 2)
    return base_ridge + val


def triad_potential(t1, t2):
    """
    Exact pairwise TVM potential V(q) = sum_{i<j} V_dyad(theta_i - theta_j)
    for a 3-tone chord (0, t1, t2) on Tymoczko's 2-torus slice T^2 = S^1 x S^1.
    """
    return (
        dyad_potential_continuous(t1)
        + dyad_potential_continuous(t2)
        + dyad_potential_continuous(t2 - t1)
    )


def triad_grad(t1, t2, eps=1e-3):
    dv1 = (triad_potential(t1 + eps, t2) - triad_potential(t1 - eps, t2)) / (2.0 * eps)
    dv2 = (triad_potential(t1, t2 + eps) - triad_potential(t1, t2 - eps)) / (2.0 * eps)
    return dv1, dv2


def simulate_hamiltonian_trajectory(t1_0, t2_0, p1_0=0.0, p2_0=0.0, dt=0.04, steps=260, gamma=0.42):
    """
    Integrate Hamilton's equations on T*Q:
      dq/dt = p
      dp/dt = -grad V(q) - gamma * p   (voice-leading as damped Hamiltonian gradient descent)
    """
    q1, q2 = float(t1_0), float(t2_0)
    p1, p2 = float(p1_0), float(p2_0)
    pts = [(q1 % 12.0, q2 % 12.0, float(triad_potential(q1, q2)))]
    for _ in range(steps):
        g1, g2 = triad_grad(q1, q2)
        # Symplectic Euler with gentle dissipation
        p1 = (p1 - dt * g1) * math.exp(-gamma * dt)
        p2 = (p2 - dt * g2) * math.exp(-gamma * dt)
        q1 += dt * p1
        q2 += dt * p2
        pts.append((q1, q2, float(triad_potential(q1, q2))))
    return pts


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_cycles(samples=96, res_x=1600, res_y=1100):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 8
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        gpu = False
        for d in prefs.devices:
            if d.type == "METAL":
                d.use = True
                gpu = True
            else:
                d.use = False
        scene.cycles.device = "GPU" if gpu else "CPU"
    except Exception:
        scene.cycles.device = "CPU"

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = 0.2


def make_potential_surface_material(name="TVM_Potential_Mat"):
    """
    Vertex-color-driven glossy obsidian-to-sapphire-to-amber energy landscape shader
    with subtle contour-line sheen so consonant wells glow cool sapphire-cyan
    and dissonant tritone ridges glow molten amber-crimson.
    """
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    vcol = nt.nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = "EnergyColor"

    # Subtle emission modulated by vertex color so energy wells & tritone peaks glow cleanly
    bsdf.inputs["Metallic"].default_value = 0.78
    bsdf.inputs["Roughness"].default_value = 0.22
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.65
        bsdf.inputs["Coat Roughness"].default_value = 0.06
    if "Emission Strength" in bsdf.inputs:
        bsdf.inputs["Emission Strength"].default_value = 0.16

    nt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])
    if "Emission Color" in bsdf.inputs:
        nt.links.new(vcol.outputs["Color"], bsdf.inputs["Emission Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def energy_to_rgba(v, v_min, v_max):
    """Map TVM potential energy V(q) to a rich dark-scientific colormap:
    Deep consonant well -> electric cyan/sapphire -> deep midnight indigo -> violet -> molten orange/gold tritone ridge.
    """
    t = max(0.0, min(1.0, (v - v_min) / (v_max - v_min + 1e-9)))
    # Emphasize high-energy ridges only near the top, keeping mid-valleys deep sapphire/indigo!
    t = t ** 1.55
    stops = [
        (0.00, (0.02, 0.88, 1.00)),  # Deepest consonant well (electric cyan)
        (0.28, (0.03, 0.22, 0.78)),  # Consonant basin (deep sapphire)
        (0.58, (0.06, 0.04, 0.22)),  # Neutral chord space (midnight obsidian-indigo)
        (0.78, (0.38, 0.04, 0.36)),  # Rising tension (deep magenta-violet)
        (0.92, (0.92, 0.24, 0.03)),  # Dissonant ridge (molten orange-red)
        (1.00, (1.00, 0.68, 0.12)),  # Maximum Tritone ridge (hot amber-gold)
    ]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            u = (t - t0) / (t1 - t0 + 1e-9)
            r = c0[0] + u * (c1[0] - c0[0])
            g = c0[1] + u * (c1[1] - c0[1])
            b = c0[2] + u * (c1[2] - c0[2])
            return (r, g, b, 1.0)
    return (1.0, 0.78, 0.20, 1.0)


def make_emissive_mat(name, rgb, strength=14.0):
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.1
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*rgb, 1.0)
        bsdf.inputs["Emission Strength"].default_value = strength
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_metallic_mat(name, rgb, metallic=0.92, roughness=0.22):
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def add_area_light(name, loc, target, energy, color, sx, sy):
    ld = bpy.data.lights.new(name, type="AREA")
    ld.energy = energy
    ld.color = color
    ld.shape = "RECTANGLE"
    ld.size = sx
    ld.size_y = sy
    obj = bpy.data.objects.new(name, ld)
    obj.location = Vector(loc)
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(obj)
    return obj


def add_curve_tube(name, pts_3d, mat, radius=0.045):
    cd = bpy.data.curves.new(name + "_Curve", type="CURVE")
    cd.dimensions = "3D"
    cd.bevel_depth = radius
    cd.bevel_resolution = 5
    cd.resolution_u = 8
    sp = cd.splines.new("POLY")
    sp.points.add(len(pts_3d) - 1)
    for i, (x, y, z) in enumerate(pts_3d):
        sp.points[i].co = (x, y, z, 1.0)
    obj = bpy.data.objects.new(name, cd)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def add_orb(name, loc, radius, mat):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=radius)
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    obj.location = Vector(loc)
    obj.data.materials.append(mat)
    return obj


def setup_dark_world():
    world = bpy.data.worlds.new("TVM_Lab_World")
    bpy.context.scene.world = world
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.008, 0.011, 0.022, 1.0)
    bg.inputs["Strength"].default_value = 0.5


def create_camera(name, loc, target, lens=52.0, fstop=7.1):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.dof.use_dof = True
    cd.dof.focus_distance = (Vector(target) - Vector(loc)).length
    cd.dof.aperture_fstop = fstop
    obj = bpy.data.objects.new(name, cd)
    obj.location = Vector(loc)
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(obj)
    return obj


# =====================================================================
# SCENE 1: 3D TVM POTENTIAL ENERGY LANDSCAPE V(theta_1, theta_2)
# =====================================================================
def build_scene_landscape():
    clear_scene()
    setup_cycles(samples=96, res_x=1600, res_y=1100)
    setup_dark_world()

    N = 180
    span = 10.0  # world size [-5, 5] x [-5, 5] mapping [0, 12] x [0, 12] semitones
    z_scale = 3.2

    t_vals = np.linspace(0.0, 12.0, N)
    T1, T2 = np.meshgrid(t_vals, t_vals)
    V = triad_potential(T1, T2)
    v_min, v_max = float(V.min()), float(V.max())

    def semitone_to_world(t1, t2, v):
        x = (t1 / 12.0 - 0.5) * span
        y = (t2 / 12.0 - 0.5) * span
        z = (v - v_min) / (v_max - v_min) * z_scale
        return (x, y, z)

    # Build smooth heightfield mesh with vertex color
    mesh = bpy.data.meshes.new("TVM_Potential_Surface_Mesh")
    obj = bpy.data.objects.new("TVM_Potential_Landscape", mesh)
    bpy.context.collection.objects.link(obj)

    bm = bmesh.new()
    verts = [[None] * N for _ in range(N)]
    for j in range(N):
        for i in range(N):
            x, y, z = semitone_to_world(T1[j, i], T2[j, i], V[j, i])
            verts[j][i] = bm.verts.new((x, y, z))
    for j in range(N - 1):
        for i in range(N - 1):
            bm.faces.new((verts[j][i], verts[j][i + 1], verts[j + 1][i + 1], verts[j + 1][i]))
    bm.to_mesh(mesh)
    bm.free()

    for p in mesh.polygons:
        p.use_smooth = True

    # Assign per-vertex energy colors
    color_layer = mesh.color_attributes.new(name="EnergyColor", type="FLOAT_COLOR", domain="POINT")
    idx = 0
    for j in range(N):
        for i in range(N):
            color_layer.data[idx].color = energy_to_rgba(V[j, i], v_min, v_max)
            idx += 1

    obj.data.materials.append(make_potential_surface_material("TVM_Landscape_Shader"))

    # Add glowing chromatic semitone grid lines draped cleanly on the surface (every 1 semitone, brighter on 3/4/5/7)
    mat_grid_dim = make_emissive_mat("Grid_Dim", (0.28, 0.52, 0.85), strength=1.5)
    mat_grid_key = make_emissive_mat("Grid_Key", (0.55, 0.88, 1.0), strength=3.0)
    for s in range(0, 13, 1):
        is_key = s in (0, 4, 7, 12)
        m = mat_grid_key if is_key else mat_grid_dim
        r = 0.016 if is_key else 0.008
        # Constant t1 = s
        pts_a = [semitone_to_world(s, tt, float(triad_potential(s, tt))) for tt in np.linspace(0, 12, 96)]
        pts_a = [(x, y, z + 0.015) for (x, y, z) in pts_a]
        add_curve_tube(f"Grid_T1_{s}", pts_a, m, radius=r)
        # Constant t2 = s
        pts_b = [semitone_to_world(tt, s, float(triad_potential(tt, s))) for tt in np.linspace(0, 12, 96)]
        pts_b = [(x, y, z + 0.015) for (x, y, z) in pts_b]
        add_curve_tube(f"Grid_T2_{s}", pts_b, m, radius=r)

    # Simulate REAL TVM Hamiltonian voice-leading trajectories from dissonant ridges -> consonant wells!
    mat_traj_gold = make_emissive_mat("Trajectory_Gold", (1.0, 0.88, 0.42), strength=18.0)
    mat_traj_white = make_emissive_mat("Trajectory_White", (0.95, 0.98, 1.0), strength=22.0)
    mat_well_orb = make_emissive_mat("Well_Attract_Cyan", (0.15, 0.95, 1.0), strength=20.0)
    mat_ridge_orb = make_emissive_mat("Ridge_Start_Amber", (1.0, 0.42, 0.08), strength=24.0)

    # Start chords on dissonant ridges (Tritone/Dom7/Cluster) -> roll into Major (4,7), Minor (3,7), Fifth (7,7), Fourth (5,12)
    starts = [
        (5.9, 6.2, 0.25, 0.35),   # Near Tritone ridge -> rolls into Major/Fifth well
        (6.1, 10.6, -0.30, -0.25),# Dom7/Tritone tension -> resolves to Major triad (4, 7)
        (1.3, 6.1, 0.30, 0.15),   # Min2 + Tritone cluster -> resolves to Minor triad (3, 7)
        (10.8, 5.8, -0.25, 0.20), # Maj7 + Tritone -> resolves toward Octave/Fifth
        (2.2, 8.8, 0.15, -0.20),  # Maj2 + Min6 tension -> resolves to Major triad (4, 7)
        (6.4, 2.2, 0.20, 0.30),   # Tritone + Maj2 -> resolves into (7, 4) Major triad
    ]

    for k, (s1, s2, p1, p2) in enumerate(starts):
        traj = simulate_hamiltonian_trajectory(s1, s2, p1, p2, dt=0.05, steps=220, gamma=0.55)
        pts3 = []
        for (q1, q2, v) in traj:
            if 0.05 <= q1 <= 11.95 and 0.05 <= q2 <= 11.95:
                x, y, z = semitone_to_world(q1, q2, v)
                pts3.append((x, y, z + 0.075))
        if len(pts3) > 8:
            add_curve_tube(f"Hamiltonian_Path_{k}", pts3, mat_traj_gold if k % 2 == 0 else mat_traj_white, radius=0.042)
            # glowing ridge launch sphere & resting consonant orb
            add_orb(f"Start_Tension_{k}", pts3[0], 0.11, mat_ridge_orb)
            add_orb(f"End_Consonance_{k}", pts3[-1], 0.13, mat_well_orb)

    # Sleek metallic dark base plinth framing the chord space
    mat_base = make_metallic_mat("Plinth_Dark", (0.03, 0.035, 0.05), metallic=0.85, roughness=0.28)
    mesh_b = bpy.data.meshes.new("Plinth_Mesh")
    obj_b = bpy.data.objects.new("ChordSpace_Plinth", mesh_b)
    bpy.context.collection.objects.link(obj_b)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector((10.6, 10.6, 0.45)), verts=bm.verts)
    bm.to_mesh(mesh_b)
    bm.free()
    obj_b.location = Vector((0.0, 0.0, -0.35))
    mod = obj_b.modifiers.new("Bevel", "BEVEL")
    mod.width = 0.08
    mod.segments = 3
    obj_b.data.materials.append(mat_base)

    # Studio floor
    mat_floor = make_metallic_mat("Studio_Floor", (0.012, 0.015, 0.024), metallic=0.2, roughness=0.26)
    mesh_f = bpy.data.meshes.new("Floor_Mesh")
    obj_f = bpy.data.objects.new("Studio_Floor", mesh_f)
    bpy.context.collection.objects.link(obj_f)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector((70.0, 70.0, 0.2)), verts=bm.verts)
    bm.to_mesh(mesh_f)
    bm.free()
    obj_f.location = Vector((0.0, 0.0, -0.70))
    obj_f.data.materials.append(mat_floor)

    # Dramatic scientific lighting
    add_area_light("Key_Cyan", (-9.0, -9.5, 9.5), (0.0, 0.0, 1.2), 1400.0, (0.78, 0.90, 1.0), 8.0, 6.0)
    add_area_light("Rim_Warm", (10.0, 9.0, 7.5), (0.0, 0.0, 1.4), 1100.0, (1.0, 0.76, 0.50), 7.0, 5.0)
    add_area_light("Fill_Top", (0.0, -3.0, 13.0), (0.0, 0.0, 0.8), 450.0, (0.75, 0.82, 1.0), 10.0, 8.0)

    cam = create_camera("Camera_Landscape", loc=(12.0, -14.2, 10.6), target=(0.0, 0.0, 1.15), lens=48.0, fstop=8.0)
    bpy.context.scene.camera = cam

    bpy.ops.wm.save_as_mainfile(filepath=LANDSCAPE_BLEND)
    bpy.context.scene.render.filepath = LANDSCAPE_PNG
    bpy.ops.render.render(write_still=True)
    print(f"Saved landscape blend + render: {LANDSCAPE_PNG}")


# =====================================================================
# SCENE 2: TVM SYMPLECTIC CHORD TORUS T^2 = S^1 x S^1 (SECTION 6.4)
# =====================================================================
def build_scene_torus():
    clear_scene()
    setup_cycles(samples=96, res_x=1600, res_y=1100)
    setup_dark_world()

    NU, NV = 200, 140
    R_major = 3.6
    r_minor_base = 1.45
    disp_amp = 0.42

    u_vals = np.linspace(0.0, 2.0 * math.pi, NU, endpoint=False)
    v_vals = np.linspace(0.0, 2.0 * math.pi, NV, endpoint=False)
    U, W = np.meshgrid(u_vals, v_vals, indexing="ij")

    T1 = (U / (2.0 * math.pi)) * 12.0
    T2 = (W / (2.0 * math.pi)) * 12.0
    V_grid = triad_potential(T1, T2)
    v_min, v_max = float(V_grid.min()), float(V_grid.max())

    def torus_point(t1, t2, v, extra_r=0.0):
        u = (t1 / 12.0) * 2.0 * math.pi
        w = (t2 / 12.0) * 2.0 * math.pi
        norm_v = (v - v_min) / (v_max - v_min + 1e-9)
        # Consonant wells carve inward; dissonant tritone ridges swell outward!
        r = r_minor_base + (norm_v - 0.5) * disp_amp + extra_r
        x = (R_major + r * math.cos(w)) * math.cos(u)
        y = (R_major + r * math.cos(w)) * math.sin(u)
        z = r * math.sin(w)
        return (x, y, z)

    mesh = bpy.data.meshes.new("TVM_Torus_Mesh")
    obj = bpy.data.objects.new("TVM_Chord_Torus", mesh)
    bpy.context.collection.objects.link(obj)

    bm = bmesh.new()
    verts = [[None] * NV for _ in range(NU)]
    for i in range(NU):
        for j in range(NV):
            verts[i][j] = bm.verts.new(torus_point(T1[i, j], T2[i, j], V_grid[i, j]))
    for i in range(NU):
        inext = (i + 1) % NU
        for j in range(NV):
            jnext = (j + 1) % NV
            bm.faces.new((verts[i][j], verts[inext][j], verts[inext][jnext], verts[i][jnext]))
    bm.to_mesh(mesh)
    bm.free()

    for p in mesh.polygons:
        p.use_smooth = True

    color_layer = mesh.color_attributes.new(name="EnergyColor", type="FLOAT_COLOR", domain="POINT")
    idx = 0
    for i in range(NU):
        for j in range(NV):
            color_layer.data[idx].color = energy_to_rgba(V_grid[i, j], v_min, v_max)
            idx += 1

    obj.data.materials.append(make_potential_surface_material("TVM_Torus_Shader"))

    # Add luminous symplectic trajectories & harmonic orbits wrapping around the chord torus!
    mat_orbit_cyan = make_emissive_mat("Orbit_Cyan", (0.20, 0.96, 1.0), strength=16.0)
    mat_orbit_gold = make_emissive_mat("Orbit_Gold", (1.0, 0.85, 0.35), strength=18.0)
    mat_orbit_mag = make_emissive_mat("Orbit_Magenta", (1.0, 0.35, 0.82), strength=16.0)

    # 1. Closed rational harmonic torus knots (3:2 Fifth orbit & 5:4 Major Third orbit — Section 6.4!)
    for name, p_wind, q_wind, mat, rad, lift in [
        ("Harmonic_Orbit_Fifth_3_2", 3, 2, mat_orbit_cyan, 0.032, 0.08),
        ("Harmonic_Orbit_Maj3_5_4", 5, 4, mat_orbit_gold, 0.026, 0.13),
    ]:
        ts = np.linspace(0.0, 12.0, 420)
        pts = []
        for t in ts:
            t1 = (p_wind * t) % 12.0
            t2 = (q_wind * t) % 12.0
            v = float(triad_potential(t1, t2))
            pts.append(torus_point(t1, t2, v, extra_r=lift))
        add_curve_tube(name, pts, mat, radius=rad)

    # 2. Live undamped/lightly-damped Hamiltonian trajectory spiraling across the torus into a consonant well
    traj = simulate_hamiltonian_trajectory(6.0, 5.8, p1_0=1.35, p2_0=0.85, dt=0.045, steps=320, gamma=0.14)
    pts_h = [torus_point(q1, q2, v, extra_r=0.11) for (q1, q2, v) in traj]
    add_curve_tube("Hamiltonian_Torus_Flow", pts_h, mat_orbit_mag, radius=0.042)
    add_orb("Torus_Start", pts_h[0], 0.12, make_emissive_mat("T_Start", (1.0, 0.5, 0.1), strength=24.0))
    add_orb("Torus_End", pts_h[-1], 0.14, make_emissive_mat("T_End", (0.2, 1.0, 1.0), strength=24.0))

    # Subtle reflective floor below torus
    mat_floor = make_metallic_mat("Torus_Floor", (0.010, 0.014, 0.024), metallic=0.3, roughness=0.22)
    mesh_f = bpy.data.meshes.new("TFloor_Mesh")
    obj_f = bpy.data.objects.new("Studio_Floor", mesh_f)
    bpy.context.collection.objects.link(obj_f)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector((70.0, 70.0, 0.2)), verts=bm.verts)
    bm.to_mesh(mesh_f)
    bm.free()
    obj_f.location = Vector((0.0, 0.0, -2.5))
    obj_f.data.materials.append(mat_floor)

    add_area_light("Key_Light", (-8.5, -9.0, 8.0), (0.0, 0.0, 0.0), 1500.0, (0.80, 0.92, 1.0), 8.0, 6.0)
    add_area_light("Rim_Warm", (9.5, 8.0, 6.0), (0.0, 0.0, 0.0), 1200.0, (1.0, 0.78, 0.52), 7.0, 5.0)
    add_area_light("Under_Glow", (0.0, -4.0, -2.0), (0.0, 0.0, 0.2), 350.0, (0.35, 0.55, 1.0), 8.0, 8.0)

    cam = create_camera("Camera_Torus", loc=(10.2, -12.0, 7.6), target=(0.0, 0.0, -0.15), lens=48.0, fstop=7.1)
    bpy.context.scene.camera = cam

    bpy.ops.wm.save_as_mainfile(filepath=TORUS_BLEND)
    bpy.context.scene.render.filepath = TORUS_PNG
    bpy.ops.render.render(write_still=True)
    print(f"Saved torus blend + render: {TORUS_PNG}")


if __name__ == "__main__":
    build_scene_landscape()
    build_scene_torus()
