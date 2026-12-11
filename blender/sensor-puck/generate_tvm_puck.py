import bpy
import bmesh
import math
import os
from mathutils import Vector, Matrix

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT_DIR, exist_ok=True)
BLEND_PATH = os.path.join(OUT_DIR, "tvm_sensor_puck.blend")
HERO_PNG = os.path.join(OUT_DIR, "tvm_puck_hero.png")
EXPLODED_PNG = os.path.join(OUT_DIR, "tvm_puck_exploded.png")


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_cycles(samples=96, res_x=1600, res_y=1150):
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


def make_mat(name, color, metallic=0.0, roughness=0.3, coat=0.0, emit_color=None, emit_strength=0.0):
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if coat > 0 and "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = 0.06
    if emit_color is not None and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*emit_color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emit_strength
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_brushed_titanium():
    mat = bpy.data.materials.new("Aerospace_Titanium")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    bump = nt.nodes.new("ShaderNodeBump")

    bsdf.inputs["Base Color"].default_value = (0.14, 0.16, 0.20, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.94
    bsdf.inputs["Roughness"].default_value = 0.24
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.25
        bsdf.inputs["Coat Roughness"].default_value = 0.12

    noise.inputs["Scale"].default_value = 180.0
    noise.inputs["Detail"].default_value = 6.0
    bump.inputs["Strength"].default_value = 0.018
    bump.inputs["Distance"].default_value = 0.005

    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def add_cylinder(name, radius, depth, z_center, mat, segs=96, bevel_w=0.04, bevel_s=3, parent=None):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=radius, radius2=radius, depth=depth)
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    obj.location = Vector((0.0, 0.0, z_center))
    if bevel_w > 0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel_w
        mod.segments = bevel_s
        mod.limit_method = "ANGLE"
    obj.data.materials.append(mat)
    if parent:
        obj.parent = parent
    return obj


def add_ring(name, r_outer, r_inner, depth, z_center, mat, segs=96, bevel_w=0.02, parent=None):
    """Create a crisp hollow ring/annulus via bmesh."""
    mesh = bpy.data.meshes.new(name + "_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    h = depth * 0.5
    top_out, top_in, bot_out, bot_in = [], [], [], []
    for i in range(segs):
        a = (2.0 * math.pi * i) / segs
        ca, sa = math.cos(a), math.sin(a)
        top_out.append(bm.verts.new((r_outer * ca, r_outer * sa, h)))
        top_in.append(bm.verts.new((r_inner * ca, r_inner * sa, h)))
        bot_out.append(bm.verts.new((r_outer * ca, r_outer * sa, -h)))
        bot_in.append(bm.verts.new((r_inner * ca, r_inner * sa, -h)))
    for i in range(segs):
        j = (i + 1) % segs
        bm.faces.new((top_out[i], top_out[j], top_in[j], top_in[i]))
        bm.faces.new((bot_in[i], bot_in[j], bot_out[j], bot_out[i]))
        bm.faces.new((bot_out[i], bot_out[j], top_out[j], top_out[i]))
        bm.faces.new((top_in[i], top_in[j], bot_in[j], bot_in[i]))
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    obj.location = Vector((0.0, 0.0, z_center))
    if bevel_w > 0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel_w
        mod.segments = 2
        mod.limit_method = "ANGLE"
    obj.data.materials.append(mat)
    if parent:
        obj.parent = parent
    return obj


def add_torus(name, R_maj, r_min, z_center, mat, segs_u=96, segs_v=28, parent=None):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    grid = []
    for i in range(segs_u):
        u = (2.0 * math.pi * i) / segs_u
        cu, su = math.cos(u), math.sin(u)
        ring = []
        for j in range(segs_v):
            v = (2.0 * math.pi * j) / segs_v
            r = R_maj + r_min * math.cos(v)
            ring.append(bm.verts.new((r * cu, r * su, r_min * math.sin(v))))
        grid.append(ring)
    for i in range(segs_u):
        inext = (i + 1) % segs_u
        for j in range(segs_v):
            jnext = (j + 1) % segs_v
            bm.faces.new((grid[i][j], grid[inext][j], grid[inext][jnext], grid[i][jnext]))
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    obj.location = Vector((0.0, 0.0, z_center))
    obj.data.materials.append(mat)
    if parent:
        obj.parent = parent
    return obj


def add_box(name, size, loc, mat, bevel_w=0.012, rot_z=0.0, parent=None):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    bm.to_mesh(mesh)
    bm.free()
    obj.location = Vector(loc)
    obj.rotation_euler = (0.0, 0.0, rot_z)
    if bevel_w > 0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel_w
        mod.segments = 2
        mod.limit_method = "ANGLE"
    for p in mesh.polygons:
        p.use_smooth = True
    obj.data.materials.append(mat)
    if parent:
        obj.parent = parent
    return obj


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


def create_camera(name, loc, target, lens=62.0, fstop=7.1):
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


def build_puck_layers():
    """Create 6 parent Empty groups representing each physical layer of the TVM-16R Sensor Puck."""
    mat_ti = make_brushed_titanium()
    mat_ti_light = make_mat("Machined_Silver_Ti", (0.58, 0.62, 0.68), metallic=0.95, roughness=0.18)
    mat_brass = make_mat("Resonator_Brass", (0.88, 0.68, 0.26), metallic=1.0, roughness=0.16)
    mat_piezo = make_mat("PZT_Ceramic", (0.84, 0.80, 0.72), metallic=0.05, roughness=0.28, coat=0.4)
    mat_oring = make_mat("Viton_ORing", (0.025, 0.028, 0.032), metallic=0.0, roughness=0.45)
    mat_pcb = make_mat("Matte_Black_PCB", (0.022, 0.042, 0.058), metallic=0.15, roughness=0.35, coat=0.35)
    mat_ic = make_mat("IC_Package_Black", (0.03, 0.032, 0.038), metallic=0.08, roughness=0.28)
    mat_gold = make_mat("ENIG_Gold", (0.95, 0.74, 0.25), metallic=1.0, roughness=0.15)
    mat_batt = make_mat("LiFePO4_Cell", (0.08, 0.32, 0.44), metallic=0.55, roughness=0.22, coat=0.5)
    mat_cyan = make_mat("Status_Ring_Cyan", (0.08, 0.90, 1.0), metallic=0.0, roughness=0.08, emit_color=(0.08, 0.90, 1.0), emit_strength=10.0)
    mat_amber = make_mat("LED_Amber", (1.0, 0.58, 0.12), metallic=0.0, roughness=0.1, emit_color=(1.0, 0.58, 0.12), emit_strength=14.0)

    def make_group(name):
        e = bpy.data.objects.new(name, None)
        bpy.context.collection.objects.link(e)
        return e

    # Layer 1: Machined Titanium Base Housing (bottom mounting flange + knurled outer wall + 6 hex bolts)
    g_base = make_group("Layer_1_Titanium_Base")
    add_cylinder("Base_Flange", 3.35, 0.26, 0.13, mat_ti, bevel_w=0.05, parent=g_base)
    add_cylinder("Base_Body", 3.20, 0.92, 0.62, mat_ti, bevel_w=0.06, parent=g_base)
    add_ring("Base_Cavity_Rim", 3.20, 2.78, 0.48, 1.18, mat_ti, bevel_w=0.03, parent=g_base)
    # 24 vertical grip ribs around outer titanium housing
    for k in range(24):
        ang = (2.0 * math.pi * k) / 24
        add_box(f"Grip_Rib_{k}", (0.10, 0.18, 0.78), (3.19 * math.cos(ang), 3.19 * math.sin(ang), 0.68), mat_ti_light, bevel_w=0.015, rot_z=ang, parent=g_base)
    # 6 stainless hex mounting bolts around flange perimeter
    for k in range(6):
        ang = (2.0 * math.pi * k) / 6 + math.pi / 6
        r_b = 2.95
        add_cylinder(f"Hex_Bolt_{k}", 0.14, 0.16, 1.44, mat_ti_light, segs=6, bevel_w=0.015, parent=g_base)
        bpy.data.objects[f"Hex_Bolt_{k}"].location = Vector((r_b * math.cos(ang), r_b * math.sin(ang), 0.26))

    # Layer 2: Multi-Year LiFePO4 Cylindrical Battery Pack
    g_batt = make_group("Layer_2_Battery_Pack")
    add_cylinder("Battery_Cell", 2.48, 0.56, 0.58, mat_batt, bevel_w=0.05, parent=g_batt)
    add_ring("Battery_Top_Ring", 2.35, 1.70, 0.06, 0.88, mat_ti_light, bevel_w=0.01, parent=g_batt)
    add_cylinder("Battery_Center_Cap", 0.65, 0.08, 0.89, mat_gold, bevel_w=0.015, parent=g_batt)

    # Layer 3: Clockless TVM-16R Analog/DSP Circuit Board (Matte Black PCB + Gold Traces + Core IC)
    g_pcb = make_group("Layer_3_TVM_PCB")
    add_cylinder("PCB_Substrate", 2.66, 0.14, 1.05, mat_pcb, bevel_w=0.02, parent=g_pcb)
    add_ring("PCB_Gold_Ground_Ring", 2.58, 2.44, 0.03, 1.13, mat_gold, bevel_w=0.005, parent=g_pcb)
    # Central TVM-16R DSP/Oscillator QFN IC chip
    add_box("TVM_Core_IC", (1.05, 1.05, 0.16), (0.0, 0.0, 1.20), mat_ic, bevel_w=0.02, parent=g_pcb)
    add_box("IC_Gold_Mark", (0.28, 0.28, 0.02), (0.0, 0.0, 1.29), mat_gold, bevel_w=0.004, parent=g_pcb)
    # 4 surrounding analog oscillator / piezo driver coils & gold traces
    for k in range(4):
        ang = (math.pi / 2.0) * k + math.pi / 4
        r_c = 1.48
        add_box(f"Driver_Chip_{k}", (0.42, 0.30, 0.12), (r_c * math.cos(ang), r_c * math.sin(ang), 1.18), mat_ic, bevel_w=0.012, rot_z=ang, parent=g_pcb)
        add_box(f"Gold_Trace_{k}", (0.85, 0.07, 0.02), (0.95 * math.cos(ang), 0.95 * math.sin(ang), 1.13), mat_gold, bevel_w=0.003, rot_z=ang, parent=g_pcb)
    # 12 tiny gold test pads + 4 warm amber/cyan micro status LEDs on PCB edge
    for k in range(12):
        ang = (2.0 * math.pi * k) / 12
        add_cylinder(f"PCB_Pad_{k}", 0.09, 0.03, 1.135, mat_gold, segs=24, bevel_w=0.004, parent=g_pcb)
        bpy.data.objects[f"PCB_Pad_{k}"].location = Vector((2.15 * math.cos(ang), 2.15 * math.sin(ang), 1.135))
    for k in range(4):
        ang = (math.pi / 2.0) * k
        add_box(f"Micro_LED_{k}", (0.18, 0.10, 0.08), (2.28 * math.cos(ang), 2.28 * math.sin(ang), 1.16), mat_cyan if k % 2 == 0 else mat_amber, bevel_w=0.01, rot_z=ang, parent=g_pcb)

    # Layer 4: Waterproof Viton O-Ring Seal + Glowing Cyan Telemetry Bezel Ring
    g_seal = make_group("Layer_4_Seal_And_LED_Ring")
    add_torus("Viton_ORing_Seal", 2.94, 0.11, 1.38, mat_oring, parent=g_seal)
    add_ring("Cyan_Telemetry_Ring", 3.21, 3.04, 0.12, 1.48, mat_cyan, bevel_w=0.02, parent=g_seal)

    # Layer 5: Piezoelectric PZT Ceramic Transducer & Machined Brass Harmonic Resonator Disk
    g_piezo = make_group("Layer_5_Piezo_Resonator")
    add_cylinder("Brass_Resonator_Disk", 2.55, 0.16, 1.56, mat_brass, bevel_w=0.025, parent=g_piezo)
    add_ring("PZT_Piezo_Ceramic_Ring", 2.25, 1.15, 0.22, 1.72, mat_piezo, bevel_w=0.02, parent=g_piezo)
    add_ring("Piezo_Gold_Electrode", 2.18, 1.22, 0.03, 1.84, mat_gold, bevel_w=0.005, parent=g_piezo)
    # Central concentric harmonic waveguide core carved into the resonator
    add_cylinder("Piezo_Center_Core", 0.92, 0.20, 1.72, mat_brass, bevel_w=0.02, parent=g_piezo)

    # Layer 6: Top Acoustic Titanium Dome Cap (Concentric Waveguide Grooves!)
    g_cap = make_group("Layer_6_Acoustic_Dome_Cap")
    add_cylinder("Cap_Outer_Shell", 3.22, 0.34, 1.74, mat_ti, bevel_w=0.07, parent=g_cap)
    # Concentric machined acoustic harmonic emission rings on top face
    for idx, (ro, ri) in enumerate([(2.78, 2.52), (2.22, 1.98), (1.68, 1.46), (1.16, 0.96)]):
        add_ring(f"Acoustic_Wave_Ring_{idx}", ro, ri, 0.10, 1.93, mat_ti_light if idx % 2 == 0 else mat_ti, bevel_w=0.015, parent=g_cap)
    add_cylinder("Cap_Center_Emitter", 0.72, 0.12, 1.94, mat_brass, bevel_w=0.025, parent=g_cap)
    # 4 subtle recessed perimeter glow accents on cap
    for k in range(4):
        ang = (math.pi / 2.0) * k + math.pi / 4
        add_box(f"Cap_Accent_{k}", (0.34, 0.06, 0.04), (2.98 * math.cos(ang), 2.98 * math.sin(ang), 1.92), mat_cyan, bevel_w=0.006, rot_z=ang + math.pi / 2, parent=g_cap)

    return [g_base, g_batt, g_pcb, g_seal, g_piezo, g_cap]


def setup_studio():
    world = bpy.data.worlds.new("Product_Studio_World")
    bpy.context.scene.world = world
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.010, 0.014, 0.024, 1.0)
    bg.inputs["Strength"].default_value = 0.55

    mat_floor = make_mat("Studio_Floor", (0.014, 0.018, 0.028), metallic=0.22, roughness=0.22, coat=0.3)
    add_box("Studio_Table", (80.0, 80.0, 0.2), (0.0, 0.0, -0.10), mat_floor, bevel_w=0.0)

    add_area_light("Key_Softbox", (-8.5, -9.5, 9.0), (0.0, 0.0, 2.0), 1600.0, (0.86, 0.94, 1.0), 7.5, 5.5)
    add_area_light("Rim_Amber", (9.5, 8.5, 7.5), (0.0, 0.0, 2.2), 1150.0, (1.0, 0.82, 0.60), 6.5, 4.5)
    add_area_light("Fill_Cyan", (5.5, -7.5, 4.5), (0.0, 0.0, 1.6), 450.0, (0.55, 0.82, 1.0), 6.0, 4.0)


def main():
    clear_scene()
    setup_cycles(samples=96, res_x=1600, res_y=1150)
    setup_studio()
    layers = build_puck_layers()

    # 1. Render ASSEMBLED HERO SHOT
    cam_hero = create_camera("Camera_Hero", loc=(7.6, -9.6, 5.6), target=(0.0, 0.0, 0.95), lens=65.0, fstop=6.3)
    bpy.context.scene.camera = cam_hero
    bpy.context.scene.render.filepath = HERO_PNG
    bpy.ops.render.render(write_still=True)
    print(f"Rendered hero shot: {HERO_PNG}")

    # 2. Explode the 6 layers vertically for the ENGINEERING EXPLODED VIEW!
    explode_offsets = [0.0, 1.15, 2.35, 3.55, 4.70, 6.05]
    for grp, dz in zip(layers, explode_offsets):
        grp.location.z = dz

    cam_exp = create_camera("Camera_Exploded", loc=(11.8, -14.8, 7.8), target=(0.0, 0.0, 3.75), lens=55.0, fstop=8.0)
    bpy.context.scene.camera = cam_exp
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)
    bpy.context.scene.render.filepath = EXPLODED_PNG
    bpy.ops.render.render(write_still=True)
    print(f"Saved exploded .blend + render: {EXPLODED_PNG}")


if __name__ == "__main__":
    main()
