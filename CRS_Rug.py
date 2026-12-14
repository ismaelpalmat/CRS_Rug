"""Cross-Stitch Rug: Blender 5.3 add-on.

Generates custom flat embroidered cross-stitch rugs with pure color islands,
whip-stitched wool edge binding, realistic yarn shaders, and hyper-stiff cloth physics.
"""
import math

import bmesh
import bpy
import numpy as np
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
)
from bpy.types import Image, Operator, Panel, PropertyGroup
from bpy_extras.io_utils import ImportHelper

bl_info = {
    "name": "Cross-Stitch Rug",
    "author": "Ismael Palma",
    "version": (1, 2, 0),
    "blender": (5, 3, 0),
    "location": "3D Viewport > Sidebar > Rug",
    "description": "Generates custom cross-stitch rugs with wool edge binding and stiff cloth physics",
    "category": "Add Mesh",
}

GROUP_EMBROIDERY = "Cross-Stitch Rug Embroidery v3"
MOD_PHYSICS = "Rug Physics"
MOD_EMBROIDERY = "Rug Embroidery"
OBJECT_NAME = "Cross-Stitch Rug"

ATTR_UV = "stitch_uv"
ATTR_TOP = "is_top"
ATTR_FABRIC = "fabric_color"
ATTR_YARN = "yarn_color"
ATTR_NORMAL = "face_normal"
ATTR_TANGENT = "tangent_u"
ATTR_CELL = "cell_size"

BACKING_DEFAULT = (0.76, 0.71, 0.61, 1.0)
EDGE_WOOL_DEFAULT = (0.84, 0.78, 0.67, 1.0)

MIN_STITCH_MM = 1.5
FINE_STITCH_MM = 3.0
MEDIUM_STITCH_MM = 5.0
CHUNKY_STITCH_MM = 8.0

RADIUS_FINE = 0.33
RADIUS_MEDIUM = 0.36
RADIUS_CHUNKY = 0.40


def _fmt_mm(value):
    return f"{value:.1f}"


def _fmt_cm(value_mm):
    return f"{value_mm / 10.0:.2f}"


def _target_mm(yarn_type):
    if yarn_type == 'FINE':
        return FINE_STITCH_MM
    if yarn_type == 'CHUNKY':
        return CHUNKY_STITCH_MM
    return MEDIUM_STITCH_MM


def _yarn_radius(yarn_type):
    if yarn_type == 'FINE':
        return RADIUS_FINE
    if yarn_type == 'CHUNKY':
        return RADIUS_CHUNKY
    return RADIUS_MEDIUM


def _clean_pattern(image, max_colors=16):
    """Extracts pure colors from island cores and removes 2D anti-aliased transitions."""
    w, h = image.size[0], image.size[1]
    if w < 5 or h < 5:
        return image

    if len(image.pixels) == 0:
        image.reload()
    if len(image.pixels) == 0:
        return image

    data = np.array(image.pixels[:], dtype=np.float32).reshape((h, w, 4))
    rgb = data[:, :, :3].copy()
    alpha = data[:, :, 3]
    opaque = alpha > 0.5
    if not np.any(opaque):
        return image

    # 1. Sample only uniform 3x3 interior blocks to detect true yarn colors.
    pad_rgb = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode='edge')
    pad_op = np.pad(opaque, 1, constant_values=False)
    blocks_rgb = [pad_rgb[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)]
    blocks_op = [pad_op[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)]
    all_opaque_3x3 = np.all(blocks_op, axis=0)
    range_3x3 = np.max(blocks_rgb, axis=0) - np.min(blocks_rgb, axis=0)
    is_interior = all_opaque_3x3 & (np.max(range_3x3, axis=-1) < 0.045)

    samples = rgb[is_interior] if np.count_nonzero(is_interior) >= 8 else rgb[opaque]

    # 2. Mode clustering ordered by island size without inventing intermediate hues.
    bins = np.round(samples * 44.0).astype(np.int32)
    _, inv, bin_counts = np.unique(bins, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(-bin_counts)

    centers = []
    for bin_idx in order:
        bin_color = samples[inv == bin_idx].mean(axis=0)
        if not centers:
            centers.append(bin_color)
            continue
        dists = np.sqrt(np.sum((np.array(centers) - bin_color) ** 2, axis=-1))
        if np.min(dists) > 0.07 and len(centers) < max_colors:
            centers.append(bin_color)

    palette = np.array(centers, dtype=np.float32)

    # Refine each palette entry to the exact median of its interior pixels.
    d2_int = np.sum((samples[:, None, :] - palette[None, :, :]) ** 2, axis=-1)
    labels_int = np.argmin(d2_int, axis=-1)
    for k in range(palette.shape[0]):
        group = samples[labels_int == k]
        if group.shape[0] > 0:
            palette[k] = np.median(group, axis=0)

    labels = np.full((h, w), -1, dtype=np.int32)
    d2_all = np.sum((rgb[opaque][:, None, :] - palette[None, :, :]) ** 2, axis=-1)
    labels[opaque] = np.argmin(d2_all, axis=-1)

    k_total = palette.shape[0]
    yy, xx = np.indices((h, w))

    # 3. Eliminate 1-to-3 pixel transition bands between islands using a 5x5 neighborhood.
    for _ in range(6):
        pad5 = np.pad(labels, 2, constant_values=-1)
        neighbors5 = np.stack([
            pad5[dy:dy + h, dx:dx + w]
            for dy in range(5)
            for dx in range(5)
            if not (dy == 2 and dx == 2)
        ], axis=-1)

        counts5 = np.zeros((h, w, k_total), dtype=np.int16)
        for k in range(k_total):
            counts5[:, :, k] = np.sum(neighbors5 == k, axis=-1)

        safe_lbl = np.maximum(labels, 0)
        own5 = 1 + counts5[yy, xx, safe_lbl]

        other_counts = counts5.copy()
        other_counts[opaque, safe_lbl[opaque]] = -1
        a = np.argmax(other_counts, axis=-1)
        count_a = other_counts[yy, xx, a]

        other_counts[yy, xx, a] = -1
        b = np.argmax(other_counts, axis=-1)
        count_b = other_counts[yy, xx, b]

        is_band = opaque & (own5 <= 11) & (count_a >= 3) & (count_b >= 3)
        col_c = palette[safe_lbl]
        col_a = palette[a]
        col_b = palette[b]
        ab = col_b - col_a
        len2 = np.sum(ab * ab, axis=-1)
        t = np.sum((col_c - col_a) * ab, axis=-1) / np.maximum(len2, 1e-6)
        proj = col_a + t[..., None] * ab
        line_dist = np.sqrt(np.sum((col_c - proj) ** 2, axis=-1))

        is_blend = is_band & (len2 > 1e-4) & (t > 0.03) & (t < 0.97) & (line_dist < 0.22)
        pick_a = (count_a > count_b) | ((count_a == count_b) & (t < 0.5))
        replacement = np.where(pick_a, a, b)

        updated = np.where(is_blend, replacement, labels)
        if np.array_equal(updated, labels):
            break
        labels = updated

    # 4. Remove isolated 1-pixel speckles in 3x3 neighborhood.
    for _ in range(2):
        pad3 = np.pad(labels, 1, constant_values=-1)
        neighbors3 = np.stack([
            pad3[:-2, :-2], pad3[:-2, 1:-1], pad3[:-2, 2:],
            pad3[1:-1, :-2],                  pad3[1:-1, 2:],
            pad3[2:, :-2],  pad3[2:, 1:-1],  pad3[2:, 2:],
        ], axis=-1)
        counts3 = np.zeros((h, w, k_total), dtype=np.int16)
        for k in range(k_total):
            counts3[:, :, k] = np.sum(neighbors3 == k, axis=-1)
        safe_lbl = np.maximum(labels, 0)
        own3 = 1 + counts3[yy, xx, safe_lbl]
        counts3[opaque, safe_lbl[opaque]] = -1
        a3 = np.argmax(counts3, axis=-1)
        count_a3 = counts3[yy, xx, a3]
        is_speckle = opaque & (own3 == 1) & (count_a3 >= 5)
        if not np.any(is_speckle):
            break
        labels = np.where(is_speckle, a3, labels)

    rgb[opaque] = palette[labels[opaque]]

    clean_name = f"{image.name} [clean]"
    clean_img = bpy.data.images.get(clean_name)
    if clean_img is None or clean_img.size[0] != w or clean_img.size[1] != h:
        if clean_img is not None:
            bpy.data.images.remove(clean_img)
        clean_img = bpy.data.images.new(clean_name, width=w, height=h, alpha=True)
    clean_img.colorspace_settings.name = image.colorspace_settings.name

    output = np.concatenate([rgb, alpha[:, :, None]], axis=-1)
    clean_img.pixels.foreach_set(output.ravel())
    clean_img.update()
    clean_img.pack()
    return clean_img


def _active_pattern(settings):
    image = settings.image
    if image is None:
        return None
    if settings.clean_islands:
        return _clean_pattern(image, settings.max_colors)
    return image


def _socket(sockets, name):
    return next(s for s in sockets if s.name == name and s.enabled)


def _set_socket(node, name, value):
    if name in node.inputs:
        node.inputs[name].default_value = value


def _m(tree, op, a, b=None, c=None):
    n = tree.nodes.new("ShaderNodeMath")
    n.operation = op
    for i, x in enumerate((a, b, c)):
        if x is None:
            continue
        if isinstance(x, (int, float)):
            n.inputs[i].default_value = x
        else:
            tree.links.new(x, n.inputs[i])
    return n.outputs[0]


def _vm(tree, op, a, b=None, scale=None):
    n = tree.nodes.new("ShaderNodeVectorMath")
    n.operation = op
    if a is not None:
        if isinstance(a, tuple):
            n.inputs[0].default_value = a
        else:
            tree.links.new(a, n.inputs[0])
    if b is not None:
        if isinstance(b, tuple):
            n.inputs[1].default_value = b
        else:
            tree.links.new(b, n.inputs[1])
    if scale is not None:
        if isinstance(scale, (int, float)):
            n.inputs["Scale"].default_value = scale
        else:
            tree.links.new(scale, n.inputs["Scale"])
    return next(s for s in n.outputs if s.enabled)


def _bool(tree, op, a, b=None):
    n = tree.nodes.new("FunctionNodeBooleanMath")
    n.operation = op
    tree.links.new(a, n.inputs[0])
    if b is not None:
        tree.links.new(b, n.inputs[1])
    return n.outputs[0]


def _cmp(tree, op, a, b):
    n = tree.nodes.new("FunctionNodeCompare")
    n.data_type = 'FLOAT'
    n.operation = op
    for sock, x in ((_socket(n.inputs, "A"), a), (_socket(n.inputs, "B"), b)):
        if isinstance(x, (int, float)):
            sock.default_value = x
        else:
            tree.links.new(x, sock)
    return n.outputs[0]


def _rand(tree, min_val, max_val, seed):
    n = tree.nodes.new("FunctionNodeRandomValue")
    n.data_type = 'FLOAT'
    _socket(n.inputs, "Min").default_value = min_val
    _socket(n.inputs, "Max").default_value = max_val
    if isinstance(seed, (int, float)):
        n.inputs["Seed"].default_value = int(seed)
    else:
        tree.links.new(seed, n.inputs["Seed"])
    return _socket(n.outputs, "Value")


def _switch(tree, cond, false_val, true_val, data_type='FLOAT'):
    n = tree.nodes.new("GeometryNodeSwitch")
    n.input_type = data_type
    tree.links.new(cond, n.inputs["Switch"])
    for sock, val in ((_socket(n.inputs, "False"), false_val), (_socket(n.inputs, "True"), true_val)):
        if val is None:
            continue
        if isinstance(val, (int, float)):
            sock.default_value = val
        else:
            tree.links.new(val, sock)
    return _socket(n.outputs, "Output")


def _store_attr(tree, geo, domain, data_type, name, value):
    n = tree.nodes.new("GeometryNodeStoreNamedAttribute")
    n.domain = domain
    n.data_type = data_type
    n.inputs["Name"].default_value = name
    tree.links.new(geo, n.inputs["Geometry"])
    if isinstance(value, (int, float, bool)):
        _socket(n.inputs, "Value").default_value = value
    else:
        tree.links.new(value, _socket(n.inputs, "Value"))
    return n.outputs[0]


def _read_attr(tree, data_type, name):
    n = tree.nodes.new("GeometryNodeInputNamedAttribute")
    n.data_type = data_type
    n.inputs["Name"].default_value = name
    return n.outputs["Attribute"]


def _set_material(tree, geo, mat):
    n = tree.nodes.new("GeometryNodeSetMaterial")
    n.inputs["Material"].default_value = mat
    tree.links.new(geo, n.inputs["Geometry"])
    return n.outputs[0]


def _create_material(name, builder):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
        if mat.node_tree is None:
            mat.use_nodes = True
        builder(mat.node_tree)
    return mat


def _base_material(tree):
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return bsdf


def _attr_shader(tree, name, attr_type):
    n = tree.nodes.new("ShaderNodeAttribute")
    n.attribute_type = attr_type
    n.attribute_name = name
    return n


def _build_backing_shader(tree):
    bsdf = _base_material(tree)
    _set_socket(bsdf, "Roughness", 0.92)
    _set_socket(bsdf, "Sheen Weight", 0.25)
    tree.links.new(_attr_shader(tree, ATTR_FABRIC, 'GEOMETRY').outputs["Color"], bsdf.inputs["Base Color"])
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 650.0
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.22
    bump.inputs["Distance"].default_value = 0.0003
    tree.links.new(noise.outputs["Factor"], bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


def _build_yarn_shader(tree):
    bsdf = _base_material(tree)
    _set_socket(bsdf, "Sheen Weight", 1.0)
    _set_socket(bsdf, "Sheen Roughness", 0.68)
    _set_socket(bsdf, "Subsurface Weight", 0.14)

    color = _attr_shader(tree, ATTR_YARN, 'INSTANCER').outputs["Color"]
    rnd = tree.nodes.new("ShaderNodeObjectInfo").outputs["Random"]
    shaded = _vm(tree, 'SCALE', color, scale=_m(tree, 'ADD', 0.93, _m(tree, 'MULTIPLY', rnd, 0.14)))

    ao = tree.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    _socket(ao.inputs, "Distance").default_value = 0.003
    ao_factor = _m(tree, 'POWER', _socket(ao.outputs, "AO"), 1.35)
    final_color = _vm(tree, 'SCALE', shaded, scale=ao_factor)

    tree.links.new(final_color, bsdf.inputs["Base Color"])
    _set_socket(bsdf, "Sheen Tint", (1.0, 1.0, 1.0, 1.0))
    if "Sheen Tint" in bsdf.inputs:
        tree.links.new(color, bsdf.inputs["Sheen Tint"])

    coord = tree.nodes.new("ShaderNodeTexCoord").outputs["Object"]
    wave = tree.nodes.new("ShaderNodeTexWave")
    wave.wave_type = 'BANDS'
    wave.bands_direction = 'DIAGONAL'
    wave.wave_profile = 'SIN'
    wave.inputs["Scale"].default_value = 16.0
    wave.inputs["Distortion"].default_value = 2.0
    wave.inputs["Detail"].default_value = 2.0
    tree.links.new(coord, wave.inputs["Vector"])

    fiber = tree.nodes.new("ShaderNodeTexNoise")
    fiber.inputs["Scale"].default_value = 85.0
    fiber.inputs["Detail"].default_value = 5.0
    tree.links.new(coord, fiber.inputs["Vector"])

    rough = _m(tree, 'MULTIPLY_ADD', fiber.outputs["Fac"], 0.16, 0.80)
    tree.links.new(rough, bsdf.inputs["Roughness"])

    height = _m(tree, 'MULTIPLY_ADD', wave.outputs["Fac"], 0.65, _m(tree, 'MULTIPLY', fiber.outputs["Fac"], 0.35))
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.65
    bump.inputs["Distance"].default_value = 0.00025
    tree.links.new(height, bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


def get_materials():
    return {
        "yarn": _create_material("Rug Wool Stitch", _build_yarn_shader),
        "backing": _create_material("Rug Canvas Backing", _build_backing_shader),
    }


def _stitch_leg(tree, start, end, peak, sink, radius_socket, width_factor=1.0):
    """Plump wool stitch leg tapering into corner holes and swelling at the center."""
    line = tree.nodes.new("GeometryNodeCurvePrimitiveLine")
    line.inputs["Start"].default_value = start
    line.inputs["End"].default_value = end

    resample = tree.nodes.new("GeometryNodeResampleCurve")
    resample.inputs["Mode"].default_value = 'Count'
    resample.inputs["Count"].default_value = 11
    tree.links.new(line.outputs["Curve"], resample.inputs["Curve"])

    t = tree.nodes.new("GeometryNodeSplineParameter").outputs["Factor"]
    centered = _m(tree, 'SUBTRACT', _m(tree, 'MULTIPLY', t, 2.0), 1.0)
    abs_c = _m(tree, 'ABSOLUTE', centered)
    c2 = _m(tree, 'MULTIPLY', abs_c, abs_c)
    c3 = _m(tree, 'MULTIPLY', c2, abs_c)

    arch = _m(tree, 'MULTIPLY_ADD', c3, -sink, peak)
    curve = _store_attr(tree, resample.outputs["Curve"], 'POINT', 'FLOAT', "z_arch", arch)

    taper = _m(tree, 'SUBTRACT', 1.0, _m(tree, 'MULTIPLY', 0.58, c2))
    final_rad = _m(tree, 'MULTIPLY', _m(tree, 'MULTIPLY', radius_socket, width_factor), taper)

    profile = tree.nodes.new("GeometryNodeCurvePrimitiveCircle")
    profile.inputs["Resolution"].default_value = 12
    profile.inputs["Radius"].default_value = 1.0

    tube = tree.nodes.new("GeometryNodeCurveToMesh")
    tube.inputs["Fill Caps"].default_value = True
    tree.links.new(curve, tube.inputs["Curve"])
    tree.links.new(profile.outputs["Curve"], tube.inputs["Profile Curve"])
    # Blender 5.3: Curve to Mesh scales the profile with "Scale", not the spline radius.
    tree.links.new(final_rad, tube.inputs["Scale"])

    flatten = tree.nodes.new("GeometryNodeTransform")
    flatten.inputs["Scale"].default_value = (1.0, 1.0, 0.65)
    tree.links.new(tube.outputs["Mesh"], flatten.inputs["Geometry"])

    offset = tree.nodes.new("ShaderNodeCombineXYZ")
    tree.links.new(_read_attr(tree, 'FLOAT', "z_arch"), offset.inputs["Z"])
    displace = tree.nodes.new("GeometryNodeSetPosition")
    tree.links.new(flatten.outputs[0], displace.inputs["Geometry"])
    tree.links.new(offset.outputs[0], displace.inputs["Offset"])
    return displace.outputs[0]


def _cross_stitch_mesh(tree, mat, radius_socket):
    """Dense two-strand wool cross-stitch filling the cell cleanly."""
    join = tree.nodes.new("GeometryNodeJoinGeometry")
    tree.links.new(_stitch_leg(tree, (-0.53, 0.53, 0.0), (0.53, -0.53, 0.0), 0.06, 0.16, radius_socket, 1.15), join.inputs[0])
    tree.links.new(_stitch_leg(tree, (-0.53, -0.53, 0.0), (0.53, 0.53, 0.0), 0.22, 0.34, radius_socket, 1.05), join.inputs[0])

    smooth = tree.nodes.new("GeometryNodeSetShadeSmooth")
    smooth.domain = 'FACE'
    smooth.inputs["Shade Smooth"].default_value = True
    tree.links.new(join.outputs[0], smooth.inputs["Mesh"])
    return _set_material(tree, smooth.outputs[0], mat)


def _whip_stitch_mesh(tree, mat, thickness_socket, loop_radius_socket):
    """Overcast / whip-stitch wool loop wrapping vertically (Y-Z) around the rug edge."""
    circle = tree.nodes.new("GeometryNodeCurvePrimitiveCircle")
    circle.inputs["Resolution"].default_value = 16
    circle.inputs["Radius"].default_value = 1.0

    # Rotate circle from X-Y plane into Y-Z plane so it wraps vertically around the rug thickness.
    to_yz = tree.nodes.new("GeometryNodeTransform")
    to_yz.inputs["Rotation"].default_value = (0.0, math.pi * 0.5, 0.0)
    tree.links.new(circle.outputs["Curve"], to_yz.inputs["Geometry"])

    half_h = _m(tree, 'MULTIPLY_ADD', thickness_socket, 0.55, 0.0012)
    wrap_y = _m(tree, 'MULTIPLY_ADD', thickness_socket, 0.85, 0.0028)
    scale_vec = tree.nodes.new("ShaderNodeCombineXYZ")
    scale_vec.inputs["X"].default_value = 1.0
    tree.links.new(wrap_y, scale_vec.inputs["Y"])
    tree.links.new(half_h, scale_vec.inputs["Z"])

    shape = tree.nodes.new("GeometryNodeTransform")
    tree.links.new(to_yz.outputs["Geometry"], shape.inputs["Geometry"])
    tree.links.new(scale_vec.outputs[0], shape.inputs["Scale"])
    shape.inputs["Rotation"].default_value = (0.0, 0.0, 0.35)

    profile = tree.nodes.new("GeometryNodeCurvePrimitiveCircle")
    profile.inputs["Resolution"].default_value = 10
    tree.links.new(loop_radius_socket, profile.inputs["Radius"])

    tube = tree.nodes.new("GeometryNodeCurveToMesh")
    tube.inputs["Fill Caps"].default_value = False
    tree.links.new(shape.outputs["Geometry"], tube.inputs["Curve"])
    tree.links.new(profile.outputs["Curve"], tube.inputs["Profile Curve"])

    smooth = tree.nodes.new("GeometryNodeSetShadeSmooth")
    smooth.domain = 'FACE'
    smooth.inputs["Shade Smooth"].default_value = True
    tree.links.new(tube.outputs["Mesh"], smooth.inputs["Mesh"])
    return _set_material(tree, smooth.outputs[0], mat)


def _create_inputs(ng, inputs):
    for name, sock_type, default, min_val, subtype in inputs:
        s = ng.interface.new_socket(name=name, in_out='INPUT', socket_type=sock_type)
        if default is not None:
            s.default_value = default
        if min_val is not None:
            s.min_value = min_val
        if subtype is not None:
            s.subtype = subtype


def _build_rug_mesh(mesh, settings, w, h):
    """Builds a closed flat horizontal rug slab on the X-Y plane (Z = 0 bottom, Z = thickness top)."""
    mats = get_materials()
    mesh.materials.clear()
    mesh.materials.append(mats["backing"])

    width_m = settings.width / 100.0
    length_m = settings.length / 100.0
    thick_m = settings.thickness / 1000.0
    half_w = 0.5 * width_m
    half_l = 0.5 * length_m

    bm = bmesh.new()
    uv_layer = bm.verts.layers.float_vector.new(ATTR_UV)
    top_layer = bm.faces.layers.float.new(ATTR_TOP)
    fabric_layer = bm.faces.layers.float_color.new(ATTR_FABRIC)

    verts_top = [[None] * (w + 1) for _ in range(h + 1)]
    verts_bot = [[None] * (w + 1) for _ in range(h + 1)]

    for iy in range(h + 1):
        y = -half_l + (iy / h) * length_m
        for ix in range(w + 1):
            x = -half_w + (ix / w) * width_m
            is_edge = ix == 0 or ix == w or iy == 0 or iy == h

            if is_edge:
                ve = bm.verts.new((x, y, 0.5 * thick_m))
                ve[uv_layer] = (float(ix), float(iy), 0.0)
                verts_top[iy][ix] = ve
                verts_bot[iy][ix] = ve
            else:
                vt = bm.verts.new((x, y, thick_m))
                vt[uv_layer] = (float(ix), float(iy), 0.0)
                verts_top[iy][ix] = vt

                vb = bm.verts.new((x, y, 0.0))
                vb[uv_layer] = (float(ix), float(iy), 0.0)
                verts_bot[iy][ix] = vb

    backing_col = tuple(settings.backing_color)

    for iy in range(h):
        for ix in range(w):
            ft = bm.faces.new((
                verts_top[iy][ix],
                verts_top[iy][ix + 1],
                verts_top[iy + 1][ix + 1],
                verts_top[iy + 1][ix],
            ))
            ft.smooth = True
            ft.material_index = 0
            ft[top_layer] = 1.0
            ft[fabric_layer] = backing_col

            fb = bm.faces.new((
                verts_bot[iy][ix],
                verts_bot[iy + 1][ix],
                verts_bot[iy + 1][ix + 1],
                verts_bot[iy][ix + 1],
            ))
            fb.smooth = True
            fb.material_index = 0
            fb[top_layer] = 0.0
            fb[fabric_layer] = backing_col

    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def _face_corner_pos(tree, sort_index):
    corner = tree.nodes.new("GeometryNodeCornersOfFace")
    corner.inputs["Sort Index"].default_value = sort_index
    vert = tree.nodes.new("GeometryNodeVertexOfCorner")
    tree.links.new(corner.outputs["Corner Index"], vert.inputs["Corner Index"])
    eval_pos = tree.nodes.new("GeometryNodeFieldAtIndex")
    eval_pos.domain = 'POINT'
    eval_pos.data_type = 'FLOAT_VECTOR'
    tree.links.new(vert.outputs["Vertex Index"], eval_pos.inputs["Index"])
    tree.links.new(tree.nodes.new("GeometryNodeInputPosition").outputs[0], _socket(eval_pos.inputs, "Value"))
    return _socket(eval_pos.outputs, "Value")


def get_rug_embroidery_group():
    """Geometry Nodes modifier: instances top stitches 1:1 and builds the wool whip-stitch edge."""
    if GROUP_EMBROIDERY in bpy.data.node_groups:
        return bpy.data.node_groups[GROUP_EMBROIDERY]
    ng = bpy.data.node_groups.new(GROUP_EMBROIDERY, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket(name="Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    _create_inputs(ng, [
        ("Stitches Width", "NodeSocketInt", 240, 1, None),
        ("Stitches Length", "NodeSocketInt", 360, 1, None),
        ("Pattern", "NodeSocketImage", None, None, None),
        ("Ignore Background", "NodeSocketBool", False, None, None),
        ("Background Color", "NodeSocketColor", (1.0, 1.0, 1.0, 1.0), None, None),
        ("Yarn Radius", "NodeSocketFloat", RADIUS_MEDIUM, 0.10, 'FACTOR'),
        ("Edge Style", "NodeSocketInt", 1, 0, None),
        ("Edge Match Pattern", "NodeSocketBool", False, None, None),
        ("Edge Wool Color", "NodeSocketColor", EDGE_WOOL_DEFAULT, None, None),
        ("Edge Stitch Spacing", "NodeSocketFloat", 0.0045, 0.001, 'DISTANCE'),
        ("Thickness", "NodeSocketFloat", 0.008, 0.001, 'DISTANCE'),
        ("Seed", "NodeSocketInt", 0, 0, None),
    ])

    n, l = ng.nodes, ng.links
    inp = n.new("NodeGroupInput").outputs
    out = n.new("NodeGroupOutput")
    mats = get_materials()
    body = inp["Geometry"]
    W, H = inp["Stitches Width"], inp["Stitches Length"]

    # 1. Separate top faces (is_top > 0.5) and capture normal, U tangent, and local cell size.
    is_top = _read_attr(ng, 'FLOAT', ATTR_TOP)
    sep_top = n.new("GeometryNodeSeparateGeometry")
    sep_top.domain = 'FACE'
    l.new(body, sep_top.inputs["Geometry"])
    l.new(_cmp(ng, 'GREATER_THAN', is_top, 0.5), sep_top.inputs["Selection"])

    p0 = _face_corner_pos(ng, 0)
    p1 = _face_corner_pos(ng, 1)
    p2 = _face_corner_pos(ng, 2)
    p3 = _face_corner_pos(ng, 3)
    vec_u = _vm(ng, 'SCALE', _vm(ng, 'ADD', _vm(ng, 'SUBTRACT', p1, p0), _vm(ng, 'SUBTRACT', p2, p3)), scale=0.5)
    vec_v = _vm(ng, 'SCALE', _vm(ng, 'ADD', _vm(ng, 'SUBTRACT', p3, p0), _vm(ng, 'SUBTRACT', p2, p1)), scale=0.5)
    kx = _vm(ng, 'LENGTH', vec_u)
    ky = _vm(ng, 'LENGTH', vec_v)
    kz = _m(ng, 'MULTIPLY', _m(ng, 'ADD', kx, ky), 0.5)
    cell_size = n.new("ShaderNodeCombineXYZ")
    l.new(kx, cell_size.inputs["X"])
    l.new(ky, cell_size.inputs["Y"])
    l.new(kz, cell_size.inputs["Z"])

    top_data = _store_attr(ng, sep_top.outputs["Selection"], 'FACE', 'FLOAT_VECTOR', ATTR_NORMAL, n.new("GeometryNodeInputNormal").outputs["Normal"])
    top_data = _store_attr(ng, top_data, 'FACE', 'FLOAT_VECTOR', ATTR_TANGENT, vec_u)
    top_data = _store_attr(ng, top_data, 'FACE', 'FLOAT_VECTOR', ATTR_CELL, cell_size.outputs[0])

    # 2. Convert top faces to points and sample pattern image at anchored UV.
    pts = n.new("GeometryNodeMeshToPoints")
    pts.mode = 'FACES'
    l.new(top_data, pts.inputs["Mesh"])

    sep_uv = n.new("ShaderNodeSeparateXYZ")
    l.new(_read_attr(ng, 'FLOAT_VECTOR', ATTR_UV), sep_uv.inputs[0])
    u, v = sep_uv.outputs["X"], sep_uv.outputs["Y"]
    coord = n.new("ShaderNodeCombineXYZ")
    l.new(_m(ng, 'DIVIDE', u, W), coord.inputs["X"])
    l.new(_m(ng, 'DIVIDE', v, H), coord.inputs["Y"])

    tex = n.new("GeometryNodeImageTexture")
    tex.interpolation = 'Closest'
    tex.extension = 'CLIP'
    l.new(inp["Pattern"], tex.inputs["Image"])
    l.new(coord.outputs[0], tex.inputs["Vector"])
    color = tex.outputs["Color"]
    pts_colored = _store_attr(ng, pts.outputs["Points"], 'POINT', 'FLOAT_COLOR', ATTR_YARN, color)

    bg_dist = _vm(ng, 'DISTANCE', color, inp["Background Color"])
    is_bg = _bool(ng, 'AND', inp["Ignore Background"], _cmp(ng, 'LESS_THAN', bg_dist, 0.05))
    sel = _bool(ng, 'AND', _cmp(ng, 'GREATER_EQUAL', u, 0.0), _cmp(ng, 'LESS_EQUAL', u, W))
    sel = _bool(ng, 'AND', sel, _cmp(ng, 'GREATER_EQUAL', v, 0.0))
    sel = _bool(ng, 'AND', sel, _cmp(ng, 'LESS_EQUAL', v, H))
    sel = _bool(ng, 'AND', sel, _cmp(ng, 'GREATER_THAN', tex.outputs["Alpha"], 0.5))
    sel = _bool(ng, 'AND', sel, _bool(ng, 'NOT', is_bg))

    # 3. Align Z to surface normal and X to U tangent, tucking perimeter stitches neatly inside edge binding.
    align_z = n.new("FunctionNodeAlignRotationToVector")
    align_z.axis = 'Z'
    l.new(_read_attr(ng, 'FLOAT_VECTOR', ATTR_NORMAL), align_z.inputs["Vector"])

    align_x = n.new("FunctionNodeAlignRotationToVector")
    align_x.axis = 'X'
    if hasattr(align_x, "pivot_axis"):
        align_x.pivot_axis = 'Z'
    if "Rotation" in align_x.inputs:
        l.new(align_z.outputs[0], align_x.inputs["Rotation"])
    l.new(_read_attr(ng, 'FLOAT_VECTOR', ATTR_TANGENT), align_x.inputs["Vector"])

    axis_rot = n.new("FunctionNodeAxisAngleToRotation")
    axis_rot.inputs["Axis"].default_value = (0.0, 0.0, 1.0)
    l.new(_rand(ng, -0.08, 0.08, inp["Seed"]), axis_rot.inputs["Angle"])
    rot = n.new("FunctionNodeRotateRotation")
    rot.rotation_space = 'LOCAL'
    l.new(align_x.outputs[0], rot.inputs["Rotation"])
    l.new(axis_rot.outputs[0], rot.inputs["Rotate By"])

    is_border = _bool(ng, 'OR', _cmp(ng, 'LESS_THAN', u, 1.0), _cmp(ng, 'GREATER_THAN', u, _m(ng, 'SUBTRACT', W, 1.0)))
    is_border = _bool(ng, 'OR', is_border, _cmp(ng, 'LESS_THAN', v, 1.0))
    is_border = _bool(ng, 'OR', is_border, _cmp(ng, 'GREATER_THAN', v, _m(ng, 'SUBTRACT', H, 1.0)))
    border_factor = _switch(ng, is_border, 1.0, 0.88)

    cell_attr = _read_attr(ng, 'FLOAT_VECTOR', ATTR_CELL)
    scale_factor = _m(ng, 'MULTIPLY', _rand(ng, 0.98, 1.06, _m(ng, 'ADD', inp["Seed"], 1.0)), border_factor)
    scale = _vm(ng, 'SCALE', cell_attr, scale=scale_factor)

    stitches = n.new("GeometryNodeInstanceOnPoints")
    l.new(pts_colored, stitches.inputs["Points"])
    l.new(sel, stitches.inputs["Selection"])
    l.new(_cross_stitch_mesh(ng, mats["yarn"], inp["Yarn Radius"]), stitches.inputs["Instance"])
    l.new(rot.outputs[0], stitches.inputs["Rotation"])
    l.new(scale, stitches.inputs["Scale"])

    jitter_vec = n.new("ShaderNodeCombineXYZ")
    l.new(_rand(ng, -0.025, 0.025, _m(ng, 'ADD', inp["Seed"], 2.0)), jitter_vec.inputs["X"])
    l.new(_rand(ng, -0.025, 0.025, _m(ng, 'ADD', inp["Seed"], 3.0)), jitter_vec.inputs["Y"])
    l.new(_rand(ng, -0.025, 0.025, _m(ng, 'ADD', inp["Seed"], 4.0)), jitter_vec.inputs["Z"])
    jitter_scaled = _vm(ng, 'MULTIPLY', jitter_vec.outputs[0], cell_attr)

    move_inst = n.new("GeometryNodeTranslateInstances")
    move_inst.inputs["Local Space"].default_value = True
    l.new(stitches.outputs[0], move_inst.inputs["Instances"])
    l.new(jitter_scaled, move_inst.inputs["Translation"])

    # 4. Perimeter wool edge binding (whip-stitched wool loops or smooth wool cord).
    is_edge = _bool(ng, 'AND',
                    _cmp(ng, 'GREATER_THAN', is_top, 0.1),
                    _cmp(ng, 'LESS_THAN', is_top, 0.9))
    sep_edge = n.new("GeometryNodeSeparateGeometry")
    sep_edge.domain = 'EDGE'
    l.new(body, sep_edge.inputs["Geometry"])
    l.new(is_edge, sep_edge.inputs["Selection"])

    to_curve = n.new("GeometryNodeMeshToCurve")
    l.new(sep_edge.outputs["Selection"], to_curve.inputs["Mesh"])

    sep_edge_uv = n.new("ShaderNodeSeparateXYZ")
    l.new(_read_attr(ng, 'FLOAT_VECTOR', ATTR_UV), sep_edge_uv.inputs[0])
    edge_coord = n.new("ShaderNodeCombineXYZ")
    l.new(_m(ng, 'DIVIDE', sep_edge_uv.outputs["X"], W), edge_coord.inputs["X"])
    l.new(_m(ng, 'DIVIDE', sep_edge_uv.outputs["Y"], H), edge_coord.inputs["Y"])

    edge_tex = n.new("GeometryNodeImageTexture")
    edge_tex.interpolation = 'Closest'
    edge_tex.extension = 'EXTEND'
    l.new(inp["Pattern"], edge_tex.inputs["Image"])
    l.new(edge_coord.outputs[0], edge_tex.inputs["Vector"])

    match_f = _switch(ng, inp["Edge Match Pattern"], 0.0, 1.0)
    inv_f = _m(ng, 'SUBTRACT', 1.0, match_f)
    edge_col = _vm(
        ng,
        'ADD',
        _vm(ng, 'SCALE', inp["Edge Wool Color"], scale=inv_f),
        _vm(ng, 'SCALE', edge_tex.outputs["Color"], scale=match_f),
    )

    # Option 1: Whip-stitched wool loops wrapping around the perimeter edge.
    resample_edge = n.new("GeometryNodeResampleCurve")
    resample_edge.inputs["Mode"].default_value = 'Length'
    l.new(to_curve.outputs["Curve"], resample_edge.inputs["Curve"])
    l.new(inp["Edge Stitch Spacing"], resample_edge.inputs["Length"])

    edge_pts = _store_attr(ng, resample_edge.outputs["Curve"], 'POINT', 'FLOAT_COLOR', ATTR_YARN, edge_col)

    edge_align_z = n.new("FunctionNodeAlignRotationToVector")
    edge_align_z.axis = 'Z'
    edge_align_z.inputs["Vector"].default_value = (0.0, 0.0, 1.0)

    edge_align_x = n.new("FunctionNodeAlignRotationToVector")
    edge_align_x.axis = 'X'
    if hasattr(edge_align_x, "pivot_axis"):
        edge_align_x.pivot_axis = 'Z'
    if "Rotation" in edge_align_x.inputs:
        l.new(edge_align_z.outputs[0], edge_align_x.inputs["Rotation"])
    l.new(n.new("GeometryNodeInputTangent").outputs["Tangent"], edge_align_x.inputs["Vector"])

    loop_radius = _m(ng, 'MULTIPLY', inp["Edge Stitch Spacing"], 0.48)
    whip_inst = n.new("GeometryNodeInstanceOnPoints")
    l.new(edge_pts, whip_inst.inputs["Points"])
    l.new(_whip_stitch_mesh(ng, mats["yarn"], inp["Thickness"], loop_radius), whip_inst.inputs["Instance"])
    l.new(edge_align_x.outputs[0], whip_inst.inputs["Rotation"])
    whip_inst.inputs["Scale"].default_value = (1.0, 1.0, 1.0)

    # Option 2: Continuous smooth wool cord along the perimeter.
    cord_profile = n.new("GeometryNodeCurvePrimitiveCircle")
    cord_profile.inputs["Resolution"].default_value = 10
    l.new(_m(ng, 'MULTIPLY_ADD', inp["Thickness"], 0.55, 0.001), cord_profile.inputs["Radius"])

    cord_tube = n.new("GeometryNodeCurveToMesh")
    cord_tube.inputs["Fill Caps"].default_value = False
    l.new(to_curve.outputs["Curve"], cord_tube.inputs["Curve"])
    l.new(cord_profile.outputs["Curve"], cord_tube.inputs["Profile Curve"])

    cord_smooth = n.new("GeometryNodeSetShadeSmooth")
    cord_smooth.domain = 'FACE'
    cord_smooth.inputs["Shade Smooth"].default_value = True
    l.new(cord_tube.outputs["Mesh"], cord_smooth.inputs["Mesh"])
    cord_geo = _store_attr(ng, cord_smooth.outputs[0], 'FACE', 'FLOAT_COLOR', ATTR_FABRIC, edge_col)
    cord_geo = _set_material(ng, cord_geo, mats["backing"])

    # Select edge binding mode: 0 = None, 1 = Wool Whip-Stitch, 2 = Smooth Wool Cord.
    is_whip = _cmp(ng, 'EQUAL', inp["Edge Style"], 1)
    is_cord = _cmp(ng, 'EQUAL', inp["Edge Style"], 2)
    edge_geo = _switch(ng, is_cord, None, cord_geo, data_type='GEOMETRY')
    edge_geo = _switch(ng, is_whip, edge_geo, whip_inst.outputs[0], data_type='GEOMETRY')

    # 5. Join rug base + wool edge binding + cross-stitch instances.
    join_all = n.new("GeometryNodeJoinGeometry")
    l.new(body, join_all.inputs[0])
    l.new(edge_geo, join_all.inputs[0])
    l.new(move_inst.outputs[0], join_all.inputs[0])
    l.new(join_all.outputs[0], out.inputs[0])
    return ng


def stitch_size_mm(width_cm, length_cm, w, h):
    """Cross-stitch cell size in millimeters."""
    return 10.0 * min(width_cm / w, length_cm / h)


def _set_inputs(mod, group, values):
    for item in group.interface.items_tree:
        if item.item_type == 'SOCKET' and item.in_out == 'INPUT' and item.name in values:
            getattr(mod.properties.inputs, item.identifier).value = values[item.name]


def _set_if_exists(obj, attr, val):
    if hasattr(obj, attr):
        setattr(obj, attr, val)


def _edge_style_index(style_str):
    if style_str == 'WHIP_STITCH':
        return 1
    if style_str == 'CORD':
        return 2
    return 0


def _configure_stiff_cloth(mod_cloth, active, stiffness_pct=92.0, num_vertices=40000):
    """Numerically stable hyper-stiff cloth settings for a dense woven carpet."""
    t = max(0.0, min(1.0, stiffness_pct / 100.0))
    vertex_mass = min(0.01, max(0.00005, 3.5 / max(1, num_vertices)))

    s = mod_cloth.settings
    _set_if_exists(s, "quality", 5)
    _set_if_exists(s, "mass", vertex_mass)
    _set_if_exists(s, "air_damping", 0.08)

    # High structural & bending stiffness within stable solver bounds (prevents NaN on fine grids).
    _set_if_exists(s, "tension_stiffness", 25.0 + 25.0 * t)
    _set_if_exists(s, "compression_stiffness", 25.0 + 25.0 * t)
    _set_if_exists(s, "shear_stiffness", 20.0 + 20.0 * t)
    _set_if_exists(s, "bending_stiffness", 2.0 + 10.0 * t)
    _set_if_exists(s, "tension_damping", 2.5)
    _set_if_exists(s, "compression_damping", 2.5)
    _set_if_exists(s, "shear_damping", 2.5)
    _set_if_exists(s, "bending_damping", 2.5)

    _set_if_exists(s, "use_internal_springs", False)
    _set_if_exists(s, "use_pressure", False)

    c = mod_cloth.collision_settings
    _set_if_exists(c, "use_collision", True)
    _set_if_exists(c, "use_self_collision", False)
    _set_if_exists(c, "distance_min", 0.002)
    _set_if_exists(c, "friction", 45.0)

    mod_cloth.show_viewport = active
    mod_cloth.show_render = active


def create_rug(context):
    settings = context.scene.cross_stitch_rug
    image = settings.image
    if image is None or image.size[0] == 0 or image.size[1] == 0:
        raise ValueError("Please load a pattern image first")
    mm = stitch_size_mm(settings.width, settings.length, image.size[0], image.size[1])
    if mm < MIN_STITCH_MM:
        raise ValueError(
            f"Stitch size would be {_fmt_cm(mm)} cm ({_fmt_mm(mm)} mm); minimum is 0.15 cm (1.5 mm). "
            "Use a lower-resolution pattern or increase rug dimensions."
        )
    if image.packed_file is None:
        image.pack()

    if context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')

    pattern = _active_pattern(settings)
    embroidery_group = get_rug_embroidery_group()

    mesh = bpy.data.meshes.new(OBJECT_NAME)
    _build_rug_mesh(mesh, settings, image.size[0], image.size[1])

    ob = bpy.data.objects.new(OBJECT_NAME, mesh)
    ob.location = context.scene.cursor.location
    context.scene.collection.objects.link(ob)

    # 1. Hyper-stiff cloth simulation on the real rug mesh
    mod_phys = ob.modifiers.new(MOD_PHYSICS, 'CLOTH')
    _configure_stiff_cloth(mod_phys, settings.use_physics, settings.stiffness, len(mesh.vertices))

    # 2. Cross-stitch embroidery + wool whip-stitch edge binding
    mod_emb = ob.modifiers.new(MOD_EMBROIDERY, 'NODES')
    mod_emb.node_group = embroidery_group
    _set_inputs(mod_emb, embroidery_group, {
        "Stitches Width": image.size[0],
        "Stitches Length": image.size[1],
        "Pattern": pattern,
        "Ignore Background": settings.ignore_background,
        "Background Color": settings.background_color,
        "Yarn Radius": _yarn_radius(settings.yarn_type),
        "Edge Style": _edge_style_index(settings.edge_style),
        "Edge Match Pattern": settings.edge_color_mode == 'MATCH_PATTERN',
        "Edge Wool Color": settings.edge_wool_color,
        "Edge Stitch Spacing": settings.edge_stitch_spacing / 1000.0,
        "Thickness": settings.thickness / 1000.0,
        "Seed": 0,
    })

    for o in list(context.selected_objects):
        o.select_set(False)
    ob.select_set(True)
    context.view_layer.objects.active = ob
    ob.update_tag()
    context.view_layer.update()
    return ob


def _scene_rugs(context):
    return [ob for ob in context.scene.objects if MOD_EMBROIDERY in ob.modifiers]


def _update_base_mesh(self, context):
    img = self.image
    if img is None or img.size[0] == 0 or img.size[1] == 0:
        return
    rugs = _scene_rugs(context)
    if not rugs:
        return
    pattern = _active_pattern(self)
    for ob in rugs:
        if not isinstance(ob.data, bpy.types.Mesh):
            continue
        _build_rug_mesh(ob.data, self, img.size[0], img.size[1])
        mod_phys = ob.modifiers.get(MOD_PHYSICS)
        if mod_phys is not None:
            _configure_stiff_cloth(mod_phys, self.use_physics, self.stiffness, len(ob.data.vertices))
        mod_emb = ob.modifiers.get(MOD_EMBROIDERY)
        if mod_emb is not None and mod_emb.node_group is not None:
            _set_inputs(mod_emb, mod_emb.node_group, {
                "Stitches Width": img.size[0],
                "Stitches Length": img.size[1],
                "Pattern": pattern,
                "Thickness": self.thickness / 1000.0,
            })
        ob.update_tag()


def _update_physics(self, context):
    for ob in _scene_rugs(context):
        mod_phys = ob.modifiers.get(MOD_PHYSICS)
        if mod_phys is not None:
            num_verts = len(ob.data.vertices) if isinstance(ob.data, bpy.types.Mesh) else 40000
            _configure_stiff_cloth(mod_phys, self.use_physics, self.stiffness, num_verts)


def _update_embroidery(self, context):
    values = {
        "Yarn Radius": _yarn_radius(self.yarn_type),
        "Edge Style": _edge_style_index(self.edge_style),
        "Edge Match Pattern": self.edge_color_mode == 'MATCH_PATTERN',
        "Edge Wool Color": self.edge_wool_color,
        "Edge Stitch Spacing": self.edge_stitch_spacing / 1000.0,
        "Thickness": self.thickness / 1000.0,
        "Ignore Background": self.ignore_background,
        "Background Color": self.background_color,
    }
    for ob in _scene_rugs(context):
        mod = ob.modifiers.get(MOD_EMBROIDERY)
        if mod is not None and mod.node_group is not None:
            _set_inputs(mod, mod.node_group, values)
            ob.update_tag()


def _update_pattern(self, context):
    if self.image is None:
        return
    rugs = _scene_rugs(context)
    if not rugs:
        return
    pattern = _active_pattern(self)
    for ob in rugs:
        mod = ob.modifiers.get(MOD_EMBROIDERY)
        if mod is not None and mod.node_group is not None:
            _set_inputs(mod, mod.node_group, {"Pattern": pattern})
            ob.update_tag()


class RugSettings(PropertyGroup):
    width: FloatProperty(name="Width (cm)", default=120.0, min=10.0, max=1000.0, update=_update_base_mesh)
    length: FloatProperty(name="Length (cm)", default=180.0, min=10.0, max=1000.0, update=_update_base_mesh)
    thickness: FloatProperty(
        name="Thickness (mm)",
        default=8.0,
        min=2.0,
        max=35.0,
        update=_update_base_mesh,
        description="Total thickness of the woven rug slab",
    )
    yarn_type: EnumProperty(
        name="Yarn Gauge",
        description="Wool thickness according to target cross-stitch size",
        items=[
            ('FINE', "Fine Rug Wool (~0.30 cm)", "Dense fine wool for ~0.30 cm (3 mm) stitches"),
            ('MEDIUM', "Medium Rug Wool (~0.50 cm)", "Standard carpet wool for ~0.50 cm (5 mm) stitches"),
            ('CHUNKY', "Chunky Rug Wool (~0.80 cm)", "Heavy chunky wool for ~0.80 cm (8 mm) stitches"),
        ],
        default='MEDIUM',
        update=_update_embroidery,
    )
    image: PointerProperty(name="Pattern", type=Image, update=_update_base_mesh)
    clean_islands: BoolProperty(
        name="Clean Color Islands",
        default=True,
        update=_update_pattern,
        description="Removes anti-aliased transition bands so no intermediate colors are invented",
    )
    max_colors: IntProperty(
        name="Max Yarn Colors",
        default=16,
        min=2,
        max=64,
        update=_update_pattern,
        description="Maximum number of pure wool colors extracted from the pattern",
    )
    edge_style: EnumProperty(
        name="Edge Binding",
        description="Perimeter wool finish around the rug border",
        items=[
            ('WHIP_STITCH', "Wool Whip-Stitch (Serged)", "Dense overcast wool loops wrapping around the rug edge"),
            ('CORD', "Smooth Wool Cord", "Continuous rounded wool piping around the perimeter"),
            ('NONE', "None (Flush Edge)", "No extra perimeter binding"),
        ],
        default='WHIP_STITCH',
        update=_update_embroidery,
    )
    edge_color_mode: EnumProperty(
        name="Edge Color",
        items=[
            ('CUSTOM', "Custom Wool Color", "Use a single solid wool color for the edge binding"),
            ('MATCH_PATTERN', "Match Pattern Border", "Automatically match the nearest pattern color along the edge"),
        ],
        default='CUSTOM',
        update=_update_embroidery,
    )
    edge_wool_color: FloatVectorProperty(
        name="Edge Wool Color",
        subtype='COLOR',
        size=4,
        min=0.0,
        max=1.0,
        default=EDGE_WOOL_DEFAULT,
        update=_update_embroidery,
    )
    edge_stitch_spacing: FloatProperty(
        name="Edge Stitch Pitch (mm)",
        default=4.5,
        min=1.5,
        max=15.0,
        update=_update_embroidery,
        description="Spacing and thickness of each overcast wool loop along the rug edge",
    )
    backing_color: FloatVectorProperty(
        name="Backing Color",
        subtype='COLOR',
        size=4,
        min=0.0,
        max=1.0,
        default=BACKING_DEFAULT,
        update=_update_base_mesh,
    )
    ignore_background: BoolProperty(name="Ignore Background", default=False, update=_update_embroidery)
    background_color: FloatVectorProperty(
        name="Background Color",
        subtype='COLOR',
        size=4,
        min=0.0,
        max=1.0,
        default=(1.0, 1.0, 1.0, 1.0),
        update=_update_embroidery,
    )
    use_physics: BoolProperty(
        name="Simulate Physics (Stiff Cloth)",
        default=True,
        update=_update_physics,
        description="Simulates a heavy, hyper-stiff woven rug settling onto floors or furniture",
    )
    stiffness: FloatProperty(
        name="Rug Stiffness",
        default=92.0,
        min=0.0,
        max=100.0,
        subtype='PERCENTAGE',
        update=_update_physics,
        description="Higher values make the rug super rigid so it stays flat without soft cloth wrinkles",
    )


class RUG_OT_create(Operator):
    bl_idname = "rug.create"
    bl_label = "Create Rug"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        try:
            create_rug(context)
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        return {'FINISHED'}


class RUG_OT_freeze_pose(Operator):
    bl_idname = "rug.freeze_pose"
    bl_label = "Freeze Pose (Apply Physics)"
    bl_description = "Applies the simulated rug shape and removes cloth physics to speed up the scene"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and MOD_PHYSICS in ob.modifiers

    def execute(self, context):
        ob = context.active_object
        if MOD_PHYSICS in ob.modifiers:
            bpy.ops.object.modifier_apply(modifier=MOD_PHYSICS)
        self.report({'INFO'}, "Pose frozen: cloth physics applied and embroidery remains active")
        return {'FINISHED'}


class RUG_OT_load_pattern(Operator, ImportHelper):
    bl_idname = "rug.load_pattern"
    bl_label = "Load Pattern"
    bl_description = "Choose the pattern image (PNG, JPG, WebP...); each pixel becomes one cross-stitch"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".png"
    filter_glob: bpy.props.StringProperty(
        default="*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.tga;*.tif;*.tiff",
        options={'HIDDEN'},
    )

    def execute(self, context):
        image = bpy.data.images.load(self.filepath, check_existing=True)
        if image.packed_file is None:
            image.pack()
        context.scene.cross_stitch_rug.image = image
        self.report({'INFO'}, f"Pattern loaded: {image.name} ({image.size[0]} × {image.size[1]})")
        return {'FINISHED'}


class RUG_PT_panel(Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Rug"
    bl_label = "Cross-Stitch Rug"

    def draw(self, context):
        settings = context.scene.cross_stitch_rug
        col = self.layout.column(align=True)
        col.prop(settings, "width")
        col.prop(settings, "length")
        col.prop(settings, "thickness")

        self.layout.prop(settings, "yarn_type")
        target = _target_mm(settings.yarn_type)
        ideal_w = max(1, round((settings.width * 10.0) / target))
        ideal_h = max(1, round((settings.length * 10.0) / target))
        self.layout.label(text=f"Ideal pattern ({_fmt_cm(target)} cm): {ideal_w} × {ideal_h} px", icon='GRID')

        row = self.layout.row(align=True)
        row.operator("rug.load_pattern", icon='FILEBROWSER')
        row.label(text=settings.image.name if settings.image else "No pattern")

        self.layout.prop(settings, "clean_islands")
        if settings.clean_islands:
            self.layout.prop(settings, "max_colors")

        self.layout.prop(settings, "edge_style")
        if settings.edge_style != 'NONE':
            self.layout.prop(settings, "edge_color_mode")
            if settings.edge_color_mode == 'CUSTOM':
                self.layout.prop(settings, "edge_wool_color")
            if settings.edge_style == 'WHIP_STITCH':
                self.layout.prop(settings, "edge_stitch_spacing")

        self.layout.prop(settings, "backing_color")
        self.layout.prop(settings, "ignore_background")
        if settings.ignore_background:
            self.layout.prop(settings, "background_color")

        self.layout.prop(settings, "use_physics")
        if settings.use_physics:
            self.layout.prop(settings, "stiffness")
            self.layout.label(text="Turn off Rug Embroidery monitor while simulating", icon='INFO')
            ob = context.active_object
            if ob is not None and MOD_PHYSICS in ob.modifiers:
                self.layout.operator("rug.freeze_pose", icon='FREEZE')

        image = settings.image
        valid_stitch = True
        if image is not None and image.size[0] > 0 and image.size[1] > 0:
            mm = stitch_size_mm(settings.width, settings.length, image.size[0], image.size[1])
            if mm < MIN_STITCH_MM:
                valid_stitch = False
                self.layout.label(text=f"Stitch: {_fmt_cm(mm)} cm (min 0.15 cm)", icon='ERROR')
            else:
                self.layout.label(text=f"Stitch: {_fmt_cm(mm)} cm ({_fmt_mm(mm)} mm) · {image.size[0]}×{image.size[1]}")

        row_create = self.layout.row()
        row_create.enabled = valid_stitch
        row_create.operator("rug.create", icon='ADD')


CLASSES = (
    RugSettings,
    RUG_OT_create,
    RUG_OT_freeze_pose,
    RUG_OT_load_pattern,
    RUG_PT_panel,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.cross_stitch_rug = PointerProperty(type=RugSettings)


def unregister():
    del bpy.types.Scene.cross_stitch_rug
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)