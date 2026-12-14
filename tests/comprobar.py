"""Automatic check for the Cross-Stitch Rug add-on.

Run:
  blender -b --factory-startup --python-exit-code 1 --python tests/comprobar.py

Covers the geometry that has broken before: wool thickness must reach the stitch,
sizes must update every rug in the scene (including after Freeze Pose), and the
edge binding must add geometry.
"""
import math
import os
import sys

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import CRS_Rug as rug

W, H = 40, 48


def pattern(w, h, name):
    img = bpy.data.images.new(name, w, h, alpha=True)
    px = [0.0] * (w * h * 4)
    for j in range(h):
        for i in range(w):
            k = (j * w + i) * 4
            px[k:k + 4] = (0.6, 0.3, 0.1, 1.0)
    img.pixels = px
    img.pack()
    return img


def instances(ob, verts=None):
    deps = bpy.context.evaluated_depsgraph_get()
    found = 0
    for inst in deps.object_instances:
        if inst.is_instance and inst.parent.original == ob:
            if verts is None or len(inst.object.data.vertices) == verts:
                found += 1
    return found


def stitch_extent(ob):
    """Max |x|/|y| of a stitch template, in cell units (0.5 would be a single cell)."""
    deps = bpy.context.evaluated_depsgraph_get()
    extent = 0.0
    found = False
    for inst in deps.object_instances:
        if inst.is_instance and inst.parent.original == ob:
            me = inst.object.data
            if len(me.vertices) != 264:
                continue
            found = True
            for v in me.vertices:
                extent = max(extent, abs(v.co.x), abs(v.co.y))
    assert found, "no stitch instance found"
    return extent


def x_span(ob):
    xs = [v.co.x for v in ob.data.vertices]
    return max(xs) - min(xs)


def expect_cancelled():
    before = len(bpy.data.objects)
    try:
        result = bpy.ops.rug.create()
    except RuntimeError:
        result = {'CANCELLED'}
    assert result == {'CANCELLED'}, result
    assert len(bpy.data.objects) == before, "a rug was created despite the rejection"


def check():
    rug.register()
    st = bpy.context.scene.cross_stitch_rug
    st.width, st.length, st.thickness = 120.0, 180.0, 8.0
    st.edge_style = 'NONE'

    # 300 px on a 10 cm rug -> 0.33 mm stitch, below the 1.5 mm minimum.
    st.width, st.length = 10.0, 10.0
    st.image = pattern(300, 300, "too_dense")
    expect_cancelled()

    # 40 x 48 stitches on 120 x 180 cm -> 3 cm cells.
    st.width, st.length = 120.0, 180.0
    st.image = pattern(W, H, "pattern")
    assert bpy.ops.rug.create() == {'FINISHED'}
    ob = bpy.context.view_layer.objects.active
    assert ob is not None and ob.name == rug.OBJECT_NAME, ob

    assert [m.name for m in ob.modifiers] == [rug.MOD_PHYSICS, rug.MOD_EMBROIDERY]
    assert [m.type for m in ob.modifiers] == ['CLOTH', 'NODES']
    assert instances(ob) == W * H, instances(ob)
    faces_none = len(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.polygons)

    # The wool gauge must change the tube: Curve to Mesh "Scale" in Blender 5.3.
    st.yarn_type = 'FINE'
    fine = stitch_extent(ob)
    st.yarn_type = 'CHUNKY'
    chunky = stitch_extent(ob)
    assert 0.45 < fine < 0.90, f"FINE stitch has no wool radius ({fine:.3f})"
    assert 0.45 < chunky < 0.90, f"CHUNKY stitch has no wool radius ({chunky:.3f})"
    assert chunky > fine + 0.005, (fine, chunky)

    # Edge binding: whip stitch adds loops; cord adds real geometry.
    st.edge_style = 'WHIP_STITCH'
    assert instances(ob) > W * H
    st.edge_style = 'CORD'
    assert instances(ob) == W * H
    faces_cord = len(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.polygons)
    assert faces_cord > faces_none, (faces_none, faces_cord)

    # Freeze removes the cloth; resizing must still rebuild the base mesh.
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.rug.freeze_pose()
    assert [m.name for m in ob.modifiers] == [rug.MOD_EMBROIDERY]
    st.width = 240.0
    assert abs(x_span(ob) - 2.4) < 0.01, x_span(ob)

    # Edits must reach the rug even when another object is active.
    bpy.ops.mesh.primitive_cube_add()
    st.width = 300.0
    assert abs(x_span(ob) - 3.0) < 0.01, x_span(ob)

    print("OK")


if __name__ == "__main__":
    check()
