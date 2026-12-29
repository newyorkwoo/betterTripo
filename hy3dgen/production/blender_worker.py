"""Runs INSIDE Blender (``blender -b --factory-startup -P blender_worker.py -- job.json``).

Stages (one Blender process each, so the Python auto-rigger can run in between):
  retopo : source GLB -> welded high mesh + quad low mesh   (work.blend, low.npz)
  bake   : contact cuts and UVs, then high -> low base colour / roughness / metallic / normal / AO (PNG files)
  export : low + maps + optional rig -> GLB / FBX / USDZ / OBJ, LODs, separated parts
"""
import json
import math
import os
import sys

import bpy
import numpy as np

JOB = json.load(open(sys.argv[sys.argv.index('--') + 1], encoding='utf-8'))
WORK = JOB['work_dir']
REPORT = {}


def path(name):
    return os.path.join(WORK, name)


def activate(obj, *others):
    bpy.ops.object.select_all(action='DESELECT')
    for o in others:
        o.select_set(True)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def topology(obj):
    """Face counts plus open / non-manifold edge counts."""
    me = obj.data
    counts = np.bincount([l.edge_index for l in me.loops], minlength=len(me.edges))
    sizes = np.array([p.loop_total for p in me.polygons])
    return {'faces': len(sizes), 'triangles': int((sizes - 2).sum()), 'vertices': len(me.vertices),
            'quad_pct': round(100.0 * float((sizes == 4).mean()), 1) if len(sizes) else 0.0,
            'boundary_edges': int((counts == 1).sum()), 'non_manifold_edges': int((counts > 2).sum())}


def is_closed(obj):
    t = topology(obj)
    return t['boundary_edges'] == 0 and t['non_manifold_edges'] == 0


def smooth(obj):
    obj.data.polygons.foreach_set('use_smooth', [True] * len(obj.data.polygons))


def duplicate(obj, name):
    new = obj.copy()
    new.data = obj.data.copy()
    new.name = new.data.name = name
    bpy.context.collection.objects.link(new)
    return new


# ---------------------------------------------------------------- retopo
QF_SCALE = 100.0  # QuadriFlow rejects edges shorter than an absolute 1e-4, common on 2-unit models


def edit_mesh(obj, *ops):
    activate(obj)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_mode(type='VERT')
    bpy.ops.mesh.select_all(action='SELECT')
    for op in ops:
        op()
    bpy.ops.object.mode_set(mode='OBJECT')


def fix_normals():
    bpy.ops.mesh.normals_make_consistent(inside=False)


def select_boundary():
    bpy.ops.mesh.select_all(action='DESELECT')
    bpy.ops.mesh.select_non_manifold(extend=False, use_wire=False, use_boundary=True, use_multi_face=False,
                                     use_non_contiguous=False, use_verts=False)


def close_holes():
    """Fill every opening. Loops that touch themselves cannot be filled: trim their faces and retry."""
    for _ in range(4):
        select_boundary()
        bpy.ops.mesh.fill_holes(sides=0)
        select_boundary()
        if not bpy.context.object.data.total_vert_sel:
            break
        bpy.ops.mesh.delete(type='VERT')
    bpy.ops.mesh.select_all(action='SELECT')


def shells(obj):
    """Connected pieces as lists of vertex indices, largest first."""
    from collections import defaultdict
    root = list(range(len(obj.data.vertices)))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for e in obj.data.edges:
        a, b = find(e.vertices[0]), find(e.vertices[1])
        if a != b:
            root[a] = b
    groups = defaultdict(list)
    for i in range(len(root)):
        groups[find(i)].append(i)
    return sorted(groups.values(), key=len, reverse=True)


def drop_new_crumbs(low, source_shells):
    """Remeshing breaks thin strands into floating crumbs; the source had fewer pieces than that."""
    import bmesh
    pieces = shells(low)
    crumbs = {i for g in pieces[source_shells:] if len(g) < 0.01 * len(low.data.vertices) for i in g}
    if crumbs:
        bm = bmesh.new()
        bm.from_mesh(low.data)
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.index in crumbs], context='VERTS')
        bm.to_mesh(low.data)
        bm.free()
    REPORT['crumbs_removed'] = sum(1 for g in pieces[source_shells:] if g[0] in crumbs)


def warp_face(obj, grow, scale=1.0, gain=1.0):
    """Enlarge the face (or undo it), so that steps sharing detail out by area spend more on it."""
    if not JOB.get('face'):
        return
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    import face_focus
    (x, y, z), radius = JOB['face']
    region = np.array([x, -z, y]) * scale, radius * scale
    co = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get('co', co)
    co = (face_focus.focus if grow else face_focus.unfocus)(co.reshape(-1, 3), region, gain)
    obj.data.vertices.foreach_set('co', co.astype(np.float32).ravel())
    obj.data.update()


def quad_remesh(high, size):
    """QuadriFlow on the welded mesh; if it is not a clean manifold, on voxel-repaired copies of it."""
    import mathutils
    for res in JOB['resolutions']:
        low = duplicate(high, 'low')
        low.data.materials.clear()
        if res is None and not is_closed(low):
            bpy.data.objects.remove(low)
            continue
        if res is not None:
            activate(low)
            low.data.remesh_voxel_size = size / res
            bpy.ops.object.voxel_remesh()
        low.data.transform(mathutils.Matrix.Scale(QF_SCALE, 4))
        warp_face(low, True, QF_SCALE)
        edit_mesh(low, fix_normals)
        try:
            done = 'FINISHED' in bpy.ops.object.quadriflow_remesh(
                mode='FACES', target_faces=JOB['target_quads'], seed=0, use_mesh_symmetry=False)
        except RuntimeError:
            done = False
        if done and len(low.data.polygons) > 0.3 * JOB['target_quads']:
            warp_face(low, False, QF_SCALE)
            low.data.transform(mathutils.Matrix.Scale(1 / QF_SCALE, 4))
            drop_new_crumbs(low, len(shells(high)))
            edit_mesh(low, close_holes, fix_normals)
            REPORT['method'] = 'quadriflow' if res is None else f'voxel{res}+quadriflow'
            return low
        bpy.data.objects.remove(low)
    low = duplicate(high, 'low')
    low.data.materials.clear()
    activate(low)
    mod = low.modifiers.new('d', 'DECIMATE')
    mod.ratio = min(1.0, 2.0 * JOB['target_quads'] / sum(p.loop_total - 2 for p in low.data.polygons))
    bpy.ops.object.modifier_apply(modifier=mod.name)
    edit_mesh(low, bpy.ops.mesh.tris_convert_to_quads)
    REPORT['method'] = 'decimate+tris_to_quads'
    return low


def stage_retopo():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=JOB['source'])
    meshes = [o for o in bpy.data.objects if o.type == 'MESH']
    for o in meshes:
        world = o.matrix_world.copy()
        o.parent = None
        o.modifiers.clear()
        o.matrix_world = world
    activate(meshes[0], *meshes[1:])
    if len(meshes) > 1:
        bpy.ops.object.join()
    high = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for o in list(bpy.data.objects):
        if o is not high:
            bpy.data.objects.remove(o)
    high.name = 'high'
    size = max(high.dimensions)

    # glTF splits vertices at UV seams. UVs live on loops, so welding keeps the texture intact.
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.remove_doubles(threshold=size * 1e-6)
    bpy.ops.object.mode_set(mode='OBJECT')
    if high.data.has_custom_normals:
        bpy.ops.mesh.customdata_custom_splitnormals_clear()
    smooth(high)
    REPORT['source'] = topology(high)

    low = quad_remesh(high, size)
    smooth(low)
    REPORT['low'] = topology(low)

    v, f = tri_arrays(low)
    owner = np.array([t.polygon_index for t in low.data.loop_triangles])
    # Blender Z-up -> glTF Y-up, the convention of the Python side
    np.savez(path('low.npz'), vertices=np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1), faces=f, polygon=owner)
    save_print_mesh(high, size)
    bpy.ops.wm.save_as_mainfile(filepath=path('work.blend'), check_existing=False)


# ---------------------------------------------------------------- bake
def principled(mat):
    return next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None) if mat.node_tree else None


def route_to_emission(obj, socket_name, default):
    """Drive every material's output with one Principled input, as unlit emission."""
    for mat in obj.data.materials:
        nt = mat.node_tree
        out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output)
        em = nt.nodes.get('__bake') or nt.nodes.new('ShaderNodeEmission')
        em.name = '__bake'
        for l in list(em.inputs['Color'].links):
            nt.links.remove(l)
        bsdf = principled(mat)
        sock = bsdf.inputs[socket_name] if bsdf else None
        if sock is not None and sock.is_linked:
            nt.links.new(sock.links[0].from_socket, em.inputs['Color'])
        else:
            val = sock.default_value if sock is not None else default
            em.inputs['Color'].default_value = tuple(val) if hasattr(val, '__len__') else (val, val, val, 1)
        nt.links.new(em.outputs[0], out.inputs['Surface'])


def tri_arrays(obj):
    me = obj.data
    me.calc_loop_triangles()
    v = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', v)
    f = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get('vertices', f)
    return v.reshape(-1, 3), f.reshape(-1, 3)


def tri_closed(f):
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    return bool((np.unique(e, axis=0, return_counts=True)[1] == 2).all())


def save_print_mesh(high, size):
    """Print from the detailed mesh; voxel-repair it only when it is not already a closed solid."""
    for res in (None, 400, 300, 200):
        o = duplicate(high, 'print')
        if res is not None:
            activate(o)
            o.data.remesh_voxel_size = size / res
            bpy.ops.object.voxel_remesh()
        v, f = tri_arrays(o)
        bpy.data.objects.remove(o)
        if tri_closed(f):
            break
    REPORT['print_repair'] = res and f'voxel{res}'
    np.savez(path('print.npz'), vertices=v, faces=f)


def apply_cut(low, cut):
    """Rebuild the low mesh with the auto-rigger's cuts, keeping every quad the cut did not touch."""
    import bmesh
    before = np.load(path('low.npz'))
    v = cut['vertices']
    kept = set(map(tuple, cut['faces'].tolist()))
    tris = [[] for _ in low.data.polygons]
    for t, poly in zip(before['faces'].tolist(), before['polygon']):
        tris[poly].append(tuple(t))
    faces = []
    for poly, own in zip(low.data.polygons, tris):
        alive = [t for t in own if t in kept]
        faces.extend([tuple(poly.vertices)] if len(alive) == len(own) else alive)
    faces.extend(kept - set(map(tuple, before['faces'].tolist())))
    me = bpy.data.meshes.new('low')
    me.from_pydata(np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1).tolist(), [], faces)
    me.update()
    bm = bmesh.new()  # close what the cut opened: one cap on the hair or arm, one on the body
    bm.from_mesh(me)
    bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=0)
    caps = bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])['faces']
    # A cap that spans from one shoulder to the other would show as a flat shard: better a hidden gap.
    span = 0.06 * max(low.dimensions)
    wide = [f for f in caps if max(e.calc_length() for e in f.edges) > span]
    REPORT['caps_dropped'] = len(wide)
    bmesh.ops.delete(bm, geom=wide, context='FACES_ONLY')
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    low.data = me
    smooth(low)
    REPORT['low'] = topology(low)


def unwrap(low):
    while low.data.uv_layers:
        low.data.uv_layers.remove(low.data.uv_layers[0])
    low.data.uv_layers.new(name='UVMap')
    rest = np.empty(len(low.data.vertices) * 3, np.float32)
    low.data.vertices.foreach_get('co', rest)
    warp_face(low, True, gain=1.5)
    edit_mesh(low, lambda: bpy.ops.uv.smart_project(angle_limit=math.radians(66),
                                                    island_margin=4.0 / JOB['texture_size']))
    low.data.vertices.foreach_set('co', rest)
    low.data.update()


def stage_bake():
    bpy.ops.wm.open_mainfile(filepath=path('work.blend'))
    high, low = bpy.data.objects['high'], bpy.data.objects['low']
    if JOB.get('cut'):
        apply_cut(low, np.load(JOB['cut']))
    unwrap(low)
    me = low.data                    # for repairing the maps afterwards
    me.calc_loop_triangles()
    loops = np.array([t.loops[:] for t in me.loop_triangles], np.int32)
    uv = np.empty(2 * len(me.loops), np.float32)
    me.uv_layers.active.data.foreach_get('uv', uv)
    np.savez(path('unwrapped.npz'), vertices=np.array([v.co[:] for v in me.vertices], np.float32),
             faces=np.array([t.vertices[:] for t in me.loop_triangles], np.int32), uv=uv.reshape(-1, 2), uv_faces=loops)
    bpy.ops.wm.save_as_mainfile(filepath=path('work.blend'), check_existing=False)
    size, res = max(high.dimensions), JOB['texture_size']
    if not high.data.materials:
        m = bpy.data.materials.new('plain')
        m.use_nodes = True
        high.data.materials.append(m)
        attr = high.data.color_attributes
        if len(attr):
            n = m.node_tree.nodes.new('ShaderNodeVertexColor')
            n.layer_name = attr[0].name
            m.node_tree.links.new(n.outputs['Color'], principled(m).inputs['Base Color'])

    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    try:
        prefs = bpy.context.preferences.addons['cycles'].preferences
        for backend in ('METAL', 'OPTIX', 'CUDA'):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                break
            except TypeError:
                continue
        for d in prefs.devices:
            d.use = d.type != 'CPU'
        if any(d.use for d in prefs.devices):
            sc.cycles.device = 'GPU'
    except (KeyError, AttributeError):
        pass
    REPORT['bake_device'] = sc.cycles.device

    mat = bpy.data.materials.new('bake_target')
    mat.use_nodes = True
    low.data.materials.append(mat)
    node = mat.node_tree.nodes.new('ShaderNodeTexImage')
    mat.node_tree.nodes.active = node
    activate(low, high)

    def bake(name, kind, samples, colorspace, socket=None, default=0.0):
        img = bpy.data.images.new(name, res, res, alpha=False)
        img.colorspace_settings.name = colorspace
        node.image = img
        if socket:
            route_to_emission(high, socket, default)
        sc.cycles.samples = samples
        bpy.ops.object.bake(type=kind, use_selected_to_active=True, use_cage=False,
                            cage_extrusion=size * JOB['cage'], max_ray_distance=size * JOB['cage'] * 2,
                            margin=max(4, res // 256), use_clear=True, normal_space='TANGENT')
        img.filepath_raw, img.file_format = path(f'{name}.png'), 'PNG'
        img.save()

    bake('basecolor', 'EMIT', 1, 'sRGB', 'Base Color', (0.8, 0.8, 0.8, 1))
    bake('roughness', 'EMIT', 1, 'Non-Color', 'Roughness', 0.5)
    bake('metallic', 'EMIT', 1, 'Non-Color', 'Metallic', 0.0)
    bake('normal', 'NORMAL', 1, 'Non-Color')
    high.hide_render = True          # AO of the low mesh itself, so nothing is self-shadowed by the cage
    activate(low)
    img = bpy.data.images.new('ao', res, res, alpha=False)
    img.colorspace_settings.name = 'Non-Color'
    node.image = img
    sc.cycles.samples = JOB['ao_samples']
    bpy.ops.object.bake(type='AO', use_selected_to_active=False, margin=max(4, res // 256), use_clear=True)
    img.filepath_raw, img.file_format = path('ao.png'), 'PNG'
    img.save()


# ---------------------------------------------------------------- export
def build_material():
    mat = bpy.data.materials.new('production_pbr')
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = principled(mat)

    def tex(file, space):
        n = nt.nodes.new('ShaderNodeTexImage')
        n.image = bpy.data.images.load(path(file))
        n.image.colorspace_settings.name = space
        return n

    nt.links.new(tex('basecolor.png', 'sRGB').outputs['Color'], bsdf.inputs['Base Color'])
    sep = nt.nodes.new('ShaderNodeSeparateColor')  # glTF packing: R=AO G=roughness B=metallic
    nt.links.new(tex('orm.png', 'Non-Color').outputs['Color'], sep.inputs[0])
    nt.links.new(sep.outputs[1], bsdf.inputs['Roughness'])
    nt.links.new(sep.outputs[2], bsdf.inputs['Metallic'])
    nm = nt.nodes.new('ShaderNodeNormalMap')
    nt.links.new(tex('normal.png', 'Non-Color').outputs['Color'], nm.inputs['Color'])
    nt.links.new(nm.outputs['Normal'], bsdf.inputs['Normal'])
    group = bpy.data.node_groups.new('glTF Material Output', 'ShaderNodeTree')
    group.interface.new_socket('Occlusion', in_out='INPUT', socket_type='NodeSocketFloat')
    g = nt.nodes.new('ShaderNodeGroup')
    g.node_tree = group
    nt.links.new(sep.outputs[0], g.inputs['Occlusion'])
    return mat


def build_armature(rig):
    names, parents = [str(n) for n in rig['names']], rig['parents']
    p = rig['positions']
    pos = np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1).astype(float)
    arm = bpy.data.objects.new('Armature', bpy.data.armatures.new('Armature'))
    bpy.context.collection.objects.link(arm)
    activate(arm)
    bpy.ops.object.mode_set(mode='EDIT')
    unit = 0.02 * float(np.ptp(pos, axis=0).max())
    bones = []
    for j, n in enumerate(names):
        b = arm.data.edit_bones.new(n)
        kids = [k for k in range(len(names)) if parents[k] == j]
        tail = pos[kids].mean(0) if kids else None
        if tail is None or np.linalg.norm(tail - pos[j]) < 1e-4:
            d = pos[j] - pos[parents[j]] if parents[j] >= 0 else np.array([0, 0, 1.0])
            n_d = np.linalg.norm(d)
            tail = pos[j] + (d / n_d if n_d > 1e-6 else np.array([0, 0, 1.0])) * unit
        b.head, b.tail = pos[j], tail
        bones.append(b)
    for j, b in enumerate(bones):
        if parents[j] >= 0:
            b.parent = bones[parents[j]]
    bpy.ops.object.mode_set(mode='OBJECT')
    return arm, names


def bind(obj, arm, names, rig):
    idx, w = rig['joint_indices'], rig['joint_weights']
    groups = [obj.vertex_groups.new(name=n) for n in names]
    for v, k in zip(*np.nonzero(w > 1e-4)):
        groups[idx[v, k]].add([int(v)], float(w[v, k]), 'ADD')
    obj.parent = arm
    obj.modifiers.new('Armature', 'ARMATURE').object = arm


def add_clips(arm, names, rig):
    """Key each solved clip onto the bones as its own action on a muted NLA track."""
    import mathutils
    clips = [str(c) for c in rig['clip_names']] if 'clip_names' in rig else []
    if not clips:
        return clips
    bpy.context.scene.render.fps = int(rig['fps'])
    C = mathutils.Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))  # glTF Y-up -> Blender Z-up
    arm.animation_data_create()
    root = int(np.nonzero(rig['parents'] < 0)[0][0])
    rest = [arm.data.bones[n].matrix_local.to_3x3() for n in names]
    for pb in arm.pose.bones:
        pb.rotation_mode = 'QUATERNION'
    for clip in clips:
        R, T = rig[f'clip_{clip}_R'], rig[f'clip_{clip}_T']
        arm.animation_data.action = bpy.data.actions.new(clip)
        moving = [j for j in range(len(names)) if np.abs(R[:, j] - np.eye(3)).max() > 1e-6 or j == root]
        prev = {}
        for f in range(len(R)):
            for j in moving:
                pb = arm.pose.bones[names[j]]
                q = (rest[j].inverted() @ C @ mathutils.Matrix(R[f, j].tolist()) @ C.inverted() @ rest[j]).to_quaternion()
                if j in prev:
                    q.make_compatible(prev[j])
                prev[j] = q
                pb.rotation_quaternion = q
                pb.keyframe_insert('rotation_quaternion', frame=f)
                if j == root:
                    pb.location = rest[j].inverted() @ (C @ mathutils.Vector(T[f].tolist()))
                    pb.keyframe_insert('location', frame=f)
        action = arm.animation_data.action
        track = arm.animation_data.nla_tracks.new()
        track.name = clip
        strip = track.strips.new(clip, 0, action)
        strip.name = clip
        track.mute = False
        arm.animation_data.action = None
        for pb in arm.pose.bones:
            pb.rotation_quaternion = (1, 0, 0, 0)
            pb.location = (0, 0, 0)
    return clips


def export_glb(file, objs, animations=False):
    activate(objs[0], *objs[1:])
    bpy.ops.export_scene.gltf(filepath=file, export_format='GLB', use_selection=True, export_yup=True,
                              export_tangents=False, export_animations=animations,
                              **({'export_animation_mode': 'NLA_TRACKS'} if animations else {}))


def split_parts(low, labels, label_names):
    """One closed object per body part, cut from the textured quad mesh."""
    import bmesh
    parts = []
    for li, name in enumerate(label_names):
        if not (labels == li).any():
            continue
        o = duplicate(low, name)
        o.parent = None
        o.modifiers.clear()
        o.vertex_groups.clear()
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if labels[f.index] != li], context='FACES')
        bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=0)
        bm.to_mesh(o.data)
        bm.free()
        parts.append(o)
    return parts


def stage_export():
    bpy.ops.wm.open_mainfile(filepath=path('work.blend'))
    bpy.data.objects.remove(bpy.data.objects['high'])
    low, out = bpy.data.objects['low'], JOB['out_dir']
    low.data.materials.clear()
    low.data.materials.append(build_material())
    low.name = low.data.name = 'model'
    formats, files = JOB['formats'], {}

    def target(name):
        files[name] = os.path.join(out, name)
        return files[name]

    # static formats first: they must not depend on the armature
    if 'glb' in formats:
        export_glb(target('model.glb'), [low])
    activate(low)
    if 'usdz' in formats:
        bpy.ops.wm.usd_export(filepath=target('model.usdz'), selected_objects_only=True, export_animation=False)
    if 'obj' in formats:
        bpy.ops.wm.obj_export(filepath=target('model.obj'), export_selected_objects=True, path_mode='COPY')

    REPORT['lods'] = [dict(topology(low), file='model.glb')]
    for i, ratio in enumerate(JOB['lod_ratios'], 1):
        lod = duplicate(low, f'model_LOD{i}')
        activate(lod)
        mod = lod.modifiers.new('d', 'DECIMATE')
        mod.ratio = ratio
        bpy.ops.object.modifier_apply(modifier=mod.name)
        export_glb(target(f'model_LOD{i}.glb'), [lod])
        REPORT['lods'].append(dict(topology(lod), file=f'model_LOD{i}.glb'))
        bpy.data.objects.remove(lod)

    objs = [low]
    if JOB.get('rig'):
        rig = np.load(JOB['rig'])
        if 'vertex_labels' in rig:
            vl = rig['vertex_labels']
            nl = len(rig['label_names'])
            fl = np.array([np.bincount(vl[list(p.vertices)], minlength=nl).argmax() for p in low.data.polygons])
            parts = split_parts(low, fl, [str(n) for n in rig['label_names']])
            export_glb(target('model_parts.glb'), parts)
            REPORT['parts'] = {o.name: topology(o) for o in parts}
            for o in parts:
                bpy.data.objects.remove(o)
        arm, names = build_armature(rig)
        bind(low, arm, names, rig)
        objs = [low, arm]
        clips = add_clips(arm, names, rig)
        export_glb(target('model_rigged.glb'), objs, animations=bool(clips))
        if clips:
            bpy.ops.wm.save_as_mainfile(filepath=target('model_animated.blend'), check_existing=False)
    if 'fbx' in formats:
        activate(objs[0], *objs[1:])
        bpy.ops.export_scene.fbx(filepath=target('model.fbx'), use_selection=True, add_leaf_bones=False,
                                 path_mode='COPY', embed_textures=True, bake_anim=len(objs) > 1,
                                 bake_anim_use_nla_strips=True, bake_anim_use_all_actions=False)
    REPORT['files'] = files


{'retopo': stage_retopo, 'bake': stage_bake, 'export': stage_export}[JOB['stage']]()
json.dump(REPORT, open(JOB['report'], 'w', encoding='utf-8'))
