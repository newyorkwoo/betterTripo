# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

# For avoidance of doubts, Hunyuan 3D means the large language models and
# their software and algorithms, including trained model weights, parameters (including
# optimizer states), machine-learning model code, inference-enabling code, training-enabling code,
# fine-tuning enabling code and other elements of the foregoing made publicly available
# by Tencent in accordance with TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT.

import gc
import json
import os
import random
import shutil
import time
from glob import glob
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import trimesh
import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
import uuid

from hy3dgen.shapegen.utils import logger

MAX_SEED = int(1e7)

QUALITY_PRESETS = {
    'Draft (Fastest)': {
        'steps': 5,
        'steps_non_turbo': 12,
        'cfg_scale': 5.0,
        'octree_resolution': 192,
        'num_chunks': 200000,
        'poly_preset': 'Low-Poly (15K)',
        'target_faces': 15000,
        'face_mode': 'exact',
        'texture_size': 1024,
        'bake_render_size': '1024',
        'camera_preset': '4view_fast',
    },
    'Balanced': {
        'steps': 8,
        'steps_non_turbo': 25,
        'cfg_scale': 5.0,
        'octree_resolution': 256,
        'num_chunks': 200000,
        'poly_preset': 'Game-Ready (40K)',
        'target_faces': 40000,
        'face_mode': 'exact',
        'texture_size': 2048,
        'bake_render_size': 'auto',
        'camera_preset': '4view_fast',
    },
    'Quality': {
        'steps': 12,
        'steps_non_turbo': 35,
        'cfg_scale': 5.5,
        'octree_resolution': 384,
        'num_chunks': 200000,
        'poly_preset': 'Medium (100K)',
        'target_faces': 100000,
        'face_mode': 'native',
        'texture_size': 4096,
        'bake_render_size': 'auto',
        'camera_preset': '6view_full',
    },
    'Ultra (High-Poly)': {
        'steps': 20,
        'steps_non_turbo': 50,
        'cfg_scale': 5.5,
        'octree_resolution': 512,
        'num_chunks': 200000,
        'poly_preset': 'Ultra (1M)',
        'target_faces': 1000000,
        'face_mode': 'native',
        'texture_size': 8192,
        'bake_render_size': 'auto',
        'camera_preset': '6view_full',
    },
}

POLY_PRESETS = {
    'Auto (Octree)': 0,
    'Ultra-Low (5K)': 5000,
    'Low-Poly (15K)': 15000,
    'Game-Ready (40K)': 40000,
    'Medium (100K)': 100000,
    'High (300K)': 300000,
    'Ultra (1M)': 1000000,
    'Max (2M)': 2000000,
    'Custom': None,
}

BAKE_RES_CHOICES = [
    ('Auto (Recommended)', 'auto'),
    ('512 (Fastest)', '512'),
    ('1024 (Fast)', '1024'),
    ('2048 (High)', '2048'),
    ('4096 (Ultra)', '4096'),
]

CAMERA_PRESET_CHOICES = [
    ('4 Views - Fast (~30% faster)', '4view_fast'),
    ('6 Views - Full Coverage', '6view_full'),
    ('6 Views - Front Heavy', '6view_front_heavy'),
]

TEXTURE_SIZE_CHOICES = [512, 1024, 2048, 4096, 8192]

# Keeps the latest latent/image/mesh in memory so users can tweak face count
# or texture settings without re-running the slow DiT diffusion step.
_LAST_SESSION_CACHE = {
    'latents': None,
    'image': None,
    'mesh': None,
    'save_folder': None,
    'stats': None,
    'seed': None,
    'asset_path': None,  # latest textured GLB (None when the shape changed since)
}


def _empty_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


class _OnDemand:
    """A model that is loaded at its first use and can be let go while another one needs the memory."""

    def __init__(self, load):
        self._load, self._model = load, None

    def load(self):
        if self._model is None:
            self._model = self._load()
        return self._model

    def release(self):
        self._model = None
        gc.collect()
        _empty_cache()

    def __getattr__(self, name):
        return getattr(self.load(), name)

    def __call__(self, *a, **k):
        return self.load()(*a, **k)


ENGINE_CHOICES = [('TRELLIS.2（細節較好，約 5–8 分鐘）', 'trellis2'), ('Hunyuan3D（原本的模型）', 'hunyuan')]


def _make_room():
    """Unload the app's own models before another program needs the memory; they come back at their next use."""
    i23d_worker.release()
    if HAS_TEXTUREGEN:
        texgen_worker.release()


def _only(worker):
    """Where graphics and system memory are one (Mac), keep a single big model loaded; reloading takes seconds."""
    if torch.backends.mps.is_available():
        for other in [i23d_worker] + ([texgen_worker] if HAS_TEXTUREGEN else []):
            if other is not worker:
                other.release()


def _shape_with_trellis2(images, seed, target_faces, time_meta, stats, progress=None):
    """Closed mesh from the TRELLIS.2 engine; the project's own models make room for it."""
    images = {k: v if v.mode == 'RGBA' and v.getchannel('A').getextrema()[0] <= 250 else rmbg_worker(v.convert('RGB'))
              for k, v in images.items()}
    _make_room()
    start = time.time()
    faces = int(np.clip(int(target_faces or 0) or 100000, 5000, 100000))
    try:
        mesh, info = trellis2.generate(images, seed=seed, faces=faces,
                                       progress=(lambda f, m: progress(f, desc=m)) if progress else None)
    except (RuntimeError, ValueError) as e:
        logger.error(e)
        raise gr.Error(str(e)[:400])
    time_meta['shape generation'] = time.time() - start
    stats['model']['shapegen'] = 'microsoft/TRELLIS.2-4B'
    stats['trellis2'] = info
    return mesh, images


def _parse_bake_render_size(value):
    if value is None or value == 'auto' or str(value).lower() == 'auto':
        return 0
    return int(value)


def _apply_postprocess(mesh, remove_floaters=False, remove_degenerate=False, time_meta=None):
    if not remove_floaters and not remove_degenerate:
        return mesh
    tmp_time = time.time()
    if remove_floaters:
        mesh = floater_remove_worker(mesh)
    if remove_degenerate:
        mesh = degenerate_face_remove_worker(mesh)
    elapsed = time.time() - tmp_time
    if time_meta is not None:
        time_meta['postprocessing'] = elapsed
    logger.info(f"---Postprocessing takes {elapsed:.2f} seconds ---")
    return mesh


def _decode_from_latents(latents, target_faces, face_mode, octree_resolution, num_chunks, time_meta, stats):
    target_faces = int(target_faces or 0)
    tmp_start = time.time()
    if target_faces > 0:
        mesh, highpoly_info = high_poly_worker(
            latents,
            target_faces=target_faces,
            face_mode=face_mode,
            num_chunks=max(int(num_chunks), 100000),
        )
        time_meta['high-poly decoding'] = time.time() - tmp_start
        stats['high_poly'] = highpoly_info
        stats['params']['octree_resolution'] = highpoly_info['octree_resolution']
    else:
        vae = i23d_worker.vae
        decoded = vae(1. / vae.scale_factor * latents)
        outputs = vae.latents2mesh(
            decoded,
            bounds=1.01,
            mc_level=0.0,
            num_chunks=int(num_chunks),
            octree_resolution=int(octree_resolution),
            enable_pbar=True,
        )
        mesh = export_to_trimesh(outputs)[0]
        time_meta['mesh decoding'] = time.time() - tmp_start
        stats['params']['octree_resolution'] = int(octree_resolution)
        stats.pop('high_poly', None)
    return mesh


def _texture_and_finish(
    mesh,
    image,
    save_folder,
    stats,
    start_time_0,
    zero_decimation=True,
    decimate_before_tex_faces=40000,
    texture_size=2048,
    bake_render_size='auto',
    camera_preset='4view_fast',
    uv_padding=0,
    bake_exp=4.0,
    metallic_factor=0.0,
    roughness_factor=0.5,
    exact_front_projection=True,
    front_projection_strength=1.0,
    rig_type='none',
):
    if zero_decimation:
        logger.info(f"---Zero decimation: texturing all {mesh.faces.shape[0]:,} faces ---")
    else:
        tmp_time = time.time()
        cap = int(decimate_before_tex_faces or 40000)
        if mesh.faces.shape[0] > cap:
            mesh = face_reduce_worker(mesh, max_facenum=cap)
        logger.info(f"---Face Reduction (<= {cap:,}) takes {time.time() - tmp_time:.2f} s ---")
        stats['time']['face reduction'] = time.time() - tmp_time

    tmp_time = time.time()
    parsed_bake = _parse_bake_render_size(bake_render_size)
    _only(texgen_worker)
    texgen_worker.set_texture_options(
        texture_size=int(texture_size),
        bake_render_size=parsed_bake,
        uv_padding=int(uv_padding or 0),
        bake_exp=float(bake_exp),
        metallic_factor=float(metallic_factor),
        roughness_factor=float(roughness_factor),
        camera_preset=camera_preset,
        exact_front_projection=bool(exact_front_projection),
        front_projection_strength=float(front_projection_strength),
    )
    stats['params']['texture_size'] = int(texture_size)
    stats['params']['bake_render_size'] = texgen_worker.get_bake_render_size()
    stats['params']['camera_preset'] = camera_preset
    stats['params']['uv_padding'] = int(uv_padding or 0)
    stats['params']['bake_exp'] = float(bake_exp)
    stats['params']['metallic_factor'] = float(metallic_factor)
    stats['params']['roughness_factor'] = float(roughness_factor)
    stats['params']['exact_front_projection'] = bool(exact_front_projection)
    stats['params']['front_projection_strength'] = float(front_projection_strength)

    views = _LAST_SESSION_CACHE.get('views') or {}
    stats['params']['projected_views'] = ['front', *views] if exact_front_projection else []
    textured_mesh = texgen_worker(mesh, image, views=views)
    _empty_cache()
    logger.info("---Texture Generation takes %.2f seconds ---" % (time.time() - tmp_time))
    stats['time']['texture generation'] = time.time() - tmp_time

    stats['number_of_faces'] = textured_mesh.faces.shape[0]
    stats['number_of_vertices'] = textured_mesh.vertices.shape[0]
    rig_path = rig_mesh(textured_mesh, rig_type, save_folder, stats)
    stats['time']['total'] = time.time() - start_time_0

    textured_mesh.metadata['extras'] = stats
    path_textured = export_mesh(textured_mesh, save_folder, textured=True)
    _LAST_SESSION_CACHE['asset_path'] = path_textured
    # Synthesize & embed commercial-grade 3-map glTF PBR (Normal + packed MetallicRoughness)
    try:
        mat = getattr(getattr(textured_mesh, 'visual', None), 'material', None)
        base_img = getattr(mat, 'baseColorTexture', None) or getattr(mat, 'image', None)
        if base_img is not None:
            norm_img, mr_img = generate_pbr_maps(
                base_img,
                normal_strength=2.0,
                base_roughness=float(roughness_factor),
                base_metallic=float(metallic_factor),
            )
            attach_pbr_maps_to_glb(path_textured, norm_img, mr_img)
            if rig_path is not None and os.path.exists(rig_path):
                attach_pbr_maps_to_glb(rig_path, norm_img, mr_img)
            stats['params']['pbr_maps'] = ['baseColor', 'metallicRoughness', 'normal']
    except Exception as e:
        logger.warning(f'Auto-PBR map embed skipped: {e}')
    if rig_path is not None and os.path.exists(os.path.join(save_folder, 'rig_view.html')):
        rel_html = os.path.relpath(os.path.join(save_folder, 'rig_view.html'), SAVE_DIR)
        model_viewer_html_textured = f'<div style="height: {HTML_HEIGHT}px; width: 100%;"><iframe src="/static/{rel_html}" height="{HTML_HEIGHT}" width="100%" frameborder="0"></iframe></div>'
    else:
        model_viewer_html_textured = build_model_viewer_html(
            save_folder, height=HTML_HEIGHT, width=HTML_WIDTH, textured=True
        )
    return path_textured, model_viewer_html_textured, rig_path


def get_example_img_list():
    print('Loading example img list ...')
    return sorted(glob('./assets/example_images/**/*.png', recursive=True))


def get_example_txt_list():
    print('Loading example txt list ...')
    txt_list = list()
    for line in open('./assets/example_prompts.txt', encoding='utf-8'):
        txt_list.append(line.strip())
    return txt_list


def get_example_mv_list():
    print('Loading example mv list ...')
    mv_list = list()
    root = './assets/example_mv_images'
    for mv_dir in os.listdir(root):
        view_list = []
        for view in ['front', 'back', 'left', 'right']:
            path = os.path.join(root, mv_dir, f'{view}.png')
            if os.path.exists(path):
                view_list.append(path)
            else:
                view_list.append(None)
        mv_list.append(view_list)
    return mv_list


def gen_save_folder(max_size=200):
    os.makedirs(SAVE_DIR, exist_ok=True)

    # 获取所有文件夹路径
    dirs = [f for f in Path(SAVE_DIR).iterdir() if f.is_dir()]

    # 如果文件夹数量超过 max_size，删除创建时间最久的文件夹
    if len(dirs) >= max_size:
        # 按创建时间排序，最久的排在前面
        oldest_dir = min(dirs, key=lambda x: x.stat().st_ctime)
        shutil.rmtree(oldest_dir)
        print(f"Removed the oldest folder: {oldest_dir}")

    # 生成一个新的 uuid 文件夹名称
    new_folder = os.path.join(SAVE_DIR, str(uuid.uuid4()))
    os.makedirs(new_folder, exist_ok=True)
    print(f"Created new folder: {new_folder}")

    return new_folder


def export_mesh(mesh, save_folder, textured=False, type='glb'):
    if textured:
        path = os.path.join(save_folder, f'textured_mesh.{type}')
    else:
        path = os.path.join(save_folder, f'white_mesh.{type}')
    if type not in ['glb', 'obj']:
        mesh.export(path)
    else:
        mesh.export(path, include_normals=textured)
    return path


def randomize_seed_fn(seed: int, randomize_seed: bool) -> int:
    if randomize_seed:
        seed = random.randint(0, MAX_SEED)
    return seed


def build_model_viewer_html(save_folder, height=660, width=790, textured=False):
    # Remove first folder from path to make relative path
    if textured:
        related_path = f"./textured_mesh.glb"
        template_name = './assets/modelviewer-textured-template.html'
        output_html_path = os.path.join(save_folder, f'textured_mesh.html')
    else:
        related_path = f"./white_mesh.glb"
        template_name = './assets/modelviewer-template.html'
        output_html_path = os.path.join(save_folder, f'white_mesh.html')
    offset = 50 if textured else 10
    with open(os.path.join(CURRENT_DIR, template_name), 'r', encoding='utf-8') as f:
        template_html = f.read()

    with open(output_html_path, 'w', encoding='utf-8') as f:
        template_html = template_html.replace('#height#', f'{height - offset}')
        template_html = template_html.replace('#width#', f'{width}')
        template_html = template_html.replace('#src#', f'{related_path}/')
        f.write(template_html)

    rel_path = os.path.relpath(output_html_path, SAVE_DIR)
    iframe_tag = f'<iframe src="/static/{rel_path}" height="{height}" width="100%" frameborder="0"></iframe>'
    print(
        f'Find html file {output_html_path}, {os.path.exists(output_html_path)}, relative HTML path is /static/{rel_path}')

    return f"""
        <div style='height: {height}; width: 100%;'>
        {iframe_tag}
        </div>
    """


def write_rig_viewer(save_folder):
    """Write rig_view.html (three.js: skeleton overlay + joint bend sliders) next to rigged_mesh.glb."""
    with open(os.path.join(CURRENT_DIR, 'assets', 'rig-viewer-template.html'), 'r', encoding='utf-8') as f:
        html = f.read().replace('#src#', './rigged_mesh.glb').replace('#report#', './rig_report.json')
    path = os.path.join(save_folder, 'rig_view.html')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(html)
    logger.info(f"Rig viewer: /static/{os.path.relpath(path, SAVE_DIR)}")
    return path


def rig_mesh(mesh, rig_type, save_folder, stats, skeleton_preset='mixamo', symmetrize=True):
    """Optionally bind a skeleton (GPU skin weights + symmetrization + preset naming + validation)."""
    if not rig_type or rig_type == 'none':
        return None
    tmp_time = time.time()
    result = rig_worker(mesh, rig_type=rig_type, skeleton_preset=skeleton_preset, symmetrize=bool(symmetrize))
    path = os.path.join(save_folder, 'rigged_mesh.glb')
    result.export(path)
    report = result.report
    with open(os.path.join(save_folder, 'rig_report.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, default=lambda o: o.item() if hasattr(o, 'item') and getattr(o, 'numel', lambda: 1)() == 1 else (o.tolist() if hasattr(o, 'tolist') else str(o)))
    write_rig_viewer(save_folder)
    stats['rig'] = {
        'rig_type': rig_type,
        'skeleton_preset': skeleton_preset,
        'symmetrize': bool(symmetrize),
        'validation_pass': bool(report['pass']),
        'device': report['device'],
        'num_joints': report['num_joints'],
        'checks': {k: bool(v['pass']) for k, v in report['checks'].items()},
        'joints_outside_mesh': report['checks']['joints_inside_mesh']['outside'],
        'joints_moved_inside': report['joints_moved_inside'],
        'warnings': report['warnings'],
        'timings': report['timings'],
    }
    stats['time']['rigging'] = time.time() - tmp_time
    logger.info(f"---Rigging ({rig_type}/{skeleton_preset}) takes {time.time() - tmp_time:.1f} s, "
                f"{report['num_joints']} joints, validation {'PASSED' if report['pass'] else 'FAILED'} ---")
    return path


def rig_existing_model(upload_path=None, rig_type='humanoid', skeleton_preset='mixamo', symmetrize=True):
    """Tripo-style standalone Rig action: rig an uploaded 3D model or the latest generated mesh."""
    if not rig_type or rig_type == 'none':
        raise gr.Error("Please select a Rig Type ('humanoid' or 'chain').")
    if upload_path is not None:
        src_path = upload_path if isinstance(upload_path, str) else getattr(upload_path, 'name', None)
        if not src_path or not os.path.exists(src_path):
            raise gr.Error("Uploaded 3D file could not be read.")
        mesh = trimesh.load(src_path, force='mesh')
    elif _LAST_SESSION_CACHE['mesh'] is not None:
        mesh = _LAST_SESSION_CACHE['mesh'].copy()
    else:
        raise gr.Error("Please upload a 3D model (.glb/.obj/.ply) or generate a mesh first.")

    start_time_0 = time.time()
    save_folder = gen_save_folder()
    stats = {'params': {'rig_type': rig_type, 'skeleton_preset': skeleton_preset, 'symmetrize': bool(symmetrize)}, 'time': {}}
    rig_path = rig_mesh(mesh, rig_type, save_folder, stats, skeleton_preset=skeleton_preset, symmetrize=symmetrize)
    stats['number_of_faces'] = int(len(mesh.faces))
    stats['number_of_vertices'] = int(len(mesh.vertices))
    stats['time']['total'] = time.time() - start_time_0

    rel_html = os.path.relpath(os.path.join(save_folder, 'rig_view.html'), SAVE_DIR)
    viewer_html = f'<div style="height: {HTML_HEIGHT}px; width: 100%;"><iframe src="/static/{rel_html}" height="{HTML_HEIGHT}" width="100%" frameborder="0"></iframe></div>'
    if args.low_vram_mode:
        _empty_cache()
    return gr.update(value=rig_path), viewer_html, stats


def _resolve_studio_mesh(upload_path=None):
    if upload_path is not None:
        src_path = upload_path if isinstance(upload_path, str) else getattr(upload_path, 'name', None)
        if not src_path or not os.path.exists(src_path):
            raise gr.Error("Uploaded 3D file could not be read.")
        return load_trimesh(src_path)
    if _LAST_SESSION_CACHE['mesh'] is not None:
        return _LAST_SESSION_CACHE['mesh'].copy()
    raise gr.Error("Please upload a 3D model (.glb/.obj/.ply) or generate a mesh first.")


def studio_retopology(upload_path=None, target_faces=20000, remove_floaters=True):
    mesh = _resolve_studio_mesh(upload_path)
    t0 = time.time()
    out_mesh, retopo_stats = run_retopology(mesh, target_faces=int(target_faces), remove_floaters=bool(remove_floaters))
    save_folder = gen_save_folder()
    out_path = export_mesh(out_mesh, save_folder, textured=False, type='glb')
    viewer_html = build_model_viewer_html(save_folder, height=HTML_HEIGHT, width=HTML_WIDTH, textured=False)
    retopo_stats['time_sec'] = round(time.time() - t0, 2)
    _LAST_SESSION_CACHE['mesh'] = out_mesh
    _LAST_SESSION_CACHE['asset_path'] = None
    return gr.update(value=out_path), viewer_html, retopo_stats


def studio_adaptive_retopology(upload_path=None, body_target_faces=25000, head_max_faces=25000):
    mesh = _resolve_studio_mesh(upload_path)
    t0 = time.time()
    out_mesh, retopo_stats = adaptive_head_retopology(
        mesh, body_target_faces=int(body_target_faces), head_max_faces=int(head_max_faces)
    )
    save_folder = gen_save_folder()
    out_path = export_mesh(out_mesh, save_folder, textured=False, type='glb')
    viewer_html = build_model_viewer_html(save_folder, height=HTML_HEIGHT, width=HTML_WIDTH, textured=False)
    retopo_stats['time_sec'] = round(time.time() - t0, 2)
    _LAST_SESSION_CACHE['mesh'] = out_mesh
    _LAST_SESSION_CACHE['asset_path'] = None
    return gr.update(value=out_path), viewer_html, retopo_stats


def studio_segment_parts(upload_path=None):
    mesh = _resolve_studio_mesh(upload_path)
    t0 = time.time()
    seg_mesh, seg_stats = segment_mesh_parts(mesh)
    save_folder = gen_save_folder()
    out_path = export_mesh(seg_mesh, save_folder, textured=True, type='glb')
    viewer_html = build_model_viewer_html(save_folder, height=HTML_HEIGHT, width=HTML_WIDTH, textured=True)
    seg_stats['time_sec'] = round(time.time() - t0, 2)
    return gr.update(value=out_path), viewer_html, seg_stats


def studio_print_check(upload_path=None, scale_mm=100.0):
    mesh = _resolve_studio_mesh(upload_path)
    return check_printability(mesh, scale_mm=float(scale_mm))


def studio_smart_uv(upload_path=None, texture_size=2048, padding=4):
    mesh = _resolve_studio_mesh(upload_path)
    t0 = time.time()
    wrapped, uv_img, info = run_smart_uv(mesh, texture_size=int(texture_size), padding=int(padding))
    save_folder = gen_save_folder()
    out_path = export_mesh(wrapped, save_folder, textured=False, type='glb')
    uv_preview_path = os.path.join(save_folder, 'uv_layout.png')
    uv_img.save(uv_preview_path)
    info['time_sec'] = round(time.time() - t0, 2)
    return gr.update(value=out_path), uv_img, info


def studio_production(upload_path=None, target_quads=10000, texture_size=2048, rig_type='humanoid',
                      skeleton_preset='mixamo', formats=None, print_height_mm=150.0, clean_texture=False, progress=gr.Progress()):
    """Quads, baked PBR, LODs, parts, rig with clips and engine/print formats in one pack."""
    source = upload_path or _LAST_SESSION_CACHE['asset_path'] or _resolve_studio_mesh(None)
    save_folder = gen_save_folder()
    _make_room()  # baking takes several gigabytes in Blender
    try:
        report = build_production_asset(
            source, save_folder, target_quads=int(target_quads), texture_size=int(texture_size), rig_type=rig_type,
            skeleton_preset=skeleton_preset, formats=sorted(set(formats or []) | {'glb'}),
            print_height_mm=float(print_height_mm), clean_texture=bool(clean_texture), progress=lambda f, m: progress(f, desc=m))
    except RuntimeError as e:
        logger.error(e)
        raise gr.Error(str(e)[:400])
    page = report['files']['asset_view.html']
    viewer = (f'<iframe src="/static/{os.path.relpath(page, SAVE_DIR)}" height="{HTML_HEIGHT}" width="100%" '
              'frameborder="0"></iframe>')
    files = [report.pop('zip')] + list(report.pop('files').values())
    return files, viewer, report


def _gen_shape(
    caption=None,
    image=None,
    mv_image_front=None,
    mv_image_back=None,
    mv_image_left=None,
    mv_image_right=None,
    steps=50,
    guidance_scale=7.5,
    seed=1234,
    octree_resolution=256,
    check_box_rembg=False,
    num_chunks=200000,
    randomize_seed: bool = False,
    target_faces=0,
    face_mode='native',
    remove_floaters=False,
    remove_degenerate=False,
    engine=None,
    progress=None,
):
    engine = engine or DEFAULT_ENGINE
    if not MV_MODE and image is None and caption is None:
        raise gr.Error("Please provide either a caption or an image.")
    if MV_MODE:
        mv_dict = {}
        if mv_image_front:
            mv_dict['front'] = mv_image_front
        if mv_image_back:
            mv_dict['back'] = mv_image_back
        if mv_image_left:
            mv_dict['left'] = mv_image_left
        if mv_image_right:
            mv_dict['right'] = mv_image_right
        if mv_dict:
            image = mv_dict
        elif image is not None:
            # Allow dragging a single image into Image Prompt even in MV_MODE
            image = {'front': image}
        else:
            raise gr.Error("Please drag/upload an image in Image Prompt or provide at least one MultiView image.")

    seed = int(randomize_seed_fn(seed, randomize_seed))

    octree_resolution = int(octree_resolution)
    if caption: print('prompt is', caption)
    save_folder = gen_save_folder()
    stats = {
        'model': {
            'shapegen': f'{args.model_path}/{args.subfolder}',
            'texgen': f'{args.texgen_model_path}',
        },
        'params': {
            'caption': caption,
            'steps': steps,
            'guidance_scale': guidance_scale,
            'seed': seed,
            'octree_resolution': octree_resolution,
            'check_box_rembg': check_box_rembg,
            'num_chunks': num_chunks,
            'target_faces': int(target_faces or 0),
            'face_mode': face_mode,
        }
    }
    time_meta = {}

    if image is None:
        start_time = time.time()
        try:
            image = t2i_worker(caption)
        except Exception as e:
            raise gr.Error(f"Text to 3D is disable. Please enable it by `python gradio_app.py --enable_t23d`.")
        time_meta['text2image'] = time.time() - start_time

    if MV_MODE:
        start_time = time.time()
        for k, v in image.items():
            if check_box_rembg or v.mode == "RGB":
                img = rmbg_worker(v.convert('RGB'))
                image[k] = img
        time_meta['remove background'] = time.time() - start_time
    else:
        if check_box_rembg or image.mode == "RGB":
            start_time = time.time()
            image = rmbg_worker(image.convert('RGB'))
            time_meta['remove background'] = time.time() - start_time

    if engine == 'trellis2':
        mesh, views = _shape_with_trellis2(image if MV_MODE else {'front': image}, seed, target_faces, time_meta, stats,
                                           progress)
        image, latents = views if MV_MODE else views['front'], None
        return _remember_shape(mesh, image, latents, save_folder, stats, time_meta, seed)

    _only(i23d_worker)
    # Always sample latents so we can cache them for instant face-count re-decoding
    start_time = time.time()
    generator = torch.Generator()
    generator = generator.manual_seed(int(seed))
    latents = i23d_worker(
        image=image,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        generator=generator,
        octree_resolution=octree_resolution,
        num_chunks=num_chunks,
        output_type='latent'
    )
    time_meta['shape generation'] = time.time() - start_time

    mesh = _decode_from_latents(
        latents=latents,
        target_faces=target_faces,
        face_mode=face_mode,
        octree_resolution=octree_resolution,
        num_chunks=num_chunks,
        time_meta=time_meta,
        stats=stats,
    )
    mesh = _apply_postprocess(
        mesh,
        remove_floaters=remove_floaters,
        remove_degenerate=remove_degenerate,
        time_meta=time_meta,
    )
    logger.info("---Shape generation takes %.2f seconds ---" % (time.time() - start_time))
    return _remember_shape(mesh, image, latents, save_folder, stats, time_meta, seed)


def _remember_shape(mesh, image, latents, save_folder, stats, time_meta, seed):
    stats['number_of_faces'] = mesh.faces.shape[0]
    stats['number_of_vertices'] = mesh.vertices.shape[0]
    stats['time'] = time_meta
    main_image = image if not MV_MODE else image['front']

    # Cache for two-stage studio workflow (re-decode / re-texture without diffusion)
    _LAST_SESSION_CACHE['latents'] = latents.detach().cpu() if torch.is_tensor(latents) else latents
    _LAST_SESSION_CACHE['image'] = main_image
    _LAST_SESSION_CACHE['views'] = {k: v for k, v in image.items() if k != 'front'} if MV_MODE else {}
    _LAST_SESSION_CACHE['mesh'] = mesh
    _LAST_SESSION_CACHE['asset_path'] = None
    _LAST_SESSION_CACHE['save_folder'] = save_folder
    _LAST_SESSION_CACHE['stats'] = stats
    _LAST_SESSION_CACHE['seed'] = seed

    return mesh, main_image, save_folder, stats, seed


def generation_all(
    caption=None,
    image=None,
    mv_image_front=None,
    mv_image_back=None,
    mv_image_left=None,
    mv_image_right=None,
    steps=50,
    guidance_scale=7.5,
    seed=1234,
    octree_resolution=256,
    check_box_rembg=False,
    num_chunks=200000,
    randomize_seed: bool = False,
    target_faces=0,
    face_mode='native',
    zero_decimation=True,
    texture_size=2048,
    rig_type='none',
    bake_render_size='auto',
    camera_preset='4view_fast',
    uv_padding=0,
    bake_exp=4.0,
    metallic_factor=0.0,
    roughness_factor=0.5,
    decimate_before_tex_faces=40000,
    remove_floaters=False,
    remove_degenerate=False,
    exact_front_projection=True,
    front_projection_strength=1.0,
    engine=None,
    progress=gr.Progress(),
):
    start_time_0 = time.time()
    mesh, image, save_folder, stats, seed = _gen_shape(
        caption,
        image,
        mv_image_front=mv_image_front,
        mv_image_back=mv_image_back,
        mv_image_left=mv_image_left,
        mv_image_right=mv_image_right,
        steps=steps,
        guidance_scale=guidance_scale,
        seed=seed,
        octree_resolution=octree_resolution,
        check_box_rembg=check_box_rembg,
        num_chunks=num_chunks,
        randomize_seed=randomize_seed,
        target_faces=target_faces,
        face_mode=face_mode,
        remove_floaters=remove_floaters,
        remove_degenerate=remove_degenerate,
        engine=engine,
        progress=progress,
    )
    path = export_mesh(mesh, save_folder, textured=False)

    path_textured, model_viewer_html_textured, rig_path = _texture_and_finish(
        mesh=mesh,
        image=image,
        save_folder=save_folder,
        stats=stats,
        start_time_0=start_time_0,
        zero_decimation=zero_decimation,
        decimate_before_tex_faces=decimate_before_tex_faces,
        texture_size=texture_size,
        bake_render_size=bake_render_size,
        camera_preset=camera_preset,
        uv_padding=uv_padding,
        bake_exp=bake_exp,
        metallic_factor=metallic_factor,
        roughness_factor=roughness_factor,
        exact_front_projection=exact_front_projection,
        front_projection_strength=front_projection_strength,
        rig_type=rig_type,
    )
    if args.low_vram_mode:
        _empty_cache()
    return (
        gr.update(value=path),
        gr.update(value=path_textured),
        model_viewer_html_textured,
        stats,
        seed,
        gr.update(value=rig_path),
    )


def shape_generation(
    caption=None,
    image=None,
    mv_image_front=None,
    mv_image_back=None,
    mv_image_left=None,
    mv_image_right=None,
    steps=50,
    guidance_scale=7.5,
    seed=1234,
    octree_resolution=256,
    check_box_rembg=False,
    num_chunks=200000,
    randomize_seed: bool = False,
    target_faces=0,
    face_mode='native',
    zero_decimation=True,
    texture_size=2048,
    rig_type='none',
    remove_floaters=False,
    remove_degenerate=False,
    engine=None,
    progress=gr.Progress(),
):
    start_time_0 = time.time()
    mesh, image, save_folder, stats, seed = _gen_shape(
        caption,
        image,
        mv_image_front=mv_image_front,
        mv_image_back=mv_image_back,
        mv_image_left=mv_image_left,
        mv_image_right=mv_image_right,
        steps=steps,
        guidance_scale=guidance_scale,
        seed=seed,
        octree_resolution=octree_resolution,
        check_box_rembg=check_box_rembg,
        num_chunks=num_chunks,
        randomize_seed=randomize_seed,
        target_faces=target_faces,
        face_mode=face_mode,
        remove_floaters=remove_floaters,
        remove_degenerate=remove_degenerate,
        engine=engine,
        progress=progress,
    )
    rig_path = rig_mesh(mesh, rig_type, save_folder, stats)
    stats['time']['total'] = time.time() - start_time_0
    mesh.metadata['extras'] = stats

    path = export_mesh(mesh, save_folder, textured=False)
    if rig_path is not None and os.path.exists(os.path.join(save_folder, 'rig_view.html')):
        rel_html = os.path.relpath(os.path.join(save_folder, 'rig_view.html'), SAVE_DIR)
        model_viewer_html = f'<div style="height: {HTML_HEIGHT}px; width: 100%;"><iframe src="/static/{rel_html}" height="{HTML_HEIGHT}" width="100%" frameborder="0"></iframe></div>'
    else:
        model_viewer_html = build_model_viewer_html(save_folder, height=HTML_HEIGHT, width=HTML_WIDTH)
    if args.low_vram_mode:
        _empty_cache()
    return (
        gr.update(value=path),
        model_viewer_html,
        stats,
        seed,
        gr.update(value=rig_path),
    )


def redecode_last_shape(
    octree_resolution=256,
    num_chunks=200000,
    target_faces=0,
    face_mode='native',
    remove_floaters=False,
    remove_degenerate=False,
    rig_type='none',
):
    """Re-decode cached latents at a new face count / octree resolution (skips slow DiT diffusion)."""
    if _LAST_SESSION_CACHE['latents'] is None and _LAST_SESSION_CACHE['mesh'] is not None:
        raise gr.Error('TRELLIS.2 的模型不能重新解碼面數，請改用「重新拓撲」工具調整面數。')
    if _LAST_SESSION_CACHE['latents'] is None:
        raise gr.Error("No cached shape yet. Click 'Gen Shape' or 'Gen Textured Shape' first.")
    start_time_0 = time.time()
    device = i23d_worker.device
    latents = _LAST_SESSION_CACHE['latents'].to(device)
    save_folder = gen_save_folder()
    prev_stats = json.loads(json.dumps(_LAST_SESSION_CACHE['stats']))
    time_meta = {'shape generation (cached)': 0.0}
    prev_stats['params']['target_faces'] = int(target_faces or 0)
    prev_stats['params']['face_mode'] = face_mode
    prev_stats['params']['num_chunks'] = int(num_chunks)

    mesh = _decode_from_latents(
        latents=latents,
        target_faces=target_faces,
        face_mode=face_mode,
        octree_resolution=octree_resolution,
        num_chunks=num_chunks,
        time_meta=time_meta,
        stats=prev_stats,
    )
    mesh = _apply_postprocess(
        mesh,
        remove_floaters=remove_floaters,
        remove_degenerate=remove_degenerate,
        time_meta=time_meta,
    )
    prev_stats['number_of_faces'] = mesh.faces.shape[0]
    prev_stats['number_of_vertices'] = mesh.vertices.shape[0]
    prev_stats['time'] = time_meta
    rig_path = rig_mesh(mesh, rig_type, save_folder, prev_stats)
    prev_stats['time']['total'] = time.time() - start_time_0
    mesh.metadata['extras'] = prev_stats

    _LAST_SESSION_CACHE['mesh'] = mesh
    _LAST_SESSION_CACHE['asset_path'] = None
    _LAST_SESSION_CACHE['save_folder'] = save_folder
    _LAST_SESSION_CACHE['stats'] = prev_stats

    path = export_mesh(mesh, save_folder, textured=False)
    if rig_path is not None and os.path.exists(os.path.join(save_folder, 'rig_view.html')):
        rel_html = os.path.relpath(os.path.join(save_folder, 'rig_view.html'), SAVE_DIR)
        model_viewer_html = f'<div style="height: {HTML_HEIGHT}px; width: 100%;"><iframe src="/static/{rel_html}" height="{HTML_HEIGHT}" width="100%" frameborder="0"></iframe></div>'
    else:
        model_viewer_html = build_model_viewer_html(save_folder, height=HTML_HEIGHT, width=HTML_WIDTH)
    if args.low_vram_mode:
        _empty_cache()
    return (
        gr.update(value=path),
        model_viewer_html,
        prev_stats,
        gr.update(value=rig_path),
    )


def retexture_last_shape(
    zero_decimation=True,
    texture_size=2048,
    rig_type='none',
    bake_render_size='auto',
    camera_preset='4view_fast',
    uv_padding=0,
    bake_exp=4.0,
    metallic_factor=0.0,
    roughness_factor=0.5,
    decimate_before_tex_faces=40000,
    exact_front_projection=True,
    front_projection_strength=1.0,
):
    """Apply new texture/PBR settings to the cached mesh without re-running DiT shape diffusion."""
    if not HAS_TEXTUREGEN:
        raise gr.Error("Texture generation is disabled or unavailable.")
    if _LAST_SESSION_CACHE['mesh'] is None or _LAST_SESSION_CACHE['image'] is None:
        raise gr.Error("No cached shape yet. Click 'Gen Shape' or 'Gen Textured Shape' first.")
    start_time_0 = time.time()
    mesh = _LAST_SESSION_CACHE['mesh'].copy()
    image = _LAST_SESSION_CACHE['image']
    save_folder = gen_save_folder()
    stats = json.loads(json.dumps(_LAST_SESSION_CACHE['stats']))
    stats['time'] = {'shape generation (cached)': 0.0}

    path = export_mesh(mesh, save_folder, textured=False)
    path_textured, model_viewer_html_textured, rig_path = _texture_and_finish(
        mesh=mesh,
        image=image,
        save_folder=save_folder,
        stats=stats,
        start_time_0=start_time_0,
        zero_decimation=zero_decimation,
        decimate_before_tex_faces=decimate_before_tex_faces,
        texture_size=texture_size,
        bake_render_size=bake_render_size,
        camera_preset=camera_preset,
        uv_padding=uv_padding,
        bake_exp=bake_exp,
        metallic_factor=metallic_factor,
        roughness_factor=roughness_factor,
        exact_front_projection=exact_front_projection,
        front_projection_strength=front_projection_strength,
        rig_type=rig_type,
    )
    if args.low_vram_mode:
        _empty_cache()
    return (
        gr.update(value=path),
        gr.update(value=path_textured),
        model_viewer_html_textured,
        stats,
        gr.update(value=rig_path),
    )


def build_app():
    title = 'Hunyuan3D-2: High Resolution Textured 3D Assets Generation'
    if MV_MODE:
        title = 'Hunyuan3D-2mv: Image to 3D Generation with 1-4 Views'
    if 'mini' in args.subfolder:
        title = 'Hunyuan3D-2mini: Strong 0.6B Image to Shape Generator'
    if TURBO_MODE:
        title = title.replace(':', '-Turbo: Fast ')

    title_html = f"""
    <div style="font-size: 2em; font-weight: bold; text-align: center; margin-bottom: 5px">

    {title}
    </div>
    <div align="center">
    Tencent Hunyuan3D Team
    </div>
    <div align="center">
      <a href="https://github.com/tencent/Hunyuan3D-2">Github</a> &ensp; 
      <a href="http://3d-models.hunyuan.tencent.com">Homepage</a> &ensp;
      <a href="https://3d.hunyuan.tencent.com">Hunyuan3D Studio</a> &ensp;
      <a href="#">Technical Report</a> &ensp;
      <a href="https://huggingface.co/Tencent/Hunyuan3D-2"> Pretrained Models</a> &ensp;
    </div>
    """
    custom_css = """
    .app.svelte-wpkpf6.svelte-wpkpf6:not(.fill_width) {
        max-width: 1480px;
    }
    .mv-image button .wrap {
        font-size: 10px;
    }

    .mv-image .icon-wrap {
        width: 20px;
    }

    /* Keep uploaded images fully visible without cropping/squashing */
    .image-container img,
    [data-testid="image"] img {
        object-fit: contain !important;
        width: 100% !important;
        height: 100% !important;
        max-height: 460px;
        background: transparent;
    }

    """

    with gr.Blocks(theme=gr.themes.Base(), title='Hunyuan-3D-2.0', analytics_enabled=False, css=custom_css) as demo:
        gr.HTML(title_html)

        with gr.Row():
            with gr.Column(scale=3):
                with gr.Tabs(selected='tab_img_prompt') as tabs_prompt:
                    with gr.Tab('圖片生成 3D', id='tab_img_prompt', visible=True) as tab_ip:
                        image = gr.Image(
                            label='拖曳圖片至此 / 點擊上傳 / 貼上 (Cmd+V)',
                            type='pil',
                            image_mode='RGBA',
                            sources=['upload', 'clipboard'],
                            height=420,
                        )

                    with gr.Tab('文字生成 3D', id='tab_txt_prompt', visible=HAS_T2I and not MV_MODE) as tab_tp:
                        caption = gr.Textbox(label='文字描述',
                                             placeholder='將使用 HunyuanDiT 先生成圖片再轉 3D。',
                                             info='範例：一隻可愛的橘貓 3D 模型，白色背景')
                    with gr.Tab('多視角生成 3D', id='tab_mv_prompt', visible=MV_MODE) as tab_mv:
                        with gr.Row():
                            mv_image_front = gr.Image(label='正面 (Front)', type='pil', image_mode='RGBA',
                                                      sources=['upload', 'clipboard'], height=140,
                                                      min_width=100, elem_classes='mv-image')
                            mv_image_back = gr.Image(label='背面 (Back)', type='pil', image_mode='RGBA',
                                                     sources=['upload', 'clipboard'], height=140,
                                                     min_width=100, elem_classes='mv-image')
                        with gr.Row():
                            mv_image_left = gr.Image(label='左側 (Left)', type='pil', image_mode='RGBA',
                                                     sources=['upload', 'clipboard'], height=140,
                                                     min_width=100, elem_classes='mv-image')
                            mv_image_right = gr.Image(label='右側 (Right)', type='pil', image_mode='RGBA',
                                                      sources=['upload', 'clipboard'], height=140,
                                                      min_width=100, elem_classes='mv-image')

                engine = gr.Radio(
                    label='形狀模型',
                    choices=ENGINE_CHOICES if HAS_TRELLIS2 else ENGINE_CHOICES[1:],
                    value=DEFAULT_ENGINE,
                    info='TRELLIS.2 固定輸出最多 10 萬面的封閉模型；推論步數、八叉樹等設定只影響 Hunyuan3D'
                    if HAS_TRELLIS2 else '想用細節更好的 TRELLIS.2：執行 bash hy3dgen/trellis2/setup.sh 後重新啟動',
                )
                with gr.Row():
                    btn = gr.Button(value='生成白模', variant='primary', min_width=100)
                    btn_all = gr.Button(value='生成上色 3D 模型',
                                        variant='primary',
                                        visible=HAS_TEXTUREGEN,
                                        min_width=100)
                with gr.Row():
                    btn_redecode = gr.Button(value='重解碼面數（快速）',
                                             variant='secondary',
                                             min_width=100)
                    btn_retexture = gr.Button(value='套用貼圖到上個模型',
                                              variant='secondary',
                                              visible=HAS_TEXTUREGEN,
                                              min_width=100)
                with gr.Row():
                    btn_rig_quick = gr.Button(value='綁定骨骼（開啟 XYZ 編輯＋動作庫）',
                                              variant='primary',
                                              min_width=100)

                with gr.Group():
                    file_out = gr.File(label="白模檔案", visible=False)
                    file_out2 = gr.File(label="上色模型檔案", visible=False)
                    file_rig = gr.File(label="含骨骼 GLB 檔案（骨架＋蒙皮權重）", interactive=False)

                with gr.Tabs(selected='tab_studio'):
                    with gr.Tab('Studio 預設', id='tab_studio'):
                        quality_preset = gr.Radio(
                            label='速度 / 品質預設',
                            choices=list(QUALITY_PRESETS.keys()),
                            value='Balanced',
                            info='一鍵套用推論步數、八叉樹解析度、目標面數、貼圖尺寸與視角數',
                        )
                        poly_preset = gr.Dropdown(
                            label='目標模型面數',
                            choices=list(POLY_PRESETS.keys()),
                            value='Game-Ready (40K)' if args.target_faces == 40000 else (
                                'Auto (Octree)' if args.target_faces == 0 else 'Custom'
                            ),
                            info='直接選擇常用面數檔位，或選 Custom 自訂下方數值',
                        )
                        with gr.Row():
                            target_faces = gr.Number(
                                value=args.target_faces, precision=0, minimum=0,
                                label='目標面數（0 = 使用八叉樹）',
                                info='自動推算最適合的八叉樹解析度',
                                min_width=120,
                            )
                            face_mode = gr.Radio(
                                label='面數模式',
                                choices=[('原生 ≥ 目標', 'native'), ('精準貼齊目標', 'exact')],
                                value=args.face_mode,
                                info='原生模式不減面；精準模式以 QEM 收斂',
                                min_width=120,
                            )
                        with gr.Row():
                            remove_floaters = gr.Checkbox(value=True, label='移除漂浮碎塊', min_width=100)
                            remove_degenerate = gr.Checkbox(value=True, label='清理退化面', min_width=100)

                    with gr.Tab('貼圖與 PBR', id='tab_texture', visible=HAS_TEXTUREGEN):
                        with gr.Row():
                            texture_size = gr.Dropdown(
                                label='貼圖解析度',
                                choices=TEXTURE_SIZE_CHOICES,
                                value=args.texture_size,
                                min_width=100,
                            )
                            bake_render_size = gr.Dropdown(
                                label='烘焙解析度',
                                choices=BAKE_RES_CHOICES,
                                value='auto',
                                info='數值越低烘焙越快',
                                min_width=100,
                            )
                        camera_preset = gr.Dropdown(
                            label='多視角烘焙預設',
                            choices=CAMERA_PRESET_CHOICES,
                            value='4view_fast',
                            info='4 視角約快 30%；6 視角補齊頂部與底部',
                        )
                        with gr.Row():
                            zero_decimation = gr.Checkbox(
                                value=args.zero_decimation, min_width=100,
                                label='貼圖前保留原始面數（不減面）',
                            )
                            decimate_before_tex_faces = gr.Number(
                                value=100000 if args.detail == 'high' else 40000, precision=0, minimum=1000,
                                label='貼圖前面數上限',
                                info='關閉上方選項時生效',
                                min_width=100,
                            )
                        with gr.Row():
                            uv_padding = gr.Slider(
                                minimum=0, maximum=32, step=1, value=0,
                                label='UV 邊距 Padding（0 = 自動）', min_width=100,
                            )
                            bake_exp = gr.Slider(
                                minimum=1.0, maximum=8.0, step=0.5, value=4.0,
                                label='視角融合權重指數', min_width=100,
                            )
                        with gr.Row():
                            metallic_factor = gr.Slider(
                                minimum=0.0, maximum=1.0, step=0.05, value=0.0,
                                label='PBR 金屬度 (Metallic)', min_width=100,
                            )
                            roughness_factor = gr.Slider(
                                minimum=0.0, maximum=1.0, step=0.05, value=0.5,
                                label='PBR 粗糙度 (Roughness)', min_width=100,
                            )
                        with gr.Row():
                            exact_front_projection = gr.Checkbox(
                                value=True,
                                label='原圖精準投影（保留臉部五官與原色）',
                                info='將去背原圖投影到貼圖。有上傳背面或側面圖時，會一併投影',
                                min_width=150,
                            )
                            front_projection_strength = gr.Slider(
                                minimum=0.0, maximum=1.0, step=0.05, value=1.0,
                                label='正面投影強度', min_width=100,
                            )

                    with gr.Tab('骨骼綁定', id='tab_rig'):
                        rig_type = gr.Dropdown(
                            label='綁定類型',
                            choices=[('人形骨架 (Humanoid)', 'humanoid'), ('脊椎鏈 (Chain)', 'chain'), ('不綁定 (None)', 'none')],
                            value='humanoid',
                            info='人形適合站立角色（T/A-pose）；脊椎鏈適合尾巴、觸手或道具',
                        )
                        skeleton_preset = gr.Dropdown(
                            label='骨架命名預設',
                            choices=[(v['label'], k) for k, v in SKELETON_PRESETS.items()],
                            value='mixamo',
                            info='支援 Mixamo / Unity 標準命名，可直接匯入 Blender、Unity、Unreal',
                        )
                        rig_symmetrize = gr.Checkbox(
                            value=True,
                            label='自動雙側對稱校正（提升左右關節精確度）',
                        )
                        rig_upload = gr.File(
                            label='上傳現有 3D 模型進行綁定（可留空使用剛生成的模型）',
                            file_types=['.glb', '.obj', '.ply', '.stl'],
                        )
                        btn_rig_now = gr.Button(value='立即綁定骨骼（開啟 XYZ 編輯器）', variant='primary')

                    with gr.Tab('一鍵生產級資產', id='tab_production'):
                        prod_upload = gr.File(
                            label='上傳 3D 模型（留空則使用上個模型）',
                            file_types=['.glb', '.obj', '.ply', '.stl'],
                        )
                        with gr.Row():
                            prod_quads = gr.Slider(minimum=8000, maximum=50000, step=1000,
                                                   value=32000 if args.detail == 'high' else 10000,
                                                   label='四邊面數量', min_width=100)
                            prod_tex = gr.Dropdown(label='烘焙貼圖尺寸', choices=[1024, 2048, 4096],
                                                   value=4096 if args.detail == 'high' else 2048, min_width=100)
                        prod_formats = gr.CheckboxGroup(
                            label='輸出格式', choices=[(f.upper(), f) for f in PRODUCTION_FORMATS],
                            value=list(PRODUCTION_FORMATS),
                        )
                        prod_height = gr.Number(value=150, minimum=5, maximum=2000, label='列印高度 (mm)')
                        prod_clean = gr.Checkbox(value=False, label='先清理貼圖斑點',
                                                 info='只有舊版生成的模型需要。模型須 Y 軸朝上、面向 +Z')
                        gr.Markdown('骨架類型與命名沿用「骨骼綁定」分頁的設定。人形骨架會附上跑步、跳躍、翻滾動畫。')
                        btn_production = gr.Button(value='產生資產包', variant='primary')
                        prod_out = gr.File(label='資產包', interactive=False, file_count='multiple')

                    with gr.Tab('重拓撲 / 列印', id='tab_retopo'):
                        retopo_upload = gr.File(
                            label='上傳 3D 模型（留空則使用上個模型）',
                            file_types=['.glb', '.obj', '.ply', '.stl'],
                        )
                        retopo_target = gr.Slider(
                            minimum=1000, maximum=500000, step=1000, value=20000,
                            label='重拓撲目標面數',
                        )
                        retopo_clean = gr.Checkbox(value=True, label='減面前自動移除漂浮碎塊')
                        btn_retopo = gr.Button(value='執行重拓撲減面', variant='primary')
                        with gr.Row():
                            retopo_head_max = gr.Slider(
                                minimum=5000, maximum=250000, step=5000, value=25000,
                                label='頭部面數上限（臉部高密度保護）',
                            )
                        btn_retopo_adaptive = gr.Button(value='頭部高密度自適應重拓撲（保臉減軀）', variant='secondary')
                        with gr.Row():
                            print_scale_mm = gr.Number(value=100, minimum=5, maximum=1000, label='預估最大尺寸 (mm)')
                            btn_print_check = gr.Button(value='3D 列印可印性檢查', variant='secondary')
                        retopo_out = gr.File(label='重拓撲後 GLB 檔案', interactive=False)

                    with gr.Tab('部位分件', id='tab_segment'):
                        seg_upload = gr.File(
                            label='上傳 3D 模型（留空則使用上個模型）',
                            file_types=['.glb', '.obj', '.ply', '.stl'],
                        )
                        btn_segment = gr.Button(value='執行自動部位分件（頭 / 軀幹 / 四肢 / 手腳）', variant='primary')
                        seg_out = gr.File(label='分件上色 GLB 檔案', interactive=False)

                    with gr.Tab('智能 UV', id='tab_smartuv'):
                        uv_upload = gr.File(
                            label='上傳 3D 模型（留空則使用上個模型）',
                            file_types=['.glb', '.obj', '.ply', '.stl'],
                        )
                        with gr.Row():
                            uv_res = gr.Dropdown(label='UV 圖集尺寸', choices=[512, 1024, 2048, 4096], value=2048)
                            uv_pad = gr.Slider(minimum=1, maximum=16, step=1, value=4, label='圖塊間距 (px)')
                        btn_smart_uv = gr.Button(value='執行智能 UV 展開', variant='primary')
                        uv_preview_img = gr.Image(label='UV 佈局預覽圖', type='pil', height=220)
                        uv_out = gr.File(label='已展開 UV 的 GLB 檔案', interactive=False)

                    with gr.Tab('進階設定', id='tab_advanced_options'):
                        with gr.Row():
                            check_box_rembg = gr.Checkbox(value=True, label='自動去背', min_width=100)
                            randomize_seed = gr.Checkbox(label="隨機種子", value=True, min_width=100)
                        seed = gr.Slider(
                            label="亂數種子 (Seed)",
                            minimum=0,
                            maximum=MAX_SEED,
                            step=1,
                            value=1234,
                            min_width=100,
                        )
                        with gr.Row():
                            num_steps = gr.Slider(maximum=100,
                                                  minimum=1,
                                                  value=8 if TURBO_MODE else 25,
                                                  step=1, label='推論步數 (Steps)')
                            octree_resolution = gr.Slider(maximum=1024, minimum=16, value=256, label='八叉樹解析度')
                        with gr.Row():
                            cfg_scale = gr.Number(value=5.0, label='引導係數 (CFG)', min_width=100)
                            num_chunks = gr.Slider(maximum=5000000, minimum=1000, value=200000,
                                                   label='解碼區塊數 (Chunks)', min_width=100)

                    with gr.Tab("匯出", id='tab_export'):
                        with gr.Row():
                            file_type = gr.Dropdown(label='輸出格式', choices=SUPPORTED_FORMATS,
                                                    value='glb', min_width=100)
                            reduce_face = gr.Checkbox(label='簡化面數', value=False, min_width=100)
                            export_texture = gr.Checkbox(label='包含貼圖', value=False,
                                                         visible=False, min_width=100)
                        target_face_num = gr.Slider(maximum=4000000, minimum=100, value=10000,
                                                    label='目標面數')
                        with gr.Row():
                            confirm_export = gr.Button(value="轉換格式", min_width=100)
                            file_export = gr.DownloadButton(label="下載檔案", variant='primary',
                                                            interactive=False, min_width=100)

            with gr.Column(scale=9):
                with gr.Tabs(selected='gen_mesh_panel') as tabs_output:
                    with gr.Tab('生成結果', id='gen_mesh_panel'):
                        html_gen_mesh = gr.HTML(HTML_OUTPUT_PLACEHOLDER, label='輸出')
                    with gr.Tab('匯出預覽', id='export_mesh_panel'):
                        html_export_mesh = gr.HTML(HTML_OUTPUT_PLACEHOLDER, label='輸出')
                    with gr.Tab('模型統計與報告', id='stats_panel'):
                        stats = gr.Json({}, label='統計資料')

        gr.HTML(f"""
        <div align="center">
        Activated Model - Shape Generation ({args.model_path}/{args.subfolder}) ; Texture Generation ({'Hunyuan3D-2' if HAS_TEXTUREGEN else 'Unavailable'})
        </div>
        """)
        if not HAS_TEXTUREGEN:
            gr.HTML("""
            <div style="margin-top: 5px;"  align="center">
                <b>Warning: </b>
                Texture synthesis is disable due to missing requirements,
                 please install requirements following <a href="https://github.com/Tencent/Hunyuan3D-2?tab=readme-ov-file#install-requirements">README.md</a>to activate it.
            </div>
            """)
        if not args.enable_t23d:
            gr.HTML("""
            <div style="margin-top: 5px;"  align="center">
                <b>Warning: </b>
                Text to 3D is disable. To activate it, please run `python gradio_app.py --enable_t23d`.
            </div>
            """)

        btn.click(
            shape_generation,
            inputs=[
                caption,
                image,
                mv_image_front,
                mv_image_back,
                mv_image_left,
                mv_image_right,
                num_steps,
                cfg_scale,
                seed,
                octree_resolution,
                check_box_rembg,
                num_chunks,
                randomize_seed,
                target_faces,
                face_mode,
                zero_decimation,
                texture_size,
                rig_type,
                remove_floaters,
                remove_degenerate,
                engine,
            ],
            outputs=[file_out, html_gen_mesh, stats, seed, file_rig]
        ).then(
            lambda: (gr.update(visible=False, value=False), gr.update(interactive=True), gr.update(interactive=True),
                     gr.update(interactive=False)),
            outputs=[export_texture, reduce_face, confirm_export, file_export],
        ).then(
            lambda: gr.update(selected='gen_mesh_panel'),
            outputs=[tabs_output],
        )

        btn_all.click(
            generation_all,
            inputs=[
                caption,
                image,
                mv_image_front,
                mv_image_back,
                mv_image_left,
                mv_image_right,
                num_steps,
                cfg_scale,
                seed,
                octree_resolution,
                check_box_rembg,
                num_chunks,
                randomize_seed,
                target_faces,
                face_mode,
                zero_decimation,
                texture_size,
                rig_type,
                bake_render_size,
                camera_preset,
                uv_padding,
                bake_exp,
                metallic_factor,
                roughness_factor,
                decimate_before_tex_faces,
                remove_floaters,
                remove_degenerate,
                exact_front_projection,
                front_projection_strength,
                engine,
            ],
            outputs=[file_out, file_out2, html_gen_mesh, stats, seed, file_rig]
        ).then(
            lambda: (gr.update(visible=True, value=True), gr.update(interactive=False), gr.update(interactive=True),
                     gr.update(interactive=False)),
            outputs=[export_texture, reduce_face, confirm_export, file_export],
        ).then(
            lambda: gr.update(selected='gen_mesh_panel'),
            outputs=[tabs_output],
        )

        btn_redecode.click(
            redecode_last_shape,
            inputs=[
                octree_resolution,
                num_chunks,
                target_faces,
                face_mode,
                remove_floaters,
                remove_degenerate,
                rig_type,
            ],
            outputs=[file_out, html_gen_mesh, stats, file_rig],
        ).then(
            lambda: (gr.update(visible=False, value=False), gr.update(interactive=True), gr.update(interactive=True),
                     gr.update(interactive=False)),
            outputs=[export_texture, reduce_face, confirm_export, file_export],
        ).then(
            lambda: gr.update(selected='gen_mesh_panel'),
            outputs=[tabs_output],
        )

        btn_retexture.click(
            retexture_last_shape,
            inputs=[
                zero_decimation,
                texture_size,
                rig_type,
                bake_render_size,
                camera_preset,
                uv_padding,
                bake_exp,
                metallic_factor,
                roughness_factor,
                decimate_before_tex_faces,
                exact_front_projection,
                front_projection_strength,
            ],
            outputs=[file_out, file_out2, html_gen_mesh, stats, file_rig],
        ).then(
            lambda: (gr.update(visible=True, value=True), gr.update(interactive=False), gr.update(interactive=True),
                     gr.update(interactive=False)),
            outputs=[export_texture, reduce_face, confirm_export, file_export],
        ).then(
            lambda: gr.update(selected='gen_mesh_panel'),
            outputs=[tabs_output],
        )

        btn_rig_now.click(
            rig_existing_model,
            inputs=[rig_upload, rig_type, skeleton_preset, rig_symmetrize],
            outputs=[file_rig, html_gen_mesh, stats],
        ).then(
            lambda: gr.update(selected='gen_mesh_panel'),
            outputs=[tabs_output],
        )

        btn_rig_quick.click(
            rig_existing_model,
            inputs=[rig_upload, rig_type, skeleton_preset, rig_symmetrize],
            outputs=[file_rig, html_gen_mesh, stats],
        ).then(
            lambda: gr.update(selected='gen_mesh_panel'),
            outputs=[tabs_output],
        )

        btn_production.click(
            studio_production,
            inputs=[prod_upload, prod_quads, prod_tex, rig_type, skeleton_preset, prod_formats, prod_height,
                    prod_clean],
            outputs=[prod_out, html_gen_mesh, stats],
        ).then(
            lambda: gr.update(selected='gen_mesh_panel'),
            outputs=[tabs_output],
        )

        btn_retopo.click(
            studio_retopology,
            inputs=[retopo_upload, retopo_target, retopo_clean],
            outputs=[retopo_out, html_gen_mesh, stats],
        ).then(
            lambda: gr.update(selected='gen_mesh_panel'),
            outputs=[tabs_output],
        )

        btn_retopo_adaptive.click(
            studio_adaptive_retopology,
            inputs=[retopo_upload, retopo_target, retopo_head_max],
            outputs=[retopo_out, html_gen_mesh, stats],
        ).then(
            lambda: gr.update(selected='gen_mesh_panel'),
            outputs=[tabs_output],
        )

        btn_segment.click(
            studio_segment_parts,
            inputs=[seg_upload],
            outputs=[seg_out, html_gen_mesh, stats],
        ).then(
            lambda: gr.update(selected='gen_mesh_panel'),
            outputs=[tabs_output],
        )

        btn_print_check.click(
            studio_print_check,
            inputs=[retopo_upload, print_scale_mm],
            outputs=[stats],
        ).then(
            lambda: gr.update(selected='stats_panel'),
            outputs=[tabs_output],
        )

        btn_smart_uv.click(
            studio_smart_uv,
            inputs=[uv_upload, uv_res, uv_pad],
            outputs=[uv_out, uv_preview_img, stats],
        )

        def on_quality_preset_change(preset_name):
            p = QUALITY_PRESETS[preset_name]
            steps = p['steps'] if TURBO_MODE else p['steps_non_turbo']
            return (
                gr.update(value=steps),
                gr.update(value=p['cfg_scale']),
                gr.update(value=p['octree_resolution']),
                gr.update(value=p['num_chunks']),
                gr.update(value=p['poly_preset']),
                gr.update(value=p['target_faces']),
                gr.update(value=p['face_mode']),
                gr.update(value=p['texture_size']),
                gr.update(value=p['bake_render_size']),
                gr.update(value=p['camera_preset']),
            )

        quality_preset.change(
            on_quality_preset_change,
            inputs=[quality_preset],
            outputs=[
                num_steps,
                cfg_scale,
                octree_resolution,
                num_chunks,
                poly_preset,
                target_faces,
                face_mode,
                texture_size,
                bake_render_size,
                camera_preset,
            ],
        )

        def on_poly_preset_change(preset_name):
            val = POLY_PRESETS.get(preset_name)
            if val is None:
                return gr.update()
            return gr.update(value=val)

        poly_preset.change(on_poly_preset_change, inputs=[poly_preset], outputs=[target_faces])

        def on_export_click(file_out, file_out2, file_type, reduce_face, export_texture, target_face_num):
            if file_out is None:
                raise gr.Error('Please generate a mesh first.')

            print(f'exporting {file_out}')
            print(f'reduce face to {target_face_num}')
            if export_texture:
                mesh = trimesh.load(file_out2)
                save_folder = gen_save_folder()
                path = export_mesh(mesh, save_folder, textured=True, type=file_type)

                # for preview
                save_folder = gen_save_folder()
                _ = export_mesh(mesh, save_folder, textured=True)
                model_viewer_html = build_model_viewer_html(save_folder, height=HTML_HEIGHT, width=HTML_WIDTH,
                                                            textured=True)
            else:
                mesh = trimesh.load(file_out)
                mesh = floater_remove_worker(mesh)
                mesh = degenerate_face_remove_worker(mesh)
                if reduce_face:
                    mesh = face_reduce_worker(mesh, target_face_num)
                save_folder = gen_save_folder()
                path = export_mesh(mesh, save_folder, textured=False, type=file_type)

                # for preview
                save_folder = gen_save_folder()
                _ = export_mesh(mesh, save_folder, textured=False)
                model_viewer_html = build_model_viewer_html(save_folder, height=HTML_HEIGHT, width=HTML_WIDTH,
                                                            textured=False)
            print(f'export to {path}')
            return model_viewer_html, gr.update(value=path, interactive=True)

        confirm_export.click(
            lambda: gr.update(selected='export_mesh_panel'),
            outputs=[tabs_output],
        ).then(
            on_export_click,
            inputs=[file_out, file_out2, file_type, reduce_face, export_texture, target_face_num],
            outputs=[html_export_mesh, file_export]
        )

    return demo


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default='tencent/Hunyuan3D-2mini')
    parser.add_argument("--subfolder", type=str, default='hunyuan3d-dit-v2-mini-turbo')
    parser.add_argument("--texgen_model_path", type=str, default='tencent/Hunyuan3D-2')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--host', type=str, default='0.0.0.0')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--mc_algo', type=str, default='mc')
    parser.add_argument('--cache-path', type=str, default='gradio_cache')
    parser.add_argument('--enable_t23d', action='store_true')
    parser.add_argument('--disable_tex', action='store_true')
    parser.add_argument('--enable_flashvdm', action='store_true')
    parser.add_argument('--compile', action='store_true')
    parser.add_argument('--low_vram_mode', action='store_true')
    # high-poly / texture / rigging
    parser.add_argument('--target_faces', type=int, default=40000,
                        help='face budget for generated meshes (0 = use the octree resolution slider as before)')
    parser.add_argument('--face_mode', type=str, default='exact', choices=['native', 'exact'])
    parser.add_argument('--max_octree_resolution', type=int, default=768)
    parser.add_argument('--texture_size', type=int, default=2048, choices=[512, 1024, 2048, 4096, 8192])
    parser.add_argument('--no_zero_decimation', dest='zero_decimation', action='store_false',
                        help='reduce to face cap before texturing (faster texturing)')
    parser.add_argument('--rig_device', type=str, default=None, help='device for skinning/validation (auto)')
    parser.add_argument('--detail', choices=['normal', 'high'], default='normal',
                        help='high: finer shape (octree 512), more triangles and texture, e.g. for characters with '
                             'faces. Several minutes slower')
    parser.add_argument('--shape_engine', choices=['auto', 'trellis2', 'hunyuan'], default='auto',
                        help='which shape model is selected at the start; auto: TRELLIS.2 if it is installed')
    args = parser.parse_args()
    if args.detail == 'high':
        args.target_faces = max(args.target_faces, 600_000)
        args.max_octree_resolution = min(args.max_octree_resolution, 512)
        args.texture_size = max(args.texture_size, 4096)
        args.zero_decimation = False  # painted at the face count below instead

    SAVE_DIR = args.cache_path
    os.makedirs(SAVE_DIR, exist_ok=True)

    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    MV_MODE = 'mv' in args.model_path
    TURBO_MODE = 'turbo' in args.subfolder

    HTML_HEIGHT = 690 if MV_MODE else 650
    HTML_WIDTH = 500
    HTML_OUTPUT_PLACEHOLDER = f"""
    <div style='height: {650}px; width: 100%; border-radius: 8px; border-color: #e5e7eb; border-style: solid; border-width: 1px; display: flex; justify-content: center; align-items: center;'>
      <div style='text-align: center; font-size: 16px; color: #6b7280;'>
        <p style="color: #8d8d8d;">Welcome to Hunyuan3D!</p>
        <p style="color: #8d8d8d;">No mesh here.</p>
      </div>
    </div>
    """

    INPUT_MESH_HTML = """
    <div style='height: 490px; width: 100%; border-radius: 8px; 
    border-color: #e5e7eb; order-style: solid; border-width: 1px;'>
    </div>
    """
    example_is = get_example_img_list()
    example_ts = get_example_txt_list()
    example_mvs = get_example_mv_list()

    SUPPORTED_FORMATS = ['glb', 'obj', 'ply', 'stl']

    HAS_TEXTUREGEN = False
    if not args.disable_tex:
        try:
            from hy3dgen.texgen import Hunyuan3DPaintPipeline

            def load_texture_model():
                worker = Hunyuan3DPaintPipeline.from_pretrained(args.texgen_model_path)
                worker.set_texture_resolution(args.texture_size)
                if args.low_vram_mode:
                    worker.enable_model_cpu_offload()
                return worker

            texgen_worker = _OnDemand(load_texture_model)
            texgen_worker.load()
            # Not help much, ignore for now.
            # if args.compile:
            #     texgen_worker.models['delight_model'].pipeline.unet.compile()
            #     texgen_worker.models['delight_model'].pipeline.vae.compile()
            #     texgen_worker.models['multiview_model'].pipeline.unet.compile()
            #     texgen_worker.models['multiview_model'].pipeline.vae.compile()
            HAS_TEXTUREGEN = True
        except Exception as e:
            print(e)
            print("Failed to load texture generator.")
            print('Please try to install requirements by following README.md')
            HAS_TEXTUREGEN = False

    HAS_T2I = True
    if args.enable_t23d:
        from hy3dgen.text2image import HunyuanDiTPipeline

        t2i_worker = HunyuanDiTPipeline('Tencent-Hunyuan/HunyuanDiT-v1.1-Diffusers-Distilled', device=args.device)
        HAS_T2I = True

    from hy3dgen.shapegen import FaceReducer, FloaterRemover, DegenerateFaceRemover, MeshSimplifier, \
        Hunyuan3DDiTFlowMatchingPipeline
    from hy3dgen.shapegen.pipelines import export_to_trimesh
    from hy3dgen.shapegen.highpoly import HighPolyDecoder
    from hy3dgen.rigging import AutoRigger, RIG_TYPES, SKELETON_PRESETS
    from hy3dgen.production import FORMATS as PRODUCTION_FORMATS, build_production_asset
    from hy3dgen.studio_tools import (
        load_trimesh, check_printability, run_retopology, run_smart_uv,
        generate_pbr_maps, attach_pbr_maps_to_glb,
        adaptive_head_retopology, segment_mesh_parts,
    )
    from hy3dgen.rembg import BackgroundRemover

    rmbg_worker = BackgroundRemover()

    def load_shape_model():
        worker = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            args.model_path,
            subfolder=args.subfolder,
            use_safetensors=True,
            device=args.device,
        )
        if args.enable_flashvdm:
            mc_algo = 'mc' if args.device in ['cpu', 'mps'] else args.mc_algo
            worker.enable_flashvdm(mc_algo=mc_algo)
        if args.compile:
            worker.compile()
        return worker

    from hy3dgen import trellis2

    HAS_TRELLIS2 = trellis2.available()
    if args.shape_engine == 'trellis2' and not HAS_TRELLIS2:
        parser.error('TRELLIS.2 is not installed. ' + trellis2.HINT)
    DEFAULT_ENGINE = 'trellis2' if HAS_TRELLIS2 and args.shape_engine != 'hunyuan' else 'hunyuan'
    i23d_worker = _OnDemand(load_shape_model)
    if DEFAULT_ENGINE == 'hunyuan':
        i23d_worker.load()

    floater_remove_worker = FloaterRemover()
    degenerate_face_remove_worker = DegenerateFaceRemover()
    face_reduce_worker = FaceReducer()
    high_poly_worker = HighPolyDecoder(i23d_worker, max_octree_resolution=args.max_octree_resolution, dense_limit=256)
    rig_worker = AutoRigger(device=args.rig_device, separate_contacts=True)

    # https://discuss.huggingface.co/t/how-to-serve-an-html-file/33921/2
    # create a FastAPI app
    app = FastAPI()
    # create a static directory to store the static files
    static_dir = Path(SAVE_DIR).absolute()
    static_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=static_dir, html=True), name="static")
    shutil.copytree('./assets/env_maps', os.path.join(static_dir, 'env_maps'), dirs_exist_ok=True)

    if args.low_vram_mode:
        _empty_cache()
    demo = build_app()
    app = gr.mount_gradio_app(app, demo, path="/")
    uvicorn.run(app, host=args.host, port=args.port, workers=1)
