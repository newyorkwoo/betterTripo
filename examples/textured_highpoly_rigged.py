"""2M-face shape -> 8K PBR texture (zero decimation) -> optional GPU auto-rig with joint validation.

    python examples/textured_highpoly_rigged.py --image assets/demo.png --rig humanoid
"""
import argparse
import json
import time

import torch
from PIL import Image

from hy3dgen.rembg import BackgroundRemover
from hy3dgen.rigging import AutoRigger
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline, HighPolyDecoder

parser = argparse.ArgumentParser()
parser.add_argument('--image', default='assets/demo.png')
parser.add_argument('--model_path', default='tencent/Hunyuan3D-2')
parser.add_argument('--subfolder', default='hunyuan3d-dit-v2-0')
parser.add_argument('--target_faces', type=int, default=2_000_000)
parser.add_argument('--face_mode', default='native', choices=['native', 'exact'])
parser.add_argument('--max_octree_resolution', type=int, default=768)
parser.add_argument('--texture_size', type=int, default=8192)
parser.add_argument('--no_texture', action='store_true')
parser.add_argument('--rig', default='none', choices=['none', 'humanoid', 'chain'])
parser.add_argument('--out', default='demo_highpoly')
args = parser.parse_args()

image = Image.open(args.image).convert('RGBA')
if image.mode == 'RGB':
    image = BackgroundRemover()(image)

pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(args.model_path, subfolder=args.subfolder)

t = time.time()
latents = pipeline(image=image, num_inference_steps=50, generator=torch.manual_seed(12345), output_type='latent')
mesh, info = HighPolyDecoder(pipeline, max_octree_resolution=args.max_octree_resolution)(
    latents, target_faces=args.target_faces, face_mode=args.face_mode, num_chunks=200000)
print(f'shape: {len(mesh.faces):,} faces at octree {info["octree_resolution"]} ({time.time() - t:.0f}s)')
mesh.export(f'{args.out}_white.glb')

if not args.no_texture:
    from hy3dgen.texgen import Hunyuan3DPaintPipeline

    texgen = Hunyuan3DPaintPipeline.from_pretrained('tencent/Hunyuan3D-2')
    texgen.set_texture_resolution(args.texture_size)
    t = time.time()
    mesh = texgen(mesh, image=image)  # no FaceReducer: every generated face is textured
    print(f'texture: {args.texture_size}px, {len(mesh.faces):,} faces ({time.time() - t:.0f}s)')
    mesh.export(f'{args.out}_textured.glb')

if args.rig != 'none':
    result = AutoRigger(separate_contacts=True)(mesh, rig_type=args.rig)
    result.export(f'{args.out}_rigged.glb')
    with open(f'{args.out}_rig_report.json', 'w') as f:
        json.dump(result.report, f, indent=2)
    print('rig validation:', 'PASS' if result.report['pass'] else 'FAIL',
          {k: v['pass'] for k, v in result.report['checks'].items()}, result.report['warnings'])
