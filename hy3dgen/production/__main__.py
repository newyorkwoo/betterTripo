import argparse
import json

from . import FORMATS, build_production_asset

p = argparse.ArgumentParser(prog='python -m hy3dgen.production', description='Build a production asset pack')
p.add_argument('source')
p.add_argument('--out', default='asset_pack')
p.add_argument('--quads', type=int, default=10000)
p.add_argument('--texture_size', type=int, default=2048)
p.add_argument('--rig', default='none', choices=['none', 'humanoid', 'chain'])
p.add_argument('--skeleton_preset', default='mixamo')
p.add_argument('--formats', nargs='+', default=list(FORMATS), choices=FORMATS)
p.add_argument('--print_height_mm', type=float, default=150.0)
p.add_argument('--clean_texture', action='store_true', help='remove colour specks from an older texture first')
p.add_argument('--keep_parts', action='store_true', help='do not remesh light closed pieces beside the body')
a = p.parse_args()
r = build_production_asset(a.source, a.out, a.quads, a.texture_size, a.rig, a.skeleton_preset, a.formats,
                           print_height_mm=a.print_height_mm, clean_texture=a.clean_texture, keep_parts=a.keep_parts,
                           progress=lambda f, m: print(f'[{f:4.0%}] {m}', flush=True))
print(json.dumps(r, indent=2, ensure_ascii=False))
