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


import logging
import numpy as np
import os
import torch
from PIL import Image
from typing import List, Union, Optional


from .differentiable_renderer.mesh_render import MeshRender
from .utils.dehighlight_utils import Light_Shadow_Remover
from .utils.multiview_utils import Multiview_Diffusion_Net
from .utils.imagesuper_utils import Image_Super_Net
from ..surface_inpaint import surface_inpaint
from .utils.uv_warp_utils import mesh_uv_wrap

logger = logging.getLogger(__name__)


CAMERA_PRESETS = {
    '4view_fast': {
        'azims': [0, 90, 180, 270],
        'elevs': [0, 0, 0, 0],
        'weights': [1.0, 0.25, 0.6, 0.25],
    },
    '6view_full': {
        'azims': [0, 90, 180, 270, 0, 180],
        'elevs': [0, 0, 0, 0, 90, -90],
        'weights': [1.0, 0.1, 0.5, 0.1, 0.05, 0.05],
    },
    '6view_front_heavy': {
        'azims': [0, 90, 180, 270, 0, 180],
        'elevs': [0, 0, 0, 0, 90, -90],
        'weights': [1.5, 0.2, 0.5, 0.2, 0.05, 0.05],
    },
}


class Hunyuan3DTexGenConfig:

    def __init__(self, light_remover_ckpt_path, multiview_ckpt_path, subfolder_name):
        if torch.cuda.is_available():
            self.device = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = 'mps'
        else:
            self.device = 'cpu'
        self.light_remover_ckpt_path = light_remover_ckpt_path
        self.multiview_ckpt_path = multiview_ckpt_path

        self.camera_preset = '6view_full'
        self.candidate_camera_azims = list(CAMERA_PRESETS['6view_full']['azims'])
        self.candidate_camera_elevs = list(CAMERA_PRESETS['6view_full']['elevs'])
        self.candidate_view_weights = list(CAMERA_PRESETS['6view_full']['weights'])

        # render_size: resolution of the normal/position conditioning renders and the multiview images.
        # texture_size: UV texture resolution (8192 = 8K).
        # bake_render_size: resolution the multiview images are back-projected at. Each rendered pixel is
        #   splatted into 2x2 texels, so ~texture_size / 2 is needed to fill an 8K atlas densely.
        self.render_size = 2048
        self.texture_size = 2048
        self.bake_render_size = None  # None -> max(render_size, texture_size // 2)
        self.uv_padding = None  # None -> scaled with texture_size
        # glTF PBR metallic-roughness factors written into the material (the paint model predicts albedo only)
        self.metallic_factor = 0.0
        self.roughness_factor = 0.5
        self.bake_exp = 4
        self.bake_feather = 0.012  # fade each view out over this fraction of the image at occlusion borders
        # Texels no view sees better than this are filled along the surface from their surroundings
        self.min_bake_cos = 0.03
        self.merge_method = 'fast'
        # Optional orthographic projection of the original front artwork onto visible front UV texels
        self.exact_front_projection = False
        self.front_projection_strength = 1.0

        self.pipe_dict = {'hunyuan3d-paint-v2-0': 'hunyuanpaint', 'hunyuan3d-paint-v2-0-turbo': 'hunyuanpaint-turbo'}
        self.pipe_name = self.pipe_dict[subfolder_name]


class Hunyuan3DPaintPipeline:
    @classmethod
    def from_pretrained(cls, model_path, subfolder='hunyuan3d-paint-v2-0-turbo'):
        original_model_path = model_path
        if not os.path.exists(model_path):
            # try local path
            base_dir = os.environ.get('HY3DGEN_MODELS', '~/.cache/hy3dgen')
            model_path = os.path.expanduser(os.path.join(base_dir, model_path))

            delight_model_path = os.path.join(model_path, 'hunyuan3d-delight-v2-0')
            multiview_model_path = os.path.join(model_path, subfolder)

            if not os.path.exists(delight_model_path) or not os.path.exists(multiview_model_path):
                try:
                    import huggingface_hub
                    # download from huggingface
                    model_path = huggingface_hub.snapshot_download(
                        repo_id=original_model_path, allow_patterns=["hunyuan3d-delight-v2-0/*"]
                    )
                    model_path = huggingface_hub.snapshot_download(
                        repo_id=original_model_path, allow_patterns=[f'{subfolder}/*']
                    )
                    delight_model_path = os.path.join(model_path, 'hunyuan3d-delight-v2-0')
                    multiview_model_path = os.path.join(model_path, subfolder)
                    return cls(Hunyuan3DTexGenConfig(delight_model_path, multiview_model_path, subfolder))
                except Exception:
                    import traceback
                    traceback.print_exc()
                    raise RuntimeError(f"Something wrong while loading {model_path}")
            else:
                return cls(Hunyuan3DTexGenConfig(delight_model_path, multiview_model_path, subfolder))
        else:
            delight_model_path = os.path.join(model_path, 'hunyuan3d-delight-v2-0')
            multiview_model_path = os.path.join(model_path, subfolder)
            return cls(Hunyuan3DTexGenConfig(delight_model_path, multiview_model_path, subfolder))
            
    def __init__(self, config):
        self.config = config
        self.models = {}
        self.render = MeshRender(
            default_resolution=self.config.render_size,
            texture_size=self.config.texture_size,
            device=self.config.device)

        self.load_models()

    def set_texture_resolution(self, texture_size: int = None, bake_render_size: int = None):
        """Change the UV texture resolution (e.g. 8192 for 8K) without reloading the models."""
        if texture_size is not None:
            self.config.texture_size = int(texture_size)
        self.config.bake_render_size = bake_render_size
        self.render.set_default_texture_resolution(self.config.texture_size)
        return self

    def set_texture_options(
        self,
        texture_size: Optional[int] = None,
        bake_render_size: Optional[int] = None,
        uv_padding: Optional[int] = None,
        bake_exp: Optional[float] = None,
        metallic_factor: Optional[float] = None,
        roughness_factor: Optional[float] = None,
        camera_preset: Optional[str] = None,
        exact_front_projection: Optional[bool] = None,
        front_projection_strength: Optional[float] = None,
    ):
        """Update texture synthesis, UV packing, blending, PBR, and camera settings without reloading models."""
        if texture_size is not None:
            self.config.texture_size = int(texture_size)
            self.render.set_default_texture_resolution(self.config.texture_size)
        if bake_render_size is not None:
            self.config.bake_render_size = int(bake_render_size) if int(bake_render_size) > 0 else None
        if uv_padding is not None:
            self.config.uv_padding = int(uv_padding) if int(uv_padding) > 0 else None
        if bake_exp is not None:
            self.config.bake_exp = float(bake_exp)
        if metallic_factor is not None:
            self.config.metallic_factor = float(metallic_factor)
        if roughness_factor is not None:
            self.config.roughness_factor = float(roughness_factor)
        if camera_preset is not None:
            if camera_preset not in CAMERA_PRESETS:
                raise ValueError(f"Unknown camera_preset '{camera_preset}'. Expected one of {list(CAMERA_PRESETS)}")
            preset = CAMERA_PRESETS[camera_preset]
            self.config.camera_preset = camera_preset
            self.config.candidate_camera_azims = list(preset['azims'])
            self.config.candidate_camera_elevs = list(preset['elevs'])
            self.config.candidate_view_weights = list(preset['weights'])
        if exact_front_projection is not None:
            self.config.exact_front_projection = bool(exact_front_projection)
        if front_projection_strength is not None:
            self.config.front_projection_strength = float(front_projection_strength)
        return self

    def get_bake_render_size(self):
        if self.config.bake_render_size:
            return int(self.config.bake_render_size)
        return int(max(self.config.render_size, self.config.texture_size // 2))

    def load_models(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Load model
        self.models['delight_model'] = Light_Shadow_Remover(self.config)
        self.models['multiview_model'] = Multiview_Diffusion_Net(self.config)
        # self.models['super_model'] = Image_Super_Net(self.config)

    def enable_model_cpu_offload(self, gpu_id: Optional[int] = None, device: Union[torch.device, str] = "cuda"):
        self.models['delight_model'].pipeline.enable_model_cpu_offload(gpu_id=gpu_id, device=device)
        self.models['multiview_model'].pipeline.enable_model_cpu_offload(gpu_id=gpu_id, device=device)

    def render_normal_multiview(self, camera_elevs, camera_azims, use_abs_coor=True):
        normal_maps = []
        for elev, azim in zip(camera_elevs, camera_azims):
            normal_map = self.render.render_normal(
                elev, azim, use_abs_coor=use_abs_coor, return_type='pl')
            normal_maps.append(normal_map)

        return normal_maps

    def render_position_multiview(self, camera_elevs, camera_azims):
        position_maps = []
        for elev, azim in zip(camera_elevs, camera_azims):
            position_map = self.render.render_position(
                elev, azim, return_type='pl')
            position_maps.append(position_map)

        return position_maps

    def bake_from_multiview(self, views, camera_elevs,
                            camera_azims, view_weights, method='graphcut'):
        if method != 'fast':
            raise ValueError(f'no method {method}')
        # Accumulate view by view instead of keeping every projected texture alive:
        # at 8K one float RGB texture is ~0.8 GB, so 6 views would need ~8 GB of extra VRAM.
        # Same result as MeshRender.fast_bake_texture.
        bake_size = self.get_bake_render_size()
        default_kernel = self.render.bake_unreliable_kernel_size
        default_feather = self.render.bake_feather
        self.render.bake_feather = self.config.bake_feather
        self.render.bake_unreliable_kernel_size = int((2 / 512) * bake_size)
        texture_merge, trust_map_merge, trust = None, None, None
        try:
            for view, camera_elev, camera_azim, weight in zip(
                views, camera_elevs, camera_azims, view_weights):
                if isinstance(view, Image.Image) and view.size != (bake_size, bake_size):
                    view = view.resize((bake_size, bake_size), Image.BICUBIC)
                project_texture, project_cos_map, _ = self.render.back_project(
                    view, camera_elev, camera_azim)
                view_trust = torch.where(project_cos_map > self.config.min_bake_cos, project_cos_map, 0.0)
                if camera_elev == 0 and camera_azim == 0:
                    view_trust = (view_trust > 0).float()  # the reference view is always believed
                project_cos_map = weight * (project_cos_map ** self.config.bake_exp)
                if texture_merge is None:
                    texture_merge = torch.zeros_like(project_texture)
                    trust = torch.zeros_like(view_trust)
                    trust_map_merge = torch.zeros_like(project_cos_map)
                view_sum = (project_cos_map > 0).sum()
                painted_sum = ((project_cos_map > 0) * (trust_map_merge > 0)).sum()
                if view_sum == 0 or painted_sum / view_sum > 0.99:
                    continue
                texture_merge += project_texture * project_cos_map
                trust_map_merge += project_cos_map
                trust = torch.maximum(trust, view_trust)
                del project_texture, project_cos_map
        finally:
            self.render.bake_unreliable_kernel_size = default_kernel
            self.render.bake_feather = default_feather
        texture_merge = texture_merge / torch.clamp(trust_map_merge, min=1E-12)
        return texture_merge, trust

    def texture_inpaint(self, texture, trust):
        texture_np = surface_inpaint(texture.cpu().numpy(), trust, *self.render.get_mesh())
        texture = torch.from_numpy(texture_np).float().to(texture.device)

        return texture

    def recenter_image(self, image, border_ratio=0.2):
        if image.mode == 'RGB':
            return image
        elif image.mode == 'L':
            image = image.convert('RGB')
            return image

        alpha_channel = np.array(image)[:, :, 3]
        non_zero_indices = np.argwhere(alpha_channel > 0)
        if non_zero_indices.size == 0:
            raise ValueError("Image is fully transparent")

        min_row, min_col = non_zero_indices.min(axis=0)
        max_row, max_col = non_zero_indices.max(axis=0)

        cropped_image = image.crop((min_col, min_row, max_col + 1, max_row + 1))

        width, height = cropped_image.size
        border_width = int(width * border_ratio)
        border_height = int(height * border_ratio)

        new_width = width + 2 * border_width
        new_height = height + 2 * border_height

        square_size = max(new_width, new_height)

        new_image = Image.new('RGBA', (square_size, square_size), (255, 255, 255, 0))

        paste_x = (square_size - new_width) // 2 + border_width
        paste_y = (square_size - new_height) // 2 + border_height

        new_image.paste(cropped_image, (paste_x, paste_y))
        return new_image

    @torch.no_grad()
    def __call__(self, mesh, image, views=None):
        """``views`` holds optional extra pictures ('back', 'left', 'right') to project like the front one."""

        if not isinstance(image, List):
            image = [image]

        images_prompt = []
        for i in range(len(image)):
            if isinstance(image[i], str):
                image_prompt = Image.open(image[i])
            else:
                image_prompt = image[i]
            images_prompt.append(image_prompt)
            
        original_front_image = images_prompt[0] if images_prompt else None
        images_prompt = [self.recenter_image(image_prompt) for image_prompt in images_prompt]

        images_prompt = [self.models['delight_model'](image_prompt) for image_prompt in images_prompt]

        mesh = mesh_uv_wrap(mesh, texture_size=self.config.texture_size, padding=self.config.uv_padding,
                            face_detail=1.5)

        self.render.load_mesh(mesh)

        selected_camera_elevs, selected_camera_azims, selected_view_weights = \
            self.config.candidate_camera_elevs, self.config.candidate_camera_azims, self.config.candidate_view_weights

        normal_maps = self.render_normal_multiview(
            selected_camera_elevs, selected_camera_azims, use_abs_coor=True)
        position_maps = self.render_position_multiview(
            selected_camera_elevs, selected_camera_azims)

        camera_info = [(((azim // 30) + 9) % 12) // {-20: 1, 0: 1, 20: 1, -90: 3, 90: 3}[
            elev] + {-20: 0, 0: 12, 20: 24, -90: 36, 90: 40}[elev] for azim, elev in
                       zip(selected_camera_azims, selected_camera_elevs)]
        multiviews = self.models['multiview_model'](images_prompt, normal_maps + position_maps, camera_info)

        for i in range(len(multiviews)):
            # multiviews[i] = self.models['super_model'](multiviews[i])
            bake_size = self.get_bake_render_size()
            multiviews[i] = multiviews[i].resize((bake_size, bake_size), Image.BICUBIC)

        texture, trust = self.bake_from_multiview(multiviews,
                                                 selected_camera_elevs, selected_camera_azims, selected_view_weights,
                                                 method=self.config.merge_method)

        texture = self.texture_inpaint(texture, trust.squeeze(-1).cpu().numpy())

        self.render.set_texture(texture)
        textured_mesh = self.render.save_mesh(
            metallic_factor=self.config.metallic_factor, roughness_factor=self.config.roughness_factor)

        if self.config.exact_front_projection and original_front_image is not None:
            from .utils.front_projection import project_views_onto_mesh
            textured_mesh = project_views_onto_mesh(
                textured_mesh,
                {**(views or {}), 'front': original_front_image},
                strength=self.config.front_projection_strength,
            )

        return textured_mesh
