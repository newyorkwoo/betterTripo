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

import trimesh
import xatlas


def mesh_uv_wrap(mesh, texture_size=None, padding=None, face_detail=0.0):
    """UV-unwrap with xatlas.

    When ``texture_size`` is given the charts are packed for that atlas resolution
    (e.g. 8192 for 8K) with a gutter of ``padding`` texels, so texels are not wasted
    and neighbouring charts do not bleed into each other after mip-mapping.
    ``face_detail`` > 0 gives a character's face up to (1 + face_detail) times the texel density.
    """
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)

    if len(mesh.faces) > 500000000:
        raise ValueError("The mesh has more than 500,000,000 faces, which is not supported.")

    shape = mesh.vertices
    if face_detail > 0:
        from ...face_focus import face_region, focus
        region = face_region(mesh.vertices, mesh.faces)
        if region is not None:
            shape = focus(mesh.vertices, region, face_detail)

    if texture_size is None:
        vmapping, indices, uvs = xatlas.parametrize(shape, mesh.faces)
    else:
        atlas = xatlas.Atlas()
        atlas.add_mesh(shape, mesh.faces)
        chart_options = xatlas.ChartOptions()
        pack_options = xatlas.PackOptions()
        pack_options.resolution = int(texture_size)
        pack_options.padding = int(padding if padding is not None else max(2, texture_size // 1024))
        pack_options.bilinear = True
        pack_options.blockAlign = True
        atlas.generate(chart_options, pack_options)
        vmapping, indices, uvs = atlas[0]

    mesh.vertices = mesh.vertices[vmapping]
    mesh.faces = indices
    mesh.visual.uv = uvs

    return mesh
