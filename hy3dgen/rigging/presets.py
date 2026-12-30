# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.

"""Standard skeleton naming presets (Mixamo, Unity, Standard 54/24) and bilateral symmetrization."""

import numpy as np

SKELETON_PRESETS = {
    'mixamo': {
        'label': 'Mixamo (54 Joints, 5-Finger)',
        'include_fingers': True,
    },
    'unity': {
        'label': 'Unity Humanoid (54 Joints, 5-Finger)',
        'include_fingers': True,
    },
    'standard_54': {
        'label': 'Standard Humanoid (54 Joints, 5-Finger)',
        'include_fingers': True,
    },
    'standard_24': {
        'label': 'Lite Humanoid (24 Joints, Fast)',
        'include_fingers': False,
    },
}

_MIXAMO_MAP = {
    'Hips': 'mixamorig:Hips',
    'Spine': 'mixamorig:Spine',
    'Chest': 'mixamorig:Spine2',
    'Neck': 'mixamorig:Neck',
    'Head': 'mixamorig:Head',
    'Head_end': 'mixamorig:HeadTop_End',
    'L_Shoulder': 'mixamorig:LeftShoulder',
    'L_UpperArm': 'mixamorig:LeftArm',
    'L_LowerArm': 'mixamorig:LeftForeArm',
    'L_Hand': 'mixamorig:LeftHand',
    'L_Hand_end': 'mixamorig:LeftHandMiddle4',
    'R_Shoulder': 'mixamorig:RightShoulder',
    'R_UpperArm': 'mixamorig:RightArm',
    'R_LowerArm': 'mixamorig:RightForeArm',
    'R_Hand': 'mixamorig:RightHand',
    'R_Hand_end': 'mixamorig:RightHandMiddle4',
    'L_UpperLeg': 'mixamorig:LeftUpLeg',
    'L_LowerLeg': 'mixamorig:LeftLeg',
    'L_Foot': 'mixamorig:LeftFoot',
    'L_Toe_end': 'mixamorig:LeftToe_End',
    'R_UpperLeg': 'mixamorig:RightUpLeg',
    'R_LowerLeg': 'mixamorig:RightLeg',
    'R_Foot': 'mixamorig:RightFoot',
    'R_Toe_end': 'mixamorig:RightToe_End',
}
for _side, _m_side in (('L', 'Left'), ('R', 'Right')):
    for _fn in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
        _MIXAMO_MAP[f'{_side}_{_fn}_1'] = f'mixamorig:{_m_side}Hand{_fn}1'
        _MIXAMO_MAP[f'{_side}_{_fn}_2'] = f'mixamorig:{_m_side}Hand{_fn}2'
        _MIXAMO_MAP[f'{_side}_{_fn}_end'] = f'mixamorig:{_m_side}Hand{_fn}3'

_UNITY_MAP = {
    'Hips': 'Hips',
    'Spine': 'Spine',
    'Chest': 'Chest',
    'Neck': 'Neck',
    'Head': 'Head',
    'Head_end': 'Head_End',
    'L_Shoulder': 'LeftShoulder',
    'L_UpperArm': 'LeftUpperArm',
    'L_LowerArm': 'LeftLowerArm',
    'L_Hand': 'LeftHand',
    'L_Hand_end': 'LeftHand_End',
    'R_Shoulder': 'RightShoulder',
    'R_UpperArm': 'RightUpperArm',
    'R_LowerArm': 'RightLowerArm',
    'R_Hand': 'RightHand',
    'R_Hand_end': 'RightHand_End',
    'L_UpperLeg': 'LeftUpperLeg',
    'L_LowerLeg': 'LeftLowerLeg',
    'L_Foot': 'LeftFoot',
    'L_Toe_end': 'LeftToes',
    'R_UpperLeg': 'RightUpperLeg',
    'R_LowerLeg': 'RightLowerLeg',
    'R_Foot': 'RightFoot',
    'R_Toe_end': 'RightToes',
}
for _side, _u_side in (('L', 'Left'), ('R', 'Right')):
    for _fn in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
        _UNITY_MAP[f'{_side}_{_fn}_1'] = f'{_u_side}{_fn}Proximal'
        _UNITY_MAP[f'{_side}_{_fn}_2'] = f'{_u_side}{_fn}Intermediate'
        _UNITY_MAP[f'{_side}_{_fn}_end'] = f'{_u_side}{_fn}Distal'

PRESET_MAPS = {
    'mixamo': _MIXAMO_MAP,
    'unity': _UNITY_MAP,
}


def symmetrize_skeleton(skeleton):
    """Enforce bilateral mirror symmetry across the torso centerline for L_/R_ joint pairs."""
    if skeleton.rig_type != 'humanoid':
        return skeleton
    lat = int(skeleton.meta.get('lateral_axis', 0))
    dep = 2 if lat == 0 else 0
    up = 1
    name_to_idx = {n: i for i, n in enumerate(skeleton.names)}
    if 'Hips' not in name_to_idx:
        return skeleton
    # the centre line comes from all limb pairs: a single displaced joint must not shift the whole body
    mids = [0.5 * (skeleton.positions[i, lat] + skeleton.positions[name_to_idx['R_' + n[2:]], lat])
            for n, i in name_to_idx.items() if n.startswith('L_') and 'R_' + n[2:] in name_to_idx]
    c_lat = float(np.median(mids)) if mids else float(skeleton.positions[name_to_idx['Hips'], lat])
    for name in skeleton.names:
        if not name.startswith('L_'):
            continue
        rname = 'R_' + name[2:]
        if rname not in name_to_idx:
            continue
        il, ir = name_to_idx[name], name_to_idx[rname]
        pl, pr = skeleton.positions[il], skeleton.positions[ir]
        # Average height, depth, and lateral offset magnitude from centerline
        y_avg = 0.5 * (pl[up] + pr[up])
        z_avg = 0.5 * (pl[dep] + pr[dep])
        off_avg = 0.5 * (abs(pl[lat] - c_lat) + abs(pr[lat] - c_lat))
        sgn_l = 1.0 if pl[lat] >= c_lat else -1.0
        skeleton.positions[il, lat] = c_lat + sgn_l * off_avg
        skeleton.positions[il, up] = y_avg
        skeleton.positions[il, dep] = z_avg
        skeleton.positions[ir, lat] = c_lat - sgn_l * off_avg
        skeleton.positions[ir, up] = y_avg
        skeleton.positions[ir, dep] = z_avg
    return skeleton


def apply_skeleton_preset(skeleton, preset: str):
    """Rename joints of a humanoid skeleton in place according to ``preset``."""
    if preset not in PRESET_MAPS:
        skeleton.meta['preset'] = preset
        return skeleton
    mapping = PRESET_MAPS[preset]
    skeleton.names = [mapping.get(n, n) for n in skeleton.names]
    skeleton.meta['preset'] = preset
    return skeleton
