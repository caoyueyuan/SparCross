"""Convert one raw OPV2V or V2V4Real split to LiDAR-only CoSense annotations."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from sparsecross.dataset.box_conversion import opv2v_pose_to_cosense, project_world_objects, x1_to_x2
from sparsecross.ops.utils import points_in_boxes_cpu
from sparsecross.utils.pclib import load_pcd


class AnnotationLoader(yaml.SafeLoader):
    """Decode the numeric array tags present in V2V4Real pose annotations."""


def numeric_dtype(loader, node):
    fields = loader.construct_mapping(node, deep=True)
    dtype = np.dtype(fields['args'][0])
    if dtype.kind not in 'fiu':
        raise ValueError('expected numeric pose data')
    return dtype.newbyteorder(fields['state'][1])


def numeric_array(loader, node):
    _, shape, dtype, fortran, raw = loader.construct_mapping(node, deep=True)['state']
    return np.frombuffer(raw, dtype=dtype).reshape(shape, order='F' if fortran else 'C').copy()


def numeric_scalar(loader, node):
    dtype, raw = loader.construct_sequence(node, deep=True)
    return np.frombuffer(raw, dtype=dtype, count=1)[0].item()


for tag, constructor in {
    'python/tuple': lambda loader, node: loader.construct_sequence(node, deep=True),
    'python/name:numpy.ndarray': lambda loader, node: None,
    'python/object/apply:numpy.dtype': numeric_dtype,
    'python/object/apply:numpy.core.multiarray._reconstruct': numeric_array,
    'python/object/apply:numpy.core.multiarray.scalar': numeric_scalar,
}.items():
    AnnotationLoader.add_constructor('tag:yaml.org,2002:' + tag, constructor)


def boxes_in_frame(vehicles, reference, order):
    projected = {}
    project_world_objects(vehicles, projected, reference, order)
    boxes = {}
    for object_id, obj in projected.items():
        row = obj['coord'][0]
        if order == 'hwl':
            row = row[[0, 1, 2, 5, 4, 3, 6]]
        boxes[int(obj['ass_id'] if obj['ass_id'] != -1 else object_id)] = (
            row.tolist(), obj['velo'])
    return boxes


def record(object_id, box):
    return [object_id, 0, *box[:6], 0., 0., box[6]]


def convert_frame(scene, agents, frame, simulation, extension):
    order = 'lwh' if simulation else 'hwl'
    ego_pose = None
    observations, global_boxes, counts = {}, {}, {}
    for agent in agents:
        params = yaml.load((scene / agent / (frame + '.yaml')).read_text(), Loader=AnnotationLoader)
        pose = params['lidar_pose']
        if ego_pose is None:
            ego_pose = pose
        local_ref = pose if simulation else [0.] * 6
        global_ref = ego_pose if simulation else x1_to_x2(pose, ego_pose)
        local = boxes_in_frame(params['vehicles'], local_ref, order)
        global_view = boxes_in_frame(params['vehicles'], global_ref, order)
        relative = Path(scene.name) / agent / (frame + '.' + extension)
        points = load_pcd(str(scene.parent / relative))['xyz']
        num_pts = (points_in_boxes_cpu(points, np.asarray([v[0] for v in local.values()]))
                   .sum(axis=1).tolist()) if local else []
        for (key, value), count in zip(global_view.items(), num_pts):
            global_boxes.setdefault(key, value)
            counts[key] = counts.get(key, 0) + int(count)
        lidar_pose = opv2v_pose_to_cosense(pose)
        entry = dict(type='cav', pose=opv2v_pose_to_cosense(params['true_ego_pos']), time=None,
                     lidar={'0': dict(pose=lidar_pose, time=None, filename=str(relative))}, camera={},
                     gt_boxes=[record(k, v[0]) for k, v in local.items()], num_pts=num_pts)
        if local and all(v[1] is not None for v in local.values()):
            entry['velos'] = [v[1].tolist() for v in local.values()]
        observations[agent] = entry
    keys = list(set(global_boxes))
    meta = dict(ego_id=agents[0], ego_lidar_pose=opv2v_pose_to_cosense(ego_pose),
                bbx_center_global=[record(k, global_boxes[k][0]) for k in keys],
                num_pts=[counts[k] for k in keys])
    if global_boxes and all(v[1] is not None for v in global_boxes.values()):
        meta['bbx_velo_global'] = [global_boxes[k][1].tolist() for k in keys]
    return dict(agents=observations, meta=meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['opv2v', 'v2v4real'])
    parser.add_argument('split', choices=['train', 'validate', 'test'])
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--meta', required=True, type=Path, help='new directory for this split')
    parser.add_argument('--extension', choices=['pcd', 'bin'], default='pcd')
    args = parser.parse_args()
    scenes = sorted(p for p in (args.data / args.split).iterdir() if p.is_dir())
    if not scenes:
        parser.error('split contains no scenario directories')
    args.meta.mkdir(parents=True, exist_ok=False)
    for scene in scenes:
        agents = sorted(p.name for p in scene.iterdir() if p.is_dir())
        clouds = sorted((scene / agents[0]).glob('*.' + args.extension))
        if not clouds:
            raise ValueError(f'no {args.extension} point clouds in {scene / agents[0]}')
        result = {p.stem: convert_frame(scene, agents, p.stem, args.dataset == 'opv2v', args.extension)
                  for p in clouds}
        (args.meta / (scene.name + '.json')).write_text(json.dumps(result))
        print(scene.name, len(result), flush=True)
    (args.meta / (args.split + '.txt')).write_text(''.join(s.name + '\n' for s in scenes))


if __name__ == '__main__':
    main()
