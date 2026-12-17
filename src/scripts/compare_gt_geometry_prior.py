"""Post-training paired comparison; annotations/3D GT are evaluation-only."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from cvgte.evaluation import metrics_for
from cvgte.training import atomic_json, read_jsonl
from cvgte.preprocess import canonical_camera, undistort_pixel


ROOT = Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
SOURCES = {
    'GT-only XYZ': ROOT / 'outputs/dino_xyz_v1/evaluation/predictions_gt.jsonl',
    'XYZ + GazeLLE prior': ROOT / 'outputs/dino_xyz_prior_gt_v1/evaluation/predictions_gt.jsonl',
    '3D candidates + GT distribution': ROOT / 'outputs/dino_xyz_geometry_gt_v1/evaluation/predictions_gt.jsonl',
}


def stats(values):
    values = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if not len(values):
        return {'n': 0, 'mean': None, 'median': None, 'p95': None}
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite evaluation statistic')
    return dict(n=len(values), mean=float(values.mean()), median=float(np.median(values)),
                p95=float(np.quantile(values, .95)))


def visibility_lookup(annotation_root):
    lookup, all_labels, occlusion_coordinates = {}, Counter(), Counter()
    for path in sorted(annotation_root.glob('*/*.json')):
        for record in json.loads(path.read_text()):
            sid = '/'.join((path.parent.name, path.stem, Path(record['filename']).stem))
            for camera, view in record.items():
                if not camera.startswith('Cam'):
                    continue
                label = str(view.get('visibility', 'unknown')).lower()
                lookup[(sid, camera)] = label
                all_labels[label] += 1
                if label == 'occlusion':
                    occlusion_coordinates['has_coordinate' if len(view.get('coordinate', [])) == 2
                                          else 'missing_coordinate'] += 1
    return lookup, dict(all_labels), dict(occlusion_coordinates)


def visibility_summary(rows, lookup):
    groups = defaultdict(list)
    for row in rows:
        for view in row['views']:
            label = lookup.get((row['sample_id'], view['camera']), 'unknown')
            groups[label].append(view)
    result = {}
    for label, views in sorted(groups.items()):
        inout = [v for v in views if v.get('inout_valid')]
        positives = [v for v in inout if float(v['inout_gt']) > .5]
        result[label] = dict(
            view_labels=len(views),
            localization=stats(v.get('distance_2d') for v in views if v['distance_2d_valid']),
            mean_inside_probability=float(np.mean([v['inout_probability'] for v in inout]))
                if inout else None,
            inside_recall_at_0_5=float(np.mean([v['inout_probability'] >= .5 for v in positives]))
                if positives else None,
            positive_labels=len(positives),
            geometric_in_frame_count=int(sum(
                bool(v.get('predicted_in_front', v.get('predicted_camera_z', 0) > 0))
                and np.all(np.asarray(v['predicted_uv']) >= 0)
                and np.all(np.asarray(v['predicted_uv']) <= 1) for v in views)),
        )
    return result


def supervision_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        count = sum(v['distance_2d_valid'] for v in row['views'])
        groups['no_location' if count == 0 else 'one_view' if count == 1 else 'two_or_more'].append(row)
    return {name: metrics_for(group, 'raw_calibration_unit') for name, group in sorted(groups.items())}


def head_box_summary(rows):
    """Head-box availability, not an assertion of frontal/eye visibility."""
    views, cases = defaultdict(list), defaultdict(list)
    for row in rows:
        count = sum(bool(v['head_visible']) for v in row['views'])
        cases['zero' if count == 0 else 'one' if count == 1 else 'two_or_more'].append(row)
        for view in row['views']:
            views['available' if view['head_visible'] else 'missing'].append(view)
    return dict(
        view_localization={name: stats(v.get('distance_2d') for v in group
            if v['distance_2d_valid']) for name, group in sorted(views.items())},
        sample_groups={name: metrics_for(group, 'raw_calibration_unit')
            for name, group in sorted(cases.items())},
        note='Head annotation availability; no assertion of frontal head pose or visible eyes.',
    )


def occluded_coordinate_diagnostic(rows, annotation_root, manifest):
    """Independent raw-coordinate diagnostic; never changes primary masks."""
    coordinates = {}
    for path in sorted(annotation_root.glob('*/*.json')):
        for record in json.loads(path.read_text()):
            sid = '/'.join((path.parent.name, path.stem, Path(record['filename']).stem))
            for camera, label in record.items():
                if (camera.startswith('Cam') and str(label.get('visibility', '')).lower() == 'occlusion'
                        and len(label.get('coordinate', [])) == 2):
                    coordinates[(sid, camera)] = label['coordinate']
    inputs = {r['sample_id']: {v['camera']: v for v in r['views']} for r in manifest}
    errors, details, invalid = [], [], 0
    for row in rows:
        for view in row['views']:
            pixel = coordinates.get((row['sample_id'], view['camera']))
            if pixel is None:
                continue
            source = inputs[row['sample_id']][view['camera']]
            target = undistort_pixel([pixel], source, canonical_camera(source, 448))[0] / 448
            if not np.isfinite(target).all() or (target < 0).any() or (target > 1).any():
                invalid += 1
                continue
            distance = float(np.linalg.norm(np.asarray(view['predicted_uv']) - target))
            errors.append(distance)
            details.append(dict(sample_id=row['sample_id'], camera=view['camera'],
                gt_uv=target.tolist(), predicted_uv=view['predicted_uv'], distance_2d=distance,
                predicted_in_front=view.get('predicted_in_front', view.get('predicted_camera_z', 0) > 0)))
    return dict(localization=stats(errors), invalid_raw_coordinates=invalid, views=details,
                note='Raw annotated occluded coordinates, excluded by locked primary masks; evaluation only.')


def validate_pairing(models):
    baseline = next(iter(models.values()))
    baseline_ids = {r['sample_id'] for r in baseline}
    if len(baseline_ids) != len(baseline):
        raise ValueError('Duplicated baseline sample IDs')
    reference = {r['sample_id']: r for r in baseline}
    for name, rows in models.items():
        if {r['sample_id'] for r in rows} != baseline_ids or len(rows) != len(baseline):
            raise ValueError('Test IDs differ: ' + name)
        for row in rows:
            ref = reference[row['sample_id']]
            a = {v['camera']: v for v in row['views']}
            b = {v['camera']: v for v in ref['views']}
            if len(a) != len(row['views']) or len(b) != len(ref['views']):
                raise ValueError('Duplicated test camera')
            if set(a) != set(b):
                raise ValueError('Test camera set differs: ' + name)
            for camera in a:
                for field in ('distance_2d_valid', 'inout_valid', 'inout_gt', 'head_visible'):
                    if a[camera][field] != b[camera][field]:
                        raise ValueError(f'Evaluation mask/label differs: {name}/{row["sample_id"]}/{camera}/{field}')
                if a[camera]['distance_2d_valid']:
                    np.testing.assert_allclose(a[camera]['gt_uv'], b[camera]['gt_uv'], atol=1e-7)
            if row.get('target_gt_valid') != ref.get('target_gt_valid'):
                raise ValueError('3D evaluation mask differs')
            if row.get('target_gt_valid'):
                np.testing.assert_allclose(row['target_gt_xyz'], ref['target_gt_xyz'], atol=1e-7)


def number(value):
    return 'NA' if value is None else f'{value:.5f}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/gt_geometry_prior_comparison_v1')
    parser.add_argument('--annotations', type=Path, default=ROOT.parent / 'mvgt/Annotations')
    parser.add_argument('--allow-incomplete', action='store_true')
    args = parser.parse_args()
    missing = [str(path) for path in SOURCES.values() if not path.exists()]
    if missing and not args.allow_incomplete:
        raise FileNotFoundError('Wait for both new experiments to complete: ' + str(missing))
    models = {name: read_jsonl(path) for name, path in SOURCES.items() if path.exists()}
    validate_pairing(models)
    lookup, all_labels, occlusion_coordinates = visibility_lookup(args.annotations)
    manifest = read_jsonl(ROOT / 'outputs/dino_xyz_v1/manifest.jsonl')
    result = dict(
        status='complete' if not missing else 'partial',
        test_scene='Kitchen', coordinate_unit='raw_calibration_unit',
        missing_predictions=missing, annotation_counts=all_labels,
        occlusion_coordinates=occlusion_coordinates,
        notes=[
            'All models use identical test IDs, camera labels, valid 2D masks and valid 3D masks.',
            'GT visibility and 3D eye/target are read by this post-training evaluation only.',
            'Occlusion is inside; missing 2D coordinates are not imputed.',
            'Locked primary localization masks exclude all Occlusion; raw labelled occlusion is a separate diagnostic.',
            'A prior-only increment is contrasted with a whole geometry strategy, not an isolated geometry ablation.',
            'Single Kitchen fold and one seed; no unit conversion or claim of four-fold reproduction.',
        ],
        models={},
    )
    for name, rows in models.items():
        result['models'][name] = dict(
            overall=metrics_for(rows, 'raw_calibration_unit'),
            visibility=visibility_summary(rows, lookup),
            occluded_coordinate_diagnostic=occluded_coordinate_diagnostic(rows, args.annotations, manifest),
            location_supervision=supervision_summary(rows),
            head_box_availability=head_box_summary(rows),
            prediction_file=str(SOURCES[name]),
            prediction_sha256=hashlib.sha256(SOURCES[name].read_bytes()).hexdigest(),
        )
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / 'comparison.json', result)
    text = ['# GT-only 两路改进：配对评价', '',
            '状态：' + result['status'], '',
            '| 模型 | 3D 距离（原单位） | 2D 归一化距离 | 角度（度） | in/out AP |',
            '|---|---:|---:|---:|---:|']
    for name, model in result['models'].items():
        m = model['overall']
        text.append('| ' + ' | '.join([
            name, number(m['distance_3d']['mean']), number(m['distance_2d_normalized']['mean']),
            number(m['angle_degrees_using_evaluation_gt_eye']['mean']), number(m['inout_ap'])]) + ' |')
    text += ['', '## 可见与遮挡定位', '',
             '主指标沿用旧定位有效性；遮挡一列单独使用原始有坐标的标注，仅作额外诊断。', '',
             '| 模型 | 可见：有 2D GT 数量 / 平均误差 | 遮挡额外诊断：数量 / 平均误差 |',
             '|---|---:|---:|']
    for name, model in result['models'].items():
        vis = model['visibility']
        cells = []
        for s in (vis.get('true', {}).get('localization', stats([])),
                  model['occluded_coordinate_diagnostic']['localization']):
            cells.append(str(s['n']) + ' / ' + number(s['mean']))
        text.append('| ' + ' | '.join([name] + cells) + ' |')
    text += ['', '## 头框是否可用', '',
             '仅表示标注头框是否存在，不表示正面头部或眼睛清晰程度。误差是有效视角的归一化二维距离。', '',
             '| 模型 | 有头框：数量 / 误差 | 无头框：数量 / 误差 |',
             '|---|---:|---:|---:|']
    for name, model in result['models'].items():
        groups = model['head_box_availability']['view_localization']
        cells = [str(groups.get(key, stats([]))['n']) + ' / ' + number(
            groups.get(key, stats([]))['mean']) for key in ('available', 'missing')]
        text.append('| ' + ' | '.join([name] + cells) + ' |')
    text += ['', '## 定位标签可用视角数', '',
             '按共同测试 GT 分组，只做评价；不作为模型输入或训练筛选依据。', '',
             '| 模型 | 组别 | 样本数 | 3D原单位距离 | 2D误差 |',
             '|---|---|---:|---:|---:|']
    for name, model in result['models'].items():
        for group, metric in model['location_supervision'].items():
            text.append('| ' + ' | '.join([name, group, str(metric['predicted_samples']),
                number(metric['distance_3d']['mean']),
                number(metric['distance_2d_normalized']['mean'])]) + ' |')
    text += ['', '## 边界', ''] + ['- ' + note for note in result['notes']]
    if missing:
        text += ['', '## 尚未生成的预测', ''] + ['- ' + path for path in missing]
    (args.output / 'comparison.md').write_text('\n'.join(text) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
