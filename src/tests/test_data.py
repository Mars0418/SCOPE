import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from cvgte.data import audit, index_release


@unittest.skipUnless(importlib.util.find_spec('cv2'), 'OpenCV required for calibration fixture')
class DataIndexTests(unittest.TestCase):
    def test_release_gt_separation_units_calibration_and_split(self):
        import cv2
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'release'
            for scene in ['kitchen', 'commons', 'unknown']:
                for subject in ['p1', 'p2']:
                    data = root / 'Data' / scene / subject
                    calib = data / 'Calibration'; calib.mkdir(parents=True)
                    K = np.array([[100., 0, 50], [0, 100, 50], [0, 0, 1]])
                    with_data = {}
                    for filename in ['intri.yml', 'extri.yml']:
                        fs = cv2.FileStorage(str(calib / filename), cv2.FILE_STORAGE_WRITE)
                        for i, cam in enumerate(['Cam1', 'Cam2']):
                            if filename == 'intri.yml':
                                fs.write(f'K_{cam}', K); fs.write(f'dist_{cam}', np.zeros(5))
                            else:
                                fs.write(f'R_{cam}', np.eye(3) if i else np.zeros((3, 1)))
                                fs.write(f'T_{cam}', np.array([[i * -1000.], [0], [0]]))
                        fs.release()
                    for cam in ['Cam1', 'Cam2']:
                        path = data / 'Images' / cam / '0001.jpg'; path.parent.mkdir(parents=True)
                        Image.new('RGB', (100, 100)).save(path)
                        with_data[cam] = {'head': [10, 20, 30, 40], 'coordinate': [50, 50] if cam == 'Cam1' else [], 'visibility': 'true' if cam == 'Cam1' else 'occlusion', 'eye': [[20, 30, 2.]]}
                    annotation = root / 'Annotations_facevis' / scene / f'{subject}.json'; annotation.parent.mkdir(parents=True, exist_ok=True)
                    annotation.write_text(json.dumps([{'filename': '0001.jpg', **with_data}]))
                    tri = annotation.parent / 'triangulate_3d' / f'{subject}.json'; tri.parent.mkdir(exist_ok=True)
                    tri.write_text(json.dumps([{'filename': '0001', 'eye': [0, 0, 1000], 'target': [0, 0, 2000], 'eye_err': 1., 'target_err': 1.}]))
            config = {'dataset_units_to_m': .001, 'train_scenes': ['commons'], 'test_scene': 'kitchen', 'seed': 42, 'validation_fraction': .1}
            out = Path(tmp) / 'index'
            result = index_release(root, out, config)
            self.assertEqual(result['split_counts'], {'train': 1, 'val': 1, 'test': 2})
            records = [json.loads(line) for line in (out / 'inputs.jsonl').read_text().splitlines()]
            self.assertEqual(len(records), 4)
            for row in records:
                self.assertNotIn('target', row)
                self.assertNotIn('gaze_xy_px', str(row))
                self.assertNotIn('eye', str(row))
                self.assertEqual(row['views'][0]['head_bbox_xyxy'], [10, 20, 40, 60])
                self.assertEqual(row['views'][1]['RT'][0][3], -1.)
            labels = [json.loads(line) for line in (out / 'evaluation_only.jsonl').read_text().splitlines()]
            self.assertEqual(labels[0]['target_3d']['xyz_m'], [0., 0., 2.])
            self.assertTrue(labels[0]['views'][1]['in_frame_label'])
            self.assertFalse(labels[0]['views'][1]['distance_2d_valid'])
            self.assertEqual(audit(root)['images'], 12)
            config['dataset_units_to_m'] = None
            with self.assertRaisesRegex(ValueError, 'units_to_m is unset'):
                index_release(root, out, config)


if __name__ == '__main__':
    unittest.main()
