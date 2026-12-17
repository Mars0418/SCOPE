"""UniGaze-H (unigaze_h14_joint, official HF weights) zero-shot on every MVGT head view.
Follows third_party/unigaze_official_v1/src/unigaze/predict_gaze_video.py: FAN 68 landmarks ->
6-point PnP (data/face_model.txt) -> face centre by nose -> ETH-XGaze normalisation (f=960,d=600,224) ->
model -> pitchyaw_to_vector -> R^-1 (camera frame). Skip if |normalised head pose| > 80 deg (as demo).
Deviations (documented): FAN box = MVGT head box (no S3FD detector); PnP/normalisation use the real
calibrated K on the full original image instead of the demo's dummy crop camera (f=4w), so the
de-normalised vector is already in the real camera frame (no extra look-at needed); lens distortion
(tangential only, ~1e-3) ignored as in the demo. World = R_cam^T d_cam."""
import os, sys, json, time
ROOT = '/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project'
UG = f'{ROOT}/third_party/unigaze_official_v1/src'
sys.path.insert(0, f'{UG}/unigaze_easy/src'); sys.path.insert(0, f'{UG}/unigaze'); sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault('TORCH_HOME', f'{ROOT}/third_party/unigaze_official_v1/torch_home')
import numpy as np, cv2, torch
from unigaze.models.mae_gaze import MAE_Gaze
from gazelib.gaze.gaze_utils import pitchyaw_to_vector
from gazelib.gaze.normalize import estimateHeadPose, normalize
from gazelib.label_transform import get_face_center_by_nose
from datasets.helper.image_transform import wrap_transforms
import face_alignment
from protocol import MVGT, OUT, FOLDS, load_pairs

def calib(scene, subj, filename):
    def rc(intri, extri):
        # same as official multiview/camera_utils.read_camera (K, Rodrigues(R), T)
        fi, fe = cv2.FileStorage(intri, cv2.FILE_STORAGE_READ), cv2.FileStorage(extri, cv2.FILE_STORAGE_READ)
        nn = fe.getNode('names'); names = [nn.at(i).string() for i in range(nn.size())]
        return {c: dict(K=fi.getNode(f'K_{c}').mat(), RT=np.hstack((cv2.Rodrigues(fe.getNode(f'R_{c}').mat())[0], fe.getNode(f'T_{c}').mat()))) for c in names}
    folder = MVGT / 'Data' / scene / subj
    if (folder / 'Calibration' / 'extri.yml').exists():
        return rc(str(folder / 'Calibration/intri.yml'), str(folder / 'Calibration/extri.yml'))
    fr = int(os.path.splitext(filename)[0])
    for c in sorted(p.name for p in folder.iterdir() if p.name.startswith('Calib')):
        lo, hi = map(int, c.split('_')[1].split('to'))
        if fr <= hi:
            return rc(str(folder / c / 'intri.yml'), str(folder / c / 'extri.yml'))
    raise ValueError('no calib')

def main():
    out = OUT / 'unigaze'; out.mkdir(parents=True, exist_ok=True)
    dev = 'cuda'
    model = MAE_Gaze(model_type='vit_h_14', custom_pretrained_path=None)
    model.load_unigaze_weights(f'{ROOT}/third_party/unigaze_official_v1/weights/unigaze_h14_joint.safetensors')
    model.to(dev).eval()
    fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, flip_input=False, face_detector='folder', device=dev)
    tf = wrap_transforms('basic_imagenet', image_size=224)
    fm_all = np.loadtxt(f'{UG}/unigaze/data/face_model.txt'); facePts = fm_all[[20, 23, 26, 29, 15, 19], :].reshape(6, 1, 3)
    views = []
    for s in FOLDS:
        seen = set()
        for p in load_pairs(s):
            k = (p['sample_id'], p['primary'])
            if k not in seen: seen.add(k); views.append(p)
    done = set(); path = out / 'views.jsonl'
    if path.exists():
        for l in open(path): done.add(tuple(json.loads(l)['key']))
    f = open(path, 'a'); t0 = time.time(); calc = {}
    for n, p in enumerate(views):
        key = [p['sample_id'], p['primary']]
        if tuple(key) in done: continue
        ann = json.load(open(MVGT / 'Annotations' / p['scene'] / f"{p['subject']}.json")) if (p['scene'], p['subject']) not in calc else calc[(p['scene'], p['subject'])]
        calc[(p['scene'], p['subject'])] = ann
        a = next(x for x in ann if x['filename'] == p['filename'])[p['primary']]
        x, y, w, h = a['head']; box = np.array([x, y, x + w, y + h], float)
        cams = calib(p['scene'], p['subject'], p['filename']); K = np.asarray(cams[p['primary']]['K'], float); RT = np.asarray(cams[p['primary']]['RT'], float)
        img = cv2.imread(str(MVGT / 'Data' / p['scene'] / p['subject'] / 'Images' / p['primary'] / p['filename']))
        rec = dict(key=key, status='ok')
        try:
            lm = fa.get_landmarks(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), detected_faces=[box])
            if not lm: raise RuntimeError('no_landmarks')
            lm = lm[0].astype(float)
            hr, ht = estimateHeadPose(lm[[36, 39, 42, 45, 31, 35], :].reshape(6, 1, 2), facePts, K, np.zeros((1, 5)))
            hR = cv2.Rodrigues(hr)[0]; fc, _ = get_face_center_by_nose(hR=hR, ht=ht, face_model_load=fm_all)
            if fc[2, 0] <= 0: raise RuntimeError('face_behind_camera')
            imn, R, hRn, _, _, _ = normalize(img, lm, 960, 600, (224, 224), fc, hr, ht, K, gc=None)
            hrn = np.array([np.arcsin(hRn[1, 2]), np.arctan2(hRn[0, 2], hRn[2, 2])])
            rec['head_pose_norm_deg'] = float(np.degrees(np.linalg.norm(hrn)))
            if np.linalg.norm(hrn) > 80 * np.pi / 180: raise RuntimeError('head_pose_gt_80')
            inp = tf(imn[:, :, [2, 1, 0]].copy()).float().unsqueeze(0).to(dev)
            with torch.no_grad(): py = model(inp)['pred_gaze'][0].cpu().numpy()
            dn = np.linalg.inv(R) @ pitchyaw_to_vector(py.reshape(1, 2)).reshape(3); dn /= np.linalg.norm(dn)
            rec.update(pitchyaw_norm=py.tolist(), dir_cam=dn.tolist(), dir_world=(RT[:, :3].T @ dn).tolist(), face_center_cam=fc.ravel().tolist())
        except Exception as e:
            rec['status'] = str(e)[:80]
        f.write(json.dumps(rec) + '\n'); f.flush()
        if n % 200 == 0: print(n, len(views), f'{time.time()-t0:.0f}s', rec['status'], flush=True)
    print('done', len(views))

if __name__ == '__main__': main()
