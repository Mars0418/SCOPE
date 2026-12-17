"""UniGaze-H (unigaze_h14_joint) zero-shot on every EgoBody test view with head.input_valid; same pipeline as
src/experiments/mvgt_baselines_v1/run_unigaze.py: FAN 68 landmarks inside the 37.5 cm proxy head box (no S3FD),
6-point PnP with the real undistorted K, ETH-XGaze normalisation (960/600/224), skip |normalised head pose|>80 deg
(as the official demo). Sign: gaze = -R^-1 pitchyaw_to_vector(pred) (official demo drawing convention).
World = R_cam->master @ d_cam. The wearer wears a HoloLens over the eyes: expected low coverage/accuracy."""
import os, sys, json, time
ROOT = '/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project'
UG = f'{ROOT}/third_party/unigaze_official_v1/src'
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, f'{ROOT}/src')
from protocol import OUT
from images import undistorted, cam, check_frame
from experiments.egobody_storage_v1.dataset import rows
sys.path.insert(0, f'{UG}/unigaze_easy/src'); sys.path.insert(0, f'{UG}/unigaze')
os.environ.setdefault('TORCH_HOME', f'{ROOT}/third_party/unigaze_official_v1/torch_home')
import numpy as np, cv2, torch
from unigaze.models.mae_gaze import MAE_Gaze
from gazelib.gaze.gaze_utils import pitchyaw_to_vector
from gazelib.gaze.normalize import estimateHeadPose, normalize
from gazelib.label_transform import get_face_center_by_nose
from datasets.helper.image_transform import wrap_transforms
import face_alignment

def main():
    out = OUT / 'unigaze'; out.mkdir(parents=True, exist_ok=True); path = out / 'views.jsonl'
    done = set()
    if path.exists():
        for l in open(path): done.add(tuple(json.loads(l)['key']))
    model = MAE_Gaze(model_type='vit_h_14', custom_pretrained_path=None)
    model.load_unigaze_weights(f'{ROOT}/third_party/unigaze_official_v1/weights/unigaze_h14_joint.safetensors'); model.cuda().eval()
    fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, flip_input=False, face_detector='folder', device='cuda')
    tf = wrap_transforms('basic_imagenet', image_size=224)
    fm = np.loadtxt(f'{UG}/unigaze/data/face_model.txt'); facePts = fm[[20, 23, 26, 29, 15, 19], :].reshape(6, 1, 3)
    f = open(path, 'a'); t0 = time.time(); n = 0
    for i, r in enumerate(rows('test')):
        if i % 2000 == 0: check_frame(r)
        for c, v in r['views'].items():
            key = [r['sample_id'], c]
            if not v['head']['input_valid'] or tuple(key) in done: continue
            K, _, T = cam(r['recording'], c); img = undistorted(r, c)
            box = np.asarray(v['head']['bbox_undistorted_xyxy_px'], float)
            rec = dict(key=key, status='ok')
            try:
                lm = fa.get_landmarks(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), detected_faces=[box])
                if not lm: raise RuntimeError('no_landmarks')
                lm = lm[0].astype(float)
                hr, ht = estimateHeadPose(lm[[36, 39, 42, 45, 31, 35], :].reshape(6, 1, 2), facePts, K, np.zeros((1, 5)))
                fc, _ = get_face_center_by_nose(hR=cv2.Rodrigues(hr)[0], ht=ht, face_model_load=fm)
                if fc[2, 0] <= 0: raise RuntimeError('face_behind_camera')
                imn, R, hRn, _, _, _ = normalize(img, lm, 960, 600, (224, 224), fc, hr, ht, K, gc=None)
                hrn = np.array([np.arcsin(hRn[1, 2]), np.arctan2(hRn[0, 2], hRn[2, 2])])
                rec['head_pose_norm_deg'] = float(np.degrees(np.linalg.norm(hrn)))
                if np.linalg.norm(hrn) > 80 * np.pi / 180: raise RuntimeError('head_pose_gt_80')
                with torch.no_grad(): py = model(tf(imn[:, :, [2, 1, 0]].copy()).float().unsqueeze(0).cuda())['pred_gaze'][0].cpu().numpy()
                dn = -(np.linalg.inv(R) @ pitchyaw_to_vector(py.reshape(1, 2)).reshape(3)); dn /= np.linalg.norm(dn)
                rec.update(dir_cam=dn.tolist(), dir_world=(T[:3, :3] @ dn).tolist())
            except Exception as e:
                rec['status'] = str(e)[:80]
            f.write(json.dumps(rec) + '\n'); n += 1
            if n % 2000 == 0: f.flush(); print(n, f'{time.time()-t0:.0f}s', rec['status'], flush=True)
    f.close(); print('done', n)

if __name__ == '__main__': main()
