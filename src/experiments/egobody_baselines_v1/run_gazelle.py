"""Gaze-LLE (official gazelle_dinov2_vitl14_inout, local DINOv2-L) zero-shot on every EgoBody test view
with head.input_valid. Input: undistorted full RGB resized to 448x448 + 37.5 cm proxy head box (normalised,
clipped to [0,1]) -- the box is a geometric proxy, not a detector/annotated face box (documented deviation).
Output per view: argmax of the 64x64 heatmap normalised by heatmap W,H (official MVGT/Gaze-LLE convention),
and in/out probability. Resumable (views.jsonl keyed by sample_id+camera)."""
import json, sys, time
import numpy as np, torch, cv2
from PIL import Image
from protocol import ROOT, OUT
from images import undistorted, check_frame
from experiments.egobody_storage_v1.dataset import rows
from cvgte.adapters import OriginalGazelle

class DS(torch.utils.data.Dataset):
    def __init__(s, frames): s.f = frames
    def __len__(s): return len(s.f)
    def __getitem__(s, i):
        r = s.f[i]; out = []
        for c, v in r['views'].items():
            if not v['head']['input_valid']: continue
            img = cv2.cvtColor(undistorted(r, c), cv2.COLOR_BGR2RGB); H, W = img.shape[:2]
            x1, y1, x2, y2 = v['head']['bbox_undistorted_xyxy_px']
            box = [min(max(x1 / W, 0), 1), min(max(y1 / H, 0), 1), min(max(x2 / W, 0), 1), min(max(y2 / H, 0), 1)]
            out.append((r['sample_id'], c, img, box))
        return out

def main():
    out = OUT / 'gazelle'; out.mkdir(parents=True, exist_ok=True); path = out / 'views.jsonl'
    done = set()
    if path.exists():
        for l in open(path): q = json.loads(l); done.add((q['sample_id'], q['camera']))
    frames = []
    for i, r in enumerate(rows('test')):
        if i % 2000 == 0: check_frame(r)
        if any((r['sample_id'], c) not in done for c, v in r['views'].items() if v['head']['input_valid']): frames.append(r)
    print('frames to run', len(frames), flush=True)
    model = OriginalGazelle(ROOT, 'cuda')
    dl = torch.utils.data.DataLoader(DS(frames), batch_size=None, num_workers=6, collate_fn=lambda x: x)
    f = open(path, 'a'); t0 = time.time()
    for n, items in enumerate(dl):
        if not items: continue
        o, _ = model.infer([Image.fromarray(x[2]) for x in items], [x[3] for x in items])
        for k, (sid, c, img, box) in enumerate(items):
            hm = o['heatmap'][k][0].float().cpu().numpy(); h, w = hm.shape
            y, x = np.unravel_index(hm.argmax(), hm.shape)
            f.write(json.dumps(dict(sample_id=sid, camera=c, pred_uv_norm=[float(x) / w, float(y) / h],
                                    inout=float(o['inout'][k][0]), box_norm=box)) + '\n')
        if n % 500 == 0: f.flush(); print(n, len(frames), f'{time.time()-t0:.0f}s', flush=True)
    f.close(); print('done')

if __name__ == '__main__': main()
