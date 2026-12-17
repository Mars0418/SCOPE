"""Official MVGT released multiview checkpoint, evaluated with the official loop of eval_multiview_condition.py
(same dataset class, args defaults of eval_multiview.sh: transformer, bs40, 512x384). Additionally dumps
per-pair records and re-aggregates with the shared evaluator (protocol.py); both must agree."""
import sys, os, json, argparse, hashlib
OFF = '/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/third_party/mvgt_official_v1/src'
sys.path.insert(0, OFF); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
from torch.utils.data import DataLoader
from data.dataset_multiview import Gaze_Dataset_Multiview_CrossScene
from model.model_transformer import Transformer_fov_cat
from utils.evaluation import euclid_dist, ap, metric_avg_best, compute_angular_error
from protocol import OUT, load_pairs, grouped, angle_deg

BASE = str(OUT / 'mvgt_root')
W = '/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project/third_party/mvgt_official_v1/weights/multiview_ckpts'

def load_strict(model, path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    sd = ck.get('state_dict', ck.get('model', ck)); sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    md = model.state_dict()
    missing = [k for k in md if k not in sd or sd[k].shape != md[k].shape]
    extra = [k for k in sd if k not in md]
    assert not missing, f'missing/mismatched {len(missing)}: {missing[:5]}'
    model.load_state_dict({k: sd[k] for k in md}, strict=True)
    return dict(n=len(md), extra_ckpt_keys=len(extra))

def run(scene, bs, workers):
    out = OUT / 'mvgt_official' / scene; out.mkdir(parents=True, exist_ok=True)
    ds = Gaze_Dataset_Multiview_CrossScene(BASE, [512, 384], (224, 224), (64, 64), eval_scene=scene, test=True, adapt=False)
    pairs = load_pairs(scene)
    assert len(ds) == len(pairs)
    for k, p in enumerate(pairs):
        sc, sj, c1, c2, fn = ds.input_list[k]
        assert (sc, sj, c1, c2, fn) == (p['scene'], p['subject'], p['primary'], p['reference'], p['filename']) and ds.img_index[k] == p['main_id']
    model = Transformer_fov_cat(1e-4, image_size=[512, 384], alpha=10.0, beta=0.05, dir_weight=0.1, fov_thres=0.9,
        use_var=True, hm_size=(64, 64), sample_num=48, use_epi_attn=True, sim_type='softmax', use_select=True)
    info = load_strict(model, f'{W}/{scene}.ckpt'); model.cuda().eval()
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers)
    dist_all, ang_all, vis_all, visgt_all, ho, vo, mains, vec_cam = [], [], [], [], [], [], [], []
    with torch.no_grad():
        for batch in loader:
            img, head_img, head_mask, depth, gaze_heatmap, visib, gaze_coords, gtvec_3d, head_valid, eye_loc, head_coords, intri, RT = batch['data']
            fund = batch['fund_mat'].cuda(); bsz, nv = img.size()[:2]
            t = [x.cuda() for x in (img, head_img, head_mask, depth, eye_loc, head_coords, intri, RT)]
            hm_pred, vis_pred, fov_hm, gaze_vec, gaze_var, gt_vec = model((*t, fund, gaze_coords.cuda(), head_valid.cuda()))
            gc = gaze_coords[:, 0].numpy(); h_o, v_o = head_valid[:, 1], visib[:, 1]
            vis0, hv0 = visib[:, 0].clone(), head_valid[:, 0]
            valid = (vis0 == 1) & (hv0 == 1)
            hm = hm_pred.squeeze(1).view(bsz, nv, *hm_pred.size()[-2:])[:, 0]
            vp = torch.sigmoid(vis_pred.view(bsz, nv)[:, 0]); vp[hv0 != 1] = -1
            vis0[vis0 == 2] = 1
            dist_all += euclid_dist(hm.cpu().numpy(), gc, valid.numpy(), with_holder=True)
            g3 = gtvec_3d[:, 0]; gv = gaze_vec.view(-1, nv, 3)[:, 0].cpu()
            vm = ~((g3[:, 0] == 0) & (g3[:, 1] == 0)) & hv0.bool()
            a = torch.ones(bsz) * -1; e = compute_angular_error(gv, g3, spherical=False); a[vm] = e[vm]
            ang_all += a.tolist(); vis_all += vp.cpu().tolist(); visgt_all += vis0.tolist()
            ho += h_o.tolist(); vo += v_o.tolist(); mains += batch['main_id'].tolist(); vec_cam += gv.tolist()
    # official aggregation (verbatim logic of eval_multiview_condition.py)
    dist_all, vis_all, visgt_all, ang_all = map(np.array, (dist_all, vis_all, visgt_all, ang_all))
    ho, vo, mains = np.array(ho), np.array(vo), np.array(mains)
    gm, im, am = dist_all != -1, vis_all != -1, ang_all != -1
    official = {}
    for hq in [0, 1]:
        for vq in [0, 1]:
            mg = (ho[gm] == hq) & (vo[gm] == vq); mi = (ho[im] == hq) & (vo[im] == vq); ma = (ho[am] == hq) & (vo[am] == vq)
            da, _, _ = metric_avg_best(dist_all[gm][mg], mains[gm][mg], is_dist=True)
            va, _, vg = metric_avg_best(vis_all[im][mi], mains[im][mi], gt_list=visgt_all[im][mi], is_ap=True)
            aa, _, _ = metric_avg_best(ang_all[am][ma], mains[am][ma], is_dist=True)
            official[f'h{hq}_t{vq}'] = dict(dist=float(np.mean(da)) if da else None, ap=float(ap(va, vg)) if va else None,
                                            ang=float(np.mean(aa)) if aa else None, n_dist=len(da), n_ap=len(va), n_ang=len(aa))
    # per-pair dump + shared evaluator
    with open(out / 'pairs_pred.jsonl', 'w') as f:
        for k in range(len(pairs)):
            f.write(json.dumps(dict(k=k, main_id=int(mains[k]), dist=float(dist_all[k]), inout=float(vis_all[k]),
                                    ang=float(ang_all[k]), vec_cam1=vec_cam[k])) + '\n')
    nz = lambda x: None if x == -1 else float(x)
    shared = dict(dist=grouped(pairs, [nz(x) for x in dist_all], 'dist'), ap=grouped(pairs, [nz(x) for x in vis_all], 'ap'),
                  angle=grouped(pairs, [nz(x) for x in ang_all], 'angle'))
    res = dict(scene=scene, weights=f'{W}/{scene}.ckpt', weights_sha256=hashlib.sha256(open(f'{W}/{scene}.ckpt', 'rb').read()).hexdigest(),
               load=info, official=official, shared=shared)
    json.dump(res, open(out / 'result.json', 'w'), indent=1); print(json.dumps(official, indent=1))

if __name__ == '__main__':
    ap_ = argparse.ArgumentParser(); ap_.add_argument('--scene', required=True); ap_.add_argument('--bs', type=int, default=40); ap_.add_argument('--workers', type=int, default=4)
    a = ap_.parse_args(); run(a.scene, a.bs, a.workers)
