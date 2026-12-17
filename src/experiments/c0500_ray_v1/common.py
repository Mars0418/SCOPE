"""C0500 step 1+2 (2x2): candidate pool {all surface, eye-visible surface only} x candidate self-attention {off, on}.
Eyes: dataset eyes everywhere (MVGT triangulated E_ref, GFIE annotation eye) for input, candidates, loss and evaluation."""
from pathlib import Path
import json,hashlib,datetime
import os
ROOT=Path(os.environ.get('SCOPE_PROJECT_ROOT', '/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project'))
OUT=ROOT/'outputs/c0500_ray_v1'
FOLDS=['Commons','Kitchen','Lab','Shop']
BUDGET=400
VISIBILITY=dict(cone_deg=1.0,margin_scale_fraction=.02,occluder_rank=3)
# pool: 'all' = every reconstructed surface point in the radial interval (as C0400);
#       'visible' = only points that are the first visible surface from the eye (points behind it dropped).
VARIANTS={
 'R0':dict(pool='all',self_attention=False),
 'R1':dict(pool='all',self_attention=True),
 'R2':dict(pool='visible',self_attention=False),
 'R3':dict(pool='visible',self_attention=True),
 # batch 2 (R2/R3 cancelled before training, superseded): ray-angle sampling, first visible hit, head region removed
 'R4':dict(pool='ray',self_attention=False,hard_visibility=False),
 'R5':dict(pool='ray',self_attention=True,hard_visibility=False),
 'R6':dict(pool='ray',self_attention=False,hard_visibility=True),
 'R7':dict(pool='ray',self_attention=True,hard_visibility=True),
 # 2026-11-06: R7 improved with ramp visibility and 3x3 deepest-surface edge correction.
 'R7r':dict(pool='ray',self_attention=True,hard_visibility=True,visibility_ramp=(.01,.05),visibility_edge=True),
 # 2026-11-07 (Mars): R7 without the two person-candidate interaction rounds (ablation of the main model R7)
 'R7_noint':dict(pool='ray',self_attention=True,hard_visibility=True,interaction=False),
 # 2026-11-07 (Mars): R7 with occlusion off (all view weights 1) -- same config as R7r_noocc (R7/R7r differ only in occlusion)
 'R7_noocc':dict(pool='ray',self_attention=True,hard_visibility=False,occlusion=False),
 'R7r_noint':dict(pool='ray',self_attention=True,hard_visibility=True,visibility_ramp=(.01,.05),visibility_edge=True,interaction=False),
 'R7r_noocc':dict(pool='ray',self_attention=True,hard_visibility=False,occlusion=False),
 # 2026-11-05 (Mars): R6 with a ramped instead of stepped per-view visibility: r=(z_point-z_surface)/S; w=1 for r<=1%S, linear to 0 at 5%S;
 # r against the deepest valid surface of the 3x3 raster neighbourhood (edge check; GFIE test false hides 8.09% -> 0)
 'R6r':dict(pool='ray',self_attention=False,hard_visibility=True,visibility_ramp=(.01,.05),visibility_edge=True),
 # 2026-11-05 (Mars): new ray method = Rayleigh theta law (pool 'rayR'); R6R = R6 rule + Rayleigh rays; R8 = R6r (ramp + 3x3 edge) + Rayleigh rays
 'R6R':dict(pool='rayR',self_attention=False,hard_visibility=True),
 'R8':dict(pool='rayR',self_attention=False,hard_visibility=True,visibility_ramp=(.01,.05),visibility_edge=True),
 # 2026-11-05 (Mars): R9 = R8 + score-based view fusion (softmax over surviving views of MLP([s_vi; gamma_vi]), appearance-only average,
 # candidate token = MLP([s_bar_i; g_i; all-hidden flag]) added to g_i) + no duplicated W_h h_v in the view token t_vi
# 2026-11-05 (Mars): R8-A2 = R8 + A2 physical-radius ROI appearance readout (pyramid 1/3/5/9 tokens, log2-rho level interpolation, radii 5/15/45 cm concatenated -> 128, depth filter), ablation
 'R8-A2':dict(pool='rayR',self_attention=False,hard_visibility=True,visibility_ramp=(.01,.05),visibility_edge=True,roi_radii=(5.,15.,45.),roi_depth=True),
# 2026-11-05 (Mars): R8-ang = R8 + per-round (cos, sin) of the candidate-current_t angle in the attention keys, fixed soft-cone bias removed
 'R8-ang':dict(pool='rayR',self_attention=False,hard_visibility=True,visibility_ramp=(.01,.05),visibility_edge=True,angle_key=True,angle_cone=False),
# 2026-11-06 (Mars, revised 04:59Z): R10 = R0 (WSE400 candidates unchanged, pool 'all')
#   + ramp visibility 1%S->5%S with 3x3 edge check + per-round learnable candidate-current_t angle in the keys replacing the fixed cone
#   + A2 physical-radius ROI appearance readout. R0 view fusion and W_h h_v kept (no R9 changes). Baseline is R0.
 'R10':dict(pool='all',self_attention=False,hard_visibility=True,visibility_ramp=(.01,.05),visibility_edge=True,angle_key=True,angle_cone=False,roi_radii=(5.,15.,45.),roi_depth=True),
# 2026-11-06 (Mars): R0-it-theta = R0 + cumulative direction residual (per-round zero-init W_dir, d1 detached as round-2 cone centre)
#   + pure angle loss theta=atan2(|axb|,a.b) on both rounds: 5*theta(d2) + 2.5*theta(d1); KL target and the rest = R0e (per-epoch validation)
 'R0-it-theta':dict(pool='all',self_attention=False,schedule='epoch',iterative=True,it_theta=True,direction_weight=1.,theta_weight_round1=2.5,theta_weight_round2=5.),
 'R9':dict(pool='rayR',self_attention=False,hard_visibility=True,visibility_ramp=(.01,.05),visibility_edge=True,view_fusion='score',view_head_context=False),
 # batch 3: de-duplicated model (model_c5.py); same ray candidates; loss 10*KL + 10*(1-cos) on the output point direction
 'C5':dict(pool='ray',model='c5',head_token=True,w_bce=0.,direction_weight=10.),
 'C5n':dict(pool='ray',model='c5',head_token=False,w_bce=0.,direction_weight=10.),
 # step 3 for GFIE (2026-11-01): C5 + regularisation/augmentation only (loss, candidates, architecture otherwise identical)
 'C5r':dict(pool='ray',model='c5',head_token=True,w_bce=0.,direction_weight=10.,dropout=.1,weight_decay=.05,
            aug=dict(dir_jitter_deg=3.,cand_drop=.2,feat_drop=.1)),
 # final C0500: C5 + 50 cm voxel regions, region self-attention, P(region)*P(point|region); loss adds 1*region CE
 'C0500':dict(pool='ray',model='c5',head_token=True,regions=True,w_bce=0.,direction_weight=10.,region_weight=1.),
 # loss-ratio follow-up: region CE off (gradient ~collinear with KL), direction as radians lambda*theta (1-cos gradient vanishes)
 'C0500t5':dict(pool='ray',model='c5',head_token=True,regions=True,w_bce=0.,direction_weight=5.,dir_form='theta',region_weight=0.),
 'C0500t10':dict(pool='ray',model='c5',head_token=True,regions=True,w_bce=0.,direction_weight=10.,dir_form='theta',region_weight=0.),
 # C0600: grouped regions + two-round ray refinement (model_c6.py); loss 10*KL(region) + w_io*BCE + 10*theta_round2 (rad)
 'C0600':dict(pool='ray',model='c6',K=32,pos_temp=.05,app_temp=1.,kmeans_iters=5,direction_weight=10.,direction_weight_gfie=5.),   # 10-30: temp 0.1->0.05, GFIE dir 10->5
 # 2026-11-02 batch 2 item 2: R0 + angle-oriented loss. Direction term lambda*theta (rad) on the aux direction; KL target
 # q_i ~ exp(-theta_i^2/(2 st^2) - dr_i^2/(2 (sr*S)^2)), theta_i = angle(x_i-E, T-E), dr_i = |x_i-E|-|T-E|. Item 3 = R2 (pool 'visible').
 # lambda_theta 10 -> 5 after the warm-up gradient check (diag_angle, 1000 batches): theta share of all-parameter gradient 22.1% (mean) / 32.6% (per batch) at 10, 12.4% / 19.5% at 5; target 5-20%.
 'R0a':dict(pool='all',self_attention=False,dir_form='theta',direction_weight=5.,kl_target='angle',sigma_theta_deg=2.5,sigma_r_fraction=.05),
 # 2026-11-03: R0 reproduction with the ORIGINAL schedule of runs/GFIE/official/R0/seed42 (job 14823, 10-30): validation once
 # per full epoch (59,217 samples), max 60 epochs, patience 10 -- not the later 16k-sample rounds. Model/loss/candidates = R0.
 'R0e':dict(pool='all',self_attention=False,schedule='epoch'),
 # same + appearance ablation: projected SigLIP maps set to zero (incl. the projection bias), so neither candidate view tokens
 # nor the head token get any appearance; head token = head metadata only; geometry, d0, depth visibility unchanged.
 'R0e_noapp':dict(pool='all',self_attention=False,schedule='epoch',no_appearance=True),
 'C0500t20':dict(pool='ray',model='c5',head_token=True,regions=True,w_bce=0.,direction_weight=20.,dir_form='theta',region_weight=0.),
}
SA=dict(pre_layers=2,post_layers=1,heads=4,ff=256)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
 t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def load(p):return json.loads(Path(p).read_text())
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def key(sid):return sid.replace('/','__')+'.npz'
