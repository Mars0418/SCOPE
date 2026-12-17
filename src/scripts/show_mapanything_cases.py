"""Render the exact three v2 gaze-comparison cases from cached MapAnything geometry.
Does not rerun networks or alter preprocessing/training/evaluation artifacts.
"""
import argparse, html, json, os, struct
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.ticker import MaxNLocator
from cvgte.sampling import unproject_depth
from cvgte.geometry import project
from cvgte.preprocess import undistort_pixel

ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
OUT=ROOT/'outputs/compare_full_v2/mapanything_examples'
EVAL=ROOT/'outputs/compare_full_v2/evaluation'
LABEL={'best_joint_error':'Lowest joint gaze error','median_joint_error':'Median joint gaze error','worst_joint_error':'Highest joint gaze error'}

def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def write_ply(path, points, rgb):
    dtype=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')])
    vertices=np.empty(len(points),dtype=dtype)
    for k,n in enumerate(('x','y','z')): vertices[n]=points[:,k]
    for k,n in enumerate(('red','green','blue')): vertices[n]=rgb[:,k]
    header=('ply\nformat binary_little_endian 1.0\ncomment MapAnything cached camera-Z + official calibration\n'
        'comment Units are raw calibration units; not verified metres\n'
        f'element vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n'
        'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
    with path.open('wb') as f:
        f.write(header.encode('ascii'));vertices.tofile(f)

def load_case(example, row, predictions):
    name=example['sample_id'].replace('/','_')
    directory=OUT/name;directory.mkdir(parents=True,exist_ok=True)
    with np.load(row['cache_path'],allow_pickle=False) as a:
        arrays={key:a[key].copy() for key in ['depth_m','depth_valid','K','RT','eye_xyz_m',
            'depth_scale','geometry_pose_relative_rms','geometry_rotation_error_degrees',
            'distance_interval_m','eye_reprojection_error_px']}
        eye=json.loads(str(a['eye_details_json']))
    images=[]
    for i,view in enumerate(row['views']):
        rgb=cv2.cvtColor(cv2.imread(view['image']),cv2.COLOR_BGR2RGB)
        small=cv2.resize(rgb,(448,448),interpolation=cv2.INTER_AREA)
        dist=np.asarray(view['distortion'],float)
        images.append(cv2.undistort(small,arrays['K'][i],dist,None,arrays['K'][i]))
    worlds=np.stack([unproject_depth(arrays['depth_m'][i],arrays['K'][i],arrays['RT'][i]) for i in range(6)])
    mask=arrays['depth_valid'] & np.isfinite(worlds).all(-1)
    points=worlds[mask].astype(np.float32);rgb=np.stack(images)[mask]
    write_ply(directory/'mapanything_full_valid.ply',points,rgb)
    centers=np.stack([-rt[:,:3].T@rt[:,3] for rt in arrays['RT']])
    refs={'Estimated eye':arrays['eye_xyz_m'],
          'Pseudo-supervised gaze':np.array(predictions['pseudo']['gaze_xyz']),
          'GT2D-supervised gaze':np.array(predictions['gt']['gaze_xyz'])}
    if predictions['pseudo']['target_gt_valid']:
        refs['Released gaze GT (display only)']=np.array(predictions['pseudo']['target_gt_xyz'])
    per_view=[]
    for i,(view,d) in enumerate(zip(row['views'],eye['detections'])):
        item={'camera':view['camera'],**d}
        if 'landmarks_full_undistorted' in d:
            p=np.asarray(d['landmarks_full_undistorted'])
            sep=float(np.linalg.norm(p[1]-p[0]))
            fw=max(float(d['face_box'][2]-d['face_box'][0]),1)
            item['quality_measures']={'eye_separation_original_px':sep,'eye_separation_to_face_width':sep/fw,
                'nose_offset_ratio':float(abs(p[2,0]-p[:2].mean(0)[0])/max(sep,1e-12)),
                'eye_tilt_ratio':float(abs(p[1,1]-p[0,1])/max(sep,1e-12))}
        per_view.append(item)
    details={
        'sample_id':example['sample_id'],'selection':example['selection'],
        'geometry_kind':'calibration-aligned MapAnything camera-Z depth unprojection; no mesh/fusion optimisation',
        'coordinate_unit':'raw_calibration_unit','units_verified':False,
        'geometry_uses_gaze_gt':False,'geometry_uses_eye_gt':False,
        'model_depth_scale_to_calibration':float(arrays['depth_scale']),
        'camera_center_relative_rms':float(arrays['geometry_pose_relative_rms']),
        'camera_rotation_errors_deg':arrays['geometry_rotation_error_degrees'].tolist(),
        'valid_pixels_by_camera':mask.sum(axis=(1,2)).tolist(),
        'full_ply_vertex_count':int(len(points)),
        'ray_distance_interval':arrays['distance_interval_m'].tolist(),
        'eye':dict(eye,detections=per_view),
        'eye_reprojection_errors_canonical_448_px':arrays['eye_reprojection_error_px'].tolist(),
        'reference_points':{k:v.tolist() for k,v in refs.items()},
        'source_cache':row['cache_path']
    }
    return dict(example=example,row=row,name=name,directory=directory,a=arrays,eye=eye,
        images=images,worlds=worlds,mask=mask,points=points,rgb=rgb,centers=centers,refs=refs,details=details)

def render_depth(case):
    a=case['a'];size=448;valid=a['depth_m'][case['mask']]
    vmin,vmax=np.percentile(valid,[5,95])
    fig,axs=plt.subplots(4,3,figsize=(13,17),layout='constrained')
    for i,view in enumerate(case['row']['views']):
        col=i%3;rgbrow=2*(i//3);ax=axs[rgbrow,col]
        ax.imshow(case['images'][i]);d=case['eye']['detections'][i]
        if view['head_bbox_xyxy'] is not None:
            x1,y1,x2,y2=view['head_bbox_xyxy']
            corners=undistort_pixel([[x1,y1],[x2,y1],[x2,y2],[x1,y2],[x1,y1]],view,a['K'][i])
            ax.plot(corners[:,0],corners[:,1],color='cyan',linewidth=1)
            if case['eye']['method']=='head_box_fallback':
                uv=undistort_pixel([[x1+.5*(x2-x1),y1+.4*(y2-y1)]],view,a['K'][i])[0]
                ax.scatter(*uv,s=70,c='cyan',marker='x',linewidths=2)
        if 'landmarks_full_undistorted' in d:
            p=np.asarray(d['landmarks_full_undistorted'])[:2]*np.array([448/view['width'],448/view['height']])
            ax.scatter(p[:,0],p[:,1],s=22,c='lime' if d['accepted'] else 'orange',edgecolors='black',linewidths=.4)
        uv,z=project(a['eye_xyz_m'],a['K'][i],a['RT'][i])
        if z>0 and np.isfinite(uv).all() and (uv>=0).all() and (uv<size).all():
            ax.scatter(*uv,s=70,facecolors='none',edgecolors='magenta',linewidths=1.5)
        conf='' if 'confidence' not in d else f" | face conf {d['confidence']:.4f}"
        ax.set_title(f"{view['camera']}: {d['reason']}{conf}",fontsize=10)
        ax.set_xlim(0,447);ax.set_ylim(447,0);ax.axis('off')
        dep=np.ma.array(a['depth_m'][i],mask=~case['mask'][i])
        im=axs[rgbrow+1,col].imshow(dep,cmap='viridis',vmin=vmin,vmax=vmax)
        axs[rgbrow+1,col].axis('off')
        axs[rgbrow+1,col].set_title(f"Camera-Z depth | valid {case['mask'][i].sum():,}",fontsize=10)
    fig.colorbar(im,ax=axs[1::2,:].ravel().tolist(),shrink=.65,label='Camera-Z depth (raw calibration units); common P5-P95 colour scale')
    fig.suptitle(case['example']['sample_id']+' | cached MapAnything depth\n'
        'RGB: green=accepted eye landmarks; orange=rejected; cyan X=head approximation; magenta circle=projected estimated 3D eye',
        fontsize=12)
    fig.savefig(case['directory']/'six_views_rgb_depth.png',dpi=125);plt.close(fig)

def camera_wire(ax,center,rt,K,length,color):
    px=np.array([[0,0,1],[447,0,1],[447,447,1],[0,447,1]],float)
    local=px@np.linalg.inv(K).T
    local=local/np.linalg.norm(local,axis=1,keepdims=True)*length
    corners=local@rt[:,:3]+center
    for corner in corners:
        ax.plot(*np.stack([center,corner]).T,c=color,lw=.8,alpha=.8)
    ax.plot(*np.vstack([corners,corners[0]]).T,c=color,lw=.8,alpha=.8)

def render_cloud(case, bounds):
    lo,hi=bounds;inside=((case['points']>=lo)&(case['points']<=hi)).all(1)
    inds=np.flatnonzero(inside)
    rng=np.random.default_rng(42)
    display=inds if len(inds)<=36000 else rng.choice(inds,36000,replace=False)
    xyz=case['points'][display];colors=case['rgb'][display]/255
    angles=[(24,-55),(24,40),(90,-90)]
    fig=plt.figure(figsize=(19,8))
    fig.subplots_adjust(left=.01,right=.98,bottom=.10,top=.79,wspace=.12)
    marker_styles={
        'Estimated eye':('orange','o'),
        'Pseudo-supervised gaze':('red','x'),
        'GT2D-supervised gaze':('purple','+'),
        'Released gaze GT (display only)':('limegreen','*')}
    for index,(elev,azim) in enumerate(angles):
        ax=fig.add_subplot(1,3,index+1,projection='3d')
        ax.scatter(xyz[:,0],xyz[:,1],xyz[:,2],s=.35,c=colors,alpha=.65,depthshade=False,rasterized=True)
        for i,center in enumerate(case['centers']):
            ax.scatter(*center,c='royalblue',marker='^',s=22)
            ax.text(*center,f'C{i+1}',color='navy',fontsize=8)
            camera_wire(ax,center,case['a']['RT'][i],case['a']['K'][i],.035*np.linalg.norm(hi-lo),'royalblue')
        for label,point in case['refs'].items():
            color,marker=marker_styles[label]
            ax.scatter(*point,c=color,marker=marker,s=90,linewidths=2,label=label,depthshade=False)
            if 'gaze' in label.lower() or 'GT (' in label:
                ax.plot(*np.stack([case['refs']['Estimated eye'],point]).T,c=color,lw=1.2,alpha=.9)
        ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_zlim(lo[2],hi[2])
        ax.set_box_aspect(hi-lo)
        ax.set_xlabel('World X',labelpad=0,fontsize=9);ax.set_ylabel('World Y',labelpad=0,fontsize=9);ax.set_zlabel('World Z',labelpad=0,fontsize=9)
        ax.tick_params(labelsize=8,pad=0)
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis): axis.set_major_locator(MaxNLocator(nbins=3))
        if index==2:
            ax.set_zticks([]);ax.set_zlabel('')
        ax.view_init(elev=elev,azim=azim)
        ax.set_title(f'View angle {index+1}: elevation {elev}, azimuth {azim}',fontsize=10)
        if index==0: ax.legend(loc='upper left',fontsize=8)
    title=LABEL[case['example']['selection'][0]]
    fig.suptitle(case['example']['sample_id']+' | '+title+'\n'
        'Six calibrated depth maps unprojected and coloured by RGB; blue triangles are official camera centres.\n'
        f"Display: {len(display):,} sampled points / {len(case['points']):,} valid points; shared robust bounds. PLY retains all valid points.",
        fontsize=12)
    fig.savefig(case['directory']/'mapanything_cloud_three_angles.png',dpi=125,bbox_inches='tight',pad_inches=.2);plt.close(fig)
    case['details'].update(display_point_count=len(display),
        display_visible_valid_point_count=int(inside.sum()),
        display_bounds_raw_units=[lo.tolist(),hi.tolist()],
        display_bounds_policy='common axiswise P0.5-P99.5 over all 3 clouds, expanded to cameras/reference points and padded 8%; PLY uncropped')

def render_overview(case):
    p=case['points'];rng=np.random.default_rng(42)
    ids=rng.choice(len(p),min(24000,len(p)),replace=False)
    lo=p.min(0);hi=p.max(0);span=np.maximum(hi-lo,1)
    fig=plt.figure(figsize=(8,7));ax=fig.add_subplot(111,projection='3d')
    ax.scatter(*p[ids].T,c=case['rgb'][ids]/255,s=.5,alpha=.6,depthshade=False)
    ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_zlim(lo[2],hi[2]);ax.set_box_aspect(span)
    ax.set_xlabel('X (raw unit)');ax.set_ylabel('Y (raw unit)');ax.set_zlabel('Z (raw unit)')
    ax.view_init(elev=24,azim=-55)
    ax.set_title(case['example']['sample_id']+'\nUncropped extent: outliers retained')
    fig.tight_layout();fig.savefig(case['directory']/'mapanything_cloud_full_extent.png',dpi=110);plt.close(fig)

def build_pages(cases):
    parts=['<!doctype html><html lang="zh-CN"><meta charset="UTF-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>MapAnything 三个对照样本建图</title>',
        '<style>body{font-family:system-ui,sans-serif;max-width:1500px;margin:30px auto;padding:0 20px;color:#222;background:#fff}img{max-width:100%;height:auto}table{border-collapse:collapse;width:100%;margin:12px 0}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}section{margin-bottom:60px}a{color:#175f9a}p{line-height:1.6}</style>',
        '<h1>MapAnything：六视角预测对照中的同三个 case</h1>',
        '<p>展示的是实际进入 gaze 管线的几何：MapAnything 预测相机 Z 深度，经相机中心尺度对齐，再用官方内外参反投影到共享坐标系。不是原始模型世界点直接输出，也不是完整三角网格或经过 ICP/TSDF 优化的地图。</p>',
        '<p>这三个 case 按两组 gaze 预测的平均 3D 误差选取，不是按建图质量选取。GT 仅作为图中的评价参考标记，未参与深度估计或相机对齐。长度单位为 raw calibration unit，未确认是米或厘米。</p>',
        '<p>三视角点云图使用共享的稳健显示窗口并下采样；完整范围图保留离群范围；PLY 文件包含所有通过深度有效性掩码的点，不裁剪。重复表面、空洞和漂浮点不能仅凭相机对齐残差排除。</p>',
        '<p><a href="../evaluation/index.html">原六视角预测对照</a> | <a href="../eye_geometry_audit/index.html">原眼点审查</a> | <a href="summary.json">全部审查字段</a></p>']
    for case in cases:
        d=case['details'];name=case['name'];esc=html.escape
        parts += [f'<section><h2>{esc(d["sample_id"])} — {esc(LABEL[d["selection"][0]])}</h2>',
            f'<p>眼点方法：<code>{esc(d["eye"]["method"])}</code>；合格视角：'+
            ', '.join('Cam'+str(i+1) for i in d['eye']['reliable_face_views'])+
            f'；相机中心相对 RMS：{d["camera_center_relative_rms"]:.5f}；有效点：{d["full_ply_vertex_count"]:,}</p>',
            f'<a href="{name}/mapanything_cloud_three_angles.png"><img src="{name}/mapanything_cloud_three_angles.png" alt="三种观察角度的校准点云"></a>',
            f'<p><a href="{name}/mapanything_cloud_full_extent.png">完整范围图</a> | <a href="{name}/mapanything_full_valid.ply">完整彩色 PLY</a> | <a href="{name}/diagnostics.json">当前样本字段</a></p>',
            '<table><tr><th>相机</th><th>accepted</th><th>reason</th><th>人脸置信度</th><th>有效深度像素</th></tr>']
        for i,detection in enumerate(d['eye']['detections']):
            conf=detection.get('confidence')
            parts.append(f'<tr><td>Cam{i+1}</td><td>{detection["accepted"]}</td><td>{esc(detection["reason"])}</td><td>'+('—' if conf is None else f'{conf:.6f}')+f'</td><td>{d["valid_pixels_by_camera"][i]:,}</td></tr>')
        parts += ['</table>',f'<a href="{name}/six_views_rgb_depth.png"><img src="{name}/six_views_rgb_depth.png" alt="六视角 RGB 和 MapAnything 深度，含眼点筛选标记"></a>','</section>']
    parts += ['</html>']
    (OUT/'index.html').write_text('\n'.join(parts),encoding='utf-8')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    gallery=json.loads((EVAL/'gallery.json').read_text())
    examples=gallery['examples'];ids={e['sample_id'] for e in examples}
    records={r['sample_id']:r for r in jsonl(ROOT/'outputs/mvgt_preprocessed_full_v2/manifest.jsonl') if r['sample_id'] in ids}
    predictions={source:{r['sample_id']:r for r in jsonl(EVAL/f'predictions_{source}.jsonl') if r['sample_id'] in ids} for source in ['pseudo','gt']}
    cases=[]
    for example in examples:
        sid=example['sample_id']
        case=load_case(example,records[sid],{s:predictions[s][sid] for s in predictions})
        cases.append(case);print('LOADED',sid,len(case['points']),flush=True)
    combined=np.concatenate([case['points'] for case in cases])
    lo,hi=np.percentile(combined,[.5,99.5],axis=0)
    refs=np.concatenate([np.vstack([case['centers'],*case['refs'].values()]) for case in cases])
    lo=np.minimum(lo,refs.min(0));hi=np.maximum(hi,refs.max(0))
    padding=.08*np.maximum(hi-lo,1);bounds=(lo-padding,hi+padding)
    del combined
    for case in cases:
        render_depth(case);render_cloud(case,bounds);render_overview(case)
        (case['directory']/'diagnostics.json').write_text(json.dumps(case['details'],indent=2,ensure_ascii=False),encoding='utf-8')
        print('RENDERED',case['name'],flush=True)
    build_pages(cases)
    summary={'status':'complete','selection_criterion':gallery['selection_criterion'],'examples':[case['details'] for case in cases]}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    for path in OUT.glob('*/*.png'):
        with Image.open(path) as im: im.verify()
    assert len(list(OUT.glob('*/*.png')))==9
    assert len(list(OUT.glob('*/*.ply')))==3
    print('ARTIFACTS_VERIFIED',str(OUT/'index.html'),flush=True)

if __name__=='__main__': main()
