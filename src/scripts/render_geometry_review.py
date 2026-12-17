
"""Server-only scientific review gallery for all four-scene geometry comparisons."""
import os,sys,json,html,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project')
sys.path.insert(0,str(ROOT/'envs/geometry_extra'))
import plotly.graph_objects as go
OUT=ROOT/'outputs/geometry_compare_4scenes'
REVIEW=OUT/'review'
MODELS=['mapanything','da3','pi3x']
CONDITIONS=['original','sam3_person_mask']
NAMES={'mapanything':'MapAnything','da3':'DA3-LARGE-1.1','pi3x':'Pi3X','original':'原图','sam3_person_mask':'SAM3 人物遮盖'}
def decimate(p,c,maximum=25000):
    if len(p)>maximum:
        ids=np.linspace(0,len(p)-1,maximum,dtype=int);p=p[ids];c=c[ids]
    return p,c
def montage(images,labels,path,cols=3):
    width,height=448,336
    rows=(len(images)+cols-1)//cols
    canvas=Image.new('RGB',(cols*width,rows*(height+30)),(17,25,36))
    draw=ImageDraw.Draw(canvas)
    for i,(im,label) in enumerate(zip(images,labels)):
        x=i%cols*width;y=i//cols*(height+30)
        if not isinstance(im,Image.Image):im=Image.fromarray(im)
        canvas.paste(im.resize((width,height)),(x,y+30));draw.text((x+12,y+8),label,fill='white')
    canvas.save(path)
def static(points,colors,centers,bounds,path,title):
    p,c=decimate(points,colors)
    fig=plt.figure(figsize=(6.2,4.7),facecolor='#111924')
    ax=fig.add_subplot(111,projection='3d',facecolor='#111924')
    if len(p):ax.scatter(p[:,0],p[:,1],p[:,2],c=c/255.,s=.35,depthshade=False,rasterized=True)
    ax.scatter(*centers.T,c='#ffbb44',marker='^',s=35)
    for i,xyz in enumerate(centers):ax.text(*xyz,'C'+str(i+1),color='white',fontsize=8)
    for k,f in enumerate([ax.set_xlim,ax.set_ylim,ax.set_zlim]):f(bounds[0,k],bounds[1,k])
    for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:
        axis.pane.fill=False;axis.line.set_color('#667788')
        axis._axinfo['grid']['color']=(.3,.35,.4,.25)
    ax.tick_params(colors='#99aabb',labelsize=6,pad=0)
    ax.set_xlabel('X raw',color='#aabbcc',fontsize=8)
    ax.set_ylabel('Y raw',color='#aabbcc',fontsize=8)
    ax.set_zlabel('Z raw',color='#aabbcc',fontsize=8)
    ax.set_box_aspect(bounds[1]-bounds[0])
    ax.view_init(elev=25,azim=-60);ax.set_title(title,color='white',fontsize=11,pad=5)
    fig.tight_layout();fig.savefig(path,dpi=110,facecolor=fig.get_facecolor());plt.close(fig)
def interactive(scene,records,centers,bounds):
    fig=go.Figure();choices=[];index=0
    for record in records:
        with np.load(record['directory']/'geometry.npz') as a:
            for key,label in [('valid','Native valid'),('filtered','Consistent')]:
                p,c=decimate(a['points'][a[key]],a['rgb'][a[key]])
                color=['rgb(%d,%d,%d)'%tuple(x) for x in c]
                name=record['model']+' / '+record['condition']+' / '+label
                fig.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='markers',
                    marker=dict(size=1.4,color=color,opacity=1),name=name,visible=index==1,
                    hoverinfo='skip'))
                choices.append(name);index+=1
    fig.add_trace(go.Scatter3d(x=centers[:,0],y=centers[:,1],z=centers[:,2],
        mode='markers+text',marker=dict(size=6,color='#ffbb44',symbol='diamond'),
        text=['Cam'+str(i+1) for i in range(6)],textposition='top center',name='Known cameras'))
    buttons=[]
    for i,name in enumerate(choices):
        buttons.append(dict(label=name,method='update',args=[
            dict(visible=[j==i for j in range(len(choices))]+[True]),dict(title=scene+' — '+name)]))
    scene_settings=dict(aspectmode='data',camera=dict(eye=dict(x=1.3,y=-1.6,z=1.0)),
        xaxis=dict(range=bounds[:,0].tolist(),title='X (raw calibration unit)'),
        yaxis=dict(range=bounds[:,1].tolist(),title='Y (raw calibration unit)'),
        zaxis=dict(range=bounds[:,2].tolist(),title='Z (raw calibration unit)'))
    fig.update_layout(template='plotly_dark',title=scene+' — choose native/consistent and input',
        scene=scene_settings,height=780,margin=dict(l=0,r=0,t=115,b=0),showlegend=False,
        updatemenus=[dict(buttons=buttons,active=1,x=.01,y=1.10,xanchor='left',yanchor='top')],
        annotations=[dict(text='Drag: rotate | scroll: zoom | up to 25k deterministic display points; PLY keeps full output',
            x=.01,y=0,xref='paper',yref='paper',showarrow=False,font=dict(size=11))])
    fig.write_html(str(REVIEW/(scene+'_interactive.html')),include_plotlyjs='directory',full_html=True,
        config={'displaylogo':False,'responsive':True})
def main():
    REVIEW.mkdir(parents=True,exist_ok=True)
    plan=json.loads((OUT/'plan.json').read_text())
    report=[];sections=[];complete=0
    for case in plan['cases']:
        scene=case['scene'];inputdir=OUT/'inputs'/scene
        with np.load(case['input_path']) as a:
            images=a['images'].copy();centers=a['poses'][:,:3,3].copy()
        montage(images,['Cam'+str(i+1)+' undistorted' for i in range(6)],REVIEW/(scene+'_inputs.png'))
        maskready=(inputdir/'sam3_masks.npz').exists()
        if maskready:
            montage([Image.open(inputdir/f'Cam{i+1}_sam3_overlay.png') for i in range(6)],
                ['Cam'+str(i+1)+' SAM3 person mask' for i in range(6)],REVIEW/(scene+'_masks.png'))
            montage([Image.open(inputdir/f'Cam{i+1}_person_masked.png') for i in range(6)],
                ['Cam'+str(i+1)+' input RGB127' for i in range(6)],REVIEW/(scene+'_masked_inputs.png'))
        records=[];bounded=[];depthvalues=[]
        for condition in CONDITIONS:
            for model in MODELS:
                d=OUT/'results'/scene/model/condition
                if (d/'metrics.json').exists():
                    metrics=json.loads((d/'metrics.json').read_text())
                    if metrics.get('status')=='complete':
                        with np.load(d/'geometry.npz') as a:
                            p,c=decimate(a['points'][a['valid']],a['rgb'][a['valid']],12000)
                            bounded.append(p)
                            depthvalues.append(a['depth'][a['valid']][::40])
                        records.append(dict(directory=d,model=model,condition=condition,metrics=metrics))
        allpoints=np.concatenate(bounded+[centers],axis=0)
        bounds=np.array([np.percentile(allpoints,1,axis=0),np.percentile(allpoints,99,axis=0)])
        bounds[0]=np.minimum(bounds[0],centers.min(0));bounds[1]=np.maximum(bounds[1],centers.max(0))
        margin=(bounds[1]-bounds[0])*.05;bounds[0]-=margin;bounds[1]+=margin
        depthrange=np.percentile(np.concatenate(depthvalues),[2,98])
        cards={}
        for record in records:
            model,condition,m,d=record['model'],record['condition'],record['metrics'],record['directory']
            stem=scene+'_'+model+'_'+condition
            with np.load(d/'geometry.npz') as a:
                for key,label in [('valid','native'),('filtered','consistent')]:
                    static(a['points'][a[key]],a['rgb'][a[key]],centers,bounds,
                        REVIEW/(stem+'_'+label+'.png'),model+' / '+condition+' / '+label)
                colored=[]
                for i in range(6):
                    value=np.clip((a['depth'][i]-depthrange[0])/max(depthrange[1]-depthrange[0],1e-8),0,1)
                    rgb=(matplotlib.colormaps['magma'](value)[...,:3]*255).astype(np.uint8)
                    rgb[~a['valid'][i]]=0;colored.append(rgb)
                montage(colored,['Cam'+str(i+1)+' depth (shared scene color scale)' for i in range(6)],
                    REVIEW/(stem+'_depth.png'))
            rel='../results/'+scene+'/'+model+'/'+condition+'/'
            retention=m['consistency']['consistency_retention']
            med=m['consistency']['crossview_relative_depth_error']
            median='—' if med is None else f"{med['median']*100:.2f}%"
            extra=''
            if model=='mapanything':
                extra='<a href="'+rel+'legacy_depth_only.ply">旧深度投影 PLY</a> · '
            cards[(model,condition)]=f'''<article><h3>{NAMES[model]}</h3>
            <div class="pair"><a href="{stem}_native.png"><img src="{stem}_native.png"></a>
            <a href="{stem}_consistent.png"><img src="{stem}_consistent.png"></a></div>
            <div class="labels"><span>原生有效点</span><span>一致性过滤后</span></div>
            <p>保留 {retention:.1%} · 合并点 {m['voxel_points']:,}<br>
            跨视角相对深度差中位数 {median} · GPU 峰值 {m['peak_gpu_allocated_gib']:.1f} GiB</p>
            <p><a href="{stem}_depth.png">六视角深度图</a> · <a href="{rel}metrics.json">诊断记录</a><br>
            <a href="{rel}native_valid.ply">原生 PLY</a> · <a href="{rel}consistent_voxel.ply">过滤 PLY</a> · {extra}
            <a href="{rel}geometry.npz">完整点图 NPZ</a></p></article>'''
            complete+=1;report.append(m)
        interactive(scene,records,centers,bounds)
        rowhtml=[]
        for condition in CONDITIONS:
            content=[]
            for model in MODELS:
                if (model,condition) in cards:content.append(cards[(model,condition)])
                else:content.append('<article class="pending"><h3>'+NAMES[model]+'</h3><p>待完成：'+
                    ('SAM3 登录凭据 / 遮盖推理' if not maskready else '建图推理')+'</p></article>')
            rowhtml.append('<h3>'+NAMES[condition]+'</h3><div class="grid">'+''.join(content)+'</div>')
        masklink=f'<a href="{scene}_masks.png">人物遮盖叠加图</a> · <a href="{scene}_masked_inputs.png">实际遮盖输入</a> · ' if maskready else ''
        sections.append(f'''<section id="{scene}"><h2>{scene} <small>{case['sample_id']}</small></h2>
        <p><a href="{scene}_inputs.png">六视角原图</a> · {masklink}<a class="button" href="{scene}_interactive.html">打开可旋转 3D 点云</a></p>
        <details><summary>展开六视角输入审查</summary><img class="wide" src="{scene}_inputs.png">
        {('<img class="wide" src="'+scene+'_masks.png">') if maskready else ''}</details>
        {''.join(rowhtml)}</section>''')
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>四场景六视角建图审阅</title>
    <style>body{{background:#0d1420;color:#dbe6f4;font:15px/1.6 system-ui,sans-serif;margin:0;padding:28px;max-width:1600px;margin:auto}}
    h1,h2,h3{{line-height:1.3}}a{{color:#7cc8ff;text-decoration:none}}a:hover{{text-decoration:underline}}
    section{{border-top:1px solid #32445a;margin-top:32px;padding-top:16px}}small{{font-size:14px;color:#96a8ba}}
    .grid{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}}article{{background:#172334;border:1px solid #34465d;border-radius:12px;padding:14px}}
    article h3{{margin:2px 0 10px}}.pair{{display:flex;gap:4px}}.pair a{{width:50%}}img{{width:100%;display:block;border-radius:6px}}
    .labels{{display:flex;text-align:center;font-size:12px;color:#99afc6}}.labels span{{width:50%}}
    .wide{{max-width:1100px;margin:12px auto}}.note{{background:#182c3e;padding:16px;border-radius:10px}}
    .pending{{opacity:.6;min-height:180px}}.button{{background:#234b6a;padding:7px 12px;border-radius:8px}}
    @media(max-width:1000px){{.grid{{grid-template-columns:1fr}}body{{padding:16px}}}}
    </style><h1>四场景 × 三模型 × 人物遮盖对照</h1><p>已完成 <b>{complete}/24</b> 组。
    同一时刻六视角联合输入，448×336 去畸变画面；已知相机标定，未使用 gaze / 眼点 GT 建图。</p>
    <p>{' · '.join('<a href="#'+c['scene']+'">'+c['scene']+'</a>' for c in plan['cases'])} · <a href="../plan.json">实验设定</a> · <a href="../summary.json">完整汇总</a></p>
    <div class="note">审阅顺序：先看六视角原图与人物遮盖 → 打开可旋转点云 → 切换原生/过滤结果。<br>
    静态点云的同一场景使用相同视角和坐标范围（联合点云 1–99 分位并包含相机），边界之外的点仍保存在 PLY。
    交互图仅等距抽样显示最多 25,000 点；完整点云见 PLY/NPZ。<br>
    坐标沿用官方标定数值单位，尚未核实为米。多视角一致性不是 3D 真值准确率，不能凭保留率判定模型优劣；
    各模型自身置信度阈值也不同。DA3 输入相机位姿会被其接口对齐回填，因此位姿残差不能与另两模型直接比较。<br>
    SAM3 只遮盖人物，不处理文字；灰色遮盖不是背景补全，人物挡住的真实背景不能因此恢复。</div>
    {''.join(sections)}</html>'''
    (REVIEW/'index.html').write_text(page)
    summary=dict(completed=complete,expected=24,mask_scenes=sum((OUT/'inputs'/c['scene']/'sam3_masks.npz').exists() for c in plan['cases']),
        rendering='deterministic 25k display points; same scene bounds 1-99 percent plus official cameras',
        records=report)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    print('REVIEW_READY',complete,'/24',REVIEW/'index.html',flush=True)
if __name__=='__main__':main()
