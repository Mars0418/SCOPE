"""C0500 summary for the canonical results report (outputs/CVGTE_最新实验结果.md, via _reporting/c0500_current.json).
Only global_mean is shown; argmax/local_mean stay in each run's evaluation_* files. MVGT: per seed, 4-fold equal-weight mean on the
per-fold sample set that every compared MVGT variant/seed can score (dataset eye E_ref and target present); then mean ± pstdev over seeds.
python -m experiments.c0500_ray_v1.report"""
import json,os
from statistics import mean,pstdev
import numpy as np
from .common import *
B0=ROOT/'outputs/c0400_ablation_v1/runs/MVGT'
F=['Commons','Kitchen','Lab','Shop'];SEEDS=[42,43]
MV=[('B0','C0400基线（输入眼点E_input，旧WSE候选）'),('R1','旧候选＋候选自注意力'),('R4','射线首个可见点候选'),('R5','R4＋候选自注意力'),
    ('R6','R4＋逐视角硬可见掩码'),('R7','R4＋硬掩码＋自注意力'),('R8','R6r遮挡＋Rayleigh射线'),('C5','去冗余模型（头部FiLM一次，损失KL＋输出点方向）'),
    ('C5n','C5去掉头部token'),('C0500','C5＋50cm区域两级输出'),('C0500t5','C0500改为θ方向损失λ5、去掉区域损失'),('C0600','分组＋两轮射线修正，输出最高概率区域中心')]
GF=[('R0','C0400架构（旧WSE候选）＝全帧基线（Job14823）'),('R0e','R0复现（当前代码，每轮验证）'),('R0e_noapp','R0e去掉SigLIP2外观'),('R1','旧候选＋自注意力'),('R4','射线首个可见点候选'),('R5','R4＋自注意力'),('R6','R4＋逐视角硬可见掩码'),('R8','R6r遮挡＋Rayleigh射线'),('R8-A2','R8＋物理半径ROI外观读取'),('R8-ang','R8＋每轮相对夹角特征、去掉固定视锥偏置'),('R9','R8＋按视角打分融合、去掉t_vi中的W_h h_v'),('R10','R0＋斜坡遮挡/3×3＋可学习夹角特征替代视锥＋A2'),('R0-it-theta','R0＋方向逐轮累积残差＋两轮纯角度监督'),
    ('C5','去冗余模型'),('C5n','C5去掉头部token'),('C0500','C5＋区域两级输出'),('C0600','分组＋两轮射线修正（区域中心）')]
GFT=[('R0','C0400架构（旧WSE候选）'),('R2','R0候选池改为首个可见点过滤'),('R0a','R0＋角度型损失（θ方向λ5、角度KL目标）'),('C5','去冗余模型')]
def preds(v,f,s,sel,ds='MVGT'):
    method='top_region_centroid' if v=='C0600' else 'global_mean'
    p=(B0/f/'B0'/f'seed{s}' if v=='B0' else OUT/'runs'/ds/f/v/f'seed{s}')/f'evaluation_{sel}'/f'predictions_{method}.jsonl'
    if not p.exists():return None
    return {r['sample_id']:r for r in map(json.loads,open(p)) if r.get('distance_3d_cm') is not None}
def f3(x):return '—' if x is None else f'{x:.2f}'
def pm(v):return '—' if not v else (f'{mean(v):.2f}' if len(v)==1 else f'{mean(v):.2f} ± {pstdev(v):.2f}')
def main():
    out=dict(utc=now(),mvgt={},gfie={})
    lines=['## C0500：射线候选与去冗余架构（2026-10-29 至 11-04）','',
     'C0600的3D点为最高概率区域中心（其余组为global_mean）；C0600另存区域概率加权均值region_mean于各run的evaluation_*。',
     '代码：'+str(ROOT/'src/experiments/c0500_ray_v1')+'；结果：'+str(OUT/'runs')+'；设计说明与逐步决策见Claude文档（C0400 架构问题与重构方案）。W&B：zhuzh24-tsinghua/3DCVGTE，分组c0500_ray_v1。',
     '口径：眼点统一为数据集眼点（MVGT三角化参考眼点E_ref、GFIE标注眼点），用于输入、候选生成、损失与评估；MVGT缺E_ref的334/2150个样本登记为no_dataset_eye未参与。'
     'B0来自C0400消融（输入眼点E_input），与新组只在相同评估样本上比较，差异中混有换眼点的影响。仅global_mean；两种选模分别列出。',
     '新组候选：从眼点按与初始方向夹角采样射线（90%半正态σ由训练集拟合，MVGT各折12.2–12.8°、GFIE 28.8°；10%在90°内均匀；>90°不发），每条射线取首个可见表面点，去掉眼点15 cm内的点，共400个。',
     'GFIE为官方完整帧划分59,217/6,281/6,281，全部可用；GFIE上R0–R5、R0e、R6每轮验证；C5/C5n/C0500/C0600及全部GFIEft每16k样本（2,000步）验证一次；耐心均为10次验证。','']
    for sel,label in [('best_3d','验证3D选模'),('best_loss','验证loss选模')]:
        tab={(v,f,s):preds(v,f,s,sel) for v,_ in MV for f in F for s in SEEDS}
        full=[v for v,_ in MV if all(tab[(v,f,s)] is not None for f in F for s in SEEDS)]
        part=[v for v,_ in MV if v not in full and all(tab[(v,f,42)] is not None for f in F)]
        use=full+part
        com={f:set.intersection(*[set(tab[(v,f,s)]) for v in use for s in SEEDS if tab[(v,f,s)] is not None]) for f in F}
        rows=[]
        for v,desc in MV:
            if v not in use:continue
            d3=[];an=[];ia=[];per={}
            for s in SEEDS:
                if not all(tab[(v,f,s)] is not None for f in F):continue
                d=[np.mean([tab[(v,f,s)][k]['distance_3d_cm'] for k in com[f]]) for f in F]
                a=[np.mean([tab[(v,f,s)][k]['angle_deg'] for k in com[f]]) for f in F]
                i=[np.mean([tab[(v,f,s)][k]['initial_angle_deg'] for k in com[f]]) for f in F]
                d3.append(float(np.mean(d)));an.append(float(np.mean(a)));ia.append(float(np.mean(i)));per[s]=[round(float(x),2) for x in d]
            rows.append([v,desc,len(d3),pm(d3),pm(an),pm(ia),' / '.join(str(per[s]) for s in per)])
            out['mvgt'].setdefault(sel,{})[v]=dict(seeds=len(d3),d3=d3,angle=an,initial=ia,per_fold=per)
        out['mvgt'][sel+'_common_n']=[len(com[f]) for f in F]
        lines+=[f'### MVGT 四折（{label}）','',f'每折公共样本 {", ".join(f"{f} {len(com[f])}" for f in F)}；seed数为完整四折的seed个数。','',
          '| 组 | 说明 | seed数 | 3D cm | 最终角度° | 初始角度° | 各折3D（每seed） |','|---|---|---:|---:|---:|---:|---|']
        lines+=['| '+' | '.join(str(x) for x in r)+' |' for r in rows]+['']
    import subprocess
    try:jobs=subprocess.run(['squeue','-h','-u',os.environ.get('USER',''),'-o','%i %j %T'],capture_output=True,text=True).stdout.split('\n')
    except Exception:jobs=[]
    def running(ds,v):return sorted(j.split()[0]+('训练中' if j.split()[2]=='RUNNING' else '排队中') for j in jobs if len(j.split())==3 and j.split()[1].startswith(f'{v}_{ds}_s'))
    def sched(c):
        n=c.get("validation_interval_samples");return "每轮" if not isinstance(n,int) else f"每{n//1000}k样本"
    def gfie_table(ds,spec,title,note,fold='official'):
        lines.extend([title,'',note,'','| 组 | 说明 | 验证节奏 | 完成seed | 验证3D选模 3D cm / 角度° | 验证loss选模 3D cm / 角度° | 初始角度° | 每seed：3D选模；loss选模（选中轮次） |','|---|---|---|---:|---:|---:|---:|---|'])
        for v,desc in spec:
            res={};cfg=None
            for s in SEEDS:
                d=OUT/'runs'/ds/fold/v/f'seed{s}'
                if (d/'config.json').exists() and cfg is None:cfg=load(d/'config.json')
                if (d/'result.json').exists():res[s]=load(d/'result.json')
            if cfg is None and not res:continue
            mk='top_region_centroid' if v=='C0600' else 'global_mean'
            sc=sched(res[min(res)]['config'] if res else cfg)
            rj=running(ds,v)
            if not res:
                st=('训练中 Job '+'/'.join(rj)) if rj else '未完成（已停止，无result.json）'
                lines.append(f'| {v} | {desc} | {sc} | 0 | {st} | — | — | — |');continue
            g={sel:{k:[res[s]['selections'][sel]['methods'][mk][k]['mean'] for s in res] for k in ['distance_3d','angle','initial_angle']} for sel in ['best_3d','best_loss']}
            def one(s):
                m3=res[s]['selections']['best_3d'];ml=res[s]['selections']['best_loss']
                return (f"s{s}: {m3['methods'][mk]['distance_3d']['mean']:.2f}/{m3['methods'][mk]['angle']['mean']:.2f}；"
                        f"{ml['methods'][mk]['distance_3d']['mean']:.2f}/{ml['methods'][mk]['angle']['mean']:.2f}（{m3['epoch']}/{ml['epoch']}）")
            per='；'.join(one(s) for s in res)
            extra=(f'（另有训练中 Job {"/".join(rj)}）' if rj else '')
            lines.append(f"| {v} | {desc} | {sc} | {len(res)}{extra} | {pm(g['best_3d']['distance_3d'])} / {pm(g['best_3d']['angle'])} | "
                         f"{pm(g['best_loss']['distance_3d'])} / {pm(g['best_loss']['angle'])} | {pm(g['best_3d']['initial_angle'])} | {per} |")
            out.setdefault(ds.lower(),{})[v]=dict(schedule=sc,seeds=sorted(res),**g)
        lines.append('')
    gfie_table('GFIE',GF,'### GFIE 官方完整帧（原GaT方向，测试6,281帧）',
      '两seed时为 mean ± pstdev（总体标准差），单seed时为该seed数值。选中轮次：每轮验证时为epoch，16k样本验证时为第几次验证。R0e是用当前代码按R0原验证节奏的复现（seed42与原R0逐样本一致）；R0e_noapp为R0e去掉SigLIP2外观特征。')
    gfie_table('GFIEft',GFT,'### GFIEft：微调GaT方向（测试6,281帧）',
      '初始方向换为在GFIE训练集上微调过的GaT，其余同GFIE。这四组均为每16k样本验证，与上表每轮验证的R0e节奏不同；11-03起新实验统一回到每轮验证。')
    gfie_table('EgoBody',[('R8','R6r遮挡＋Rayleigh射线'),('R9','R8＋按视角打分融合')],'### EgoBody（wearer-holdout-10room-v1，测试31,582帧）',
      '设备眼点；GaT+W1初始方向（测试初始角约29.9°）；每轮验证。',fold='wearer10')
    lines.extend(['### 参照：B0在GFIE旧抽帧协议（C0400消融）','','| 组 | 协议 | seed数 | 验证3D选模 3D cm / 角度° | 验证loss选模 3D cm / 角度° | 初始角度° |','|---|---|---:|---:|---:|---:|'])
    bg={sel:{k:[] for k in ['distance_3d','angle','initial_angle']} for sel in ['best_3d','best_loss']}
    for s in SEEDS:
        p=ROOT/'outputs/c0400_ablation_v1/runs/GFIE/official/B0'/f'seed{s}'/'result.json'
        if p.exists():
            r=load(p)
            for sel in bg:
                for k in bg[sel]:bg[sel][k].append(r['selections'][sel]['methods']['global_mean'][k]['mean'])
    if bg['best_3d']['angle']:
        lines.extend([f"| B0 | 4/2/2抽帧，测试3,145帧（不可与上两表直接比较） | {len(bg['best_3d']['angle'])} | {pm(bg['best_3d']['distance_3d'])} / {pm(bg['best_3d']['angle'])} | {pm(bg['best_loss']['distance_3d'])} / {pm(bg['best_loss']['angle'])} | {pm(bg['best_3d']['initial_angle'])} |",''])
    lines.extend(['未跑的组：R2/R3未在原方向GFIE上跑，R3在任何数据集都未跑；R7未在GFIE上跑；MVGT的C0600只完成部分折，未列入四折表。MVGT上没有R0/R2/R0e：B0即MVGT上的R0（C0400架构），但眼点为E_input。GFIE只有一台相机，候选点都来自同一相机的深度，R6的硬掩码只能因448×252深度栅格的下采样边缘而触发。实测测试集6,281帧的射线候选中有8.09%（193,971/2,398,456）被判为被遮挡，因唯一视角被遮挡而失去视觉特征（仍保留为候选）；结果R6（20.92/11.70）与R4（20.98/11.60）持平。统计：outputs/c0500_ray_v1/diag_hardmask/GFIE_official_test.json。',''])
    # ---- R-series overview (2026-11-05, Mars): rows = variant with its exact change, columns = dataset, cell = best_loss test 3D/angle ----
    RS=[('R0','C0400架构：距离区间内全部表面点做WSE400采样（与初始方向夹角σ15°加权）；软遮挡（0.1+0.9·sigmoid）；无自注意力'),
        ('R0e','R0用当前代码重跑（每轮验证），用于复现R0'),('R0e_noapp','R0e去掉SigLIP2外观特征'),
        ('R0a','R0＋角度型损失（θ方向项λ5、角度型KL目标）'),('R1','R0＋候选自注意力'),
        ('R2','R0，候选池先过滤为眼点首个可见表面'),('R3','R2＋候选自注意力'),
        ('R4','候选改为射线：θ~半正态（σ=训练集误差中位数/0.6745），每条射线取1°内首个可见点，去掉眼点15 cm内的点；软遮挡'),
        ('R5','R4＋候选自注意力'),('R6','R4＋逐视角硬遮挡掩码（点比表面深>3%S则该视角不参与）'),
        ('R6r','R6的遮挡改为斜坡：r≤1%S权重1，至5%S线性降到0；r用3×3邻域最深表面计算'),('R7','R6＋候选自注意力'),
        ('R8','R6r遮挡＋Rayleigh射线（θ~Rayleigh，σ=中位数/1.1774）'),
        ('R8-A2','R8＋A2物理半径ROI外观读取：每个(候选,视角)按ρ=f·r/z把5/15/45 cm换成token半径，3×3采样点读1/3/5/9 token窗口金字塔（按log₂ρ插值），按深度一致性加权（只取深度与候选相近的位置），三尺度拼接后线性降到128（零初始化，起点等于R8）'),
        ('R8-ang','R8＋每轮把“候选点与当前视锥中心current_t的夹角”(cosθ, sinθ)嵌入后加进注意力key（零初始化），并去掉固定的15°软视锥偏置a·log c(θ)'),
        ('R9','R8＋视角融合改为按[s_vi;γ_vi]打分、有效视角softmax只加权外观（全被挡时s̄=0加标志位）；去掉t_vi中的W_h h_v'),
        ('R10','R0（WSE400候选不变）＋斜坡遮挡（1%S→5%S，3×3邻域最深表面）＋每轮可学习的候选–current_t夹角特征加入key并去掉固定视锥偏置＋A2物理半径ROI外观读取；视角融合与W_h h_v同R0'),
        ('R0-it-theta','R0＋方向逐轮累积：d⁽ᵗ⁺¹⁾=normalize(d⁽ᵗ⁾+W_dir⁽ᵗ⁾h⁽ᵗ⁺¹⁾)（每轮独立W_dir，零初始化；d⁽¹⁾作第二轮视锥中心时截断梯度）；方向损失改为纯角度差θ=atan2(|a×b|,a·b)，5·θ(d⁽²⁾)+2.5·θ(d⁽¹⁾)；KL等其余同R0')]
    def rcell(ds,v):
        if ds=='MVGT':
            x=out['mvgt'].get('best_loss',{}).get('B0' if v=='R0' else v)
            if x and x['seeds']:return f"{pm(x['d3'])} / {pm(x['angle'])}（{x['seeds']} seed）"+('，即B0，眼点E_input' if v=='R0' else '')
            rj=sorted(j.split()[0]+('训练中' if j.split()[2]=='RUNNING' else '排队中') for j in jobs if len(j.split())==3 and j.split()[1].startswith(f'{v}_MVGT_'))
            return ('四折×2seed共%d个任务：'%len(rj)+'、'.join(rj)) if rj else '未跑'
        x=out.get(ds.lower(),{}).get(v);rj=running(ds,v)
        manual='，第11轮后手动早停' if ds=='EgoBody' and v=='R8' else ''
        if x:return f"{pm(x['best_loss']['distance_3d'])} / {pm(x['best_loss']['angle'])}（{len(x['seeds'])} seed{manual}）"+(f"；另有{'、'.join(rj)}" if rj else '')
        fold={'GFIE':'official','EgoBody':'wearer10'}.get(ds)
        im=sorted((OUT/'runs'/ds/fold/v).glob('seed*/interim_best_loss.json')) if fold else []
        if im:
            js=[json.loads(q.read_text()) for q in im];d3=[j['distance_3d']['mean'] for j in js];an=[j['angle']['mean'] for j in js]
            return (f"中期（训练未结束，当前best_loss：{'、'.join('s%s第%d轮'%(q.parent.name[4:],j['epoch']) for q,j in zip(im,js))}）"
                    f"{np.mean(d3):.2f} ± {np.std(d3):.2f} / {np.mean(an):.2f} ± {np.std(an):.2f}（{len(js)} seed）；"+'、'.join(rj))
        return ('、'.join(rj)) if rj else '未跑'
    rt=['### R系列总表（验证loss选模，测试集 3D误差 cm / 角度误差 °）','',
        '基线为R0（2026-11-06起，R8不再作基线）。每格为验证loss选模的测试3D误差/最终角度误差（global_mean解码），多seed为mean ± pstdev；“排队中/训练中”后为Slurm JobID，“未跑”表示该数据集上没有这组实验。'
        'MVGT为四折等权、公共样本；GFIE、EgoBody为全部测试帧。GFIE原方向列中R0为Job14823单seed，R0e为同配置双seed复现；GFIEft列为微调GaT方向、每16k样本验证。'
        '所有组的初始方向均为冻结GaT+W1（GFIEft为交叉拟合的微调GaT），损失、优化器、选模规则相同；只在表中说明的地方不同。','',
        '| 方法 | 相对上一组/基线的改动 | MVGT四折 | GFIE（原方向） | GFIEft（微调方向） | EgoBody |','|---|---|---|---|---|---|']
    rt+=[f"| {v} | {d} | {rcell('MVGT',v)} | {rcell('GFIE',v)} | {rcell('GFIEft',v)} | {rcell('EgoBody',v)} |" for v,d in RS]
    rt+=['','R6r目前只有代码与统计（GFIE测试集硬掩码由8.09%降到约0），未单独训练；它是R8的遮挡部分。C5/C5n/C0500/C0600为另一条去冗余架构线，见下方各表。','']
    lines[1:1]=['']+rt
    write(OUT/'summary.json',out);(OUT/'summary.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
if __name__=='__main__':main()
