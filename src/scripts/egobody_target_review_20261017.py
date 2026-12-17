"""EgoBody RGB-D ray/surface diagnostic review; no training or trusted-GT acceptance."""
from __future__ import annotations
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
import ast, csv, html, json, math, time
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime, timezone
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT=Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
DATA=PROJECT/"data/egobody_pilot_20261017"
SOURCE=PROJECT/"outputs/dataset_readiness_20261017/egobody/cases.json"
OUT=PROJECT/"outputs/egobody_target_review_20261017"
PARAMS={"depth_scale_m":0.001/8,"valid_depth_m":[0.1,8.0],"mesh_max_3d_edge_m":0.05,
        "ray_distance_m":[0.10,8.0],"intersection_cluster_gap_m":0.04,"cluster_anchor":"closest hit, no transitive chaining",
        "perturbation_degrees":[-2,-1,1,2],"depth_consistency_m":0.03,
        "selection":"first observed continuous-triangle hit, never skip a foreground hit to seek multi-view support",
        "static_mesh_used_for_recovery":False,"missing_distance_fallback":None,
        "all_human_quality_decisions":"pending"}
CYAN="#37d5ff";GREEN="#24f3a5";YELLOW="#ffc13e";PURPLE="#b69cff"
STATE_NAMES={"candidate_multi_view":"找到交点（多机位邻近支持）","candidate_single_view":"找到交点（单机位）","no_observed_surface_hit":"未找到连续表面交点"}
DEPTH_NAMES={"supported":"深度贴合","behind_foreground":"在前景后方／可能被遮挡","in_front_of_observed_surface":"在观测表面前／需核查","outside_or_behind":"出框／相机后方","depth_hole":"深度空洞"}
START=time.monotonic()
def now():return datetime.now(timezone.utc).isoformat()
def clean(v):
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [clean(x) for x in v]
    if isinstance(v,np.ndarray):return clean(v.tolist())
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,float) and not math.isfinite(v):return None
    return v
def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(clean(obj),indent=2,ensure_ascii=False,allow_nan=False))
    tmp.replace(path)
def status(phase,**kw):
    obj={"phase":phase,"updated_utc":now(),"elapsed_s":round(time.monotonic()-START,1),**kw}
    save(OUT/"status.json",obj);print(json.dumps(obj,ensure_ascii=False),flush=True)
def trans(points,T):return np.asarray(points)@T[:3,:3].T+T[:3,3]
def load_json(path):return json.loads(Path(path).read_text())
def matrix(path):return np.asarray(load_json(path)["trans"],float)
def unit(x):return x/max(np.linalg.norm(x),1e-12)
def project(points,cam):
    p=trans(np.atleast_2d(points),cam["from_master"])
    q=p.copy()
    if cam["name"]=="ego":
        uv=np.full((len(p),2),np.nan)
        okay=p[:,2]<-1e-5
        uv[okay,0]=cam["width"]-(cam["fx"]*p[okay,0]/p[okay,2]+cam["cx"])
        uv[okay,1]=cam["fy"]*p[okay,1]/p[okay,2]+cam["cy"]
        z=-p[:,2]
    else:
        uv=cv2.projectPoints(p,np.zeros(3),np.zeros(3),cam["K"],cam["dist"])[0].reshape(-1,2)
        okay=p[:,2]>1e-5;z=p[:,2]
        uv[~okay]=np.nan
    inside=okay&np.isfinite(uv).all(1)&(uv[:,0]>=0)&(uv[:,0]<cam["width"])&(uv[:,1]>=0)&(uv[:,1]<cam["height"])
    return uv,z,inside
def camera_set(case,pv_cache):
    rec=Path(case["gaze_source"]).parts[1];cal=DATA/"calibrations"/rec/"cal_trans"
    T=matrix(cal/"holo_to_kinect12.json")
    ts=case["ego_timestamp_100ns"]
    if case["pv_source"] not in pv_cache:
        with (DATA/case["pv_source"]).open() as f:
            first=f.readline();rows=list(csv.reader(f))
        pv_cache[case["pv_source"]]=(ast.literal_eval(first),{x[0]:x for x in rows})
    (cx,cy,w,h),allpv=pv_cache[case["pv_source"]]
    row=allpv[ts];pv_to_holo=np.array(row[3:19],float).reshape(4,4)
    cams={"ego":{"name":"ego","image":case["ego"],"width":w,"height":h,"fx":float(row[1]),"fy":float(row[2]),"cx":cx,"cy":cy,
                 "from_master":np.linalg.inv(pv_to_holo)@np.linalg.inv(T),"center":trans(pv_to_holo[:3,3][None],T)[0]}}
    for rel in case["exo"]:
        name=Path(rel).parent.name
        sub_to_master=np.eye(4) if name=="master" else matrix(cal/{"sub_1":"kinect_11to12_color.json","sub_2":"kinect_13to12_color.json","sub_3":"kinect_14to12_color.json","sub_4":"kinect_15to12_color.json"}[name])
        base=DATA/"kinect_cam_params"/("kinect_"+name)
        rgb=load_json(base/"Color.json");ir=load_json(base/"IR.json")
        with Image.open(DATA/rel) as im:width,height=im.size
        depth_rel=next(x for x in case["exo_depth"] if Path(x).parent.name==name)
        depth=cv2.imread(str(DATA/depth_rel),cv2.IMREAD_UNCHANGED).astype(np.float32)*PARAMS["depth_scale_m"]
        depth_to_master=sub_to_master@np.array(ir["ext_depth2color"],float)
        cams[name]={"name":name,"image":rel,"depth_source":depth_rel,"width":width,"height":height,
                    "K":np.array(rgb["camera_mtx"],float),"dist":np.array(rgb["k"],float),"from_master":np.linalg.inv(sub_to_master),
                    "center":sub_to_master[:3,3],"depth":depth,
                    "IR":{"name":name+"_IR","width":depth.shape[1],"height":depth.shape[0],"K":np.array(ir["camera_mtx"],float),
                          "dist":np.array(ir["k"],float),"from_master":np.linalg.inv(depth_to_master)},
                    "depth_to_master":depth_to_master}
    return T,cams
def build_geometry(cams,ray_cache):
    vertices=[];triangles=[];ids=[];colors=[];stats=[]
    for camid,(name,cam) in enumerate(cams.items()):
        if name=="ego":continue
        depth=cam["depth"];h,w=depth.shape;ir=cam["IR"]
        if name not in ray_cache:
            yy,xx=np.mgrid[:h,:w]
            uv=np.stack([xx,yy],axis=-1).astype(float)
            xy=cv2.undistortPoints(uv.reshape(-1,1,2),ir["K"],ir["dist"]).reshape(h,w,2)
            ray_cache[name]=np.concatenate([xy,np.ones((h,w,1))],axis=-1)
        xyz=ray_cache[name]*depth[...,None]
        good=np.isfinite(depth)&(depth>=PARAMS["valid_depth_m"][0])&(depth<=PARAMS["valid_depth_m"][1])
        xyz_master=trans(xyz.reshape(-1,3),cam["depth_to_master"]).reshape(h,w,3).astype(np.float32)
        index=np.arange(h*w).reshape(h,w)
        triplets=[np.stack([index[:-1,:-1],index[:-1,1:],index[1:,:-1]],axis=-1).reshape(-1,3),
                  np.stack([index[:-1,1:],index[1:,1:],index[1:,:-1]],axis=-1).reshape(-1,3)]
        nfaces=0
        for ij in triplets:
            keep=good.ravel()[ij].all(1);ij=ij[keep]
            tri=xyz_master.reshape(-1,3)[ij]
            keep=(np.linalg.norm(tri[:,1]-tri[:,0],axis=1)<=PARAMS["mesh_max_3d_edge_m"])&(np.linalg.norm(tri[:,2]-tri[:,0],axis=1)<=PARAMS["mesh_max_3d_edge_m"])&(np.linalg.norm(tri[:,2]-tri[:,1],axis=1)<=PARAMS["mesh_max_3d_edge_m"])
            tri=tri[keep];nfaces+=len(tri);triangles.append(tri);ids.append(np.full(len(tri),camid,np.int16))
        # Display cloud only. Geometry above uses every valid depth pixel.
        pts=xyz_master[good];uv,z,inside=project(pts,cam)
        rgb=np.asarray(Image.open(DATA/cam["image"]).convert("RGB"))
        col=np.full((len(pts),3),145,np.uint8)
        ij=np.round(uv[inside]).astype(int);ij[:,0]=np.clip(ij[:,0],0,cam["width"]-1);ij[:,1]=np.clip(ij[:,1],0,cam["height"]-1)
        col[inside]=rgb[ij[:,1],ij[:,0]]
        step=max(1,math.ceil(len(pts)/5000))
        vertices.append(pts[::step]);colors.append(col[::step])
        stats.append({"camera":name,"depth_valid_fraction":float(good.mean()),"triangles":nfaces})
    tri=np.concatenate(triangles);camids=np.concatenate(ids)
    centers=tri.mean(1);radius=np.max(np.linalg.norm(tri-centers[:,None],axis=2),axis=1)
    return {"tri":tri,"camids":camids,"centers":centers,"radius2":(radius+1e-6)**2,
            "cloud":np.concatenate(vertices),"colors":np.concatenate(colors),"stats":stats,
            "camera_names":list(cams)}
def ray_hits(origin,direction,geo):
    d=unit(direction);delta=geo["centers"]-origin
    along=delta[:,0]*d[0]+delta[:,1]*d[1]+delta[:,2]*d[2]
    perp=delta-along[:,None]*d
    mask=(along>=PARAMS["ray_distance_m"][0]-0.05)&(along<=PARAMS["ray_distance_m"][1]+0.05)&((perp*perp).sum(1)<=geo["radius2"])
    idx=np.flatnonzero(mask)
    if not len(idx):return []
    tri=geo["tri"][idx].astype(float)
    e1=tri[:,1]-tri[:,0];e2=tri[:,2]-tri[:,0];h=np.cross(d,e2)
    a=(e1*h).sum(1);safe=np.abs(a)>1e-10
    f=np.zeros(len(a));f[safe]=1/a[safe]
    s=origin-tri[:,0];u=f*(s*h).sum(1);q=np.cross(s,e1)
    v=f*(q*d).sum(1);t=f*(q*e2).sum(1)
    okay=safe&(u>=-1e-7)&(v>=-1e-7)&((u+v)<=1+1e-7)&(t>=PARAMS["ray_distance_m"][0])&(t<=PARAMS["ray_distance_m"][1])
    raw=sorted([(float(t[j]),int(geo["camids"][idx[j]])) for j in np.flatnonzero(okay)])
    groups=[]
    for distance,camid in raw:
        if not groups or distance-groups[-1]["t_min_m"]>PARAMS["intersection_cluster_gap_m"]:
            groups.append({"t_min_m":distance,"t_max_m":distance,"distances":[distance],"cameras":set()})
        group=groups[-1];group["distances"].append(distance);group["t_max_m"]=distance
        group["cameras"].add(geo["camera_names"][camid])
    result=[]
    for g in groups:
        # Closest actual triangle intersection, never average onto empty space.
        t=g["t_min_m"]
        result.append({"distance_m":t,"point_master_m":origin+t*d,"cameras":sorted(g["cameras"]),
                       "camera_support":len(g["cameras"]),"cluster_range_m":[g["t_min_m"],g["t_max_m"]]})
    return result
def depth_evidence(point,cams):
    result=[]
    for name,cam in cams.items():
        if name=="ego":continue
        uv,z,inside=project(np.asarray(point)[None],cam["IR"])
        record={"camera":name,"IR_projection_px":uv[0],"point_depth_m":float(z[0])}
        if not inside[0]:record["classification"]="outside_or_behind"
        else:
            u,v=np.round(uv[0]).astype(int);h,w=cam["depth"].shape
            u=int(np.clip(u,0,w-1));v=int(np.clip(v,0,h-1))
            patch=cam["depth"][max(0,v-1):v+2,max(0,u-1):u+2]
            valid=patch[np.isfinite(patch)&(patch>0)]
            center=float(cam["depth"][v,u])
            if center<=0 or not math.isfinite(center):
                record["classification"]="depth_hole"
            else:
                gap=float(z[0]-center);tol=max(PARAMS["depth_consistency_m"],0.01*float(z[0]))
                record.update({"observed_depth_m":center,"signed_depth_gap_m":gap,"tolerance_m":tol,
                               "valid_3x3_pixels":len(valid),"patch_depth_span_m":float(np.ptp(valid)) if len(valid) else None,
                               "classification":"supported" if abs(gap)<=tol else "behind_foreground" if gap>tol else "in_front_of_observed_surface"})
        result.append(record)
    return result
def load_gaze_rows(path):
    return {row[0]:row for row in csv.reader(path.open())}
def text_font(size=22):
    for path in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf","/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"]:
        if Path(path).exists():return ImageFont.truetype(path,size)
    return ImageFont.load_default()
FONT=text_font()
def mark_image(cam,origin,direction,recovered,recorded,depth=False):
    if depth:
        d=cam["depth"];good=np.isfinite(d)&(d>0);valid=d[good]
        lo,hi=np.percentile(valid,[5,95]) if len(valid) else (0,1)
        x=np.clip((d-lo)/max(hi-lo,1e-8),0,1);x[~good]=0
        rgb=cv2.applyColorMap((x*255).astype(np.uint8),cv2.COLORMAP_TURBO)[:,:,::-1].copy();rgb[~good]=0
        image=Image.fromarray(rgb);pr=cam["IR"];factor=0.5
    else:
        image=Image.open(DATA/cam["image"]).convert("RGB");pr=cam;factor=1
    draw=ImageDraw.Draw(image)
    samples=origin+np.linspace(0.1,6,200)[:,None]*direction
    uv,z,inside=project(samples,pr)
    for j in range(len(uv)-1):
        if inside[j] and inside[j+1]:draw.line([tuple(uv[j]),tuple(uv[j+1])],fill=CYAN,width=max(1,int(3*factor)))
    annotations=[]
    for label,point,color,shape in [("EYE",origin,CYAN,"circle"),("REC",recorded,YELLOW,"cross"),("SURF",recovered,GREEN,"circle")]:
        if point is None:continue
        uv,z,inside=project(np.asarray(point)[None],pr);p=uv[0]
        annotations.append({"label":label,"uv_px":p,"camera_depth_m":z[0],"inside":bool(inside[0])})
        if not inside[0]:continue
        x,y=p;r=11*factor
        if shape=="cross":
            draw.line((x-r,y-r,x+r,y+r),fill=color,width=4);draw.line((x-r,y+r,x+r,y-r),fill=color,width=4)
        else:draw.ellipse((x-r,y-r,x+r,y+r),outline=color,width=max(2,int(4*factor)))
        draw.text((x+13*factor,y-22*factor),label,fill=color,font=text_font(max(12,int(23*factor))),stroke_width=1,stroke_fill="black")
    return image,annotations
def fmt(value,digits=3):
    return "—" if value is None else f"{value:.{digits}f}"
def write_case_page(case,result,folder,cloud,colors,cams):
    simple={k:v for k,v in result.items() if k not in ["camera_arrays"]}
    payload={"origin":result["eye_master_m"],"direction":result["ray_unit_master"],"recorded":result["recorded_point_master_m"],
             "hit":result["recovered_point_master_m"],"clusters":result["intersections"],
             "perturb":result["perturbation"]["rays"],"cloud":cloud.round(4),"colors":colors,
             "cameras":[{"name":k,"center":v["center"]} for k,v in cams.items()]}
    record=fmt(result["recorded_distance_m"]);hit=fmt(result["recovered_distance_m"])
    signed=fmt(result["recorded_to_recovered_distance_m"])
    heading=f'{result["action"]} · {case["frame"]} · {case["case_id"]}'
    page=['<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
          '<title>'+html.escape(heading)+'</title><link rel="stylesheet" href="../../assets/review.css">',
          '<script src="../../plotly.min.js"></script><a href="../../index.html">← 返回 30 个时刻</a>',
          '<h1>'+html.escape(heading)+'</h1>',
          '<p>青色 EYE / 线：官方眼点和射线；黄色 REC ×：按原记录正距离生成；绿色 SURF ○：同步 RGB-D 表面首个交点；紫色：射线偏转后的交点。所有点均不是模型预测，也尚未确认可靠 GT。</p>',
          '<p>缺距离不补 1m；不把多个交点平均，不跨深度空洞补面。图可点开查看原分辨率。</p>',
          f'<p>记录距离 <b>{record} m</b> · 表面恢复距离 <b>{hit} m</b> · 两点相距 <b>{signed} m</b> · gaze/RGB 时间差 {case["gaze_rgb_dt_ms"]:.3f} ms</p>',
          f'<p>首交点邻近簇来源 {html.escape(str(result["first_cluster_cameras"]))}；这不是独立准确率证明。±1°/±2° 共 8 次偏转：有交点 {result["perturbation"]["hit_count"]}/8，最大位移 {fmt(result["perturbation"]["max_displacement_m"])} m。人工结论：待审核。</p>',
          '<h2>同步画面与深度：检查落点、人物遮挡和配准</h2><div class="views">']
    for k,cam in cams.items():
        view=result["projections"][k]
        page.append('<section><h3>'+html.escape(k)+'</h3>')
        page.append(f'<a href="{k}_rgb.jpg" target="_blank"><img src="{k}_rgb.jpg" loading="lazy" alt="{k} RGB gaze projection"></a>')
        labels=" · ".join(x["label"]+(" 画面内" if x["inside"] else " 出框/相机后方") for x in view["rgb"])
        page.append("<p>"+labels+"</p>")
        if k!="ego":
            page.append(f'<a href="{k}_depth.jpg" target="_blank"><img src="{k}_depth.jpg" loading="lazy" alt="{k} sensor depth"></a>')
        page.append("</section>")
    page+=['</div><h2>3D：射线、真实深度表面和交点（米）</h2><div id="scene3d" aria-label="3D sensor surfaces and gaze ray"></div>',
           '<p>拖动旋转、滚轮缩放；点击图例开关。彩色点云仅为显示抽稀，求交使用全部有效深度像素构造的连续三角面；无静态网格或预测建图补洞。</p>',
           '<h2>逐机位深度证据</h2><p>深度差 = 候选点的 IR 相机 z − 该 IR 像素实测 z。正差较大：点在前景后；负差较大：点浮在已观测表面前。被遮挡的机位不能直接当反证。</p>',
           '<div class="scroll"><table><thead><tr><th>点</th><th>机位</th><th>状态</th><th>点 z (m)</th><th>实测 z (m)</th><th>深度差 (m)</th></tr></thead><tbody>']
    for label,rows in [("SURF",result["recovered_depth_evidence"]),("REC",result["recorded_depth_evidence"])]:
        for row in rows:
            page.append("<tr>"+"".join("<td>"+html.escape(x)+"</td>" for x in [label,row["camera"],DEPTH_NAMES[row["classification"]],fmt(row.get("point_depth_m")),fmt(row.get("observed_depth_m")),fmt(row.get("signed_depth_gap_m"))])+"</tr>")
    page+=['</tbody></table></div><details><summary>所有交点、坐标与敏感性记录</summary><pre>'+html.escape(json.dumps(clean(simple),ensure_ascii=False,indent=2))+'</pre></details>',
           '<script id="case-data" type="application/json">'+json.dumps(clean(payload),ensure_ascii=False,separators=(",",":")).replace("</","<\\/")+'</script>',
           '<script src="../../assets/review.js"></script></html>']
    (folder/"index.html").write_text("\n".join(page))
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for name,target in [("plotly.min.js",PROJECT/"outputs/candidate_coverage_review_v1/plotly.min.js")]:
        p=OUT/name
        if not p.exists():p.symlink_to(target)
    cases=load_json(SOURCE);plan=load_json(DATA/"audit/pilot_selection.json")
    action={x["recording_name"]:x["action"] for x in plan}
    save(OUT/"parameters.json",PARAMS)
    gaze_cache={};pv_cache={};ray_cache={};results=[]
    for i,case in enumerate(cases):
        rec=Path(case["gaze_source"]).parts[1];folder=OUT/"cases"/(rec+"_"+str(case["frame"]))
        folder.mkdir(parents=True,exist_ok=True);status("recovering",case=i+1,total=len(cases),recording=rec,frame=case["frame"])
        if case["gaze_source"] not in gaze_cache:gaze_cache[case["gaze_source"]]=load_gaze_rows(DATA/case["gaze_source"])
        row=gaze_cache[case["gaze_source"]][case["gaze_timestamp_100ns"]]
        gaze=np.array(row[852:861],float)
        if int(float(row[851]))!=1 or abs(gaze[3]-1)>1e-4 or abs(gaze[7])>1e-4:raise ValueError("Unexpected gaze homogeneous convention")
        T,cams=camera_set(case,pv_cache)
        origin=trans(gaze[:3][None],T)[0];direction=unit(T[:3,:3]@unit(gaze[4:7]))
        recorded_distance=float(gaze[8]) if np.isfinite(gaze[8]) and gaze[8]>0 else None
        recorded=None if recorded_distance is None else origin+direction*recorded_distance
        geo=build_geometry(cams,ray_cache)
        hits=ray_hits(origin,direction,geo);recovered=np.asarray(hits[0]["point_master_m"]) if hits else None
        t=hits[0]["distance_m"] if hits else None
        basis_a=unit(np.cross(direction,[0,1,0]))
        if np.linalg.norm(basis_a)<1e-8:basis_a=unit(np.cross(direction,[1,0,0]))
        basis_b=unit(np.cross(direction,basis_a))
        perturb=[]
        for axis,basis in [("a",basis_a),("b",basis_b)]:
            for angle in PARAMS["perturbation_degrees"]:
                d=unit(direction*math.cos(math.radians(angle))+basis*math.sin(math.radians(angle)))
                ph=ray_hits(origin,d,geo);p=ph[0]["point_master_m"] if ph else None
                perturb.append({"axis":axis,"angle_deg":angle,"direction":d,"point_master_m":p,"distance_m":ph[0]["distance_m"] if ph else None,
                                "displacement_m":float(np.linalg.norm(p-recovered)) if p is not None and recovered is not None else None})
        shifts=[p["displacement_m"] for p in perturb if p["displacement_m"] is not None]
        result={"case_id":case["case_id"],"recording":rec,"frame":case["frame"],"action":action[rec],
                "eye_master_m":origin,"ray_unit_master":direction,"recorded_distance_m":recorded_distance,
                "recorded_point_master_m":recorded,"recovered_distance_m":t,"recovered_point_master_m":recovered,
                "recorded_to_recovered_distance_m":float(np.linalg.norm(recorded-recovered)) if recorded is not None and recovered is not None else None,
                "first_cluster_cameras":hits[0]["cameras"] if hits else [],"first_cluster_camera_support":hits[0]["camera_support"] if hits else 0,
                "intersections":hits,"perturbation":{"rays":perturb,"hit_count":sum(p["point_master_m"] is not None for p in perturb),
                "max_displacement_m":max(shifts) if shifts else None,"median_displacement_m":float(np.median(shifts)) if shifts else None},
                "recovered_depth_evidence":depth_evidence(recovered,cams) if recovered is not None else [],
                "recorded_depth_evidence":depth_evidence(recorded,cams) if recorded is not None else [],
                "depth_geometry":geo["stats"],"gaze_rgb_dt_ms":case["gaze_rgb_dt_ms"],"human_review":"pending","verified_target_gt":False,
                "status":"no_observed_surface_hit" if not hits else "candidate_multi_view" if hits[0]["camera_support"]>=2 else "candidate_single_view",
                "source_case":case,"case_page":str((folder/"index.html").relative_to(OUT)),"projections":{}}
        tiles=[]
        for name,cam in cams.items():
            im,annotations=mark_image(cam,origin,direction,recovered,recorded)
            im.save(folder/(name+"_rgb.jpg"),quality=91)
            result["projections"][name]={"rgb":annotations}
            small=im.copy();small.thumbnail((640,360))
            tile=Image.new("RGB",(640,400),"#17243c");tile.paste(small,(0,40))
            ImageDraw.Draw(tile).text((10,8),name,fill="white",font=FONT);tiles.append(tile)
            if name!="ego":
                im,a=mark_image(cam,origin,direction,recovered,recorded,depth=True);im.save(folder/(name+"_depth.jpg"),quality=91)
                result["projections"][name]["depth"]=a
        sheet=Image.new("RGB",(1920,400*math.ceil(len(tiles)/3)),"#17243c")
        for j,tile in enumerate(tiles):sheet.paste(tile,((j%3)*640,(j//3)*400))
        sheet.save(folder/"overview.jpg",quality=91)
        save(folder/"result.json",result)
        np.savez_compressed(folder/"display_cloud.npz",xyz=geo["cloud"],rgb=geo["colors"])
        write_case_page(case,result,folder,geo["cloud"],geo["colors"],cams)
        results.append(clean(result))
        save(OUT/"cases.json",results)
        del geo
    summary={"completed_utc":now(),"cases":len(results),"recorded_positive":sum(x["recorded_distance_m"] is not None for x in results),
             "recovered_candidates":sum(x["recovered_distance_m"] is not None for x in results),
             "counts_by_status":dict(Counter(x["status"] for x in results)),"human_accepted":None,"trusted_gt_count":None,
             "human_review":"pending","note":"sensor-surface recovery candidates, not validated GT; a hit is not proof of gaze accuracy",
             "by_recording":{}}
    for rec in action:
        rows=[x for x in results if x["recording"]==rec]
        summary["by_recording"][rec]={"action":action[rec],"cases":len(rows),"candidates":sum(x["recovered_distance_m"] is not None for x in rows),
                                    "missing_recorded_distance_candidates":sum(x["recorded_distance_m"] is None and x["recovered_distance_m"] is not None for x in rows)}
    save(OUT/"summary.json",summary)
    page=['<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>EgoBody 3D 落点审查</title><link rel="stylesheet" href="assets/review.css">',
          '<h1>EgoBody：30 个时刻的 3D 落点审查</h1><p>青线：官方眼动射线；黄 ×：原记录正距离生成的点；绿 ○：同步深度表面首个交点；紫色：±1°/±2°偏转后的交点。缺距离不补 1m。所有恢复点均待审核，不是可靠 GT。</p>',
          '<p>请优先检查：绿点是否落在真实目标上？是否穿过人物落到背景？黄色记录点是否悬空？紫色点是否跨物体跳变？点开案例可看全部 Exo 画面、深度和可旋转 3D。</p>',
          '<p>'+html.escape("；".join(STATE_NAMES[k]+"："+str(v) for k,v in summary["counts_by_status"].items()))+' · 不按机位重复计数。</p>']
    for rec,action_name in action.items():
        page.append("<h2>"+html.escape(action_name+" · "+rec)+"</h2><div class='cases'>")
        for x in results:
            if x["recording"]!=rec:continue
            base=str(Path(x["case_page"]).parent)
            page.append(f'<a class="case" href="{x["case_page"]}"><img src="{base}/overview.jpg" loading="lazy" alt="frame {x["frame"]} multiview"><b>frame {x["frame"]}</b><span>{STATE_NAMES[x["status"]]}</span><span>记录 {fmt(x["recorded_distance_m"])} m · 恢复 {fmt(x["recovered_distance_m"])} m</span><span>偏转最大位移 {fmt(x["perturbation"]["max_displacement_m"])} m</span></a>')
        page.append("</div>")
    page.append('<h2>建议先看这四例</h2><p><a href="cases/recording_20220312_S28_S29_03_1330/index.html">记录与表面接近：教学 1330</a> · <a href="cases/recording_20220315_S21_S30_02_1654/index.html">两点相差超过 1 米：学习 1654</a> · <a href="cases/recording_20210907_S02_S01_01_2840/index.html">偏转后跳变：聊天 2840</a> · <a href="cases/recording_20210907_S02_S01_01_1551/index.html">有记录距离但未找到交点：聊天 1551</a></p>')
    page.append('<p><a href="summary.json">统计</a> · <a href="parameters.json">恢复规则</a> · <a href="cases.json">完整记录</a></p></html>')
    (OUT/"index.html").write_text("\n".join(page))
    status("complete",**summary)
if __name__=="__main__":
    try:main()
    except Exception as e:
        status("failed",error_type=type(e).__name__,error=str(e));raise
