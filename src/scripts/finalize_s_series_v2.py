"""One-shot post-Slurm delivery. Marks missing results explicitly; no retraining."""
import json
import subprocess
import sys
from pathlib import Path
ROOT = Path("/mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project")
OUT = ROOT / "outputs/s_series_v2"

def main():
    subprocess.run([sys.executable, str(ROOT/"src/scripts/summarize_s_series_v2.py")], check=True)
    result = json.loads((OUT/"summary.json").read_text())
    finished = result["highres_complete"]
    features = {}
    for scene in ["Commons", "Kitchen", "Lab", "Shop"]:
        p = ROOT/f"outputs/encoder_features_v2/extract_{scene}.json"
        features[scene] = json.loads(p.read_text()) if p.exists() else {"status":"missing"}
    status = dict(status="complete" if finished else "incomplete_or_failed",
        features={s: {k:v.get(k) for k in ["status","done","total","seconds"]} for s,v in features.items()},
        note="One-shot finalizer after the extraction/training job dependencies ended.",
        report=str(ROOT/"src/docs/S系列与A3伪标签_交付.md"))
    (OUT/"delivery_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2))
    report_paths=[OUT/"summary.md", ROOT/"src/docs/S系列与A3伪标签_交付.md"]
    for p in report_paths:
        text=p.read_text()
        if not finished:
            text=text.replace("运行中 |", "未完成：检查日志 |")
        else:
            text=text.replace("后续建议：先确认 S1 高分辨率是否改善；",
                "后续建议：S1 已完成，本表只报告锁定的 seed42；")
        p.write_text(text)
    plan=ROOT/"src/docs/S系列_对齐与执行计划.md"
    marker="<!-- automatic-final-status -->"
    text=plan.read_text().split(marker)[0].rstrip()
    note="*新增 S1 的四场景特征、四折训练、评价及汇总均已完成。*" if finished else          "新增 S1 未完整完成；详见 outputs/s_series_v2/delivery_status.json 和 logs，不将缺失结果视为成功。"
    plan.write_text(text+"\n\n"+marker+"\n"+note+"\n")
    print(json.dumps(status, ensure_ascii=False, indent=2))
    if not finished:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
