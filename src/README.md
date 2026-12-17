# Current approved v2 pipeline

RetinaFace-R50 eye triangulation with timestamp fallback; MapAnything geometry; eye-centred P95 bound; full frozen feature maps and paired per-epoch ray-distance jitter. Validation/test use uniform sampling. Original Gaze-LLE, GaT and the learned decoder remain.

- Plan: [v2 execution plan](/mnt/gpu09/disk1/zhuzhenghan/3DCVGTE/src/docs/Self-MVGTE_v2_执行计划.md).
- Configs: `configs/mvgt_preprocess_v2.json`, `configs/mvgt_train_v2.json`.
- 18 tests and real paired jitter optimization passed. Full preprocessing, paired training, evaluation and audit completed; see docs/Self-MVGTE_v2_实验交付.md.
- All files remain on the server. 3D units remain raw calibration units, not verified metres/cm.
- The completed v1 results below are historical, not v2 metrics.

# Self-MVGTE 首轮真实数据重实现

这是可审查的工程重实现，不是作者发布代码。已跑通真实 MVGT 图像预处理、两种 2D 监督的同架构训练、3D/2D/in-out 评测和六视角对照展示。当前只做 Kitchen 留出这一折；不能作为论文四折平均的精确复现。

## 本轮协议

- 原版 Gaze-LLE ViT-L/14 in/out 权重生成伪 2D 标签；DINOv2、GaT、DA3 权重和源码来源见资产 manifest。
- 输入固定为相同的图像、相机标定、头框近似眼点、多视角估计方向、相对深度，以及预采样 1200 个查询点与特征。
- `pseudo` 组使用 Gaze-LLE 的 2D/in-out 监督；`gt` 组只将这两项替换成正式 2D/in-out GT。网络、KL+BCE、seed42、初始化、采样点、batch 顺序、Adam1e-4、batch8、100 epoch 上限与 patience10 都相同。
- 两组在共同标签可用集合上训练：1234 train、208 val；此受控对照使用 GT 可用性筛选，但伪组不使用 GT 位置训练。测试保留 Kitchen 全部 582 个输入有效样本。
- 各组按自己的验证 KL+BCE 选择 checkpoint，允许不同 early-stop epoch。不用测试 GT 选模型，不用 GT 是否落在视锥内筛数据。
- 发布的 3D eye/target 只在评测读取，不作网络输入或 3D 回归监督。GT 组是有监督对照，不称自监督。
- 物理长度单位未核实：当前所有 3D 距离只标 `raw_calibration_unit`，不能写成米或厘米。历史字段名 `*_m` 不代表本轮数值已换算为米。

## 已有产物

工程实体：`/mnt/gpu09/disk1/zhuzhenghan/3DCVGTE`。登录入口 `/home/hanyt22/zzh/3DCVGTE` 在计算节点不可见，执行统一用实体路径。

- `outputs/mvgt_preprocessed_v1`：冻结的 13 个真实输入，最小链路测试，不是正式成绩。
- `outputs/mvgt_preprocessed_full_v1`：2150 ready、142 输入失败（可用头部不足两视角）；train1344/val224/test582。索引、2D 标签与评测 GT 独立保存。
- `outputs/compare_minimal_v1/evaluation`：已完成最小训练、评测与 HTML/montage。
- `outputs/compare_full_v1`：共同协议、共享初始化、两组训练产物、全量评测目录。实际状态以各组 `run.json` 与评测 `metrics.json` 为准，不因代码已实现而声称实验完成。
- `outputs/mvgt_diagnostics/kitchen_candidate_coverage.json`：评测专用候选覆盖诊断，不参与训练或筛选。

每组保留 `history.json`（全部 epoch 的加权平均损失、有效监督计数和顺序 hash）、`best.pt`、`run.json`。评测输出 `metrics.json`、逐样本 `predictions_*.jsonl`、`gallery.json`、`index.html` 和六视角 `montages`。展示挑选 best/median/worst 的规则记录在 gallery；GT 只画有效 2D 标注，镜头后方预测不画为图内点。

## 重复执行：仅服务器

既有数据和缓存已完成，本流程不重复做 ZIP/数据完整性检查。新实验请使用新的输出目录，避免覆盖正在运行的产物。

```bash
P=/mnt/gpu09/disk1/zhuzhenghan/3DCVGTE
cd "$P/src"
PY="$P/envs/selfmvgte/bin/python"
CFG="$P/src/configs/mvgt_train_raw_v1.json"
PRE="$P/outputs/mvgt_preprocessed_full_v1"
RUN="$P/outputs/compare_full_rerun_v1"
mkdir -p "$RUN"
"$PY" -m unittest discover -s tests -v
"$PY" -m cvgte.cli --config "$CFG" status
"$PY" -m cvgte.cli --config "$CFG" prepare-comparison \
  --manifest "$PRE/manifest.jsonl" --labels2d "$PRE/labels2d.jsonl" --output "$RUN"

A=$(sbatch --parsable --output="$RUN/pseudo_%j.log" \
  scripts/train_comparison.sbatch pseudo "$RUN/comparison.json" "$RUN/pseudo")
B=$(sbatch --parsable --output="$RUN/gt_%j.log" \
  scripts/train_comparison.sbatch gt "$RUN/comparison.json" "$RUN/gt")
sbatch --dependency="afterok:$A:$B" --output="$RUN/evaluation_%j.log" \
  scripts/evaluate_comparison.sbatch "$RUN/paired_manifest.jsonl" \
  "$PRE/labels2d.jsonl" "$PRE/evaluation_only.jsonl" \
  "$RUN/pseudo/best.pt" "$RUN/gt/best.pt" "$RUN/evaluation"
```

每个训练 runner 先做真实 minibatch 有限梯度/损失下降 smoke，再完整训练。所有 GPU 任务通过 Slurm 申请一张 RTX5090；不直接占他人 GPU。共享初始化与 manifest/标签 SHA 在训练启动核验。

如重新预处理，请用锁定配置 `configs/mvgt_preprocess.json` 和独立的 `scripts/prepare_mvgt.py --help` 查看真实入口；旧 `cvgte.cli prepare` 占位命令已移除。环境通过项目自己的 .pth 只读复用既有 rdt/PyTorch，额外依赖在 `envs/selfmvgte`，不改原环境。

## 指标与局限

- 2D：只评估有效、可见 GT 坐标的归一化欧氏距离；另报头部可见子集。
- in/out：有效官方标签的 AP，平分排序分数按阈值聚合。
- 3D：有效三角化 target 的 raw-unit 距离与角度（角度评测使用 GT eye，仅限评测）。
- 第一版头框0.5宽/0.4高近似眼点、固定而非训练 jitter 的查询点、DA3 相对深度尺度对齐、CNN 默认宽度、z/scene_scale 无量纲 gate 均为工程选择，不冒充论文精确实现。
- 已有候选覆盖诊断表明估计方向+固定视锥会限制性能；即使 GT 监督也不能保证拟合锥外目标。未把此类样本排除以美化成绩。
- 仍需核实物理单位、完善眼点/方向估计，并开展剩余场景留出折及论文一致性实验。首轮结果不能直接与论文 Table 5 四折平均等同。

来源：[Self-MVGTE](https://arxiv.org/html/2609.07415v1)、[Gaze-LLE](https://github.com/fkryan/gazelle)、[GaT](https://github.com/idiap/gaze3d)、[DA3](https://github.com/ByteDance-Seed/Depth-Anything-3)、[MVGT loader](https://github.com/cvlab-stonybrook/multi-view-gte/blob/main/data/dataset_multiview.py)。
