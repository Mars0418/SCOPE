> 当前状态：此入口的旧 GT/划分已作废；仅保留历史索引诊断。候选点噪声已关闭，必须基于全量新 GT 重建清单和划分后才能训练。

# EgoBody device-eye v2

2026-10-27 用户指定：后续 EgoBody 全部保留场景统一使用设备头部位置作为眼点代理，头框由同一位置生成。
该位置是同一 _head_hand_eye.csv 行中 row[1:17].reshape(4,4)[:3,3] 经 holo_to_kinect12 变换；不使用旧 gaze origin 或 PV 相机中心。

- 原 recorded gaze target 与 both + gap < 10 cm 筛选不变；不平移旧 gaze 射线另造 GT。
- 保留 noh52 的 51,213 个样本及所有划分归属；seminar_h52 继续排除。
- 头框沿用 30 cm × 30 cm 投影框，设备点在框内 (0.5, 0.4)；不是官方 bbox。
- 眼点投影再三角化只是坐标一致性检查，不是独立眼点检测精度验证。
- 新缓存位于 outputs/egobody_device_eye_v2/cache；不得复用旧眼点/GaT/WSE缓存。
- Pi3X、一致性过滤、WSE400、N025、网络和损失保持现行定义。已发现过滤后严重稀疏样本；
  切换眼点本身不会修复该几何问题，正式新实验前仍需解决。
- 本次只建立新入口及位姿索引，不自动提交训练；旧训练按用户要求已停止。

服务器运行顺序（PYTHONPATH=src，解释器 envs/selfmvgte/bin/python）：
1. -m experiments.egobody_device_eye_v2.prepare index
2. 授权单 GPU Slurm 作业运行 prepare pilot；检查预览及 checks pilot。
3. protocol.freeze_raw()，再运行 prepare extract（分片）和 prepare finalize。
4. 显式给定后续实验 seeds 后调用 protocol.freeze_training(seeds=[...])。
   不自动恢复之前削减的 seed，不重排既有划分。
5. inputs split/calibrate/candidates/finalize；候选准备每节点最多16路×4CPU。
6. checks formal 通过后按指定 fold/seed 执行 run task。
所有 GPU 新任务限 gpu03/gpu07，正式提交前重新审计队列与资源。
index 只需 CPU；正式 GPU 特征、候选和训练检查尚未执行。

2026-10-27 后续纠正：N025 已关闭；先前保持旧 GT/划分的清单已作废并受代码保护，不能用于训练。全量新 GT 在 outputs/egobody_device_gt_20261027 重算；新筛选及划分须基于新 GT 另建，尚未生成。
