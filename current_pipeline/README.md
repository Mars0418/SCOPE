# 4090 全流程推理入口

此目录是待验证的发布候选；只有 release.json 的 verified 和 deployment_verified 均为 true、且上级 deployment.json 完成，才代表已经启用。

当前范围仅是 SCOPE 推理优化；补实验由其他任务负责。

数据集已有的头框、相机标定和样本元数据作为输入；GFIE 沿用标注眼点，EgoBody 沿用设备位姿眼点代理，MVGT 逐帧运行 RetinaFace 后做几何融合。此入口不包含新增的人物检测流程。样本索引解析和模型加载在计时循环外。

## 数据流和优化范围

1. 逐帧读取原始 RGB（EgoBody、GFIE 同时读取实测深度）。
2. 根据静态标定生成或复用去畸变映射。高分辨率图像只重映射 GaT / RetinaFace 需要的头部区域，供 Pi3X / SigLIP2 的小分辨率图像仍覆盖完整场景。
3. GaT 在当前帧重新预测初始方向；MVGT 重新进行 RetinaFace 眼点估计和 Pi3X 重建；所有数据集重新运行 SigLIP2。
4. 按正式协议处理几何、逐像素最近表面、候选和遮挡，最后运行正式 seed42 SCOPE 权重。
5. 原始图像、深度预测、特征、候选和模型输出均不跨帧复用。

depth_alignment_zbuffer 把当前帧各 Kinect 的实测点投到每个 RGB 相机，每个像素保留最近的正深度。它给模型判断“此候选是否被这个相机前方的表面挡住”提供依据，和从眼点筛选可见候选是两个不同的判断。不能直接删除，也不能只投影400候选来替代完整表面。GFIE 输入已经是对齐深度，不需要此多相机阶段。本实现只改变计算方法：独立相机并行、C++ 最近深度归约，保留原来的坐标、舍入、掩码和空洞规则。

## 已启用后的调用方式

入口：/mnt/nas/users/zhuzhenghan/SCOPE/script/project/scope_raw.sh

在 Slurm 分配的 4090 环境中调用，例如：

    scope_raw.sh --dataset MVGT --fold Commons --sample-id Commons/03_27_2/0042 --output /mnt/nas/users/zhuzhenghan/SCOPE/results/my_raw_inference

GFIE 的 fold 为 official；EgoBody 为 wearer10；MVGT 必须明确选择 Commons、Kitchen、Lab 或 Shop。sample-id 可重复指定，也可通过 --sample-list 提供包含唯一 sample_id 的 JSON 数组。默认 warmup=3、repeats=1；程序不会自行启动训练或提交 Slurm。

输出目录必须是服务器 SCOPE 内的新目录。每帧保存预测 NPZ、输入/输出哈希、分阶段耗时与实际候选数，汇总保存 summary.json。只载入当前推理流程的一套模型，显存统计与同时驻留两套模型的配对性能测试分开。单帧入口检查用于确认发布代码和输出；它的少量样本显存不能冒充128帧峰值。

## 计时范围

每帧同步阶段计时包含原始读取、完整网络前向和候选生成。模型加载和 warmup 不计入稳态耗时；warmup 单独记录，后续首次遇到新标定时的映射构建仍计入对应帧；哈希、预测序列化和文件输出不计入每帧延迟。读取时不清除操作系统/NAS缓存，报告的是常规运行中的文件读取，不是冷盘性能。

依赖环境 /mnt/nas/users/zhuzhenghan/SCOPE/env/scope-runtime，适配源码与资源路径视图 /mnt/nas/users/zhuzhenghan/SCOPE/runtime/4090_project。当前仅验证正式 seed42 checkpoint；本次为工程一致性检查，不是双 seed 科学补实验。

源码哈希、完整128帧×5次证明及发布入口检查记录保存在上级实验目录；冻结历史源码和旧计时结果保持原样。基线已包含之前的候选生成优化，本轮收益不能和旧5090耗时直接混算。

一致性结论适用于本次新服务器相同软件环境下的优化前后对照，覆盖每数据集128帧×5次；不将其写成三个数据集全量测试，也不声称已经逐位核对旧5090运行输出。


2026-11-23 MVGT update: ordered four-worker RGB decoding and CPU geometry/candidate work overlapping SigLIP2. GFIE and EgoBody code unchanged. Combined overlap stage is one interval; use synchronized wall time for total latency. Evidence: /mnt/nas/users/zhuzhenghan/SCOPE/script/experiments/rgb_geometry_overlap_20261123
