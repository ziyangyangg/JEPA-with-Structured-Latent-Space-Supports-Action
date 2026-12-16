# Frozen model sources

[Index](README.md) · [Tensor guide](../ARCHITECTURE.md)
## [exwm_core/model/d293_experts.py](../../exwm_core/model/d293_experts.py)

Read-only B11/B12 action targets for an existing, separately authorized H0.

| Symbol and definition | Contract |
|---|---|
| [`class D293Experts`](../../exwm_core/model/d293_experts.py#L22) | Index the approved v1 projection once per worker. No extraction to disk. |
| [`D293Experts.__init__(self, archive: Path, *, parents: frozenset[str])`](../../exwm_core/model/d293_experts.py#L32) | Load an approved tar archive for the supplied parent set. Build the in-memory command index. |
| [`D293Experts.__init__.read(name)`](../../exwm_core/model/d293_experts.py#L42) | Read one named member as a byte stream without extracting an archive. |
| [`D293Experts.__init__.rows(name)`](../../exwm_core/model/d293_experts.py#L45) | Read a Parquet member from that stream as Python records. |
| [`D293Experts.targets(self, keys: tuple[SampleKey, ...], horizon: int=8) → FlowTargets`](../../exwm_core/model/d293_experts.py#L65) | Join H0 by immutable parent, episode and step. No row-order assumption. |

## [exwm_core/model/decoder.py](../../exwm_core/model/decoder.py)

EX-WM V9 单时刻解码器，负责场景读出、语言指称、离线标注和训练监督。设计见 DECODER_DESIGN.md。

| Symbol and definition | Contract |
|---|---|
| [`class DecoderConfig`](../../exwm_core/model/decoder.py#L52) | 指定共享层、空间查询、像素头、语义词表、梯度开关和可选视觉标定，不改变输入的 32×96 布局。<br>`width: int, heads: int, query_layers: int, pixel_mode: Literal['patch', 'resize_conv'], rgb_backprop: bool, local_mixing: bool, min_depth_m: float, query_stride: int, pixel_width: int, max_views: int, stem_mode: Literal['linear', 'mixed'], spatial_mode: Literal['linear', 'query'], rgb_mode: Literal['direct', 'wan', 'off'], depth_mode: Literal['axial', 'log', 'off'], instances: Literal['off', 'point_id', 'dense'], visibility: bool, descriptor_width: int, object_width: int, semantic_layers: tuple[int, ...], semantic_fusion: Literal['concat', 'mean'], categories: tuple[str, ...], relation_labels: tuple[str, ...], use_topology: bool, text_width: int, goal_backprop: bool, roles: tuple[str, ...], operations: tuple[str, ...], goal_predicates: tuple[str, ...], visual_rms: float &#124; None` |
| [`DecoderConfig.__post_init__(self) → None`](../../exwm_core/model/decoder.py#L93) | 在创建网络前检查本配置的尺寸、步幅、模式、梯度开关、取层顺序、词表唯一性及各分支依赖。 |
| [`DecoderConfig.semantic_width(self) → int`](../../exwm_core/model/decoder.py#L172) | 由本配置的 semantic_layers 和 semantic_fusion 计算空间语义通道数 Ds。 |
| [`class ViewLayout`](../../exwm_core/model/decoder.py#L185) | 描述输出视角 view_ids 的顺序和像素高宽 height、width，无图像、位姿或可见性数据。<br>`view_ids: tuple[int, ...], height: int, width: int` |
| [`ViewLayout.__post_init__(self) → None`](../../exwm_core/model/decoder.py#L196) | 检查本次请求至少含一个视角，编号为互异的非负整数，高宽为正整数。具体可用分辨率由 _decode 检查。 |
| [`class ViewCalibration`](../../exwm_core/model/decoder.py#L207) | 按 layout 的相机顺序提供内参、相机到参考系的位姿、各自有效位和位姿来源，用于深度反投影。<br>`layout: ViewLayout, reference_frame: ReferenceFrame, intrinsics: Tensor, intrinsics_valid: Tensor, reference_from_camera: Tensor, pose_valid: Tensor, pose_source: Literal['observed', 'static', 'predicted']` |
| [`class InstructionTokens`](../../exwm_core/model/decoder.py#L224) | 封装外部语言模型生成的 values [B,L,Dt] 和有效位 valid [B,L]，不含对象编号、角色标签或像素。<br>`values: Tensor, valid: Tensor` |
| [`class SampleKey`](../../exwm_core/model/decoder.py#L235) | 由读取记录生成的样本身份，包含母样本、世界、根、分支、步数、接口、坐标系、视角、来源版本和命令摘要。<br>`parent: str, world: int, root: str, branch: str, horizon: int, interface: RobotInterface, reference_frame: ReferenceFrame, view_ids: tuple[int, ...], source_version: str, command_digest: str` |
| [`SampleKey.__post_init__(self)`](../../exwm_core/model/decoder.py#L252) | 核对自身来源字段和预测步数，拒绝带未来命令的观测根，以及缺少分支或命令摘要的未来记录。 |
| [`SampleKey.lineage(self)`](../../exwm_core/model/decoder.py#L268) | 提取同根分支共享的母样本、世界、根、接口、参考系与版本元组，用于核对预测和根快照的来源。 |
| [`_take(record, indices)`](../../exwm_core/model/decoder.py#L280) | 按非负批次索引 indices 同步选取数据类 record 中的张量和非空元组，返回新记录。 |
| [`class RootSnapshot`](../../exwm_core/model/decoder.py#L298) | 将根条件 fixed 与原始观测键 keys 绑定，保留计算图，供预测分支核对来源和共享物理条件。<br>`fixed: RootConditions, keys: tuple[SampleKey, ...]` |
| [`RootSnapshot.select(self, indices: list[int]) → RootSnapshot`](../../exwm_core/model/decoder.py#L304) | 按候选批次的 indices 同步扩展固定条件和根键，返回对应的 RootSnapshot。 |
| [`class DecoderFrame`](../../exwm_core/model/decoder.py#L312) | 以根槽位顺序组合本时刻 latent、动态状态 state、固定条件 fixed 和控制步数 horizon。<br>`latent: StructuredLatent, state: DynamicState, fixed: RootConditions, horizon: int` |
| [`class ForecastFrame`](../../exwm_core/model/decoder.py#L326) | 预测器向解码器提交的单个未来边界。在 DecoderFrame 基础上携带根快照、分支键和可选旋转有效位。<br>`snapshot: RootSnapshot, keys: tuple[SampleKey, ...], rotation_ok: Tensor &#124; None` |
| [`ForecastFrame.__post_init__(self) → None`](../../exwm_core/model/decoder.py#L334) | 检查 fixed 与快照引用同一对象，键的根来源和正步数一致，并核对表征布局、接口、参考系和实测位。 |
| [`class GeometryOutput`](../../exwm_core/model/decoder.py#L373) | 封装动态状态、根条件以及参考系中的质心、速度、材料点和各自的可计算掩码。<br>`state: DynamicState, fixed: RootConditions, com_ref: Tensor, com_velocity_ref: Tensor, material_points_ref: Tensor, rotation_valid: Tensor, anchor_valid: Tensor, position_valid: Tensor, velocity_valid: Tensor` |
| [`class DecoderFeatures`](../../exwm_core/model/decoder.py#L392) | 保存同一边界的 32 行投影记忆 memory 和按编译器顺序提取的 19 行刚体特征 bodies。<br>`memory: Tensor, bodies: Tensor` |
| [`class SpatialFeatures`](../../exwm_core/model/decoder.py#L400) | 保存输出布局 layout、各相机的低分辨率查询网格 grid，以及按需上采样的像素特征 pixels。<br>`layout: ViewLayout, grid: Tensor, pixels: Tensor &#124; None` |
| [`class Pointmaps`](../../exwm_core/model/decoder.py#L409) | 保存预测轴深反投影得到的相机系和参考系三维坐标，掩码分别表示两种坐标能否计算，与标签覆盖率独立。<br>`xyz_camera: Tensor, xyz_ref: Tensor, camera_valid: Tensor, ref_valid: Tensor` |
| [`class Instances`](../../exwm_core/model/decoder.py#L419) | 组合刚体查询、像素描述子与可选稠密掩码和可见性分数。只有稠密模式包含背景通道并支持区域读出。<br>`mask_logits: Tensor &#124; None, visible_logits: Tensor &#124; None, queries: Tensor, descriptors: Tensor` |
| [`class ViewOutput`](../../exwm_core/model/decoder.py#L429) | 按同一 layout 组织干净 RGB、轴向深度、三维点图和实例输出，未请求或无法生成的分支为 None。<br>`layout: ViewLayout, rgb: Tensor &#124; None, depth_m: Tensor &#124; None, points: Pointmaps &#124; None, instances: Instances &#124; None` |
| [`class Semantics`](../../exwm_core/model/decoder.py#L440) | 汇集逐刚体语义向量、可选类别分数和预测的 6×6 空间语义特征，供不同粒度的监督分别使用。<br>`body_features: Tensor, category_logits: Tensor &#124; None, patch_features: Tensor &#124; None` |
| [`class Relations`](../../exwm_core/model/decoder.py#L449) | 保存以刚体 i 的局部坐标系描述 j 的有向关系，包括相对位姿、速度、分项有效位与可选谓词分数。<br>`relative_xyz: Tensor, relative_rotation: Tensor, relative_velocity: Tensor, pair_valid: Tensor, predicate_logits: Tensor &#124; None, rotation_valid: Tensor, velocity_valid: Tensor` |
| [`class SceneOutput`](../../exwm_core/model/decoder.py#L462) | 保存一个边界的几何、共享特征、语义、关系和可选图像，以及样本来源和根快照。<br>`horizon: int, geometry: GeometryOutput, features: DecoderFeatures, semantics: Semantics, relations: Relations, views: ViewOutput &#124; None, keys: tuple[SampleKey, ...], snapshot: RootSnapshot` |
| [`class GoalOutput`](../../exwm_core/model/decoder.py#L479) | 记录指令是否存在、角色特征、单选或集合指称、操作类型与期望关系。这些结果描述请求，不能证明任务已完成。<br>`present: Tensor, role_features: Tensor, role_logits: Tensor, reference_logits: Tensor, member_logits: Tensor, operation_logits: Tensor &#124; None, predicate_logits: Tensor &#124; None` |
| [`class DecoderOutput`](../../exwm_core/model/decoder.py#L492) | 解码的统一返回值。scene 总是存在，只有提供指令时才生成 goal，批内缺指令的样本另看 goal.present。<br>`scene: SceneOutput, goal: GoalOutput &#124; None` |
| [`class _DecoderBlock`](../../exwm_core/model/decoder.py#L502) | 各解码子模块的共同基类，保存同一份只读 DecoderConfig。 |
| [`_DecoderBlock.__init__(self, config: DecoderConfig) → None`](../../exwm_core/model/decoder.py#L505) | 初始化 PyTorch 模块并保存传入的 config，供子类配置网络和分支。 |
| [`_tensor(x, shape, kind=None)`](../../exwm_core/model/decoder.py#L511) | 严格比较张量 x 与 shape，指定 kind 时同时核对数据类型。尺寸或类型不符就报错，防止静默广播。 |
| [`_ordinary(x: Tensor) → Tensor`](../../exwm_core/model/decoder.py#L517) | 若 x 是推理模式产生的张量且当前已退出该模式，克隆为可用于反传的普通张量，否则保留原张量及计算图。 |
| [`_proper(r)`](../../exwm_core/model/decoder.py#L524) | 检查 r [...,3,3] 的列正交性及右手方向，返回逐矩阵布尔掩码，排除镜像变换。 |
| [`_check_state(frame)`](../../exwm_core/model/decoder.py#L532) | 验证 frame 的隐表征、刚体、锚点和控制器张量布局，并按接口逐字段核对支持、可用及实测标记。 |
| [`class GeometryReadout`](../../exwm_core/model/decoder.py#L563) | 直接从 DecoderFrame 的刚体运动和局部固定几何计算参考系质心、线速度、材料点及其有效位，无学习参数。 |
| [`GeometryReadout.forward(self, frame: DecoderFrame) → GeometryOutput`](../../exwm_core/model/decoder.py#L566) | 检查 frame 的旋转和状态，应用旋转与平移得到质心及材料点，给原点速度加上自转项得到质心速度。 |
| [`_canonical(frame: DecoderFrame) → Tensor`](../../exwm_core/model/decoder.py#L618) | 将 frame 重新组装为 [B,32,96]。外观和自由内容取自 latent，位姿、速度及控制器取自 state， 局部质心偏移与上下文取自 fixed。清空无效控制器字段并检查有限性，防止旧显式字段覆盖推进结果。 |
| [`class DecoderStem`](../../exwm_core/model/decoder.py#L651) | 从单个边界构造共享行特征，融合行角色和机器人接口、参考系信息。16 个环境槽共用同一角色嵌入。 |
| [`DecoderStem.__init__(self, config)`](../../exwm_core/model/decoder.py#L654) | 按 config 创建 96 维输入投影、17 种行角色、6 种接口与参考系组合的嵌入和可选行间注意力。 |
| [`DecoderStem._domain(interface: RobotInterface, reference_frame: ReferenceFrame) → int`](../../exwm_core/model/decoder.py#L678) | 由机器人接口 interface 在 ROBOT_DIMS 中的顺序和 reference_frame 编出 0 至 5 的域索引。 |
| [`DecoderStem.fit_visual(self, z: StructuredLatent, *, parent_ids: tuple[str, ...]) → float`](../../exwm_core/model/decoder.py#L690) | 用训练折根表征 z 和互异的母样本编号 parent_ids，估计本域前八行的 [8,96] 均值及一个标量增益。 |
| [`DecoderStem.forward(self, frame: DecoderFrame, *, detach: bool=False) → DecoderFeatures`](../../exwm_core/model/decoder.py#L722) | 将 frame 重排为规范行，按需标定视觉行，再投影、叠加角色与域嵌入，返回 DecoderFeatures。 |
| [`class _CrossBlock`](../../exwm_core/model/decoder.py#L743) | 让查询序列从共享记忆中读取信息。既可混合场景行，也用于空间、语言和实体查询。 |
| [`_CrossBlock.__init__(self, d, heads)`](../../exwm_core/model/decoder.py#L746) | 按特征宽度 d 和头数 heads 创建多头注意力与中间宽度为 4*d 的前馈网络，关闭随机丢弃。 |
| [`_CrossBlock.forward(self, q, m, mask=None)`](../../exwm_core/model/decoder.py#L755) | 用 q [B,N,D] 查询 m [B,K,D]，可选 mask [B,K] 为真处忽略该记忆行。 |
| [`class SpatialDecoder`](../../exwm_core/model/decoder.py#L776) | 用相机角色和二维格心的傅里叶编码查询 32 行共享记忆，产生逐视角粗网格和可选像素特征。 |
| [`SpatialDecoder.__init__(self, config)`](../../exwm_core/model/decoder.py#L779) | 按 config 选择线性汇聚或多层交叉注意力，可加逐通道局部卷积。 |
| [`SpatialDecoder.forward(self, features: DecoderFeatures, views: ViewLayout) → SpatialFeatures`](../../exwm_core/model/decoder.py#L819) | 根据 views 的相机编号和分辨率创建查询，从 features.memory 读取各格内容。 |
| [`unpack_patches(logits: Tensor, channels: int) → Tensor`](../../exwm_core/model/decoder.py#L853) | 将 logits [B,V,channels*64,h,w] 按 (通道,块内行,块内列) 展开成 [B,V,channels,8h,8w]。 |
| [`class _ImageHead`](../../exwm_core/model/decoder.py#L864) | 从粗网格直接预测每格 8×8 像素，或对已上采样的特征做逐像素投影，供 RGB 和深度共用。 |
| [`_ImageHead.__init__(self, config, channels)`](../../exwm_core/model/decoder.py#L867) | 按 config.pixel_mode 和目标通道数 channels 决定 1×1 卷积的输入输出宽度，所有视角共享权重。 |
| [`_ImageHead.logits(self, spatial, *, fp32=False)`](../../exwm_core/model/decoder.py#L878) | 读取 spatial 的粗网格或像素特征，投影并按需展开图块，返回激活前的 [B,V,C,H,W]。 |
| [`class RGBDecoder`](../../exwm_core/model/decoder.py#L889) | 将空间特征解码为不含框、文字或目标高亮的三通道 RGB 图。 |
| [`RGBDecoder.__init__(self, config)`](../../exwm_core/model/decoder.py#L892) | 按 config 指定的像素生成模式建立三通道图像头。 |
| [`RGBDecoder.forward(self, spatial: SpatialFeatures) → Tensor`](../../exwm_core/model/decoder.py#L896) | 将 spatial 的三通道读出经 sigmoid 映射到 [0,1]，返回 [B,V,3,H,W]，与 uint8 标签除以 255 后对齐。 |
| [`class DepthDecoder`](../../exwm_core/model/decoder.py#L901) | 将空间特征解码为正的轴向深度，单位为米。 |
| [`DepthDecoder.__init__(self, config)`](../../exwm_core/model/decoder.py#L904) | 按 config 的像素模式建立单通道读出，深度变换和下限在前向时应用。 |
| [`DepthDecoder.forward(self, spatial: SpatialFeatures) → Tensor`](../../exwm_core/model/decoder.py#L908) | 用 FP32 将 spatial 投影为单通道，按配置取 softplus 或截断后取指数，再加最小深度。 |
| [`class PointmapProjector`](../../exwm_core/model/decoder.py#L922) | 利用指定输出网格的相机标定，将预测轴深还原为相机系和参考系的逐像素三维点。 |
| [`PointmapProjector.forward(self, depth_m: Tensor, calibration: ViewCalibration) → Pointmaps`](../../exwm_core/model/decoder.py#L925) | 输入 depth_m [B,V,1,H,W] 和同序 calibration，以整数像素中心构造针孔射线，乘轴向深度得到相机点。 |
| [`class InstanceDecoder`](../../exwm_core/model/decoder.py#L993) | 从刚体特征和图像网格读出实例信息。稀疏模式只提供点归属计算所需特征，稠密模式另建背景类。 |
| [`InstanceDecoder.__init__(self, config)`](../../exwm_core/model/decoder.py#L996) | 根据 config 创建低维刚体查询与像素描述子投影，按需启用背景查询和独立的整物体可见性头。 |
| [`InstanceDecoder.forward(self, bodies: Tensor, spatial: SpatialFeatures) → Instances`](../../exwm_core/model/decoder.py#L1009) | 把 bodies [B,19,D] 投影为缩放后的查询，把 spatial.grid 展开为逐像素描述子，返回 Instances。 |
| [`class SemanticDecoder`](../../exwm_core/model/decoder.py#L1036) | 独立预测对象语义、可选类别和空间语义特征。冻结教师及目标图由调用方提供给损失端。 |
| [`SemanticDecoder.__init__(self, config)`](../../exwm_core/model/decoder.py#L1039) | 按 config.object_width 构建刚体投影，根据类别词表和所选 DINO 层决定是否创建两个附加读出头。 |
| [`SemanticDecoder.forward(self, features: DecoderFeatures, spatial: SpatialFeatures &#124; None) → Semantics`](../../exwm_core/model/decoder.py#L1054) | 从 features.bodies 得到对象嵌入和可选类别分数。有 spatial 且启用图块头时，把网格池化至 6×6 后投影。 |
| [`class RelationDecoder`](../../exwm_core/model/decoder.py#L1073) | 按主体 i 的局部坐标系描述对象 j，输出有向相对几何和可选的多标签关系。 |
| [`RelationDecoder.__init__(self, config)`](../../exwm_core/model/decoder.py#L1076) | 仅当 config.relation_labels 非空时构建关系网络，输入含两端特征、相对几何、有效位和可选拓扑先验。 |
| [`RelationDecoder.forward(self, bodies: Tensor, geometry: GeometryOutput) → Relations`](../../exwm_core/model/decoder.py#L1090) | 由 geometry 计算全部刚体对的相对位置、旋转和速度，屏蔽自身配对及缺失量。 |
| [`class GoalGrounder`](../../exwm_core/model/decoder.py#L1131) | 用外部文本和场景中的 16 个环境槽解析指令角色，分别表达单选、集合、明确为空或存在歧义的请求。 |
| [`GoalGrounder.__init__(self, config)`](../../exwm_core/model/decoder.py#L1134) | 按 config 的角色数、文本宽度与可选词表创建角色查询、文本与对象注意力以及各类指称和意图读出头。 |
| [`GoalGrounder.forward(self, scene: SceneOutput, instruction: InstructionTokens) → GoalOutput`](../../exwm_core/model/decoder.py#L1153) | 先用角色查询读取 instruction 的有效词元，再从 scene 中选取相关环境实体，返回 GoalOutput。 |
| [`GoalGrounder.forward.available(value)`](../../exwm_core/model/decoder.py#L1185) | 将批内没有有效指令的样本在 value 各输出维上填零，保留原形状，是否有指令另见 present。 |
| [`class Decoder`](../../exwm_core/model/decoder.py#L1203) | 解码单个观测根或预测边界。通过 forward 读取当前状态，通过 decode_forecast 读取已推进状态。 |
| [`Decoder.__init__(self, config: DecoderConfig &#124; None=None) → None`](../../exwm_core/model/decoder.py#L1210) | 由可选 config 或默认配置创建共享读出、几何、空间、语义、关系和语言模块，按需注册各像素头。 |
| [`Decoder.forward(self, z: StructuredLatent, *, compiler: PhysicsCompiler, keys: tuple[SampleKey, ...]=(), views: ViewLayout &#124; None=None, calibration: ViewCalibration &#124; None=None, instruction: InstructionTokens &#124; None=None) → DecoderOutput`](../../exwm_core/model/decoder.py#L1226) | 输入观测根 z [B,32,96] 和外部共享 compiler，编译一次并封装为零步 DecoderFrame。 |
| [`Decoder.decode_forecast(self, forecast: ForecastFrame, *, views: ViewLayout &#124; None=None, calibration: ViewCalibration &#124; None=None, instruction: InstructionTokens &#124; None=None) → DecoderOutput`](../../exwm_core/model/decoder.py#L1249) | 从预测器的 forecast 读取已推进状态、未来内容和同根快照，直接解码并返回 DecoderOutput。 |
| [`Decoder.ground(self, scene: SceneOutput, instruction: InstructionTokens) → GoalOutput`](../../exwm_core/model/decoder.py#L1268) | 用新 instruction 查询已有 scene，验证文本嵌入 [B,L,Dt] 和布尔掩码 [B,L] 后返回 GoalOutput。 |
| [`Decoder._decode(self, frame: DecoderFrame, views: ViewLayout &#124; None, calibration: ViewCalibration &#124; None, instruction: InstructionTokens &#124; None, snapshot: RootSnapshot, keys: tuple[SampleKey, ...]) → DecoderOutput`](../../exwm_core/model/decoder.py#L1285) | 核对 frame、keys、views 和 calibration 的批次、视角、步数及参考系，再计算几何、行特征和可选图像。 |
| [`class RenderedBatch`](../../exwm_core/model/decoder.py#L1402) | 保存每个样本的结构化记录和可选实例图、边界框、角色热图与标注图。<br>`records: tuple[dict[str, object], ...], instance_ids: Tensor &#124; None, boxes_xyxy: Tensor &#124; None, boxes_valid: Tensor &#124; None, role_maps: Tensor &#124; None, overlay: Tensor &#124; None` |
| [`class CodeRenderer`](../../exwm_core/model/decoder.py#L1416) | 离线导出 DecoderOutput。仅使用显式信任的分类或分割结果生成标注，在副本上绘制，保留原始 RGB。 |
| [`CodeRenderer.__init__(self, config, *, trusted: tuple[str, ...]=(), threshold: float=0.5, deadband_m: float=0.005)`](../../exwm_core/model/decoder.py#L1419) | 沿用 config 的词表。trusted 选择可导出的学习型分支，默认不信任任何一项。 |
| [`CodeRenderer._choice(self, logits, names)`](../../exwm_core/model/decoder.py#L1443) | 对单个分类向量 logits 取 softmax 最大值，达到阈值时返回 names 中对应名称，缺失或低置信返回 UNKNOWN。 |
| [`CodeRenderer._goal(self, g, n)`](../../exwm_core/model/decoder.py#L1450) | 从目标输出 g 读取第 n 个样本的操作、期望关系、角色类型及根内对象编号。 |
| [`CodeRenderer.forward(self, output: DecoderOutput) → RenderedBatch`](../../exwm_core/model/decoder.py#L1485) | 将 output 转为 RenderedBatch。逐样本导出参考系、对象、关系、机器人和可选指令，缺测字段保留为空。 |
| [`CodeRenderer._draw(image, boxes, valid, marked, view)`](../../exwm_core/model/decoder.py#L1664) | 在导出副本 image 上标出相机 view 和 valid 指定的有效 boxes，突出 marked 中的根内对象。 |
| [`class Label`](../../exwm_core/model/decoder.py#L1687) | 将一项监督值 values 和可用掩码 valid 绑定。形状与单位见 DecoderTargets，掩码可按坐标、点或对象提供。<br>`values: Tensor, valid: Tensor` |
| [`class DecoderTargets`](../../exwm_core/model/decoder.py#L1698) | 按教师顺序提供单个时刻的监督数据和来源。前 16 行为补齐后的环境对象，16 至 18 行固定为手掌和两指。<br>`horizon: int, reference_frame: ReferenceFrame, root_ids: tuple[str, ...], parent_ids: tuple[str, ...], inventory_complete: Tensor, layout: ViewLayout &#124; None, keys: tuple[SampleKey, ...], allowed: Tensor &#124; None, identifiable: Tensor &#124; None, anchor_permutations: Label &#124; None, point_aliases: Tensor &#124; None, rgb: Label &#124; None, depth_m: Label &#124; None, patch_features: Label &#124; None, instance_ids: Label &#124; None, sparse_xy: Label &#124; None, visible: Label &#124; None, existence: Label &#124; None, category: Label &#124; None, body_features: Label &#124; None, origin_ref: Label &#124; None, rotation_ref_from_body: Label &#124; None, symmetry_candidates: Label &#124; None, velocity_ref: Label &#124; None, omega_ref: Label &#124; None, com_ref: Label &#124; None, com_velocity_ref: Label &#124; None, material_points_ref: Label &#124; None, controller: Label &#124; None, predicates: Label &#124; None, role_kind: Label &#124; None, references: Label &#124; None, operation: Label &#124; None, goal_predicate: Label &#124; None` |
| [`class RootBinding`](../../exwm_core/model/decoder.py#L1760) | 根时刻固定的教师到模型槽位的映射，附匹配状态、局部对称变换、材料点对应、来源和拒配原因。<br>`root_ids: tuple[str, ...], teacher_to_slot: Tensor, matched: Tensor, symmetry: Tensor &#124; None, lineage: tuple[tuple, ...], anchor_indices: Tensor &#124; None, reasons: tuple[tuple[str, ...], ...]` |
| [`RootBinding.select(self, indices: list[int]) → RootBinding`](../../exwm_core/model/decoder.py#L1780) | 沿用 RootSnapshot.select 的批次索引 indices 展开已有绑定，返回新记录，各分支不重新匹配。 |
| [`_check_targets(scene, t, binding=None)`](../../exwm_core/model/decoder.py#L1785) | 核对预测 scene 与独立读取的目标 t 的样本键、步数、母样本、根、参考系、相机顺序和标签批次。 |
| [`class RootMatcher`](../../exwm_core/model/decoder.py#L1849) | 用根时刻的物理定位证据给环境教师分配槽位，固定机器人部件。匹配过程不反传，也不让图像头自行配对。 |
| [`RootMatcher.__init__(self, config, *, reject_m: float &#124; None=None)`](../../exwm_core/model/decoder.py#L1852) | 保存解码配置 config 和可选距离门限 reject_m（米）。省略时保留所有合法距离，评估时可传入拟合折标定值。 |
| [`RootMatcher._locations(t, geo)`](../../exwm_core/model/decoder.py#L1860) | 将目标 t 的环境原点与 geo 中的预测原点配对，缺少可用原点时再用质心，单位为米。 |
| [`RootMatcher.audit(scene: SceneOutput, t: DecoderTargets, binding: RootBinding, *, tolerance_m: float) → dict[str, Tensor]`](../../exwm_core/model/decoder.py#L1894) | 在根时刻按 t 和 binding 核验 scene 的定位与存在性，返回可分开累加的计数和误差总和。 |
| [`RootMatcher.forward(self, scene: SceneOutput, targets: DecoderTargets) → RootBinding`](../../exwm_core/model/decoder.py#L1945) | 将观测根 scene 与 targets 对齐，按身份可辨性、允许边和可选距离门限筛选，再求线性分配。 |
| [`RootMatcher._symmetries(t, geo, slots)`](../../exwm_core/model/decoder.py#L2007) | 根据教师目标 t、预测几何 geo 和匹配 slots，选择与预测旋转最接近的等价表示 R_truth @ Q。 |
| [`class DecoderLossConfig`](../../exwm_core/model/decoder.py#L2066) | 配置损失汇总、RGB 误差类型、物理尺度、分组和单项权重及必需的监督项，独立于解码网络结构。<br>`reduction: Literal['fixed', 'active_mean'], rgb_loss: Literal['charbonnier', 'l1', 'mse', 'delta_mse'], charbonnier_eps: float, huber_delta: float, foreground_weight: float, dice_weight: float, observation_weight: float, entity_weight: float, goal_weight: float, term_weights: tuple[tuple[str, float], ...], physical_scales: tuple[tuple[str, float], ...], common_weight: float, point_rgb_weight: float, point_radius_px: int, required_terms: tuple[str, ...]` |
| [`DecoderLossConfig.__post_init__(self)`](../../exwm_core/model/decoder.py#L2090) | 检查损失模式、点区域半径、名称唯一性、权重非负性和尺度正值，显式要求的度量损失须给出物理尺度。 |
| [`class LossReport`](../../exwm_core/model/decoder.py#L2149) | 保存可反传总损失、各优化项、逐样本数值与资格、有效计数和脱离计算图的诊断值。<br>`total: Tensor &#124; None, terms: dict[str, Tensor], per_sample: dict[str, Tensor], eligible: dict[str, Tensor], counts: dict[str, Tensor], diagnostics: dict[str, Tensor], unscaled: tuple[str, ...]` |
| [`class _Reductions`](../../exwm_core/model/decoder.py#L2169) | 在一次损失调用内累计逐项误差、掩码和统计量，按根和母样本分层平均，避免样本重复或缺标注改变权重。 |
| [`_Reductions.__init__(self, targets, options)`](../../exwm_core/model/decoder.py#L2172) | 从 targets.keys 建立母样本、同源根与批次行的索引，按 options 初始化权重和观测、实体、目标三个组。 |
| [`_Reductions.add(self, name, values, mask, group='entity', weight=1.0, audit=False)`](../../exwm_core/model/decoder.py#L2188) | 为名为 name 的误差 values [B,...] 按同形布尔 mask 统计，先聚合有效元素，再依次平均同根行、根和母样本。 |
| [`_Reductions.report(self)`](../../exwm_core/model/decoder.py#L2244) | 汇总当前已激活的监督项并返回 LossReport。fixed 保留固定系数，active_mean 按组内实际权重和归一化。 |
| [`_clean(label, shape, mask_shape=None)`](../../exwm_core/model/decoder.py#L2274) | 按 shape 和可选 mask_shape 验证 label，显式扩展掩码，拒绝有效位置的非有限值。 |
| [`_body(x, ids)`](../../exwm_core/model/decoder.py#L2291) | 按每个样本的槽位索引 ids 从 x 的刚体轴取值，返回教师顺序的张量。调用方另行屏蔽未匹配行。 |
| [`_sparse_points(inst, t, binding, stats)`](../../exwm_core/model/decoder.py#L2296) | 读取实例特征 inst、目标 t 的可见点和 binding，向 stats 写入 19 类前景归属损失和命中计数。 |
| [`rgb_error_map(residual: Tensor, valid: Tensor, options: DecoderLossConfig) → Tensor`](../../exwm_core/model/decoder.py#L2347) | 以归一化 RGB 残差 residual [B,V,3,H,W]、有效位 valid [B,V,1,H,W] 和 options 计算同形逐通道误差。 |
| [`material_roi(label: Label, layout: ViewLayout, radius: int) → Tensor`](../../exwm_core/model/decoder.py#L2379) | 在 layout 指定的图像上，以 label 中有效且在画面内的材料点为圆心，生成半径 radius 像素的圆盘并集。 |
| [`class DecoderLoss`](../../exwm_core/model/decoder.py#L2405) | 训练侧入口。将解码输出和独立目标按根绑定对齐，分别计算物理、图像及指令损失，返回 LossReport。 |
| [`DecoderLoss.__init__(self, config: DecoderConfig, loss_config: DecoderLossConfig &#124; None=None)`](../../exwm_core/model/decoder.py#L2408) | 保存网络配置 config，读取可选 loss_config 或默认损失设置，并建立字段名到物理尺度的映射。 |
| [`DecoderLoss._metric(self, stats, name, pred, truth, valid)`](../../exwm_core/model/decoder.py#L2416) | 对字段 name 的预测 pred 与目标 truth 按 valid 计算原单位绝对误差，写入 stats。 |
| [`DecoderLoss._physical(self, stats, scene, t, binding)`](../../exwm_core/model/decoder.py#L2438) | 按 binding 将 scene 的刚体和关系两端映射到 t 的教师顺序，把几何、存在性、语义和关系误差写入 stats。 |
| [`DecoderLoss._images(self, stats, scene, t, binding)`](../../exwm_core/model/decoder.py#L2567) | 将 scene 的图像预测与 t 中可用的 RGB、轴深、语义图和实例标注对齐，按分支向 stats 写入有效损失。 |
| [`DecoderLoss._language(stats, g, t, binding)`](../../exwm_core/model/decoder.py#L2669) | 按 t 的角色和意图标签监督目标输出 g，通过 binding 将教师引用转换为根槽位，写入 stats。 |
| [`DecoderLoss.forward(self, output: DecoderOutput, targets: DecoderTargets, binding: RootBinding) → LossReport`](../../exwm_core/model/decoder.py#L2749) | 检查 output、targets 和 binding 的身份与时间一致性，在关闭自动混合精度的环境下分组计算 LossReport。 |

## [exwm_core/model/encoder.py](../../exwm_core/model/encoder.py)

EX-WM 观测编码器。入口是 EncoderConfig 和 Encoder.forward。

| Symbol and definition | Contract |
|---|---|
| [`class TokenKind`](../../exwm_core/model/encoder.py#L47) | 标记每一行的来源。TokenPacker 写入视觉、状态或命令编号，TokenRouter 据此核对布局。 |
| [`class EncoderConfig`](../../exwm_core/model/encoder.py#L56) | 配置 DINO 取层、融合与解冻范围、Wan 模式、历史网格边长和最大视角数。<br>`dino_layers: tuple[int, ...], dino_fusion: Literal['concat', 'mean'], trainable_dino_blocks: int, dino_checkpoint: str &#124; Path, wan_mode: WanMode, wan_checkpoint: str &#124; Path &#124; None, wan_xyz_scale_m: float, history_grid: int, max_views: int` |
| [`EncoderConfig.__post_init__(self) → None`](../../exwm_core/model/encoder.py#L75) | 检查本实例的层号顺序、尾层微调范围、融合方式、Wan 尺度和网格设置，非法时抛出 ValueError。 |
| [`class CameraHistory`](../../exwm_core/model/encoder.py#L102) | 保存一个窗口的 RGB、采集时间、内外参、有效位和可选轴向深度。<br>`reference_frame: ReferenceFrame, rgb: Tensor, time_s: Tensor, frame_valid: Tensor, calibration_valid: Tensor, intrinsics: Tensor, reference_from_camera: Tensor, depth_m: Tensor &#124; None, depth_valid: Tensor &#124; None` |
| [`class RobotHistory`](../../exwm_core/model/encoder.py#L123) | 记录同一接口、同一参考系下的状态边界和相邻边界间已执行的命令。<br>`interface: RobotInterface, reference_frame: ReferenceFrame, state: Tensor, state_valid: Tensor, time_s: Tensor, actions: Tensor, action_valid: Tensor` |
| [`RobotHistory.row_masks(self) → tuple[Tensor, Tensor]`](../../exwm_core/model/encoder.py#L140) | 根据接口和字段有效位返回状态行 [B,S]、命令行 [B,S-1] 的可读掩码。 |
| [`class ObservationWindow`](../../exwm_core/model/encoder.py#L153) | 将相机历史 cameras 和机器人历史 robot 配成一次决策窗口或一个独立重置的支持回合。<br>`cameras: CameraHistory, robot: RobotHistory` |
| [`class GeometryMaps`](../../exwm_core/model/encoder.py#L161) | 汇集 CameraProjector 输出的相机中心、射线、两套坐标系下的三维点及有效位。<br>`origin_ref: Tensor, ray_ref: Tensor, ray_valid: Tensor, xyz_ref: Tensor, xyz_camera: Tensor, depth_valid: Tensor` |
| [`class ObservationTokens`](../../exwm_core/model/encoder.py#L176) | 保存打包特征 [B,N,D] 和逐行时间、时长、类型、视角、网格坐标及有效位。<br>`values: Tensor, valid: Tensor, time_s: Tensor, duration_s: Tensor, kind: Tensor, view_id: Tensor, grid_xy: Tensor` |
| [`class EncoderOutput`](../../exwm_core/model/encoder.py#L192) | 将当前序列 current、按输入顺序保存的支持序列 support 与共享的参考系、接口交给隐表征模块。<br>`current: ObservationTokens, support: tuple[ObservationTokens, ...], reference_frame: ReferenceFrame, interface: RobotInterface` |
| [`_shape(name: str, x: Tensor, shape: tuple[int, ...], *, mask: bool=False) → None`](../../exwm_core/model/encoder.py#L201) | 按 name 标识字段，核对 x 的形状与 shape 一致，mask 为真时要求布尔型，否则要求浮点型。 |
| [`_check_clock(times: Tensor, valid: Tensor, name: str) → None`](../../exwm_core/model/encoder.py#L212) | 沿末轴检查 times 中 valid 标记的时间严格递增、有限且不晚于零，忽略填充，用 name 定位错误。 |
| [`_validate_window(window: ObservationWindow, config: EncoderConfig) → tuple[Tensor, Tensor]`](../../exwm_core/model/encoder.py#L222) | 按 config 检查 window 的参考系、图像尺寸、字段形状与时间轴，返回状态和命令行掩码。 |
| [`class Encoder`](../../exwm_core/model/encoder.py#L276) | 把当前 ObservationWindow 和可选支持回合编码成 EncoderOutput，供同一决策的各候选复用。 |
| [`Encoder.__init__(self, config: EncoderConfig &#124; None=None, *, dino_model: nn.Module &#124; None=None, wan_vae: nn.Module &#124; None=None) → None`](../../exwm_core/model/encoder.py#L279) | 根据可选 config 构建视觉、本体、命令、打包和时空编码模块。 |
| [`Encoder.forward(self, current: ObservationWindow, *, support: tuple[ObservationWindow, ...]=()) → EncoderOutput`](../../exwm_core/model/encoder.py#L300) | 接收当前窗口 current 和支持窗口元组 support，校验批大小、接口与参考系后分别编码。 |
| [`Encoder.encode_window(self, window: ObservationWindow) → ObservationTokens`](../../exwm_core/model/encoder.py#L328) | 校验单个 window，按行和字段掩码编码机器人数据，再与多视角特征合并为带时空信息的序列。 |
| [`class MultiViewEncoder`](../../exwm_core/model/encoder.py#L349) | 输入 CameraHistory，在每个时间和视角内融合各视觉分支，保留原图四分之一分辨率的网格。 |
| [`MultiViewEncoder.__init__(self, config: EncoderConfig, *, dino_model: nn.Module &#124; None=None, wan_vae: nn.Module &#124; None=None) → None`](../../exwm_core/model/encoder.py#L352) | 用 config 和可选 dino_model、wan_vae 组装各分支。只有 W2、W3 接受在线 VAE。 |
| [`MultiViewEncoder.forward(self, cameras: CameraHistory) → Tensor`](../../exwm_core/model/encoder.py#L372) | 从 cameras 提取语义、局部纹理、标定几何和可选 Wan 特征，返回 [B,T,V,D,H/4,W/4]。 |
| [`class DinoV3Backbone`](../../exwm_core/model/encoder.py#L405) | 用 timm 的 DINOv3-S/16 从 RGB 读取指定层的空间特征，CLS 和四个寄存器由 timm 移除。 |
| [`DinoV3Backbone.__init__(self, config: EncoderConfig, model: nn.Module &#124; None=None) → None`](../../exwm_core/model/encoder.py#L408) | 按 config 加载本地权重或采用传入的 model，核对网络规格并将层号转为从零开始的索引。 |
| [`DinoV3Backbone.extra_repr(self) → str`](../../exwm_core/model/encoder.py#L455) | 读取当前实例的层号、索引、融合方式、输出宽度和可训练范围，返回模型日志用的描述字符串。 |
| [`DinoV3Backbone.train(self, mode: bool=True) → DinoV3Backbone`](../../exwm_core/model/encoder.py#L463) | 按 mode 切换可训练尾层，冻结部分和最终归一化层始终保持评估模式，返回自身。 |
| [`DinoV3Backbone.forward(self, rgb: Tensor) → Tensor`](../../exwm_core/model/encoder.py#L471) | 将 uint8 的 rgb [B,T,V,3,H,W] 缩放到 96×96 并标准化，提取指定层的 6×6 特征图。 |
| [`class WanVAEEncoder`](../../exwm_core/model/encoder.py#L512) | 使用冻结的 AutoencoderKLWan 分别编码 RGB 或相机系点图，帧间只共享权重。 |
| [`WanVAEEncoder.__init__(self, config: EncoderConfig, vae: nn.Module &#124; None=None) → None`](../../exwm_core/model/encoder.py#L519) | 采用传入的 vae 或从 config.wan_checkpoint 加载，校验通道、步幅和统计量，冻结权重并保存尺度。 |
| [`WanVAEEncoder.train(self, mode: bool=True) → WanVAEEncoder`](../../exwm_core/model/encoder.py#L555) | 接收父模块传来的训练开关 mode，始终让内部 VAE 处于评估模式，返回包装器自身。 |
| [`WanVAEEncoder.pointmap_clip_counts(self, maps: GeometryMaps) → tuple[Tensor, Tensor]`](../../exwm_core/model/encoder.py#L562) | 读取 maps 的相机系坐标与深度掩码，返回超出固定量程的点数和有效点总数。 |
| [`WanVAEEncoder.forward(self, frames: Tensor, *, modality: Literal['rgb', 'pointmap'], frame_valid: Tensor, point_valid: Tensor &#124; None=None) → Tensor`](../../exwm_core/model/encoder.py#L570) | 编码 frames [B,T,V,3,H,W]，按 frame_valid [B,T,V] 跳过空帧，恢复原批次顺序。 |
| [`_expand_calibration(x: Tensor, n: int, btv: tuple[int, ...]) → Tensor`](../../exwm_core/model/encoder.py#L630) | 将静态或五维标定矩阵 x 按 btv=(B,T,V) 广播成浮点 [B,T,V,n,n]，n 为内参或外参的阶数。 |
| [`class CameraProjector`](../../exwm_core/model/encoder.py#L642) | 用 CameraHistory 的内外参和与 RGB 对齐的轴向深度，生成逐像素 GeometryMaps。 |
| [`CameraProjector.forward(self, cameras: CameraHistory) → GeometryMaps`](../../exwm_core/model/encoder.py#L645) | 接收 cameras，关闭自动混合精度后用 FP32 反投影，返回射线、三维点和掩码。 |
| [`CameraProjector._project(c: CameraHistory) → GeometryMaps`](../../exwm_core/model/encoder.py#L653) | 校验 c 中有效的针孔内参和刚体外参，解出 z=1 的相机向量并转换到指定参考系。 |
| [`class LocalVisualCNN`](../../exwm_core/model/encoder.py#L729) | 从原始 RGB 的每个 4×4 像素块提取局部特征，与几何分支使用相同空间分组。 |
| [`LocalVisualCNN.__init__(self) → None`](../../exwm_core/model/encoder.py#L732) | 无需外部参数。将 4×4 块重排为 48 通道，再用逐点卷积和邻域卷积提取 64 通道纹理。 |
| [`LocalVisualCNN.forward(self, rgb: Tensor) → Tensor`](../../exwm_core/model/encoder.py#L742) | 将 rgb [B,T,V,3,H,W] 映射到 [-1,1] 并逐帧卷积，返回 [B,T,V,64,H/4,W/4]。 |
| [`class GeometryEncoder`](../../exwm_core/model/encoder.py#L748) | 把 GeometryMaps 中的参考系几何编码到与局部 RGB 对齐的网格。 |
| [`GeometryEncoder.__init__(self) → None`](../../exwm_core/model/encoder.py#L751) | 无需外部参数。建立 1×1 卷积，将每格 16 个像素各 10 个几何量投影到 32 通道。 |
| [`GeometryEncoder.forward(self, maps: GeometryMaps) → Tensor`](../../exwm_core/model/encoder.py#L756) | 拼接 maps 中的相机中心、单位射线、表面点和深度有效位，输出 [B,T,V,32,H/4,W/4]。 |
| [`class VisualFusion`](../../exwm_core/model/encoder.py#L774) | 将同一帧同一视角的多路特征对齐到局部网格，逐格融合为 192 维向量。 |
| [`VisualFusion.__init__(self, semantic_channels: int) → None`](../../exwm_core/model/encoder.py#L777) | 由 semantic_channels 确定 DINO 输入宽度，创建语义、Wan、可用性投影及残差混合网络。 |
| [`VisualFusion.forward(self, *, semantic: Tensor, local: Tensor, geometry: Tensor, wan_rgb: Tensor &#124; None, wan_xyz: Tensor &#124; None, frame_valid: Tensor, ray_valid: Tensor, depth_valid: Tensor) → Tensor`](../../exwm_core/model/encoder.py#L790) | 融合 semantic、local、geometry 和可选的 wan_rgb、wan_xyz，返回 [B,T,V,192,H/4,W/4]。 |
| [`VisualFusion.forward.align(x: Tensor) → Tensor`](../../exwm_core/model/encoder.py#L810) | 将展平批次的特征或权重图 x [M,C,h₀,w₀] 双线性插值到局部网格 (h,w)。 |
| [`class FieldNormalizer`](../../exwm_core/model/encoder.py#L857) | 对同一接口的一组连续字段逐维做仿射变换，默认保留原单位。 |
| [`FieldNormalizer.__init__(self, width: int) → None`](../../exwm_core/model/encoder.py#L863) | 按字段数 width 注册初始全零中心和全一尺度两个缓冲区。 |
| [`FieldNormalizer.set_stats(self, center: Tensor, scale: Tensor) → None`](../../exwm_core/model/encoder.py#L870) | 校验长度为 width 的浮点向量 center、scale 有限且尺度为正，将两者复制到已有缓冲区。 |
| [`FieldNormalizer.forward(self, x: Tensor, valid: Tensor) → Tensor`](../../exwm_core/model/encoder.py#L885) | 用同形掩码 valid 将 x 的缺失字段替换为中心，拒绝非有限实测值，返回同形标准化张量。 |
| [`FieldNormalizer.inverse(self, x: Tensor) → Tensor`](../../exwm_core/model/encoder.py#L893) | 将标准化连续量 x 乘以已保存的尺度并加回中心，返回控制器原单位下的数值。 |
| [`class ProprioEncoder`](../../exwm_core/model/encoder.py#L898) | 按机器人接口把状态序列和字段有效性从 [B,S,Dr] 编码为 [B,S,D]。 |
| [`ProprioEncoder.__init__(self) → None`](../../exwm_core/model/encoder.py#L901) | 无需外部参数。根据 ROBOT_DIMS 为各接口建立归一化器、状态网络和可选的缺测力投影。 |
| [`ProprioEncoder.forward(self, interface: RobotInterface, state: Tensor, valid: Tensor) → Tensor`](../../exwm_core/model/encoder.py#L915) | 按 interface 选择适配器，用已结合行掩码的 valid 标准化 state 并映射到 D 维。 |
| [`class ActionEncoder`](../../exwm_core/model/encoder.py#L933) | 把各接口已经执行的命令 [B,S-1,Du] 编码为历史命令行，不接收未来候选动作。 |
| [`ActionEncoder.__init__(self) → None`](../../exwm_core/model/encoder.py#L936) | 无需外部参数。为各接口的连续量建立归一化与线性投影，另为 D293 夹爪开合建立嵌入表。 |
| [`ActionEncoder.forward(self, interface: RobotInterface, actions: Tensor, valid: Tensor) → Tensor`](../../exwm_core/model/encoder.py#L947) | 按 interface 和字段掩码 valid 编码 actions，返回 [B,S-1,D]。 |
| [`class TokenPacker`](../../exwm_core/model/encoder.py#L964) | 将当前视觉、历史视觉、状态和已执行命令依次打包，所有逐行元数据遵守同一顺序。 |
| [`TokenPacker.__init__(self, history_grid: int) → None`](../../exwm_core/model/encoder.py#L967) | 记录旧帧每个视角池化后的正方形网格边长 history_grid，当前帧保留局部分辨率。 |
| [`TokenPacker._visual_rows(features: Tensor, times: Tensor, valid: Tensor) → ObservationTokens`](../../exwm_core/model/encoder.py#L973) | 把 features [B,L,V,D,h,w] 按时间、视角、行、列展开，将 times 和 valid 广播到每格。 |
| [`TokenPacker._robot_rows(features: Tensor, valid: Tensor, times: Tensor, duration: Tensor, kind: TokenKind) → ObservationTokens`](../../exwm_core/model/encoder.py#L1010) | 将机器人特征 features、行掩码 valid、时间 times、时长 duration 和类型 kind 包成序列。 |
| [`TokenPacker.forward(self, visual: Tensor, proprio: Tensor, actions: Tensor, *, frame_time_s: Tensor, frame_valid: Tensor, state_time_s: Tensor, state_rows: Tensor, action_rows: Tensor) → ObservationTokens`](../../exwm_core/model/encoder.py#L1028) | 将三个分支的特征和元数据对齐，打包为 ObservationTokens。 |
| [`TokenPacker.forward.cat(field: str) → Tensor`](../../exwm_core/model/encoder.py#L1072) | 从当前、历史、状态和命令各段取出名为 field 的属性，沿序列维拼接。 |
| [`class SpacetimeEncoding`](../../exwm_core/model/encoder.py#L1088) | 给 ObservationTokens 的特征添加时间、类型和视觉位置编码，保留显式时间及掩码供路由使用。 |
| [`SpacetimeEncoding.__init__(self, max_views: int) → None`](../../exwm_core/model/encoder.py#L1091) | 根据 max_views 分配视角嵌入表，建立时间频率、行类型和二维网格位置的编码层。 |
| [`SpacetimeEncoding.forward(self, tokens: ObservationTokens) → ObservationTokens`](../../exwm_core/model/encoder.py#L1100) | 读取 tokens 的秒数、时长和类型，叠加多频时间编码，仅给视觉行增加视角和格心信息。 |

## [exwm_core/model/future_state_loss.py](../../exwm_core/model/future_state_loss.py)

M1 supervision only. No teachers enter the transition or observation encoder.

| Symbol and definition | Contract |
|---|---|
| [`class StepTargets`](../../exwm_core/model/future_state_loss.py#L21) | H0/H1 teacher batch. Origins [B,2,19,3], rotations [B,2,19,3,3], validity [B,19,4,3] and feedback [B,38].<br>`keys: tuple[SampleKey, ...], position: Tensor, rotation: Tensor, velocity: Tensor, omega: Tensor, valid: Tensor, control: Tensor, control_ok: Tensor, target: Tensor` |
| [`StepTargets.__post_init__(self)`](../../exwm_core/model/future_state_loss.py#L32) | Reject partial rotations, unreliable feedback and targets outside the H1 contract. |
| [`class LossReport`](../../exwm_core/model/future_state_loss.py#L64) | Optional scalar total, component values, per-group reductions and four counts per term.<br>`total: Tensor &#124; None, terms: dict[str, Tensor], counts: dict[str, tuple[int, int, int, int]], groups: dict[str, Tensor]` |
| [`_index(ids, device)`](../../exwm_core/model/future_state_loss.py#L73) | Map arbitrary root IDs to contiguous group indices [B] on device and return group count. |
| [`_average(x, ok, dim)`](../../exwm_core/model/future_state_loss.py#L80) | Reduce x along dim over the Boolean mask. Return a mean and a nonempty flag. |
| [`_group(x, ok, g)`](../../exwm_core/model/future_state_loss.py#L85) | Scatter valid values into n groups. Return [n] masked means and support flags. |
| [`_clean(x, ok)`](../../exwm_core/model/future_state_loss.py#L92) | Set unavailable coordinates to zero and reject nonfinite eligible values. |
| [`_huber(x)`](../../exwm_core/model/future_state_loss.py#L99) | Elementwise unit-threshold robust penalty preserving the input shape. |
| [`class FutureStateLoss`](../../exwm_core/model/future_state_loss.py#L104) | Equal group weights. Optional relative term is off by default. |
| [`FutureStateLoss.__init__(self, *, increment=False, relative_weight=0.0, position_m=0.005, velocity_m_s=0.1, omega_rad_s=1.0)`](../../exwm_core/model/future_state_loss.py#L111) | Configure one-step physical scales and grouping weights. |
| [`FutureStateLoss.forward(self, root: StepRoot, out: ForecastFrame, y: StepTargets) → LossReport`](../../exwm_core/model/future_state_loss.py#L130) | Compare a ForecastFrame to a signed H1 teacher using the H0 root. Return LossReport. |
| [`FutureStateLoss.forward.add(name, loss, ok)`](../../exwm_core/model/future_state_loss.py#L144) | Accumulate one loss term and its counts over valid coordinates and hierarchy levels. |

## [exwm_core/model/instruction.py](../../exwm_core/model/instruction.py)

One optional frozen language source for both Decoder and WorldAction.

| Symbol and definition | Contract |
|---|---|
| [`class FrozenText`](../../exwm_core/model/instruction.py#L19) | Encode raw strings or pre-tokenized rows, preserving every valid token. |
| [`FrozenText.__init__(self, tokenizer, encoder: nn.Module, *, max_length: int=64)`](../../exwm_core/model/instruction.py#L27) | Bind the frozen encoder, tokenizer and maximum token count for a batch of instructions. |
| [`FrozenText.from_local(cls, folder: str &#124; Path, *, max_length: int=64) → FrozenText`](../../exwm_core/model/instruction.py#L37) | Open a pinned HF T5/mT5 folder without downloading or running repo code. |
| [`FrozenText.train(self, mode: bool=True)`](../../exwm_core/model/instruction.py#L60) | A parent train() call must not activate teacher dropout. |
| [`FrozenText.encode(self, texts: Sequence[str &#124; None]) → InstructionTokens`](../../exwm_core/model/instruction.py#L66) | Tokenize non-empty user commands only. Never truncate a goal silently. |
| [`FrozenText.forward(self, ids: Tensor, valid: Tensor) → InstructionTokens`](../../exwm_core/model/instruction.py#L89) | Skip absent rows and clear padding before embedding, including sentinel IDs. |

## [exwm_core/model/latent_formation.py](../../exwm_core/model/latent_formation.py)

EX-WM V9 的结构化隐表征生成、因果观测滤波和物理编译。入口是 LatentFormation.forward。

| Symbol and definition | Contract |
|---|---|
| [`class LatentFormationConfig`](../../exwm_core/model/latent_formation.py#L65) | 配置几何输入、运动先验、校正次数、内容混合、支持回合和证据筛选参数。<br>`geometry_mode: Literal['G0', 'G1'], prior_mode: Literal['static', 'constant_velocity', 'damped'], correction_steps: int, binding_width: int, effect_width: int, mixer_mode: Literal['full', 'restricted'], mixer_layers: int, mixer_heads: int, mixer_ff_width: int, hand_queries: int, refine_com: bool, current_effects: bool, support_mode: Literal['full', 'none', 'commands', 'appearance'], geometry_bias: bool, fresh_threshold: float, clock_tolerance_s: float, d293_workspace_world_m: tuple[float, float, float] &#124; None` |
| [`LatentFormationConfig.__post_init__(self) → None`](../../exwm_core/model/latent_formation.py#L92) | 校验实例的模式、正整数尺寸、注意力头数与 D 的整除关系、手部查询数、证据阈值和同步容差。 |
| [`class WindowLayout`](../../exwm_core/model/latent_formation.py#L138) | 记录锚点、视角、当前与历史网格、状态边界数及采集时钟和掩码，用于反解 TokenPacker 的行序。<br>`num_anchors: int, num_views: int, current_grid_hw: tuple[int, int], history_grid_hw: tuple[int, int], num_state_boundaries: int, anchor_time_s: Tensor, anchor_valid: Tensor` |
| [`WindowLayout.from_window(cls, window: ObservationWindow, config: EncoderConfig) → WindowLayout`](../../exwm_core/model/latent_formation.py#L153) | 读取编码时的 window 尺寸与时钟，结合 config.history_grid 还原两种网格布局，不保存 RGB 像素。 |
| [`class GeometryEvidence`](../../exwm_core/model/latent_formation.py#L172) | 保存 G1 模式下一个锚点的相机中心、射线、实测表面点、掩码、覆盖率和深度离散程度。<br>`origin_ref: Tensor, ray_ref: Tensor, ray_valid: Tensor, surface_ref: Tensor, point_valid: Tensor, coverage: Tensor, spread_m: Tensor` |
| [`class WindowEvidence`](../../exwm_core/model/latent_formation.py#L188) | 为一段编码序列配套保存布局 layout、原始机器人历史 physical 和可选逐锚点几何 geometry。<br>`layout: WindowLayout, physical: RobotHistory, geometry: tuple[GeometryEvidence, ...] &#124; None` |
| [`WindowEvidence.from_window(cls, window: ObservationWindow, config: EncoderConfig, *, geometry: tuple[GeometryEvidence, ...] &#124; None=None) → WindowEvidence`](../../exwm_core/model/latent_formation.py#L200) | 从 window 与编码器实际使用的 config 构建布局，配上机器人记录和可选的预计算 geometry。 |
| [`class VisualAnchor`](../../exwm_core/model/latent_formation.py#L212) | 组合一个图像时刻所有视角的 tokens、逐样本校正时间 update_time_s 和可选 geometry。<br>`tokens: ObservationTokens, update_time_s: Tensor, geometry: GeometryEvidence &#124; None` |
| [`class RoutedEpisode`](../../exwm_core/model/latent_formation.py#L224) | 汇集按时间排序的视觉锚点、状态行、命令行及原生记录，timeline 可缓存该回合的机器人前缀。<br>`anchors: tuple[VisualAnchor, ...], states: ObservationTokens, commands: ObservationTokens, physical: RobotHistory, timeline: RobotTimeline &#124; None` |
| [`class RobotTimeline`](../../exwm_core/model/latent_formation.py#L235) | 按 S 个边界保存截至各时刻的机器人记忆、控制器值与有效位、部件状态和锁定掩码。<br>`hidden: Tensor, values: Tensor, valid: Tensor, parts: Tensor, locks: Tensor` |
| [`class BodyState`](../../exwm_core/model/latent_formation.py#L252) | 保存一组刚体的隐藏内容、18 维物理量、累计观测支持度和可选的逐字段锁，实体 16 个或部件 3 个。<br>`hidden: Tensor, physical: Tensor, evidence: Tensor, locked: Tensor &#124; None` |
| [`class ControllerState`](../../exwm_core/model/latent_formation.py#L266) | 保存压缩前的控制器记忆、38 个原生坐标及逐维有效位。缺测位置的填充值不能当作实测零。<br>`hidden: Tensor, values: Tensor, valid: Tensor` |
| [`class EpisodeState`](../../exwm_core/model/latent_formation.py#L275) | 将同一时刻的环境实体、手掌与两指、控制器及背景槽组成一次滤波快照。背景只参与视觉竞争。<br>`time_s: Tensor, entities: BodyState, parts: BodyState, controller: ControllerState, background: Tensor` |
| [`class Correction`](../../exwm_core/model/latent_formation.py#L286) | 汇集单个锚点的校正后状态、每格在 20 个槽上的分配权重、实体更新门和本次新增的关联质量。<br>`state: EpisodeState, assignment: Tensor, gate: Tensor, fresh: Tensor` |
| [`class EpisodeTrace`](../../exwm_core/model/latent_formation.py#L296) | 保存单回合的输入记录、各图像时刻的后验、零秒决策状态和用于计算交互效果的逐帧证据。<br>`episode: RoutedEpisode, posterior: tuple[EpisodeState, ...], final: EpisodeState, current_assignment: Tensor, observation_gate: Tensor, fresh: Tensor` |
| [`class EffectSummary`](../../exwm_core/model/latent_formation.py#L311) | 将 16 个对象描述 key 与各自的响应 effect、有效位和质量分数绑定。响应默认 128 维。<br>`key: Tensor, effect: Tensor, valid: Tensor, quality: Tensor` |
| [`class ContextReadout`](../../exwm_core/model/latent_formation.py#L324) | 保存加入交互信息的实体内容、四行全局上下文、逐实体检索结果、匹配权重及支持回合有效位。<br>`entity_content: Tensor, context: Tensor, retrieved: Tensor, support_attention: Tensor, support_valid: Tensor` |
| [`class BodyRows`](../../exwm_core/model/latent_formation.py#L340) | 将 [B,L,96] 的实体或机器人部件行解释为 18 维物理量和 78 维自由内容。属性均返回原张量的切片。<br>`values: Tensor` |
| [`BodyRows.origin_ref(self) → Tensor`](../../exwm_core/model/latent_formation.py#L346) | 从当前刚体行取出参考系中的刚体坐标原点 [B,L,3]，单位为米。 |
| [`BodyRows.rotation_6d(self) → Tensor`](../../exwm_core/model/latent_formation.py#L351) | 从当前刚体行取出局部系到参考系旋转矩阵的前两列 [B,L,6]，可用 physics.rotation 还原。 |
| [`BodyRows.velocity_ref(self) → Tensor`](../../exwm_core/model/latent_formation.py#L356) | 读取刚体原点在参考系中的线速度 [B,L,3]，单位为米每秒。 |
| [`BodyRows.omega_ref(self) → Tensor`](../../exwm_core/model/latent_formation.py#L361) | 读取参考系中的角速度 [B,L,3]，单位为弧度每秒。 |
| [`BodyRows.com_offset_local(self) → Tensor`](../../exwm_core/model/latent_formation.py#L366) | 读取从刚体原点指向质心的局部坐标偏移 [B,L,3]，单位为米。 |
| [`BodyRows.content(self) → Tensor`](../../exwm_core/model/latent_formation.py#L371) | 跳过当前行前 18 个物理字段，返回学习得到的内容 [B,L,78]。 |
| [`class StructuredLatent`](../../exwm_core/model/latent_formation.py#L377) | 供下游共享的结构化表征。输入为 FP32 的 values [B,32,96]、参考系和机器人接口标签。<br>`values: Tensor, reference_frame: ReferenceFrame, interface: RobotInterface` |
| [`StructuredLatent.visual(self) → Tensor`](../../exwm_core/model/latent_formation.py#L388) | 读取当前画面的八行外观摘要 [B,8,96]。 |
| [`StructuredLatent.entities(self) → BodyRows`](../../exwm_core/model/latent_formation.py#L393) | 将第 8 至 23 号行包装为 16 个无序环境实体的 BodyRows，槽号不代表语义类别。 |
| [`StructuredLatent.controller(self) → Tensor`](../../exwm_core/model/latent_formation.py#L398) | 读取第 24 号控制器行 [B,96]，依次为 38 个原生值、38 个有效位和 20 维自由内容。 |
| [`StructuredLatent.parts(self) → BodyRows`](../../exwm_core/model/latent_formation.py#L404) | 将第 25 至 27 号行包装为 BodyRows，顺序为手掌、左指、右指。 |
| [`StructuredLatent.context(self) → Tensor`](../../exwm_core/model/latent_formation.py#L409) | 读取最后四行交互上下文 [B,4,96]，同一决策根的各推演分支共享这些条件。 |
| [`class LatentTrainingAux`](../../exwm_core/model/latent_formation.py#L415) | 保存投影前特征、末帧分配、实体历史、更新门、支持注意力及证据质量，仅供训练正则项和诊断使用。<br>`pre_projection: Tensor, current_assignment: Tensor, entity_history: Tensor, observation_gate: Tensor, support_attention: Tensor, support_valid: Tensor, fresh: Tensor` |
| [`class FormationOutput`](../../exwm_core/model/latent_formation.py#L431) | 打包下游使用的 latent 和可选训练诊断信息 aux，默认只生成前者。<br>`latent: StructuredLatent, aux: LatentTrainingAux &#124; None` |
| [`class _Block`](../../exwm_core/model/latent_formation.py#L438) | 为各处理模块保存共同的 LatentFormationConfig，每个实例独立持有自身参数。 |
| [`_Block.__init__(self, config: LatentFormationConfig) → None`](../../exwm_core/model/latent_formation.py#L441) | 初始化 PyTorch 模块并保存传入的 config，供子类选择网络宽度和处理模式。 |
| [`class GeometrySampler`](../../exwm_core/model/latent_formation.py#L447) | 将 GeometryMaps 按 WindowLayout 采样为 G1 几何证据，覆盖范围与当前 4×4 像素格及历史池化格一致。 |
| [`GeometrySampler.forward(self, maps: GeometryMaps, layout: WindowLayout) → tuple[GeometryEvidence, ...]`](../../exwm_core/model/latent_formation.py#L450) | 核对 maps 与 layout 的尺寸，按从旧到新的顺序返回 T 份 GeometryEvidence。 |
| [`GeometrySampler.forward.sample(start: int, end: int, grid: tuple[int, int]) → list[GeometryEvidence]`](../../exwm_core/model/latent_formation.py#L467) | 在锚点区间 [start,end) 内按 grid=(行数,列数) 计算各格覆盖的像素和代表点。 |
| [`GeometrySampler.forward.sample.bins(size, n)`](../../exwm_core/model/latent_formation.py#L479) | 将长度 size 的局部网格按自适应池化规则分为 n 格，返回原图像素索引、范围掩码和格心索引。 |
| [`GeometrySampler.forward.sample.flat(a)`](../../exwm_core/model/latent_formation.py#L499) | 截取几何张量 a 的当前时间段，合并批次、锚点、视角并展平像素，保留通道轴。 |
| [`GeometrySampler.forward.sample.median(a)`](../../exwm_core/model/latent_formation.py#L508) | 按 good 掩码对每格的样本值 a 求中位数，偶数个样本取中间两值的均值，空格返回零。 |
| [`GeometrySampler.forward.sample.median.at(i)`](../../exwm_core/model/latent_formation.py#L512) | 从排好序的每格样本中按逐格序号 i 取值，移除末尾的单元素索引轴。 |
| [`GeometrySampler.forward.sample.select(a)`](../../exwm_core/model/latent_formation.py#L528) | 按每格选定的像素索引提取三通道图 a，返回 [批次×锚点×视角,格数,3]。 |
| [`window_evidence(window: ObservationWindow, config: EncoderConfig, mode: Literal['G0', 'G1']='G0') → WindowEvidence`](../../exwm_core/model/latent_formation.py#L559) | 用与编码时相同的 window、config 生成 WindowEvidence。mode 为 G0 时仅保留布局与机器人历史。 |
| [`_rows(x: ObservationTokens, start: int, end: int) → ObservationTokens`](../../exwm_core/model/latent_formation.py#L577) | 沿序列轴同步截取 x 的特征和六个元数据字段 [start,end)，返回共享底层存储的 ObservationTokens。 |
| [`_first_time(ep: RoutedEpisode) → Tensor`](../../exwm_core/model/latent_formation.py#L595) | 逐样本比较 ep 的首个锚点更新时间和最早有效机器人边界，返回起始时间 [B]。 |
| [`class TokenRouter`](../../exwm_core/model/latent_formation.py#L611) | 按 WindowEvidence 验证编码行布局，还原从旧到新的视觉锚点，将状态和命令分流给 EpisodeFilter。 |
| [`TokenRouter.forward(self, tokens: ObservationTokens, evidence: WindowEvidence, *, interface: RobotInterface, reference_frame: ReferenceFrame) → RoutedEpisode`](../../exwm_core/model/latent_formation.py#L614) | 将 tokens 与同源 evidence 配对，检查 interface、reference_frame、行数、掩码、时钟和网格坐标。 |
| [`TokenRouter.forward.views(a)`](../../exwm_core/model/latent_formation.py#L716) | 把单个锚点的逐行属性 a 还原为 [B,V,每视角格数]，以便逐视角核对有效位、时间和编号。 |
| [`class QueryPooler`](../../exwm_core/model/latent_formation.py#L761) | 用八个可学习查询汇聚末锚点视觉特征，可用手掌和两指位姿调节前一至三个查询。 |
| [`QueryPooler.__init__(self, config)`](../../exwm_core/model/latent_formation.py#L764) | 根据 config 创建八个查询向量、九维位姿投影、归一化层及指定头数的注意力池化层。 |
| [`QueryPooler.forward(self, anchor: VisualAnchor, root: EpisodeState &#124; None=None) → Tensor`](../../exwm_core/model/latent_formation.py#L773) | 从 anchor 的有效格 [B,P,D] 读出 [B,8,D]。启用手部查询时必须传入决策状态 root。 |
| [`class HistoryPrior`](../../exwm_core/model/latent_formation.py#L795) | 按时间读取已完成的机器人事件，用运动先验将 EpisodeState 推进到下一个观测或决策时刻。 |
| [`HistoryPrior.__init__(self, config: LatentFormationConfig)`](../../exwm_core/model/latent_formation.py#L798) | 保存 config，创建 20 个初始槽、机器人递归单元、部件记忆投影和线速度与角速度的衰减参数。 |
| [`HistoryPrior.prepare(self, ep: RoutedEpisode) → RoutedEpisode`](../../exwm_core/model/latent_formation.py#L806) | 扫描 ep 的 S 个边界，将状态与刚结束的命令、时长和可用性一起输入 GRU，缺测时沿用旧记忆。 |
| [`HistoryPrior.initialize(self, episode: RoutedEpisode) → EpisodeState`](../../exwm_core/model/latent_formation.py#L840) | 为独立的 episode 新建实体、部件、控制器与背景槽，读入最早时刻已完成的机器人记录，返回初态。 |
| [`HistoryPrior.initialize.body(h, xyz=(0.0, 0.0, 0.0))`](../../exwm_core/model/latent_formation.py#L851) | Seed [B,L,18] in the declared frame without changing the robot or velocity. |
| [`HistoryPrior.forward(self, state: EpisodeState, episode: RoutedEpisode, *, until_s: Tensor) → EpisodeState`](../../exwm_core/model/latent_formation.py#L870) | 读取 episode 的因果前缀，将 state 推进至逐样本目标时间 until_s [B]，返回新的 EpisodeState。 |
| [`HistoryPrior._read(self, state: EpisodeState, ep: RoutedEpisode, until: Tensor, *, initial: bool) → EpisodeState`](../../exwm_core/model/latent_formation.py#L879) | 从已准备好的 ep 查找截至 until 的最近完成边界与最近实测位姿，更新 state 并返回结果。 |
| [`HistoryPrior._read.choose(a, old)`](../../exwm_core/model/latent_formation.py#L906) | 对有新边界的样本，从时间线张量 a 取最近完成行，其余样本沿用 old。 |
| [`HistoryPrior._read.move(p, t)`](../../exwm_core/model/latent_formation.py#L926) | 以当前衰减率和配置的先验模式调用 physics.advance，将刚体字段 p 外推 t 秒。 |
| [`class SlotCorrector`](../../exwm_core/model/latent_formation.py#L948) | 用单个 VisualAnchor 校正运动先验，让环境、机器人和背景槽竞争每个视觉格，再逐槽聚合信息。 |
| [`SlotCorrector.__init__(self, config: LatentFormationConfig)`](../../exwm_core/model/latent_formation.py#L951) | 按 config.binding_width 创建视觉与几何投影、槽位查询、递归校正、置信度及物理残差网络。 |
| [`SlotCorrector._correct_pose(self, p, h, gate, center, point_weight)`](../../exwm_core/model/latent_formation.py#L975) | 根据隐藏内容 h 和更新门 gate 修正 19 个刚体的 p [B,19,18]，返回同形物理量。 |
| [`SlotCorrector.forward(self, prior: EpisodeState, anchor: VisualAnchor) → Correction`](../../exwm_core/model/latent_formation.py#L998) | 融合 prior 与当前 anchor，返回后验、[B,20,P] 分配权重、实体更新门和新增证据组成的 Correction。 |
| [`class EpisodeFilter`](../../exwm_core/model/latent_formation.py#L1090) | 将单个 RoutedEpisode 按时间滤波为 EpisodeTrace。当前与支持回合共享参数，分别初始化状态。 |
| [`EpisodeFilter.__init__(self, config: LatentFormationConfig) → None`](../../exwm_core/model/latent_formation.py#L1093) | 用相同 config 建立负责时间推进的 HistoryPrior 和负责单帧观测校正的 SlotCorrector。 |
| [`EpisodeFilter.forward(self, episode: RoutedEpisode) → EpisodeTrace`](../../exwm_core/model/latent_formation.py#L1099) | 预计算 episode 的机器人时间线，逐锚点执行先验推进与视觉校正，再推进到零秒并返回完整轨迹。 |
| [`EpisodeFilter._trace(self, episode: RoutedEpisode, steps: list[Correction], final: EpisodeState) → EpisodeTrace`](../../exwm_core/model/latent_formation.py#L1112) | 将 episode、各次校正 steps 与决策状态 final 封装为 EpisodeTrace。 |
| [`class ActionEffectEncoder`](../../exwm_core/model/latent_formation.py#L1129) | 在一个回合内将有序的实发命令序列与各实体的运动变化配对，得到可跨回合检索的 EffectSummary。 |
| [`ActionEffectEncoder.__init__(self, config: LatentFormationConfig)`](../../exwm_core/model/latent_formation.py#L1132) | 按 config.effect_width 建立命令和边界投影、序列 GRU、运动响应网络及对象键和外观投影。 |
| [`ActionEffectEncoder.forward(self, trace: EpisodeTrace, *, mode: str='full') → EffectSummary`](../../exwm_core/model/latent_formation.py#L1143) | 按 mode 从 trace 生成对象键、响应 [B,16,E]、有效位和质量。commands 仅编码命令与时长， appearance 仅汇聚末帧外观，full 将完整命令区间与两个可读图像端点的变化配对。 |
| [`class ContextResampler`](../../exwm_core/model/latent_formation.py#L1266) | 用当前对象键在支持回合中检索交互响应，允许匹配为空，再将实体与机器人信息汇成四行上下文。 |
| [`ContextResampler.__init__(self, config)`](../../exwm_core/model/latent_formation.py#L1269) | 根据 config 创建对象查询、支持键与响应投影、可学习的空匹配向量及四个全局池化查询。 |
| [`ContextResampler.forward(self, root: EpisodeState, current: EffectSummary, support: tuple[EffectSummary, ...]) → ContextReadout`](../../exwm_core/model/latent_formation.py#L1281) | 以决策状态 root、当前摘要 current 和 M 个支持摘要 support 生成 ContextReadout。 |
| [`class ContentMixer`](../../exwm_core/model/latent_formation.py#L1330) | 混合视觉、实体、控制器、部件和上下文的隐藏内容，不将注意力残差写回受保护的物理字段。 |
| [`ContentMixer.__init__(self, config)`](../../exwm_core/model/latent_formation.py#L1333) | 按 config 创建角色嵌入、物理量投影和多层预归一化 Transformer，并预计算受限模式的读取掩码。 |
| [`ContentMixer.forward(self, visual: Tensor, root: EpisodeState, conditions: ContextReadout) → Tensor`](../../exwm_core/model/latent_formation.py#L1362) | 将 visual、root 中的物理量与机器人记忆、conditions 中的实体和上下文按固定行序拼接。 |
| [`class StructuredProjector`](../../exwm_core/model/latent_formation.py#L1385) | 将 32 行隐藏内容压缩至 96 维，按固定布局合入控制器和刚体字段，产生 StructuredLatent。 |
| [`StructuredProjector.__init__(self, config)`](../../exwm_core/model/latent_formation.py#L1388) | 保存 config，为视觉、实体、控制器、部件和上下文分别建立输出投影，另建环境质心偏移修正层。 |
| [`StructuredProjector.forward(self, hidden: Tensor, root: EpisodeState, *, reference_frame: ReferenceFrame, interface: RobotInterface, conditions: ContextReadout) → StructuredLatent`](../../exwm_core/model/latent_formation.py#L1398) | 将 hidden [B,32,D] 与 root 的受保护字段组装为 FP32 [B,32,96]，保留 reference_frame 和 interface。 |
| [`class LatentFormation`](../../exwm_core/model/latent_formation.py#L1439) | 从编码结果和同源窗口证据生成一次决策共享的隐表征。架构与字段约定见 LATENT_FORMATION_DESIGN.md。 |
| [`LatentFormation.__init__(self, config: LatentFormationConfig &#124; None=None) → None`](../../exwm_core/model/latent_formation.py#L1442) | 采用可选 config 或默认配置，依次组装路由、滤波、视觉汇聚、效果编码、上下文检索、混合和投影模块。 |
| [`LatentFormation.encode_episode(self, tokens: ObservationTokens, evidence: WindowEvidence, source: EncoderOutput) → EpisodeTrace`](../../exwm_core/model/latent_formation.py#L1455) | 将单回合的 tokens 与 evidence 路由并滤波为 EpisodeTrace，source 仅提供接口与参考系标签。 |
| [`LatentFormation.forward(self, encoded: EncoderOutput, *, current: WindowEvidence, support: tuple[WindowEvidence, ...]=(), return_aux: bool=False) → FormationOutput`](../../exwm_core/model/latent_formation.py#L1471) | 用当前证据 current 和按顺序传入的 support 与 encoded 中的各窗口一一配对，独立滤波后汇总。 |
| [`LatentFormation.from_trace(self, trace: EpisodeTrace, earlier: tuple[EffectSummary, ...]=(), *, return_aux: bool=False) → FormationOutput`](../../exwm_core/model/latent_formation.py#L1505) | 从当前轨迹 trace 与支持摘要 earlier 提取交互条件和末帧视觉，混合后投影，按 return_aux 返回诊断量。 |
| [`LatentFormation._aux(self, hidden: Tensor, trace: EpisodeTrace, conditions: ContextReadout) → LatentTrainingAux`](../../exwm_core/model/latent_formation.py#L1535) | 将实际投影输入 hidden、轨迹 trace 和检索结果 conditions 整理为 LatentTrainingAux，保留原有梯度路径。 |
| [`class DynamicState`](../../exwm_core/model/latent_formation.py#L1554) | 保存推演边界的 19 个刚体位姿和速度、控制器数值与掩码，顺序为 16 个实体、手掌、左指、右指。<br>`origin_ref: Tensor, rotation_ref_from_body: Tensor, velocity_ref: Tensor, omega_ref: Tensor, controller: Tensor, controller_valid: Tensor, controller_observed: Tensor, controller_supported: Tensor` |
| [`class RootConditions`](../../exwm_core/model/latent_formation.py#L1571) | 保存每个决策根只推断一次的局部锚点、质心、逐物体条件、上下文、存在与拓扑分数和接口标签。<br>`anchors_local: Tensor, com_offset_local: Tensor, object_condition: Tensor, context: Tensor, existence_logits: Tensor, topology_logits: Tensor, reference_frame: ReferenceFrame, interface: RobotInterface` |
| [`class CompiledWorld`](../../exwm_core/model/latent_formation.py#L1588) | 将可随推演变化的初态 initial 和同一决策根共享的固定条件 fixed 作为物理编译结果交给下游。<br>`initial: DynamicState, fixed: RootConditions` |
| [`class PhysicsCompiler`](../../exwm_core/model/latent_formation.py#L1595) | 从 StructuredLatent 和接口常量生成 CompiledWorld。调用方在成形后显式执行这一步。 |
| [`PhysicsCompiler.__init__(self, condition_width: int=32)`](../../exwm_core/model/latent_formation.py#L1601) | 用正整数 condition_width 指定每个刚体的条件宽度，建立内容、局部锚点、存在性与结构关系预测层。 |
| [`PhysicsCompiler.forward(self, latent: StructuredLatent) → CompiledWorld`](../../exwm_core/model/latent_formation.py#L1614) | 校验 latent 为 FP32 的 [B,32,96] 结构化表征，关闭自动混合精度后编译为初态和可微固定条件。 |
| [`PhysicsCompiler._compile(self, z: StructuredLatent) → CompiledWorld`](../../exwm_core/model/latent_formation.py#L1621) | 解包 z 的控制器与 19 个刚体，恢复旋转矩阵，生成每个刚体的六个局部锚点、条件和对称拓扑分数。 |

## [exwm_core/model/latent_physics.py](../../exwm_core/model/latent_physics.py)

EX-WM 隐表征使用的可微运动学和机器人字段转换函数。所有函数都直接处理张量。

| Symbol and definition | Contract |
|---|---|
| [`columns(r: Tensor) → Tensor`](../../exwm_core/model/latent_physics.py#L27) | 从局部系到参考系的旋转矩阵 r [...,3,3] 中依次取前两列，展平为 [...,6]。 |
| [`rotation(x: Tensor) → Tensor`](../../exwm_core/model/latent_physics.py#L32) | 将 x [...,6] 中的两个列向量正交化，用叉乘补齐第三列，返回 [...,3,3]。 |
| [`so3_exp(w: Tensor) → Tensor`](../../exwm_core/model/latent_physics.py#L48) | 把空间旋转向量 w [...,3] 映射为左乘的旋转增量 [...,3,3]，小角度下用级数避免除零。 |
| [`so3_log(r: Tensor) → Tensor`](../../exwm_core/model/latent_physics.py#L62) | 求旋转矩阵 r [...,3,3] 的主值对数，返回空间旋转向量 [...,3]。 |
| [`advance(p: Tensor, dt: Tensor, rates: Tensor, mode: str) → Tensor`](../../exwm_core/model/latent_physics.py#L84) | 将刚体状态 p [B,L,18] 按每个样本的 dt [B] 秒向前推进，返回相同布局的状态。 |
| [`_panda(q: Tensor, dq: Tensor) → tuple[Tensor, Tensor, Tensor, Tensor]`](../../exwm_core/model/latent_physics.py#L114) | 输入 L3_R1 七个臂关节的角度 q 和角速度 dq [...,7]，按连杆顺序累积变换和关节转轴。 |
| [`l3_parts(q: Tensor, dq: Tensor, interface: RobotInterface, *, tcp: Tensor &#124; None=None) → Tensor`](../../exwm_core/model/latent_physics.py#L168) | 由 interface、关节坐标 q 和速度 dq [...,m] 计算手掌及左右手指的状态 [...,3,18]。 |
| [`l3_anchors(like: Tensor) → Tensor`](../../exwm_core/model/latent_physics.py#L217) | 沿用 like 的设备和类型，返回手掌与两指在各自局部系内的碰撞几何极点 [3,6,3]，先正轴后负轴。 |
| [`controller_mask(interface: RobotInterface, device: torch.device) → Tensor`](../../exwm_core/model/latent_physics.py#L227) | 按 interface 在 device 上构造 [38] 布尔掩码，标记接口支持的坐标，实际观测情况另由有效位表示。 |
| [`measured_robot(robot: RobotHistory) → tuple[Tensor, Tensor, Tensor, Tensor]`](../../exwm_core/model/latent_physics.py#L246) | 将 robot 的原生状态和已结束的命令对齐到 S 个边界，按行及字段掩码清理缺失值。 |
| [`measured_robot.pack(a, b)`](../../exwm_core/model/latent_physics.py#L277) | 将 L3 状态 a 和对齐后的命令 b 按 q、dq、锁存目标、上次力、命令补齐到 38 维，数值与掩码共用。 |

## [exwm_core/model/latent_probes.py](../../exwm_core/model/latent_probes.py)

EX-WM 表征对照实验工具，包含投影采样、支持回合去重、观测基线和可选条件读出探针。

| Symbol and definition | Contract |
|---|---|
| [`class ProjectionBatch`](../../exwm_core/model/latent_probes.py#L35) | 保存同一槽位在不同母样本上的投影输入 hidden、输出 endpoint、原批次行号、槽号和可用标记。<br>`hidden: Tensor, endpoint: Tensor, rows: Tensor, slot: int, usable: bool` |
| [`sadl_rows(output: FormationOutput, mothers: Tensor, eligible: Tensor, *, step: int, visual: bool=False, minimum: int=2) → ProjectionBatch`](../../exwm_core/model/latent_probes.py#L48) | 从带 aux 的 output 中取同一槽位的投影前后特征，按 mothers [B] 去重，返回 ProjectionBatch。 |
| [`check_support_keys(keys: Sequence[Hashable]) → None`](../../exwm_core/model/latent_probes.py#L88) | 检查同一决策根下的来源键 keys（回合、区间起止）是否重复，重复时抛出 ValueError。 |
| [`class ProbeInput`](../../exwm_core/model/latent_probes.py#L98) | 用 values [B,N,W] 与可读掩码 valid [B,N] 统一表示探针输入。全量观测 W=192，压缩后 W=96。<br>`values: Tensor, valid: Tensor` |
| [`probe_input(source: StructuredLatent &#124; CompiledWorld) → ProbeInput`](../../exwm_core/model/latent_probes.py#L105) | 将 source 转成宽度为 96 的 ProbeInput，方便比较物理编译前后的信息保留程度。 |
| [`class ReadoutProbe`](../../exwm_core/model/latent_probes.py#L141) | 用单个查询对 ProbeInput 做掩码注意力池化，再用小网络读出结果，可用候选命令或任务向量调节查询。 |
| [`ReadoutProbe.__init__(self, output_width: int, *, width: int=96, condition_width: int=0)`](../../exwm_core/model/latent_probes.py#L144) | 按输入行宽 width 和预测维数 output_width 创建查询、四头注意力与读出网络。 |
| [`ReadoutProbe.forward(self, x: ProbeInput, condition: Tensor &#124; None=None) → Tensor`](../../exwm_core/model/latent_probes.py#L157) | 从 x 的 [B,N,W] 特征中仅读取有效行，按配置将 condition [B,C] 加入查询。 |
| [`class FullObservation`](../../exwm_core/model/latent_probes.py#L173) | 保存未压缩的观测 rows 和当前末边界的 controller [B,76]，后者由 38 个数值及其有效位组成。<br>`rows: ProbeInput, controller: Tensor` |
| [`full_observation(encoded: EncoderOutput, *, current: WindowEvidence, support: tuple[WindowEvidence, ...]=(), geometry_mode: str='G0') → FullObservation`](../../exwm_core/model/latent_probes.py#L180) | 按顺序配对 encoded 与 current、support 证据，返回用于全量读出和通用压缩的 FullObservation。 |
| [`full_observation.add(x: Tensor, valid: Tensor)`](../../exwm_core/model/latent_probes.py#L197) | 将 x 末维补零到 192，按 valid 清空不可读行，把特征与掩码分别加入外层列表。 |
| [`full_observation.append(tokens: ObservationTokens, ev: WindowEvidence, i: int)`](../../exwm_core/model/latent_probes.py#L204) | 用 ev 对齐单回合 tokens，追加带序号 i 的编码、原生记录和可选几何，返回末边界控制器值及掩码。 |
| [`class PerceiverBaseline`](../../exwm_core/model/latent_probes.py#L265) | 将 FullObservation 压缩为 [B,32,96]，供同容量对照。自由行没有刚体字段约束，不能传给物理编译器。 |
| [`PerceiverBaseline.__init__(self, *, copy_controller: bool=True, layers: int=2)`](../../exwm_core/model/latent_probes.py#L271) | 创建 32 个查询、交叉注意力、layers 层自注意力与输出投影。copy_controller 控制是否复制控制器字段。 |
| [`PerceiverBaseline.forward(self, obs: FullObservation) → ProbeInput`](../../exwm_core/model/latent_probes.py#L291) | 查询 obs 中的可读行并混合、投影至 96 维。按 copy_controller 决定是否替换第 24 号行的前 76 维。 |

## [exwm_core/model/measurement_readout.py](../../exwm_core/model/measurement_readout.py)

Probe coordinates only. Preserve the raw controller in Z and physics inputs.

| Symbol and definition | Contract |
|---|---|
| [`bounded_readout(z: StructuredLatent) → Tensor`](../../exwm_core/model/measurement_readout.py#L9) | Return a copy [B,32,96] with one bounded block, not a new physical state. |

## [exwm_core/model/predicter_actor_coupling.py](../../exwm_core/model/predicter_actor_coupling.py)

Historical empty module. Use exwm_joint.model.Joint and predictor_v9.Predictor.


## [exwm_core/model/predictor.py](../../exwm_core/model/predictor.py)

M1 Root-Step. Observed Z -&gt; one immutable root -&gt; independent H1 candidates.

| Symbol and definition | Contract |
|---|---|
| [`class StepRoot`](../../exwm_core/model/predictor.py#L28) | Compiled H0, bound once. Selection copies rows without calling FK again.<br>`latent: StructuredLatent, state: DynamicState, snapshot: d.RootSnapshot, rotation_ok: Tensor` |
| [`StepRoot.__post_init__(self)`](../../exwm_core/model/predictor.py#L36) | Check the batch, canonical world frame, interface, observed keys and [B,19] rotation mask. |
| [`StepRoot.compile(cls, z: StructuredLatent, compiler: PhysicsCompiler, keys: tuple[d.SampleKey, ...])`](../../exwm_core/model/predictor.py#L59) | No appearance decoder required. Use from_scene when Decoder already ran. |
| [`StepRoot.from_scene(cls, z: StructuredLatent, scene: d.SceneOutput)`](../../exwm_core/model/predictor.py#L76) | Bind [B,32,96] Z to an already decoded scene at H0 without recompiling. |
| [`StepRoot._pack(cls, frame, snapshot, ok)`](../../exwm_core/model/predictor.py#L89) | Collect the initial physical state, snapshot and rotation flags into one StepRoot. |
| [`StepRoot.select(self, indices: list[int])`](../../exwm_core/model/predictor.py#L94) | Select batch rows and their keys in the same order. Return a smaller or repeated root. |
| [`StepRoot.canonical(self) → Tensor`](../../exwm_core/model/predictor.py#L103) | Rebuild from X and C, ignoring stale explicit copies in Z. |
| [`command_keys(root: StepRoot, u: Tensor, branches: tuple[str, ...])`](../../exwm_core/model/predictor.py#L110) | Hash the actual FP32 H1 command, never the logged suffix or an action ID. |
| [`control_scales(interface)`](../../exwm_core/model/predictor.py#L126) | Output increments and Huber units. Linear q in m, revolute q in rad, dq per second, measured effort in N or Nm. Unsupported columns are masked. Latch and previous command have exact updates and no supervised residual. |
| [`command_features(interface: str, u: Tensor, dt: Tensor) → Tensor`](../../exwm_core/model/predictor.py#L143) | [B,7/4] -&gt; [B,7/5]. OSC6 native, no assumed metric conversion. L3 XYZ and full opening increment in m. Time is actual seconds / 50 ms. The binary OSC jaw is embedded separately, +1 closes. L3 positive opens. |
| [`_controller(s, u, delta, interface)`](../../exwm_core/model/predictor.py#L166) | Apply a masked residual to [B,38] feedback and copy the deterministic previous command. |
| [`_frame(root, state, latent, u, branches)`](../../exwm_core/model/predictor.py#L180) | Pair a predicted physical state and latent with branch identities in a forecast frame. |
| [`class RootStep`](../../exwm_core/model/predictor.py#L194) | One dense, permutation-equivariant shared body update; no candidate mixing. |
| [`RootStep.__init__(self, interface: str, width: int=48, mode: str='F0', condition_width: int=32, *, predict_feedback: bool &#124; None=None)`](../../exwm_core/model/predictor.py#L203) | Configure the historical one-step transition and its physical heads. |
| [`RootStep.advance(self, root: StepRoot, u: Tensor, dt: Tensor)`](../../exwm_core/model/predictor.py#L240) | Differentiable kernel, including continuous commands. No keys or teachers. |
| [`RootStep.forward(self, root: StepRoot, u: Tensor, dt: Tensor, branches: tuple[str, ...]) → d.ForecastFrame`](../../exwm_core/model/predictor.py#L309) | Return a keyed H1 for Decoder.decode_forecast. Never recompile the future. |
| [`baseline(root: StepRoot, u: Tensor, dt: Tensor, branches: tuple[str, ...], mode: str)`](../../exwm_core/model/predictor.py#L317) | Copy or constant velocity in world axes. Carry exact known controller rules. |

## [exwm_core/model/predictor_data.py](../../exwm_core/model/predictor_data.py)

Read-only fit adapters for the V9 physical and interval event objectives.

| Symbol and definition | Contract |
|---|---|
| [`class PhysicalRecords`](../../exwm_core/model/predictor_data.py#L34) | Teacher order is padded environment[0:16], palm, left, right until assemble.<br>`observed: tuple[d.SampleKey, ...], query: CommandBatch, keys: tuple[tuple[d.SampleKey, ...], ...], prefix: Tensor, boundary: BoundaryTargets, events: EventTargets &#124; None` |
| [`PhysicalRecords.h0(self) → d.DecoderTargets`](../../exwm_core/model/predictor_data.py#L45) | Create a B-row root target. No H&gt;0 field is passed to RootMatcher. |
| [`PhysicalRecords.h0.root_label(lab: d.Label) → d.Label`](../../exwm_core/model/predictor_data.py#L49) | Restrict one common teacher field to the first branch's H0. |
| [`PhysicalRecords.to(self, device: torch.device &#124; str) → PhysicalRecords`](../../exwm_core/model/predictor_data.py#L67) | Move numeric arrays together. Keys and the external branch order stay on CPU. |
| [`PhysicalRecords.to.move(a: Tensor &#124; d.Label) → Tensor &#124; d.Label`](../../exwm_core/model/predictor_data.py#L71) | Move masks and values in lockstep, preserving dtype. |
| [`_records(observed: tuple[d.SampleKey, ...], branches: tuple[str, ...], u: np.ndarray, elapsed: np.ndarray, physical: np.ndarray, t: BoundaryTargets) → PhysicalRecords`](../../exwm_core/model/predictor_data.py#L101) | Freeze [B,L,H,A] source commands as little-endian FP32 prefix hashes. |
| [`_storage(b: int, l: int, h: int) → BoundaryTargets`](../../exwm_core/model/predictor_data.py#L146) | Allocate source tensors. Missing measurements start with false masks, not zero truth. |
| [`_storage.empty(*tail: int, rotation: bool=False) → d.Label`](../../exwm_core/model/predictor_data.py#L149) | FP32 boundary values. Rotations have a single validity bit per matrix. |
| [`_put(label: d.Label, where: tuple, values: np.ndarray) → None`](../../exwm_core/model/predictor_data.py#L172) | Copy verified world-coordinate observations, requiring the exact destination shape. |
| [`interval_any(bits: np.ndarray, known: np.ndarray) → tuple[np.ndarray, np.ndarray]`](../../exwm_core/model/predictor_data.py#L181) | [25*H,...] bool at 2 ms -&gt; [H,...] (occurred, ascertainable) at 50 ms. |
| [`_l3_events(y: dict, ids: list[int], live: np.ndarray) → tuple[d.Label, d.Label]`](../../exwm_core/model/predictor_data.py#L201) | One signed L3 execution -&gt; H x (19 x 19 x 3, 16) before H0 matching. |
| [`_l3_events.aggregate(a)`](../../exwm_core/model/predictor_data.py#L245) | Keep the signed coverage of all live substeps. Dead suffix is unknown. |
| [`_d293_events(folder: Path, src, ix: np.ndarray, live: np.ndarray) → EventTargets`](../../exwm_core/model/predictor_data.py#L266) | D293_fit v1 transition rows [B,H] -&gt; global Label [B,1,H,6]. |
| [`l3_fit(ds, roots: tuple[str, ...], *, h: int=8, world: int=0, branches: tuple[str, ...] &#124; None=None, material_objects: bool=True, include_events: bool=False) → PhysicalRecords`](../../exwm_core/model/predictor_data.py#L309) | Read approved L3 main/extension fit roots of ONE driver via its verified reader. |
| [`l3_fit.empty(*tail)`](../../exwm_core/model/predictor_data.py#L340) | Unobserved/padded slots are never negative evidence. |
| [`d293_fit(folder: Path, indices: tuple[int, ...], *, h: int=8, include_events: bool=False) → PhysicalRecords`](../../exwm_core/model/predictor_data.py#L448) | Read actual OSC actions [B,1,H,7] and H+1 boundaries from D293_fit. |
| [`class _RootScene`](../../exwm_core/model/predictor_data.py#L563) | Geometry-only view accepted by Decoder.RootMatcher. No learned decoding.<br>`keys: tuple[d.SampleKey, ...], geometry: d.GeometryOutput, horizon: int, views: None` |
| [`class G0Adapter`](../../exwm_core/model/predictor_data.py#L572) | Teacher-only H0 binding and inverse slot permutation. Never passed to F. |
| [`G0Adapter.__init__(self, *, reject_m: float &#124; None=None)`](../../exwm_core/model/predictor_data.py#L575) | Use Decoder's existing H0 assignment cost, optional distance gate in m. |
| [`G0Adapter.bind_root(self, root: StepRoot, h0: d.DecoderTargets) → d.RootBinding`](../../exwm_core/model/predictor_data.py#L582) | Match [B,19] H0 identities only. Future errors cannot trigger reassignment. |
| [`G0Adapter.assemble(self, binding: d.RootBinding, query: CommandBatch, records: PhysicalRecords, run: Run=Run.G0) → PredictorTargets`](../../exwm_core/model/predictor_data.py#L591) | Map teacher bodies to slots once across [B,L,K]. Reject wrong roots and arms. |
| [`G0Adapter.assemble.map_field(lab: d.Label) → d.Label`](../../exwm_core/model/predictor_data.py#L634) | [B,L,K,J,...] in raw order -&gt; model order. Unknown slots stay invalid. |
| [`G0Adapter.assemble.map_field.gather(x: Tensor) → Tensor`](../../exwm_core/model/predictor_data.py#L638) | Gather the body axis only. Validity may have fewer trailing axes. |
| [`class D293FingerCalibration`](../../exwm_core/model/predictor_data.py#L740) | Optional fixed observation transform, fitted separately from Predictor.<br>`slope: Tensor, offset_m: Tensor, parents: frozenset[str]` |
| [`D293FingerCalibration.fit(cls, folder: Path, parents: frozenset[str]) → D293FingerCalibration`](../../exwm_core/model/predictor_data.py#L752) | Fit local finger origins = q * slope + offset on explicit fit H0 rows only. |
| [`D293FingerCalibration.apply(self, root: StepRoot) → StepRoot`](../../exwm_core/model/predictor_data.py#L789) | Use only observed TCP R,o and signed q[7:9]. Return a new canonical root. |

## [exwm_core/model/predictor_linear.py](../../exwm_core/model/predictor_linear.py)

Matrix-free local derivatives of the *same* V9 transition used for prediction.

| Symbol and definition | Contract |
|---|---|
| [`class TangentMap`](../../exwm_core/model/predictor_linear.py#L29) | A differentiable vector map with a fixed tangent support.<br>`point: Tensor, valid: Tensor, fn: Callable[[Tensor], Tensor]` |
| [`TangentMap.jvp(self, v: Tensor) → Tensor`](../../exwm_core/model/predictor_linear.py#L41) | Apply Jv. Input matches point in native units. Output matches fn(point). |
| [`TangentMap.vjp(self, w: Tensor) → Tensor`](../../exwm_core/model/predictor_linear.py#L55) | Apply J^T w on the same support. No Jacobian is materialized. |
| [`TangentMap.local(cls, net: Predictor, pred: Rollout, field: str, *, start: int=0, end: int &#124; None=None, read: Readout=WorldState.values) → TangentMap`](../../exwm_core/model/predictor_linear.py#L66) | Differentiate a suffix [start,end) at the recorded predicted X_start. |
| [`TangentMap.local.output(state=x, fixed=c, issued=u)`](../../exwm_core/model/predictor_linear.py#L97) | All paths advance the actual model without recomputing the prefix. |
| [`TangentMap.local.dense(point, fn)`](../../exwm_core/model/predictor_linear.py#L102) | Wrap a continuous perturbation point and function in a fully supported TangentMap. |
| [`TangentMap.local.physical(key, p)`](../../exwm_core/model/predictor_linear.py#L130) | Replace one physical input field at the chosen suffix boundary and differentiate that suffix. |
| [`TangentMap.total_z0(cls, net: Predictor, z: StructuredLatent, compiler: PhysicsCompiler, keys: tuple[SampleKey, ...], q: CommandBatch, *, read: Readout=WorldState.values) → TangentMap`](../../exwm_core/model/predictor_linear.py#L154) | Total derivative through P(Z0) *and* Q(Z0), before any H0 override. |
| [`TangentMap.total_z0.output(raw)`](../../exwm_core/model/predictor_linear.py#L187) | Roll continuous inputs to the selected boundary and return the requested differentiable readout. |
| [`_controller_support(x: WorldState, c: RootConditions) → Tensor`](../../exwm_core/model/predictor_linear.py#L209) | [N,38] available supported scalars. OSC last-command index 37 is binary. |

## [exwm_core/model/predictor_supervision.py](../../exwm_core/model/predictor_supervision.py)

Training-side contracts for V9. This module is never imported by physical F.

| Symbol and definition | Contract |
|---|---|
| [`class TrajectoryFamily`](../../exwm_core/model/predictor_supervision.py#L51) | One source-selected displacement readout per body, fixed at H0. |
| [`class HandProtocol`](../../exwm_core/model/predictor_supervision.py#L60) | Readout units are metres. The 15D protocol adds two 50 mm palm levers. |
| [`HandProtocol.width(self) → int`](../../exwm_core/model/predictor_supervision.py#L69) | Dimension of both the readout and its signed coordinate mask. |
| [`HandProtocol.uses_points(self) → bool`](../../exwm_core/model/predictor_supervision.py#L74) | True only for an explicit pair of material anchors per direction. |
| [`class BoundaryTargets`](../../exwm_core/model/predictor_supervision.py#L80) | Dense H0..H teachers. Per-coordinate masks match vectors, R uses [B,L,K,J].<br>`position: Label, rotation: Label, velocity: Label, omega: Label, position_is_com: Tensor, velocity_is_com: Tensor, points: Label, relative: Label, finger_gap: Label, trajectory_family: Tensor, finger_points: Tensor` |
| [`class EventTargets`](../../exwm_core/model/predictor_supervision.py#L102) | One source schema per microbatch. Unknown observability is not absence.<br>`schema: str, edges: Label &#124; None, dual: Label &#124; None, global_events: Label &#124; None, receipts: tuple[tuple[SampleKey, ...], ...] &#124; None` |
| [`EventTargets.validate(self, port: str, shape: tuple[int, ...]) → None`](../../exwm_core/model/predictor_supervision.py#L122) | Check the V9 canonical event dictionary and its active tail before P3. |
| [`class HandDirections`](../../exwm_core/model/predictor_supervision.py#L161) | One signed hand protocol per set of D eligible nominal work points.<br>`protocol: HandProtocol, receipts: tuple[tuple[SampleKey, ...], ...], nominal: Tensor, horizon: Tensor, direction: Tensor, dose: Tensor, delta_m: Label, finger_points: Tensor &#124; None` |
| [`HandDirections.__post_init__(self) → None`](../../exwm_core/model/predictor_supervision.py#L181) | Reject unknown versions and anchor IDs incompatible with the readout. |
| [`HandDirections.to(self, device: torch.device &#124; str) → HandDirections`](../../exwm_core/model/predictor_supervision.py#L200) | Move all D rows with validity, nominal offsets and optional point IDs. |
| [`HandDirections.prefix(self, h: int) → HandDirections &#124; None`](../../exwm_core/model/predictor_supervision.py#L220) | Restrict to issued commands [0,h), without relabeling any H2 row as H1. |
| [`HandDirections.check_receipts(self, targets: PredictorTargets, query: CommandBatch &#124; None=None) → None`](../../exwm_core/model/predictor_supervision.py#L249) | Check sparse teacher identity and coverage outside AD before scheduling J. |
| [`class PredictorTargets`](../../exwm_core/model/predictor_supervision.py#L411) | Target-side only. Identical physical support across the four runs.<br>`keys: tuple[tuple[SampleKey, ...], ...], binding: RootBinding, physical_prefix: Tensor, boundary: BoundaryTargets, events: EventTargets &#124; None, directions: HandDirections &#124; None` |
| [`class CodeRecord`](../../exwm_core/model/predictor_supervision.py#L423) | Serializable probability on [interval, interval+1), in 50 ms ticks.<br>`schema_version: str, interval: int, actor_slot: int &#124; tuple[int, int] &#124; None, target_slot: int &#124; None, predicate: str, probability: float, scope: str` |
| [`code_records(pred: Rollout, root: int, branch: int) → Iterator[CodeRecord]`](../../exwm_core/model/predictor_supervision.py#L440) | Decode one branch into source-typed records. No future labels or H0 matcher. |
| [`event_fields(pred: Rollout, y: PredictorTargets) → Iterator[tuple[str, Tensor, Tensor, Tensor]]`](../../exwm_core/model/predictor_supervision.py#L461) | Yield predicate, logits, detached target, valid, each tensor [B,L,H,E]. |
| [`class TeacherAdapter`](../../exwm_core/model/predictor_supervision.py#L535) | Source-specific data seam. Separate raw observed evidence from future teachers. |
| [`TeacherAdapter.bind_root(self, root: StepRoot, h0: object) → RootBinding`](../../exwm_core/model/predictor_supervision.py#L538) | Match [B,J_raw] H0 teachers once, with role, local point and symmetry mapping. |
| [`TeacherAdapter.assemble(self, binding: RootBinding, query: CommandBatch, records: object, run: Run) → PredictorTargets`](../../exwm_core/model/predictor_supervision.py#L546) | Align receipts, source masks and [B,L,H,A] commands to fixed H0 slots. |
| [`class Sensitivity`](../../exwm_core/model/predictor_supervision.py#L559) | Parameter-free operators on one differentiable tensor-to-tensor map. |
| [`Sensitivity.jvp(fn: Callable[[Tensor], Tensor], point: Tensor, v: Tensor) → Tensor`](../../exwm_core/model/predictor_supervision.py#L568) | Return Dfn(point)v in output shape, e.g. [D,2,9], preserving mixed AD. |
| [`Sensitivity.vjp(fn: Callable[[Tensor], Tensor], point: Tensor, adjoint: Tensor) → Tensor`](../../exwm_core/model/predictor_supervision.py#L575) | Return Dfn(point)^T adjoint in input shape, without forming a dense matrix. |
| [`Sensitivity.hand_m(x: WorldState, c: RootConditions, points: Tensor &#124; None=None, *, protocol: HandProtocol=HandProtocol.ORIGIN9) → Tensor`](../../exwm_core/model/predictor_supervision.py#L583) | Read [N,9 or 15] metres. Never select an anchor from a future contact. |
| [`Sensitivity.hand_jvp(cls, model: Predictor, pred: Rollout, labels: HandDirections) → Tensor`](../../exwm_core/model/predictor_supervision.py#L620) | Recompute sparse nominal paths. [D,A_cont] directions -&gt; [D,9/15] tangents. |
| [`Sensitivity.hand_jvp.readout(continuous: Tensor) → Tensor`](../../exwm_core/model/predictor_supervision.py#L659) | [D,H&lt;=2,A_cont] -&gt; [D,9/15] selected hand responses, never event logits. |
| [`class Atom`](../../exwm_core/model/predictor_supervision.py#L676) | One (port, field, h) before sibling and ancestor reduction.<br>`numerator: Tensor, denominator: Tensor, roots: tuple[tuple, ...]` |
| [`_atom(pred: Rollout, y: PredictorTargets, field: str, error: Tensor, valid: Tensor, horizons: tuple[int, ...]) → dict[str, Atom]`](../../exwm_core/model/predictor_supervision.py#L688) | [B,L,H,J,P,D] elementwise losses -&gt; sufficient statistics for each selected h. |
| [`_average(values: Tensor, mask: Tensor, axis: int) → tuple[Tensor, Tensor]`](../../exwm_core/model/predictor_supervision.py#L716) | Remove one axis, returning its masked mean and explicit nonempty flag. |
| [`_merge_keys(keys: tuple, sums: Tensor, counts: Tensor) → tuple[tuple, Tensor, Tensor]`](../../exwm_core/model/predictor_supervision.py#L722) | Join repeated roots or parents along axis zero. Preserve all trailing axes. |
| [`_merge_keys.group(x: Tensor) → Tensor`](../../exwm_core/model/predictor_supervision.py#L732) | Add rows with a common index, retaining gradients of every numerator. |
| [`_parent_sum(parts: list[Atom]) → tuple[Tensor, Tensor]`](../../exwm_core/model/predictor_supervision.py#L739) | Return sum of ancestor means and eligible ancestor count for one atomic field. |
| [`_boundary(pred: Rollout, field: str) → Tensor`](../../exwm_core/model/predictor_supervision.py#L761) | Stack a DynamicState field as [B,L,K,19,...] including the model's H0. |
| [`_selected_frames(pred: Rollout, target: BoundaryTargets) → tuple[Tensor, Tensor, Tensor]`](../../exwm_core/model/predictor_supervision.py#L768) | Return selected p, v and COM [B,L,K,19,3]. Each uses its own world reference. |
| [`_displacement(predicted: Tensor, label: Label) → tuple[Tensor, Tensor]`](../../exwm_core/model/predictor_supervision.py#L787) | D_h(q)=q_h-q_0 on each side. Require BOTH endpoints for each coordinate. |
| [`_check_boundary(pred: Rollout, t: BoundaryTargets) → None`](../../exwm_core/model/predictor_supervision.py#L796) | Validate label shapes and visible values independently of prediction quality. |
| [`class LossTerms`](../../exwm_core/model/predictor_supervision.py#L857) | Global, already normalized scalars. Absent terms are None, never measured zeros.<br>`state: Tensor, trajectory: Tensor, code: Tensor &#124; None, direction: Tensor &#124; None` |
| [`class PredictorLoss`](../../exwm_core/model/predictor_supervision.py#L866) | Separate physical, trajectory, interval and sparse derivative risks. |
| [`PredictorLoss.__init__(self, run: Run, *, horizons: tuple[int, ...]=(1, 2, 4, 8), source_weights: dict[str, float] &#124; None=None)`](../../exwm_core/model/predictor_supervision.py#L874) | Set supported supervision boundaries and optional fixed per-port weights. |
| [`PredictorLoss.state_atoms(self, pred: Rollout, y: PredictorTargets) → dict[str, Atom]`](../../exwm_core/model/predictor_supervision.py#L903) | H&gt;0 physical labels -&gt; independent atoms, including future palm/fingers. |
| [`PredictorLoss.trajectory_atoms(self, pred: Rollout, y: PredictorTargets) → dict[str, Atom]`](../../exwm_core/model/predictor_supervision.py#L952) | Use D_h(q)=q_h-q_0 independently on predicted and actual boundaries. |
| [`PredictorLoss.code_atoms(self, pred: Rollout, y: PredictorTargets) → dict[str, Atom]`](../../exwm_core/model/predictor_supervision.py#L1001) | All k=0..H-1. LC=mean_valid(softplus(logit)-label*logit). |
| [`PredictorLoss.direction_atoms(self, jv: Tensor, y: HandDirections) → dict[str, Atom]`](../../exwm_core/model/predictor_supervision.py#L1029) | [D,9/15] -&gt; LJ=mean_valid(((2*a[:,None]*Jv-delta_m*)/.001m)^2). |
| [`PredictorLoss.forward(self, model: Predictor, pred: Rollout, y: PredictorTargets, *, code_scheduled: bool &#124; None=None) → dict[str, Atom]`](../../exwm_core/model/predictor_supervision.py#L1081) | Collect exactly one physical microbatch plus its eligible auxiliary terms. |
| [`PredictorLoss.update_terms(self, model: Predictor, batches: list[tuple[StepRoot, CommandBatch, PredictorTargets]], *, direction_scheduled: bool) → LossTerms`](../../exwm_core/model/predictor_supervision.py#L1166) | Run one factorial update over homogeneous, independently signed buckets. |
| [`PredictorLoss.reduce_update(self, microbatches: list[dict[str, Atom]], *, direction_scheduled: bool) → LossTerms`](../../exwm_core/model/predictor_supervision.py#L1209) | Merge one global update, including repeated ancestors and uneven ranks. |
| [`PredictorLoss.reduce_update.risk(field: str) → Tensor`](../../exwm_core/model/predictor_supervision.py#L1306) | Combine eligible sources within each h, then equal-weight supported h. |
| [`PredictorLoss.use_direction_loss(self, *, has_signed_forks: bool) → bool`](../../exwm_core/model/predictor_supervision.py#L1359) | The data manifest may contain signed forks in every cell of the factorial. |
| [`PredictorLoss.objective(self, t: LossTerms, *, direction_scheduled: bool, aux_scale: float=1.0) → Tensor`](../../exwm_core/model/predictor_supervision.py#L1363) | Normalized scalar objective. Warm C,J together, keep base coefficients fixed. |

## [exwm_core/model/predictor_tj3.py](../../exwm_core/model/predictor_tj3.py)

Fit-only TJ3 adapter for identical physical starts across all four arms.

| Symbol and definition | Contract |
|---|---|
| [`_check(condition, message: str) → None`](../../exwm_core/model/predictor_tj3.py#L52) | Fail closed even under python -O. Do not silently prune a bad teacher. |
| [`_module(path: str, expected: str)`](../../exwm_core/model/predictor_tj3.py#L58) | Load one pinned standalone release reader without changing sys.path. |
| [`class DirectionRow`](../../exwm_core/model/predictor_tj3.py#L71) | One H0 key, one translation axis and one accepted measurement boundary.<br>`batch: int, axis: int, h: int, dose: float, delta_m: np.ndarray, valid: np.ndarray, slope_gap: float` |
| [`DirectionRow.slots(self) → tuple[int, ...]`](../../exwm_core/model/predictor_tj3.py#L83) | Branch offsets ordered nominal, -a, +a, -2a, +2a. |
| [`qualify(row: dict, batch: int, runs: list, meta: list) → DirectionRow &#124; None`](../../exwm_core/model/predictor_tj3.py#L89) | Independently recheck one signed train row on its five actual executions. |
| [`qualify.gates(norm)`](../../exwm_core/model/predictor_tj3.py#L190) | Vector and coordinate checks, retaining the release's stricter mask. |
| [`qualify.gates.relative(a, b, floor)`](../../exwm_core/model/predictor_tj3.py#L193) | Normalize a directional discrepancy by the larger norm or the noise floor. |
| [`class TJ3Batch`](../../exwm_core/model/predictor_tj3.py#L217) | Independent API for observation, shared physics and sparse J witnesses.<br>`records: PhysicalRecords, window: ObservationWindow, tcp: tuple[DirectionRow, ...], objects: tuple[DirectionRow, ...]` |
| [`TJ3Batch.bind(self, root: StepRoot, run: Run=Run.G1) → tuple[StepRoot, PredictorTargets]`](../../exwm_core/model/predictor_tj3.py#L225) | Make matched physical starts for all arms, retaining only authorized J. |
| [`TJ3Batch.directions(self) → HandDirections`](../../exwm_core/model/predictor_tj3.py#L251) | Pack signed TCP coordinates only. Missing finger and lever targets stay absent. |
| [`class TJ3Pilot`](../../exwm_core/model/predictor_tj3.py#L285) | Only signed original fit projection v0005. No discovery of private splits. |
| [`TJ3Pilot.__init__(self)`](../../exwm_core/model/predictor_tj3.py#L288) | Validate the pinned family route and load the release's hash-checking reader. |
| [`TJ3Pilot.read(self, parents: tuple[int, ...], *, h: int=2) → TJ3Batch`](../../exwm_core/model/predictor_tj3.py#L340) | Read 13 common branches per fit parent, with H supplied by the caller. |
| [`_history(rows: list[dict]) → ObservationWindow`](../../exwm_core/model/predictor_tj3.py#L465) | Four 20 Hz RGB-D anchors [B,4,2,3,96,96] and prop18. No issued history in TJ3. |
| [`_history.stack(name)`](../../exwm_core/model/predictor_tj3.py#L468) | Stack the named per-root NumPy arrays into a batch-first Torch tensor. |
| [`physical_start(root: StepRoot, y: PredictorTargets) → StepRoot`](../../exwm_core/model/predictor_tj3.py#L506) | Offline TJ3 physical-state arm only. Use matched H0 initial conditions. |
| [`physical_start.field(current, lab)`](../../exwm_core/model/predictor_tj3.py#L521) | Select observed H0 object coordinates only under the trusted teacher mask. |

## [exwm_core/model/predictor_v9.py](../../exwm_core/model/predictor_v9.py)

V9 G0 / GC0 / G1 / GC1 action-conditioned physical predictor. One shared F, four supervision experiments.

| Symbol and definition | Contract |
|---|---|
| [`class Run`](../../exwm_core/model/predictor_v9.py#L38) | Predictor supervision factorial. Independent of Encoder geometry_mode. |
| [`Run.code(self) → bool`](../../exwm_core/model/predictor_v9.py#L47) | Return whether this run owns the auxiliary interval head. |
| [`Run.jacobian(self) → bool`](../../exwm_core/model/predictor_v9.py#L52) | Return whether signed physical J supervision is required for the run. |
| [`class PredictorConfig`](../../exwm_core/model/predictor_v9.py#L58) | One common architecture. Change only run in a paired four-way comparison.<br>`run: Run, width: int, heads: int, layers: int, ffn: int, action_width: int, code_seed: int, geometry_bias: bool, topology_bias: bool` |
| [`PredictorConfig.__post_init__(self) → None`](../../exwm_core/model/predictor_v9.py#L72) | Accept exact run names and reject impossible head layouts before allocation. |
| [`class CommandBatch`](../../exwm_core/model/predictor_v9.py#L81) | One homogeneous query bucket at 20 Hz. Known zero is a real command.<br>`u: Tensor, dt_s: Tensor, known: Tensor, execution_order: tuple[str, ...]` |
| [`CommandBatch.from_ns(cls, u: Tensor, elapsed_ns: Tensor, branches: tuple[str, ...]=()) → CommandBatch`](../../exwm_core/model/predictor_v9.py#L98) | Turn integral [B,L,H] interval lengths into canonical FP32 seconds. |
| [`CommandBatch.validate(self, root: StepRoot) → tuple[int, int, int]`](../../exwm_core/model/predictor_v9.py#L115) | Check shapes, units and data outside the transformed kernel. Return B,L,H. |
| [`class WorldState`](../../exwm_core/model/predictor_v9.py#L165) | X at one boundary. All recurrent memory lives here, including 2,270 free values.<br>`physical: DynamicState, visual: Tensor, body: Tensor, control: Tensor, rotation_ok: Tensor` |
| [`WorldState.lift(cls, root: StepRoot) → WorldState`](../../exwm_core/model/predictor_v9.py#L175) | Take H0 dynamic fields from a compiled root. Preserve its free rows and graph. |
| [`WorldState.values(self, fixed: RootConditions) → Tensor`](../../exwm_core/model/predictor_v9.py#L181) | Pack X and fixed C_r as canonical FP32 [N,32,96] without root FK. |
| [`class RigidReadout`](../../exwm_core/model/predictor_v9.py#L214) | Physical quantities from one and the same pose. No learned trajectory head.<br>`com: Tensor, com_velocity: Tensor, points: Tensor` |
| [`RigidReadout.from_state(cls, x: WorldState, fixed: RootConditions) → RigidReadout`](../../exwm_core/model/predictor_v9.py#L222) | Transport fixed offsets as column vectors. Validity for training is separate. |
| [`class IntervalCode`](../../exwm_core/model/predictor_v9.py#L235) | Unnormalized event logits for one interval. Inapplicable source tails are None.<br>`edges: Tensor &#124; None, dual: Tensor &#124; None, global_events: Tensor &#124; None` |
| [`class Rollout`](../../exwm_core/model/predictor_v9.py#L246) | H+1 numerical states and optional H interval records. No observed future.<br>`root: StepRoot, query: CommandBatch, states: tuple[WorldState, ...], events: tuple[IntervalCode, ...]` |
| [`Rollout.latent(self, h: int) → Tensor`](../../exwm_core/model/predictor_v9.py#L254) | Return [B,L,32,96] in the original Z order at boundary h, including H0. |
| [`Rollout.trajectory(self) → Tensor`](../../exwm_core/model/predictor_v9.py#L264) | Stack world material points [B,L,H+1,19,6,3] including the model's own H0. |
| [`Rollout.check_keys(self, h: int, keys: tuple[d.SampleKey, ...]) → None`](../../exwm_core/model/predictor_v9.py#L272) | Check one supplied receipt per future row without materializing future Z. |
| [`Rollout.executed_frame(self, h: int, keys: tuple[d.SampleKey, ...]) → d.ForecastFrame`](../../exwm_core/model/predictor_v9.py#L309) | Pack one verified boundary as [N,32,96] for Decoder.decode_forecast. |
| [`class TokenProjection`](../../exwm_core/model/predictor_v9.py#L322) | Project public rows to 28 dynamic queries and four read-only context rows. |
| [`TokenProjection.__init__(self, cfg: PredictorConfig)`](../../exwm_core/model/predictor_v9.py#L325) | Allocate role-shared projections. The 16 environment slots share ONE role. |
| [`TokenProjection.forward(self, x: WorldState, c: RootConditions) → tuple[Tensor, Tensor]`](../../exwm_core/model/predictor_v9.py#L356) | X,C_r -&gt; D [N,28,d] in visual/body/control order, M [N,4,d]. |
| [`class NativeAction`](../../exwm_core/model/predictor_v9.py#L410) | Encode one native command. Never read a suffix, teacher or schedule. |
| [`NativeAction.__init__(self, cfg: PredictorConfig)`](../../exwm_core/model/predictor_v9.py#L413) | Allocate separate OSC/P/R1 maps, discrete jaw, clock and interface embeddings. |
| [`NativeAction.calibrate(self, port: str, controls: Tensor) → None`](../../exwm_core/model/predictor_v9.py#L430) | Fit once on issued training controls [M,7/4]. Leave constant axes well scaled. |
| [`NativeAction.forward(self, u: Tensor, dt_s: Tensor, port: str) → Tensor`](../../exwm_core/model/predictor_v9.py#L446) | Native [N,7/4], seconds [N] -&gt; a [N,64]. Preserve continuous gradients. |
| [`class RelativeGeometry`](../../exwm_core/model/predictor_v9.py#L467) | Share one bias across the blocks. Code may also read post-step geometry. |
| [`RelativeGeometry.__init__(self, cfg: PredictorConfig)`](../../exwm_core/model/predictor_v9.py#L470) | Map 18 physical channels plus one root topology prior to one bias per head. |
| [`RelativeGeometry.forward(self, x: WorldState, c: RootConditions) → Tensor`](../../exwm_core/model/predictor_v9.py#L479) | Return [N,19,19,18] for row i and key j, from estimates only. |
| [`RelativeGeometry.attention_bias(self, edge: Tensor, c: RootConditions) → Tensor`](../../exwm_core/model/predictor_v9.py#L527) | [N,19,19,18] -&gt; [N,heads,28,32]. Zero diagonal and non-body pairs. |
| [`class ActionBlock`](../../exwm_core/model/predictor_v9.py#L544) | One pre-norm, action-modulated Transformer layer, shared across time only. |
| [`ActionBlock.__init__(self, cfg: PredictorConfig)`](../../exwm_core/model/predictor_v9.py#L547) | Allocate a 28-query / 32-key attention block with zero dropout. |
| [`ActionBlock.forward(self, dynamic: Tensor, memory: Tensor, action: Tensor, bias: Tensor &#124; None) → Tensor`](../../exwm_core/model/predictor_v9.py#L563) | D [N,28,d], M [N,4,d], a [N,64], optional bias [N,6,28,32] -&gt; D'. |
| [`ActionBlock.apply_modulation(self, dynamic: Tensor, memory: Tensor, affine: Tensor, bias: Tensor &#124; None) → Tensor`](../../exwm_core/model/predictor_v9.py#L576) | Apply [N,1,6*d] native action modulation to all 28 dynamic rows. |
| [`class StateUpdate`](../../exwm_core/model/predictor_v9.py#L602) | F0 writeback. Future hand motion has a single direct estimate per DOF. |
| [`StateUpdate.__init__(self, cfg: PredictorConfig)`](../../exwm_core/model/predictor_v9.py#L605) | Allocate parallel physical/free outputs. No second trajectory decoder. |
| [`StateUpdate.forward(self, x: WorldState, hidden: Tensor, u: Tensor, c: RootConditions) → WorldState`](../../exwm_core/model/predictor_v9.py#L612) | X_k, normalized [N,28,d], native [N,A], C_r -&gt; X_(k+1). |
| [`class DynamicsCode`](../../exwm_core/model/predictor_v9.py#L677) | Optional interval classifier. Only reads predictions and never writes to X. |
| [`DynamicsCode.__init__(self, cfg: PredictorConfig)`](../../exwm_core/model/predictor_v9.py#L680) | Allocate a shared edge embedding and independent L3 / D293 tails. |
| [`DynamicsCode.forward(self, hidden: Tensor, action: Tensor, before: Tensor, after: Tensor, port: str) → IntervalCode`](../../exwm_core/model/predictor_v9.py#L692) | [N,28,d], [N,64] and two [N,19,19,18] edges -&gt; source logits. |
| [`class Predictor`](../../exwm_core/model/predictor_v9.py#L743) | Single V9 entry. Owns F and an optional read-only head, never the upstream stack. |
| [`Predictor.__init__(self, cfg: PredictorConfig &#124; None=None)`](../../exwm_core/model/predictor_v9.py#L750) | Allocate identical physical layers in all runs before optional Code. |
| [`Predictor.step(self, x: WorldState, c: RootConditions, u: Tensor, dt_s: Tensor, *, emit_code: bool=False) → tuple[WorldState, IntervalCode &#124; None]`](../../exwm_core/model/predictor_v9.py#L785) | Advance [N] rows by one command [N,A] and clock [N], never by a chunk. |
| [`Predictor.rollout_tensors(self, x0: WorldState, c: RootConditions, u: Tensor, dt_s: Tensor, *, emit_code: bool=False) → tuple[tuple[WorldState, ...], tuple[IntervalCode, ...]]`](../../exwm_core/model/predictor_v9.py#L816) | Unroll [N,H,A] with [N,H] clocks, returning H+1 states and 0 or H codes. |
| [`Predictor.forward(self, root: StepRoot, query: CommandBatch, *, emit_code: bool=False) → Rollout`](../../exwm_core/model/predictor_v9.py#L844) | [B] observed roots + [B,L,H,A] -&gt; one shared rollout per candidate. |

## [exwm_core/model/representation_training.py](../../exwm_core/model/representation_training.py)

Training-only utilities for the EX-WM representation. No future context enters Z.

| Symbol and definition | Contract |
|---|---|
| [`fit_workspace_world_m(origins: Tensor) → tuple[float, float, float]`](../../exwm_core/model/representation_training.py#L20) | Minimax axis-aligned prior from valid training origins [frames, objects, 3]. |
| [`representation_loss_config() → DecoderLossConfig`](../../exwm_core/model/representation_training.py#L39) | Equal weight per physical field. Fail closed if any required term is absent. |
| [`fit_fields(normalizer, values: Tensor, valid: Tensor) → None`](../../exwm_core/model/representation_training.py#L55) | Fit [B,S,D] continuous fields on training windows only. Ignore missing effort. |
| [`class ResponseProbe`](../../exwm_core/model/representation_training.py#L70) | Shared slot readout. No true IDs, existence, support labels or actions in Z. |
| [`ResponseProbe.__init__(self, width: int=128)`](../../exwm_core/model/representation_training.py#L79) | Configure entity and masked prefix projections and a metric displacement readout. |
| [`ResponseProbe.forward(self, z: StructuredLatent, u: Tensor) → Tensor`](../../exwm_core/model/representation_training.py#L90) | Map L3 latent [B,32,96] and controls [B,K,8,4] to object displacement per branch and horizon. |
| [`branch_loss(error: Tensor, valid: Tensor, beta: float=1.0) → Tensor`](../../exwm_core/model/representation_training.py#L108) | Mean within each root after same-coordinate branch decomposition. |
| [`sparse_binding_loss(assignment: Tensor, slot: Tensor, visible: Tensor, xy: Tensor) → Tensor`](../../exwm_core/model/representation_training.py#L133) | Pre-gate ownership at confirmed H0 material points (training only). |

## [exwm_core/model/spatial_codec.py](../../exwm_core/model/spatial_codec.py)

Optional L3 calibration of the eight visual rows. No additional policy inputs.

| Symbol and definition | Contract |
|---|---|
| [`class _Basis`](../../exwm_core/model/spatial_codec.py#L22) | Two independent affine maps [B,2,D] -&gt; [B,2,192] and their tied inverse. |
| [`_Basis.__init__(self, size: int)`](../../exwm_core/model/spatial_codec.py#L29) | Reserve means, gain and bases for two views of feature width size. |
| [`_Basis.calibrate(self, x: Tensor, rms: float)`](../../exwm_core/model/spatial_codec.py#L36) | Estimate the retained basis and scale from training samples at a requested RMS. |
| [`_Basis.forward(self, x: Tensor) → Tensor`](../../exwm_core/model/spatial_codec.py#L57) | Project [B,2,D] features to [B,2,192] normalized coefficients. |
| [`_Basis.inverse(self, scores: Tensor) → Tensor`](../../exwm_core/model/spatial_codec.py#L63) | Reconstruct [B,2,D] from retained [B,2,192] coefficients. |
| [`class SpatialCodec`](../../exwm_core/model/spatial_codec.py#L69) | Optional replacement for the eight visual outputs only, specific to L3. |
| [`SpatialCodec.__init__(self, interface: str)`](../../exwm_core/model/spatial_codec.py#L78) | Set interface, calibrated appearance and geometry bases and persistent flags. |
| [`SpatialCodec.get_extra_state(self)`](../../exwm_core/model/spatial_codec.py#L89) | Serialize schema version and robot interface along with the state dictionary. |
| [`SpatialCodec.set_extra_state(self, state)`](../../exwm_core/model/spatial_codec.py#L92) | Reject an incompatible codec version or interface when restoring weights. |
| [`SpatialCodec._inputs(self, patch: Tensor, depth_m: Tensor, valid: Tensor)`](../../exwm_core/model/spatial_codec.py#L96) | DINOv3-S layer 9 then 12 [B,2,768,6,6], depth & mask [B,2,1,48,48]. Depth is camera z in metres. Unknown or unseen rays never become real zeros. |
| [`SpatialCodec._residual(self, d, m)`](../../exwm_core/model/spatial_codec.py#L116) | Form valid normalized depth residuals for the geometric basis. |
| [`SpatialCodec.fit(self, patch: Tensor, depth_m: Tensor, valid: Tensor)`](../../exwm_core/model/spatial_codec.py#L125) | Call once per driver, training roots only. Save state_dict with split metadata. |
| [`SpatialCodec.forward(self, root: StructuredLatent, patch: Tensor, depth_m: Tensor, valid: Tensor, frame_valid: Tensor) → StructuredLatent`](../../exwm_core/model/spatial_codec.py#L139) | Join CURRENT maps to a root [B,32,96]. Require both signed frames [B,2]. |
| [`SpatialCodec.decode_patch(self, z: StructuredLatent) → Tensor`](../../exwm_core/model/spatial_codec.py#L175) | Z only -&gt; [B,2,768,6,6] in teacher coordinates. No raw-image skip. |

## [exwm_core/model/text_encoder.py](../../exwm_core/model/text_encoder.py)

Historical empty module. Current text entry points are instruction.FrozenText and exwm_joint.task.encode_task.


## [exwm_core/model/world_action.py](../../exwm_core/model/world_action.py)

Historical flow experiment with noisy inputs. Excluded from all four public Joint runs.

| Symbol and definition | Contract |
|---|---|
| [`class WorldActionConfig`](../../exwm_core/model/world_action.py#L29) | The first mask bit lets A read W. The second lets W read A.<br>`mode: Literal['M00', 'M01', 'M10', 'M11'], horizon: int, future_steps: tuple[int, ...], width: int, heads: int, layers: int, text_width: int, environment_geometry: bool` |
| [`WorldActionConfig.__post_init__(self)`](../../exwm_core/model/world_action.py#L41) | Check the historical stream masks, horizon, width and head constraints. |
| [`class Streams`](../../exwm_core/model/world_action.py#L60) | Continuous noisy data or velocities in normalized coordinates.<br>`arm: Tensor &#124; None, visual: Tensor &#124; None` |
| [`class FlowPrediction`](../../exwm_core/model/world_action.py#L68) | Velocity from noise at s=0 to data at s=1. Jaw has no Gaussian state.<br>`velocity: Streams, close_logit: Tensor &#124; None` |
| [`class ActionChunk`](../../exwm_core/model/world_action.py#L76) | Unexecuted proposal. Never use it as an executed branch or BC receipt.<br>`commands: Tensor, close_probability: Tensor, visual: Tensor &#124; None` |
| [`ActionChunk.query(self, length: int &#124; None=None) → CommandBatch`](../../exwm_core/model/world_action.py#L83) | Pack the chosen prefix as ONE numerical candidate per root, preserving AD. |
| [`class _Layer`](../../exwm_core/model/world_action.py#L94) | Pre-norm SDPA block. Context and both streams reuse the same weights. |
| [`_Layer.__init__(self, d: int, heads: int)`](../../exwm_core/model/world_action.py#L97) | Configure a masked attention layer in the experimental flow model. |
| [`_Layer.split(self, x: Tensor) → tuple[Tensor, Tensor, Tensor]`](../../exwm_core/model/world_action.py#L106) | [B,L,D] -&gt; three [B,heads,L,D/heads] tensors. |
| [`_Layer.update(self, x: Tensor, q: Tensor, k: Tensor, v: Tensor, keep: Tensor) → Tensor`](../../exwm_core/model/world_action.py#L111) | True means readable. Every query always has the 32 H0 rows available. |
| [`class _Context`](../../exwm_core/model/world_action.py#L119) | One decision only. K/V retain their graphs during joint training.<br>`layers: tuple[tuple[Tensor, Tensor], ...], valid: Tensor` |
| [`class WorldAction`](../../exwm_core/model/world_action.py#L126) | Shared context + joint Flow. No physical rollout in the fast action path. |
| [`WorldAction.__init__(self, cfg: WorldActionConfig &#124; None=None, *, projection: TokenProjection &#124; None=None)`](../../exwm_core/model/world_action.py#L134) | Construct the archived flow head and its calibration buffers. The main recipe uses Joint. |
| [`WorldAction.calibrate(self, name: Literal['arm', 'visual'], center: Tensor, scale: Tensor)`](../../exwm_core/model/world_action.py#L171) | Install per-coordinate train-fold scales, never estimate from a query batch. |
| [`WorldAction._context(self, root: StepRoot, language: InstructionTokens &#124; None) → _Context`](../../exwm_core/model/world_action.py#L187) | Project the causal H0 once. Neither clean nor noisy futures can write K/V. |
| [`WorldAction._context.hide(a, fill=0.0)`](../../exwm_core/model/world_action.py#L197) | Mask an inaccessible feature slice with a fixed fill value. |
| [`WorldAction._velocity(self, ctx: _Context, noisy: Streams, times: Tensor) → FlowPrediction`](../../exwm_core/model/world_action.py#L244) | One denoising evaluation. times [B,2] holds (s_arm, s_world), not seconds. |
| [`WorldAction.forward(self, root: StepRoot, language: InstructionTokens &#124; None, noisy: Streams, times: Tensor) → FlowPrediction`](../../exwm_core/model/world_action.py#L287) | Training call. No clean action, future, event or eligibility is an argument. |
| [`WorldAction.sample(self, root: StepRoot, language: InstructionTokens &#124; None=None, *, steps: int=3, joint: bool &#124; None=None, initial: Streams &#124; None=None, generator: torch.Generator &#124; None=None) → ActionChunk`](../../exwm_core/model/world_action.py#L300) | Euler on [0,1]. Call under no_grad for inference or retain AD for arm BPTT. |

## [exwm_core/model/world_action_loss.py](../../exwm_core/model/world_action_loss.py)

Historical training targets for the optional flow experiment.

| Symbol and definition | Contract |
|---|---|
| [`class FutureVisual`](../../exwm_core/model/world_action_loss.py#L24) | A frozen teacher's eight visual rows at ONE boundary in world time.<br>`keys: tuple[SampleKey, ...], values: Tensor` |
| [`class FlowTargets`](../../exwm_core/model/world_action_loss.py#L36) | Use a homogeneous bucket: BC, future or matched joint supervision.<br>`keys: tuple[SampleKey, ...], commands: Tensor &#124; None, expert: Tensor &#124; None, future: tuple[FutureVisual, ...]` |
| [`FlowTargets.check(self, root: StepRoot, cfg: WorldActionConfig) → None`](../../exwm_core/model/world_action_loss.py#L49) | Reject row/view/branch/clock mismatches before any cross-modal noising. |
| [`class LossSums`](../../exwm_core/model/world_action_loss.py#L115) | Differentiable sums and detached weights in [arm, jaw, future] order.<br>`numerator: Tensor, mass: Tensor` |
| [`LossSums.objective(self, *, global_mass: Tensor &#124; None=None, replicas: int=1, weights: tuple[float, float, float]=(1.0, 1.0, 1.0)) → Tensor`](../../exwm_core/model/world_action_loss.py#L121) | Normalize once across the full optimizer update, including microbatches. |
| [`class FlowExample`](../../exwm_core/model/world_action_loss.py#L153) | Only noisy and times are policy inputs. The remainder is detached supervision.<br>`noisy: Streams, times: Tensor, target: Streams, close: Tensor &#124; None, valid: Tensor &#124; None, weight: Tensor` |
| [`FlowExample.mass(self) → Tensor`](../../exwm_core/model/world_action_loss.py#L164) | Weighted root counts for both branches, available before forward. |
| [`FlowExample.loss(self, pred: FlowPrediction) → LossSums`](../../exwm_core/model/world_action_loss.py#L169) | Per-root masked MSE and binary cross entropy, reduced independently. |
| [`prepare_flow(net: WorldAction, root: StepRoot, y: FlowTargets, *, weight: Tensor &#124; None=None, generator: torch.Generator &#124; None=None) → FlowExample`](../../exwm_core/model/world_action_loss.py#L199) | Interpolate independent draws x_s=(1-s)*noise+s*data, v*=data-noise. |
| [`prepare_flow.noisy(clean, s)`](../../exwm_core/model/world_action_loss.py#L222) | Mix clean targets with sampled noise at time s and return mixture, flow and noise of equal shape. |
