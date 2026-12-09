# 环境接口

布局版本 2 使用 6720×540 长地图和 960×540 跟随视窗，包含七个连续区域，超时上限为 2400 个决策步（160 秒）。48 维向量中的平台、宝石、机关、地形槽位随 Shadow 当前区域切换；`state()` 同样是压缩结构化状态，并非包含整张地图所有对象。旧短地图模型的观测语义已失效，需要从头训练。

长地图的 potential 为整条路线剩余 Shadow 距离、Light 出口距离和未完成必要目标比例的负加权和；原来的单缺口阶段潜势只用于旧模块物理回归测试。

`ShadowDuoParallelEnv(level_id="L01", render_mode=None, observation_mode="global", reward_mode="dense")` 实现 PettingZoo Parallel API。`reset(seed)` 返回两个角色的观测和信息；`step` 必须同时提供 `light` 与 `shadow` 动作。结束时两个角色同时终止或截断，`agents` 清空。

每个决策步含四个 60 Hz 物理步。Light 动作 `move = id // 3 - 1`、`turn = id % 3 - 1`；Shadow 动作 `move = id // 2 - 1`、`jump = bool(id % 2)`。`state()` 是完整 48 维向量。`observation_mode="local"` 对超出 260 单位的队友、平台和目标字段进行遮蔽；这一模式仍需做信息泄露审计后再用于正式论文实验。

奖励模式 `dense`：通关 +20，死亡 -5，必要宝石 +2，必要开关 +1，每步 -0.005，无效空中跳跃 -0.01。`sparse` 移除宝石和开关奖励。`potential` 在稀疏奖励上加入潜势 shaping `0.99 * Φ(next) - Φ(current)`：Φ 是分阶段 cost-to-go（接近悬崖 → 平台覆盖缺口 → 有支撑跨越 → 完成宝石与开关 → 抵达出口），取值 [-3.4, 0]；通关步潜势归零，死亡步不加 shaping，使 -5 死亡惩罚不被剩余成本抵扣。`info` 含 `success`、`death_reason`、`team_reward`、`gems_collected`、`switches_completed`、`episode_step`、`level_id`、`seed`。
