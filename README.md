# Shadow Duo｜双人影子世界

Light 与 Shadow 两个 AI 合作完成二维平台任务的 MAPPO 项目。提供 **D01–D08 基础关卡**、**D09–D11 动态协作关卡**和第二阶段新增的 **D12–D14 光能、分岔与程序化关卡**，默认关卡为 D01。支持规则通关见证、BC、DAgger、课程学习、模型评估和 MP4 录像。

## 玩法与路线

Light 在顶部安全轨道移动和调角度；对准当前控制点后生成影桥。Shadow 在单向平台上行走、跳跃、收集宝石。两人完成当前公开检查点后解锁下一目标，并最终汇合到各自出口。地图支持横向与纵向滚动，小地图同时显示两个角色。

| 关卡 | 路线与玩法 |
| --- | --- |
| D01 起伏丘陵 | 不同高度的上下坡和连续建桥 |
| D02 天空阶梯 | 累计上升 560 单位 |
| D03 双层支路 | 上层支路后下落到下层，反向返回 |
| D04 孤岛接力 | 窄落脚岛，逐段激活影桥 |
| D05 折返机关 | 双角色确认解锁后续门，再沿下层折返 |
| D06 钟摆通道 | 高低地形、周期门与安全等待 |
| D07 交错回廊 | 上升路线、下层反向路线和光源反向接应 |
| D08 随机遗迹 | 随机模板、平台坐标与周期门组合，附通关 witness |
| D09 移动影桥 | 100 单位宽的影桥随 Light 连续平移；Shadow 必须跟随有效支撑区域，光影不会水平搬运角色 |
| D10 双向救援 | Light 先搭桥，Shadow 登岛触发开关解除 Light 轨道封锁，再共同前往下一段 |
| D11 穿梭孤岛 | 物理移动平台与普通影桥交替；Shadow 需要等待、登乘、随平台移动并在对岸下车 |
| D12 光能危机 | 有限光能、桥宽相关消耗；需倾斜光源关闭照明，在充能站配合补能；部分宝石可恢复光能 |
| D13 分岔遗迹 | 两条真实可选路线：较短上路，或含折返、补能点和能量宝石的下路；择一即可前进 |
| D14 程序化岔路 | 按 seed 组合单路和分岔、平台尺寸与高度、静态/动态影桥、移动平台及封闭支路；附拒绝采样通关见证 |

检查点有任务顺序，D03 并非自由选择任意支路的迷宫。固定关卡规则策略通关约 62–72 秒，超时上限为 2400 个决策步（160 秒）。规则演示见 [D03 MP4](demo_diverse_D03.mp4)，不代表学习模型成绩。关卡生成代码见 [diverse_levels.py](src/shadow_duo/game/diverse_levels.py)。

第一阶段机制见 [mechanics_levels.py](src/shadow_duo/game/mechanics_levels.py)。D09、D10、D11 的规则通关分别约 57、64、70 秒，超时上限为 3600 步（240 秒）。D11 平台以 6 秒周期往返，位置、速度和相位向策略公开；D10 的开关实际控制 Light 的轨道通行，不是检查点完成后自动解锁。

第二阶段机制见 [planning_levels.py](src/shadow_duo/game/planning_levels.py)。D12、D13、D14（seed 0）的规则通关分别约 58、72、67 秒，超时上限 6000 步（400 秒），不代表学习模型成绩。D13/D14 使用有向路线图，Light 对准不同控制点选择下一支路，Shadow 离开出发岛后固定本段选择；到汇合点后再次自由选择。未走支路的节点和宝石不影响通关。D14 按 seed 改变图结构、几何和运动参数，候选最多重试 30 次，仅接受规则实际通关的地图，并记录请求 seed、实际候选 seed、拒绝次数和动作 witness。

## 已完成实验与模型

以下为训练 seed 0 的单次实验，测试使用 seed 20000–20099、确定性模型动作。D01–D07、D09–D11 是固定地图，重复 reset 不产生新布局，D11 平台的初始相位也不随 seed 变化；D08 使用 100 张生成地图。固定关卡的 100 次重复检查不代表 100 张未知地图。没有多训练种子统计。

| 实验 | 预算与选用权重 | 独立测试结果 |
| --- | --- | --- |
| 单关 D01 | 300 万步，`latest.pt` | 100/100 通关，927 步，约 61.8 秒 |
| 八关课程 | 800 万步，`best.pt`（6,291,456 步） | D01–D07 均为 100/100；D08 为 60/100；八关平均 95% |
| 第一阶段三关课程 | 800 万步，`latest.pt` | D09、D10、D11 各 100/100，通关分别 798、894、1023 步 |

D08 失败的 40 局均为超时，没有死亡，说明随机地图上的协作泛化仍有不足。课程模型验证成功率 98.75% 与独立测试平均 95% 是不同种子上的不同统计。

- [D01 权重、训练日志和回放](runs/diverse_D01_fresh/seed_0)：[测试报告](runs/diverse_D01_fresh/seed_0/evaluation_test.json)、[PPO 最终模型视频](runs/diverse_D01_fresh/seed_0/mappo_latest_D01.mp4)。
- [课程权重、训练日志和回放](runs/diverse_universal_fresh/seed_0)：[测试报告](runs/diverse_universal_fresh/seed_0/evaluation_test.json)、[BC/PPO 对比原始结果](runs/diverse_universal_fresh/seed_0/ppo_contribution_test.json)。

D01 的 `best.pt` 是步数 0 的 BC 基线：成功率同为 100% 时，当前选择逻辑不按速度覆盖模型。因此展示实际经过 PPO 的单关模型时使用 `latest.pt`。课程 `best.pt` 则是最终八关阶段经过 PPO 训练的模型。

### 第一阶段 D09–D11 的效果

三关课程已完成 800 万步，并到达完整路线阶段。`best.pt` 保存于 393,216 步；best 与 latest 三关均为 100% 通关、零死亡、零超时，latest 在三关上都更快，因此下面展示最终模型。

| 关卡 | BC 通关率 | latest 通关率 | BC → latest 通关步数 | latest MP4 |
| --- | ---: | ---: | --- | --- |
| D09 动态影桥 | 100% | 100% | 851 → 798 | [53.3 秒](runs/mechanics_universal/seed_0/universal_latest_D09.mp4) |
| D10 双向机关 | 100% | 100% | 962 → 894 | [59.7 秒](runs/mechanics_universal/seed_0/universal_latest_D10.mp4) |
| D11 移动平台 | 0% | 100% | BC 超时 → 1023 | [68.3 秒](runs/mechanics_universal/seed_0/universal_latest_D11.mp4) |

PPO 将三关平均通关率从 66.7% 提高到 100%。BC 在 D11 的 100 次检查均超时；首个测试 seed 的轨迹显示 Shadow 已到达第五个目标岛，但 Light 未到共同确认位置，后续任务未解锁。best 的 D10 为 997 步，较 BC 更慢；latest 为 894 步，说明只按成功率保存 best 会保留较早且较慢的模型。

完整结果见 [测试报告](runs/mechanics_universal/seed_0/evaluation_test.json)、[BC/PPO 对比](runs/mechanics_universal/seed_0/ppo_contribution_test.json) 和 [视频清单](runs/mechanics_universal/seed_0/videos.json)。best 与 latest 各三段视频及动作回放均已保存，使用首个测试 seed 20000，没有搜索成功样例。视频为模型独立控制，未混入规则动作。

### 第二阶段 D12–D14 的效果

1200 万步训练已完成，独立测试使用 seed 20000–20099、每关 100 局。验证集选出的 `best.pt` 为 8,945,664 步，另报告最终 `latest.pt`。

| 关卡 | BC 通关率 / 成功步数 | best 通关率 / 成功步数 | latest 通关率 / 成功步数 |
| --- | --- | --- | --- |
| D12 | 100% / 864.0 | 100% / 826.0 | 100% / 792.0 |
| D13 | 0% / 无成功局 | 100% / 1054.0 | 100% / 1034.0 |
| D14 | 2% / 730.0 | 53% / 1583.6 | 49% / 1347.1 |
| 三关平均通关率 | 34.00% | 84.33% | 83.00% |

PPO 解决了本次 BC 在 D13 上耗尽光能后超时的问题，并提高 D14 通关率；D12 的 latest 比 BC 少用约 8.3% 步数、16.9% 光能。D14 的 best 仍有 24% 死亡、23% 超时，随机地图泛化尚不充分。D12/D13 是固定布局；D14 才是 100 张生成地图，且仅有一个训练 seed。

best 模型视频：[D12](runs/planning_universal_v2/seed_0/universal_best_D12.mp4)、[D13](runs/planning_universal_v2/seed_0/universal_best_D13.mp4)、[D14 成功示例 seed 20001](runs/planning_universal_v2/seed_0/universal_best_D14_success.mp4)、[D14 首个测试 seed 20000 失败](runs/planning_universal_v2/seed_0/universal_best_D14.mp4)。D14 成功示例是首个成功测试 seed，不能替代 53% 的测试通关率。

完整 [测试报告](runs/planning_universal_v2/seed_0/evaluation_test.json)、[BC/PPO 对比](runs/planning_universal_v2/seed_0/ppo_contribution_test.json)、[best/latest 视频与回放清单](runs/planning_universal_v2/seed_0/videos.json)。全部视频为模型独立控制，动作回放、960×540 分辨率和帧数均已核对。

### PPO 是否发挥了作用？

在同样的测试任务上，对比课程训练的 `bc.pt`（BC + DAgger 后）与 `best.pt`：

| 关卡 | BC 通关率 | PPO 后通关率 | 固定地图平均通关步数 |
| --- | ---: | ---: | --- |
| D01 | 100% | 100% | 963 → 956 |
| D02 | 0% | 100% | 无法通关 → 940 |
| D03 | 100% | 100% | 968 → 959 |
| D04 | 100% | 100% | 1079 → 1091（略慢） |
| D05 | 100% | 100% | 2090 → 969 |
| D06 | 100% | 100% | 932 → 927 |
| D07 | 100% | 100% | 966 → 958 |
| D08 | 16% | 60% | 相同 100 张随机测试地图 |

课程模型八关平均通关率从 **77% 提升到 95%**；D08 提升 44 个百分点，D05 固定地图通关步数减少约 53.6%。这说明本次课程实验中 PPO 对成功率和部分任务效率有明显贡献，但并非每关都更快。

单独 D01 实验中，BC 已经 100% 通关，PPO 主要将步数从 962 减至 927，约提升 3.6% 的效率，不能将其通关能力全部归因于 PPO。

### 课程模型视频

| 关卡 | 视频 |
| --- | --- |
| D01 | [MP4](runs/diverse_universal_fresh/seed_0/universal_D01.mp4) |
| D02 | [MP4](runs/diverse_universal_fresh/seed_0/universal_D02.mp4) |
| D03 | [MP4](runs/diverse_universal_fresh/seed_0/universal_D03.mp4) |
| D04 | [MP4](runs/diverse_universal_fresh/seed_0/universal_D04.mp4) |
| D05 | [MP4](runs/diverse_universal_fresh/seed_0/universal_D05.mp4) |
| D06 | [MP4](runs/diverse_universal_fresh/seed_0/universal_D06.mp4) |
| D07 | [MP4](runs/diverse_universal_fresh/seed_0/universal_D07.mp4) |
| D08 成功示例 | [seed 20003，MP4](runs/diverse_universal_fresh/seed_0/universal_D08_success_seed20003.mp4) |
| D08 超时示例 | [seed 20000，MP4](runs/diverse_universal_fresh/seed_0/universal_D08_timeout_seed20000.mp4) |

D01–D07 录像 seed 为 20000。D08 成功视频是尝试 seed 20000–20003 后选出的展示样例，不能替代上面的 60% 测试成功率。对应动作 JSON 和 `videos.json` 在视频同目录。

## 安装

Python 3.10 及以上，在仓库根目录运行：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[play,train,dev]"
python -c "import torch; print(torch.cuda.is_available())"
```

使用 GPU 时需要安装与本机 CUDA 环境匹配的 PyTorch。

## 从头训练

### 第二阶段：光能、真实分岔、程序化关卡

新关卡使用 `planning` 全局观测，192 维，新增能量、充能点、两条候选路线及后继节点信息。动作空间仍为 Light 9、Shadow 6；Light 将角度倾斜到约 2.3° 之外即关闭影桥，只有关闭照明且两人在充能站附近、Shadow 站稳时才充能。维持影桥按物理时间和实际桥宽消耗光能；能量耗尽立即失去影桥支撑，能量宝石只补充一次。没有增加专家替代动作或自动补满功能。

```bash
# D12 单关，从头训练光能管理
python scripts/train.py --algo mappo --level D12 \
  --config configs/planning_mappo.yaml --observation-mode planning \
  --reward-mode potential --total-steps 4000000 \
  --num-envs 16 --seed 0 --device cuda \
  --output-dir runs/planning_D12/seed_0

# 第二阶段通用模型：光能 + 真实分岔 + 程序化地图
python scripts/train.py --algo mappo --level D12 \
  --config configs/planning_mappo.yaml \
  --curriculum configs/planning_curriculum.yaml \
  --observation-mode planning --reward-mode potential \
  --total-steps 12000000 --num-envs 16 --seed 0 --device cuda \
  --output-dir runs/planning_universal_v2/seed_0
```

默认执行 BC、三轮 DAgger、critic 预热和 MAPPO，课程为 1/2/4 段至完整地图。图关卡的一段表示一个单路或分岔模块，可包含多次跨越；`@7` 始终表示完整地图。最后按 **D12、D13、D14 完整任务平均验证成功率**选 `best.pt`，晋级仍要求每个当前关卡达到阈值。新课程仅覆盖三种第二阶段任务，不代表一个权重已覆盖全部十四关。192 维网络需从头训练，不直接加载原 96/128 维权重；旧实验与关卡保持兼容。

BC 每轮先验证当前课程各关，只有**每关成功率均达到 80%**的候选才参与完整地图平均成绩比较；若所有候选都不合格，则保存入口最低成绩最高的候选用于诊断，并停止启动 PPO。`bc_validation` 日志与 `bc.json` 的 `round_validations` 记录逐轮、逐关成绩，`selected_round=0` 为初始 witness 拟合，1–3 为 DAgger 轮次。保存模型的 `policy_loss`、`value_loss` 和 `action_accuracy` 会在恢复所选权重后、对全部累计数据重新计算；`last_fit_*` 与 `fit_tail_*` 仅表示训练尾部损失。入口验证失败后重新运行 BC，使用新目录保留原诊断结果，不用失败的 `bc.pt` 做 `--resume`。

```bash
# D14 测试 seed 20000–20099，每局生成不同地图
python scripts/evaluate.py --level D14 \
  --checkpoint runs/planning_universal_v2/seed_0/best.pt \
  --episodes 100 --split test --seed 0

python scripts/record.py --level D13 --seed 20000 \
  --checkpoint runs/planning_universal_v2/seed_0/best.pt \
  --output demo_planning_D13.mp4 --save-actions demo_planning_D13.json
```

D12/D13 完整布局固定；D14 测试才检验新生成地图上的表现。第二阶段已完成 1200 万步训练与独立测试，结果见上文“第二阶段 D12–D14 的效果”。重跑请使用新的输出目录。

### 第一阶段：动态影桥、双向机关、移动平台

新关卡使用 `mechanics` 全局观测：保留原 96 维并增加 32 维运动平台、影桥边界、轨道门和解锁开关状态。动作空间和 MAPPO 算法不变。旧的 96 维权重仍可运行 D01–D08；新增机制模型请从头训练，不能直接加载旧权重。

```bash
# D09 单关：先验证动态影桥协作
python scripts/train.py --algo mappo --level D09 \
  --config configs/mechanics_mappo.yaml --observation-mode mechanics \
  --reward-mode potential --total-steps 3000000 \
  --num-envs 16 --seed 0 --device cuda \
  --output-dir runs/mechanics_D09/seed_0

# 第一阶段通用模型：D09、D10、D11 一起做课程学习
python scripts/train.py --algo mappo --level D09 \
  --config configs/mechanics_mappo.yaml \
  --curriculum configs/mechanics_curriculum.yaml \
  --observation-mode mechanics --reward-mode potential \
  --total-steps 8000000 --num-envs 16 --seed 0 --device cuda \
  --output-dir runs/mechanics_universal/seed_0
```

课程依次训练三关的 1、2、4 段和完整路线；最终按 **D09–D11 三关平均验证成功率**选择 `best.pt`。这套配置的目标是三个新关卡，不代表模型已经覆盖全部十一关；已有八关实验成绩仅对应原来的 96 维模型。该目录已有已评估的 800 万步实验；重跑时请使用新的输出目录。单独训练 D10 或 D11 时，将单关命令中的关卡与输出目录改为对应名称即可。

```bash
python scripts/evaluate.py --level D11 \
  --checkpoint runs/mechanics_universal/seed_0/best.pt --episodes 100
python scripts/record.py --level D11 \
  --checkpoint runs/mechanics_universal/seed_0/best.pt \
  --output demo_mechanics_D11.mp4 --save-actions demo_mechanics_D11.json
```

### 原 D01–D08 基线

默认训练入口加载 [diverse_mappo.yaml](configs/diverse_mappo.yaml)，执行完整路线 BC、三轮 DAgger、critic 预热和 MAPPO。预热不达标时停止，避免直接进行无效长训练。

```bash
# D01 单关卡：新目录，不覆盖已发布实验
python scripts/train.py --level D01 --config configs/diverse_mappo.yaml \
  --reward-mode potential --total-steps 3000000 \
  --num-envs 16 --seed 0 --device cuda \
  --output-dir runs/diverse_D01_new/seed_0

# 一个覆盖八关的模型
python scripts/train.py --level D01 --config configs/diverse_mappo.yaml \
  --curriculum configs/diverse_curriculum.yaml --reward-mode potential \
  --total-steps 8000000 --num-envs 16 --seed 0 --device cuda \
  --output-dir runs/diverse_universal_new/seed_0
```

课程从一段 D01 开始，再训练八关的两段、四段任务，最后训练全部完整路线。短任务按 seed 从整条路线不同位置截取，包含折返片段；每个当前任务都达到阈值后才晋级。

Actor 和 critic 使用独立学习率及梯度裁剪；前 16384 环境步只校准 critic，之后使用精确 KL 限制 actor 变化。每次更新会检查少量固定验证任务，成功率下降时回退 actor 参数和优化器状态，保留 critic 学习。这只能保护已测任务，不能保证全部随机地图的表现。

`bc.pt` 是预热权重，`latest.pt` 是最后训练状态，`best.pt` 先以预热模型为基线，再按对应验证目标选择。课程的比较目标是完整八关平均验证成功率。日志记录各关验证成绩、有效 actor 更新数、KL 拒绝次数及验证回退次数。

`--resume` 用于完整续训，`--total-steps` 表示累计目标步数；保持配置、环境数量和种子一致。`--warm-start` 只加载权重并重置优化器、步数，两者不能同时使用。可用 `tensorboard --logdir runs` 查看训练曲线。

## 评估、演示与录像

```bash
# 默认关卡为 D01；单关实验使用实际经过 PPO 的 latest.pt
python scripts/evaluate.py --checkpoint runs/diverse_D01_fresh/seed_0/latest.pt \
  --episodes 100 --split test --seed 0

# 复查同样的随机测试地图
python scripts/evaluate.py --level D08 \
  --checkpoint runs/diverse_universal_fresh/seed_0/best.pt \
  --episodes 100 --split test --seed 0

python scripts/demo.py --level D03 \
  --checkpoint runs/diverse_universal_fresh/seed_0/best.pt

python scripts/record.py --level D03 --seed 20000 \
  --checkpoint runs/diverse_universal_fresh/seed_0/best.pt \
  --output demo.mp4 --save-actions demo.json

python scripts/record.py --replay demo.json --output replay.mp4
```

不提供 checkpoint 时，演示和录像使用规则策略。窗口按 Esc 退出。批量实验与 JSON/CSV 导出见 `scripts/experiment.py`；`scripts/plot_baselines.py --summary 文件路径` 可绘制实验汇总图。

## 环境接口

```python
from shadow_duo.envs import ShadowDuoParallelEnv

env = ShadowDuoParallelEnv()
observations, infos = env.reset(seed=42)
while env.agents:
    actions = {a: env.action_space(a).sample() for a in env.agents}
    observations, rewards, terminations, truncations, infos = env.step(actions)
env.close()
```

Light 为 `Discrete(9)`，Shadow 为 `Discrete(6)`，共享团队奖励。每个决策步含四个 60 Hz 物理步。`global` / `mechanics` / `planning` 分别使用 96 / 128 / 192 维压缩全局状态，都不包含地图全部对象。直接创建环境而不指定观测模式时，会按关卡自动选择；训练 D09–D11 显式传入 `--observation-mode mechanics`，训练 D12–D14 传入 `--observation-mode planning`。

接口见 [docs/environment_api.md](docs/environment_api.md)，实验范围见 [docs/experiments.md](docs/experiments.md)。测试命令：

```bash
SHADOW_DUO_TEST_TRAINING=1 pytest -q
```

代码采用 [MIT License](LICENSE)。
