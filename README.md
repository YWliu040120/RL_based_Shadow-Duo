# Shadow Duo｜双人影子世界

Light 与 Shadow 两个 AI 合作完成二维平台任务的 MAPPO 项目。当前只提供 **D01–D08 diverse 关卡**，默认关卡为 D01，观测统一为 96 维。支持规则通关见证、BC、DAgger、课程学习、模型评估和 MP4 录像。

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

检查点有任务顺序，D03 并非自由选择任意支路的迷宫。固定关卡规则策略通关约 62–72 秒，超时上限为 2400 个决策步（160 秒）。规则演示见 [D03 MP4](demo_diverse_D03.mp4)，不代表学习模型成绩。关卡生成代码见 [diverse_levels.py](src/shadow_duo/game/diverse_levels.py)。

## 已完成实验与模型

以下为训练 seed 0 的单次实验，独立测试使用 seed 20000–20099、确定性模型动作。D01–D07 是固定地图，重复 reset 不产生新布局；D08 使用 100 张生成地图。没有多训练种子统计，也没有任意未知地形泛化保证。

| 实验 | 预算与选用权重 | 独立测试结果 |
| --- | --- | --- |
| 单关 D01 | 300 万步，`latest.pt` | 100/100 通关，927 步，约 61.8 秒 |
| 八关课程 | 800 万步，`best.pt`（6,291,456 步） | D01–D07 均为 100/100；D08 为 60/100；八关平均 95% |

D08 失败的 40 局均为超时，没有死亡，说明随机地图上的协作泛化仍有不足。课程模型验证成功率 98.75% 与独立测试平均 95% 是不同种子上的不同统计。

- [D01 权重、训练日志和回放](runs/diverse_D01_fresh/seed_0)：[测试报告](runs/diverse_D01_fresh/seed_0/evaluation_test.json)、[PPO 最终模型视频](runs/diverse_D01_fresh/seed_0/mappo_latest_D01.mp4)。
- [课程权重、训练日志和回放](runs/diverse_universal_fresh/seed_0)：[测试报告](runs/diverse_universal_fresh/seed_0/evaluation_test.json)、[BC/PPO 对比原始结果](runs/diverse_universal_fresh/seed_0/ppo_contribution_test.json)。

D01 的 `best.pt` 是步数 0 的 BC 基线：成功率同为 100% 时，当前选择逻辑不按速度覆盖模型。因此展示实际经过 PPO 的单关模型时使用 `latest.pt`。课程 `best.pt` 则是最终八关阶段经过 PPO 训练的模型。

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

Light 为 `Discrete(9)`，Shadow 为 `Discrete(6)`，共享团队奖励。每个决策步含四个 60 Hz 物理步。当前只支持 `global` 结构化观测；actor 和 critic 均使用 96 维压缩状态，不包含地图全部对象。

接口见 [docs/environment_api.md](docs/environment_api.md)，实验范围见 [docs/experiments.md](docs/experiments.md)。测试命令：

```bash
SHADOW_DUO_TEST_TRAINING=1 pytest -q
```

代码采用 [MIT License](LICENSE)。
