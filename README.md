# Shadow Duo｜双人影子世界

两个 AI 角色合作闯关的 2D 游戏和多智能体强化学习环境。Light 控制光源与影子平台，Shadow 借助平台跨越悬崖、收集宝石。项目提供 L01–L07 固定关卡，以及按种子生成、附带通关动作见证的 L08。

## 游戏介绍

Shadow Duo 是一个合作型 2D 光影平台游戏。Light 可以左右移动并调整光源角度，利用遮挡物在接收区域生成动态影子平台；Shadow 可以左右移动和跳跃，站上影子平台后跨越悬崖。两名角色共享团队目标，需要收集必要宝石、完成机关，并同时到达各自出口。任一角色坠落或超过最大步数都会导致本局失败。

项目将游戏建模为 PettingZoo Parallel 多智能体环境，两个角色在每个决策步同时行动。环境支持无窗口训练、规则策略 witness、Behavior Cloning 预热、MAPPO 训练、评估、回放和 MP4 录像。


## 当前实现与实际效果

截至 2026-12-09，已完成以下两组长地图实验，并上传模型、训练日志和 MP4。测试均使用模型自主输出的确定性动作，未混入规则动作。

| 实验 | 训练预算 | 最佳模型独立测试结果 |
| --- | ---: | --- |
| L01 单关卡 MAPPO v5 | 300 万环境步 | 100 局全部通关；平均 986 步，约 65.7 秒；死亡率、超时率均为 0 |
| 八关课程 MAPPO v4 | 500 万环境步 | L01–L07 各一次确定性检查均通关；L08 在 20 张测试地图上 20/20 通关 |

以上使用训练种子 0 的模型，测试地图 seed 从 20000 开始。L01–L07 是固定地图，不同 reset seed 不改变其布局；重复运行确定性策略不是独立地图样本。L08 测试使用 seed 20000–20019。当前没有多训练种子统计，也没有验证任意地形或未见机制上的泛化。

课程模型的 `best.pt` 在 2,199,552 步、最终八关阶段保存。最终 `latest.pt` 的八关平均验证成功率降为 67.5%；单关卡最终模型也出现验证下降，因此展示和评估优先使用 `best.pt`。

### 课程 PPO 的实际贡献

使用同一次课程训练的 `bc.pt`（BC + DAgger 后、PPO 前）与 `best.pt`，在同样测试任务上比较：

| 完整关卡 | BC + DAgger 预热模型 | 课程 MAPPO 最佳模型 |
| --- | --- | --- |
| L01–L04 | 各一次检查均失败 | 各一次检查均通关 |
| L05 | 通关，984 步 | 通关，889 步 |
| L06–L07 | 各一次检查均失败 | 各一次检查均通关 |
| L08，相同 20 张测试地图 | 0/20 通关 | 20/20 通关，成功局平均 1057.2 步 |

在这次课程实验中，后续 MAPPO 明显提高了完整长路线的通关能力，L05 步数减少约 9.7%。预热记录中的 100% 验证成绩仅针对课程起点的一段 L01，不代表预热模型已经掌握完整八关。

单关卡 L01 v5 实验则不同：预热模型测试 10 局已全部通关、平均 987 步；PPO 最佳模型为 986 步，额外收益很小。两组实验不应混为同一结论。

### 模型与视频

- [L01 v5 模型、日志和回放](runs/long_L01_mappo_v5/seed_0)：[best.pt](runs/long_L01_mappo_v5/seed_0/best.pt)、[通关 MP4，约 65.8 秒](runs/long_L01_mappo_v5/seed_0/mappo_best_L01.mp4)。
- [八关课程 v4 模型、日志和回放](runs/long_universal_mappo_v4/seed_0)：[best.pt](runs/long_universal_mappo_v4/seed_0/best.pt)。

| 关卡 | 主要机制 | 课程模型录像 |
| --- | --- | --- |
| L01 | 基础平台配合 | [MP4，约 62 秒](runs/long_universal_mappo_v4/seed_0/universal_L01.mp4) |
| L02 | 长缺口影桥 | [MP4，约 64 秒](runs/long_universal_mappo_v4/seed_0/universal_L02.mp4) |
| L03 | 宝石和压力机关 | [MP4，约 59 秒](runs/long_universal_mappo_v4/seed_0/universal_L03.mp4) |
| L04 | 双影子平台 | [MP4，约 58 秒](runs/long_universal_mappo_v4/seed_0/universal_L04.mp4) |
| L05 | 双角色开关与门 | [MP4，约 59 秒](runs/long_universal_mappo_v4/seed_0/universal_L05.mp4) |
| L06 | 周期门 | [MP4，约 73 秒](runs/long_universal_mappo_v4/seed_0/universal_L06.mp4) |
| L07 | 移动遮挡物 | [MP4，约 58 秒](runs/long_universal_mappo_v4/seed_0/universal_L07.mp4) |
| L08 | 随机组合模块 | [MP4，约 59 秒](runs/long_universal_mappo_v4/seed_0/universal_L08.mp4) |

八段课程录像使用同一个最佳模型、地图 seed 20000，均成功通关；视频时长不是所有地图的平均成绩。动作 JSON 位于各视频同一目录。

当前新模型使用 48 维观测，课程 v4 权重为 40 维。评估、演示和录像脚本会自动兼容课程模型的输入维度；旧版权重不支持用当前训练器直接续训。

## 1. 安装

在仓库根目录运行。已有 `.venv` 时只需执行激活命令。

```bash
python -m venv .venv
source .venv/bin/activate
pip install 'torch==2.11.0+cu128' --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[play,train,dev]"
```

如使用 GPU，请安装与本机 CUDA 环境匹配的 PyTorch，并检查显卡是否被识别：

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 2. 在 GPU 上训练

当前推荐配置为 `configs/mappo_bc.yaml`：完整路线 BC → 三轮 DAgger → MAPPO。BC 覆盖 1、2、4、7 段路线，`bc_steps=20000` 是规则示范数下限，按完整 episode 向上取整；DAgger 样本另外累计，采样由模型自主执行，规则策略只标注动作。

BC 使用独立学习率、动作频率加权损失和每个网络独立的梯度裁剪，并按每轮验证成功率选择预热模型。完成后保存 `bc.pt`、`bc.json`；验证未达到 `bc_min_success=0.8` 时停止，不进入 PPO。长任务采用 `gamma=0.999`、`gae_lambda=0.99`。

以下为当前配置的从头训练命令，使用新目录避免覆盖已发布模型。当前训练流程与历史课程 v4 存在差异，不保证逐项复现历史成绩。

```bash
# 固定 L01
python scripts/train.py --algo mappo --config configs/mappo_bc.yaml \
  --level L01 --reward-mode potential --total-steps 3000000 \
  --num-envs 16 --seed 0 --device cuda \
  --output-dir runs/new_L01_mappo/seed_0

# 一个覆盖 L01–L08 的课程模型
python scripts/train.py --algo mappo --config configs/mappo_bc.yaml \
  --curriculum configs/curriculum.yaml --reward-mode potential \
  --total-steps 5000000 --num-envs 16 --seed 0 --device cuda \
  --output-dir runs/new_universal_mappo/seed_0
```

`--total-steps` 是两个角色共同交互的环境决策步数，续训时表示累计目标，而不是新增步数。续训需保持关卡、奖励、课程、种子、环境数量和训练版本一致。例如续训上面的新 L01 实验：

```bash
python scripts/train.py --algo mappo --config configs/mappo_bc.yaml \
  --level L01 --reward-mode potential --total-steps 4000000 \
  --num-envs 16 --seed 0 --device cuda \
  --output-dir runs/new_L01_mappo/seed_0 \
  --resume runs/new_L01_mappo/seed_0/latest.pt
```

单关卡按验证成功率保存 `best.pt`；课程只在最终八关阶段按平均成功率保存它，未晋级时可能只有 `latest.pt`。训练日志为 `train.jsonl`，可运行 `tensorboard --logdir runs` 查看曲线。预热门槛失败时先检查 `bc.json`，不要直接取消门槛继续长训练。

## 3. 评估与 AI 演示

以下命令使用已上传的检查点：

```bash
python scripts/evaluate.py --checkpoint runs/long_L01_mappo_v5/seed_0/best.pt \
  --level L01 --split test --episodes 100

python scripts/demo.py --level L01
python scripts/demo.py --level L01 --checkpoint runs/long_L01_mappo_v5/seed_0/best.pt

python scripts/record.py --level L04 --seed 20000 \
  --checkpoint runs/long_universal_mappo_v4/seed_0/best.pt \
  --output demo.mp4 --save-actions demo.json
python scripts/record.py --replay demo.json --output replay.mp4
```

不提供检查点时，演示和录像使用规则策略。规则策略的通关结果只证明关卡存在可行路线，不代表训练模型的成绩。演示窗口按 Esc 退出。

使用 `scripts/experiment.py` 可评估随机、规则及指定模型，并导出 JSON/CSV。例：

```bash
python scripts/experiment.py --levels L01 L02 L03 L04 L05 L06 L07 L08 \
  --episodes 100 --seeds 0 \
  --model mappo:0:runs/long_universal_mappo_v4/seed_0/best.pt \
  --output runs/experiment
```

```bash
# 复查课程模型在 L08 上的 20 张测试地图
python scripts/evaluate.py \
  --checkpoint runs/long_universal_mappo_v4/seed_0/best.pt \
  --level L08 --split test --episodes 20 --seed 0
```

## 4. 环境接口

```python
from shadow_duo.envs import ShadowDuoParallelEnv

env = ShadowDuoParallelEnv(level_id="L01", render_mode=None)
observations, infos = env.reset(seed=42)
while env.agents:
    actions = {agent: env.action_space(agent).sample() for agent in env.agents}
    observations, rewards, terminations, truncations, infos = env.step(actions)
env.close()
```

Light 有 9 个离散动作，Shadow 有 6 个；各自观测为 48 维结构化向量，两者共享团队奖励。`render_mode=None` 可无窗口运行。配置见 `configs/`，基础地形模块见 `levels/`。

## 长地图关卡（布局版本 2）

课程训练依次使用 L01 的 1、2、4 段路线，最后同时训练 L01–L08 的完整 7 段路线。每阶段按同样的地图长度验证，最终 `best.pt` 只按八关平均验证成功率保存。日志的 `validation_levels` 给出实际验证任务，`mean_route_progress` 是采样后各环境的位置进度均值（并非通关率）。修正前未执行 BC 的旧 checkpoint 不支持继续这套新流程，请使用新的输出目录。

L01–L08 现在使用 6720×540 的横向地图，由七个协作区域组成。画面保持 960×540，摄像机跟随 Shadow。每个区域都需要重新定位光源、调节角度、跨越缺口并完成当地目标。L03 加入连续宝石和压力机关，L04 使用双平台，L05 使用双角色开关门，L06 使用周期门，L07 使用移动遮挡物；L08 按种子组合这些模块，并运行规则策略验证可解性。

规则策略在固定关卡的真实仿真通关时间约 66–72 秒，超时上限为 160 秒。视频按 15 FPS 播放同样的仿真时间。观测槽位随 Shadow 所在区域切换，潜势奖励计算整条路线及剩余目标的进度。旧短地图模型需要重新训练，请使用新的输出目录。

当前固定关卡将各自基础模块重复七次；L08 随机组合模块，测试范围见前文。最近一次包含训练断点检查的全套测试为 29 项通过，可运行 `SHADOW_DUO_TEST_TRAINING=1 pytest -q`。详细接口见 [docs/environment_api.md](docs/environment_api.md)，代码采用 [MIT License](LICENSE)。
