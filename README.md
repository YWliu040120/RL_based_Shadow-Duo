# Shadow Duo｜双人影子世界

两个 AI 角色合作闯关的 2D 游戏和多智能体强化学习环境。Light 控制光源与影子平台，Shadow 借助平台跨越悬崖、收集宝石。项目提供 L01–L07 固定关卡，以及按种子生成、附带通关动作见证的 L08。

## 游戏介绍

Shadow Duo 是一个合作型 2D 光影平台游戏。Light 可以左右移动并调整光源角度，利用遮挡物在接收区域生成动态影子平台；Shadow 可以左右移动和跳跃，站上影子平台后跨越悬崖。两名角色共享团队目标，需要收集必要宝石、完成机关，并同时到达各自出口。任一角色坠落或超过最大步数都会导致本局失败。

项目将游戏建模为 PettingZoo Parallel 多智能体环境，两个角色在每个决策步同时行动。环境支持无窗口训练、规则策略 witness、Behavior Cloning 预热、MAPPO 训练、评估、回放和 MP4 录像。

## 1. 安装

在仓库根目录运行。已有 `.venv` 时只需执行激活命令。

```bash
python -m venv .venv
source .venv/bin/activate
pip install 'torch==2.11.0+cu128' --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[play,train,dev]"
```

本机的 `.venv` 已安装 GPU 版 PyTorch。可用以下命令查看显卡是否被识别：

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 2. 在 GPU 上训练

先用固定 L01 训练 MAPPO。`--total-steps` 指两个角色共同执行动作的环境步数。

```bash
python scripts/train.py --algo mappo --config configs/mappo.yaml \
  --level L01 --total-steps 1000000 --num-envs 16 --seed 0 \
  --device cuda --output-dir runs/mappo_l01/seed_0
```

使用课程学习时，训练从 L01 开始，达到验证阈值后逐步加入后续关卡。下面的命令同时启用潜势奖励；它和上面的固定关卡实验分别保存。

```bash
python scripts/train.py --algo mappo --config configs/mappo.yaml \
  --curriculum configs/curriculum.yaml --reward-mode potential \
  --total-steps 1000000 --num-envs 16 --seed 0 --device cuda \
  --output-dir runs/mappo_curriculum/seed_0
```

如果从零训练时出现长期超时，可以先用规则策略的通关 witness 做行为克隆，再进行 MAPPO 微调。建议使用单独的输出目录：

```bash
python scripts/train.py --algo mappo --config configs/mappo_bc.yaml \
  --level L01 --total-steps 1000000 --num-envs 16 --seed 0 \
  --device cuda --output-dir runs/mappo_bc_l01/seed_0
```

该配置先进行完整路线行为克隆，再进行三轮 DAgger 状态纠偏，最后进入 PPO；`bc_steps` 和 `bc_epochs` 只在非续训启动时生效。BC 覆盖每个训练关卡的 1、2、4、7 段路线，`bc_steps=20000` 是规则示范样本数下限，按完整 episode 向上取整；DAgger 样本另外累计。纠偏采样使用模型确定性动作，执行时不混入规则动作，标注来自规则策略。预热完成后保存 `bc.json` 和 `bc.pt`。

BC 使用独立学习率 `bc_learning_rate=0.001`、按动作频率加权的监督损失和每个网络独立的梯度裁剪。`bc.json` 记录每个动作的准确率。预热的独立验证成功率必须达到 `bc_min_success=0.8`，否则保存诊断模型后停止，PPO 不会启动。Actor 的横坐标按当前 960 单位区域归一化，critic 保留全局坐标；此次观测语义更新需要使用新输出目录从头训练。

长路线配置使用 `gamma=0.999`、`gae_lambda=0.99`，延长奖励作用范围。请为此次配置使用 v5 输出目录；旧 v4 checkpoint 不支持续训。预热门槛停止表示诊断模型已保存、学习效果未达标，需要先检查 `bc.json`，不应直接取消门槛运行完整预算。

从已有检查点续训时，保持算法、关卡、奖励、课程配置、种子和环境数量一致。`--total-steps` 是**累计目标步数**，不是额外增加的步数。例如续训上面的固定 L01 实验：

```bash
python scripts/train.py --algo mappo --config configs/mappo.yaml \
  --level L01 --total-steps 1000000 --num-envs 16 --seed 0 \
  --device cuda --output-dir runs/mappo_l01/seed_0 \
  --resume runs/mappo_l01/seed_0/latest.pt
```

可用 `--reward-mode dense|sparse|potential` 和 `--observation-mode global|local` 切换实验设置。不同设置请使用不同 `--output-dir`，避免覆盖模型。多种子实验分别使用 `--seed 0` 至 `--seed 4`。

MAPPO 输出 `latest.pt`、按验证通关率选择的 `best.pt`、`train.jsonl` 和 TensorBoard 日志。可以用 `tensorboard --logdir runs` 查看日志。**训练命令和模型保存功能已实现，模型是否学会通关必须通过实际训练和评估确认。**

## 3. 评估与 AI 演示

以下模型命令需要先有对应的检查点：

```bash
python scripts/evaluate.py --checkpoint runs/mappo_l01/seed_0/best.pt \
  --level L01 --split test --episodes 100

python scripts/demo.py --level L01
python scripts/demo.py --level L01 --checkpoint runs/mappo_l01/seed_0/best.pt

python scripts/record.py --level L04 --output demo.mp4 --save-actions demo.json
python scripts/record.py --replay demo.json --output replay.mp4
```

不提供检查点时，演示和录像使用规则策略。规则策略的通关结果只证明关卡存在可行路线，不代表训练模型的成绩。演示窗口按 Esc 退出。

使用 `scripts/experiment.py` 可评估随机、规则及指定模型，并导出 JSON/CSV。例：

```bash
python scripts/experiment.py --levels L01 L02 L03 L04 L05 L06 L07 L08 \
  --episodes 100 --seeds 0 1 2 3 4 \
  --model mappo:0:runs/mappo_l01/seed_0/best.pt \
  --output runs/experiment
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

```bash
python scripts/train.py --algo mappo --config configs/mappo_bc.yaml \
  --curriculum configs/curriculum.yaml --reward-mode potential \
  --total-steps 5000000 --num-envs 16 --seed 0 --device cuda \
  --output-dir runs/long_route_mappo/seed_0
```
