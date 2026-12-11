"""Resource accounting, real alternative paths and reproducible PCG."""
import copy
import json

import numpy as np
import pytest

from shadow_duo.game.world import World
from shadow_duo.game.planning_levels import planning_level,planning_actions
from shadow_duo.envs import ShadowDuoParallelEnv
from shadow_duo.training.curriculum import Curriculum


def finish(w,preference=None):
    while not(w.success or w.dead) and w.episode_step<w.level["max_steps"]:
        a=planning_actions(w,preference)
        w.step(a["light"],a["shadow"])
    return w


@pytest.mark.parametrize("level",("D12","D13","D14"))
@pytest.mark.parametrize("length",(1,2,4,7))
def test_planning_witness_observations_and_energy(level,length):
    env=ShadowDuoParallelEnv(f"{level}@{length}",reward_mode="potential")
    obs,_=env.reset(seed=40)
    assert all(v.shape==(192,) for v in obs.values())
    while env.agents:
        obs,rewards,_,_,info=env.step(planning_actions(env.world))
        assert env.state_space.contains(env.state())
        assert all(env.observation_space(a).contains(v) for a,v in obs.items())
        assert 0<=env.world.light_energy<=100 and np.isfinite(rewards["light"])
        assert 0<=info["light"]["route_progress"]<=1
    assert env.world.success
    assert env.world.energy_used>0 and env.world.energy_recharged>0
    assert len(env.world.visited_nodes)==len(set(env.world.visited_nodes))
    assert env.world.potential()==0
    w=env.world
    assert w.light_energy==pytest.approx(w.level["energy"]["initial"]+w.energy_recharged+w.energy_from_gems-w.energy_used)
    env.close()


def test_empty_energy_removes_bridge_and_width_changes_cost():
    w=World("D12@1")
    r=w.level["receivers"][0]
    w.light_x=r["control_x"]
    w.light_energy=100
    w.update_energy(1/60)
    wide=100-w.light_energy
    r["x_max"]=r["x_min"]+100
    w.light_energy=100
    w.update_energy(1/60)
    narrow=100-w.light_energy
    assert 0<narrow<wide
    w.light_energy=.001
    w.update_energy(1/60)
    assert w.light_energy==0 and w._project()=={}


def test_charging_requires_beam_off_and_both_roles_at_dock():
    w=World("D12@1")
    initial=w.light_energy
    w.update_energy(1.)
    assert w.light_energy==initial
    w.theta=.1
    w.shadow_x+=150
    w.update_energy(1.)
    assert w.light_energy==initial
    w.shadow_x=w.level["shadow"]["spawn"][0]
    w.update_energy(1.)
    assert w.light_energy==initial+40
    w.update_energy(10.)
    assert w.light_energy==100


def test_energy_gem_is_single_use():
    w=World("D13@1")
    gem=next(g for g in w.level["gems"] if g["energy"]>0)
    w.shadow_x=gem["position"][0]
    w.shadow_y=gem["position"][1]-20
    w.light_energy=20
    w._events()
    assert w.light_energy==40
    w._events()
    assert w.light_energy==40 and w.energy_from_gems==20


def test_each_branch_finishes_without_completing_the_other():
    lv=planning_level("D13",0,1)
    short=finish(World("D13",level_override=lv),"short")
    detour=finish(World("D13",level_override=lv),"recharge")
    assert short.success and detour.success
    assert short.visited_nodes==["N1","N2"]
    assert detour.visited_nodes==["N3","N4","N5"]
    assert detour.episode_step>short.episode_step
    assert len(short.collected)<len(short.level["gems"])
    assert short.graph_progress==detour.graph_progress==1


def test_route_choice_is_physical_and_locks_only_after_departure():
    w=World("D13@1")
    a,b=w.target_choices
    w.light_x=w.level["route"][a]["control_x"]
    w.select_planning_target()
    assert w.route_index==a and w.branch_locked is None
    w.light_x=w.level["route"][b]["control_x"]
    w.select_planning_target()
    assert w.route_index==b and w.branch_locked is None
    w.shadow_x=w.level["route"][b]["source"][0]+120
    w.select_planning_target()
    assert w.branch_locked==b
    w.light_x=w.level["route"][a]["control_x"]
    w.select_planning_target()
    assert w.route_index==b


def test_full_recharge_route_can_recenter_on_every_charger():
    w=finish(World("D13"),"recharge")
    assert w.success and len(w.visited_nodes)==15
    assert w.energy_recharged>0 and w.energy_from_gems>0


def test_blocked_short_route_can_be_replanned():
    lv=planning_level("D13",0,1)
    lv["route"][1]["blocked"]=True
    lv["receivers"][0]["blocked"]=True
    w=World("D13",level_override=lv)
    assert finish(w,"short").success
    assert w.visited_nodes==["N3","N4","N5"]


def test_procedural_topology_dimensions_motion_and_witnesses_vary():
    signatures=set()
    widths=set()
    sections=set()
    shapes=set()
    moving=False
    for seed in (0,3,5,14,20,40,46):
        w=World("D14",seed=seed)
        assert w.level==World("D14",seed=seed).level
        sections.add(w.level["sections"])
        shapes.add(tuple(len(n["next"]) for n in w.level["route"]))
        widths.update(r[2] for r in w.level["solids"])
        moving |= bool(w.level["moving_platforms"])
        signatures.add(json.dumps(w.level["route"]))
        assert w.level["hazards"]
        for action in w.level["generation"]["witness"]:
            w.step(*action)
        assert w.success
        assert w.level["generation"]["seed"]==seed
    assert len(signatures)==7 and len(widths)>2 and len(shapes)>2 and len(sections)>1 and moving


def test_procedural_reset_uses_actual_episode_seed():
    env=ShadowDuoParallelEnv("D14")
    env.reset(seed=20000)
    first=copy.deepcopy(env.world.level)
    env.reset(seed=20001)
    assert env.world.level["generation"]["seed"]==20001
    assert env.world.level["route"]!=first["route"]
    env.close()


def test_procedural_rejection_records_requested_and_accepted_seeds(monkeypatch):
    import shadow_duo.game.planning_levels as levels
    generate=levels.planning_level
    def candidate(level,seed,length):
        result=generate(level,seed,length)
        if seed==123:
            result["max_steps"]=1
        return result
    monkeypatch.setattr(levels,"planning_level",candidate)
    lv=levels.witnessed_planning.__wrapped__("D14",123,1)
    assert lv["generation"]["seed"]==123
    assert lv["generation"]["candidate_seed"]==100126
    assert lv["generation"]["rejected_before_accept"]==1


def test_procedural_rejection_fails_explicitly_at_budget(monkeypatch):
    import shadow_duo.game.planning_levels as levels
    generate=levels.planning_level
    def candidate(level,seed,length):
        result=generate(level,seed,length)
        result["max_steps"]=1
        return result
    monkeypatch.setattr(levels,"planning_level",candidate)
    with pytest.raises(RuntimeError,match="within 30 attempts"):
        levels.witnessed_planning.__wrapped__("D14",123,1)


def test_planning_replay_and_render(tmp_path):
    from shadow_duo.evaluation.replay import save_replay,replay
    env=ShadowDuoParallelEnv("D14@1",render_mode="rgb_array")
    env.reset(seed=5)
    before=env.world.snapshot()
    assert env.render().shape==(540,960,3)
    assert env.world.snapshot()==before
    actions=[]
    while env.agents:
        a=planning_actions(env.world)
        actions.append(a)
        env.step(a)
    assert env.world.success
    path=tmp_path/"planning.json"
    save_replay(path,"D14@1",5,actions,json.dumps(env.world.snapshot()))
    assert replay(path)["level"]=="D14@1"
    env.close()


def test_planning_bc_curriculum_and_network():
    import torch
    from shadow_duo.training.behavior_clone import collect_witness
    from shadow_duo.agents.networks import PolicyBundle
    schedule=Curriculum(levels=("D12","D13","D14"),intro_levels=("D12","D13","D14"))
    data,episodes=collect_witness(schedule.current_levels(),1,0,"planning","potential",.999)
    assert episodes==3 and np.asarray(data["ol"]).shape[1]==192
    assert 5 in data["al"]  # Explicitly turn off the beam to recharge.
    model=PolicyBundle(observation_dim=192)
    assert model.light(torch.as_tensor(data["ol"][0])).shape==(9,)
    with pytest.raises(ValueError,match="planning"):
        ShadowDuoParallelEnv("D12",observation_mode="mechanics")


def test_planning_ppo_checkpoint_and_curriculum_selection(tmp_path,monkeypatch):
    import torch
    import shadow_duo.training.ppo as ppo
    monkeypatch.setattr(ppo,"validation_success",lambda *a,**kw:1.)
    curriculum=dict(levels=["D12","D13","D14"],intro_levels=["D12","D13","D14"])
    ppo.train(level="D12",observation_mode="planning",total_steps=32,num_envs=1,
              rollout_steps=8,epochs=1,minibatch_size=8,validation_interval=8,
              curriculum=curriculum,device="cpu",checkpoint_dir=tmp_path)
    rows=[json.loads(s) for s in (tmp_path/"train.jsonl").read_text().splitlines()]
    assert rows[-1]["validation_levels"]==["D12@7","D13@7","D14@7"]
    saved=torch.load(tmp_path/"best.pt",weights_only=False,map_location="cpu")
    assert saved["model"]["light.0.weight"].shape[1]==192
    assert saved["step"]==32 and saved["config"]["training_version"]==9
