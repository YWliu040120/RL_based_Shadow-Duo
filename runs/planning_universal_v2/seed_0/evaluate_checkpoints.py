import sys, json, time, hashlib
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src')]
from evaluate import load_policy
from shadow_duo.envs import ShadowDuoParallelEnv

torch.set_num_threads(1)
name = sys.argv[1]
folder = ROOT/'runs/planning_universal_v2/seed_0'
checkpoint = folder/f'{name}.pt'
model = load_policy(checkpoint)
results = []
started = time.time()
for level in ('D12', 'D13', 'D14'):
    records = []
    for start in range(0,100,20):
        envs = [ShadowDuoParallelEnv(level, observation_mode='planning',
                reward_mode='potential', reward_gamma=model.checkpoint_config['gamma'])
                for _ in range(start,min(start+20,100))]
        observations = []
        totals = [0.]*len(envs)
        uses = [0]*len(envs)
        for i,env in enumerate(envs):
            obs,_ = env.reset(seed=20000+start+i)
            observations.append(obs)
        while True:
            indices = [i for i,e in enumerate(envs) if e.agents]
            if not indices:
                break
            with torch.inference_mode():
                al = model.light(torch.tensor(np.stack([observations[i]['light'] for i in indices]))).argmax(-1).tolist()
                ash = model.shadow(torch.tensor(np.stack([observations[i]['shadow'] for i in indices]))).argmax(-1).tolist()
            for i,l,s in zip(indices,al,ash):
                observations[i],rewards,_,_,_ = envs[i].step({'light':l,'shadow':s})
                totals[i] += rewards['light']
                uses[i] += envs[i].world.support in envs[i].world.platforms
        for i,e in enumerate(envs):
            w=e.world
            chosen=[n['gem_id'] for n in w.level['route'] if n['id'] in w.visited_nodes]
            records.append(dict(seed=20000+start+i, success=bool(w.success),death=bool(w.dead),
                timeout=not(w.success or w.dead),steps=w.episode_step,team_return=totals[i],
                gem_rate=sum(g in w.collected for g in chosen)/max(1,len(chosen)),
                route_progress=w.route_progress(),energy_used=w.energy_used,
                energy_recharged=w.energy_recharged,energy_from_gems=w.energy_from_gems,
                shadow_use_rate=uses[i]/w.episode_step,
                rejected=w.level.get('generation',{}).get('rejected_before_accept',0),
                candidate_seed=w.level.get('generation',{}).get('candidate_seed'),
                light_energy=w.light_energy,route_index=w.route_index,
                light_x=w.light_x,shadow_x=w.shadow_x,shadow_y=w.shadow_y,
                death_reason=w.death_reason,visited_nodes=list(w.visited_nodes)))
            e.close()
        print(json.dumps(dict(checkpoint=name,level=level,completed=len(records),
              successes=sum(r['success'] for r in records),elapsed_seconds=round(time.time()-started))),flush=True)
    successful=[r['steps'] for r in records if r['success']]
    mean=lambda key:float(np.mean([r[key] for r in records]))
    rejected=sum(r['rejected'] for r in records)
    result=dict(level=level,split='test',episodes=100,policy=str(checkpoint.relative_to(ROOT)),
        seed=0,test_seeds=[20000,20099],observation_mode='planning',reward_mode='potential',
        ablation='none',success_rate=mean('success'),team_return=mean('team_return'),
        completion_steps_mean=float(np.mean(successful)) if successful else None,
        completion_steps_median=float(np.median(successful)) if successful else None,
        death_rate=mean('death'),timeout_rate=mean('timeout'),gem_collection_rate=mean('gem_rate'),
        shadow_use_rate=mean('shadow_use_rate'),route_completion_rate=mean('route_progress'),
        generation_rejection_rate=rejected/(rejected+100) if level=='D14' else None,
        energy_used_mean=mean('energy_used'),energy_recharged_mean=mean('energy_recharged'),
        energy_from_gems_mean=mean('energy_from_gems'),
        gem_metric='collected gems on completed chosen-route nodes; unvisited branches excluded',
        episode_records=records)
    results.append(result)
    (folder/f'evaluation_{name}_test.json').write_text(json.dumps(dict(
        checkpoint=str(checkpoint.relative_to(ROOT)),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        inference='deterministic argmax; batched CPU float32; no scripted action substitution',
        completed_levels=len(results),results=results),indent=2))
print(json.dumps(dict(checkpoint=name,done=True,elapsed_seconds=time.time()-started)),flush=True)
