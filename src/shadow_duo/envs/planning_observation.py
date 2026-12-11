"""Public energy and two outgoing route alternatives; no expert annotations."""
import numpy as np
from .diverse_observation import mechanics_vector


def planning_vector(w,agent):
    if not w.level.get("planning_version"):
        return np.concatenate((mechanics_vector(w,agent),np.zeros(64,dtype=np.float32)))
    config=w.level["energy"]
    sx,feet=w.shadow_x,w.shadow_y+w.height
    stations=sorted(w.level["chargers"],key=lambda s:abs(s["position"][0]-w.light_x)+abs(s["position"][0]-sx))[:2]
    node=w.level["route"][min(w.route_index,len(w.level["route"])-1)]
    active_width=sum(p[1]-p[0] for p in w.platforms.values())
    values=[w.light_energy/config["capacity"],float(abs(w.theta)<=.04),
            (config["idle_drain"]+config["width_drain"]*active_width)/40 if active_width else 0.,
            config["charge_rate"]/100,w.graph_progress,float(w.branch_locked is not None),
            len(w.target_choices)/2,float(w.success)]
    for station in stations:
        x,y=station["position"]
        values.extend([(x-w.light_x)/1024,(x-sx)/1024,(y-feet)/256,
                       float(abs(w.light_x-x)<=station["light_radius"] and w.grounded
                       and abs(sx-x)<=station["shadow_radius"] and abs(feet-y)<2),
                       station["light_radius"]/128,1.])
    values += [0.]*(20-len(values))
    for index in w.target_choices[:2]:
        n=w.level["route"][index]
        x,y=n["position"]
        values.extend([(x-sx)/1024,(y-feet)/256,(n["control_x"]-w.light_x)/1024,
            n["direction"],(n["gap"][0]-sx)/1024,(n["gap"][1]-sx)/1024,
            float(n.get("blocked",False)),float(n.get("dynamic_bridge",False)),
            float("moving_platform" in n),n.get("energy_gem",0.)/100,
            float(any(s["position"]==n["position"] for s in w.level["chargers"])),
            float(index==w.route_index),n["progress"],len(n["next"])/2,
            (n["source"][0]-sx)/1024,1.])
    values += [0.]*(52-len(values))
    # Known geometry and costs of the selected edge and its immediate successor.
    successors=node.get("next",[])
    for index in successors[:2]:
        n=w.level["route"][index]
        values.extend([(n["position"][0]-sx)/2048,(n["position"][1]-feet)/512,
                       float(n.get("blocked",False)),n.get("energy_gem",0.)/100,
                       float(any(s["position"]==n["position"] for s in w.level["chargers"])),1.])
    values += [0.]*(64-len(values))
    base=mechanics_vector(w,agent)
    base[8]=w.graph_progress
    base[19]=float(node.get("terminal",False))
    base[72:88]=0.
    # Follow graph successors, not array neighbours (which can be alternatives).
    cursor=w.route_index
    for j in range(4):
        if cursor>=len(w.level["route"]):
            break
        n=w.level["route"][cursor]
        base[72+4*j:76+4*j]=np.clip([(n["position"][0]-sx)/1024,
            (n["position"][1]-feet)/512,(n["light_target"]-w.light_x)/1024,1.],-1,1)
        if not n["next"]:
            break
        cursor=n["next"][0]
    return np.concatenate((base,np.clip(np.asarray(values,dtype=np.float32),-1,1)))
