"""Public objective and nearby geometry features for two-dimensional missions."""
import numpy as np


def diverse_vector(w, agent):
    lv = w.level
    route = lv["route"]
    node = route[min(w.route_index, len(route) - 1)]
    width, height = lv["world_size"]
    sx, feet = w.shadow_x, w.shadow_y + w.height
    x, y = node["position"]
    left, right = node["gap"]
    phase = lambda g: w.episode_step % g["period"] / g["period"] if g.get("kind") == "timed" else 0.
    values = [w.light_x / width, w.light_y / height, w.theta / np.deg2rad(20),
              sx / width, w.shadow_y / height, w.shadow_vy / 400,
              float(w.grounded), float(w.support in w.platforms),
              w.route_index / (len(route) - 1), (x - sx) / 256, (y - feet) / 128,
              (w.light_x - node["control_x"]) / 32,
              (w.light_x - node["light_target"]) / 32,
              (node["source"][0] - sx) / 256, (node["source"][1] - feet) / 128,
              node["direction"], (left - sx) / 128, (right - sx) / 128,
              float(node["receiver"] in w.platforms), float(w.route_index == len(route) - 1),
              (lv["shadow"]["exit"][0] - sx) / width,
              (lv["shadow"]["exit"][1] + w.height - feet) / height,
              (lv["light"]["exit"][0] - w.light_x) / width, w.episode_step / lv["max_steps"]]
    solids = sorted(lv["solids"], key=lambda r: abs(r[0] + r[2]/2 - sx) + 2*abs(r[1]-feet))[:4]
    for rx, ry, rw, rh in solids:
        values.extend([(rx-sx)/512, (ry-feet)/256, rw/512, rh/256, 1.])
    values += [0.] * (44 - len(values))
    receivers = sorted(lv["receivers"], key=lambda r: abs(r["route_index"]-w.route_index))[:2]
    for r in receivers:
        p = w.platforms.get(r["id"])
        values.extend([((p[0] if p else r["x_min"])-sx)/512,
                       ((p[1] if p else r["x_max"])-sx)/512,
                       (r["y"]-feet)/256, float(p is not None),
                       (r["control_x"]-w.light_x)/256, 1.])
    values += [0.] * (56 - len(values))
    gates = sorted(lv["gates"], key=lambda g: abs(g["x"]-sx)+2*abs(g["y"]-feet))[:2]
    for g in gates:
        values.extend([(g["x"]-sx)/512, (g["y"]-feet)/256, g["width"]/128,
                       g["height"]/256, float(w.gate_open(g)), phase(g), 1.,
                       float(g.get("kind") == "timed")])
    values += [0.] * (72 - len(values))
    for n in route[w.route_index:w.route_index+4]:
        values.extend([(n["position"][0]-sx)/1024, (n["position"][1]-feet)/512,
                       (n["light_target"]-w.light_x)/1024, 1.])
    values += [0.] * (88 - len(values))
    values.extend([len(w.collected)/max(1,len(lv["gems"])),
                   len(w.completed_switches)/max(1,len(lv["switches"])),
                   float(agent == "light"), float(agent == "shadow"),
                   float(w.success), float(w.dead), len(route)/32,
                   float(abs(w.light_x-node["light_target"]) <= 20)])
    return np.clip(np.asarray(values, dtype=np.float32), -1, 1)


def mechanics_vector(w, agent):
    """96 baseline features plus 32 public features for stage-one mechanics."""
    route = w.level["route"]
    node = route[min(w.route_index, len(route)-1)]
    sx, feet = w.shadow_x, w.shadow_y+w.height
    moving_id = node.get("moving_platform")
    p = w.moving_platforms.get(moving_id)
    spec = next((p for p in w.level.get("moving_platforms", []) if p["id"] == moving_id), None)
    phase = (2*np.pi*w.physics_tick/spec["period"]+spec.get("phase", 0)) if spec else 0.
    bridge = w.platforms.get(node["receiver"])
    values = [float(node.get("dynamic_bridge", False)), float(p is not None),
              ((p[0]+p[1])/2-sx)/512 if p else 0., (p[2]-feet)/256 if p else 0.,
              (p[1]-p[0])/256 if p else 0., w.platform_velocity(moving_id)/180 if p else 0.,
              np.sin(phase) if p else 0., np.cos(phase) if p else 0.,
              float(w.support == moving_id and moving_id is not None),
              (bridge[0]-sx)/256 if bridge else 0., (bridge[1]-sx)/256 if bridge else 0.,
              float(bridge is not None)]
    gates = sorted((g for g in w.level["gates"] if g.get("agent") == "light"),
                   key=lambda g: abs(g["x"]-w.light_x))[:2]
    for gate in gates:
        values.extend([(gate["x"]-w.light_x)/512, float(w.gate_open(gate)), 1.,
                       float(all(s in w.completed_switches for s in gate["requires"]))])
    values += [0.]*(20-len(values))
    switch = next((s for s in w.level["switches"] if s["id"] == node.get("unlock_switch")), None)
    values.extend([(switch["position"][0]-sx)/512 if switch else 0.,
                   (switch["position"][1]-feet)/256 if switch else 0.,
                   float(switch is not None), float(switch is not None and switch["id"] in w.completed_switches)])
    values.extend([(node["gap"][0]-w.light_x)/512, (node["gap"][1]-w.light_x)/512,
                   (node["position"][0]-w.light_x)/512, float(w.level.get("mechanics_version", 0)),
                   float(w.support in w.platforms), float(w.support == "solid"),
                   w.config["light_speed"]/w.config["shadow_speed"],
                   float(w.route_index >= len(route))])
    extra = np.clip(np.asarray(values, dtype=np.float32), -1, 1)
    return np.concatenate((diverse_vector(w, agent), extra))
