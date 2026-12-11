"""Resource-constrained route graphs and witnessed procedural generation."""
import math
import random
from functools import lru_cache


PLANNING_LEVELS = ("D12", "D13", "D14")


class GraphBuilder:
    def __init__(self, level_id, seed, sections):
        self.rng = random.Random(seed)
        self.random = level_id == "D14"
        self.sections = sections
        self.lv = dict(id=level_id, name={"D12": "Energy Crisis", "D13": "Branching Ruins",
                       "D14": "Procedural Crossroads"}[level_id], suite="diverse",
                       mechanics_version=2, planning_version=1, layout_version=5,
                       max_steps=6000, solids=[], hazards=[], occluders=[], receivers=[],
                       gates=[], gems=[], switches=[], route=[], moving_platforms=[],
                       chargers=[], energy=dict(capacity=100., initial=55., charge_rate=40.,
                           idle_drain=4., width_drain=.025), sections=sections)
        self.positions = set()
        self.chargers = set()
        self.gems = set()

    def solid(self, x, y):
        if (x, y) not in self.positions:
            width = self.rng.choice((120, 150, 180, 200)) if self.random else 180
            self.lv["solids"].append([x-width/2, y, width, 18])
            self.positions.add((x, y))
        return next(r[2] for r in self.lv["solids"] if r[0]+r[2]/2 == x and r[1] == y)

    def charger(self, x, y):
        if (x, y) not in self.chargers:
            self.lv["chargers"].append(dict(id=f"Charge{len(self.chargers)}", position=[x, y],
                                           light_radius=24, shadow_radius=75))
            self.chargers.add((x, y))

    def edge(self, source, target, progress, kind="static", energy_gem=0., blocked=False, branch=""):
        x, y = target
        px, py = source
        sw = self.solid(px, py)
        tw = self.solid(x, y)
        index = len(self.lv["route"])
        direction = 1 if x > px else -1
        left = min(px+direction*sw/2, x-direction*tw/2)
        right = max(px+direction*sw/2, x-direction*tw/2)
        anchor = (left+right)/2
        gem_id = f"Gem{x}_{y}"
        node = dict(id=f"N{index}", position=[x,y], source=[px,py], radius=6,
                    source_width=sw, light_target=x, control_x=anchor,
                    direction=direction, gap=[left,right], receiver=f"R{index}",
                    next=[], progress=progress, gem_id=gem_id, blocked=blocked,
                    branch=branch, energy_gem=energy_gem)
        if gem_id not in self.gems:
            self.lv["gems"].append(dict(id=gem_id, position=[x,y-24], required=False, energy=energy_gem))
            self.gems.add(gem_id)
        if kind == "shuttle":
            node["moving_platform"] = f"M{index}"
            self.lv["moving_platforms"].append(dict(id=f"M{index}", center=[anchor,y],
                width=110, amplitude=(right-left)/2+10,
                period=self.rng.choice((300,360,420)) if self.random else 360,
                phase=self.rng.uniform(-math.pi,math.pi) if self.random else -math.pi/2,
                route_index=index))
        else:
            receiver_y = min(py,y)
            magnification = 370/150
            half = (100 if kind == "dynamic" else right-left+48)/(2*magnification)
            receiver = dict(id=node["receiver"],y=receiver_y,x_min=left-24,x_max=right+24,
                            control_x=anchor,route_index=index,blocked=blocked)
            if kind == "dynamic":
                node["dynamic_bridge"] = receiver["dynamic"] = True
            self.lv["receivers"].append(receiver)
            self.lv["occluders"].append(dict(id=f"O{index}",receiver_id=node["receiver"],
                endpoints=[[anchor-half,80+(receiver_y-80)/magnification],
                           [anchor+half,80+(receiver_y-80)/magnification]]))
        if self.random:
            # A fall into a gap is fatal; hazards are below traversable surfaces.
            self.lv["hazards"].append([left,max(py,y)+160,right-left,24])
        self.lv["route"].append(node)
        return index

    def finish(self, spawn, exit_position):
        lv = self.lv
        width = max(r[0]+r[2] for r in lv["solids"])+160
        height = max(r[1] for r in lv["solids"])+260
        lv["world_size"] = [math.ceil(width),math.ceil(height)]
        lv["light"] = dict(spawn=[spawn[0],80],track=[20,width-20],track_y=80,
                            exit=[exit_position[0],80],theta_deg=0)
        lv["shadow"] = dict(spawn=[spawn[0],spawn[1]-36],exit=[exit_position[0],exit_position[1]-36])
        return lv


def planning_level(level_id, seed=0, length=7):
    if level_id not in PLANNING_LEVELS or length not in (1,2,4,7):
        raise ValueError((level_id,length))
    rng = random.Random(seed)
    full = 10 if level_id == "D12" else 5 if level_id == "D13" else rng.randint(4,6)
    sections = full if length == 7 else length
    b = GraphBuilder(level_id,seed,sections)
    source = (600,740)
    spawn = source
    b.solid(*source)
    b.charger(*source)
    b.lv["route"].append(dict(id="Start",position=list(source),next=[],progress=0.))
    tails = [0]
    for section in range(sections):
        fork = level_id == "D13" or (level_id == "D14" and (section == 0 or b.rng.random()<.65))
        x,y = source
        if fork:
            stride = b.rng.choice((760,800,880)) if b.random else 800
            rise = b.rng.choice((20,30,40)) if b.random else 30
            low = 40
            join = (x+stride,y+b.rng.choice((-20,0,20))) if b.random else (x+stride,y)
            upper = (x+360,y-rise)
            back = (x+500,y+low)
            lower = (x+240,y+low)
            blocked = b.random and b.rng.random()<.3
            a = b.edge(source,upper,(section+.5)/sections,blocked=blocked,branch="short")
            a_end = b.edge(upper,join,(section+1)/sections,branch="short")
            b.lv["route"][a]["next"] = [a_end]
            c = b.edge(source,back,(section+1/3)/sections,energy_gem=20.,branch="recharge")
            d = b.edge(back,lower,(section+2/3)/sections,energy_gem=20.,branch="recharge")
            e = b.edge(lower,join,(section+1)/sections,branch="recharge")
            b.lv["route"][c]["next"]=[d]
            b.lv["route"][d]["next"]=[e]
            b.charger(*back)
            b.charger(*lower)
            for t in tails:
                b.lv["route"][t]["next"]=[a,c]
            tails=[a_end,e]
        else:
            stride = b.rng.choice((340,380,420,460)) if b.random else 400
            join = (x+stride,y+b.rng.choice((-30,0,30))) if b.random else (x+stride,y)
            kind = b.rng.choice(("static","dynamic")) if b.random else "static"
            if join[1]!=y:
                kind="static"
            # Shuttles travel between equal-height docks; their phases are seeded.
            if b.random and section%3 == 2:
                kind,join = "shuttle",(x+stride,y)
            n = b.edge(source,join,(section+1)/sections,kind=kind,
                       energy_gem=15. if section%3 == 2 else 0.)
            for t in tails:
                b.lv["route"][t]["next"]=[n]
            tails=[n]
        if section%2 == 1:
            b.charger(*join)
        source = join
    for t in tails:
        b.lv["route"][t]["terminal"] = True
    return b.finish(spawn,source)


@lru_cache(maxsize=128)
def witnessed_planning(level_id,seed=0,length=7):
    from .world import World
    attempts = 30 if level_id == "D14" else 1
    for attempt in range(attempts):
        candidate_seed = seed+attempt*100003
        lv = planning_level(level_id,candidate_seed,length)
        w = World(level_id,seed,level_override=lv)
        actions=[]
        while not(w.success or w.dead) and w.episode_step<lv["max_steps"]:
            action=planning_actions(w)
            actions.append([action["light"],action["shadow"]])
            w.step(*actions[-1])
        if w.success:
            lv["generation"] = dict(seed=seed,candidate_seed=candidate_seed,
                rejected_before_accept=attempt,witness=actions,visited=w.visited_nodes)
            return lv
    raise RuntimeError(f"No witnessed {level_id} layout within {attempts} attempts (seed={seed}, length={length})")


def planning_actions(w, branch_preference=None):
    """Expert selects a feasible branch and explicitly visits/refuels at docks."""
    from .diverse_levels import geometric_actions
    from .mechanics_levels import mechanics_actions
    if w.success:
        return {"light":4,"shadow":2}
    candidates = [w.level["route"][i] for i in w.target_choices]
    if w.branch_locked is not None:
        desired=w.branch_locked
    elif len(candidates)>1:
        feasible=[i for i in w.target_choices if not w.level["route"][i].get("blocked")]
        # Low reserves favour the recharge detour. The preference hook is only
        # for testing both routes, never part of the environment transition.
        source=candidates[0]["source"]
        has_station=any(s["position"]==source for s in w.level["chargers"])
        preferred=branch_preference or ("recharge" if w.light_energy<60 and not has_station else "short")
        desired=next((i for i in feasible if w.level["route"][i].get("branch")==preferred),feasible[0])
    else:
        desired=w.target_choices[0]
    node=w.level["route"][desired]
    sx,sy=node["source"]
    at_source=w.grounded and abs(w.shadow_y+w.height-sy)<2 and abs(w.shadow_x-sx)<80
    station=next((s for s in w.level["chargers"] if s["position"]==[sx,sy]),None)
    # Once departing, crossing the other branch's control point can briefly
    # consume energy. Do not oscillate between that point and the charger.
    needs_charge=w.light_energy<35 or (abs(w.light_x-sx)<=24 and w.light_energy<90)
    if station and at_source and needs_charge:
        move=1 if w.light_x<sx-3 else -1 if w.light_x>sx+3 else 0
        turn=1 if w.theta<.12 else 0
        sm=1 if w.shadow_x<sx-6 else -1 if w.shadow_x>sx+6 else 0
        return {"light":(move+1)*3+turn+1,"shadow":(sm+1)*2}
    if desired!=w.route_index:
        target=node["control_x"]
        move=1 if w.light_x<target-3 else -1 if w.light_x>target+3 else 0
        turn=-1 if w.theta>.015 else 1 if w.theta<-.015 else 0
        return {"light":(move+1)*3+turn+1,"shadow":2}
    x,y=node["position"]
    landed=any(abs(r[0]+r[2]/2-x)<1e-6 and r[1]==y and
               w.shadow_x+w.width>r[0] and w.shadow_x<r[0]+r[2] for r in w.level["solids"])
    if w.grounded and abs(w.shadow_y+w.height-y)<2 and landed:
        arrived=abs(w.shadow_x-x)<=node["radius"]
        target=node["light_target"] if arrived else node["control_x"]
        move=1 if w.light_x<target-3 else -1 if w.light_x>target+3 else 0
        turn=-1 if w.theta>.015 else 1 if w.theta<-.015 else 0
        sm=1 if w.shadow_x<x-6 else -1 if w.shadow_x>x+6 else 0
        return {"light":(move+1)*3+turn+1,"shadow":(sm+1)*2}
    if node.get("dynamic_bridge") or node.get("moving_platform"):
        return mechanics_actions(w)
    return geometric_actions(w)
