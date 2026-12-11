"""Presentation layer; never mutates world state."""
import math
import pygame


def draw_exit(surface, x, bottom, color, name, ready):
    """Draw a distinct portal with a role icon and an explicit goal label."""
    x = round(x)
    door = pygame.Rect(x - 27, bottom - 74, 54, 74)
    glow = pygame.Surface((114, 126), pygame.SRCALPHA)
    for spread, alpha in ((18, 12), (12, 22), (6, 45)):
        pygame.draw.rect(glow, (*color, alpha),
                         (30 - spread, 24 - spread, 54 + spread * 2, 74 + spread * 2),
                         border_radius=22)
    surface.blit(glow, (x - 57, bottom - 98))
    pygame.draw.rect(surface, (9, 12, 28), door, border_radius=22)
    pygame.draw.rect(surface, color, door, 4, border_radius=22)
    inner = door.inflate(-14, -14)
    pygame.draw.rect(surface, tuple(c // 4 for c in color), inner, border_radius=16)
    pygame.draw.arc(surface, (244, 243, 255), door.inflate(-6, -6), 0.3, 2.8, 2)
    cx, cy = x, bottom - 42
    if name == "LIGHT":
        pygame.draw.circle(surface, color, (cx, cy), 8)
        for i in range(8):
            angle = i * math.pi / 4
            pygame.draw.line(surface, color,
                             (cx + 12 * math.cos(angle), cy + 12 * math.sin(angle)),
                             (cx + 16 * math.cos(angle), cy + 16 * math.sin(angle)), 2)
    else:
        pygame.draw.circle(surface, color, (cx, cy), 13)
        pygame.draw.circle(surface, tuple(c // 4 for c in color), (cx + 7, cy - 5), 11)
    pygame.draw.rect(surface, color, (x - 36, bottom - 3, 72, 7), border_radius=3)
    font = pygame.font.SysFont(None, 20, bold=True)
    label = font.render(f"{name} EXIT", True, color)
    surface.blit(label, (x - label.get_width() // 2, bottom + 10))
    status = font.render("READY" if ready else "LOCKED", True,
                         (131, 245, 184) if ready else (205, 211, 231))
    surface.blit(status, (x - status.get_width() // 2, bottom + 29))


def render(env):
    w = env.world
    pygame.init()
    width, height = w.level["world_size"]
    if env.render_mode == "human":
        if env._screen is None:
            env._screen = pygame.display.set_mode((960, 540))
            pygame.display.set_caption("Shadow Duo")
        surface = pygame.Surface((width, height))
    else:
        surface = pygame.Surface((width, height))
    surface.fill((19, 21, 43))
    for rect in w.level["solids"]:
        pygame.draw.rect(surface, (77, 84, 111), rect)
    for station in w.level.get("chargers",[]):
        x,y=station["position"]
        pygame.draw.rect(surface,(66,174,135),(x-22,y-8,44,8),border_radius=3)
        pygame.draw.circle(surface,(110,244,175),(round(x),round(y-30)),13,2)
        pygame.draw.lines(surface,(244,230,129),False,[(x+3,y-40),(x-4,y-29),(x+3,y-29),(x-3,y-20)],3)
    for p in w.moving_platforms.values():
        pygame.draw.rect(surface, (74, 194, 205), (p[0], p[2], p[1]-p[0], 14), border_radius=5)
        pygame.draw.line(surface, (173, 245, 250), (p[0]+10, p[2]+5), (p[1]-10, p[2]+5), 2)
    for rect in w.level["hazards"]:
        pygame.draw.rect(surface, (199, 61, 79), rect)
    for occluder in w.level["occluders"]:
        motion = occluder.get("motion")
        shift = motion["amplitude"] * math.sin(2 * math.pi * w.physics_tick / motion["period"]) if motion else 0
        receiver = next((r for r in w.level["receivers"] if r["id"] == occluder.get("receiver_id")), {})
        if receiver.get("dynamic"):
            shift += w.light_x-receiver["control_x"]
        p0, p1 = occluder["endpoints"]
        pygame.draw.line(surface, (52, 56, 75), (p0[0] + shift, p0[1]), (p1[0] + shift, p1[1]), 12)
    for p in w.platforms.values():
        pygame.draw.line(surface, (156, 117, 226), (p[0], p[2]), (p[1], p[2]), 8)
    for gem in w.level["gems"]:
        if gem["id"] not in w.collected:
            pygame.draw.circle(surface, (143,245,164) if gem.get("energy") else (89,232,226), gem["position"], 9)
    for switch in w.level["switches"]:
        color = (83, 214, 127) if switch["id"] in w.completed_switches else (255, 141, 83)
        if switch.get("kind") == "light":
            pygame.draw.circle(surface, color, switch["position"], 11, 3)
        else:
            pygame.draw.rect(surface, color, (switch["position"][0] - 14, switch["position"][1] - 9, 28, 9))
    for gate in w.level.get("gates", []):
        color = (83, 214, 127) if w.gate_open(gate) else (237, 87, 104)
        pygame.draw.rect(surface, color, (gate["x"], gate["y"], gate["width"], gate["height"]), 2 if w.gate_open(gate) else 0)
        if gate.get("agent") == "light":
            switch = next(s for s in w.level["switches"] if s["id"] == gate["requires"][0])
            pygame.draw.line(surface, color, (gate["x"], gate["y"]+gate["height"]), switch["position"], 1)
    for index, node in enumerate(w.level.get("route", [])):
        x, y = node["position"]
        visited=(index==0 or any(n["id"] in w.visited_nodes and n["position"]==node["position"]
                 for n in w.level["route"])) if w.level.get("planning_version") else index < w.route_index
        color = (83,214,127) if visited else (237,87,104) if node.get("blocked") else (255,211,100)
        pygame.draw.circle(surface, color, (round(x), round(y - 65)), 12, 2)
        if index == w.route_index:
            pygame.draw.line(surface, color, (x, y - 90), (x, y - 82), 3)
    ready = all(not g.get("required", True) or g["id"] in w.collected for g in w.level["gems"])
    ready &= all(not s.get("required", True) or s["id"] in w.completed_switches
                 for s in w.level["switches"])
    ready &= w.route_index >= len(w.level["route"]) - 1
    if w.level.get("planning_version"):
        final=w.level["route"][min(w.route_index,len(w.level["route"])-1)]
        ready=w.success or (final.get("terminal",False) and final["gem_id"] in w.collected)
    draw_exit(surface, w.level["light"]["exit"][0], 112, (255, 211, 100), "LIGHT", ready)
    draw_exit(surface, w.level["shadow"]["exit"][0], w.level["shadow"]["exit"][1] + w.height,
              (196, 143, 255), "SHADOW", ready)
    pygame.draw.circle(surface, (255, 206, 69), (round(w.light_x), round(w.light_y)), 14)
    pygame.draw.rect(surface, (178, 115, 227), (w.shadow_x, w.shadow_y, w.width, w.height), border_radius=6)
    font = pygame.font.SysFont(None, 25)
    camera_x = max(0, min(width - 960, int(w.shadow_x - 350)))
    camera_y = max(0, min(height - 540, int(w.shadow_y - 300)))
    viewport = pygame.Surface((960, 540))
    viewport.fill((19, 21, 43))
    viewport.blit(surface, (-camera_x, -camera_y))
    surface = viewport
    label = f"{w.level['id']}  step {w.episode_step}  gems {len(w.collected)}/{len(w.level['gems'])}"
    surface.blit(font.render(label, True, (240, 240, 246)), (20, 18))
    if w.level.get("suite") == "diverse":
        label = (f"Route {w.graph_progress:.0%}  visits {len(w.visited_nodes)}   Light x={w.light_x:.0f}"
                 if w.level.get("planning_version") else f"Checkpoint {w.route_index-1}/{len(w.level['route'])-1}   Light x={w.light_x:.0f}")
        surface.blit(font.render(label, True, (255, 211, 100)), (20, 46))
        node = w.level["route"][min(w.route_index, len(w.level["route"])-1)]
        target_x, target_y = node["position"]
        label = f"Target ({target_x:.0f}, {target_y:.0f})  Light control {node['control_x']:.0f}"
        surface.blit(font.render(label, True, (190, 194, 220)), (20, 74))
        if w.level.get("mechanics_version"):
            if node.get("dynamic_bridge"):
                mechanism = "MOVING SHADOW: keep the footprint under Shadow"
            elif node.get("moving_platform"):
                mechanism = "SHUTTLE: board, ride, then disembark"
            elif node.get("unlock_switch"):
                switch_id = node["unlock_switch"]
                mechanism = "RAIL UNLOCKED" if switch_id in w.completed_switches else "RAIL LOCKED: Shadow must reach the orange switch"
            else:
                mechanism = "Align Light to build the bridge"
            surface.blit(font.render(mechanism, True, (105, 226, 229)), (20, 102))
        if w.level.get("planning_version"):
            energy=w.light_energy/w.level["energy"]["capacity"]
            pygame.draw.rect(surface,(45,48,68),(20,132,180,14),border_radius=5)
            pygame.draw.rect(surface,(106,235,166) if energy>.25 else (239,116,88),
                             (20,132,max(0,180*energy),14),border_radius=5)
            surface.blit(font.render(f"ENERGY {energy:.0%} | tilt beam OFF to charge",True,(213,237,221)),(212,128))
            choices=[w.level["route"][i] for i in w.target_choices]
            label="  |  ".join(f"{n.get('branch') or 'path'} x={n['position'][0]}"+
                (" BLOCKED" if n.get("blocked") else "") for n in choices)
            surface.blit(font.render(label,True,(232,210,155)),(20,156))
        pygame.draw.rect(surface, (45, 48, 68), (700, 12, 240, 100))
        for x, y, rw, rh in w.level["solids"]:
            pygame.draw.rect(surface, (139, 147, 171), (700+x/width*240, 12+y/height*100, max(3,rw/width*240), 2))
        if w.level.get("planning_version"):
            for n in w.level["route"]:
                for child in n["next"]:
                    a,b=n["position"],w.level["route"][child]["position"]
                    pygame.draw.line(surface,(97,104,133),(700+a[0]/width*240,12+a[1]/height*100),
                                     (700+b[0]/width*240,12+b[1]/height*100),1)
            for station in w.level["chargers"]:
                x,y=station["position"]
                pygame.draw.circle(surface,(106,235,166),(round(700+x/width*240),round(12+y/height*100)),2)
        if w.level.get("mechanics_version"):
            pygame.draw.line(surface, (116, 110, 82), (704, 19), (936, 19), 1)
            for gate in w.level["gates"]:
                if gate.get("agent") == "light":
                    color = (83, 214, 127) if w.gate_open(gate) else (237, 87, 104)
                    pygame.draw.rect(surface, color, (700+gate["x"]/width*240, 15, 3, 9))
            for p in w.moving_platforms.values():
                pygame.draw.line(surface, (74, 194, 205),
                                 (700+p[0]/width*240, 12+p[2]/height*100),
                                 (700+p[1]/width*240, 12+p[2]/height*100), 3)
        pygame.draw.circle(surface, (255, 211, 100), (round(700+w.light_x/width*240), 19), 4)
        pygame.draw.circle(surface, (196, 143, 255), (round(700+w.shadow_x/width*240), round(12+w.shadow_y/height*100)), 4)
    if env.render_mode == "human":
        env._screen.blit(surface, (0, 0))
        pygame.display.flip()
        return None
    return pygame.surfarray.array3d(surface).transpose(1, 0, 2)
