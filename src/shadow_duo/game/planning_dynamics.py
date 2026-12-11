"""Hooks for optional resource and graph state; legacy worlds bypass them."""
import math


class PlanningDynamics:
    def reset_planning(self):
        self.light_energy=self.level["energy"]["initial"]
        self.energy_used=self.energy_recharged=self.energy_from_gems=0.
        self.target_choices=list(self.level["route"][0]["next"])
        self.branch_locked=None
        self.visited_nodes=[]
        self.graph_progress=0.
        self.route_index=self.target_choices[0]

    def select_planning_target(self):
        if self.branch_locked is not None or not self.target_choices:
            return
        self.route_index=min(self.target_choices,
            key=lambda i:abs(self.light_x-self.level["route"][i]["control_x"]))
        node=self.level["route"][self.route_index]
        source=node["source"]
        half=node["source_width"]/2
        if self.shadow_x>source[0]+half or self.shadow_x+self.width<source[0]-half:
            self.branch_locked=self.route_index

    def update_energy(self,dt):
        config=self.level["energy"]
        projected=self._project(ignore_energy=True)
        cost=(config["idle_drain"]+config["width_drain"]*sum(p[1]-p[0] for p in projected.values()))*dt if projected else 0.
        used=min(self.light_energy,cost)
        self.light_energy-=used
        self.energy_used+=used
        if abs(self.theta)<=.04:
            return
        for station in self.level["chargers"]:
            x,y=station["position"]
            if (abs(self.light_x-x)<=station["light_radius"] and self.grounded
                    and abs(self.shadow_x-x)<=station["shadow_radius"]
                    and abs(self.shadow_y+self.height-y)<2):
                charge=min(config["capacity"]-self.light_energy,config["charge_rate"]*dt)
                self.light_energy+=charge
                self.energy_recharged+=charge
                break

    def planning_events(self):
        if self.route_index>=len(self.level["route"]):
            return
        node=self.level["route"][self.route_index]
        x,y=node["position"]
        if (abs(self.shadow_x-x)<=node["radius"] and self.grounded
                and abs(self.shadow_y+self.height-y)<2
                and abs(self.light_x-node["light_target"])<=20
                and node["gem_id"] in self.collected):
            self.visited_nodes.append(node["id"])
            self.graph_progress=node["progress"]
            self.target_choices=list(node["next"])
            self.branch_locked=None
            if node.get("terminal"):
                self.success=True
                self.route_index=len(self.level["route"])
            else:
                self.route_index=self.target_choices[0]

    def planning_potential(self):
        if self.success:
            return 0.
        choices=[self.level["route"][i] for i in self.target_choices]
        distance=min(math.hypot(n["position"][0]-self.shadow_x,
                     n["position"][1]-self.shadow_y-self.height) for n in choices)
        control=min(abs(self.light_x-n["control_x"]) for n in choices)
        return -(2.5*(1-self.graph_progress)+.3*min(1.,distance/600)+.2*min(1.,control/600))

    def route_progress(self):
        if self.level.get("planning_version"):
            return self.graph_progress
        return (self.route_index-1)/(len(self.level["route"])-1)
