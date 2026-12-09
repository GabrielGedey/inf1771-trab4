"""AI/Utility.py: geração/avaliação/seleção de objetivos + fronteiras + avaliação de combate.

utility(goal) = wr*reward - wd*path_cost - wp*risk + we*benefit
(reward, path_cost, risk e benefit já normalizados em ~[0,1]; pesos em Config).
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from AI.Blackboard import Blackboard
from AI.Geometry import Pos, add, direction_vector

RECOVER, COMBAT, COLLECT, EXPLORE = "RECOVER", "COMBAT", "COLLECT", "EXPLORE"


@dataclass
class Goal:
    type: str
    target: Optional[Pos]
    reward: float = 0.0
    path_cost: float = 0.0     # custo bruto (não normalizado)
    risk: float = 0.0
    benefit: float = 0.0
    score: float = 0.0
    reason: str = ""
    components: Dict[str, float] = field(default_factory=dict)

    @property
    def key(self):
        # COMBAT segue um alvo móvel: identidade só pelo tipo
        return (self.type, None if self.type == COMBAT else self.target)

    def __str__(self):
        return f"{self.type}@{self.target} score={self.score:.3f} [{self.reason}]"


# ---------------------------------------------------------------- fronteiras
def find_frontiers(bb: Blackboard) -> Dict[Pos, List[Pos]]:
    """Fronteira = célula DESCONHECIDA e permitida, adjacente a célula conhecida.
    Retorna {célula_desconhecida: [âncoras conhecidas adjacentes]}."""
    out: Dict[Pos, List[Pos]] = {}
    for a in bb.world.visited:
        for u in bb.neighbors(a):
            if u in bb.world.visited:
                continue
            if bb.cost(u, True) is None:
                continue
            out.setdefault(u, []).append(a)
    return out


def discovery_potential(bb: Blackboard, u: Pos) -> float:
    n = sum(1 for v in bb.neighbors(u)
            if v not in bb.world.visited and not bb._is_blocked(v))
    return min(1.0, n / 4.0)


# ---------------------------------------------------------------- combate/ameaça
def assess_combat(bb: Blackboard) -> dict:
    """Vantagem estimada. A energia do inimigo é ESTIMATIVA (config + acertos nossos)."""
    cfg = bb.cfg
    my_e = bb.agent.energy
    enemy_e = max(1, cfg.enemy_energy_estimate - bb.combat.hits_on_target * cfg.shot_damage)
    my_shots_to_die = math.ceil(max(my_e, 0) / cfg.shot_damage)
    enemy_shots_to_die = math.ceil(enemy_e / cfg.shot_damage)
    margin = my_shots_to_die - enemy_shots_to_die
    return {
        "advantage": my_e >= cfg.combat_min_energy and margin >= cfg.combat_margin,
        "margin": margin,
        "enemy_energy_est": enemy_e,
    }


def assess_threat(bb: Blackboard) -> Optional[dict]:
    """Ameaça imediata: inimigo à vista dentro de danger_range ou dano muito recente.
    `steps` sozinho NÃO é emergência (não há posição)."""
    cfg, cb = bb.cfg, bb.combat
    if cb.sight is not None and cb.sight.distance <= cfg.danger_range:
        return {"kind": "enemy_in_sight", "distance": cb.sight.distance}
    if bb.tick - cb.last_damage_turn <= cfg.damage_ttl:
        return {"kind": "damage"}
    return None


# ---------------------------------------------------------------- seletor
class UtilitySelector:
    def __init__(self, cfg=None):
        from AI.Config import Config
        self.cfg = cfg or Config()

    # -- pontuação
    def _norm_cost(self, cost: float) -> float:
        w, h = self.cfg.map_width, self.cfg.map_height
        ref = (w + h) if (w and h) else 100.0
        return cost / ref

    def score(self, goal: Goal) -> float:
        c = self.cfg
        pc = self._norm_cost(goal.path_cost)
        goal.components = {"reward": goal.reward, "path_cost": pc,
                           "risk": goal.risk, "benefit": goal.benefit}
        goal.score = (c.w_reward * goal.reward - c.w_distance * pc
                      - c.w_risk * goal.risk + c.w_benefit * goal.benefit)
        return goal.score

    # -- geração
    def item_goal(self, bb: Blackboard, pos: Pos, item, cost: float) -> Optional[Goal]:
        cfg = self.cfg
        if item.type == "powerup":
            deficit = max(0.0, 1.0 - bb.agent.energy / cfg.max_energy)
            if deficit <= 0:
                return None
            g = Goal(RECOVER, pos, reward=cfg.recover_reward, path_cost=cost,
                     benefit=deficit, reason=f"powerup, déficit de energia {deficit:.2f}")
        elif item.type == "treasure":
            reward = cfg.collect_reward
            if item.value:
                reward = min(1.5, item.value / cfg.treasure_reference_value)
            g = Goal(COLLECT, pos, reward=reward, path_cost=cost, reason="tesouro conhecido")
        else:
            return None
        self.score(g)
        return g

    def combat_goal(self, bb: Blackboard) -> Optional[Goal]:
        s = bb.combat.sight
        if s is None:
            return None
        a = assess_combat(bb)
        if not a["advantage"]:
            return None
        extra = max(0, s.distance - self.cfg.shoot_range)
        g = Goal(COMBAT, s.target, reward=self.cfg.combat_reward, path_cost=float(extra),
                 risk=0.2, reason=f"inimigo à vista a {s.distance} (margem {a['margin']})")
        self.score(g)
        return g

    def explore_goals(self, bb: Blackboard, dist) -> List[Goal]:
        goals = []
        decay_seconds = max(1, self.cfg.exploration_decay_seconds)
        elapsed = max(0, bb.game_time_seconds)
        exploration_bonus = self.cfg.exploration_early_bonus * max(
            0.0, 1.0 - min(elapsed / decay_seconds, 1.0))
        exploration_reward = self.cfg.explore_reward + exploration_bonus
        for u, anchors in find_frontiers(bb).items():
            reach = [dist[a] for a in anchors if a in dist]
            if not reach:
                continue
            cost = min(reach) + bb.cost(u, True)
            pit = bb.world.suspicion["pit"].get(u, 0.0)
            tele = bb.world.suspicion["teleport"].get(u, 0.0)
            pot = discovery_potential(bb, u)
            g = Goal(EXPLORE, u, reward=exploration_reward * (0.5 + 0.5 * pot),
                     path_cost=cost, risk=pit + 0.3 * tele,
                     reason=f"fronteira, potencial {pot:.2f}")
            self.score(g)
            goals.append(g)
        return goals

    def generate_goals(self, bb: Blackboard, planner) -> List[Goal]:
        """Só objetivos válidos e alcançáveis pelo mapa conhecido são pontuados."""
        pos = bb.agent.pos
        if pos is None:
            return []
        dist, _ = planner.cost_map(pos, bb)
        goals: List[Goal] = []
        for p, it in bb.items.items():
            if p in dist:
                g = self.item_goal(bb, p, it, dist[p])
                if g is not None:
                    goals.append(g)
        cg = self.combat_goal(bb)
        if cg is not None:
            goals.append(cg)
        goals.extend(self.explore_goals(bb, dist))
        goals = [g for g in goals if g.key not in bb.strategy.blacklist]
        goals.sort(key=lambda g: g.score, reverse=True)
        bb.strategy.last_report = [str(g) for g in goals[:5]]
        return goals

    # -- validade/seleção
    def is_goal_valid(self, goal: Goal, bb: Blackboard) -> bool:
        if goal is None or goal.key in bb.strategy.blacklist:
            return False
        if goal.type in (RECOVER, COLLECT):
            it = bb.items.get(goal.target)
            want = "powerup" if goal.type == RECOVER else "treasure"
            if it is None or it.type != want:
                return False
            return goal.type != RECOVER or bb.agent.energy < self.cfg.max_energy
        if goal.type == EXPLORE:
            return (goal.target not in bb.world.visited
                    and bb.cost(goal.target, True) is not None)
        if goal.type == COMBAT:
            return bb.combat.sight is not None and assess_combat(bb)["advantage"]
        return False

    def select_goal(self, goals: List[Goal], current: Optional[Goal],
                    bb: Blackboard) -> Optional[Goal]:
        """Prioriza tesouros; para os demais objetivos, usa utilidade e histerese."""
        valid = [g for g in goals if self.is_goal_valid(g, bb)]
        if not valid:
            return None
        candidates = [g for g in valid if g.type == COLLECT] or valid
        best = max(candidates, key=lambda g: g.score)
        if current is not None:
            same = [g for g in candidates if g.key == current.key]
            if same and same[0].score + self.cfg.goal_switch_margin >= best.score:
                return same[0]
        return best
