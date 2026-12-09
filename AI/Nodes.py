"""AI/Nodes.py: condições e ações reutilizáveis. Nós só leem/escrevem o Blackboard:
nunca tocam no socket; a ação escolhida fica em bb.strategy.action."""
from AI.BehaviorTree import Action, Condition, Status
from AI.Blackboard import Blackboard
from AI.Geometry import DIRECTIONS, add, direction_vector, manhattan, step_to_action
from AI.Utility import (COLLECT, COMBAT, EXPLORE, RECOVER, Goal,
                        UtilitySelector, assess_combat, assess_threat, find_frontiers)

ACTION_WAIT = "aguardar"      # ação neutra: o Bot não envia comando algum


class _BBNode:
    def __init__(self, bb: Blackboard, utility: UtilitySelector = None, planner=None):
        self.bb, self.utility, self.planner = bb, utility, planner


# ------------------------------------------------------------------ estado
class IsAlive(_BBNode, Condition):
    def check(self, ctx):
        return self.bb.agent.alive


class IsEnergyCritical(_BBNode, Condition):
    def check(self, ctx):
        a = self.bb.agent
        return a.known and a.alive and a.energy <= self.bb.cfg.energy_critical


# ------------------------------------------------------------------ segurança/combate
class IsImmediateDanger(_BBNode, Condition):
    def check(self, ctx):
        self.bb.strategy.threat = assess_threat(self.bb)
        return self.bb.strategy.threat is not None


class IsBreezy(_BBNode, Condition):
    def check(self, ctx):
        return "breeze" in self.bb.observations


class RetreatFromBreeze(_BBNode, Action):
    def run(self, ctx):
        bb = self.bb
        current = bb.agent.pos
        previous = bb.previous_position
        if (current is None or previous is None
                or manhattan(current, previous) != 1
                or bb.cost(previous) is None):
            return Status.FAILURE
        action = step_to_action(current, bb.agent.direction, previous,
                                bb.cfg.prefer_backward)
        if action is None:
            return Status.FAILURE
        bb.strategy.path = None
        bb.request_replan("breeze_retreat")
        bb.set_action(action, f"recuo por brisa para {previous}")
        return Status.SUCCESS


class HasTargetInLineOfSight(_BBNode, Condition):
    def check(self, ctx):
        return self.bb.combat.sight is not None


class CanAttackSafely(_BBNode, Condition):
    def check(self, ctx):
        s = self.bb.combat.sight
        return (s is not None and s.distance <= self.bb.cfg.shoot_range
                and assess_combat(self.bb)["advantage"])


def choose_escape_step(bb: Blackboard):
    pos, d, cfg = bb.agent.pos, bb.agent.direction, bb.cfg
    sight = bb.combat.sight
    vertical = d in ("north", "south")
    best = None
    for name, vec in DIRECTIONS.items():
        n = add(pos, vec)
        c = bb.cost(n)
        if c is None or bb.world.suspicion["pit"].get(n, 0.0) > 0:
            continue
        score = -c
        if sight is not None:
            in_line = (name in ("north", "south")) == vertical
            score += -5.0 if in_line else 3.0
            score += 0.5 * manhattan(n, sight.target)
        elif name == d:
            score += 0.5
        if best is None or score > best[0]:
            best = (score, n)
    return best[1] if best else None


class CanEscape(_BBNode, Condition):
    def check(self, ctx):
        self.bb.strategy.escape_step = choose_escape_step(self.bb)
        return self.bb.strategy.escape_step is not None


class AttackThreat(_BBNode, Action):
    def run(self, ctx):
        self.bb.set_action("atacar", "ataque (alvo em linha de visão)")
        return Status.SUCCESS


class EscapeThreat(_BBNode, Action):
    def run(self, ctx):
        bb = self.bb
        nxt = bb.strategy.escape_step
        act = step_to_action(bb.agent.pos, bb.agent.direction, nxt, bb.cfg.prefer_backward)
        if act is None:
            return Status.FAILURE
        bb.strategy.path = None          # a rota anterior deixou de valer
        bb.request_replan("escape")
        bb.set_action(act, f"fuga para {nxt}")
        return Status.SUCCESS


class PursueTarget(_BBNode, Action):
    def run(self, ctx):
        bb = self.bb
        s = bb.combat.sight
        if s is None:
            return Status.FAILURE
        if s.distance <= bb.cfg.shoot_range:
            bb.set_action("atacar", "combate: alvo no alcance")
            return Status.SUCCESS
        ahead = add(bb.agent.pos, direction_vector(bb.agent.direction))
        if bb.cost(ahead) is None:
            return Status.FAILURE
        bb.set_action("andar", "combate: aproximação")
        return Status.RUNNING


# ------------------------------------------------------------------ recuperação
class HasKnownPowerup(_BBNode, Condition):
    def check(self, ctx):
        return bool(self.bb.powerups())


class IsPowerupReachable(_BBNode, Condition):
    def check(self, ctx):
        bb = self.bb
        dist, _ = self.planner.cost_map(bb.agent.pos, bb)
        found = sorted((dist[p], p) for p in bb.powerups()
                       if p in dist and ("RECOVER", p) not in bb.strategy.blacklist)
        bb.strategy.reachable_powerups = found
        return bool(found)


class SelectBestPowerup(_BBNode, Action):
    def run(self, ctx):
        bb = self.bb
        if not bb.strategy.reachable_powerups:
            return Status.FAILURE
        cost, pos = bb.strategy.reachable_powerups[0]
        g = Goal(RECOVER, pos, reward=bb.cfg.recover_reward, path_cost=cost,
                 benefit=1.0, reason="recuperação crítica de energia")
        self.utility.score(g)
        bb.set_goal(g)
        return Status.SUCCESS


# ------------------------------------------------------------------ objetivos
class GenerateGoals(_BBNode, Condition):
    def check(self, ctx):
        bb, st = self.bb, self.bb.strategy
        stale = (st.goals_dirty or st.goal is None
                 or bb.tick - st.goals_tick >= bb.cfg.goal_reeval_ticks
                 or bb.combat.sight is not None
                 or not self.utility.is_goal_valid(st.goal, bb))
        if stale:
            st.goals = self.utility.generate_goals(bb, self.planner)
            st.goals_tick = bb.tick
            st.goals_dirty = False
        return bool(st.goals)


class SelectGoal(_BBNode, Action):
    def run(self, ctx):
        bb, st = self.bb, self.bb.strategy
        goal = self.utility.select_goal(st.goals, st.goal, bb)
        if goal is None:
            bb.set_goal(None)
            st.goals_dirty = True
            return Status.FAILURE
        bb.set_goal(goal)
        return Status.SUCCESS


class IsGoalType(_BBNode, Condition):
    def __init__(self, bb, gtype):
        super().__init__(bb)
        self.gtype = gtype

    def check(self, ctx):
        g = self.bb.strategy.goal
        return g is not None and g.type == self.gtype


# ------------------------------------------------------------------ navegação
class NeedsReplan(_BBNode, Condition):
    def check(self, ctx):
        bb, st = self.bb, self.bb.strategy
        goal = st.goal
        if goal is None:
            return False
        if st.needs_replan or not st.path or st.path_goal_key != goal.key:
            return True
        pos = bb.agent.pos
        if pos not in st.path:
            st.replan_reasons.append("off_route")
            return True
        nxt = self.planner.next_step(st.path, pos)
        if nxt is None:
            return True
        return bb.cost(nxt, nxt == st.path[-1]) is None


class PlanPath(_BBNode, Action):
    def run(self, ctx):
        bb, st = self.bb, self.bb.strategy
        goal = st.goal
        if goal.type != EXPLORE and goal.target not in bb.world.visited:
            st.path = None
            bb.request_replan("unknown_non_exploration_goal")
            return Status.FAILURE
        path = self.planner.find_path(bb.agent.pos, goal.target, bb)
        if path is None:
            bb.blacklist_goal(goal.key)
            bb.set_goal(None)
            return Status.FAILURE
        st.path = path
        st.path_cost = self.planner.path_cost(path, bb)
        st.path_goal_key = goal.key
        st.needs_replan = False
        st.replan_reasons.clear()
        return Status.SUCCESS


class HasNextStep(_BBNode, Condition):
    def check(self, ctx):
        st = self.bb.strategy
        return self.planner.next_step(st.path, self.bb.agent.pos) is not None


class ExecuteNextStep(_BBNode, Action):
    def run(self, ctx):
        bb, st = self.bb, self.bb.strategy
        pos = bb.agent.pos
        nxt = self.planner.next_step(st.path, pos)
        if nxt is None:
            bb.request_replan("no_next_step")
            return Status.FAILURE
        act = step_to_action(pos, bb.agent.direction, nxt, bb.cfg.prefer_backward)
        if act is None:
            bb.request_replan("bad_step")
            return Status.FAILURE
        bb.set_action(act, f"rota para {st.goal.type}@{st.goal.target}, próximo {nxt}")
        done = (nxt == st.path[-1] and act in ("andar", "andar_re"))
        return Status.SUCCESS if done else Status.RUNNING


# ------------------------------------------------------------------ coleta
class IsAtItem(_BBNode, Condition):
    def check(self, ctx):
        bb = self.bb
        g = bb.strategy.goal
        return (g is not None and g.type in (COLLECT, RECOVER)
                and g.target == bb.agent.pos and g.target in bb.items)


class IsTreasureAtCurrentPosition(_BBNode, Condition):
    def check(self, ctx):
        bb = self.bb
        pos = bb.agent.pos
        return (pos in bb.items and bb.items[pos].type == "treasure"
                and (COLLECT, pos) not in bb.strategy.blacklist)


class SelectCurrentTreasure(_BBNode, Action):
    def run(self, ctx):
        bb = self.bb
        pos = bb.agent.pos
        item = bb.items.get(pos)
        if item is None or item.type != "treasure":
            return Status.FAILURE
        goal = self.utility.item_goal(bb, pos, item, 0.0)
        if goal is None:
            return Status.FAILURE
        bb.set_goal(goal)
        return Status.SUCCESS


class CollectItem(_BBNode, Action):
    def run(self, ctx):
        bb = self.bb
        pos = bb.agent.pos
        item = bb.items.get(pos)
        if item is None:
            return Status.FAILURE
        item.attempts += 1
        if item.attempts > bb.cfg.max_collect_attempts:
            g = bb.strategy.goal
            bb.remove_item(pos)
            if g is not None:
                bb.blacklist_goal(g.key)
            return Status.FAILURE
        bb.set_action("pegar_powerup" if item.type == "powerup" else "pegar_ouro",
                      f"coletar {item.type}")
        return Status.SUCCESS


# ------------------------------------------------------------------ exploração
class FindFrontiers(_BBNode, Condition):
    def check(self, ctx):
        self.bb.strategy.frontiers = find_frontiers(self.bb)
        return bool(self.bb.strategy.frontiers)


class SelectFrontier(_BBNode, Action):
    def run(self, ctx):
        bb = self.bb
        dist, _ = self.planner.cost_map(bb.agent.pos, bb)
        best = None
        for u, anchors in bb.strategy.frontiers.items():
            if (EXPLORE, u) in bb.strategy.blacklist:
                continue
            reach = [dist[a] for a in anchors if a in dist]
            if reach:
                c = min(reach) + bb.cost(u, True)
                if best is None or c < best[0]:
                    best = (c, u)
        if best is None:
            return Status.FAILURE
        g = Goal(EXPLORE, best[1], path_cost=best[0], reason="fallback: fronteira mais próxima")
        self.utility.score(g)
        bb.set_goal(g)
        return Status.SUCCESS


# ------------------------------------------------------------------ neutros
class Idle(_BBNode, Action):
    def run(self, ctx):
        self.bb.set_action(ACTION_WAIT, "sem estado/vivo")
        return Status.SUCCESS


class SafeFallback(_BBNode, Action):
    def run(self, ctx):
        self.bb.set_action("virar_direita", "fallback: girar/observar")
        return Status.SUCCESS
