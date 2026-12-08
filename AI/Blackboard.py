"""AI/Blackboard.py: estado atual + memória persistente da partida.

Dados transitórios (observations, eventos) são separados do conhecimento
persistente (world, items). `clear_transient_observations` nunca toca no mapa.
"""
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from AI.Config import Config
from AI.Geometry import DIRECTIONS, Pos, add, direction_vector

UNKNOWN, FREE, BLOCKED, SUSPECT, HAZARD = "unknown", "free", "blocked", "suspect", "hazard"
MOVE_ACTIONS = ("andar", "andar_re")
DEAD_STATES = ("dead", "gameover")


@dataclass
class CellInfo:
    state: str = UNKNOWN
    confidence: float = 0.0
    source: str = ""            # origem da evidência
    turn: int = 0               # momento da evidência
    expires: Optional[int] = None
    kind: str = "pit"           # para HAZARD: pit | teleport


@dataclass
class ItemInfo:
    type: str                   # treasure | powerup | poison
    value: Optional[float] = None
    turn: int = 0
    attempts: int = 0


@dataclass
class AgentState:
    x: int = 0
    y: int = 0
    direction: str = "north"
    state: str = "ready"
    score: int = 0
    energy: int = 0
    known: bool = False         # já recebeu ao menos um status
    alive: bool = False

    @property
    def pos(self) -> Optional[Pos]:
        return (self.x, self.y) if self.known else None


@dataclass
class Sight:
    distance: int
    direction: str
    origin: Pos
    target: Pos                 # origin + direction * distance
    turn: int


@dataclass
class Event:
    type: str
    turn: int
    details: Any = None


@dataclass
class WorldMemory:
    cells: Dict[Pos, CellInfo] = field(default_factory=dict)
    visited: Set[Pos] = field(default_factory=set)
    pit_clues: Set[Pos] = field(default_factory=set)       # posições onde houve breeze
    tele_clues: Set[Pos] = field(default_factory=set)      # posições onde houve flash
    no_pit: Set[Pos] = field(default_factory=set)          # vizinhos de células sem breeze
    no_teleport: Set[Pos] = field(default_factory=set)
    suspicion: Dict[str, Dict[Pos, float]] = field(
        default_factory=lambda: {"pit": {}, "teleport": {}})
    confirmed_pits: Set[Pos] = field(default_factory=set)
    confirmed_teleporters: Set[Pos] = field(default_factory=set)
    light_hints: Set[Pos] = field(default_factory=set)     # weakLight (ambíguo)
    sensor_log: Dict[Pos, List[str]] = field(default_factory=dict)
    version: int = 0


@dataclass
class CombatMemory:
    sight: Optional[Sight] = None
    steps_turn: int = -999
    last_enemy_turn: int = -999
    last_sight: Optional[Sight] = None
    last_damage_turn: int = -999
    last_hit_turn: int = -999
    hits_on_target: int = 0
    damage_events: int = 0
    events: List[Event] = field(default_factory=list)      # pendentes (consumidos por ciclo)


@dataclass
class StrategyState:
    goal: Any = None
    goals: List[Any] = field(default_factory=list)
    goals_dirty: bool = True
    goals_tick: int = -999
    path: Optional[List[Pos]] = None
    path_cost: float = 0.0
    path_goal_key: Any = None
    needs_replan: bool = False
    replan_reasons: List[str] = field(default_factory=list)
    blacklist: Dict[Any, int] = field(default_factory=dict)
    frontiers: Dict[Pos, List[Pos]] = field(default_factory=dict)
    reachable_powerups: List[Any] = field(default_factory=list)
    threat: Optional[dict] = None
    escape_step: Optional[Pos] = None
    action: Optional[str] = None
    reason: str = ""
    last_report: List[str] = field(default_factory=list)
    fallback_count: int = 0


class Blackboard:
    def __init__(self, config: Optional[Config] = None):
        self.cfg = config or Config()
        self.reset()

    # ------------------------------------------------------------------ ciclo de vida
    def reset(self):
        """Nova partida: apaga TODA a memória."""
        self.tick = 0
        self.agent = AgentState()
        self.observations: List[str] = []
        self.world = WorldMemory()
        self.items: Dict[Pos, ItemInfo] = {}
        self.combat = CombatMemory()
        self.strategy = StrategyState()
        self.event_history = deque(maxlen=100)
        self.last_action: Optional[str] = None
        self.last_action_pos: Optional[Pos] = None
        self.last_action_dir: Optional[str] = None
        self._move_checked = True
        self.stuck_count = 0

    def begin_decision(self) -> int:
        self.tick += 1
        self.prune()
        return self.tick

    def prune(self):
        for pos in [p for p, c in self.world.cells.items()
                    if c.expires is not None and self.tick > c.expires]:
            del self.world.cells[pos]
            self.world.version += 1
            self.strategy.goals_dirty = True
            self.request_replan("temp_block_expired")
        st = self.strategy
        for key in [k for k, t in st.blacklist.items() if self.tick > t]:
            del st.blacklist[key]
        if self.tick - self.combat.last_enemy_turn > 3 * self.cfg.enemy_memory_ticks:
            self.combat.hits_on_target = 0

    def note_action(self, action: str):
        self.last_action = action
        self.last_action_pos = self.agent.pos
        self.last_action_dir = self.agent.direction
        self._move_checked = False

    def consume_events(self):
        """Limpa eventos transitórios já processados (o histórico permanece)."""
        self.combat.events.clear()

    # ------------------------------------------------------------------ geometria/mapa
    def in_bounds(self, pos: Pos) -> bool:
        w, h = self.cfg.map_width, self.cfg.map_height
        if w is not None and not (0 <= pos[0] < w):
            return False
        if h is not None and not (0 <= pos[1] < h):
            return False
        return True

    def neighbors(self, pos: Pos) -> List[Pos]:
        out = []
        for vec in DIRECTIONS.values():
            n = add(pos, vec)
            if self.in_bounds(n):
                out.append(n)
        return out

    def _live_cell(self, pos: Pos) -> Optional[CellInfo]:
        c = self.world.cells.get(pos)
        if c is not None and c.expires is not None and self.tick > c.expires:
            del self.world.cells[pos]
            self.world.version += 1
            return None
        return c

    def _is_blocked(self, pos: Pos) -> bool:
        c = self._live_cell(pos)
        return c is not None and c.state == BLOCKED

    def get_cell(self, pos: Pos) -> CellInfo:
        w = self.world
        live = self._live_cell(pos)
        if live is not None and live.state == BLOCKED:
            return live
        pit = w.suspicion["pit"].get(pos, 0.0)
        tele = w.suspicion["teleport"].get(pos, 0.0)
        if (pos in w.confirmed_pits or pos in w.confirmed_teleporters
                or pit >= 1.0 or tele >= 1.0):
            kind = "teleport" if (pos in w.confirmed_teleporters or tele >= 1.0) else "pit"
            return CellInfo(HAZARD, 1.0, "inference", self.tick, kind=kind)
        if live is not None:
            return live
        conf = max(pit, tele)
        if conf > 0:
            return CellInfo(SUSPECT, conf, "sensor_clue", self.tick,
                            kind="pit" if pit >= tele else "teleport")
        return CellInfo(UNKNOWN)

    def cost(self, pos: Pos, is_goal: bool = False) -> Optional[float]:
        """Custo de entrar em `pos`; None = intransitável. Usado pelo Planner.

        Desconhecida só é transitável como DESTINO (exploração deliberada).
        """
        if not self.in_bounds(pos):
            return None
        w, cfg = self.world, self.cfg
        if self._is_blocked(pos):
            return None
        pit = w.suspicion["pit"].get(pos, 0.0)
        tele = w.suspicion["teleport"].get(pos, 0.0)
        if (pit >= 1.0 or tele >= 1.0 or pos in w.confirmed_pits
                or pos in w.confirmed_teleporters):
            return None
        known = pos in w.visited
        if not known and not is_goal:
            return None
        c = 1.0
        if not known:
            c += cfg.unknown_entry_penalty
        c += cfg.pit_penalty * pit + cfg.teleport_penalty * tele
        item = self.items.get(pos)
        if item is not None and item.type == "poison":
            c += cfg.poison_penalty
        return c

    # ------------------------------------------------------------------ atualização do agente
    def update_agent_status(self, x, y, direction, state, score, energy):
        a = self.agent
        prev = a.pos
        a.x, a.y = int(x), int(y)
        a.direction = str(direction).lower()
        a.state = str(state)
        a.score, a.energy = int(score), int(energy)
        a.known = True
        a.alive = a.energy > 0 and a.state.lower() not in DEAD_STATES
        pos = a.pos

        if prev is not None and prev != pos:
            if abs(pos[0] - prev[0]) + abs(pos[1] - prev[1]) > 1:
                self._on_teleport(prev)
            else:
                self.stuck_count = 0
            self._move_checked = True
        elif (prev is not None and not self._move_checked
              and self.last_action in MOVE_ACTIONS and self.last_action_pos == pos):
            self._move_checked = True
            self.stuck_count += 1
            if self.stuck_count >= 2:
                self.request_replan("no_movement")
            if self.stuck_count >= self.cfg.stuck_limit:
                vec = direction_vector(self.last_action_dir)
                if self.last_action == "andar_re":
                    vec = (-vec[0], -vec[1])
                self.update_cell(add(pos, vec), CellInfo(
                    BLOCKED, 0.6, "stuck", self.tick,
                    expires=self.tick + self.cfg.temp_block_ticks))
                self.stuck_count = 0
        self.mark_visited(pos)

    def _on_teleport(self, prev: Pos):
        self.request_replan("teleport")
        self.combat.sight = None
        self.strategy.path = None
        self.strategy.goals_dirty = True
        self.stuck_count = 0
        if self.last_action == "andar" and self.last_action_pos == prev:
            cell = add(prev, direction_vector(self.last_action_dir))
            self.world.confirmed_teleporters.add(cell)
            self._recompute_suspicion()

    def mark_visited(self, position: Pos):
        w = self.world
        if position in w.visited:
            return
        w.visited.add(position)
        w.cells[position] = CellInfo(FREE, 1.0, "visited", self.tick)
        self.strategy.goals_dirty = True
        self._recompute_suspicion()

    def update_cell(self, position: Pos, cell_info: CellInfo):
        w = self.world
        if cell_info.state == BLOCKED:
            w.cells[position] = cell_info
            self.items.pop(position, None)
        elif cell_info.state == HAZARD:
            (w.confirmed_teleporters if cell_info.kind == "teleport"
             else w.confirmed_pits).add(position)
        elif cell_info.state == FREE:
            w.cells[position] = cell_info
        else:
            return
        self.strategy.goals_dirty = True
        self._recompute_suspicion()

    # ------------------------------------------------------------------ itens
    def add_item(self, position: Pos, item_type: str, value=None):
        it = self.items.get(position)
        if it is not None and it.type == item_type:
            it.turn = self.tick
            if value is not None:
                it.value = value
            return
        self.items[position] = ItemInfo(item_type, value, self.tick)
        self.world.version += 1
        self.strategy.goals_dirty = True

    def remove_item(self, position: Pos):
        if self.items.pop(position, None) is not None:
            self.world.version += 1
            self.strategy.goals_dirty = True

    def treasures(self) -> Dict[Pos, ItemInfo]:
        return {p: i for p, i in self.items.items() if i.type == "treasure"}

    def powerups(self) -> Dict[Pos, ItemInfo]:
        return {p: i for p, i in self.items.items() if i.type == "powerup"}

    # ------------------------------------------------------------------ observações/eventos
    def replace_observations(self, observations, partial: bool = False):
        """Substitui o snapshot sensorial (ou acrescenta, se partial=True)."""
        obs = [str(o).strip() for o in (observations or []) if str(o).strip()]
        if partial:
            self.observations = list(dict.fromkeys(self.observations + obs))
        else:
            self.observations = list(dict.fromkeys(obs))
            self.combat.sight = None
        self._interpret(obs, full=not partial)

    def clear_transient_observations(self):
        """Apaga só o transitório; mapa, itens e histórico permanecem."""
        self.observations = []
        self.combat.sight = None

    def register_event(self, event_type: str, details=None):
        ev = Event(event_type, self.tick, details)
        self.combat.events.append(ev)
        self.event_history.append(ev)
        if event_type == "hit":
            self.combat.hits_on_target += 1
            self.combat.last_hit_turn = self.tick
        elif event_type == "damage":
            self.combat.last_damage_turn = self.tick
            self.combat.damage_events += 1

    def request_replan(self, reason: str):
        st = self.strategy
        st.needs_replan = True
        st.replan_reasons.append(reason)
        del st.replan_reasons[:-self.cfg.max_replan_reasons]

    def set_goal(self, goal):
        st = self.strategy
        old_key = st.goal.key if st.goal is not None else None
        new_key = goal.key if goal is not None else None
        st.goal = goal
        if old_key != new_key:
            st.path = None
            st.needs_replan = True

    def blacklist_goal(self, key):
        self.strategy.blacklist[key] = self.tick + self.cfg.blacklist_ticks
        self.strategy.goals_dirty = True

    def set_action(self, action: str, reason: str = ""):
        self.strategy.action = action
        self.strategy.reason = reason

    # ------------------------------------------------------------------ interpretação dos sensores
    def _interpret(self, obs: List[str], full: bool):
        pos = self.agent.pos
        if pos is None:
            return
        w = self.world
        if full:
            w.sensor_log[pos] = list(obs)
        for s in obs:
            if s == "blocked":
                self._on_blocked()
            elif s == "steps":
                self.combat.steps_turn = self.tick     # só indício de proximidade
            elif s == "breeze":
                w.pit_clues.add(pos)
            elif s == "flash":
                w.tele_clues.add(pos)
            elif s == "blueLight":
                self.add_item(pos, "treasure")
            elif s == "redLight":
                self.add_item(pos, "powerup")
            elif s == "greenLight":
                self.add_item(pos, "poison")
            elif s == "weakLight":
                w.light_hints.add(pos)                 # ambíguo: sem inferir tipo
            elif s.startswith("enemy#"):
                try:
                    n = int(s.split("#", 1)[1])
                except ValueError:
                    continue
                d = self.agent.direction
                sight = Sight(n, d, pos, add(pos, direction_vector(d), n), self.tick)
                self.combat.sight = sight
                self.combat.last_sight = sight
                self.combat.last_enemy_turn = self.tick
        if full:
            if "breeze" not in obs:
                w.no_pit.update(self.neighbors(pos))
            if "flash" not in obs:
                w.no_teleport.update(self.neighbors(pos))
            for itype, light in (("treasure", "blueLight"), ("powerup", "redLight"),
                                 ("poison", "greenLight")):
                it = self.items.get(pos)
                if it is not None and it.type == itype and light not in obs:
                    self.remove_item(pos)              # coletado/sumiu
        self._recompute_suspicion()

    def _on_blocked(self):
        if self.last_action not in MOVE_ACTIONS or self.last_action_pos != self.agent.pos:
            return
        vec = direction_vector(self.last_action_dir)
        if self.last_action == "andar_re":
            vec = (-vec[0], -vec[1])
        target = add(self.agent.pos, vec)
        self.update_cell(target, CellInfo(BLOCKED, 1.0, "blocked_sensor", self.tick))
        self.request_replan("blocked")

    def _recompute_suspicion(self):
        """Indícios (breeze/flash) viram candidatos com confiança, NUNCA vizinhos confirmados.

        Só há confirmação quando resta um único candidato possível.
        """
        w = self.world
        for kind, clues, safe in (("pit", w.pit_clues, w.no_pit),
                                  ("teleport", w.tele_clues, w.no_teleport)):
            sus: Dict[Pos, float] = {}
            for clue in clues:
                cands = [n for n in self.neighbors(clue)
                         if n not in w.visited and not self._is_blocked(n) and n not in safe]
                if not cands:
                    continue
                conf = 1.0 / len(cands)
                if len(cands) == 1 and not self.cfg.infer_confirmed_from_clues:
                    conf = 0.99
                for c in cands:
                    sus[c] = max(sus.get(c, 0.0), conf)
            w.suspicion[kind] = sus
        w.version += 1
        self.strategy.goals_dirty = True
