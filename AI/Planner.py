"""AI/Planner.py: A* sobre o mapa conhecido. O Planner escolhe o caminho; o Utility, o destino.

`world_map` é qualquer objeto com:
    cost(pos, is_goal=False) -> Optional[float]   (None = intransitável; custo >= 1)
    neighbors(pos) -> iterável de posições
Como todo custo é >= 1, a heurística Manhattan é admissível.
"""
import heapq
from itertools import count
from typing import Dict, List, Optional, Tuple

from AI.Geometry import Pos, manhattan, step_to_action as _step_to_action


class AStarPlanner:
    def find_path(self, start: Pos, goal: Pos, world_map,
                  max_expansions: int = 20000) -> Optional[List[Pos]]:
        if start == goal:
            return [start]
        tie = count()
        g: Dict[Pos, float] = {start: 0.0}
        came: Dict[Pos, Pos] = {}
        heap: List[Tuple[float, int, int, Pos]] = [
            (manhattan(start, goal), manhattan(start, goal), next(tie), start)]
        closed = set()
        expansions = 0
        while heap:
            _, _, _, cur = heapq.heappop(heap)
            if cur == goal:
                return self._reconstruct(came, cur)
            if cur in closed:
                continue
            closed.add(cur)
            expansions += 1
            if expansions > max_expansions:
                return None
            for nb in world_map.neighbors(cur):
                if nb in closed:
                    continue
                c = world_map.cost(nb, nb == goal)
                if c is None:
                    continue
                ng = g[cur] + c
                if ng < g.get(nb, float("inf")):
                    g[nb] = ng
                    came[nb] = cur
                    h = manhattan(nb, goal)
                    heapq.heappush(heap, (ng + h, h, next(tie), nb))
        return None

    def cost_map(self, start: Pos, world_map, max_cost: Optional[float] = None):
        """Dijkstra (A* com h=0) a partir de `start` apenas por células conhecidas.

        Retorna (dist, came): usado pelo Utility para ranquear muitos candidatos de uma vez.
        """
        tie = count()
        dist: Dict[Pos, float] = {start: 0.0}
        came: Dict[Pos, Pos] = {}
        heap = [(0.0, next(tie), start)]
        done = set()
        while heap:
            d, _, cur = heapq.heappop(heap)
            if cur in done:
                continue
            done.add(cur)
            for nb in world_map.neighbors(cur):
                if nb in done:
                    continue
                c = world_map.cost(nb, False)
                if c is None:
                    continue
                nd = d + c
                if max_cost is not None and nd > max_cost:
                    continue
                if nd < dist.get(nb, float("inf")):
                    dist[nb] = nd
                    came[nb] = cur
                    heapq.heappush(heap, (nd, next(tie), nb))
        return dist, came

    def path_cost(self, path: Optional[List[Pos]], world_map) -> float:
        if not path:
            return float("inf")
        total = 0.0
        for i, p in enumerate(path[1:], 1):
            c = world_map.cost(p, i == len(path) - 1)
            if c is None:
                return float("inf")
            total += c
        return total

    def next_step(self, path: Optional[List[Pos]], current: Pos) -> Optional[Pos]:
        """Próxima posição do caminho; None se fora da rota ou sem passo restante."""
        if not path or current not in path:
            return None
        i = path.index(current)
        return path[i + 1] if i + 1 < len(path) else None

    @staticmethod
    def step_to_action(current: Pos, direction: str, nxt: Pos,
                       prefer_backward: bool = False) -> Optional[str]:
        return _step_to_action(current, direction, nxt, prefer_backward)

    @staticmethod
    def _reconstruct(came, node) -> List[Pos]:
        path = [node]
        while node in came:
            node = came[node]
            path.append(node)
        path.reverse()
        return path
