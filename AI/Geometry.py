"""AI/Geometry.py: convenções de coordenadas usadas por todos os módulos.

Convenção (igual à do GameAI original): posição = tupla (x, y);
north = y-1, south = y+1, east = x+1, west = x-1.
"""
from typing import Optional, Tuple

Pos = Tuple[int, int]

DIRECTIONS = {
    "north": (0, -1),
    "east": (1, 0),
    "south": (0, 1),
    "west": (-1, 0),
}
CLOCKWISE = ["north", "east", "south", "west"]
VEC_TO_DIR = {v: k for k, v in DIRECTIONS.items()}


def add(p: Pos, vec, n: int = 1) -> Pos:
    return (p[0] + vec[0] * n, p[1] + vec[1] * n)


def manhattan(a: Pos, b: Pos) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def direction_vector(name: str):
    return DIRECTIONS.get((name or "").lower(), (0, 0))


def step_to_action(current: Pos, direction: str, nxt: Pos,
                   prefer_backward: bool = False) -> Optional[str]:
    """Converte um passo do caminho em comando relativo ao jogador."""
    vec = (nxt[0] - current[0], nxt[1] - current[1])
    desired = VEC_TO_DIR.get(vec)
    direction = (direction or "").lower()
    if desired is None or direction not in CLOCKWISE:
        return None
    if desired == direction:
        return "andar"
    diff = (CLOCKWISE.index(desired) - CLOCKWISE.index(direction)) % 4
    if diff == 1:
        return "virar_direita"
    if diff == 3:
        return "virar_esquerda"
    return "andar_re" if prefer_backward else "virar_direita"
