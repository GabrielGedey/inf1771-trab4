"""AI/Config.py: parâmetros experimentais do agente.

Todos os valores abaixo são PREMISSAS/HIPÓTESES de calibração, não fatos do
protocolo (ver seção 11 da especificação). Ajuste-os com métricas de partidas.
"""
from dataclasses import dataclass


@dataclass
class Config:
    # --- mapa (confirmar com o servidor; se errado o bot se autocorrige via "blocked") ---
    map_width: int = 59          # None desativa a checagem de limites
    map_height: int = 34

    # --- energia / combate ---
    max_energy: int = 100
    energy_critical: int = 30    # abaixo disso: ramo de recuperação crítica (prioridade fixa)
    shot_damage: int = 20        # dano estimado por tiro
    enemy_energy_estimate: int = 100
    combat_min_energy: int = 40  # energia mínima para considerar combate vantajoso
    combat_margin: int = 0       # (tiros p/ nos matarem) - (tiros p/ matarmos) >= margem
    shoot_range: int = 6
    danger_range: int = 4        # inimigo à vista dentro desse alcance = emergência
    enemy_memory_ticks: int = 5
    damage_ttl: int = 2          # ciclos em que "damage" conta como ameaça imediata
    steps_ttl: int = 5

    # --- navegação ---
    pit_penalty: float = 40.0        # custo extra * confiança de poço
    teleport_penalty: float = 8.0
    poison_penalty: float = 10.0
    unknown_entry_penalty: float = 3.0   # custo extra ao entrar em célula desconhecida (só como destino)
    prefer_backward: bool = False        # andar_re só é usado se True (semântica não confirmada)
    infer_confirmed_from_clues: bool = True  # breeze/flash com 1 único candidato => confirmado
    stuck_limit: int = 3
    temp_block_ticks: int = 30
    max_replan_reasons: int = 10

    # --- utilidade: utility = wr*reward - wd*path_cost - wp*risk + we*benefit ---
    w_reward: float = 1.0
    w_distance: float = 1.0
    w_risk: float = 1.0
    w_benefit: float = 1.0
    collect_reward: float = 1.0
    treasure_reference_value: float = 100.0
    recover_reward: float = 0.4
    explore_reward: float = 0.4
    exploration_early_bonus: float = 0.4
    exploration_decay_seconds: int = 300
    combat_reward: float = 0.9
    goal_switch_margin: float = 0.10     # histerese
    goal_reeval_ticks: int = 8
    blacklist_ticks: int = 40
    max_collect_attempts: int = 3
