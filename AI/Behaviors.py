"""AI/Behaviors.py: monta a árvore concreta do agente.

ROOT: Selector (sem memória => emergências sempre preemptam)
  0. DEAD      : não vivo -> ação neutra
  1. SAFETY    : ameaça imediata -> atacar se vantajoso; senão fugir; senão (acuado) atacar
  2. BREEZE    : brisa -> retornar à posição anterior segura
  3. TREASURE  : coletar tesouro na posição atual
  4. CRITICAL  : energia crítica + powerup conhecido e alcançável -> navegar/coletar
  5. STRATEGIC : gerar objetivos -> selecionar (utilidade + histerese) -> executar
  6. FALLBACK  : fronteira mais próxima; senão ação segura
"""
from AI.BehaviorTree import BehaviorTree, Inverter, Selector, Sequence
from AI.Nodes import (AttackThreat, CanAttackSafely, CanEscape, CollectItem,
                      EscapeThreat, ExecuteNextStep, FindFrontiers, GenerateGoals,
                      HasKnownPowerup, HasTargetInLineOfSight, Idle, IsAlive,
                      IsAtItem, IsEnergyCritical, IsGoalType, IsImmediateDanger,
                      IsPowerupReachable, IsTreasureAtCurrentPosition, NeedsReplan,
                      IsBreezy, PlanPath, PursueTarget, RetreatFromBreeze,
                      SafeFallback, SelectBestPowerup, SelectCurrentTreasure,
                      SelectFrontier, SelectGoal)
from AI.Utility import COMBAT


def build_agent_tree(blackboard, utility, planner) -> BehaviorTree:
    bb, u, p = blackboard, utility, planner

    def go_to_goal(tag):
        return Selector(
            Sequence(IsAtItem(bb), CollectItem(bb), name=f"{tag}/collect"),
            Sequence(IsGoalType(bb, COMBAT), PursueTarget(bb), name=f"{tag}/combat"),
            Sequence(Selector(Inverter(NeedsReplan(bb, u, p)), PlanPath(bb, u, p),
                              name=f"{tag}/ensure_path"),
                     ExecuteNextStep(bb, u, p), name=f"{tag}/navigate"),
            name=f"{tag}/go_to_goal")

    dead = Sequence(Inverter(IsAlive(bb)), Idle(bb), name="DEAD")

    safety = Sequence(
        IsAlive(bb), IsImmediateDanger(bb),
        Selector(
            Sequence(CanAttackSafely(bb), AttackThreat(bb), name="attack"),
            Sequence(CanEscape(bb), EscapeThreat(bb), name="escape"),
            Sequence(HasTargetInLineOfSight(bb), AttackThreat(bb), name="cornered"),
            name="threat_response"),
        name="SAFETY")

    breeze = Sequence(IsBreezy(bb), RetreatFromBreeze(bb), name="BREEZE_RETREAT")

    treasure_here = Sequence(
        IsTreasureAtCurrentPosition(bb), SelectCurrentTreasure(bb, u),
        CollectItem(bb), name="TREASURE_HERE")

    critical = Sequence(
        IsEnergyCritical(bb), HasKnownPowerup(bb), IsPowerupReachable(bb, u, p),
        SelectBestPowerup(bb, u, p), go_to_goal("critical"),
        name="CRITICAL_RECOVERY")

    strategic = Sequence(
        GenerateGoals(bb, u, p), SelectGoal(bb, u, p), go_to_goal("strategic"),
        name="STRATEGIC_EXECUTION")

    fallback = Selector(
        Sequence(FindFrontiers(bb), SelectFrontier(bb, u, p), go_to_goal("fallback"),
                 name="fallback_frontier"),
        SafeFallback(bb), name="FALLBACK")

    return BehaviorTree(Selector(dead, safety, breeze, treasure_here, critical,
                                 strategic, fallback, name="ROOT"))
