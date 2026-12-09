#!/usr/bin/env python

"""GameAI.py: INF1771 GameAI File - Where Decisions are made."""
#############################################################
#Copyright 2020 Augusto Baffa
#
#Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
#
#The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
#
#THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#
#############################################################
__author__      = "Augusto Baffa"
__copyright__   = "Copyright 2020, Rio de janeiro, Brazil"
__license__ = "GPL"
__version__ = "1.0.0"
__email__ = "abaffa@inf.puc-rio.br"
#############################################################

from typing import List

from Map.Position import Position
from AI.Behaviors import build_agent_tree
from AI.Blackboard import Blackboard
from AI.Config import Config
from AI.Nodes import ACTION_WAIT
from AI.Planner import AStarPlanner
from AI.Utility import UtilitySelector

# Ações abstratas reconhecidas por Bot.sendDecision (+ ação neutra ACTION_WAIT)
VALID_ACTIONS = ("virar_direita", "virar_esquerda", "andar", "atacar",
                 "pegar_ouro", "pegar_anel", "pegar_powerup", "andar_re")
NEUTRAL_ACTION = ACTION_WAIT   # "aguardar": o Bot NÃO envia comando algum


# <summary>
# Game AI: fachada entre o Bot e os módulos de IA
# (Blackboard + Behavior Tree + Utility + A*)
# </summary>
class GameAI():

    def __init__(self, config: Config = None, debug: bool = False):
        self.debug = debug
        self.blackboard = Blackboard(config)
        self.planner = AStarPlanner()
        self.utility = UtilitySelector(self.blackboard.cfg)
        self.tree = build_agent_tree(self.blackboard, self.utility, self.planner)

        # Estado espelhado (compatibilidade com o código original). Tudo por instância.
        self.player = Position()
        self.state = "ready"
        self.dir = "north"
        self.score = 0
        self.energy = 0

    # <summary>
    # Nova partida: descarta a memória da anterior
    # </summary>
    def NewGame(self):
        self.blackboard.reset()
        self.tree.root.reset()

    def SetGameTime(self, seconds: int):
        self.blackboard.game_time_seconds = max(0, int(seconds))

    # <summary>
    # Refresh player status
    # </summary>
    def SetStatus(self, x: int, y: int, dir: str, state: str, score: int, energy: int):
        self.blackboard.update_agent_status(x, y, dir, state, score, energy)
        self.SetPlayerPosition(x, y)
        self.dir = dir.lower()
        self.state = state
        self.score = score
        self.energy = energy

    # <summary>
    # Get list of observable adjacent positions
    # </summary>
    def GetCurrentObservableAdjacentPositions(self) -> List[Position]:
        return self.GetObservableAdjacentPositions(self.player)

    def GetObservableAdjacentPositions(self, pos):
        ret = []

        ret.append(Position(pos.x - 1, pos.y))
        ret.append(Position(pos.x + 1, pos.y))
        ret.append(Position(pos.x, pos.y - 1))
        ret.append(Position(pos.x, pos.y + 1))

        return ret

    # <summary>
    # Get list of all adjacent positions (including diagonal)
    # </summary>
    def GetAllAdjacentPositions(self):

        ret = []

        ret.append(Position(self.player.x - 1, self.player.y - 1))
        ret.append(Position(self.player.x, self.player.y - 1))
        ret.append(Position(self.player.x + 1, self.player.y - 1))

        ret.append(Position(self.player.x - 1, self.player.y))
        ret.append(Position(self.player.x + 1, self.player.y))

        ret.append(Position(self.player.x - 1, self.player.y + 1))
        ret.append(Position(self.player.x, self.player.y + 1))
        ret.append(Position(self.player.x + 1, self.player.y + 1))

        return ret

    def NextPositionAhead(self, steps):
        ret = None
        if self.dir == "north":
            ret = Position(self.player.x, self.player.y - steps)
        elif self.dir == "east":
            ret = Position(self.player.x + steps, self.player.y)
        elif self.dir == "south":
            ret = Position(self.player.x, self.player.y + steps)
        elif self.dir == "west":
            ret = Position(self.player.x - steps, self.player.y)
        return ret

    # <summary>
    # Get next forward position
    # </summary>
    def NextPosition(self) -> Position:
        return self.NextPositionAhead(1)

    # <summary>
    # Player position
    # </summary>
    def GetPlayerPosition(self):
        return Position(self.player.x, self.player.y)

    # <summary>
    # Set player position (espelha no Blackboard sem registrar histórico)
    # </summary>
    def SetPlayerPosition(self, x: int, y: int):
        self.player.x = x
        self.player.y = y
        self.blackboard.agent.x = x
        self.blackboard.agent.y = y

    # <summary>
    # Snapshot sensorial completo: SUBSTITUI o anterior (memória do mapa permanece)
    # </summary>
    def SetObservations(self, observations):
        self.blackboard.replace_observations(list(observations or []))

    # <summary>
    # Wrapper legado: ACRESCENTA observações parciais ao snapshot atual
    # </summary>
    def GetObservations(self, o):
        self.blackboard.replace_observations(list(o or []), partial=True)

    # <summary>
    # Wrapper legado: limpa só o transitório do ciclo (nunca o mapa/itens)
    # </summary>
    def GetObservationsClean(self):
        self.blackboard.clear_transient_observations()

    # <summary>
    # Eventos pontuais do servidor: "hit" (acertei) e "damage" (levei dano)
    # </summary>
    def RegisterEvent(self, event_type: str, details=None):
        self.blackboard.register_event(event_type, details)

    # <summary>
    # Get Decision: avalia a árvore UMA vez e devolve uma ação abstrata
    # </summary>
    # <returns>string reconhecida por Bot.sendDecision (ou NEUTRAL_ACTION)</returns>
    def GetDecision(self) -> str:
        bb = self.blackboard
        if not bb.agent.known:
            return NEUTRAL_ACTION

        bb.begin_decision()
        bb.strategy.action = None
        bb.strategy.reason = ""
        self.tree.tick(bb)
        action = bb.strategy.action
        bb.consume_events()

        if action not in VALID_ACTIONS and action != NEUTRAL_ACTION:
            action = NEUTRAL_ACTION
        bb.note_action(action)
        if self.debug:
            print("[AI] t=%d pos=%s dir=%s e=%s -> %s | %s" % (
                bb.tick, bb.agent.pos, bb.agent.direction, bb.agent.energy,
                action, bb.strategy.reason))
        return action
