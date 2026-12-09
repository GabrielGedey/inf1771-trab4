#!/usr/bin/env python

"""Bot.py: INF1771 Bot Class."""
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

from threading import Timer, RLock, Thread
from GameAI import GameAI
import Socket.HandleClient
from Socket.HandleClient import HandleClient
from dto.PlayerInfo import PlayerInfo
from dto.ScoreBoard import ScoreBoard
import time
import datetime
import re

# Ciclo de decisão (um snapshot -> no máximo uma ação)
READY_FOR_OBSERVATION = "READY_FOR_OBSERVATION"      # aguardando status + observações
DECISION_PENDING = "DECISION_PENDING"                # snapshot completo, ainda não decidido
WAITING_FOR_SERVER_UPDATE = "WAITING_FOR_SERVER_UPDATE"  # ação enviada, aguardando novo snapshot


# <summary>
# Bot Class: camada de transporte/protocolo. Não calcula rotas nem conhece a árvore.
# </summary>
class Bot():

    host = "atari.icad.puc-rio.br" # SERVER
    port = 8888

    thread_interval = 0.1 # USE BETWEEN 0.1 and 1 (0.1 real setting, 1 debug settings and makes the bot slower)
    response_timeout = 2.0 # segundos sem resposta do servidor antes de repetir as consultas

    # <summary>
    # Bot Constructor
    # </summary>
    def __init__(self, name, botcolor):
        self.name = name
        self.botcolor = botcolor

        # Coleções mutáveis por instância (não compartilhadas via atributo de classe)
        self.playerList = {}   # {id: PlayerInfo}
        self.shotList = []
        self.scoreList = []
        self.msg = []

        self.time = 0
        self.gameStatus = ""
        self.sscoreList = ""
        self.msgSeconds = 0
        self.gamestatus_interval = 0
        self.sayHello = 0
        self.running = True
        self.timer1 = None

        self._lock = RLock()
        self._cycle_state = READY_FOR_OBSERVATION
        self._pending_status = None
        self._pending_obs = None
        self._wait_started = time.monotonic()
        self._reconnecting = False

        self.client = HandleClient()
        self.gameAi = GameAI()

        self.client.append_cmd_handler(self.ReceiveCommand)
        self.client.append_chg_handler(self.SocketStatusChange)

        while(not self.client.connect(self.host, self.port)):
            print("Connection failed... Trying to connect in 5 seconds...")
            time.sleep(5)

        self._schedule()

    # <summary>
    # Agenda o próximo tick (único ponto que cria Timers)
    # </summary>
    def _schedule(self):
        if self.running:
            self.timer1 = Timer(self.thread_interval, self.timer1_Tick)
            self.timer1.daemon = True
            self.timer1.start()

    # <summary>
    # Encerramento gracioso: cancela o timer e impede reconexões
    # </summary>
    def stop(self):
        self.running = False
        if self.timer1 is not None:
            self.timer1.cancel()
        disconnect = getattr(self.client, "disconnect", None)
        if callable(disconnect):
            try:
                disconnect()
            except Exception as ex:
                print(ex)

    def convertFromString(self, c):

        p = re.split(',|]', c)

        A = int(p[0][(p[0].find('=') + 1):])
        R = int(p[1][(p[1].find('=') + 1):])
        G = int(p[2][(p[2].find('=') + 1):])
        B = int(p[3][(p[3].find('=') + 1):])

        return (R, G, B)

    # ------------------------------------------------------------------
    # Ciclo status + observações -> decisão
    # ------------------------------------------------------------------
    def _request_updates(self):
        """Pede status e observações e passa a aguardar a resposta."""
        with self._lock:
            self._pending_status = None
            self._pending_obs = None
            self._cycle_state = WAITING_FOR_SERVER_UPDATE
            self._wait_started = time.monotonic()
        self.client.sendRequestUserStatus()
        self.client.sendRequestObservation()

    def _try_commit_snapshot(self):
        """Aplica status e observações juntos (nessa ordem) quando ambos chegaram."""
        with self._lock:
            if self._pending_status is None or self._pending_obs is None:
                return
            status, obs = self._pending_status, self._pending_obs
            self._pending_status = None
            self._pending_obs = None
            self.gameAi.SetStatus(*status)
            self.gameAi.SetObservations(obs)
            self._cycle_state = DECISION_PENDING

    # <summary>
    # Receive Command From TCP Client
    # </summary>
    # <param name="cmd">list: cmd[0] = tipo da mensagem; demais = argumentos</param>
    def ReceiveCommand(self, cmd):

        if len(cmd) > 0:
            try:

                ######################################################

                if cmd[0] ==  "o":
                    obs = []
                    if len(cmd) > 1 and cmd[1].strip() != "":
                        obs = [x.strip() for x in cmd[1].split(',') if x.strip() != ""]
                    with self._lock:
                        self._pending_obs = obs   # lista vazia = "sem observações"
                    self._try_commit_snapshot()

                ######################################################

                elif cmd[0] ==  "s":
                    if len(cmd) >= 7:
                        status = (int(cmd[1]),
                                  int(cmd[2]),
                                  cmd[3],
                                  cmd[4],
                                  int(cmd[5]),
                                  int(cmd[6]))
                        with self._lock:
                            self._pending_status = status
                        self._try_commit_snapshot()

                ######################################################

                elif cmd[0] == "player":
                    if len(cmd) == 8:
                        self.playerList[int(cmd[1])] = PlayerInfo(
                            int(cmd[1]),
                            cmd[2],
                            int(cmd[3]),
                            int(cmd[4]),
                            int(cmd[5]),
                            int(cmd[6]),
                            self.convertFromString(cmd[7]))

                ######################################################

                elif cmd[0] == "g":
                    if len(cmd) == 3:
                        new_status = cmd[1]
                        new_time = int(cmd[2])
                        changed = self.gameStatus != new_status
                        time_went_back = self.time > new_time

                        if changed:
                            self.playerList.clear()
                            print("New Game Status: " + new_status)

                        # Nova partida: descarta a memória da anterior
                        with self._lock:
                            if (changed and new_status == "Game") or time_went_back:
                                self.gameAi.NewGame()
                            self.gameAi.SetGameTime(new_time)

                        if changed or time_went_back:
                            self._request_updates()

                        self.gameStatus = new_status
                        self.time = new_time

                ######################################################

                elif cmd[0] == "u":
                    if len(cmd) > 1:
                        scores = []
                        for i in range(1, len(cmd)):

                            a = cmd[i].split('#')

                            if len(a) == 4:
                                scores.append(
                                    ScoreBoard(
                                    a[0],
                                    (a[1] == "connected"),
                                    int(a[2]),
                                    int(a[3]), (0, 0, 0)))

                            elif len(a) == 5:
                                scores.append(
                                    ScoreBoard(
                                    a[0],
                                    (a[1] == "connected"),
                                    int(a[2]),
                                    int(a[3]), self.convertFromString(a[4])))

                        self.scoreList = scores   # substitui (não acumula entradas antigas)

                        self.sscoreList = ""
                        for sb in self.scoreList:
                            self.sscoreList += sb.name + "\n"
                            self.sscoreList += ("connected" if sb.connected else "offline") + "\n"
                            self.sscoreList += str(sb.energy) + "\n"
                            self.sscoreList += str(sb.score) + "\n"
                            self.sscoreList += "---\n"

                        self.scoreList = []

                ######################################################

                elif cmd[0] == "notification":
                    if len(cmd) > 1:

                        if len(self.msg) == 0:
                            self.msgSeconds = 0

                        self.msg.append(cmd[1])

                ######################################################

                elif cmd[0] == "hello":
                    if len(cmd) > 1:

                        if len(self.msg) == 0:
                            self.msgSeconds = 0

                        self.msg.append(cmd[1] + " has entered the game!")

                ######################################################

                elif cmd[0] == "goodbye":
                    if len(cmd) > 1:

                        if len(self.msg) == 0:
                            self.msgSeconds = 0

                        self.msg.append(cmd[1] + " has left the game!")

                ######################################################

                elif cmd[0] == "changename":
                    if len(cmd) > 2:
                        if len(self.msg) == 0:
                            self.msgSeconds = 0

                        self.msg.append(cmd[1] + " is now known as " + cmd[2] + ".")

                ######################################################

                elif cmd[0] == "h":
                    if len(cmd) > 1:
                        with self._lock:
                            self.gameAi.RegisterEvent("hit", cmd[1])
                        self.msg.append("you hit " + cmd[1])

                ######################################################

                elif cmd[0] == "d":
                    if len(cmd) > 1:
                        with self._lock:
                            self.gameAi.RegisterEvent("damage", cmd[1])
                        self.msg.append(cmd[1] + " hit you")

                ######################################################

            except Exception as ex:
                print(ex)


    # <summary>
    # send a message to other users
    # </summary>
    # <param name="msg">message string</param>
    def sendMsg(self, msg):
        if len(msg.strip()) > 0:
            self.client.sendSay(msg)


    # <summary>
    # Get current game time as string
    # </summary>
    # <returns>current time as string</returns>
    def GetTime(self):
        return str(datetime.timedelta(seconds=self.time))


    # <summary>
    # Traduz a ação abstrata de GameAI para o comando do HandleClient.
    # "aguardar" (ação neutra) e valores desconhecidos NÃO enviam nada.
    # </summary>
    def sendDecision(self, decision):
        if decision == "virar_direita":
            self.client.sendTurnRight()
        elif decision == "virar_esquerda":
            self.client.sendTurnLeft()
        elif decision == "andar":
            self.client.sendForward()
        elif decision ==  "atacar":
            self.client.sendShoot()
        elif decision ==  "pegar_ouro":
            self.client.sendGetItem()
        elif decision == "pegar_anel":
            self.client.sendGetItem()
        elif decision == "pegar_powerup":
            self.client.sendGetItem()
        elif decision ==  "andar_re":
            self.client.sendBackward()
        elif decision == "aguardar" or not decision:
            pass
        else:
            print("Unknown decision: " + str(decision))

    # <summary>
    # Executa UMA decisão por snapshot; nunca decide duas vezes com os mesmos dados.
    # </summary>
    def DoDecision(self):

        with self._lock:
            state = self._cycle_state
            waited = time.monotonic() - self._wait_started

            if state == DECISION_PENDING:
                decision = self.gameAi.GetDecision()
                self._cycle_state = WAITING_FOR_SERVER_UPDATE
                self._wait_started = time.monotonic()
                self._pending_status = None
                self._pending_obs = None
                send = True
            else:
                decision = None
                send = False

        if send:
            self.sendDecision(decision)
            self.client.sendRequestUserStatus()
            self.client.sendRequestObservation()
        elif waited > self.response_timeout:
            # Sem resposta do servidor: repete as consultas (recuperação por timeout)
            self._request_updates()


    def _greet(self):
        if self.sayHello == 0:
            self.sayHello = 1
            self.client.sendName(self.name)
            if hasattr(self, 'botcolor'):
                self.client.sendRGB(self.botcolor[0],self.botcolor[1],self.botcolor[2])

    def timer1_Tick(self):

        try:
            if self.client.connected:
                self._greet()

                self.msgSeconds += self.thread_interval * 1000 # KEEP THIS AS IS - 1000 miliseconds = 1 second

                self.client.sendRequestGameStatus()

                if self.gameStatus == "Game":
                    self.DoDecision()

                elif self.msgSeconds >= 5000: # 5 SECONDS

                    print(self.gameStatus)
                    print(self.GetTime())
                    print("-----------------")
                    print(self.sscoreList)

                    self.client.sendRequestScoreboard()

                if self.msgSeconds  >= 5000: # 5 SECONDS

                    if len(self.msg) > 0:

                        for s in self.msg:
                            print(s)

                        self.msg.clear()

                    self.msgSeconds  = 0

        except Exception as ex:
            print(ex)

        finally:
            self._schedule()


    def SocketStatusChange(self):

        if self.client.connected:

            print("Connected")
            self._greet()
            self.client.sendRequestGameStatus()
            self._request_updates()

        else:
            print("Disconnected")
            if self.running:
                self.sayHello = 0
                self._start_reconnect()

    # <summary>
    # Reconexão em thread própria: não bloqueia o callback do socket nem a decisão
    # </summary>
    def _start_reconnect(self):
        with self._lock:
            if self._reconnecting:
                return
            self._reconnecting = True
        Thread(target=self._reconnect_loop, daemon=True).start()

    def _reconnect_loop(self):
        try:
            print("Connecting again...")
            while self.running and not self.client.connected:
                if self.client.connect(self.host, self.port):
                    break
                print("Connection failed... Trying to connect in 5 seconds...")
                time.sleep(5)
        finally:
            with self._lock:
                self._reconnecting = False
