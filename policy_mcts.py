"""
Agente Connect-4 — Monte-Carlo Tree Search (MCTS)
=================================================
Fundamentos de Inteligencia Artificial — Universidad de La Sabana

Fundamento teórico (Clase 13):
  Las 4 fases de MCTS:
    1. Selección   — baja por el árbol con UCB1
    2. Expansión   — agrega un nodo hijo no visitado
    3. Simulación  — termina la partida aleatoriamente (playout / trash trials)
    4. Retropropagación — actualiza W y N en todos los ancestros

  UCB1 (Clase 13):
      UCB1(s,a) = q̂(s,a) + C * sqrt( ln(N(s)) / N(s,a) )

  Suma cero (Clase 12):
      Al retropropagar, el resultado se multiplica por -1 en cada nivel
      porque lo bueno para el Jugador 1 es malo para el Jugador 2.

Parámetros configurables (eje del análisis experimental):
  simulations : número de simulaciones por turno  (recurso online)
  C           : constante de exploración UCB1
"""

import math
import time
import numpy as np
from typing import override
from connect4.policy import Policy

ROWS = 6
COLS = 7


# ──────────────────────────────────────────────────────────────
# Utilidades de tablero
# ──────────────────────────────────────────────────────────────

def _free_cols(board: np.ndarray) -> list[int]:
    return [c for c in range(COLS) if board[0, c] == 0]


def _drop(board: np.ndarray, col: int, player: int) -> np.ndarray:
    b = board.copy()
    for r in reversed(range(ROWS)):
        if b[r, col] == 0:
            b[r, col] = player
            break
    return b


def _winner(board: np.ndarray) -> int:
    """Devuelve -1, 1 o 0 (ninguno ganó aún)."""
    for p in (-1, 1):
        # Horizontal
        for r in range(ROWS):
            for c in range(COLS - 3):
                if all(board[r, c + i] == p for i in range(4)):
                    return p
        # Vertical
        for c in range(COLS):
            for r in range(ROWS - 3):
                if all(board[r + i, c] == p for i in range(4)):
                    return p
        # Diagonal ↘
        for r in range(ROWS - 3):
            for c in range(COLS - 3):
                if all(board[r + i, c + i] == p for i in range(4)):
                    return p
        # Diagonal ↙
        for r in range(ROWS - 3):
            for c in range(3, COLS):
                if all(board[r + i, c - i] == p for i in range(4)):
                    return p
    return 0


def _is_terminal(board: np.ndarray) -> tuple[bool, int]:
    w = _winner(board)
    if w != 0:
        return True, w
    if len(_free_cols(board)) == 0:
        return True, 0
    return False, 0


# ──────────────────────────────────────────────────────────────
# Nodo del árbol MCTS
# ──────────────────────────────────────────────────────────────

class _Node:
    """
    Nodo del árbol de búsqueda.

    board   : estado del tablero al llegar aquí
    player  : jugador que ACABA de jugar para llegar aquí
    W       : suma de resultados desde perspectiva de `player`
    N       : número de visitas
    """
    __slots__ = ("board", "player", "parent", "col",
                 "children", "untried", "W", "N")

    def __init__(self, board, player, parent=None, col=None):
        self.board    = board
        self.player   = player
        self.parent   = parent
        self.col      = col
        self.children : list["_Node"] = []
        self.untried  : list[int] = _free_cols(board)
        np.random.shuffle(self.untried)
        self.W = 0.0
        self.N = 0

    def ucb1(self, C: float) -> float:
        """UCB1 — criterio de selección (Clase 13)."""
        if self.N == 0:
            return float("inf")
        return self.W / self.N + C * math.sqrt(math.log(self.parent.N) / self.N)

    def best_child(self, C: float) -> "_Node":
        return max(self.children, key=lambda ch: ch.ucb1(C))

    @property
    def is_fully_expanded(self) -> bool:
        return len(self.untried) == 0

    @property
    def is_terminal(self) -> bool:
        return _is_terminal(self.board)[0]


# ──────────────────────────────────────────────────────────────
# MCTS
# ──────────────────────────────────────────────────────────────

class _MCTS:
    def __init__(self, simulations: int, C: float, time_limit: float | None):
        self.simulations = simulations
        self.C           = C
        self.time_limit  = time_limit

    def search(self, board: np.ndarray, to_play: int) -> int:
        """
        Devuelve la mejor columna para `to_play` a partir del tablero dado.
        """
        # La raíz representa el estado ANTES de jugar:
        # el jugador que "llegó" a este estado es el rival de `to_play`
        root = _Node(board=board, player=-to_play)

        t0 = time.perf_counter()
        for _ in range(self.simulations):
            if self.time_limit and (time.perf_counter() - t0) >= self.time_limit:
                break

            # ── 1. Selección ──────────────────────────────────────────
            node = root
            while node.is_fully_expanded and not node.is_terminal:
                node = node.best_child(self.C)

            # ── 2. Expansión ──────────────────────────────────────────
            if not node.is_terminal and node.untried:
                col        = node.untried.pop()
                cur_player = -node.player          # quien juega ahora
                new_board  = _drop(node.board, col, cur_player)
                child      = _Node(board=new_board,
                                   player=cur_player,
                                   parent=node,
                                   col=col)
                node.children.append(child)
                node = child

            # ── 3. Simulación (playout aleatorio) ─────────────────────
            result = self._playout(node.board, -node.player)

            # ── 4. Retropropagación ───────────────────────────────────
            self._backprop(node, result)

        if not root.children:
            return int(np.random.choice(_free_cols(board)))

        # Elegir el hijo más visitado (más robusto que máximo W/N)
        best = max(root.children, key=lambda ch: ch.N)
        return best.col  # type: ignore

    # ── Fase 3 ────────────────────────────────────────────────────────
    def _playout(self, board: np.ndarray, player: int) -> int:
        """Completa la partida aleatoriamente y devuelve el ganador."""
        b, p = board.copy(), player
        while True:
            terminal, w = _is_terminal(b)
            if terminal:
                return w
            cols = _free_cols(b)
            b    = _drop(b, int(np.random.choice(cols)), p)
            p    = -p

    # ── Fase 4 ────────────────────────────────────────────────────────
    def _backprop(self, node: _Node, result: int) -> None:
        """
        Sube el resultado por el árbol.
        Suma cero (Clase 12): se invierte el resultado en cada nivel.
        """
        n = node
        while n is not None:
            n.N += 1
            # W cuenta desde la perspectiva del jugador que JUGÓ en `n`
            if result == n.player:
                n.W += 1.0
            elif result == -n.player:
                n.W -= 1.0
            # empate → W no cambia
            n = n.parent


# ──────────────────────────────────────────────────────────────
# Política del torneo
# ──────────────────────────────────────────────────────────────

class MCTSAgent(Policy):
    """
    Agente Connect-4 basado en MCTS (Clase 13).

    Parámetros
    ----------
    simulations : simulaciones por turno (recurso online configurable)
    C           : constante de exploración UCB1
    time_limit  : límite de tiempo por turno en segundos (None = sin límite)
    """

    # ── Configuración por defecto ──────────────────────────────────────
    SIMULATIONS = 50           # ~0.4 s por movimiento
    C           = math.sqrt(2) # valor estándar de UCB1
    TIME_LIMIT  = None         # se puede activar para el torneo

    @override
    def mount(self) -> None:
        self._mcts = _MCTS(
            simulations=self.SIMULATIONS,
            C=self.C,
            time_limit=self.TIME_LIMIT,
        )

    @override
    def act(self, s: np.ndarray) -> int:
        """
        Recibe el tablero actual y devuelve la columna a jugar.
        Infiere el jugador actual contando fichas en el tablero.
        """
        red_count    = int(np.sum(s == -1))
        yellow_count = int(np.sum(s == 1))
        to_play = -1 if red_count == yellow_count else 1

        free = _free_cols(s)
        if not free:
            raise RuntimeError("No hay columnas disponibles.")

        # Victoria inmediata o bloqueo urgente en 1 movimiento
        for p in (to_play, -to_play):
            for col in free:
                test = _drop(s, col, p)
                if _winner(test) == p:
                    if p == to_play:
                        return col   # gano ya
                    else:
                        return col   # bloqueo al rival

        return self._mcts.search(s, to_play)
