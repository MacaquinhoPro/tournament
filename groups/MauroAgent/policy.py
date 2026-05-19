"""
MauroAgent: Connect-4 agent based on Monte-Carlo Tree Search (MCTS) with UCT.

Single-file submission. All bitboard utilities and the bitboard-based MCTS
internals (previously living in `bitboard.py` and `mcts.py`) are inlined
here so the file can be loaded by any single-file autograder without
relative imports.

Design
------
The agent solves Connect-4 as the online decision problem on the AMG
(Alternating Markov Game) induced by the board, using MCTS + UCB1 (UCT)
as the core decision procedure. Three sub-strategies enrich the vanilla
MCTS so the agent never loses against a random opponent and remains
competitive against stronger ones:

1. Tactical pre-filter (offline cost: 14 transitions per move):
   - if the agent has an immediate connect-4, take it.
   - else, if the opponent has an immediate connect-4, block it.

2. Heuristic rollout policy (instead of pure random simulation):
   - immediate win / block detection inside the playout,
   - center-column preference (column 3 wins most lines in Connect-4),
   - epsilon-greedy randomization to keep exploration in the rollouts.

3. UCB1 (UCT) tree policy with configurable exploration constant `c`.

Two classes are exposed:
  * `Mauro`     — array-based MCTS with the tactical/heuristic stack.
  * `Mauro_v2`  — same algorithm but bitboard-based, with tree reuse,
                  fork detection and a one-entry opening book.
"""

from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np

from connect4.policy import Policy


ROWS, COLS = 6, 7
CENTER = 3


# ---------------------------------------------------------------------------
# Array-based primitives (used by `Mauro`)
# ---------------------------------------------------------------------------
def current_player(board: np.ndarray) -> int:
    """Infer the player to move from the board: -1 (Red) goes first."""
    n_red = int(np.sum(board == -1))
    n_yel = int(np.sum(board == 1))
    return -1 if n_red == n_yel else 1


def legal_moves(board: np.ndarray) -> list:
    return [c for c in range(COLS) if board[0, c] == 0]


def drop(board: np.ndarray, col: int, player: int) -> np.ndarray:
    new_board = board.copy()
    for r in range(ROWS - 1, -1, -1):
        if new_board[r, col] == 0:
            new_board[r, col] = player
            return new_board
    raise ValueError("Column %d is full" % col)


def winner(board: np.ndarray) -> int:
    """Return 1 or -1 if there is a winner, 0 otherwise."""
    for r in range(ROWS):
        for c in range(COLS):
            p = board[r, c]
            if p == 0:
                continue
            if c + 3 < COLS and p == board[r, c + 1] == board[r, c + 2] == board[r, c + 3]:
                return int(p)
            if r + 3 < ROWS and p == board[r + 1, c] == board[r + 2, c] == board[r + 3, c]:
                return int(p)
            if r + 3 < ROWS and c + 3 < COLS and p == board[r + 1, c + 1] == board[r + 2, c + 2] == board[r + 3, c + 3]:
                return int(p)
            if r + 3 < ROWS and c - 3 >= 0 and p == board[r + 1, c - 1] == board[r + 2, c - 2] == board[r + 3, c - 3]:
                return int(p)
    return 0


def is_terminal(board: np.ndarray) -> bool:
    return winner(board) != 0 or not any(board[0] == 0)


def immediate_win(board: np.ndarray, player: int):
    for c in legal_moves(board):
        if winner(drop(board, c, player)) == player:
            return c
    return None


# ---------------------------------------------------------------------------
# Bitboard primitives (used by `Mauro_v2`). Tromp-style layout.
# ---------------------------------------------------------------------------
BITS_PER_COL = 7  # 6 playable rows + 1 guard bit
COL_MASK = [((1 << ROWS) - 1) << (c * BITS_PER_COL) for c in range(COLS)]
FULL_BOARD_MASK = 0
for _m in COL_MASK:
    FULL_BOARD_MASK |= _m


def bit_index(row: int, col: int) -> int:
    return col * BITS_PER_COL + (ROWS - 1 - row)


def board_to_bitboard(arr: np.ndarray):
    """Convert a 6x7 numpy board ({-1, 0, +1}) to (red, yellow, heights)."""
    red = 0
    yellow = 0
    heights = [0] * COLS
    for c in range(COLS):
        for r in range(ROWS - 1, -1, -1):
            v = int(arr[r, c])
            if v == 0:
                break
            bit = 1 << (c * BITS_PER_COL + heights[c])
            if v == -1:
                red |= bit
            else:
                yellow |= bit
            heights[c] += 1
    return red, yellow, heights


def bitboard_to_board(red: int, yellow: int) -> np.ndarray:
    arr = np.zeros((ROWS, COLS), dtype=int)
    for c in range(COLS):
        for h in range(ROWS):
            bit = 1 << (c * BITS_PER_COL + h)
            row = ROWS - 1 - h
            if red & bit:
                arr[row, c] = -1
            elif yellow & bit:
                arr[row, c] = 1
    return arr


def has_four(bb: int) -> bool:
    """Return True iff the player's bitboard contains 4-in-a-row."""
    m = bb & (bb >> 1)
    if m & (m >> 2):
        return True
    m = bb & (bb >> 7)
    if m & (m >> 14):
        return True
    m = bb & (bb >> 6)
    if m & (m >> 12):
        return True
    m = bb & (bb >> 8)
    if m & (m >> 16):
        return True
    return False


def legal_moves_bb(heights: list) -> list:
    return [c for c in range(COLS) if heights[c] < ROWS]


def drop_bb(red: int, yellow: int, heights: list, col: int, player: int):
    """Drop a piece in `col` for `player`. Mutates `heights` in place."""
    bit = 1 << (col * BITS_PER_COL + heights[col])
    if player == -1:
        red |= bit
    else:
        yellow |= bit
    heights[col] += 1
    return red, yellow


def is_full(heights: list) -> bool:
    for h in heights:
        if h < ROWS:
            return False
    return True


def infer_last_move(prev_red: int, prev_yel: int, new_red: int, new_yel: int):
    """Return the column of the single bit that changed, or None."""
    diff_red = new_red ^ prev_red
    diff_yel = new_yel ^ prev_yel
    if diff_red and not diff_yel:
        if diff_red & (diff_red - 1):
            return None
        if diff_red & prev_red:
            return None
        return (diff_red.bit_length() - 1) // BITS_PER_COL
    if diff_yel and not diff_red:
        if diff_yel & (diff_yel - 1):
            return None
        if diff_yel & prev_yel:
            return None
        return (diff_yel.bit_length() - 1) // BITS_PER_COL
    return None


# ---------------------------------------------------------------------------
# Array-based MCTS node and `Mauro` agent
# ---------------------------------------------------------------------------
class _Node:
    __slots__ = ("board", "to_move", "parent", "action", "children", "untried", "visits", "value")

    def __init__(self, board, to_move, parent=None, action=None):
        self.board = board
        self.to_move = to_move
        self.parent = parent
        self.action = action
        self.children = []
        self.untried = legal_moves(board)
        self.visits = 0
        self.value = 0.0


class Mauro(Policy):
    """MCTS + UCT Connect-4 agent (array-based)."""

    def __init__(
        self,
        simulations: int = 600,
        c_uct: float = math.sqrt(2),
        use_tactical: bool = True,
        use_heuristic_rollout: bool = True,
        rollout_epsilon: float = 0.15,
        seed: Optional[int] = None,
    ) -> None:
        self.simulations = simulations
        self.c_uct = c_uct
        self.use_tactical = use_tactical
        self.use_heuristic_rollout = use_heuristic_rollout
        self.rollout_epsilon = rollout_epsilon
        self._seed = seed
        self.rng = np.random.default_rng(seed)
        self._timeout: Optional[float] = None

    def mount(self, timeout: Optional[float] = None) -> None:
        self.rng = np.random.default_rng(self._seed)
        self._timeout = timeout

    def act(self, s: np.ndarray) -> int:
        board = np.asarray(s, dtype=int)
        me = current_player(board)
        opp = -me

        if self.use_tactical:
            win_move = immediate_win(board, me)
            if win_move is not None:
                return int(win_move)
            block_move = immediate_win(board, opp)
            if block_move is not None:
                return int(block_move)

        # Safety margin so we never overshoot the autograder's deadline.
        deadline = None
        if self._timeout is not None and self._timeout > 0:
            deadline = time.perf_counter() + max(0.0, self._timeout - 0.05)

        root = _Node(board.copy(), to_move=me)
        for _ in range(self.simulations):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            leaf = self._select(root)
            if not is_terminal(leaf.board) and leaf.untried:
                leaf = self._expand(leaf)
            result = self._simulate(leaf)
            self._backprop(leaf, result)

        if not root.children:
            return int(self.rng.choice(legal_moves(board)))
        best = max(root.children, key=lambda n: n.visits)
        return int(best.action)

    def _select(self, node):
        while not node.untried and node.children:
            node = self._uct_choice(node)
        return node

    def _uct_choice(self, node):
        log_n = math.log(node.visits + 1.0)
        best, best_score = node.children[0], -float("inf")
        for child in node.children:
            if child.visits == 0:
                return child
            exploit = child.value / child.visits
            explore = self.c_uct * math.sqrt(log_n / child.visits)
            score = exploit + explore
            if score > best_score:
                best, best_score = child, score
        return best

    def _expand(self, node):
        idx = int(self.rng.integers(len(node.untried)))
        action = node.untried.pop(idx)
        new_board = drop(node.board, action, node.to_move)
        child = _Node(new_board, to_move=-node.to_move, parent=node, action=action)
        node.children.append(child)
        return child

    def _simulate(self, node) -> int:
        board = node.board.copy()
        to_move = node.to_move
        w = winner(board)
        if w != 0:
            return w
        while True:
            moves = legal_moves(board)
            if not moves:
                return 0
            action = self._rollout_action(board, to_move, moves)
            board = drop(board, action, to_move)
            w = winner(board)
            if w != 0:
                return w
            to_move = -to_move

    def _rollout_action(self, board, player, moves):
        if not self.use_heuristic_rollout:
            return int(self.rng.choice(moves))
        for c in moves:
            if winner(drop(board, c, player)) == player:
                return c
        opp = -player
        for c in moves:
            if winner(drop(board, c, opp)) == opp:
                return c
        if self.rng.random() < self.rollout_epsilon:
            return int(self.rng.choice(moves))
        if CENTER in moves:
            return CENTER
        return min(moves, key=lambda c: abs(c - CENTER))

    def _backprop(self, node, result):
        cur = node
        while cur is not None:
            cur.visits += 1
            if cur.parent is not None:
                mover = -cur.to_move
                if result == mover:
                    cur.value += 1.0
                elif result == 0:
                    cur.value += 0.5
            cur = cur.parent


# ---------------------------------------------------------------------------
# Bitboard-based MCTS node and helpers (used by `Mauro_v2`)
# ---------------------------------------------------------------------------
class _NodeBB:
    __slots__ = (
        "red", "yellow", "heights", "to_move",
        "parent", "action",
        "children", "untried",
        "visits", "value",
        "terminal", "terminal_winner",
    )

    def __init__(self, red, yellow, heights, to_move, parent=None, action=None):
        self.red = red
        self.yellow = yellow
        self.heights = heights
        self.to_move = to_move
        self.parent = parent
        self.action = action
        self.children = []
        self.untried = legal_moves_bb(heights)
        self.visits = 0
        self.value = 0.0
        if has_four(red):
            self.terminal = True
            self.terminal_winner = -1
        elif has_four(yellow):
            self.terminal = True
            self.terminal_winner = 1
        elif is_full(heights):
            self.terminal = True
            self.terminal_winner = 0
        else:
            self.terminal = False
            self.terminal_winner = 0


def _bb_rollout_action(rng, red, yellow, heights, player, moves, use_heuristic, epsilon):
    if not use_heuristic:
        return int(rng.choice(moves))
    for c in moves:
        h = heights.copy()
        r2, y2 = drop_bb(red, yellow, h, c, player)
        if has_four(r2 if player == -1 else y2):
            return c
    opp = -player
    for c in moves:
        h = heights.copy()
        r2, y2 = drop_bb(red, yellow, h, c, opp)
        if has_four(r2 if opp == -1 else y2):
            return c
    if rng.random() < epsilon:
        return int(rng.choice(moves))
    if CENTER in moves:
        return CENTER
    return min(moves, key=lambda c: abs(c - CENTER))


def _bb_simulate(rng, red, yellow, heights, to_move, use_heuristic, epsilon) -> int:
    if has_four(red):
        return -1
    if has_four(yellow):
        return 1
    player = to_move
    while True:
        moves = legal_moves_bb(heights)
        if not moves:
            return 0
        a = _bb_rollout_action(rng, red, yellow, heights, player, moves, use_heuristic, epsilon)
        heights = heights.copy()
        red, yellow = drop_bb(red, yellow, heights, a, player)
        if player == -1 and has_four(red):
            return -1
        if player == 1 and has_four(yellow):
            return 1
        player = -player


def _bb_uct_choice(node, c_uct):
    log_n = math.log(node.visits + 1.0)
    best = node.children[0]
    best_score = -float("inf")
    for child in node.children:
        if child.visits == 0:
            return child
        exploit = child.value / child.visits
        explore = c_uct * math.sqrt(log_n / child.visits)
        score = exploit + explore
        if score > best_score:
            best = child
            best_score = score
    return best


def _bb_select(node, c_uct):
    while not node.untried and node.children and not node.terminal:
        node = _bb_uct_choice(node, c_uct)
    return node


def _bb_expand(node, rng):
    idx = int(rng.integers(len(node.untried)))
    action = node.untried.pop(idx)
    new_heights = node.heights.copy()
    new_red, new_yel = drop_bb(node.red, node.yellow, new_heights, action, node.to_move)
    child = _NodeBB(new_red, new_yel, new_heights, to_move=-node.to_move, parent=node, action=action)
    node.children.append(child)
    return child


def _bb_backprop(node, result):
    cur = node
    while cur is not None:
        cur.visits += 1
        if cur.parent is not None:
            mover = -cur.to_move
            if result == mover:
                cur.value += 1.0
            elif result == 0:
                cur.value += 0.5
        cur = cur.parent


def _bb_run_iteration(root, rng, c_uct, use_heuristic_rollout, rollout_epsilon):
    leaf = _bb_select(root, c_uct)
    if not leaf.terminal and leaf.untried:
        leaf = _bb_expand(leaf, rng)
    result = _bb_simulate(
        rng, leaf.red, leaf.yellow, leaf.heights.copy(), leaf.to_move,
        use_heuristic_rollout, rollout_epsilon,
    )
    _bb_backprop(leaf, result)


def find_double_threat(red: int, yellow: int, heights: list, player: int):
    """Return a column that, when played by `player`, forces a win in two
    plies (every opponent response leaves us with a win-in-1). None if no
    such forcing move exists."""
    opp = -player
    legal = legal_moves_bb(heights)
    for c in legal:
        h1 = heights.copy()
        r1, y1 = drop_bb(red, yellow, h1, c, player)
        if has_four(r1 if player == -1 else y1):
            continue
        opp_moves = legal_moves_bb(h1)
        if not opp_moves:
            continue
        forced = True
        for c_opp in opp_moves:
            h2 = h1.copy()
            r2, y2 = drop_bb(r1, y1, h2, c_opp, opp)
            if has_four(r2 if opp == -1 else y2):
                forced = False
                break
            my_win = False
            for c3 in legal_moves_bb(h2):
                h3 = h2.copy()
                r3, y3 = drop_bb(r2, y2, h3, c3, player)
                if has_four(r3 if player == -1 else y3):
                    my_win = True
                    break
            if not my_win:
                forced = False
                break
        if forced:
            return c
    return None


def _immediate_win_bb(red: int, yellow: int, heights: list, player: int):
    for c in legal_moves_bb(heights):
        h = heights.copy()
        r2, y2 = drop_bb(red, yellow, h, c, player)
        if has_four(r2 if player == -1 else y2):
            return c
    return None


# ---------------------------------------------------------------------------
# Mauro_v2: bitboards + tree reuse + fork detection + opening book.
# ---------------------------------------------------------------------------
class Mauro_v2(Policy):
    """Stronger MCTS agent. Same algorithmic core as `Mauro`, but:
      * board is stored and manipulated as two 64-bit bitboards;
      * the MCTS tree is kept across `act()` calls and the relevant
        sub-tree is promoted to root when the opponent replies;
      * the tactical pre-filter also detects forks (moves that create two
        simultaneous win-in-1 threats);
      * a one-entry opening book maps the empty board to column 3.
    """

    def __init__(
        self,
        simulations: int = 800,
        c_uct: float = math.sqrt(2),
        use_tactical: bool = True,
        use_heuristic_rollout: bool = True,
        rollout_epsilon: float = 0.15,
        use_tree_reuse: bool = True,
        use_fork_detection: bool = True,
        use_opening_book: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        self.simulations = simulations
        self.c_uct = c_uct
        self.use_tactical = use_tactical
        self.use_heuristic_rollout = use_heuristic_rollout
        self.rollout_epsilon = rollout_epsilon
        self.use_tree_reuse = use_tree_reuse
        self.use_fork_detection = use_fork_detection
        self.use_opening_book = use_opening_book
        self._seed = seed
        self.rng = np.random.default_rng(seed)
        self._cached_root = None
        self._timeout: Optional[float] = None

    def mount(self, timeout: Optional[float] = None) -> None:
        self.rng = np.random.default_rng(self._seed)
        self._cached_root = None
        self._timeout = timeout

    def _player_to_move(self, red: int, yellow: int) -> int:
        n_red = bin(red).count("1")
        n_yel = bin(yellow).count("1")
        return -1 if n_red == n_yel else 1

    def _tactical_choice(self, red, yellow, heights, me):
        opp = -me
        c = _immediate_win_bb(red, yellow, heights, me)
        if c is not None:
            return c
        c = _immediate_win_bb(red, yellow, heights, opp)
        if c is not None:
            return c
        if self.use_fork_detection:
            c = find_double_threat(red, yellow, heights, me)
            if c is not None:
                return c
        return None

    def _get_or_build_root(self, red, yellow, heights, me):
        if not self.use_tree_reuse or self._cached_root is None:
            return _NodeBB(red, yellow, heights, to_move=me)
        cached = self._cached_root
        if cached.red == red and cached.yellow == yellow:
            return cached
        col = infer_last_move(cached.red, cached.yellow, red, yellow)
        if col is None:
            return _NodeBB(red, yellow, heights, to_move=me)
        for child in cached.children:
            if child.action == col and child.red == red and child.yellow == yellow:
                child.parent = None
                child.action = None
                return child
        return _NodeBB(red, yellow, heights, to_move=me)

    def act(self, s: np.ndarray) -> int:
        board = np.asarray(s, dtype=int)
        red, yellow, heights = board_to_bitboard(board)
        me = self._player_to_move(red, yellow)

        if self.use_opening_book and red == 0 and yellow == 0:
            self._cached_root = None
            return CENTER

        if self.use_tactical:
            move = self._tactical_choice(red, yellow, heights, me)
            if move is not None:
                self._cached_root = None
                return int(move)

        root = self._get_or_build_root(red, yellow, heights, me)
        if root.terminal or (not root.untried and not root.children):
            self._cached_root = None
            legal = legal_moves_bb(heights)
            if not legal:
                return 0
            return int(self.rng.choice(legal))

        deadline = None
        if self._timeout is not None and self._timeout > 0:
            deadline = time.perf_counter() + max(0.0, self._timeout - 0.05)

        budget = self.simulations - root.visits if self.use_tree_reuse else self.simulations
        for _ in range(max(1, budget)):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            _bb_run_iteration(
                root, self.rng, self.c_uct,
                self.use_heuristic_rollout, self.rollout_epsilon,
            )

        if not root.children:
            self._cached_root = None
            return int(self.rng.choice(legal_moves_bb(heights)))

        best = max(root.children, key=lambda n: n.visits)

        if self.use_tree_reuse:
            best.parent = None
            best.action = None
            self._cached_root = best
        else:
            self._cached_root = None

        return int(self._last_action(root, best))

    def _last_action(self, root, best) -> int:
        for col, (h_root, h_best) in enumerate(zip(root.heights, best.heights)):
            if h_best != h_root:
                return col
        return CENTER
