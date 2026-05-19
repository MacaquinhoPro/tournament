"""Bitboard-based MCTS + UCT for Connect-4.

The node stores the *bitboards* and `heights` for the position, plus the
identity of the player to move. Every primitive (`drop_bb`, `has_four`,
`legal_moves_bb`) operates on integers, so the whole tree avoids numpy
copies and array scans.

Backprop convention: `value` accumulates reward from the perspective of
the player who *moved into* this node (i.e. `-to_move`).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .bitboard import (
    COLS,
    ROWS,
    drop_bb,
    has_four,
    is_full,
    legal_moves_bb,
)

CENTER = 3


class _NodeBB:
    __slots__ = (
        "red", "yellow", "heights", "to_move",
        "parent", "action",
        "children", "untried",
        "visits", "value",
        "terminal", "terminal_winner",
    )

    def __init__(
        self,
        red: int,
        yellow: int,
        heights: list[int],
        to_move: int,
        parent: Optional["_NodeBB"] = None,
        action: Optional[int] = None,
    ) -> None:
        self.red = red
        self.yellow = yellow
        self.heights = heights
        self.to_move = to_move
        self.parent = parent
        self.action = action
        self.children: list[_NodeBB] = []
        self.untried: list[int] = legal_moves_bb(heights)
        self.visits = 0
        self.value = 0.0
        # Cache terminal state to avoid recomputing has_four every selection.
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


def _rollout_action(
    rng: np.random.Generator,
    red: int,
    yellow: int,
    heights: list[int],
    player: int,
    moves: list[int],
    use_heuristic: bool,
    epsilon: float,
) -> int:
    if not use_heuristic:
        return int(rng.choice(moves))
    # win-in-1
    for c in moves:
        h = heights.copy()
        r2, y2 = drop_bb(red, yellow, h, c, player)
        if has_four(r2 if player == -1 else y2):
            return c
    # block-in-1
    opp = -player
    for c in moves:
        h = heights.copy()
        r2, y2 = drop_bb(red, yellow, h, c, opp)
        if has_four(r2 if opp == -1 else y2):
            return c
    # epsilon-greedy random
    if rng.random() < epsilon:
        return int(rng.choice(moves))
    # center preference
    if CENTER in moves:
        return CENTER
    return min(moves, key=lambda c: abs(c - CENTER))


def simulate(
    rng: np.random.Generator,
    red: int,
    yellow: int,
    heights: list[int],
    to_move: int,
    use_heuristic: bool,
    epsilon: float,
) -> int:
    """Play a rollout from the given position. Returns winner (-1, 0, +1)."""
    if has_four(red):
        return -1
    if has_four(yellow):
        return 1
    player = to_move
    while True:
        moves = legal_moves_bb(heights)
        if not moves:
            return 0
        a = _rollout_action(rng, red, yellow, heights, player, moves, use_heuristic, epsilon)
        heights = heights.copy()  # avoid mutating caller's list during rollout
        red, yellow = drop_bb(red, yellow, heights, a, player)
        if player == -1 and has_four(red):
            return -1
        if player == 1 and has_four(yellow):
            return 1
        player = -player


def uct_choice(node: _NodeBB, c_uct: float) -> _NodeBB:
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


def select(node: _NodeBB, c_uct: float) -> _NodeBB:
    while not node.untried and node.children and not node.terminal:
        node = uct_choice(node, c_uct)
    return node


def expand(node: _NodeBB, rng: np.random.Generator) -> _NodeBB:
    idx = int(rng.integers(len(node.untried)))
    action = node.untried.pop(idx)
    new_heights = node.heights.copy()
    new_red, new_yel = drop_bb(node.red, node.yellow, new_heights, action, node.to_move)
    child = _NodeBB(
        new_red, new_yel, new_heights,
        to_move=-node.to_move,
        parent=node,
        action=action,
    )
    node.children.append(child)
    return child


def backprop(node: _NodeBB, result: int) -> None:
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


def run_iteration(
    root: _NodeBB,
    rng: np.random.Generator,
    c_uct: float,
    use_heuristic_rollout: bool,
    rollout_epsilon: float,
) -> None:
    leaf = select(root, c_uct)
    if not leaf.terminal and leaf.untried:
        leaf = expand(leaf, rng)
    result = simulate(
        rng, leaf.red, leaf.yellow, leaf.heights.copy(), leaf.to_move,
        use_heuristic_rollout, rollout_epsilon,
    )
    backprop(leaf, result)


def find_double_threat(
    red: int,
    yellow: int,
    heights: list[int],
    player: int,
) -> Optional[int]:
    """Return a column `c` such that playing it for `player` forces a win
    in two plies: for *every* legal opponent response, `player` still has
    an immediate win-in-1. None if no such forcing move exists.

    This is stricter (and safer) than just counting threats: it accounts
    for the opponent's reply, including blocks and counter-threats made
    possible by gravity."""
    opp = -player
    legal = legal_moves_bb(heights)
    for c in legal:
        h1 = heights.copy()
        r1, y1 = drop_bb(red, yellow, h1, c, player)
        # If this is already a win-in-1, it's not a fork.
        if has_four(r1 if player == -1 else y1):
            continue
        opp_moves = legal_moves_bb(h1)
        if not opp_moves:
            continue  # board full, no fork possible
        forced = True
        for c_opp in opp_moves:
            h2 = h1.copy()
            r2, y2 = drop_bb(r1, y1, h2, c_opp, opp)
            # If opponent wins outright, we cannot force.
            if has_four(r2 if opp == -1 else y2):
                forced = False
                break
            # Do we still have win-in-1 after their reply?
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
