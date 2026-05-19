"""Bitboard utilities for Connect-4.

Layout (Tromp style):
    - Two integers `red` and `yellow`. Bit i = 1 if that cell holds a piece
      of that colour.
    - 7 columns × 7 bits-per-column = 49 bits used, fits in uint64.
    - bit_index(row, col) = col * 7 + (5 - row)
      → row=5 (bottom row in numpy) is the LSB of a column.
      → row=0 (top row) is bit 5 of a column.
      → bit 6 of every column is the "guard" bit, always 0.
        It stops vertical / diagonal shifts from leaking across columns.

Shifts used by `has_four`:
    vertical   : 1   (same col, adjacent rows)
    horizontal : 7   (same row, adjacent cols)
    diag (\\)  : 6   (row+1, col+1) — bit changes by -1 + 7
    diag (/)   : 8   (row-1, col+1) — bit changes by +1 + 7

`drop_bb` mutates the `heights` list in place; callers that want immutability
must `heights.copy()` first.
"""
from __future__ import annotations

import numpy as np

ROWS = 6
COLS = 7
BITS_PER_COL = 7  # 6 playable rows + 1 guard bit

COL_MASK = [((1 << ROWS) - 1) << (c * BITS_PER_COL) for c in range(COLS)]
FULL_BOARD_MASK = 0
for _m in COL_MASK:
    FULL_BOARD_MASK |= _m


def bit_index(row: int, col: int) -> int:
    """Map a numpy (row, col) cell to the corresponding bit position."""
    return col * BITS_PER_COL + (ROWS - 1 - row)


def board_to_bitboard(arr: np.ndarray) -> tuple[int, int, list[int]]:
    """Convert a 6x7 numpy board ({-1, 0, +1}) to (red, yellow, heights)."""
    red = 0
    yellow = 0
    heights = [0] * COLS
    for c in range(COLS):
        for r in range(ROWS - 1, -1, -1):  # bottom-up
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
    """Inverse of `board_to_bitboard`. Used in defensive checks and tests."""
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
    # vertical (shift 1)
    m = bb & (bb >> 1)
    if m & (m >> 2):
        return True
    # horizontal (shift 7)
    m = bb & (bb >> 7)
    if m & (m >> 14):
        return True
    # diagonal \ (shift 6)
    m = bb & (bb >> 6)
    if m & (m >> 12):
        return True
    # diagonal / (shift 8)
    m = bb & (bb >> 8)
    if m & (m >> 16):
        return True
    return False


def legal_moves_bb(heights: list[int]) -> list[int]:
    return [c for c in range(COLS) if heights[c] < ROWS]


def drop_bb(red: int, yellow: int, heights: list[int], col: int, player: int) -> tuple[int, int]:
    """Drop a piece in `col` for `player` (-1 red, +1 yellow).
    Mutates `heights` in place. Returns the new (red, yellow)."""
    bit = 1 << (col * BITS_PER_COL + heights[col])
    if player == -1:
        red |= bit
    else:
        yellow |= bit
    heights[col] += 1
    return red, yellow


def is_full(heights: list[int]) -> bool:
    for h in heights:
        if h < ROWS:
            return False
    return True


def infer_last_move(
    prev_red: int,
    prev_yel: int,
    new_red: int,
    new_yel: int,
) -> int | None:
    """Return the column of the single bit that changed, or None if
    the diff is not a single-bit-add by exactly one of the two players."""
    diff_red = new_red ^ prev_red
    diff_yel = new_yel ^ prev_yel
    # exactly one of them must be a single set bit, and it must be an *add*
    if diff_red and not diff_yel:
        if diff_red & (diff_red - 1):  # more than one bit changed
            return None
        if diff_red & prev_red:  # bit was set in prev → not an add
            return None
        return (diff_red.bit_length() - 1) // BITS_PER_COL
    if diff_yel and not diff_red:
        if diff_yel & (diff_yel - 1):
            return None
        if diff_yel & prev_yel:
            return None
        return (diff_yel.bit_length() - 1) // BITS_PER_COL
    return None
