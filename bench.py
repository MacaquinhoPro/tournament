"""
Benchmark: policy_mcts.MCTSAgent  vs  groups.MauroAgent (Mauro y Mauro_v2)

Funciona en Python 3.9 instalando un *meta-path finder* que prepende
`from __future__ import annotations` a cualquier módulo del proyecto que
use sintaxis PEP 604 (`X | None`). No modifica ningún archivo en disco.
Además, sustituye `from typing import override` por un decorador no-op.
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import sys
import time
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent

# Paquetes/módulos cuyo source debe ser parchado en import.
_PATCHED_PREFIXES = ("connect4", "groups", "policy_mcts")


# ---------------------------------------------------------------------------
# Import hook: parcha el source de los módulos del proyecto al cargarlos.
# ---------------------------------------------------------------------------
class _ProjectLoader(importlib.abc.Loader):
    def __init__(self, fullname: str, path: str):
        self.fullname = fullname
        self.path = path

    def create_module(self, spec):
        return None  # default

    def exec_module(self, module):
        src = Path(self.path).read_text()
        if "from typing import override" in src:
            src = src.replace(
                "from typing import override",
                "def override(f):\n    return f",
            )
        if "from __future__ import annotations" not in src:
            src = "from __future__ import annotations\n" + src
        module.__file__ = self.path
        code = compile(src, self.path, "exec")
        exec(code, module.__dict__)


class _ProjectFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if not fullname.startswith(_PATCHED_PREFIXES):
            return None
        # localizar el archivo físico
        if path is None:
            search = [str(ROOT)]
        else:
            search = list(path)
        last = fullname.rsplit(".", 1)[-1]
        for base in search:
            cand_file = Path(base) / f"{last}.py"
            cand_pkg = Path(base) / last / "__init__.py"
            if cand_file.exists():
                return importlib.util.spec_from_loader(
                    fullname, _ProjectLoader(fullname, str(cand_file))
                )
            if cand_pkg.exists():
                spec = importlib.util.spec_from_loader(
                    fullname, _ProjectLoader(fullname, str(cand_pkg))
                )
                spec.submodule_search_locations = [str(cand_pkg.parent)]
                return spec
        return None


sys.path.insert(0, str(ROOT))
sys.meta_path.insert(0, _ProjectFinder())

# Imports usando el hook
from policy_mcts import MCTSAgent  # type: ignore  # noqa: E402
from connect4.connect_state import ConnectState  # noqa: E402
from groups.MauroAgent.policy import Mauro, Mauro_v2  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_mcts(simulations: int):
    class _A(MCTSAgent):
        SIMULATIONS = simulations
    return _A


def play_one_game(red_policy, yellow_policy, seed: int):
    np.random.seed(seed)
    red_policy.mount()
    yellow_policy.mount()
    state = ConnectState()
    moves = 0
    while not state.is_final():
        pol = red_policy if state.player == -1 else yellow_policy
        action = pol.act(state.board)
        state = state.transition(int(action))
        moves += 1
    return state.get_winner(), moves


def match(name_a, build_a, name_b, build_b, games, base_seed):
    a_wins = b_wins = draws = 0
    total_moves = 0
    t0 = time.perf_counter()
    for g in range(games):
        seed = base_seed + g
        if g % 2 == 0:
            red, yel = build_a(), build_b()
            winner, mv = play_one_game(red, yel, seed)
            if winner == -1: a_wins += 1
            elif winner == 1: b_wins += 1
            else: draws += 1
        else:
            red, yel = build_b(), build_a()
            winner, mv = play_one_game(red, yel, seed)
            if winner == -1: b_wins += 1
            elif winner == 1: a_wins += 1
            else: draws += 1
        total_moves += mv
    dt = time.perf_counter() - t0
    return dict(
        a=name_a, b=name_b,
        a_wins=a_wins, b_wins=b_wins, draws=draws,
        games=games, seconds=dt,
        avg_moves=total_moves / games,
    )


def fmt(r):
    pct_a = 100 * (r["a_wins"] + 0.5 * r["draws"]) / r["games"]
    return (
        f"  {r['a']:>14} {r['a_wins']:>3} - {r['b_wins']:<3} {r['b']:<14}"
        f"  (empates: {r['draws']})   "
        f"score({r['a']})={pct_a:5.1f}%   "
        f"tiempo: {r['seconds']:6.1f}s   "
        f"avg jugadas/partida: {r['avg_moves']:.1f}"
    )


# ---------------------------------------------------------------------------
# Experimentos
# ---------------------------------------------------------------------------
EXPERIMENTS = [
    ("1) Defaults: MCTS(50) vs Mauro(600)",
        "MCTS(50)",      lambda: make_mcts(50)(),
        "Mauro(600)",    lambda: Mauro(simulations=600, seed=0),
        16),
    ("2) Defaults: MCTS(50) vs Mauro_v2(800)",
        "MCTS(50)",      lambda: make_mcts(50)(),
        "Mauro_v2(800)", lambda: Mauro_v2(simulations=800, seed=0),
        16),
    ("3) Igual presupuesto = 200 sims  (MCTS vs Mauro)",
        "MCTS(200)",     lambda: make_mcts(200)(),
        "Mauro(200)",    lambda: Mauro(simulations=200, seed=0),
        16),
    ("4) Igual presupuesto = 200 sims  (MCTS vs Mauro_v2)",
        "MCTS(200)",     lambda: make_mcts(200)(),
        "Mauro_v2(200)", lambda: Mauro_v2(simulations=200, seed=0),
        16),
    ("5) Mauro vs Mauro_v2  (mismo presupuesto)",
        "Mauro(400)",    lambda: Mauro(simulations=400, seed=0),
        "Mauro_v2(400)", lambda: Mauro_v2(simulations=400, seed=0),
        16),
    ("6) MCTS con MÁS presupuesto (400) vs Mauro_v2(400)",
        "MCTS(400)",     lambda: make_mcts(400)(),
        "Mauro_v2(400)", lambda: Mauro_v2(simulations=400, seed=0),
        16),
]


def main():
    print("=" * 100)
    print("BENCHMARK Connect-4  —  policy_mcts.MCTSAgent  vs  MauroAgent")
    print("=" * 100)
    for desc, na, ba, nb, bb, n in EXPERIMENTS:
        print(f"\n>> {desc}   [{n} partidas, mitad como Rojo / mitad como Amarillo]")
        r = match(na, ba, nb, bb, games=n, base_seed=42)
        print(fmt(r))
    print("\n" + "=" * 100)


if __name__ == "__main__":
    main()
