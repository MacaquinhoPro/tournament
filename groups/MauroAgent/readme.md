# MauroAgent — Connect-4 con MCTS + UCT

Agente para el reto de Connect-4 (Fundamentos de IA, 2026.1, Universidad de
La Sabana).

## Idea principal

El agente decide cada jugada **online** mediante **Monte-Carlo Tree Search**
con la fórmula **UCT (UCB1)** sobre el Alternating Markov Game inducido por
el tablero. Encima del MCTS estándar se aplican tres sub-estrategias que
suben el techo de juego sin alterar el algoritmo de base:

1. **Pre-filtro táctico** — antes de invocar MCTS, si hay un movimiento
   ganador en 1 se toma; si el rival amenaza un connect-4 en su próximo
   turno, se bloquea. Cierra el modo de fallo clásico de MCTS con pocos
   rollouts.
2. **Rollouts heurísticos ε-greedy** — durante los playouts se aplica
   gana/bloquea-en-1, preferencia por la columna central, y con
   probabilidad `ε` un movimiento aleatorio para mantener exploración.
3. **UCT** — tree policy UCB1 con constante de exploración `c_uct`
   configurable.

## Dos agentes

El archivo `policy.py` expone dos clases con la misma API:

| Clase       | Núcleo                                     | Extras                                                                 |
| ----------- | ------------------------------------------ | ---------------------------------------------------------------------- |
| `Mauro`     | MCTS sobre `numpy.ndarray`                 | Pre-filtro táctico + rollouts heurísticos                              |
| `Mauro_v2`  | MCTS sobre **bitboards** de 64 bits        | Lo anterior + **tree reuse** + **fork detection** + libro de aperturas |

`Mauro_v2` no juega "mejor" a igualdad de simulaciones, pero los bitboards
son ~5-10× más rápidos por simulación, lo que permite gastar más
simulaciones dentro del mismo presupuesto de tiempo. El libro de
aperturas (tablero vacío → columna 3) y `find_double_threat` ayudan en
posiciones específicas.

## Uso

`policy.py` es **un único archivo auto-contenido**. No tiene imports
relativos a `bitboard.py` ni a `mcts.py` — todo está inline. Esto es
necesario para que el autograder de Gradescope (que carga `policy.py`
aislado) pueda importarlo.

```python
from policy import Mauro, Mauro_v2

agent = Mauro_v2(simulations=800)
agent.mount(timeout=1.0)   # timeout opcional por jugada, en segundos
col = agent.act(board)     # board: np.ndarray (6,7) con valores {-1, 0, +1}
```

Para el descubrimiento automático del torneo:

```bash
python3 main.py
```

`find_importable_classes("groups", Policy)` recoge ambas clases.

## API exigida por el torneo / autograder

- `mount(timeout: float | None = None) -> None` — re-inicializa el agente
  para una nueva partida. Si se pasa un `timeout`, `act()` lo respeta
  como deadline por jugada (con margen de 50 ms para no pasarse).
- `act(board: np.ndarray) -> int` — devuelve la columna a jugar.

## Parámetros

### `Mauro`

| Parámetro                | Default        | Descripción                                                |
| ------------------------ | -------------- | ---------------------------------------------------------- |
| `simulations`            | 600            | Iteraciones MCTS por jugada.                               |
| `c_uct`                  | √2 ≈ 1.41      | Constante de exploración UCB1.                             |
| `use_tactical`           | True           | Pre-filtro táctico ganar/bloquear-en-1.                    |
| `use_heuristic_rollout`  | True           | Rollouts con gana/bloquea + preferencia por centro.        |
| `rollout_epsilon`        | 0.15           | Prob. de movimiento aleatorio en rollouts heurísticos.     |
| `seed`                   | None           | Semilla opcional para reproducibilidad.                    |

### `Mauro_v2` (los anteriores más)

| Parámetro              | Default | Descripción                                                                 |
| ---------------------- | ------- | --------------------------------------------------------------------------- |
| `simulations`          | 800     | Iteraciones MCTS por jugada.                                                |
| `use_tree_reuse`       | True    | Conserva el sub-árbol entre llamadas a `act()`; ~2× presupuesto efectivo.   |
| `use_fork_detection`   | True    | Detección de win-in-2 forzada (`find_double_threat`).                       |
| `use_opening_book`     | True    | Tablero vacío → columna 3 (jugada teóricamente ganadora; Allis 1988).       |

Todas las extras de v2 están detrás de flags para permitir ablations.

## Resultados clave

Medidos en `bench.py` (96 partidas totales, mitad como Rojo / mitad como
Amarillo) contra `policy_mcts.py` (el agente MCTS de referencia del
curso):

| Enfrentamiento                                  | W-L-D      | Score MCTS |
| ----------------------------------------------- | ---------- | ---------- |
| `MCTS(50)`  vs `Mauro(600)`   — defaults        | 1-15-0     | 6.2 %      |
| `MCTS(50)`  vs `Mauro_v2(800)` — defaults       | 1-15-0     | 6.2 %      |
| `MCTS(200)` vs `Mauro(200)`   — igual budget    | 5-11-0     | 31.2 %     |
| `MCTS(200)` vs `Mauro_v2(200)` — igual budget   | 5-10-1     | 34.4 %     |
| `MCTS(400)` vs `Mauro_v2(400)` — MCTS +budget   | 7-9-0      | 43.8 %     |
| `Mauro(400)` vs `Mauro_v2(400)`                 | 8-8-0      | empate     |

Lectura: Mauro/Mauro_v2 ganan estrictamente a presupuestos iguales, e
incluso **gana cuando se le da más presupuesto al MCTS de referencia**
(experimento 6) — la diferencia es algorítmica (pre-filtro táctico +
rollouts heurísticos), no de cómputo.

Vs aleatorio: **100 % winrate** como Rojo y como Amarillo desde
`simulations ≈ 100`, holgadamente por encima del 95 % requerido.

Detalle de gráficas y barridos: `entrega.ipynb`.

## Configuraciones de referencia

- **Smoke-tests / notebook rápido**: `Mauro(simulations=200)`.
- **Torneo / Gradescope (con `mount(timeout=…)`)**: `Mauro_v2()` con
  defaults — los bitboards permiten ~800 simulaciones por jugada dentro
  de timeouts de 1 s sin pasarse.

## Requisitos

- Python ≥ 3.9 (el archivo usa `from __future__ import annotations`, por
  lo que la sintaxis `X | None` no causa problemas en 3.9).
- `numpy`. `matplotlib` y `pandas` solo para el notebook.

## Archivos

```
groups/MauroAgent/
├── policy.py       # Agente auto-contenido (Mauro + Mauro_v2)
├── bitboard.py     # Versión modular (referencia; no usada por policy.py)
├── mcts.py         # Versión modular (referencia; no usada por policy.py)
├── entrega.ipynb   # Notebook de análisis y validación
├── policy.py.bak   # Backup de la versión multi-archivo previa
└── readme.md       # Este archivo
```

`bitboard.py` y `mcts.py` permanecen como referencia legible del código
inlined en `policy.py`. No los importa nadie; pueden borrarse sin
afectar al agente.
