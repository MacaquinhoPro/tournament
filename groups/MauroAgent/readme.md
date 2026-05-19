# MauroAgent — Connect-4 con MCTS + UCT

Agente para el reto de Connect-4 (Fundamentos de IA, 2026.1, Universidad de
La Sabana).

## Idea principal

El agente decide cada jugada **online** mediante **Monte-Carlo Tree Search**
con la fórmula **UCT (UCB1)** sobre el Alternating Markov Game inducido por
el tablero. Encima de ese núcleo se aplican dos sub-estrategias
configurables:

1. **Pre-filtro táctico** — antes de invocar MCTS, si hay un movimiento
   ganador en 1, se toma; si el rival amenaza un connect-4 en su próximo
   turno, se bloquea. Esto cierra el modo de fallo clásico de MCTS con
   pocos rollouts.
2. **Rollouts heurísticos ε-greedy** — durante los playouts se aplica
   gana/bloquea-en-1, preferencia por la columna central, y con
   probabilidad `ε` un movimiento aleatorio para preservar exploración.

## Cómo se distingue de los otros agentes del grupo

Los tres agentes existentes en `groups/` (`Aha`, `Hello`, `OhYes`) son
políticas **uniformes aleatorias**. Este agente es conceptualmente
diferente en al menos tres aspectos: búsqueda guiada por simulación
(MCTS), tree policy con UCB1, y playouts informados con detección de
amenazas.

## Uso

El agente se descubre automáticamente con
`find_importable_classes("groups", Policy)` en `main.py`. Para correr el
torneo completo (incluye Mauro):

```bash
python3 main.py
```

Para el análisis empírico (gráficas, ablations, barridos numéricos):

```bash
jupyter notebook groups/MauroAgent/entrega.ipynb
```

## Parámetros

| Parámetro                | Default        | Descripción                                                |
| ------------------------ | -------------- | ---------------------------------------------------------- |
| `simulations`            | 600            | Iteraciones MCTS por jugada.                               |
| `c_uct`                  | √2 ≈ 1.41      | Constante de exploración UCB1.                             |
| `use_tactical`           | True           | Pre-filtro táctico ganar/bloquear-en-1.                    |
| `use_heuristic_rollout`  | True           | Rollouts con gana/bloquea + preferencia por centro.        |
| `rollout_epsilon`        | 0.15           | Prob. de movimiento aleatorio en rollouts heurísticos.     |
| `seed`                   | None           | Semilla opcional para reproducibilidad.                    |

### Configuraciones de referencia

- **Fast play** (notebook, smoke-tests): `Mauro(simulations=300)`.
- **Tournament strength** (entrega final): `Mauro(simulations=800)`.

## Resultados clave

- Contra el aleatorio: **100% winrate** como Rojo y como Amarillo desde
  `simulations≈100` (cumple con margen el pre-requisito del reto).
- Self-play: la ventaja del primer movimiento es notable (consistente con
  la teoría de Connect-4 — Allis 1988).
- El `simulations` muestra rendimientos decrecientes a partir de ~400 →
  motivación principal para las mejoras propuestas (bitboards, tree
  reuse, RAVE).

Detalle completo de gráficas y barridos: `entrega.ipynb`.

## Requisitos

- Python ≥ 3.10 (el repo usa sintaxis `np.ndarray | None` en
  `connect_state.py`).
- `numpy`, `matplotlib`, `pandas` (los dos últimos sólo para el notebook).

## Archivos

```
groups/MauroAgent/
├── policy.py       # Agente Mauro (MCTS + UCT)
├── entrega.ipynb   # Notebook de análisis y validación
└── readme.md       # Este archivo
```
