# Agente Connect-4: JuanDavid

**Autor:** Juan David González Rubio  
**Curso:** Fundamentos de Inteligencia Artificial — Universidad de La Sabana 2026.1

---

## Idea principal

`JuanDavid` combina dos etapas clásicas de IA para juegos:

| Etapa | Técnica | Cuándo ocurre |
|:---|:---|:---|
| **Aprendizaje offline** | ADP (Adaptive Dynamic Programming) + Value Iteration | `mount()` — antes de jugar |
| **Planificación online** | MCTS con UCB1 | `act()` — en cada turno |

Durante `mount()` el agente simula partidas con **exploring starts** y construye estimaciones de transición y recompensa (`n_sa`, `n_sas`, `r_table`). Luego aplica Value Iteration para obtener una tabla de valores `V(s)`. En cada turno, MCTS usa esa tabla para guiar las simulaciones rollout en lugar de jugar puramente al azar.

---

## Archivos

```
juandavid/
├── policy.py        # Código completo del agente (clase JuanDavid)
├── entrega.ipynb    # Análisis experimental completo con gráficas
└── README.md        # Este archivo
```

No se requieren datos externos ni archivos adicionales. El agente es autocontenido.

---

## Requisitos

```
python >= 3.9
numpy
```

El torneo provee el paquete `connect4`. Si no está disponible, `policy.py` define un fallback local de `Policy` para permitir pruebas independientes.

---

## Uso rápido

```python
from policy import JuanDavid
import numpy as np

agente = JuanDavid(adp_episodes=300, simulations=100, seed=42)
agente.mount()  # entrenamiento offline (~1-2 segundos)

# s es un array numpy (6, 7) con 1=rojo, -1=amarillo, 0=vacío
columna = agente.act(s)
```

---

## Parámetros principales

| Parámetro | Default | Descripción |
|:---|:---:|:---|
| `adp_episodes` | 300 | Episodios de entrenamiento offline |
| `gpi_interval` | 50 | Frecuencia de Value Iteration durante entrenamiento |
| `simulations` | 100 | Simulaciones MCTS por turno |
| `gamma` | 0.95 | Factor de descuento |
| `c_uct` | √2 | Constante de exploración UCB1 |
| `seed` | None | Semilla para reproducibilidad |

La **variable numérica más importante** es `simulations`: a mayor número, mejor aprovecha la tabla `V(s)` aprendida offline, a costa de más tiempo por turno.

---

## Versiones analizadas

- **Versión A:** `simulations=50` — ~0.22 s/turno
- **Versión B:** `simulations=100` — ~0.40 s/turno ← versión final entregada al torneo

Ambas versiones ganan el 100% de las partidas contra el jugador aleatorio en ambos colores.
