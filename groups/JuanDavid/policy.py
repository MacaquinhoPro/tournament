import math
import numpy as np

try:
    from connect4.policy import Policy
except Exception:
    try:
        import sys, os
        _cur = globals().get("__file__")
        if _cur:
            for _p in [os.path.dirname(os.path.abspath(_cur)),
                       os.path.dirname(os.path.dirname(os.path.abspath(_cur))),
                       os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(_cur))))]:
                if os.path.isfile(os.path.join(_p, "connect4", "policy.py")):
                    sys.path.insert(0, _p)
                    break
        from connect4.policy import Policy
    except Exception:
        from abc import ABC, abstractmethod
        class Policy(ABC):
            @abstractmethod
            def mount(self, timeout=None): pass
            @abstractmethod
            def act(self, s): pass

ROWS, COLS = 6, 7
CENTER = 3
GAMMA = 0.95
EPSILON = 1e-3
R_WIN = 1.0
R_SHAPE = 0.1


def _horizon_t(gamma=GAMMA, epsilon=EPSILON, r_max=R_WIN):
    if gamma >= 1.0:
        return 200
    return math.ceil(math.log(epsilon * (1 - gamma) / (2 * r_max)) / math.log(gamma))


def _player(board):
    return -1 if int(np.sum(board == -1)) == int(np.sum(board == 1)) else 1


def _legal(board):
    return [c for c in range(COLS) if board[0, c] == 0]


def _drop_inplace(board, col, player):
    for r in range(ROWS - 1, -1, -1):
        if board[r, col] == 0:
            board[r, col] = player
            return r
    return -1


def _winner_at(board, r, c):
    p = board[r, c]
    if p == 0:
        return 0
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        cnt = 1
        for s in (1, -1):
            nr, nc = r + dr * s, c + dc * s
            while 0 <= nr < ROWS and 0 <= nc < COLS and board[nr, nc] == p:
                cnt += 1
                nr += dr * s
                nc += dc * s
        if cnt >= 4:
            return int(p)
    return 0


def _imm_win(board, player):
    for c in range(COLS):
        if board[0, c] != 0:
            continue
        row = _drop_inplace(board, c, player)
        w = _winner_at(board, row, c)
        board[row, c] = 0
        if w == player:
            return c
    return -1


def _key(board):
    return board.tobytes()


def _shape_reward(board, r, c, player):
    score = 0.0
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        cnt = 1
        for s in (1, -1):
            nr, nc = r + dr * s, c + dc * s
            while 0 <= nr < ROWS and 0 <= nc < COLS and board[nr, nc] == player:
                cnt += 1
                nr += dr * s
                nc += dc * s
        if cnt == 3:
            score += R_SHAPE
        opp = -player
        cnt_opp = 0
        for rr in range(ROWS):
            for cc in range(COLS):
                if board[rr, cc] == opp:
                    for dr2, dc2 in ((0, 1), (1, 0), (1, 1), (1, -1)):
                        c2 = 1
                        for s in (1, -1):
                            nr2, nc2 = rr + dr2 * s, cc + dc2 * s
                            while 0 <= nr2 < ROWS and 0 <= nc2 < COLS and board[nr2, nc2] == opp:
                                c2 += 1
                                nr2 += dr2 * s
                                nc2 += dc2 * s
                        if c2 == 3:
                            cnt_opp += 1
        if cnt_opp > 0:
            score -= R_SHAPE * 0.5
        break
    return score


def _exploring_start(rng):
    board = np.zeros((ROWS, COLS), dtype=np.int8)
    k = int(rng.integers(0, 11))
    for _ in range(k):
        mvs = _legal(board)
        if not mvs:
            break
        me = _player(board)
        col = int(rng.choice(mvs))
        row = _drop_inplace(board, col, me)
        if _winner_at(board, row, col) != 0:
            board[row, col] = 0
            break
    return board


def _evmc_adp_episode(rng, n_sa, n_sas, r_table, use_exploring_starts=True):
    if use_exploring_starts:
        board = _exploring_start(rng)
    else:
        board = np.zeros((ROWS, COLS), dtype=np.int8)

    traj = []

    while True:
        mvs = _legal(board)
        if not mvs:
            break
        me = _player(board)

        win = _imm_win(board, me)
        if win >= 0:
            col = win
        else:
            blk = _imm_win(board, -me)
            if blk >= 0:
                col = blk
            elif rng.random() < 0.15:
                col = int(rng.choice(mvs))
            else:
                k = _key(board)
                best_col, best_v = mvs[0], -1e9
                for c in mvs:
                    cnt = n_sa.get((k, c), 0)
                    v = r_table.get((k, c), 0.0) / cnt if cnt > 0 else 0.0
                    if v > best_v:
                        best_v = v
                        best_col = c
                col = best_col

        k_before = _key(board)
        row = _drop_inplace(board, col, me)
        sr = _shape_reward(board, row, col, me)
        wv = _winner_at(board, row, col)
        traj.append((k_before, col, me, sr))
        if wv != 0:
            break

    replay = np.zeros((ROWS, COLS), dtype=np.int8)
    term_w = 0
    for i, (_, col, player, _) in enumerate(traj):
        row2 = _drop_inplace(replay, col, player)
        if i == len(traj) - 1:
            term_w = _winner_at(replay, row2, col)

    board2 = np.zeros((ROWS, COLS), dtype=np.int8)
    for i, (k_b, col, player, sr) in enumerate(traj):
        _drop_inplace(board2, col, player)
        k_after = _key(board2)
        n_sa[(k_b, col)] = n_sa.get((k_b, col), 0) + 1
        n_sas[(k_b, col, k_after)] = n_sas.get((k_b, col, k_after), 0) + 1
        term_r = float(term_w * player) if i == len(traj) - 1 else 0.0
        r_table[(k_b, col)] = r_table.get((k_b, col), 0.0) + term_r + sr


def _value_iteration(n_sa, n_sas, r_table, gamma, steps):
    sa_nexts = {}
    for (k, col, k2), cnt in n_sas.items():
        total = n_sa.get((k, col), 1)
        if (k, col) not in sa_nexts:
            sa_nexts[(k, col)] = []
        sa_nexts[(k, col)].append((k2, cnt / total))

    state_actions = {}
    for (k, col) in n_sa:
        if k not in state_actions:
            state_actions[k] = []
        state_actions[k].append(col)

    V = {k: 0.0 for k in state_actions}

    for _ in range(steps):
        V_new = {}
        for k, actions in state_actions.items():
            best = -1e9
            for col in actions:
                sa = (k, col)
                cnt = n_sa.get(sa, 0)
                if cnt == 0:
                    continue
                r_avg = r_table.get(sa, 0.0) / cnt
                ev = sum(p * V.get(k2, 0.0) for k2, p in sa_nexts.get(sa, []))
                val = r_avg + gamma * ev
                if val > best:
                    best = val
            V_new[k] = best
        V = V_new

    return V


class _Node:
    __slots__ = ("board", "to_move", "parent", "action", "children", "untried", "visits", "value")

    def __init__(self, board, to_move, parent=None, action=None):
        self.board = board
        self.to_move = to_move
        self.parent = parent
        self.action = action
        self.children = []
        self.untried = _legal(board)
        self.visits = 0
        self.value = 0.0


def _select(root, c_uct):
    node = root
    while not node.untried and node.children:
        log_n = math.log(node.visits + 1)
        best, best_s = node.children[0], -1e9
        for ch in node.children:
            if ch.visits == 0:
                best = ch
                break
            s = ch.value / ch.visits + c_uct * math.sqrt(log_n / ch.visits)
            if s > best_s:
                best, best_s = ch, s
        node = best
    return node


def _expand(node, rng):
    idx = int(rng.integers(len(node.untried)))
    action = node.untried.pop(idx)
    nb = node.board.copy()
    _drop_inplace(nb, action, node.to_move)
    child = _Node(nb, -node.to_move, parent=node, action=action)
    node.children.append(child)
    return child


def _simulate(board_in, to_move, rng, V):
    board = board_in.copy()
    for _ in range(ROWS * COLS):
        mvs = _legal(board)
        if not mvs:
            return 0
        win = _imm_win(board, to_move)
        if win >= 0:
            col = win
        else:
            blk = _imm_win(board, -to_move)
            if blk >= 0:
                col = blk
            elif rng.random() < 0.25:
                col = int(rng.choice(mvs))
            else:
                best_col, best_v = mvs[0], -1e9
                for c in mvs:
                    nb = board.copy()
                    r2 = _drop_inplace(nb, c, to_move)
                    w2 = _winner_at(nb, r2, c)
                    if w2 == to_move:
                        best_col = c
                        break
                    v = V.get(_key(nb), 0.0) * to_move
                    if v > best_v:
                        best_v = v
                        best_col = c
                col = best_col
        row = _drop_inplace(board, col, to_move)
        w = _winner_at(board, row, col)
        if w != 0:
            return w
        to_move = -to_move
    return 0


def _backprop(node, result):
    cur = node
    while cur is not None:
        cur.visits += 1
        if cur.parent is not None:
            cur.value += float(result * (-cur.to_move))
        cur = cur.parent


class JuanDavid(Policy):

    def __init__(self, adp_episodes=300, gpi_interval=50, vi_steps=None,
                 simulations=100, gamma=GAMMA, epsilon=EPSILON,
                 c_uct=math.sqrt(2), seed=None):
        self.adp_episodes = adp_episodes
        self.gpi_interval = gpi_interval
        self.gamma = gamma
        self.epsilon = epsilon
        T = _horizon_t(gamma, epsilon)
        self.vi_steps = vi_steps if vi_steps is not None else min(T, 20)
        self.simulations = simulations
        self.c_uct = c_uct
        self._seed = seed
        self.V = {}
        self.rng = np.random.default_rng(seed)

    def mount(self, timeout=None):
        self.rng = np.random.default_rng(self._seed)
        n_sa = {}
        n_sas = {}
        r_table = {}
        for ep in range(1, self.adp_episodes + 1):
            _evmc_adp_episode(self.rng, n_sa, n_sas, r_table, use_exploring_starts=True)
            if ep % self.gpi_interval == 0:
                self.V = _value_iteration(n_sa, n_sas, r_table, self.gamma, self.vi_steps)
        self.V = _value_iteration(n_sa, n_sas, r_table, self.gamma, self.vi_steps)

    def act(self, s):
        board = np.asarray(s, dtype=np.int8)
        me = _player(board)
        opp = -me

        win = _imm_win(board, me)
        if win >= 0:
            return int(win)
        blk = _imm_win(board, opp)
        if blk >= 0:
            return int(blk)

        root = _Node(board.copy(), to_move=me)
        for _ in range(self.simulations):
            leaf = _select(root, self.c_uct)
            if leaf.untried:
                leaf = _expand(leaf, self.rng)
            result = _simulate(leaf.board, leaf.to_move, self.rng, self.V)
            _backprop(leaf, result)

        if not root.children:
            mvs = _legal(board)
            return int(self.rng.choice(mvs)) if mvs else CENTER

        return int(max(root.children, key=lambda n: n.visits).action)
