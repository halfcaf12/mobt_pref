import numpy as np
from utils.data_structures import PairwiseData


def cycle_rate(data: PairwiseData) -> float:
    """
    Compute global average cycle rate over users.
    For each user, build majority preference graph over items and count
    directed 3-cycles (a > b, b > c, c > a or reverse).
    """
    X = data.X
    M = X.shape[0]
    n_users = data.n_users

    user_ids = data.user_ids
    i_idx = data.i_idx
    k_idx = data.k_idx
    y = data.y

    total_cycles = 0
    total_triples = 0

    for u in range(n_users):
        mask = (user_ids == u)
        if not mask.any():
            continue
        wins = np.zeros((M, M), dtype=np.int32)
        for i, j, lab in zip(i_idx[mask], k_idx[mask], y[mask]):
            if lab == 1:
                wins[i, j] += 1
            else:
                wins[j, i] += 1
        pref = (wins > wins.T).astype(np.int8)

        cycles_u = 0
        triples_u = 0
        for a in range(M):
            for b in range(a + 1, M):
                for c in range(b + 1, M):
                    # check cycles in this triple
                    # a>b, b>c, c>a OR reverse
                    if pref[a, b] and pref[b, c] and pref[c, a]:
                        cycles_u += 1
                    elif pref[b, a] and pref[c, b] and pref[a, c]:
                        cycles_u += 1
                    triples_u += 1
        total_cycles += cycles_u
        total_triples += triples_u

    if total_triples == 0:
        return 0.0
    return total_cycles / total_triples
