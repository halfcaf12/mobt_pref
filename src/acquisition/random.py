import numpy as np


def sample_random_batch(M: int,
                        n_users: int,
                        batch_size: int,
                        rng: np.random.Generator):
    user_ids = rng.integers(0, n_users, size=batch_size, dtype=np.int32)
    i_idx = np.zeros(batch_size, dtype=np.int32)
    k_idx = np.zeros(batch_size, dtype=np.int32)

    for b in range(batch_size):
        i = rng.integers(0, M)
        k = rng.integers(0, M - 1)
        if k >= i:
            k += 1
        i_idx[b] = i
        k_idx[b] = k

    return user_ids, i_idx, k_idx
