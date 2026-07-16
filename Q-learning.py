import numpy as np

n_states = 3
n_actions = 2 

q_table = np.zeros((n_states, n_actions))
print(q_table)

rng = np.random.default_rng(42)

def q_update(q_table,
             state,
             action,
             reward,
             next_state,
             terminated,
             alpha,
             gamma):
    if terminated:
        target = reward
    else:
        target = reward + gamma * np.max(q_table[next_state])

    td_error = target - q_table[state, action]

    q_table[state, action] += alpha * td_error

    return td_error

def choose_action(q_table, state, epsilon,rng):
    if rng.random() < epsilon:
        return rng.integers(q_table.shape[1])
    else:
        return np.argmax(q_table[state])
    
action = choose_action(q_table, state=0, epsilon=0.1,rng = rng)

