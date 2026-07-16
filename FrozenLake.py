import gymnasium as gym
import numpy as np

env = gym.make(
    "FrozenLake-v1",
    map_name="4x4",
    is_slippery=True,
)


def choose_action(q_table, state, epsilon, rng):
    if rng.random() < epsilon:
        return int(rng.integers(q_table.shape[1]))

    return int(np.argmax(q_table[state]))


def update_q(
    q_table,
    state,
    action,
    reward,
    next_state,
    terminated,
    alpha,
    gamma,
):
    if terminated:
        target = reward
    else:
        target = reward + gamma * np.max(q_table[next_state])

    td_error = target - q_table[state, action]
    q_table[state, action] += alpha * td_error


n_states = env.observation_space.n
n_actions = env.action_space.n

q_table = np.zeros((n_states, n_actions))

n_episodes = 50000
alpha = 0.1
gamma = 0.99

epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.998

training_seed = 42


rng = np.random.default_rng(training_seed)


for episode in range(n_episodes):
    state, info = env.reset(
        seed = training_seed + episode
    )
    done = False

    while not done:
        action = choose_action(
            q_table,
            state,
            epsilon,
            rng,
        )

        (
            next_state,
            reward,
            terminated,
            truncated,
            info,
        ) = env.step(action)

        update_q(
            q_table=q_table,
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            terminated=terminated,
            alpha=alpha,
            gamma=gamma,
        )

        state = next_state
        done = terminated or truncated

    epsilon = max(
        epsilon_min,
        epsilon * epsilon_decay,
    )


def evaluate(env, q_table, n_episodes=100):
    successes = 0

    for episode in range(n_episodes):
        state, info = env.reset(seed=10_000 + episode)
        done = False

        while not done:
            # 评估时不探索
            action = int(np.argmax(q_table[state]))

            (
                next_state,
                reward,
                terminated,
                truncated,
                info,
            ) = env.step(action)

            state = next_state
            done = terminated or truncated

        if reward == 1:
            successes += 1

    return successes / n_episodes


success_rate = evaluate(
    env,
    q_table,
    n_episodes=1000,
)

print("Success rate:", success_rate)
print(np.argmax(q_table, axis=1).reshape(4, 4))


np.set_printoptions(precision=6, suppress=True)

print("State 0 Q-values:", q_table[0])
print("State 10 Q-values:", q_table[10])