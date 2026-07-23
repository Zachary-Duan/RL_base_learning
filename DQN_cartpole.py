import math
import random
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# =========================
# 1. 超参数
# =========================

SEED = 42

NUM_EPISODES = 500

GAMMA = 0.99
LEARNING_RATE = 0.001

BATCH_SIZE = 64
REPLAY_CAPACITY = 50_000
LEARNING_STARTS = 1_000

TARGET_UPDATE_STEPS = 500

EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 5_000

DEVICE = torch.device("cpu")


# =========================
# 2. 固定随机种子
# =========================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

rng = np.random.default_rng(SEED)


# =========================
# 3. Q 网络
# =========================

class QNetwork(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, action_size),
        )

    def forward(self, state):
        return self.network(state)


# =========================
# 4. Replay Buffer
# =========================

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state,
        action,
        reward,
        next_state,
        terminated,
    ):
        self.buffer.append(
            (
                np.asarray(state, dtype=np.float32),
                int(action),
                float(reward),
                np.asarray(next_state, dtype=np.float32),
                bool(terminated),
            )
        )

    def sample(self, batch_size):
        batch = random.sample(
            self.buffer,
            batch_size,
        )

        (
            states,
            actions,
            rewards,
            next_states,
            terminated,
        ) = zip(*batch)

        states = torch.tensor(
            np.asarray(states),
            dtype=torch.float32,
            device=DEVICE,
        )

        actions = torch.tensor(
            actions,
            dtype=torch.long,
            device=DEVICE,
        )

        rewards = torch.tensor(
            rewards,
            dtype=torch.float32,
            device=DEVICE,
        )

        next_states = torch.tensor(
            np.asarray(next_states),
            dtype=torch.float32,
            device=DEVICE,
        )

        terminated = torch.tensor(
            terminated,
            dtype=torch.float32,
            device=DEVICE,
        )

        return (
            states,
            actions,
            rewards,
            next_states,
            terminated,
        )

    def __len__(self):
        return len(self.buffer)


# =========================
# 5. epsilon 衰减
# =========================

def get_epsilon(step):
    return (
        EPSILON_END
        + (EPSILON_START - EPSILON_END)
        * math.exp(-step / EPSILON_DECAY)
    )


# =========================
# 6. epsilon-greedy 选动作
# =========================

def choose_action(
    online_network,
    state,
    epsilon,
    action_size,
):
    if rng.random() < epsilon:
        return int(rng.integers(action_size))

    state_tensor = torch.tensor(
        state,
        dtype=torch.float32,
        device=DEVICE,
    ).unsqueeze(0)

    with torch.no_grad():
        q_values = online_network(state_tensor)

    return int(torch.argmax(q_values, dim=1).item())


# =========================
# 7. 用一个 batch 训练网络
# =========================

def optimize_model(
    online_network,
    target_network,
    optimizer,
    replay_buffer,
):
    if len(replay_buffer) < LEARNING_STARTS:
        return None

    (
        states,
        actions,
        rewards,
        next_states,
        terminated,
    ) = replay_buffer.sample(BATCH_SIZE)

    # Online Network 计算当前 Q(S,A)
    all_current_q = online_network(states)

    current_q = all_current_q.gather(
        dim=1,
        index=actions.unsqueeze(1),
    ).squeeze(1)

    # Target Network 计算 TD target
    '''with torch.no_grad():
        all_next_q = target_network(next_states)

        max_next_q = all_next_q.max(
            dim=1
        ).values

        td_targets = (
            rewards
            + GAMMA
            * (1.0 - terminated)
            * max_next_q
        )'''
    with torch.no_grad():
        #第一步 online选择动作
        online_next_q = online_network(next_states)
        next_actions = online_next_q.argmax(dim=1, keepdim=True)

        # 第二步 target 评价动作
        target_next_q = target_network(next_states)

        selected_next_q = target_next_q.gather(dim=1, index=next_actions).squeeze(1)

        #第三步 计算double DQN的TD target
        td_targets = rewards + GAMMA * (1.0 - terminated) * selected_next_q


    # Huber loss
    loss = F.smooth_l1_loss(
        current_q,
        td_targets,
    )

    optimizer.zero_grad()
    loss.backward()

    # 避免梯度过大
    torch.nn.utils.clip_grad_norm_(
        online_network.parameters(),
        max_norm=10.0,
    )

    optimizer.step()

    return float(loss.item())


# =========================
# 8. 评估 greedy 策略
# =========================

def evaluate(
    online_network,
    n_episodes=20,
):
    eval_env = gym.make("CartPole-v1")

    rewards = []

    online_network.eval()

    for episode in range(n_episodes):
        state, info = eval_env.reset(
            seed=SEED + 10_000 + episode
        )

        episode_reward = 0.0

        while True:
            state_tensor = torch.tensor(
                state,
                dtype=torch.float32,
                device=DEVICE,
            ).unsqueeze(0)

            with torch.no_grad():
                q_values = online_network(
                    state_tensor
                )

                action = int(
                    torch.argmax(
                        q_values,
                        dim=1,
                    ).item()
                )

            (
                next_state,
                reward,
                terminated,
                truncated,
                info,
            ) = eval_env.step(action)

            episode_reward += reward
            state = next_state

            if terminated or truncated:
                break

        rewards.append(episode_reward)

    eval_env.close()
    online_network.train()

    return float(np.mean(rewards))


# =========================
# 9. 主训练过程
# =========================

def main():
    env = gym.make("CartPole-v1")

    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n

    print("状态维度:", state_size)
    print("动作数量:", action_size)

    online_network = QNetwork(
        state_size,
        action_size,
    ).to(DEVICE)

    target_network = QNetwork(
        state_size,
        action_size,
    ).to(DEVICE)

    # 初始时两个网络参数完全相同
    target_network.load_state_dict(
        online_network.state_dict()
    )

    # Target Network 不需要计算梯度
    target_network.eval()

    optimizer = optim.Adam(
        online_network.parameters(),
        lr=LEARNING_RATE,
    )

    replay_buffer = ReplayBuffer(
        REPLAY_CAPACITY
    )

    episode_rewards = []
    recent_losses = []

    global_step = 0

    for episode in range(1, NUM_EPISODES + 1):
        state, info = env.reset(
            seed=SEED + episode
        )

        episode_reward = 0.0

        while True:
            epsilon = get_epsilon(global_step)

            action = choose_action(
                online_network=online_network,
                state=state,
                epsilon=epsilon,
                action_size=action_size,
            )

            (
                next_state,
                reward,
                terminated,
                truncated,
                info,
            ) = env.step(action)

            # 注意：这里保存 terminated，
            # 而不是 terminated or truncated。
            replay_buffer.push(
                state=state,
                action=action,
                reward=reward,
                next_state=next_state,
                terminated=terminated,
            )

            loss = optimize_model(
                online_network=online_network,
                target_network=target_network,
                optimizer=optimizer,
                replay_buffer=replay_buffer,
            )

            if loss is not None:
                recent_losses.append(loss)

            state = next_state
            episode_reward += reward
            global_step += 1

            # 定期同步 Target Network
            if (
                global_step
                % TARGET_UPDATE_STEPS
                == 0
            ):
                target_network.load_state_dict(
                    online_network.state_dict()
                )

            if terminated or truncated:
                break

        episode_rewards.append(episode_reward)

        if episode % 20 == 0:
            average_reward = np.mean(
                episode_rewards[-20:]
            )

            if recent_losses:
                average_loss = np.mean(
                    recent_losses[-100:]
                )
            else:
                average_loss = 0.0

            print(
                f"Episode {episode:3d} | "
                f"平均奖励 {average_reward:6.1f} | "
                f"epsilon {epsilon:.3f} | "
                f"loss {average_loss:.4f} | "
                f"buffer {len(replay_buffer)}"
            )

    env.close()

    # 保存模型
    torch.save(
        online_network.state_dict(),
        "dqn_cartpole.pt",
    )

    print("\n模型已保存到 dqn_cartpole.pt")

    evaluation_reward = evaluate(
        online_network,
        n_episodes=20,
    )

    print(
        "关闭探索后的平均评估奖励:",
        evaluation_reward,
    )


if __name__ == "__main__":
    main()