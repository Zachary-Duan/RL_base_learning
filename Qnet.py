import torch
import torch.nn as nn
import torch.optim as optim

# 简单的Q网络模型
class QNetwork(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_size, 64),
            nn.ReLU(),

            nn.Linear(64, 64),
            nn.ReLU(),

            nn.Linear(64, action_size),
        )

    def forward(self, state):
        return self.network(state)
q_network = QNetwork(
    state_size=4,
    action_size=2,
)

optimizer = optim.Adam(
    q_network.parameters(),
    lr=0.001,
)

loss_function = nn.MSELoss()

state = torch.tensor(
    [0.1, -0.2, 0.05, 0.3],
    dtype=torch.float32,
)

next_state = torch.tensor(
    [0.08, -0.15, 0.06, 0.25],
    dtype=torch.float32,
)

action = 0
reward = 1.0
gamma = 0.9
terminated = False

# 当前状态所有动作的 Q 值
q_values = q_network(state)

# 取出实际动作的 Q 值
current_q = q_values[action]

# target 不参与梯度计算
with torch.no_grad():
    if terminated:
        td_target = torch.tensor(reward)
    else:
        next_q_values = q_network(next_state)
        max_next_q = torch.max(next_q_values)

        td_target = (
            reward
            + gamma * max_next_q
        )

# 计算损失
loss = loss_function(
    current_q,
    td_target,
)

# 更新神经网络
optimizer.zero_grad()
loss.backward()
optimizer.step()

print("当前 Q 值:", current_q.item())
print("TD target:", td_target.item())
print("loss:", loss.item())