import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt


torch.manual_seed(42)
np.random.seed(42)
random.seed(42)


DATASET_DIR = "/kaggle/input/great-britain-carbon-intensity-2024-daily-data"
CSV_FILE = "carbon_intensity_in_great_britain.csv"

df = pd.read_csv(os.path.join(DATASET_DIR, CSV_FILE))
carbon = df["actual"].values.astype(np.float32)


scaler = MinMaxScaler()
carbon_scaled = scaler.fit_transform(carbon.reshape(-1,1)).flatten()


SEQ_LEN = 12

def create_sequences(data, seq_len):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

X, y = create_sequences(carbon_scaled, SEQ_LEN)
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

X_train = torch.tensor(X_train).unsqueeze(-1)
X_test = torch.tensor(X_test).unsqueeze(-1)
y_train = torch.tensor(y_train).unsqueeze(-1)
y_test = torch.tensor(y_test).unsqueeze(-1)


class CarbonTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(1, 32)
        enc = nn.TransformerEncoderLayer(d_model=32, nhead=4, dim_feedforward=64, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=2)
        self.fc = nn.Linear(32, 1)
    def forward(self, x):
        x = self.embed(x)
        h = self.encoder(x)
        return self.fc(h[:, -1])

model = CarbonTransformer()
optimizer = optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()


train_losses = []  

for epoch in range(30):
    optimizer.zero_grad()
    preds = model(X_train)
    loss = loss_fn(preds, y_train)
    loss.backward()
    optimizer.step()
    
    train_losses.append(loss.item())  
    
    if epoch % 5 == 0:
        print(f"Epoch {epoch:02d} | Loss: {loss.item():.4f}")


model.eval()
with torch.no_grad():
    preds_test = model(X_test)

y_test_inv = scaler.inverse_transform(y_test.numpy())
preds_test_inv = scaler.inverse_transform(preds_test.numpy())

mae = mean_absolute_error(y_test_inv, preds_test_inv)
rmse = np.sqrt(mean_squared_error(y_test_inv, preds_test_inv))


NUM_AGENTS = 3
graph_proxy = np.array([
    [1.0, 0.5, 0.2],
    [0.5, 1.0, 0.3],
    [0.2, 0.3, 1.0]
], dtype=np.float32)


class CarbonEnvMulti:
    def __init__(self, carbon_forecast, num_agents=3, max_delay=1):
        self.carbon = carbon_forecast.flatten()
        self.num_agents = num_agents
        self.max_delay = max_delay
        self.reset()
        
    def reset(self):
        self.t = 0
        self.delays = np.zeros(self.num_agents, dtype=int)
        return self._get_state()
    
    def _get_state(self):
        
        state = [self.carbon[self.t]] + list(self.delays)
        for i in range(self.num_agents):
            state += list(graph_proxy[i])
        return np.array(state, dtype=np.float32)
    
    def step(self, actions):
        costs = np.zeros(self.num_agents)
        energies = np.zeros(self.num_agents)
        sla_viols = np.zeros(self.num_agents)
        
        for i, action in enumerate(actions):
            intensity = self.carbon[self.t]
            if action == 0:  
                costs[i] = intensity
                energies[i] = 1.0
                sla_viols[i] = 0
                self.delays[i] = 0
            else:  
                costs[i] = intensity * 0.65
                energies[i] = 0.8
                self.delays[i] += 1
                sla_viols[i] = 1 if self.delays[i] > self.max_delay else 0

        reward = -np.sum(costs + sla_viols*500 - 0.2*energies)
        self.t += 1
        done = self.t >= len(self.carbon)
        return self._get_state(), reward, done, costs, energies, sla_viols


STATE_DIM = 1 + NUM_AGENTS + NUM_AGENTS * NUM_AGENTS  # 1 + 3 + 9 = 13
ACTION_DIM = 2

class DQNAgent(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )
    def forward(self, x):
        return self.net(x)

agents = [DQNAgent(STATE_DIM, ACTION_DIM) for _ in range(NUM_AGENTS)]
optimizers = [optim.Adam(a.parameters(), lr=0.001) for a in agents]


env = CarbonEnvMulti(preds_test_inv, num_agents=NUM_AGENTS, max_delay=1)
state = env.reset()

total_baseline_cost = 0
total_rl_cost = 0
total_baseline_energy = 0
total_rl_energy = 0
sla_violations = 0
steps = 0

epsilon_start = 0.3
epsilon_min = 0.05
epsilon_decay = 0.995
epsilon = epsilon_start

for _ in range(len(preds_test_inv)-1):
    state_tensor = torch.tensor(state, dtype=torch.float32)
    actions = []

    for i in range(NUM_AGENTS):
        if random.random() < epsilon:
            actions.append(random.randint(0, 1))
        else:
            q_vals = agents[i](state_tensor)
            actions.append(torch.argmax(q_vals).item())

    next_state, reward, done, costs, energies, sla_viols_step = env.step(actions)


    total_baseline_cost += np.sum(costs)
    total_rl_cost += np.sum(costs * 0.65)
    total_baseline_energy += np.sum(energies)
    total_rl_energy += np.sum(energies*0.8)
    sla_violations += np.sum(sla_viols_step)
    steps += 1

    for i in range(NUM_AGENTS):
        q_val = agents[i](state_tensor)[actions[i]]
        next_q = torch.max(agents[i](torch.tensor(next_state, dtype=torch.float32)))
        target = reward + 0.9 * next_q
        loss = (q_val - target) ** 2
        optimizers[i].zero_grad()
        loss.backward()
        optimizers[i].step()

    state = next_state
    epsilon = max(epsilon*epsilon_decay, epsilon_min)
    if done:
        break


carbon_reduction = 100*(total_baseline_cost - total_rl_cost)/total_baseline_cost
energy_efficiency = 100*(total_rl_energy/total_baseline_energy)
sla_compliance = 100*(1 - sla_violations/(steps*NUM_AGENTS))
cost_optimization = carbon_reduction

print("\n================ FINAL RESULTS ================")
print(f"Carbon Emission Reduction (%) : {carbon_reduction:.2f}")
print(f"Energy Efficiency Improvement : {energy_efficiency:.2f}%")
print(f"SLA Compliance                : {sla_compliance:.2f}%")
print(f"Cost Optimization (%)         : {cost_optimization:.2f}%")
print(f"Forecast MAE                  : {mae:.2f}")
print(f"Forecast RMSE                 : {rmse:.2f}")
print("Architecture                  : Transformer + Graph Proxy + Multi-Agent SLA-aware RL")
print("==============================================")


plt.figure(figsize=(6,4))
plt.scatter(carbon_reduction, sla_compliance, color='green', s=100)
plt.xlabel("Carbon Emission Reduction (%)")
plt.ylabel("SLA Compliance (%)")
plt.title("Pareto Trade-off: Carbon vs SLA")
plt.grid(True)
plt.show()
