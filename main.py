import flwr as fl
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np, random, os
import matplotlib.pyplot as plt
import pandas as pd

# ------------------ 可调参数 ------------------
NUM_CLIENTS = 5
ROUNDS = 5
LOCAL_EPOCHS = 1
BATCH_SIZE = 64
IID = True  # 先用 IID，后续可改成非IID
SEED = 42
# ---------------------------------------------

torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 简单CNN
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x)); x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2); x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x)); x = F.dropout(x, 0.25, training=self.training)
        return self.fc2(x)

# 数据
transform = transforms.Compose([transforms.ToTensor()])
trainset = datasets.MNIST(root="data", train=True, download=True, transform=transform)
testset  = datasets.MNIST(root="data", train=False, download=True, transform=transform)

def split_indices(n, k):
    idx = np.arange(n)
    np.random.shuffle(idx)
    return np.array_split(idx, k)

def noniid_split(trainset, k):
    # 简单非IID：按标签块分配
    targets = np.array(trainset.targets)
    idx_by_class = [np.where(targets==c)[0] for c in range(10)]
    for arr in idx_by_class: np.random.shuffle(arr)
    shards = []
    for c in range(10):
        part = np.array_split(idx_by_class[c], k)
        shards.append(part)
    clients = []
    for i in range(k):
        client_idx = np.concatenate([shards[c][i] for c in range(10)])
        np.random.shuffle(client_idx)
        clients.append(client_idx)
    return clients

if IID:
    client_indices = split_indices(len(trainset), NUM_CLIENTS)
else:
    client_indices = noniid_split(trainset, NUM_CLIENTS)

# 评估函数（集中评估）
def get_eval_fn():
    testloader = DataLoader(testset, batch_size=512, shuffle=False)

    def evaluate(server_round, parameters, config):
        model = Net().to(device)
        # 加载参数
        params_dict = zip(model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        correct, loss_sum, n = 0, 0.0, 0
        with torch.no_grad():
            for x, y in testloader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = F.cross_entropy(logits, y, reduction="sum")
                loss_sum += loss.item()
                pred = logits.argmax(dim=1)
                correct += (pred == y).sum().item()
                n += y.size(0)
        acc = correct / n
        return loss_sum / n, {"accuracy": acc}

    return evaluate

# 客户端定义
class MNISTClient(fl.client.NumPyClient):
    def __init__(self, cid):
        self.cid = cid
        self.model = Net().to(device)
        idx = client_indices[int(cid)]
        self.trainloader = DataLoader(Subset(trainset, idx), batch_size=BATCH_SIZE, shuffle=True)

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def fit(self, parameters, config):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)

        self.model.train()
        opt = torch.optim.SGD(self.model.parameters(), lr=0.01, momentum=0.9)
        for _ in range(LOCAL_EPOCHS):
            for x, y in self.trainloader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = F.cross_entropy(self.model(x), y)
                loss.backward(); opt.step()

        return self.get_parameters({}), len(self.trainloader.dataset), {}

    def evaluate(self, parameters, config):
        # 本地评估可选，这里返回 0
        return 0.0, 0, {}

def client_fn(cid: str):
    return MNISTClient(cid)

# FedAvg 策略，聚合 accuracy
strategy = fl.server.strategy.FedAvg(
    fraction_fit=1.0,
    fraction_evaluate=0.0,
    min_fit_clients=NUM_CLIENTS,
    min_available_clients=NUM_CLIENTS,
    evaluate_fn=get_eval_fn(),
)

# 运行模拟
history = fl.simulation.start_simulation(
    client_fn=client_fn,
    num_clients=NUM_CLIENTS,
    config=fl.server.ServerConfig(num_rounds=ROUNDS),
    strategy=strategy,
)


# ---------- 保存与可视化（修复版） ----------
acc_pairs = history.metrics_centralized.get("accuracy", [])
if not acc_pairs:
    raise RuntimeError("No accuracy metrics found in history.")

rounds, accs = zip(*acc_pairs)  # e.g. (0,0.113),(1,0.9224),...
rounds, accs = list(rounds), list(accs)

# 保存 CSV
df = pd.DataFrame({"round": rounds, "accuracy": accs})
df.to_csv("results.csv", index=False)

# 画图
plt.figure()
plt.plot(rounds, accs, marker="o")
plt.xlabel("Communication Rounds")
plt.ylabel("Test Accuracy")
plt.title("FedAvg on MNIST")
plt.grid(True)
plt.savefig("result_accuracy.png", dpi=150)
print("Saved results.csv and result_accuracy.png")
