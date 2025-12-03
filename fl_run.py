# import argparse, time, os, warnings, math
# import numpy as np
# import pandas as pd
# import torch, torch.nn as nn, torch.nn.functional as F
# from torch.utils.data import DataLoader, Subset
# from torchvision import datasets, transforms

# warnings.filterwarnings("ignore", category=DeprecationWarning)

# # 尝试导入 Opacus（仅 E3 需要）
# try:
#     from opacus import PrivacyEngine
#     OPACUS = True
# except Exception:
#     OPACUS = False


# # ========== 模型 ==========
# class CNN(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.conv1 = nn.Conv2d(1, 32, 3, 1)
#         self.conv2 = nn.Conv2d(32, 64, 3, 1)
#         self.fc1 = nn.Linear(9216, 128)
#         self.fc2 = nn.Linear(128, 10)

#     def forward(self, x):
#         x = F.relu(self.conv1(x))
#         x = F.relu(self.conv2(x))
#         x = F.max_pool2d(x, 2)
#         x = torch.flatten(x, 1)
#         x = F.relu(self.fc1(x))
#         return self.fc2(x)


# # ========== 数据与划分 ==========
# def load_data(root="./data"):
#     tfm = transforms.Compose([transforms.ToTensor()])
#     train = datasets.MNIST(root, train=True, download=True, transform=tfm)
#     test = datasets.MNIST(root, train=False, download=True, transform=tfm)
#     return train, test


# def dirichlet_split(trainset, n_clients=5, alpha=0.5, seed=42):
#     """
#     alpha 越小 非IID越强；alpha>=9 近似 IID
#     """
#     rng = np.random.default_rng(seed)
#     labels = np.asarray(trainset.targets)  # 兼容 numpy 2.x
#     idx_by_cls = [np.where(labels == c)[0] for c in range(10)]
#     client_indices = [[] for _ in range(n_clients)]

#     if alpha >= 9:
#         # 近似 IID：各类平均切分
#         for c in range(10):
#             idxs = idx_by_cls[c]
#             parts = np.array_split(idxs, n_clients)
#             for i, p in enumerate(parts):
#                 client_indices[i].extend(p.tolist())
#         return [Subset(trainset, idxs) for idxs in client_indices]

#     for c in range(10):
#         idxs = idx_by_cls[c]
#         n = len(idxs)
#         props = rng.dirichlet([alpha] * n_clients)
#         # 随机打乱后按配比切
#         perm = rng.permutation(n)
#         borders = (np.cumsum(props) * n).astype(int)[:-1]
#         splits = np.split(idxs[perm], borders)
#         for i, sp in enumerate(splits):
#             client_indices[i].extend(sp.tolist())
#     return [Subset(trainset, idxs) for idxs in client_indices]


# # ========== 评估 ==========
# @torch.no_grad()
# def evaluate(state_dict, test_loader, device):
#     model = CNN().to(device)
#     model.load_state_dict(state_dict)
#     model.eval()

#     total = 0
#     correct = 0
#     loss_sum = 0.0
#     for x, y in test_loader:
#         x, y = x.to(device), y.to(device)
#         out = model(x)
#         loss = F.cross_entropy(out, y, reduction="sum")
#         pred = out.argmax(1)
#         correct += (pred == y).sum().item()
#         total += y.size(0)
#         loss_sum += loss.item()

#     acc = correct / total
#     avg_loss = loss_sum / total
#     return acc, avg_loss


# # ========== 客户端本地训练（支持 FedProx 与 DP） ==========
# def local_train(global_state, dataset, epochs, batch, lr, mu, dp_cfg, device):
#     model = CNN().to(device)
#     model.load_state_dict(global_state)
#     model.train()

#     loader = DataLoader(dataset, batch_size=batch, shuffle=True, drop_last=False)
#     opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)

#     if dp_cfg["enabled"]:
#         if not OPACUS:
#             raise RuntimeError("E3 需要 opacus，请先安装：pip install opacus")
#         # 重新构造 drop_last=True 的 loader 以满足 DP 要求更稳定
#         dp_loader = DataLoader(dataset, batch_size=batch, shuffle=True, drop_last=True)
#         pe = PrivacyEngine()
#         model, opt, _ = pe.make_private(
#             module=model,
#             optimizer=opt,
#             data_loader=dp_loader,
#             noise_multiplier=dp_cfg["noise_multiplier"],
#             max_grad_norm=dp_cfg["max_grad_norm"],
#         )
#         loader = dp_loader

#     for _ in range(epochs):
#         for x, y in loader:
#             x, y = x.to(device), y.to(device)
#             opt.zero_grad()
#             out = model(x)
#             loss = F.cross_entropy(out, y)

#             # FedProx 正则项
#             if mu > 0.0:
#                 prox = 0.0
#                 for p, gp in zip(model.parameters(), global_state.values()):
#                     prox = prox + (p - gp.to(device)).pow(2).sum()
#                 loss = loss + (mu / 2.0) * prox

#             loss.backward()
#             opt.step()

#     # 返回 CPU 权重
#     return {k: v.detach().cpu() for k, v in model.state_dict().items()}


# # ========== 聚合 ==========
# def average_states(states):
#     avg = {}
#     keys = states[0].keys()
#     n = float(len(states))
#     for k in keys:
#         s = None
#         for st in states:
#             v = st[k]
#             s = v.clone() if s is None else s + v
#         avg[k] = s / n
#     return avg


# # ========== 任务编排 ==========
# def exp_configs(exp_name):
#     """
#     E1：非IID强度扫描（FedAvg: mu=0），alpha ∈ {1.0, 0.5, 0.1}
#     E2：FedProx 网格（alpha=0.1），mu ∈ {0.0, 0.3, 1.0}
#     E3：DP（在 mu=0.3 上），noise ∈ {0.8, 1.2}
#     """
#     if exp_name == "E1":
#         return [{"mu": 0.0, "alpha": a, "dp": False, "noise": 0.0} for a in [1.0, 0.5, 0.1]]
#     if exp_name == "E2":
#         return [{"mu": m, "alpha": 0.1, "dp": False, "noise": 0.0} for m in [0.0, 0.3, 1.0]]
#     if exp_name == "E3":
#         return [{"mu": 0.3, "alpha": 0.1, "dp": True, "noise": n} for n in [0.8, 1.2]]
#     raise ValueError("exp 必须是 E1/E2/E3")


# def run(exp, rounds=20, n_clients=5, device="cpu"):
#     train, test = load_data()
#     test_loader = DataLoader(test, batch_size=256, shuffle=False)

#     os.makedirs("outputs", exist_ok=True)
#     all_rows = []

#     for cfg in exp_configs(exp):
#         mu = cfg["mu"]
#         alpha = cfg["alpha"]
#         dp_on = cfg["dp"]
#         noise = cfg["noise"]

#         # alpha>=9 视为近似 IID
#         a_for_split = 99 if alpha >= 1.0 and math.isclose(alpha, 1.0) else alpha
#         clients = dirichlet_split(train, n_clients=n_clients, alpha=(9.0 if a_for_split == 99 else a_for_split))

#         # 初始化全局
#         global_model = CNN()
#         state = {k: v.detach().clone() for k, v in global_model.state_dict().items()}

#         for r in range(1, rounds + 1):
#             t0 = time.time()

#             # 每个客户端本地训练
#             local_states = []
#             for ds in clients:
#                 st = local_train(
#                     global_state=state,
#                     dataset=ds,
#                     epochs=1,
#                     batch=64,
#                     lr=0.05,
#                     mu=mu,
#                     dp_cfg={"enabled": dp_on, "noise_multiplier": noise, "max_grad_norm": 1.0},
#                     device=device,
#                 )
#                 local_states.append(st)

#             # 聚合
#             state = average_states(local_states)

#             # 评估
#             acc, loss = evaluate(state, test_loader, device)
#             dt = time.time() - t0

#             row = {
#                 "exp": exp,
#                 "round": r,
#                 "alpha": alpha,
#                 "mu": mu,
#                 "dp": int(dp_on),
#                 "noise_multiplier": noise,
#                 "acc": acc,
#                 "loss": loss,
#                 "time_s": dt,
#             }
#             all_rows.append(row)
#             print(f"[{exp}] r={r:02d} alpha={alpha} mu={mu} dp={dp_on} acc={acc:.4f} time={dt:.2f}s")

#     df = pd.DataFrame(all_rows)
#     out_csv = f"outputs/results_{exp}.csv"
#     df.to_csv(out_csv, index=False)
#     print("saved:", out_csv)


# def make_plots():
#     import glob
#     import matplotlib.pyplot as plt

#     files = sorted(glob.glob("outputs/results_*.csv"))
#     if not files:
#         print("未找到 outputs/results_*.csv"); return

#     df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

#     # 生成每条曲线一张图，不设颜色
#     def label_row(row):
#         if row["exp"] == "E1":
#             return f"FedAvg alpha={row['alpha']}"
#         if row["exp"] == "E2":
#             return f"FedProx mu={row['mu']}"
#         if row["exp"] == "E3":
#             return f"FedProx+DP nm={row['noise_multiplier']}"
#         return "cfg"

#     df["label"] = df.apply(label_row, axis=1)

#     os.makedirs("plots", exist_ok=True)
#     for lbl in df["label"].unique():
#         d = df[df["label"] == lbl].sort_values("round")
#         plt.figure()
#         plt.plot(d["round"], d["acc"])
#         plt.xlabel("Round")
#         plt.ylabel("Accuracy")
#         plt.title(lbl)
#         plt.savefig(f"plots/{lbl.replace(' ', '_').replace('=', '')}.png", bbox_inches="tight")
#         plt.close()
#     print("saved plots to plots/")


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--exp", choices=["E1", "E2", "E3", "plot"], required=True)
#     parser.add_argument("--rounds", type=int, default=20)
#     parser.add_argument("--clients", type=int, default=5)
#     args = parser.parse_args()

#     device = "cuda" if torch.cuda.is_available() else "cpu"

#     if args.exp == "plot":
#         make_plots()
#     else:
#         run(args.exp, rounds=args.rounds, n_clients=args.clients, device=device)
import argparse, time, os, warnings, math
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

warnings.filterwarnings("ignore", category=DeprecationWarning)

# 尝试导入 Opacus（仅 E3 需要）
try:
    from opacus import PrivacyEngine
    OPACUS = True
except Exception:
    OPACUS = False


# ========== 模型 ==========
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


# ========== 工具 ==========
def _strip_prefix(sd, prefix="_module."):
    """去掉 Opacus 注入的前缀，保证与 CNN 键名一致。"""
    return { (k[len(prefix):] if k.startswith(prefix) else k): v for k, v in sd.items() }


# ========== 数据与划分 ==========
def load_data(root="./data"):
    tfm = transforms.Compose([transforms.ToTensor()])
    train = datasets.MNIST(root, train=True, download=True, transform=tfm)
    test = datasets.MNIST(root, train=False, download=True, transform=tfm)
    return train, test


def dirichlet_split(trainset, n_clients=5, alpha=0.5, seed=42):
    """
    alpha 越小 非IID越强；alpha>=9 近似 IID
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(trainset.targets)  # 兼容 numpy 2.x
    idx_by_cls = [np.where(labels == c)[0] for c in range(10)]
    client_indices = [[] for _ in range(n_clients)]

    if alpha >= 9:
        # 近似 IID：各类平均切分
        for c in range(10):
            idxs = idx_by_cls[c]
            parts = np.array_split(idxs, n_clients)
            for i, p in enumerate(parts):
                client_indices[i].extend(p.tolist())
        return [Subset(trainset, idxs) for idxs in client_indices]

    for c in range(10):
        idxs = idx_by_cls[c]
        n = len(idxs)
        props = rng.dirichlet([alpha] * n_clients)
        # 随机打乱后按配比切
        perm = rng.permutation(n)
        borders = (np.cumsum(props) * n).astype(int)[:-1]
        splits = np.split(idxs[perm], borders)
        for i, sp in enumerate(splits):
            client_indices[i].extend(sp.tolist())
    return [Subset(trainset, idxs) for idxs in client_indices]


# ========== 评估 ==========
@torch.no_grad()
def evaluate(state_dict, test_loader, device):
    # 兜底：若存在 _module. 前缀则去掉
    state_dict = _strip_prefix(state_dict, "_module.")
    model = CNN().to(device)
    model.load_state_dict(state_dict)
    model.eval()

    total = 0
    correct = 0
    loss_sum = 0.0
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = F.cross_entropy(out, y, reduction="sum")
        pred = out.argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
        loss_sum += loss.item()

    acc = correct / total
    avg_loss = loss_sum / total
    return acc, avg_loss


# ========== 客户端本地训练（支持 FedProx 与 DP） ==========
def local_train(global_state, dataset, epochs, batch, lr, mu, dp_cfg, device):
    model = CNN().to(device)
    model.load_state_dict(global_state)
    model.train()

    loader = DataLoader(dataset, batch_size=batch, shuffle=True, drop_last=False)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)

    if dp_cfg["enabled"]:
        if not OPACUS:
            raise RuntimeError("E3 需要 opacus，请先安装：pip install opacus")
        # 重新构造 drop_last=True 的 loader 以满足 DP 更稳定
        dp_loader = DataLoader(dataset, batch_size=batch, shuffle=True, drop_last=True)
        pe = PrivacyEngine()
        model, opt, _ = pe.make_private(
            module=model,
            optimizer=opt,
            data_loader=dp_loader,
            noise_multiplier=dp_cfg["noise_multiplier"],
            max_grad_norm=dp_cfg["max_grad_norm"],
        )
        loader = dp_loader

    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = F.cross_entropy(out, y)

            # FedProx 正则项
            if mu > 0.0:
                prox = 0.0
                for p, gp in zip(model.parameters(), global_state.values()):
                    prox = prox + (p - gp.to(device)).pow(2).sum()
                loss = loss + (mu / 2.0) * prox

            loss.backward()
            opt.step()

    # 关键：如果启用 DP，Opacus 会把参数包在 _module 下，取原始子模块再去前缀
    if dp_cfg["enabled"] and hasattr(model, "_module"):
        raw = model._module.state_dict()
    else:
        raw = model.state_dict()
    clean = _strip_prefix({k: v.detach().cpu() for k, v in raw.items()}, "_module.")
    return clean


# ========== 聚合 ==========
def average_states(states):
    avg = {}
    keys = states[0].keys()
    n = float(len(states))
    for k in keys:
        s = None
        for st in states:
            v = st[k]
            s = v.clone() if s is None else s + v
        avg[k] = s / n
    return avg


# ========== 任务编排 ==========
def exp_configs(exp_name):
    """
    E1：非IID强度扫描（FedAvg: mu=0），alpha ∈ {1.0, 0.5, 0.1}
    E2：FedProx 网格（alpha=0.1），mu ∈ {0.0, 0.3, 1.0}
    E3：DP（在 mu=0.3 上），noise ∈ {0.8, 1.2}
    """
    if exp_name == "E1":
        return [{"mu": 0.0, "alpha": a, "dp": False, "noise": 0.0} for a in [1.0, 0.5, 0.1]]
    if exp_name == "E2":
        return [{"mu": m, "alpha": 0.1, "dp": False, "noise": 0.0} for m in [0.0, 0.3, 1.0]]
    if exp_name == "E3":
        return [{"mu": 0.3, "alpha": 0.1, "dp": True, "noise": n} for n in [0.8, 1.2]]
    raise ValueError("exp 必须是 E1/E2/E3")


def run(exp, rounds=20, n_clients=5, device="cpu"):
    train, test = load_data()
    test_loader = DataLoader(test, batch_size=256, shuffle=False)

    os.makedirs("outputs", exist_ok=True)
    all_rows = []

    for cfg in exp_configs(exp):
        mu = cfg["mu"]
        alpha = cfg["alpha"]
        dp_on = cfg["dp"]
        noise = cfg["noise"]

        # alpha>=9 视为近似 IID
        a_for_split = 99 if alpha >= 1.0 and math.isclose(alpha, 1.0) else alpha
        clients = dirichlet_split(train, n_clients=n_clients, alpha=(9.0 if a_for_split == 99 else a_for_split))

        # 初始化全局
        global_model = CNN()
        state = {k: v.detach().clone() for k, v in global_model.state_dict().items()}

        for r in range(1, rounds + 1):
            t0 = time.time()

            # 每个客户端本地训练
            local_states = []
            for ds in clients:
                st = local_train(
                    global_state=state,
                    dataset=ds,
                    epochs=1,
                    batch=64,
                    lr=0.05,
                    mu=mu,
                    dp_cfg={"enabled": dp_on, "noise_multiplier": noise, "max_grad_norm": 1.0},
                    device=device,
                )
                local_states.append(st)

            # 聚合
            state = average_states(local_states)

            # 评估
            acc, loss = evaluate(state, test_loader, device)
            dt = time.time() - t0

            row = {
                "exp": exp,
                "round": r,
                "alpha": alpha,
                "mu": mu,
                "dp": int(dp_on),
                "noise_multiplier": noise,
                "acc": acc,
                "loss": loss,
                "time_s": dt,
            }
            all_rows.append(row)
            print(f"[{exp}] r={r:02d} alpha={alpha} mu={mu} dp={dp_on} acc={acc:.4f} time={dt:.2f}s")

    df = pd.DataFrame(all_rows)
    out_csv = f"outputs/results_{exp}.csv"
    df.to_csv(out_csv, index=False)
    print("saved:", out_csv)


def make_plots():
    import glob
    import matplotlib.pyplot as plt

    files = sorted(glob.glob("outputs/results_*.csv"))
    if not files:
        print("未找到 outputs/results_*.csv"); return

    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    # 生成每条曲线一张图，不设颜色
    def label_row(row):
        if row["exp"] == "E1":
            return f"FedAvg alpha={row['alpha']}"
        if row["exp"] == "E2":
            return f"FedProx mu={row['mu']}"
        if row["exp"] == "E3":
            return f"FedProx+DP nm={row['noise_multiplier']}"
        return "cfg"

    df["label"] = df.apply(label_row, axis=1)

    os.makedirs("plots", exist_ok=True)
    for lbl in df["label"].unique():
        d = df[df["label"] == lbl].sort_values("round")
        plt.figure()
        plt.plot(d["round"], d["acc"])
        plt.xlabel("Round")
        plt.ylabel("Accuracy")
        plt.title(lbl)
        plt.savefig(f"plots/{lbl.replace(' ', '_').replace('=', '')}.png", bbox_inches="tight")
        plt.close()
    print("saved plots to plots/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", choices=["E1", "E2", "E3", "plot"], required=True)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--clients", type=int, default=5)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.exp == "plot":
        make_plots()
    else:
        run(args.exp, rounds=args.rounds, n_clients=args.clients, device=device)
