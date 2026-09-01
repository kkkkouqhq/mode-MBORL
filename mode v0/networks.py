from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_SIGMA_MIN, LOG_SIGMA_MAX = -5.0, 2.0


def mlp(sizes: list[int], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers += [nn.Linear(sizes[i], sizes[i + 1]), nn.ReLU()]
    layers.append(nn.Linear(sizes[-1], out_dim))
    return nn.Sequential(*layers)


class MDNBehavior(nn.Module):
    """混合密度网络行为模型 pi_b(a|s) = sum_u alpha_u(s) N(mu_u(s), sigma_u(s)^2)。

    与 LOM 一致: [state_dim, 512, 512] 主干, 输出 M 个对角高斯分量 + 混合系数。
    分量索引 u 就是 hyper-action。
    """

    def __init__(self, state_dim: int, action_dim: int, num_modes: int, hidden: int = 512):
        super().__init__()
        self.num_modes = num_modes
        self.action_dim = action_dim
        self.backbone = mlp([state_dim, hidden], hidden)
        self.alpha_head = nn.Linear(hidden, num_modes)
        self.mu_head = nn.Linear(hidden, num_modes * action_dim)
        self.log_sigma_head = nn.Linear(hidden, num_modes * action_dim)

    def forward(self, states: torch.Tensor):
        h = F.relu(self.backbone(states))
        alpha_logits = self.alpha_head(h)                                  # [B, M]
        mu = self.mu_head(h).view(-1, self.num_modes, self.action_dim)    # [B, M, A]
        log_sigma = self.log_sigma_head(h).view(-1, self.num_modes, self.action_dim)
        log_sigma = torch.clamp(log_sigma, LOG_SIGMA_MIN, LOG_SIGMA_MAX)
        return alpha_logits, mu, log_sigma

    def log_prob(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """log pi_b(a|s), 用 logsumexp 保证数值稳定。返回 [B]。"""
        alpha_logits, mu, log_sigma = self.forward(states)
        a = actions.unsqueeze(1)                                           # [B, 1, A]
        comp_logp = (
            -0.5 * ((a - mu) / log_sigma.exp()) ** 2
            - log_sigma
            - 0.5 * math.log(2 * math.pi)
        ).sum(dim=-1)                                                      # [B, M]
        log_alpha = F.log_softmax(alpha_logits, dim=-1)
        return torch.logsumexp(log_alpha + comp_logp, dim=-1)

    def nll_loss(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return -self.log_prob(states, actions).mean()

    @torch.no_grad()
    def mode_components(self, states: torch.Tensor):
        """返回 (alpha [B,M], mu [B,M,A], sigma [B,M,A]), 供 rollout 与模式选择使用。"""
        alpha_logits, mu, log_sigma = self.forward(states)
        return F.softmax(alpha_logits, dim=-1), mu, log_sigma.exp()


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int = 512):
        super().__init__()
        self.net = mlp([state_dim + action_dim, hidden], hidden)
        self.out = nn.Linear(hidden, 1)

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.net(torch.cat([states, actions], dim=-1)))
        return self.out(h)


class GaussianPolicy(nn.Module):
    """最终执行策略: 单峰高斯, mean 经 tanh 约束到动作范围, log_std 与状态无关。"""

    def __init__(self, state_dim: int, action_dim: int, max_action: float = 1.0,
                 hidden: int = 512):
        super().__init__()
        self.max_action = max_action
        self.mean_net = mlp([state_dim, hidden, hidden], action_dim)
        self.log_std = nn.Parameter(torch.full((action_dim,), -1.0))

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.mean_net(states)) * self.max_action

    def log_prob(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        mean = self.forward(states)
        log_std = torch.clamp(self.log_std, -5.0, 0.5)
        return (
            -0.5 * ((actions - mean) / log_std.exp()) ** 2
            - log_std
            - 0.5 * math.log(2 * math.pi)
        ).sum(dim=-1)

    @torch.no_grad()
    def act(self, state: torch.Tensor) -> torch.Tensor:
        return self.forward(state)


class ProbabilisticDynamics(nn.Module):
    """单个概率动态模型: 输入 (s_norm, a), 输出 (delta_s_norm, reward) 的对角高斯。

    logvar 用 PETS/MOPO 的可学习软边界约束, 防止方差塌缩或爆炸。
    """

    def __init__(self, state_dim: int, action_dim: int, hidden: int = 200):
        super().__init__()
        out_dim = state_dim + 1  # delta_s + reward
        self.net = mlp([state_dim + action_dim, hidden, hidden, hidden], hidden)
        self.mean_head = nn.Linear(hidden, out_dim)
        self.logvar_head = nn.Linear(hidden, out_dim)
        self.max_logvar = nn.Parameter(torch.full((out_dim,), 0.5))
        self.min_logvar = nn.Parameter(torch.full((out_dim,), -10.0))

    def forward(self, states: torch.Tensor, actions: torch.Tensor):
        h = F.relu(self.net(torch.cat([states, actions], dim=-1)))
        mean = self.mean_head(h)
        logvar = self.logvar_head(h)
        logvar = self.max_logvar - F.softplus(self.max_logvar - logvar)
        logvar = self.min_logvar + F.softplus(logvar - self.min_logvar)
        return mean, logvar

    def loss(self, states: torch.Tensor, actions: torch.Tensor,
             targets: torch.Tensor) -> torch.Tensor:
        mean, logvar = self.forward(states, actions)
        inv_var = (-logvar).exp()
        nll = (((mean - targets) ** 2) * inv_var + logvar).mean()
        bound_penalty = 0.01 * (self.max_logvar.sum() - self.min_logvar.sum())
        return nll + bound_penalty


class EnsembleDynamics(nn.Module):
    """概率动态模型集成。训练后按验证误差选 elite, rollout 只用 elite。"""

    def __init__(self, state_dim: int, action_dim: int, ensemble_size: int = 7,
                 hidden: int = 200):
        super().__init__()
        self.members = nn.ModuleList([
            ProbabilisticDynamics(state_dim, action_dim, hidden)
            for _ in range(ensemble_size)
        ])
        self.elite_indices: list[int] = list(range(ensemble_size))

    @torch.no_grad()
    def predict(self, states: torch.Tensor, actions: torch.Tensor):
        """用随机 elite 采样下一状态增量与奖励, 同时返回集成分歧度作为惩罚信号。

        返回:
          delta   [B, S]  采样出的状态增量 (标准化空间)
          reward  [B, 1]
          penalty [B, 1]  elite 间预测均值的标准差的 L2 范数 (模型分歧度)
        """
        means, logvars = [], []
        for i in self.elite_indices:
            m, lv = self.members[i](states, actions)
            means.append(m)
            logvars.append(lv)
        means = torch.stack(means)      # [E, B, S+1]
        logvars = torch.stack(logvars)

        # 每行随机选一个 elite 模型做转移 (MOPO 风格)
        E, B, _ = means.shape
        choice = torch.randint(0, E, (B,), device=states.device)
        idx = choice.view(1, B, 1).expand(1, B, means.shape[-1])
        mean = means.gather(0, idx).squeeze(0)
        std = (0.5 * logvars.gather(0, idx).squeeze(0)).exp()
        sample = mean + std * torch.randn_like(mean)

        disagreement = means.std(dim=0)                       # [B, S+1]
        penalty = disagreement.norm(dim=-1, keepdim=True)     # [B, 1]

        return sample[:, :-1], sample[:, -1:], penalty
