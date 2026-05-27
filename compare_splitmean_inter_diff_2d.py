from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


METHODS = ("inter", "diff", "mean")
OT_MODES = ("no_ot", "ot")
TARGET_SHAPES = ("spiral", "robot_path")
METHOD_LABELS = {
    "inter": "Integral",
    "diff": "Differential",
    "mean": "Plain FM",
}
TARGET_LABELS = {
    "spiral": "Spiral",
    "robot_path": "Robot Trajectory",
}
OT_LABELS = {
    "no_ot": "No OT",
    "ot": "OT",
}
METHOD_COLORS = {
    "inter": "#2563EB",
    "diff": "#F97316",
    "mean": "#14B8A6",
}
OT_LINESTYLES = {
    "no_ot": "-",
    "ot": "--",
}
METHOD_MARKERS = {
    "inter": "o",
    "diff": "s",
    "mean": "^",
}
PAIR_COLORS = {
    "prior": "#0EA5E9",
    "data": "#111827",
    "target": "#111827",
    "path": "#CBD5E1",
}
QUALITY_METRICS = ("chamfer_l2", "sliced_wasserstein", "mmd_rbf", "nn_accuracy_gap")
METRIC_LABELS = {
    "chamfer_l2": "Chamfer",
    "sliced_wasserstein": "SWD",
    "mmd_rbf": "MMD",
    "energy_distance": "Energy",
    "nn_accuracy_gap": "1NN gap",
}


@dataclass(frozen=True)
class Condition:
    method: str
    ot_mode: str

    @property
    def uses_ot(self) -> bool:
        return self.ot_mode == "ot"

    @property
    def label(self) -> str:
        return f"{self.method}/{self.ot_mode}"


class SimpleNet(nn.Module):
    """Same MLP shape as splitmean_flow_2d_inter.py and splitmean_flow_2d_diff.py."""

    def __init__(self, input_dim: int = 4, hidden_dim: int = 256, output_dim: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, z: Tensor, r: Tensor, t: Tensor) -> Tensor:
        return self.net(torch.cat([z, t, t - r], dim=-1))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_generator(seed: int, device: torch.device) -> torch.Generator:
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    return gen


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.fontsize": 7,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )


def save_paper_figure(fig: plt.Figure, path: Path, dpi: int) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")


def condition_display(method: str, ot_mode: str | None = None) -> str:
    method_label = METHOD_LABELS.get(method, method)
    if ot_mode is None:
        return method_label
    return f"{method_label} / {OT_LABELS.get(ot_mode, ot_mode)}"


def sample_gaussian_2d(
    n_samples: int,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None = None,
    std: float = 1.0,
) -> Tensor:
    return std * torch.randn(n_samples, 2, device=device, dtype=dtype, generator=generator)


def sample_spiral_2d(
    n_samples: int,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None = None,
    noise: float = 0.1,
) -> Tensor:
    t = torch.linspace(0.0, 4.0 * math.pi, n_samples, device=device, dtype=dtype)
    r = t / (2.0 * math.pi)
    x = r * torch.cos(t)
    y = r * torch.sin(t)
    points = torch.stack([x, y], dim=1)
    return points + noise * torch.randn(n_samples, 2, device=device, dtype=dtype, generator=generator)


def sample_robot_path_2d(
    n_samples: int,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None = None,
    noise: float = 0.035,
) -> Tensor:
    s = torch.linspace(0.0, 1.0, n_samples, device=device, dtype=dtype)
    x = -2.25 + 4.5 * s + 0.08 * s**2
    y = (s * torch.sin(2.0 * math.pi * s**2 + 0.42)
        + 0.48 * s
        + 0.32
    )
    points = torch.stack([x, y], dim=1)
    tangent_noise = 0.25 * noise * torch.randn(n_samples, 1, device=device, dtype=dtype, generator=generator)
    lateral_noise = noise * torch.randn(n_samples, 1, device=device, dtype=dtype, generator=generator)
    if n_samples > 1:
        dx = torch.empty_like(x)
        dy = torch.empty_like(y)
        dx[1:-1] = (x[2:] - x[:-2]) / (s[2:] - s[:-2])
        dy[1:-1] = (y[2:] - y[:-2]) / (s[2:] - s[:-2])
        dx[0] = (x[1] - x[0]) / (s[1] - s[0])
        dy[0] = (y[1] - y[0]) / (s[1] - s[0])
        dx[-1] = (x[-1] - x[-2]) / (s[-1] - s[-2])
        dy[-1] = (y[-1] - y[-2]) / (s[-1] - s[-2])
    else:
        dx = torch.ones_like(x)
        dy = torch.zeros_like(y)
    tangent = torch.stack([dx, dy], dim=1)
    tangent = tangent / tangent.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    normal = torch.stack([-tangent[:, 1], tangent[:, 0]], dim=1)
    return points + tangent_noise * tangent + lateral_noise * normal


def target_noise(args: argparse.Namespace) -> float:
    if args.target_noise is not None:
        return float(args.target_noise)
    return 0.035 if args.target_shape == "robot_path" else float(args.spiral_noise)


def sample_target_2d(
    n_samples: int,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
    args: argparse.Namespace,
) -> Tensor:
    noise = target_noise(args)
    if args.target_shape == "spiral":
        return sample_spiral_2d(n_samples, device, dtype, generator, noise=noise)
    if args.target_shape == "robot_path":
        return sample_robot_path_2d(n_samples, device, dtype, generator, noise=noise)
    raise ValueError(f"Unknown target shape: {args.target_shape}")


def sample_t_r(
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator,
    interval_prob: float,
    endpoint_prob: float,
    per_sample_time_mask: bool,
) -> tuple[Tensor, Tensor]:
    if per_sample_time_mask:
        samples = torch.sigmoid(torch.randn(batch_size, 2, device=device, dtype=dtype, generator=generator) - 0.4)
        t_interval = torch.maximum(samples[:, 0:1], samples[:, 1:2])
        r_interval = torch.minimum(samples[:, 0:1], samples[:, 1:2])
        t_equal = torch.sigmoid(torch.randn(batch_size, 1, device=device, dtype=dtype, generator=generator) - 0.4)
        use_interval = torch.rand(batch_size, 1, device=device, generator=generator) < interval_prob
        t = torch.where(use_interval, t_interval, t_equal)
        r = torch.where(use_interval, r_interval, t_equal)
    else:
        if torch.rand(1, device=device, generator=generator).item() < interval_prob:
            samples = torch.sigmoid(torch.randn(batch_size, 2, device=device, dtype=dtype, generator=generator) - 0.4)
            t = torch.maximum(samples[:, 0:1], samples[:, 1:2])
            r = torch.minimum(samples[:, 0:1], samples[:, 1:2])
        else:
            t = torch.sigmoid(torch.randn(batch_size, 1, device=device, dtype=dtype, generator=generator) - 0.4)
            r = t.clone()

    if endpoint_prob > 0.0:
        endpoint_mask = torch.rand(batch_size, 1, device=device, generator=generator) < endpoint_prob
        t = torch.where(endpoint_mask, torch.ones_like(t), t)
        r = torch.where(endpoint_mask, torch.zeros_like(r), r)

    return t, r


def adaptive_l2_loss(error: Tensor, gamma: float = 0.5, c: float = 1e-3) -> Tensor:
    delta_sq = torch.mean(error**2, dim=tuple(range(1, error.ndim)))
    p = 1.0 - gamma
    weight = 1.0 / (delta_sq + c).pow(p)
    return (weight.detach() * delta_sq).mean()


def reduce_point_loss(error: Tensor) -> Tensor:
    return torch.mean(error**2, dim=-1).mean()


def exact_ot_match(target: Tensor, noise: Tensor) -> Tensor:
    try:
        from scipy.optimize import linear_sum_assignment
    except Exception:
        return sort_ot_match(target, noise)

    try:
        with torch.no_grad():
            batch_size = target.shape[0]
            target_flat = target.reshape(batch_size, -1).float()
            noise_flat = noise.reshape(batch_size, -1).float()
            cost = torch.cdist(target_flat, noise_flat, p=2).pow(2)
            _, col_ind = linear_sum_assignment(cost.detach().cpu().numpy())
            return noise[torch.as_tensor(col_ind, device=noise.device, dtype=torch.long)]
    except Exception:
        return sort_ot_match(target, noise)


def sort_ot_match(target: Tensor, noise: Tensor) -> Tensor:
    with torch.no_grad():
        center = target.mean(dim=0, keepdim=True)
        target_angle = torch.atan2(target[:, 1] - center[:, 1], target[:, 0] - center[:, 0])
        noise_angle = torch.atan2(noise[:, 1], noise[:, 0])
        target_radius = (target - center).norm(dim=-1)
        noise_radius = noise.norm(dim=-1)
        target_key = target_angle + 0.15 * target_radius
        noise_key = noise_angle + 0.15 * noise_radius
        target_order = torch.argsort(target_key)
        noise_order = torch.argsort(noise_key)
        matched = torch.empty_like(noise)
        matched[target_order] = noise[noise_order]
        return matched


def maybe_ot_match(target: Tensor, noise: Tensor, uses_ot: bool, ot_method: str) -> Tensor:
    if not uses_ot:
        return noise
    if ot_method == "exact":
        return exact_ot_match(target, noise)
    if ot_method == "sort":
        return sort_ot_match(target, noise)
    raise ValueError(f"Unknown OT method: {ot_method}")


def compute_inter_loss(
    model: nn.Module,
    target: Tensor,
    noise: Tensor,
    time_gen: torch.Generator,
    aux_gen: torch.Generator,
    args: argparse.Namespace,
) -> tuple[Tensor, dict[str, float]]:
    batch_size = target.shape[0]
    device = target.device
    dtype = target.dtype

    t, r = sample_t_r(
        batch_size=batch_size,
        device=device,
        dtype=dtype,
        generator=time_gen,
        interval_prob=args.interval_prob,
        endpoint_prob=args.endpoint_prob,
        per_sample_time_mask=args.per_sample_time_mask,
    )
    zt = (1.0 - t) * target + t * noise
    v_tgt = noise - target

    v_pred = model(zt, t, t)
    u_pred = model(zt, r, t)

    with torch.no_grad():
        lam = torch.rand(t.shape, device=device, dtype=dtype, generator=aux_gen)
        s = (1.0 - lam) * t + lam * r
        u2 = model(zt, s, t)
        z_s = zt - (t - s) * u2
        u1 = model(z_s, r, s)
        u_tgt = (1.0 - lam) * u1 + lam * u2

    v_loss = F.mse_loss(v_pred, v_tgt)
    u_loss = adaptive_l2_loss(u_pred - u_tgt, gamma=args.adaptive_gamma, c=args.adaptive_c)
    true_u_mse = reduce_point_loss(u_pred.detach() - v_tgt)
    target_true_mse = reduce_point_loss(u_tgt - v_tgt)
    loss = args.loss_weight_v * v_loss + args.loss_weight_u * u_loss
    return loss, {
        "loss_raw": float(loss.detach().item()),
        "v_loss": float(v_loss.detach().item()),
        "u_loss": float(u_loss.detach().item()),
        "u_anchor_loss": float(true_u_mse.detach().item()),
        "target_true_mse": float(target_true_mse.detach().item()),
        "delta_time": float((t - r).detach().mean().item()),
        "dudt_abs_mean": 0.0,
        "dudt_abs_p95": 0.0,
        "dudt_clipped_fraction": 0.0,
    }


def compute_diff_loss(
    model: nn.Module,
    target: Tensor,
    noise: Tensor,
    time_gen: torch.Generator,
    args: argparse.Namespace,
) -> tuple[Tensor, dict[str, float]]:
    batch_size = target.shape[0]
    device = target.device
    dtype = target.dtype

    t, r = sample_t_r(
        batch_size=batch_size,
        device=device,
        dtype=dtype,
        generator=time_gen,
        interval_prob=args.interval_prob,
        endpoint_prob=args.endpoint_prob,
        per_sample_time_mask=args.per_sample_time_mask,
    )
    zt = (1.0 - t) * target + t * noise
    v_tgt = noise - target
    v_pred = model(zt, t, t)

    with torch.no_grad():
        eps = torch.tensor(args.fd_eps, device=device, dtype=dtype)
        t_eps_plus = (t + eps).clamp(max=1.0)
        actual_eps_plus = t_eps_plus - t
        z_eps_plus = zt + actual_eps_plus * v_pred

        t_eps_minus = (t - eps).clamp(min=0.0)
        actual_eps_minus = t - t_eps_minus
        z_eps_minus = zt - actual_eps_minus * v_pred

        z_dual = torch.cat([z_eps_plus, z_eps_minus], dim=0)
        t_dual = torch.cat([t_eps_plus, t_eps_minus], dim=0)
        r_dual = torch.cat([r, r], dim=0)
        u_dual = model(z_dual, r_dual, t_dual)
        u_eps_plus, u_eps_minus = torch.chunk(u_dual, 2, dim=0)

        dudt_raw = (u_eps_plus - u_eps_minus) / (actual_eps_plus + actual_eps_minus + 1e-9)
        if args.dudt_clip > 0.0:
            clipped_mask = dudt_raw.abs() > args.dudt_clip
            dudt = dudt_raw.clamp(min=-args.dudt_clip, max=args.dudt_clip)
        else:
            clipped_mask = torch.zeros_like(dudt_raw, dtype=torch.bool)
            dudt = dudt_raw
        u_tgt = v_tgt - (t - r) * dudt

    u_pred = model(zt, r, t)
    v_loss = F.mse_loss(v_pred, v_tgt)
    u_loss = adaptive_l2_loss(u_pred - u_tgt, gamma=args.adaptive_gamma, c=args.adaptive_c)
    u_anchor_loss = reduce_point_loss(u_pred - v_tgt)
    pde_loss = reduce_point_loss(u_pred + (t - r) * dudt - v_tgt)
    loss = args.loss_weight_v * v_loss + args.loss_weight_u * u_loss + args.u_anchor_weight * u_anchor_loss

    dudt_abs = dudt_raw.detach().abs().flatten()
    return loss, {
        "loss_raw": float(loss.detach().item()),
        "v_loss": float(v_loss.detach().item()),
        "u_loss": float(u_loss.detach().item()),
        "u_anchor_loss": float(u_anchor_loss.detach().item()),
        "pde_loss": float(pde_loss.detach().item()),
        "target_true_mse": float(reduce_point_loss(u_tgt - v_tgt).detach().item()),
        "delta_time": float((t - r).detach().mean().item()),
        "dudt_abs_mean": float(dudt_abs.mean().item()),
        "dudt_abs_p95": float(torch.quantile(dudt_abs, 0.95).item()),
        "dudt_clipped_fraction": float(clipped_mask.float().mean().item()),
    }


def compute_mean_loss(
    model: nn.Module,
    target: Tensor,
    noise: Tensor,
    time_gen: torch.Generator,
    args: argparse.Namespace,
) -> tuple[Tensor, dict[str, float]]:
    batch_size = target.shape[0]
    device = target.device
    dtype = target.dtype

    t, r = sample_t_r(
        batch_size=batch_size,
        device=device,
        dtype=dtype,
        generator=time_gen,
        interval_prob=args.interval_prob,
        endpoint_prob=args.endpoint_prob,
        per_sample_time_mask=args.per_sample_time_mask,
    )
    zt = (1.0 - t) * target + t * noise
    v_tgt = noise - target

    v_pred = model(zt, t, t)
    u_pred = model(zt, r, t)
    v_loss = F.mse_loss(v_pred, v_tgt)
    u_loss = adaptive_l2_loss(u_pred - v_tgt, gamma=args.adaptive_gamma, c=args.adaptive_c)
    u_anchor_loss = reduce_point_loss(u_pred - v_tgt)
    loss = args.loss_weight_v * v_loss + args.loss_weight_u * u_loss + args.u_anchor_weight * u_anchor_loss

    return loss, {
        "loss_raw": float(loss.detach().item()),
        "v_loss": float(v_loss.detach().item()),
        "u_loss": float(u_loss.detach().item()),
        "u_anchor_loss": float(u_anchor_loss.detach().item()),
        "target_true_mse": 0.0,
        "delta_time": float((t - r).detach().mean().item()),
        "dudt_abs_mean": math.nan,
        "dudt_abs_p95": math.nan,
        "dudt_clipped_fraction": math.nan,
    }


def train_condition(
    condition: Condition,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[nn.Module, list[dict[str, object]], dict[str, float | int], float]:
    set_seed(seed)
    model = SimpleNet(hidden_dim=args.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    data_gen = make_generator(seed + 101, device)
    time_gen = make_generator(seed + 202, device)
    aux_gen = make_generator(seed + 303, device)
    losses: list[float] = []
    history: list[dict[str, object]] = []
    started = time.perf_counter()

    model.train()
    for step in range(1, args.train_steps + 1):
        target = sample_target_2d(args.batch_size, device, torch.float32, data_gen, args)
        noise_raw = sample_gaussian_2d(args.batch_size, device, torch.float32, data_gen)
        noise = maybe_ot_match(target, noise_raw, condition.uses_ot, args.ot_method)

        if condition.method == "inter":
            loss, logs = compute_inter_loss(model, target, noise, time_gen, aux_gen, args)
        elif condition.method == "diff":
            loss, logs = compute_diff_loss(model, target, noise, time_gen, args)
        elif condition.method == "mean":
            loss, logs = compute_mean_loss(model, target, noise, time_gen, args)
        else:
            raise ValueError(f"Unknown method: {condition.method}")

        optimizer.zero_grad(set_to_none=True)
        raw_loss_for_log = float(loss.detach().item())
        if args.normalize_total_loss:
            loss = loss / (loss.detach() + args.normalize_total_loss_c)
        loss.backward()
        if args.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        losses.append(raw_loss_for_log)
        if step == 1 or step == args.train_steps or step % args.log_every == 0:
            row = {
                "seed": seed,
                "method": condition.method,
                "ot_mode": condition.ot_mode,
                "condition": condition.label,
                "step": step,
                "loss": raw_loss_for_log,
                "loss_optimized": float(loss.detach().item()),
            }
            row.update(logs)
            history.append(row)

    train_seconds = time.perf_counter() - started
    return model.eval(), history, convergence_metrics(losses), train_seconds


@torch.no_grad()
def generate_samples(model: nn.Module, noise: Tensor, n_steps: int) -> Tensor:
    x = noise.clone()
    device = x.device
    dtype = x.dtype
    batch_size = x.shape[0]
    dt = 1.0 / float(n_steps)
    for i in range(n_steps, 0, -1):
        r = torch.full((batch_size, 1), (i - 1) * dt, device=device, dtype=dtype)
        t = torch.full((batch_size, 1), i * dt, device=device, dtype=dtype)
        velocity = model(x, r, t)
        x = x - velocity * dt
    return x


@torch.no_grad()
def generate_sample_trajectory(model: nn.Module, noise: Tensor, n_steps: int) -> Tensor:
    x = noise.clone()
    device = x.device
    dtype = x.dtype
    batch_size = x.shape[0]
    dt = 1.0 / float(n_steps)
    states = [x.clone()]
    for i in range(n_steps, 0, -1):
        r = torch.full((batch_size, 1), (i - 1) * dt, device=device, dtype=dtype)
        t = torch.full((batch_size, 1), i * dt, device=device, dtype=dtype)
        velocity = model(x, r, t)
        x = x - velocity * dt
        states.append(x.clone())
    return torch.stack(states, dim=0)


def smooth_ema(values: list[float], alpha: float = 0.05) -> np.ndarray:
    if not values:
        return np.asarray([], dtype=np.float64)
    out = np.empty(len(values), dtype=np.float64)
    out[0] = float(values[0])
    for i in range(1, len(values)):
        out[i] = alpha * float(values[i]) + (1.0 - alpha) * out[i - 1]
    return out


def convergence_metrics(losses: list[float]) -> dict[str, float | int]:
    values = np.asarray(losses, dtype=np.float64)
    ema = smooth_ema(losses)
    if values.size == 0:
        return {
            "initial_ema_loss": math.nan,
            "final_ema_loss": math.nan,
            "min_loss": math.nan,
            "log_loss_auc": math.nan,
            "step_to_80pct_improvement": -1,
            "step_to_90pct_improvement": -1,
        }

    initial = float(ema[0])
    final = float(ema[-1])
    min_loss = float(values.min())
    log_loss_auc = float(np.trapezoid(np.log(values + 1e-12)) / max(1, values.size - 1))
    improvement = max(0.0, initial - final)

    def first_step(frac: float) -> int:
        if improvement <= 1e-12:
            return -1
        threshold = initial - frac * improvement
        idx = np.where(ema <= threshold)[0]
        return int(idx[0] + 1) if idx.size else -1

    return {
        "initial_ema_loss": initial,
        "final_ema_loss": final,
        "min_loss": min_loss,
        "log_loss_auc": log_loss_auc,
        "step_to_80pct_improvement": first_step(0.8),
        "step_to_90pct_improvement": first_step(0.9),
    }


def mmd_rbf(x: Tensor, y: Tensor) -> float:
    with torch.no_grad():
        d2_xx = torch.cdist(x, x, p=2).pow(2)
        d2_yy = torch.cdist(y, y, p=2).pow(2)
        d2_xy = torch.cdist(x, y, p=2).pow(2)
        d2_all = torch.cat([d2_xx.flatten(), d2_yy.flatten(), d2_xy.flatten(), d2_xy.flatten()])
        median = torch.quantile(d2_all.detach(), 0.5).clamp(min=1e-6)
        sigmas = median * torch.tensor([0.25, 0.5, 1.0, 2.0, 4.0], device=x.device, dtype=x.dtype)
        out = torch.zeros((), device=x.device, dtype=x.dtype)
        for sigma2 in sigmas:
            k_xx = torch.exp(-d2_xx / (2.0 * sigma2))
            k_yy = torch.exp(-d2_yy / (2.0 * sigma2))
            k_xy = torch.exp(-d2_xy / (2.0 * sigma2))
            out = out + k_xx.mean() + k_yy.mean() - 2.0 * k_xy.mean()
        return float((out / len(sigmas)).item())


def sliced_wasserstein(x: Tensor, y: Tensor, n_proj: int) -> float:
    with torch.no_grad():
        n_proj = max(1, int(n_proj))
        if x.shape[-1] == 2:
            angles = torch.linspace(0.0, math.pi, n_proj + 1, device=x.device, dtype=x.dtype)[:-1]
            dirs = torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)
        else:
            gen = torch.Generator(device=x.device)
            gen.manual_seed(0)
            dirs = torch.randn(n_proj, x.shape[-1], device=x.device, dtype=x.dtype, generator=gen)
            dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        x_proj = torch.sort(x @ dirs.T, dim=0).values
        y_proj = torch.sort(y @ dirs.T, dim=0).values
        return float((x_proj - y_proj).abs().mean().item())


def chamfer_l2(x: Tensor, y: Tensor) -> float:
    with torch.no_grad():
        d2 = torch.cdist(x, y, p=2).pow(2)
        x_to_y = d2.min(dim=1).values.mean()
        y_to_x = d2.min(dim=0).values.mean()
        return float((0.5 * (x_to_y + y_to_x)).item())


def energy_distance(x: Tensor, y: Tensor) -> float:
    with torch.no_grad():
        return float(
            (
                2.0 * torch.cdist(x, y).mean()
                - torch.cdist(x, x).mean()
                - torch.cdist(y, y).mean()
            ).item()
        )


def nearest_neighbor_gap(x: Tensor, y: Tensor) -> tuple[float, float]:
    with torch.no_grad():
        data = torch.cat([x, y], dim=0)
        labels = torch.cat(
            [
                torch.zeros(x.shape[0], device=x.device, dtype=torch.long),
                torch.ones(y.shape[0], device=x.device, dtype=torch.long),
            ],
            dim=0,
        )
        d = torch.cdist(data, data)
        d.fill_diagonal_(float("inf"))
        nn_idx = d.argmin(dim=1)
        acc = (labels[nn_idx] == labels).float().mean()
        gap = (acc - 0.5).abs()
        return float(acc.item()), float(gap.item())


def covariance(x: Tensor) -> Tensor:
    centered = x - x.mean(dim=0, keepdim=True)
    return centered.T @ centered / max(1, x.shape[0] - 1)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    condition: Condition,
    seed: int,
    train_seconds: float,
    conv: dict[str, float | int],
    args: argparse.Namespace,
    device: torch.device,
    target_metric: Tensor,
    noise_metric_raw: Tensor,
) -> list[dict[str, object]]:
    noise_metric = maybe_ot_match(target_metric, noise_metric_raw, condition.uses_ot, args.ot_method)
    training_target_metrics = evaluate_training_targets(model, condition, args, device, seed)
    # Test sampling remains an unconditional draw from the same Gaussian prior.
    generation_noise = noise_metric_raw
    rows: list[dict[str, object]] = []
    for n_steps in args.quality_generation_steps:
        generated = generate_samples(model, generation_noise, int(n_steps))
        nn_acc, nn_gap = nearest_neighbor_gap(target_metric, generated)
        row: dict[str, object] = {
            "seed": seed,
            "method": condition.method,
            "ot_mode": condition.ot_mode,
            "condition": condition.label,
            "generation_steps": int(n_steps),
            "train_seconds": train_seconds,
            "chamfer_l2": chamfer_l2(target_metric, generated),
            "mmd_rbf": mmd_rbf(target_metric, generated),
            "sliced_wasserstein": sliced_wasserstein(target_metric, generated, args.swd_projections),
            "energy_distance": energy_distance(target_metric, generated),
            "nn_accuracy": nn_acc,
            "nn_accuracy_gap": nn_gap,
            "mean_l2": float((target_metric.mean(dim=0) - generated.mean(dim=0)).norm().item()),
            "cov_l2": float((covariance(target_metric) - covariance(generated)).norm().item()),
            "used_transport_cost": float(reduce_point_loss(noise_metric - target_metric).item()),
            "raw_transport_cost": float(reduce_point_loss(noise_metric_raw - target_metric).item()),
        }
        row.update(conv)
        row.update(training_target_metrics)
        rows.append(row)
    return rows


@torch.no_grad()
def evaluate_training_targets(
    model: nn.Module,
    condition: Condition,
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    data_gen = make_generator(args.eval_seed + seed + 7000, device)
    time_gen = make_generator(args.eval_seed + seed + 8000, device)
    aux_gen = make_generator(args.eval_seed + seed + 9000, device)
    target = sample_target_2d(args.metric_samples, device, torch.float32, data_gen, args)
    noise_raw = sample_gaussian_2d(args.metric_samples, device, torch.float32, data_gen)
    noise = maybe_ot_match(target, noise_raw, condition.uses_ot, args.ot_method)
    t, r = sample_t_r(
        args.metric_samples,
        device,
        torch.float32,
        time_gen,
        args.interval_prob,
        args.endpoint_prob,
        args.per_sample_time_mask,
    )
    zt = (1.0 - t) * target + t * noise
    v_tgt = noise - target
    v_pred = model(zt, t, t)
    u_pred = model(zt, r, t)
    boundary_velocity_mse = reduce_point_loss(v_pred - v_tgt)

    if condition.method == "mean":
        return {
            "boundary_velocity_mse": float(boundary_velocity_mse.item()),
            "u_anchor_mse": float(reduce_point_loss(u_pred - v_tgt).item()),
            "target_true_mse": 0.0,
            "differential_residual_mse": math.nan,
            "dudt_abs_mean": math.nan,
            "dudt_abs_p95": math.nan,
            "dudt_clipped_fraction": math.nan,
        }

    if condition.method == "inter":
        lam = torch.rand(args.metric_samples, 1, device=device, generator=aux_gen)
        s = (1.0 - lam) * t + lam * r
        u2 = model(zt, s, t)
        z_s = zt - (t - s) * u2
        u1 = model(z_s, r, s)
        target_u = (1.0 - lam) * u1 + lam * u2
        return {
            "boundary_velocity_mse": float(boundary_velocity_mse.item()),
            "u_anchor_mse": float(reduce_point_loss(u_pred - v_tgt).item()),
            "target_true_mse": float(reduce_point_loss(target_u - v_tgt).item()),
            "differential_residual_mse": math.nan,
            "dudt_abs_mean": math.nan,
            "dudt_abs_p95": math.nan,
            "dudt_clipped_fraction": math.nan,
        }

    eps = torch.tensor(args.fd_eps, device=device, dtype=torch.float32)
    t_plus = (t + eps).clamp(max=1.0)
    plus = t_plus - t
    t_minus = (t - eps).clamp(min=0.0)
    minus = t - t_minus
    u_plus = model(zt + plus * v_pred, r, t_plus)
    u_minus = model(zt - minus * v_pred, r, t_minus)
    dudt_raw = (u_plus - u_minus) / (plus + minus + 1e-9)
    clipped_mask = dudt_raw.abs() > args.dudt_clip if args.dudt_clip > 0.0 else torch.zeros_like(dudt_raw, dtype=torch.bool)
    dudt = dudt_raw.clamp(-args.dudt_clip, args.dudt_clip) if args.dudt_clip > 0.0 else dudt_raw
    residual = u_pred + (t - r) * dudt - v_tgt
    dudt_abs = dudt_raw.abs().flatten()
    return {
        "boundary_velocity_mse": float(boundary_velocity_mse.item()),
        "u_anchor_mse": float(reduce_point_loss(u_pred - v_tgt).item()),
        "target_true_mse": float(reduce_point_loss((v_tgt - (t - r) * dudt) - v_tgt).item()),
        "differential_residual_mse": float(reduce_point_loss(residual).item()),
        "dudt_abs_mean": float(dudt_abs.mean().item()),
        "dudt_abs_p95": float(torch.quantile(dudt_abs, 0.95).item()),
        "dudt_clipped_fraction": float(clipped_mask.float().mean().item()),
    }


def summarize(rows: list[dict[str, object]], keys: Iterable[str]) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
    group_keys = ("method", "ot_mode", "generation_steps")
    for row in rows:
        grouped[tuple(row[k] for k in group_keys)].append(row)

    out: list[dict[str, object]] = []
    for group, items in sorted(grouped.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]), int(kv[0][2]))):
        summary = {key: value for key, value in zip(group_keys, group)}
        summary["n"] = len(items)
        for key in keys:
            vals = np.asarray([float(item[key]) for item in items if item.get(key) is not None], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                summary[f"{key}_mean"] = math.nan
                summary[f"{key}_std"] = math.nan
                continue
            summary[f"{key}_mean"] = float(vals.mean())
            summary[f"{key}_std"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
        out.append(summary)
    return out


def compute_ot_effects(summary: list[dict[str, object]], metrics: Iterable[str]) -> list[dict[str, object]]:
    by_group: dict[tuple[str, int, str], dict[str, object]] = {}
    for row in summary:
        by_group[(str(row["method"]), int(row["generation_steps"]), str(row["ot_mode"]))] = row

    out: list[dict[str, object]] = []
    methods = sorted({method for method, _, _ in by_group})
    steps = sorted({step for _, step, _ in by_group})
    for method in methods:
        for step in steps:
            no_ot = by_group.get((method, step, "no_ot"))
            with_ot = by_group.get((method, step, "ot"))
            if no_ot is None or with_ot is None:
                continue
            for metric in metrics:
                no_key = f"{metric}_mean"
                ot_key = f"{metric}_mean"
                if no_key not in no_ot or ot_key not in with_ot:
                    continue
                no_val = float(no_ot[no_key])
                ot_val = float(with_ot[ot_key])
                if not (math.isfinite(no_val) and math.isfinite(ot_val)):
                    continue
                absolute_improvement = no_val - ot_val
                relative_improvement = absolute_improvement / abs(no_val) if abs(no_val) > 1e-12 else math.nan
                out.append(
                    {
                        "method": method,
                        "generation_steps": step,
                        "metric": metric,
                        "no_ot_mean": no_val,
                        "ot_mean": ot_val,
                        "absolute_improvement_no_ot_minus_ot": absolute_improvement,
                        "relative_improvement": relative_improvement,
                    }
                )
    return out


def compute_step_effects(summary: list[dict[str, object]], metrics: Iterable[str]) -> list[dict[str, object]]:
    by_condition: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in summary:
        by_condition[(str(row["method"]), str(row["ot_mode"]))].append(row)

    out: list[dict[str, object]] = []
    for (method, ot_mode), rows in sorted(by_condition.items()):
        rows = sorted(rows, key=lambda row: int(row["generation_steps"]))
        if not rows:
            continue
        reference = rows[-1]
        reference_step = int(reference["generation_steps"])
        for row in rows:
            step = int(row["generation_steps"])
            for metric in metrics:
                metric_key = f"{metric}_mean"
                if metric_key not in row or metric_key not in reference:
                    continue
                value = float(row[metric_key])
                reference_value = float(reference[metric_key])
                if not (math.isfinite(value) and math.isfinite(reference_value)):
                    continue
                gap = value - reference_value
                relative_gap = gap / abs(reference_value) if abs(reference_value) > 1e-12 else math.nan
                out.append(
                    {
                        "method": method,
                        "ot_mode": ot_mode,
                        "generation_steps": step,
                        "reference_generation_steps": reference_step,
                        "metric": metric,
                        "value_mean": value,
                        "reference_mean": reference_value,
                        "absolute_gap_to_reference": gap,
                        "relative_gap_to_reference": relative_gap,
                    }
                )
    return out


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def markdown_table(rows: list[dict[str, object]], columns: list[str], limit: int = 40) -> str:
    if not rows:
        return ""
    rows = rows[:limit]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        vals = []
        for col in columns:
            val = row.get(col, "")
            if isinstance(val, float):
                vals.append(f"{val:.6g}")
            else:
                vals.append(str(val))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def finite_mean(row: dict[str, object], metric: str) -> float:
    value = row.get(f"{metric}_mean", math.nan)
    try:
        value_f = float(value)
    except (TypeError, ValueError):
        return math.nan
    return value_f if math.isfinite(value_f) else math.nan


def best_metric_rows(
    summary: list[dict[str, object]],
    metrics: Iterable[str],
    steps: Iterable[int],
) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for step in sorted({int(step) for step in steps}):
        step_rows = [row for row in summary if int(row["generation_steps"]) == step]
        for metric in metrics:
            candidates = [row for row in step_rows if math.isfinite(finite_mean(row, metric))]
            if not candidates:
                continue
            ranked = sorted(candidates, key=lambda row: finite_mean(row, metric))
            best = ranked[0]
            runner_up = finite_mean(ranked[1], metric) if len(ranked) > 1 else math.nan
            best_value = finite_mean(best, metric)
            out.append(
                {
                    "generation_steps": step,
                    "metric": METRIC_LABELS.get(metric, metric),
                    "best_method": METHOD_LABELS.get(str(best["method"]), str(best["method"])),
                    "best_ot_mode": OT_LABELS.get(str(best["ot_mode"]), str(best["ot_mode"])),
                    "best_mean": best_value,
                    "runner_up_mean": runner_up,
                    "margin_to_runner_up": runner_up - best_value if math.isfinite(runner_up) else math.nan,
                }
            )
    return out


def ot_win_rate_rows(ot_effects: list[dict[str, object]], metrics: Iterable[str]) -> list[dict[str, object]]:
    metric_set = set(metrics)
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in ot_effects:
        if str(row.get("metric")) in metric_set:
            grouped[str(row["method"])].append(row)

    out: list[dict[str, object]] = []
    for method, rows in sorted(grouped.items()):
        if not rows:
            continue
        wins = [
            float(row["absolute_improvement_no_ot_minus_ot"]) > 0.0
            for row in rows
            if math.isfinite(float(row["absolute_improvement_no_ot_minus_ot"]))
        ]
        rel = [
            float(row["relative_improvement"])
            for row in rows
            if math.isfinite(float(row["relative_improvement"]))
        ]
        out.append(
            {
                "method": METHOD_LABELS.get(method, method),
                "ot_win_rate": float(np.mean(wins)) if wins else math.nan,
                "ot_wins": int(sum(wins)),
                "comparisons": int(len(wins)),
                "mean_relative_improvement": float(np.mean(rel)) if rel else math.nan,
            }
        )
    return out


def tensor_to_numpy(x: Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def ordered_curve_np(points: np.ndarray, args: argparse.Namespace, smooth_window: int = 1) -> np.ndarray:
    if points.shape[0] == 0:
        return points
    if getattr(args, "target_shape", "spiral") == "robot_path":
        order = np.argsort(points[:, 0])
    else:
        center = points.mean(axis=0, keepdims=True)
        angles = np.arctan2(points[:, 1] - center[:, 1], points[:, 0] - center[:, 0])
        radius = np.linalg.norm(points - center, axis=1)
        order = np.argsort(angles + 0.15 * radius)
    curve = points[order]
    window = int(smooth_window)
    if window <= 1 or curve.shape[0] < window:
        return curve
    if window % 2 == 0:
        window += 1
    pad = window // 2
    padded = np.pad(curve, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.stack(
        [
            np.convolve(padded[:, dim], kernel, mode="valid")
            for dim in range(curve.shape[1])
        ],
        axis=1,
    )


def plot_curve_trace(
    ax: plt.Axes,
    points: np.ndarray,
    args: argparse.Namespace,
    color: str,
    linewidth: float,
    alpha: float,
    zorder: int,
    smooth_window: int = 1,
) -> None:
    curve = ordered_curve_np(points, args, smooth_window=smooth_window)
    if curve.shape[0] >= 2:
        ax.plot(curve[:, 0], curve[:, 1], color=color, linewidth=linewidth, alpha=alpha, zorder=zorder)


def plot_sample_grid(
    path: Path,
    target: Tensor,
    generated: dict[tuple[str, str, int], Tensor],
    args: argparse.Namespace,
) -> None:
    rows = [("target", "target")] + [(m, o) for m in args.methods for o in args.ot_modes]
    cols = [int(x) for x in args.eval_generation_steps]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(3.3 * len(cols), 3.0 * len(rows)), squeeze=False)
    target_np = tensor_to_numpy(target)
    for row_idx, (method, ot_mode) in enumerate(rows):
        for col_idx, n_steps in enumerate(cols):
            ax = axes[row_idx, col_idx]
            if method == "target":
                points = target_np
                color = "#111827"
                title = f"Target, N={n_steps}"
            else:
                points = tensor_to_numpy(generated[(method, ot_mode, n_steps)])
                color = METHOD_COLORS.get(method, "#4b5563")
                title = f"{condition_display(method, ot_mode)}, N={n_steps}"
            ax.scatter(points[:, 0], points[:, 1], s=5, alpha=0.65, c=color, edgecolors="none")
            ax.set_title(title, fontsize=10)
            ax.set_aspect("equal")
            ax.set_xlim(args.plot_xlim[0], args.plot_xlim[1])
            ax.set_ylim(args.plot_ylim[0], args.plot_ylim[1])
            
            ax.grid(alpha=0.18)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_ot_trajectory_comparison(
    path: Path,
    target: Tensor,
    noise_raw: Tensor,
    generated: dict[tuple[str, str, int], Tensor],
    args: argparse.Namespace,
) -> None:
    methods = list(args.methods)
    ot_modes = list(args.ot_modes)
    if not methods or not ot_modes:
        return

    available_steps = sorted({key[2] for key in generated})
    if not available_steps:
        return
    generation_step = args.trajectory_step if args.trajectory_step in available_steps else available_steps[0]

    n_lines = min(int(args.trajectory_samples), target.shape[0])
    line_idx = torch.linspace(0, target.shape[0] - 1, n_lines, device=target.device).long()
    target_lines = target[line_idx]
    noise_lines = noise_raw[line_idx]
    target_np = tensor_to_numpy(target)

    columns: list[tuple[str, str]] = []
    for ot_mode in ot_modes:
        columns.append((ot_mode, "flow"))
        columns.append((ot_mode, "generated"))

    fig, axes = plt.subplots(
        len(methods),
        len(columns),
        figsize=(3.5 * len(columns), 3.3 * len(methods)),
        squeeze=False,
    )

    for row_idx, method in enumerate(methods):
        for col_idx, (ot_mode, panel) in enumerate(columns):
            ax = axes[row_idx, col_idx]
            uses_ot = ot_mode == "ot"
            title_prefix = "OT" if uses_ot else "No OT"

            if panel == "flow":
                paired_noise = maybe_ot_match(target_lines, noise_lines, uses_ot, args.ot_method)
                src = tensor_to_numpy(paired_noise)
                dst = tensor_to_numpy(target_lines)
                for src_i, dst_i in zip(src, dst):
                    ax.plot([src_i[0], dst_i[0]], [src_i[1], dst_i[1]], color="#9ca3af", alpha=0.22, linewidth=0.7)
                ax.scatter(src[:, 0], src[:, 1], s=8, c="#3b49ff", alpha=0.75, edgecolors="none", label="Noise")
                ax.scatter(dst[:, 0], dst[:, 1], s=8, c="#ff3434", alpha=0.75, edgecolors="none", label="Target")
                ax.set_title(f"{method.upper()} {title_prefix}\nPair Trajectories", fontsize=10, fontweight="bold")
                if row_idx == 0 and col_idx == 0:
                    ax.legend(fontsize=7, loc="upper right", frameon=True)
            else:
                gen = generated.get((method, ot_mode, generation_step))
                if gen is None:
                    ax.axis("off")
                    continue
                gen_np = tensor_to_numpy(gen)
                ax.scatter(target_np[:, 0], target_np[:, 1], s=5, c="#9ca3af", alpha=0.35, edgecolors="none", label="Target")
                ax.scatter(gen_np[:, 0], gen_np[:, 1], s=6, c="#ff3434", alpha=0.7, edgecolors="none", label="Generated")
                ax.set_title(
                    f"{method.upper()} {title_prefix}\nGenerated, N={generation_step}",
                    fontsize=10,
                    fontweight="bold",
                )
                if row_idx == 0 and col_idx == 1:
                    ax.legend(fontsize=7, loc="upper right", frameon=True)

            ax.set_aspect("equal")
            ax.set_xlim(args.plot_xlim[0], args.plot_xlim[1])
            ax.set_ylim(args.plot_ylim[0], args.plot_ylim[1])
            ax.grid(alpha=0.18)

    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_learning_curves(path: Path, history: list[dict[str, object]]) -> None:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in history:
        grouped[str(row["condition"])].append(row)
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, rows in sorted(grouped.items()):
        rows = sorted(rows, key=lambda r: (int(r["seed"]), int(r["step"])))
        by_step: dict[int, list[float]] = defaultdict(list)
        for row in rows:
            by_step[int(row["step"])].append(float(row["loss"]))
        steps = np.asarray(sorted(by_step), dtype=np.int64)
        means = np.asarray([np.mean(by_step[int(s)]) for s in steps], dtype=np.float64)
        ax.plot(steps, means, label=label)
    ax.set_xlabel("step")
    ax.set_ylabel("raw training loss")
    ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def format_distribution_axis(
    ax: plt.Axes,
    args: argparse.Namespace,
    show_ticklabels: bool = False,
    grid_alpha: float = 0.12,
) -> None:
    ax.set_aspect("equal")
    ax.set_xlim(args.plot_xlim[0], args.plot_xlim[1])
    ax.set_ylim(args.plot_ylim[0], args.plot_ylim[1])
    ax.grid(alpha=grid_alpha, linewidth=0.5)
    ax.tick_params(length=2.0, width=0.6, pad=1.0)
    if not show_ticklabels:
        ax.tick_params(labelbottom=False, labelleft=False)


def set_axis_labels(ax: plt.Axes, row_idx: int, col_idx: int, n_rows: int) -> None:
    if row_idx == n_rows - 1:
        ax.set_xlabel("x1", labelpad=1)
    if col_idx == 0:
        ax.set_ylabel("x2", labelpad=1)


def draw_generation_with_trajectories(
    ax: plt.Axes,
    target_np: np.ndarray,
    generated: Tensor,
    trajectory: Tensor | None,
    method: str,
    args: argparse.Namespace,
) -> None:
    points = tensor_to_numpy(generated)
    if getattr(args, "target_shape", "spiral") == "robot_path":
        plot_curve_trace(
            ax,
            target_np,
            args,
            color=PAIR_COLORS["target"],
            linewidth=1.4,
            alpha=0.24,
            zorder=0,
            smooth_window=9,
        )
    ax.scatter(
        target_np[:, 0],
        target_np[:, 1],
        s=1.2 if getattr(args, "target_shape", "spiral") == "robot_path" else 2.0,
        alpha=0.08 if getattr(args, "target_shape", "spiral") == "robot_path" else 0.16,
        c=PAIR_COLORS["target"],
        edgecolors="none",
        rasterized=True,
        zorder=0,
    )
    if trajectory is not None:
        paths = tensor_to_numpy(trajectory)
        if paths.ndim == 3 and paths.shape[0] >= 2 and paths.shape[1] > 0:
            for sample_path in np.moveaxis(paths, 0, 1):
                ax.plot(
                    sample_path[:, 0],
                    sample_path[:, 1],
                    color=PAIR_COLORS["path"],
                    alpha=0.42,
                    linewidth=0.58,
                    zorder=1,
                )
            starts = paths[0]
            ax.scatter(
                starts[:, 0],
                starts[:, 1],
                s=6,
                c=PAIR_COLORS["prior"],
                alpha=0.68,
                edgecolors="none",
                rasterized=True,
                zorder=2,
            )
    if getattr(args, "target_shape", "spiral") == "robot_path":
        plot_curve_trace(
            ax,
            points,
            args,
            color=METHOD_COLORS.get(method, "#4b5563"),
            linewidth=1.15,
            alpha=0.88,
            zorder=4,
            smooth_window=17,
        )
    ax.scatter(
        points[:, 0],
        points[:, 1],
        s=2.4,
        alpha=0.46 if getattr(args, "target_shape", "spiral") == "robot_path" else 0.70,
        c=METHOD_COLORS.get(method, "#4b5563"),
        edgecolors="none",
        rasterized=True,
        zorder=3,
    )
    format_distribution_axis(ax, args, grid_alpha=0.08)


def plot_paper_sample_grid(
    path: Path,
    target: Tensor,
    generated: dict[tuple[str, str, int], Tensor],
    args: argparse.Namespace,
) -> None:
    rows = [(m, o) for m in args.methods for o in args.ot_modes]
    cols = [int(x) for x in args.eval_generation_steps]
    if not rows or not cols:
        return

    fig, axes = plt.subplots(
        len(rows),
        len(cols),
        figsize=(2.15 * len(cols), 1.95 * len(rows)),
        sharex=True,
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )
    target_np = tensor_to_numpy(target)
    for row_idx, (method, ot_mode) in enumerate(rows):
        for col_idx, n_steps in enumerate(cols):
            ax = axes[row_idx, col_idx]
            key = (method, ot_mode, n_steps)
            if key not in generated:
                ax.axis("off")
                continue
            points = tensor_to_numpy(generated[key])
            ax.scatter(
                target_np[:, 0],
                target_np[:, 1],
                s=2.0,
                alpha=0.18,
                c=PAIR_COLORS["target"],
                edgecolors="none",
                rasterized=True,
                label="data" if row_idx == 0 and col_idx == 0 else None,
            )
            ax.scatter(
                points[:, 0],
                points[:, 1],
                s=3.2,
                alpha=0.72,
                c=METHOD_COLORS.get(method, "#4b5563"),
                edgecolors="none",
                rasterized=True,
                label="generated" if row_idx == 0 and col_idx == 0 else None,
            )
            if row_idx == 0:
                ax.set_title(f"N={n_steps}", pad=3)
            if col_idx == 0:
                ax.text(
                    -0.13,
                    0.5,
                    condition_display(method, ot_mode).replace(" / ", "\n"),
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=8,
                )
            format_distribution_axis(ax, args)
            set_axis_labels(ax, row_idx, col_idx, len(rows))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02), frameon=False)
    save_paper_figure(fig, path, int(args.paper_dpi))
    plt.close(fig)


def plot_compact_trajectory_grid(
    path: Path,
    target: Tensor,
    generated: dict[tuple[str, str, int], Tensor],
    trajectories: dict[tuple[str, str, int], Tensor],
    args: argparse.Namespace,
) -> None:
    methods = [method for method in args.compact_figure_methods if method in args.methods]
    steps = [int(step) for step in args.compact_figure_steps]
    ot_modes = [ot_mode for ot_mode in ("no_ot", "ot") if ot_mode in args.ot_modes]
    columns = [(ot_mode, step) for ot_mode in ot_modes for step in steps]
    if not methods or not columns:
        return

    n_rows = len(methods)
    n_cols = len(columns) + 2
    fig = plt.figure(
        figsize=(2.02 * n_cols, 2.08 * n_rows),
        constrained_layout=True,
    )
    grid = fig.add_gridspec(n_rows, n_cols, width_ratios=[1.1, 1.1] + [1.0] * len(columns))
    target_np = tensor_to_numpy(target)

    ref_ax = fig.add_subplot(grid[:, :2])
    if getattr(args, "target_shape", "spiral") == "robot_path":
        plot_curve_trace(
            ref_ax,
            target_np,
            args,
            color=PAIR_COLORS["target"],
            linewidth=2.2,
            alpha=0.96,
            zorder=2,
            smooth_window=9,
        )
    ref_ax.scatter(
        target_np[:, 0],
        target_np[:, 1],
        s=4.0 if getattr(args, "target_shape", "spiral") == "robot_path" else 3.5,
        alpha=0.30 if getattr(args, "target_shape", "spiral") == "robot_path" else 0.72,
        c=PAIR_COLORS["target"],
        edgecolors="none",
        rasterized=True,
        zorder=3,
    )
    ref_ax.set_title(f"Reference\n{TARGET_LABELS.get(args.target_shape, args.target_shape)}", pad=5)
    format_distribution_axis(ref_ax, args, show_ticklabels=True, grid_alpha=0.08)
    ref_ax.set_xlabel("x1", labelpad=1)
    ref_ax.set_ylabel("x2", labelpad=1)

    for row_idx, method in enumerate(methods):
        for col_idx, (ot_mode, step) in enumerate(columns, start=1):
            ax = fig.add_subplot(grid[row_idx, col_idx + 1], sharex=ref_ax, sharey=ref_ax)
            key = (method, ot_mode, step)
            if key not in generated:
                ax.axis("off")
                continue
            draw_generation_with_trajectories(
                ax=ax,
                target_np=target_np,
                generated=generated[key],
                trajectory=trajectories.get(key),
                method=method,
                args=args,
            )
            if row_idx == 0:
                ax.set_title(f"{OT_LABELS.get(ot_mode, ot_mode)}\nN={step}", pad=3)
            if col_idx == 1:
                ax.text(
                    -0.16,
                    0.5,
                    METHOD_LABELS.get(method, method),
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=8,
                    rotation=90,
                )
            if row_idx == n_rows - 1:
                ax.set_xlabel("x1", labelpad=1)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PAIR_COLORS["target"], markersize=4, label="data"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PAIR_COLORS["prior"], markersize=4, label="prior start"),
        Line2D([0], [0], color=PAIR_COLORS["path"], linewidth=1.0, label="Euler path"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#4b5563", markersize=4, label="generated"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.63, 1.04), frameon=False)
    save_paper_figure(fig, path, int(args.paper_dpi))
    plt.close(fig)


def plot_paper_integrated_trajectories(
    path: Path,
    target: Tensor,
    trajectories: dict[tuple[str, str], Tensor],
    args: argparse.Namespace,
) -> None:
    methods = list(args.methods)
    ot_modes = list(args.ot_modes)
    if not methods or not ot_modes or not trajectories:
        return

    fig, axes = plt.subplots(
        len(methods),
        len(ot_modes),
        figsize=(3.35 * len(ot_modes), 3.15 * len(methods)),
        sharex=True,
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )
    target_np = tensor_to_numpy(target)
    for row_idx, method in enumerate(methods):
        for col_idx, ot_mode in enumerate(ot_modes):
            ax = axes[row_idx, col_idx]
            key = (method, ot_mode)
            if key not in trajectories:
                ax.axis("off")
                continue

            paths = tensor_to_numpy(trajectories[key])
            if paths.ndim != 3 or paths.shape[0] < 2 or paths.shape[1] == 0:
                ax.axis("off")
                continue

            starts = paths[0]
            ends = paths[-1]
            ax.scatter(
                target_np[:, 0],
                target_np[:, 1],
                s=2.0,
                c=PAIR_COLORS["target"],
                alpha=0.08,
                edgecolors="none",
                rasterized=True,
                zorder=0,
            )
            for sample_path in np.moveaxis(paths, 0, 1):
                ax.plot(
                    sample_path[:, 0],
                    sample_path[:, 1],
                    color=PAIR_COLORS["path"],
                    alpha=0.50,
                    linewidth=0.75,
                    zorder=1,
                )
            ax.scatter(
                starts[:, 0],
                starts[:, 1],
                s=18,
                facecolors="#dbeafe",
                edgecolors=PAIR_COLORS["prior"],
                linewidths=1.0,
                alpha=0.9,
                label="Noise",
                rasterized=True,
                zorder=3,
            )
            ax.scatter(
                ends[:, 0],
                ends[:, 1],
                s=18,
                facecolors="#fee2e2",
                edgecolors=PAIR_COLORS["data"],
                linewidths=1.0,
                alpha=0.9,
                label="Gen",
                rasterized=True,
                zorder=4,
            )
            if row_idx == 0:
                ax.set_title(f"{OT_LABELS.get(ot_mode, ot_mode)}\nN={int(args.trajectory_step)}", pad=3)
            if col_idx == 0:
                ax.text(
                    -0.11,
                    0.5,
                    METHOD_LABELS.get(method, method),
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=8,
                )
            ax.set_aspect("equal")
            ax.set_xlim(args.plot_xlim[0], args.plot_xlim[1])
            ax.set_ylim(args.plot_ylim[0], args.plot_ylim[1])
            ax.grid(False)
            ax.tick_params(length=2.0, width=0.6, pad=1.0)
            ax.tick_params(labelbottom=row_idx == len(methods) - 1, labelleft=col_idx == 0)
            set_axis_labels(ax, row_idx, col_idx, len(methods))
            if row_idx == 0 and col_idx == 0:
                ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#d1d5db")
    save_paper_figure(fig, path, int(args.paper_dpi))
    plt.close(fig)


def plot_paper_pairing_chords(path: Path, target: Tensor, noise_raw: Tensor, args: argparse.Namespace) -> None:
    ot_modes = list(args.ot_modes)
    if not ot_modes:
        return
    n_lines = min(int(args.trajectory_samples), int(target.shape[0]), 160)
    if n_lines <= 0:
        return
    line_idx = torch.linspace(0, target.shape[0] - 1, n_lines, device=target.device).long()
    target_lines = target[line_idx]
    noise_lines = noise_raw[line_idx]

    fig, axes = plt.subplots(
        1,
        len(ot_modes),
        figsize=(2.65 * len(ot_modes), 2.55),
        sharex=True,
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )
    for col_idx, ot_mode in enumerate(ot_modes):
        ax = axes[0, col_idx]
        paired_noise = maybe_ot_match(target_lines, noise_lines, ot_mode == "ot", args.ot_method)
        src = tensor_to_numpy(paired_noise)
        dst = tensor_to_numpy(target_lines)
        transport_cost = reduce_point_loss(paired_noise - target_lines).item()
        for src_i, dst_i in zip(src, dst):
            ax.plot([src_i[0], dst_i[0]], [src_i[1], dst_i[1]], color="#6b7280", alpha=0.22, linewidth=0.42)
        ax.scatter(
            src[:, 0],
            src[:, 1],
            s=7,
            c=PAIR_COLORS["prior"],
            alpha=0.78,
            edgecolors="none",
            rasterized=True,
            label="prior",
        )
        ax.scatter(
            dst[:, 0],
            dst[:, 1],
            s=7,
            c=PAIR_COLORS["data"],
            alpha=0.78,
            edgecolors="none",
            rasterized=True,
            label="data",
        )
        ax.set_title(f"{OT_LABELS.get(ot_mode, ot_mode)}\ntransport={transport_cost:.3g}", pad=3)
        format_distribution_axis(ax, args, show_ticklabels=True)
        set_axis_labels(ax, 0, col_idx, 1)
        if col_idx == 0:
            ax.legend(loc="upper right", frameon=False)
    save_paper_figure(fig, path, int(args.paper_dpi))
    plt.close(fig)


def compact_step_ticks(steps: Iterable[int]) -> list[int]:
    values = sorted({int(step) for step in steps})
    if len(values) <= 12:
        return values
    max_step = values[-1]
    candidates = [1, 10, 20, 40, 60, 80, 100]
    ticks = [step for step in candidates if step in values]
    if max_step not in ticks:
        ticks.append(max_step)
    if values[0] not in ticks:
        ticks.insert(0, values[0])
    return sorted(set(ticks))


def format_steps_for_report(steps: Iterable[int]) -> str:
    values = sorted({int(step) for step in steps})
    if not values:
        return "[]"
    if values == list(range(values[0], values[-1] + 1)):
        return f"{values[0]}..{values[-1]}"
    if len(values) > 16:
        preview = ", ".join(str(step) for step in values[:8])
        tail = ", ".join(str(step) for step in values[-4:])
        return f"[{preview}, ..., {tail}]"
    return str(values)


def plot_paper_metric_curves(
    path: Path,
    summary: list[dict[str, object]],
    args: argparse.Namespace,
    methods: Iterable[str] | None = None,
) -> None:
    methods_to_plot = list(args.methods if methods is None else methods)
    if not methods_to_plot:
        return
    metrics = [(metric, METRIC_LABELS.get(metric, metric)) for metric in QUALITY_METRICS]
    fig, axes = plt.subplots(1, len(metrics), figsize=(2.45 * len(metrics), 2.75), constrained_layout=False)
    fig.subplots_adjust(top=0.82, wspace=0.38)
    if len(metrics) == 1:
        axes = [axes]

    for ax, (metric, ylabel) in zip(axes, metrics):
        y_values: list[float] = []
        for method in methods_to_plot:
            for ot_mode in args.ot_modes:
                rows = [
                    row
                    for row in summary
                    if str(row["method"]) == method and str(row["ot_mode"]) == ot_mode
                ]
                rows = sorted(rows, key=lambda row: int(row["generation_steps"]))
                if not rows:
                    continue
                steps = np.asarray([int(row["generation_steps"]) for row in rows], dtype=np.float64)
                means = np.asarray([float(row[f"{metric}_mean"]) for row in rows], dtype=np.float64)
                stds = np.asarray([float(row.get(f"{metric}_std", 0.0)) for row in rows], dtype=np.float64)
                label = condition_display(method, ot_mode)
                markevery = max(1, len(steps) // 12) if len(steps) > 20 else 1
                y_values.extend((means + np.nan_to_num(stds, nan=0.0)).tolist())
                ax.plot(
                    steps,
                    means,
                    color=METHOD_COLORS.get(method, "#4b5563"),
                    linestyle=OT_LINESTYLES.get(ot_mode, "-"),
                    marker=METHOD_MARKERS.get(method, "o"),
                    markersize=3.0,
                    markevery=markevery,
                    linewidth=1.5,
                    markerfacecolor=METHOD_COLORS.get(method, "#4b5563") if ot_mode == "no_ot" else "white",
                    markeredgewidth=0.8,
                    label=label,
                )
                if np.any(np.isfinite(stds) & (stds > 0)):
                    lower = np.maximum(0.0, means - stds)
                    upper = means + stds
                    ax.fill_between(steps, lower, upper, color=METHOD_COLORS.get(method, "#4b5563"), alpha=0.08)
        ax.set_xlabel("generation steps")
        ax.set_ylabel(ylabel)
        finite_y = np.asarray([value for value in y_values if math.isfinite(value)], dtype=np.float64)
        if args.paper_metric_log_y and finite_y.size:
            positive_y = finite_y[finite_y > 0.0]
            if positive_y.size:
                ymax = float(args.paper_metric_ymax) if args.paper_metric_ymax is not None else float(np.max(positive_y) * 1.15)
                ax.set_yscale("log")
                ax.set_ylim(float(np.min(positive_y) * 0.8), ymax)
        elif args.paper_metric_ymax is not None:
            ax.set_ylim(0.0, float(args.paper_metric_ymax))
        elif finite_y.size:
            ymax = float(np.max(finite_y))
            ax.set_ylim(0.0, ymax * 1.08 if ymax > 0.0 else 1.0)
        ax.set_xticks(compact_step_ticks(args.quality_generation_steps))
        ax.grid(alpha=0.22, linewidth=0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=len(labels),
            frameon=False,
            bbox_to_anchor=(0.5, 0.99),
            handlelength=2.8,
        )
    save_paper_figure(fig, path, int(args.paper_dpi))
    plt.close(fig)


def plot_paper_metric_curves_without_plain(path: Path, summary: list[dict[str, object]], args: argparse.Namespace) -> None:
    methods = [method for method in args.methods if method != "mean"]
    plot_paper_metric_curves(path, summary, args, methods=methods)


def plot_paper_training_curves(path: Path, history: list[dict[str, object]], args: argparse.Namespace) -> None:
    by_condition_step: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for row in history:
        by_condition_step[(str(row["method"]), str(row["ot_mode"]), int(row["step"]))].append(float(row["loss"]))

    fig, ax = plt.subplots(figsize=(5.25, 3.0), constrained_layout=True)
    for method in args.methods:
        for ot_mode in args.ot_modes:
            steps = sorted({step for m, o, step in by_condition_step if m == method and o == ot_mode})
            if not steps:
                continue
            means = np.asarray([np.mean(by_condition_step[(method, ot_mode, step)]) for step in steps], dtype=np.float64)
            stds = np.asarray([np.std(by_condition_step[(method, ot_mode, step)], ddof=1) if len(by_condition_step[(method, ot_mode, step)]) > 1 else 0.0 for step in steps], dtype=np.float64)
            steps_np = np.asarray(steps, dtype=np.float64)
            color = METHOD_COLORS.get(method, "#4b5563")
            ax.plot(
                steps_np,
                means,
                color=color,
                linestyle=OT_LINESTYLES.get(ot_mode, "-"),
                marker=METHOD_MARKERS.get(method, "o"),
                markersize=3.0,
                markevery=max(1, len(steps_np) // 12) if len(steps_np) > 20 else 1,
                markerfacecolor=color if ot_mode == "no_ot" else "white",
                markeredgewidth=0.8,
                linewidth=1.6,
                label=condition_display(method, ot_mode),
            )
            if np.any(stds > 0):
                ax.fill_between(steps_np, np.maximum(1e-12, means - stds), means + stds, color=color, alpha=0.08)
    ax.set_xlabel("training step")
    ax.set_ylabel("raw training loss")
    ax.set_yscale("log")
    ax.grid(alpha=0.22, linewidth=0.5)
    ax.legend(frameon=False, ncol=2)
    save_paper_figure(fig, path, int(args.paper_dpi))
    plt.close(fig)


def write_report(
    path: Path,
    args: argparse.Namespace,
    summary: list[dict[str, object]],
    ot_effects: list[dict[str, object]],
    step_effects: list[dict[str, object]],
) -> None:
    one_step = [row for row in summary if int(row["generation_steps"]) == 1]
    one_step_ot_effects = [row for row in ot_effects if int(row["generation_steps"]) == 1]
    quality_metric_set = set(QUALITY_METRICS)
    quality_ot_effects = [row for row in ot_effects if str(row["metric"]) in quality_metric_set]
    quality_step_effects = [row for row in step_effects if str(row["metric"]) in quality_metric_set]
    report_steps = sorted({1, max(args.quality_generation_steps)})
    best_rows = best_metric_rows(summary, QUALITY_METRICS, report_steps)
    ot_win_rows = ot_win_rate_rows(ot_effects, QUALITY_METRICS)
    columns = [
        "method",
        "ot_mode",
        "generation_steps",
        "chamfer_l2_mean",
        "mmd_rbf_mean",
        "sliced_wasserstein_mean",
        "energy_distance_mean",
        "nn_accuracy_gap_mean",
        "final_ema_loss_mean",
        "boundary_velocity_mse_mean",
        "u_anchor_mse_mean",
        "target_true_mse_mean",
        "dudt_abs_p95_mean",
    ]
    effect_columns = [
        "method",
        "metric",
        "no_ot_mean",
        "ot_mean",
        "absolute_improvement_no_ot_minus_ot",
        "relative_improvement",
    ]
    step_columns = [
        "method",
        "ot_mode",
        "generation_steps",
        "reference_generation_steps",
        "metric",
        "value_mean",
        "reference_mean",
        "absolute_gap_to_reference",
        "relative_gap_to_reference",
    ]
    best_columns = [
        "generation_steps",
        "metric",
        "best_method",
        "best_ot_mode",
        "best_mean",
        "runner_up_mean",
        "margin_to_runner_up",
    ]
    win_columns = [
        "method",
        "ot_win_rate",
        "ot_wins",
        "comparisons",
        "mean_relative_improvement",
    ]
    text = f"""# SplitMeanFlow 2D Objective and OT Benchmark

This benchmark is intentionally separate from `splitmean_flow_2d_inter.py` and
`splitmean_flow_2d_diff.py`. It mirrors their two training objectives while
adding controlled OT/no-OT conditions, fixed evaluation sets, CSV metrics, and
plots.

## Paper-Level Takeaways

Use this section as the first pass for paper writing; then verify the numerical
claim against `summary_metrics.csv` before freezing the manuscript.

{markdown_table(best_rows, best_columns, limit=80)}

## OT Win Rate

The table counts how often OT improves lower-is-better quality metrics across
all evaluated sampling steps. A positive relative improvement means
`No OT - OT > 0`.

{markdown_table(ot_win_rows, win_columns)}

## Compared Objectives

- `inter` / Integral: interval split target,
  `u_tgt = (1-lambda) u(z_s,r,s) + lambda u(z_t,s,t)`, stop-gradient.
- `diff` / Differential: finite-difference target,
  `u_tgt = v_tgt - (t-r) d_t u`, stop-gradient.
- `mean` / Mean: direct average-velocity target,
  `u_tgt = noise - data`, stop-gradient. This is the simplest direct mean
  baseline for the linear path.

Both objectives keep the same two main losses as the demos:

`loss = loss_weight_v * ||v_pred - v_tgt||^2 + loss_weight_u * adaptive_l2(u_pred - u_tgt)`

The optional `u_anchor_weight` adds a direct one-step-field anchor
`||u_pred - v_tgt||^2` for stability studies. The default is `{args.u_anchor_weight}`.

## Protocol

- Methods: `{args.methods}`
- OT modes: `{args.ot_modes}`
- OT method: `{args.ot_method}`. Use `sort` for fast sweeps and `exact` for
  final small-batch Hungarian OT runs.
- Seeds: `{args.seeds}`
- Train steps: `{args.train_steps}`
- Batch size: `{args.batch_size}`
- Hidden dim: `{args.hidden_dim}`
- Target shape: `{TARGET_LABELS.get(args.target_shape, args.target_shape)}`
- Target noise: `{target_noise(args)}`
- Loss weights: `v={args.loss_weight_v}`, `u={args.loss_weight_u}`, `u_anchor={args.u_anchor_weight}`
- Interval probability: `{args.interval_prob}`
- Endpoint `(t=1,r=0)` probability: `{args.endpoint_prob}`
- Per-sample time mask: `{args.per_sample_time_mask}`
- Differential finite-difference eps: `{args.fd_eps}`
- Differential dudt clip: `{args.dudt_clip}`
- Evaluation samples: `{args.metric_samples}`
- Metric generation steps: `{format_steps_for_report(args.quality_generation_steps)}`
- Sample-grid generation steps: `{format_steps_for_report(args.eval_generation_steps)}`
- Compact trajectory figure methods: `{args.compact_figure_methods}`
- Compact trajectory figure steps: `{format_steps_for_report(args.compact_figure_steps)}`
- Compact trajectory samples per panel: `{args.compact_trajectory_samples}`
- Integrated trajectory paper plot: `{args.trajectory_samples}` prior samples,
  Euler sampling uses `N={args.trajectory_step}`.
- Metric-curve y limit: `{args.paper_metric_ymax if args.paper_metric_ymax is not None else "auto"}`
- Metric-curve log y-axis: `{args.paper_metric_log_y}`

Evaluation sampling always starts from the same raw Gaussian prior for OT and
no-OT models. OT only changes the training/evaluation coupling used to define
paired targets and transport cost; it does not give the sampler paired test
data.

## One-Step Summary

Lower is better for Chamfer, MMD, SWD, energy distance, `|1NN-0.5|`, losses,
residuals, and `dudt` magnitude.

{markdown_table(one_step, columns)}

## One-Step OT Effect

Positive `absolute_improvement_no_ot_minus_ot` means the OT condition reduced
the metric. Lower is better for the metrics shown here.

{markdown_table(one_step_ot_effects, effect_columns, limit=100)}

## Quality OT Effect by Step

This table is the paper-facing OT ablation: positive improvement means OT
improves generation quality at that sampling step.

{markdown_table(quality_ot_effects, effect_columns, limit=120)}

## Step Efficiency

This compares each sampling step count with the largest evaluated step count in
the same method/OT condition. Values close to zero mean the cheaper sampler is
already close to the reference step count.

{markdown_table(quality_step_effects, step_columns, limit=120)}

## All Summary Rows

{markdown_table(summary, columns, limit=100)}

## Reading Guide

- Generation quality: `chamfer_l2`, deterministic fixed-angle
  `sliced_wasserstein`, `mmd_rbf`, `energy_distance`, `nn_accuracy_gap`,
  `mean_l2`, `cov_l2`.
- Convergence speed: `final_ema_loss`, `min_loss`, `log_loss_auc`,
  `step_to_80pct_improvement`, `step_to_90pct_improvement`.
- One-step safety: `u_anchor_mse` measures the actual field used by N=1
  sampling.
- Diff stability: `dudt_abs_mean`, `dudt_abs_p95`, and
  `dudt_clipped_fraction`.
- Self-distillation drift: `target_true_mse` measures how far the generated
  self-target is from the true paired velocity `noise - data`.
- `paper_pairing_geometry.png/.pdf` now visualizes true integrated sampling
  paths from the same prior starts, so no-OT and OT trajectory geometry can be
  compared directly.
- `pairing_chords.png/.pdf` is the diagnostic straight-chord coupling view:
  no-OT uses random batch order, while OT reorders the same noise samples to
  shorten and de-cross the coupling lines.

## Paper Figure Assets

- Main qualitative figure: `paper_sample_grid.png/.pdf`, a compact method x OT
  x step comparison with the target shown as a gray reference in every panel.
- Compact trajectory figure: `compact_trajectory_grid.png/.pdf`, reference data
  plus Differential and Plain FM at N=1 and N=8, with Euler paths overlaid in
  each generated panel.
- Main quantitative figure: `paper_metric_curves.png/.pdf`, generation metrics
  across sampling steps with seed-level standard-deviation bands.
- Objective-only quantitative figure: `paper_metric_curves_no_plain.png/.pdf`,
  the same metric curves after removing the Plain baseline.
- Mechanism figure: `paper_pairing_geometry.png/.pdf`, no-OT vs OT integrated
  trajectories from matched prior starts.
- Coupling diagnostic: `pairing_chords.png/.pdf`, straight-chord no-OT vs OT
  pairings with average transport cost in each panel title.
- Supplement: `paper_training_curves.png/.pdf`, mean training curves across
  seeds.

All numerical outputs are also written to CSV and `metrics.json`, so tables can
be regenerated without reading figure pixels.
"""
    path.write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare split mean-flow inter/diff objectives with OT ablations.")
    parser.add_argument("--out-dir", type=Path, default=Path("splitmean_inter_diff_benchmark_2d"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--methods", choices=list(METHODS), nargs="+", default=list(METHODS))
    parser.add_argument("--ot-modes", choices=list(OT_MODES), nargs="+", default=list(OT_MODES))
    parser.add_argument("--ot-method", choices=["exact", "sort"], default="sort")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--eval-seed", type=int, default=12345)

    parser.add_argument("--train-steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--normalize-total-loss", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--normalize-total-loss-c", type=float, default=0.01)

    parser.add_argument("--loss-weight-v", type=float, default=1.0)
    parser.add_argument("--loss-weight-u", type=float, default=0.01)
    parser.add_argument("--u-anchor-weight", type=float, default=0.0)
    parser.add_argument("--adaptive-gamma", type=float, default=0.5)
    parser.add_argument("--adaptive-c", type=float, default=1e-3)
    parser.add_argument("--interval-prob", type=float, default=0.3)
    parser.add_argument("--endpoint-prob", type=float, default=0.0)
    parser.add_argument("--per-sample-time-mask", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--fd-eps", type=float, default=1e-4)
    parser.add_argument("--dudt-clip", type=float, default=0.0)
    parser.add_argument("--target-shape", choices=list(TARGET_SHAPES), default="robot_path")
    parser.add_argument("--target-noise", type=float, default=None)
    parser.add_argument("--spiral-noise", type=float, default=0.1)

    parser.add_argument("--metric-samples", type=int, default=1024)
    parser.add_argument("--plot-samples", type=int, default=1200)
    parser.add_argument("--swd-projections", type=int, default=256)
    parser.add_argument("--quality-generation-steps", type=int, nargs="+", default=None)
    parser.add_argument("--eval-generation-steps", type=int, nargs="+", default=[1, 8, 32, 64])
    parser.add_argument("--trajectory-samples", type=int, default=120)
    parser.add_argument("--trajectory-step", type=int, default=32)
    parser.add_argument("--compact-figure-methods", choices=list(METHODS), nargs="+", default=["diff", "mean"])
    parser.add_argument("--compact-figure-steps", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--compact-trajectory-samples", type=int, default=40)
    parser.add_argument("--plot-xlim", type=float, nargs=2, default=[-2.5, 2.5])
    parser.add_argument("--plot-ylim", type=float, nargs=2, default=[-1.5, 1.6])
    parser.add_argument("--paper-figures", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--paper-dpi", type=int, default=300)
    parser.add_argument("--paper-metric-ymax", type=float, default=None)
    parser.add_argument("--paper-metric-log-y", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--save-models", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_plot_style()
    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.target_noise = target_noise(args)
    if args.quality_generation_steps is None:
        args.quality_generation_steps = list(range(1, 101))
    args.quality_generation_steps = sorted({max(1, int(step)) for step in args.quality_generation_steps})
    args.eval_generation_steps = sorted({max(1, int(step)) for step in args.eval_generation_steps})
    args.compact_figure_steps = sorted({max(1, int(step)) for step in args.compact_figure_steps})
    args.compact_trajectory_samples = max(0, int(args.compact_trajectory_samples))

    conditions = [Condition(method=m, ot_mode=o) for m in args.methods for o in args.ot_modes]
    eval_gen = make_generator(args.eval_seed, device)
    target_metric = sample_target_2d(args.metric_samples, device, torch.float32, eval_gen, args)
    noise_metric_raw = sample_gaussian_2d(args.metric_samples, device, torch.float32, eval_gen)
    target_plot = sample_target_2d(args.plot_samples, device, torch.float32, eval_gen, args)
    noise_plot_raw = sample_gaussian_2d(args.plot_samples, device, torch.float32, eval_gen)
    args.trajectory_step = max(1, int(args.trajectory_step))
    args.trajectory_samples = max(0, int(args.trajectory_samples))
    trajectory_count = min(args.trajectory_samples, int(noise_plot_raw.shape[0]))
    if trajectory_count > 0:
        trajectory_idx = torch.linspace(0, noise_plot_raw.shape[0] - 1, trajectory_count, device=device).long()
        trajectory_noise_raw = noise_plot_raw[trajectory_idx]
    else:
        trajectory_noise_raw = noise_plot_raw[:0]
    compact_trajectory_count = min(args.compact_trajectory_samples, int(noise_plot_raw.shape[0]))
    if compact_trajectory_count > 0:
        compact_trajectory_idx = torch.linspace(0, noise_plot_raw.shape[0] - 1, compact_trajectory_count, device=device).long()
        compact_trajectory_noise_raw = noise_plot_raw[compact_trajectory_idx]
    else:
        compact_trajectory_noise_raw = noise_plot_raw[:0]

    all_history: list[dict[str, object]] = []
    all_metrics: list[dict[str, object]] = []
    first_seed_generated: dict[tuple[str, str, int], Tensor] = {}
    first_seed_trajectories: dict[tuple[str, str], Tensor] = {}
    first_seed_compact_trajectories: dict[tuple[str, str, int], Tensor] = {}

    for seed in args.seeds:
        for condition in conditions:
            print(json.dumps({"event": "train_start", "condition": condition.label, "seed": seed}, ensure_ascii=False))
            model, history, conv, train_seconds = train_condition(condition, seed, args, device)
            all_history.extend(history)
            print(
                json.dumps(
                    {
                        "event": "train_done",
                        "condition": condition.label,
                        "seed": seed,
                        "seconds": round(train_seconds, 3),
                        "final_ema_loss": round(float(conv["final_ema_loss"]), 6),
                    },
                    ensure_ascii=False,
                )
            )
            rows = evaluate_model(
                model=model,
                condition=condition,
                seed=seed,
                train_seconds=train_seconds,
                conv=conv,
                args=args,
                device=device,
                target_metric=target_metric,
                noise_metric_raw=noise_metric_raw,
            )
            all_metrics.extend(rows)

            if seed == args.seeds[0]:
                plot_generation_steps = sorted(
                    {int(n_steps) for n_steps in args.eval_generation_steps}
                    | {int(n_steps) for n_steps in args.compact_figure_steps}
                    | {int(args.trajectory_step)}
                )
                for n_steps in plot_generation_steps:
                    first_seed_generated[(condition.method, condition.ot_mode, int(n_steps))] = (
                        generate_samples(model, noise_plot_raw, int(n_steps)).detach().cpu()
                    )
                if trajectory_noise_raw.shape[0] > 0:
                    first_seed_trajectories[(condition.method, condition.ot_mode)] = (
                        generate_sample_trajectory(model, trajectory_noise_raw, int(args.trajectory_step)).detach().cpu()
                    )
                if condition.method in args.compact_figure_methods and compact_trajectory_noise_raw.shape[0] > 0:
                    for n_steps in args.compact_figure_steps:
                        first_seed_compact_trajectories[(condition.method, condition.ot_mode, int(n_steps))] = (
                            generate_sample_trajectory(model, compact_trajectory_noise_raw, int(n_steps)).detach().cpu()
                        )

            if args.save_models:
                torch.save(model.state_dict(), args.out_dir / f"model_{condition.method}_{condition.ot_mode}_seed{seed}.pt")

    metric_keys = [
        "train_seconds",
        "chamfer_l2",
        "mmd_rbf",
        "sliced_wasserstein",
        "energy_distance",
        "nn_accuracy_gap",
        "mean_l2",
        "cov_l2",
        "used_transport_cost",
        "raw_transport_cost",
        "initial_ema_loss",
        "final_ema_loss",
        "min_loss",
        "log_loss_auc",
        "step_to_80pct_improvement",
        "step_to_90pct_improvement",
        "boundary_velocity_mse",
        "u_anchor_mse",
        "target_true_mse",
        "differential_residual_mse",
        "dudt_abs_mean",
        "dudt_abs_p95",
        "dudt_clipped_fraction",
    ]
    summary = summarize(all_metrics, metric_keys)
    ot_effect_metrics = [
        *QUALITY_METRICS,
        "energy_distance",
        "final_ema_loss",
        "boundary_velocity_mse",
        "u_anchor_mse",
    ]
    ot_effects = compute_ot_effects(summary, ot_effect_metrics)
    step_effect_metrics = [*QUALITY_METRICS, "energy_distance"]
    step_effects = compute_step_effects(summary, step_effect_metrics)

    write_csv(args.out_dir / "training_history.csv", all_history)
    write_csv(args.out_dir / "per_seed_metrics.csv", all_metrics)
    write_csv(args.out_dir / "summary_metrics.csv", summary)
    write_csv(args.out_dir / "ot_effects.csv", ot_effects)
    write_csv(args.out_dir / "step_effects.csv", step_effects)
    json_args = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    (args.out_dir / "metrics.json").write_text(
        json.dumps(
            {
                "args": json_args,
                "summary": summary,
                "ot_effects": ot_effects,
                "step_effects": step_effects,
                "per_seed_metrics": all_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot_sample_grid(args.out_dir / "sample_grid.png", target_plot.detach().cpu(), first_seed_generated, args)
    plot_ot_trajectory_comparison(
        args.out_dir / "ot_trajectory_comparison.png",
        target_plot.detach(),
        noise_plot_raw.detach(),
        first_seed_generated,
        args,
    )
    plot_learning_curves(args.out_dir / "learning_curves.png", all_history)
    if args.paper_figures:
        plot_paper_sample_grid(args.out_dir / "paper_sample_grid.png", target_plot.detach().cpu(), first_seed_generated, args)
        plot_compact_trajectory_grid(
            args.out_dir / "compact_trajectory_grid.png",
            target_plot.detach().cpu(),
            first_seed_generated,
            first_seed_compact_trajectories,
            args,
        )
        plot_paper_integrated_trajectories(
            args.out_dir / "paper_pairing_geometry.png",
            target_plot.detach().cpu(),
            first_seed_trajectories,
            args,
        )
        plot_paper_pairing_chords(
            args.out_dir / "pairing_chords.png",
            target_plot.detach().cpu(),
            noise_plot_raw.detach().cpu(),
            args,
        )
        plot_paper_metric_curves(args.out_dir / "paper_metric_curves.png", summary, args)
        plot_paper_metric_curves_without_plain(args.out_dir / "paper_metric_curves_no_plain.png", summary, args)
        plot_paper_training_curves(args.out_dir / "paper_training_curves.png", all_history, args)
    write_report(args.out_dir / "report.md", args, summary, ot_effects, step_effects)

    print(
        json.dumps(
            {
                "done": True,
                "out_dir": str(args.out_dir),
                "report": str(args.out_dir / "report.md"),
                "sample_grid": str(args.out_dir / "sample_grid.png"),
                "ot_trajectory_comparison": str(args.out_dir / "ot_trajectory_comparison.png"),
                "paper_sample_grid": str(args.out_dir / "paper_sample_grid.png") if args.paper_figures else None,
                "compact_trajectory_grid": str(args.out_dir / "compact_trajectory_grid.png") if args.paper_figures else None,
                "paper_pairing_geometry": str(args.out_dir / "paper_pairing_geometry.png") if args.paper_figures else None,
                "pairing_chords": str(args.out_dir / "pairing_chords.png") if args.paper_figures else None,
                "paper_metric_curves": str(args.out_dir / "paper_metric_curves.png") if args.paper_figures else None,
                "paper_metric_curves_no_plain": str(args.out_dir / "paper_metric_curves_no_plain.png") if args.paper_figures else None,
                "summary_metrics": str(args.out_dir / "summary_metrics.csv"),
                "ot_effects": str(args.out_dir / "ot_effects.csv"),
                "step_effects": str(args.out_dir / "step_effects.csv"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
