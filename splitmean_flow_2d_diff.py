import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import time
from torch.autograd.functional import jvp
from torch.nn import functional as F
from einops import rearrange
import torch
from pytorch_fid import fid_score

# 文件路径
split_image="split_mean_flow"

class SimpleNet(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=256, output_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, z, r, t):
        net_input = torch.cat([z, t, t-r], dim=-1)
        return self.net(net_input)

def sample_gaussian_2d(n_samples=1000, mean=[0, 0], std=1.0, device='cpu'):
    return torch.normal(mean[0], std, (n_samples, 2), device=device)

def sample_spiral_2d(n_samples=1000, noise=0.1, device='cpu'):
    t = torch.linspace(0, 4*torch.pi, n_samples, device=device)
    r = t / (2*torch.pi)
    x = r * torch.cos(t) + torch.normal(0, noise, (n_samples,), device=device)
    y = r * torch.sin(t) + torch.normal(0, noise, (n_samples,), device=device)
    return torch.stack([x, y], dim=1)

# 还是需要有一部分t=r,
def sample_t_r(batch_size=256, device='cpu'):
    if torch.rand(1).item() < 0.3:
        samples = torch.sigmoid(torch.normal(-0.4, 1.0, (batch_size, 2), device=device))
        # enforce t > r
        t = torch.max(samples[:, 0], samples[:, 1]).unsqueeze(1)
        r = torch.min(samples[:, 0], samples[:, 1]).unsqueeze(1)
    else:
        t = torch.sigmoid(torch.normal(-0.4, 1.0, (batch_size, 1), device=device))
        r = t.clone()
    
    return t, r

# def sample_t_r(batch_size=256, device='cpu'):

#     samples = torch.sigmoid(torch.normal(-0.4, 1.0, (batch_size, 2), device=device))
#     # enforce t > r
#     t = torch.max(samples[:, 0], samples[:, 1]).unsqueeze(1)
#     r = torch.min(samples[:, 0], samples[:, 1]).unsqueeze(1)
#     mask = torch.rand(1, device=device) < 0.3

#     # torch where 确保部分t=r
#     r = torch.where(mask, r, t)
    
# Algorithm 1 SplitMeanFlow Training
# Require: Neural network uθ, a batch of data x, optimizer.
# 1: Sample time points r, t such that 0 ≤ r ≤ t ≤ 1, and sample λ ∼ U(0, 1), set s = (1 − λ)t + λr.
# 2: Sample prior ϵ ∼ N (0, I).
# 3: Construct flow path point at time t: zt = (1 − t)x + tϵ.
# 4: u2 = uθ(zt, s, t)
# 5: zs = zt − (t − s)u2
# 6: u1 = uθ(zs, r, s)
# 7: target = (1 − λ)u1 + λu2
# 8: L = ∥uθ(zt, r, t) − sg(target)∥ ▷ sg is the stop gradient function.
# 9: Update θ using the gradient of L.

#     return t, r
def compute_mean_velocity_target(zt, r, t, model, v_pred, v_tgt):
    """
    使用微分形式计算目标平均速度：
    dudt ≈ [u(t+ε, r) - u(t-ε, r)] / (2ε)，其中 u(t, r) = model(z(t), r, t)
    然后 u_tgt = v_tgt - (t - r) * dudt
    """
    dtype = zt.dtype
    eps = 1e-4 if dtype == torch.float32 else 1e-3

    with torch.no_grad():
        # 正向微扰
        t_eps_plus = (t + eps).clamp(max=1.0)
        actual_eps_plus = t_eps_plus - t
        z_eps_plus = zt + actual_eps_plus * v_pred

        # 负向微扰
        t_eps_minus = (t - eps).clamp(min=0.0)
        actual_eps_minus = t - t_eps_minus
        z_eps_minus = zt - actual_eps_minus * v_pred

        # 双倍前向计算 u(t±ε, r)
        z_dual = torch.cat([z_eps_plus, z_eps_minus], dim=0)
        t_dual = torch.cat([t_eps_plus, t_eps_minus], dim=0)
        r_dual = torch.cat([r, r], dim=0)

        u_dual = model(z_dual, r_dual, t_dual)
        u_eps_plus, u_eps_minus = torch.chunk(u_dual, 2, dim=0)

        # 数值微分
        total_eps = actual_eps_plus + actual_eps_minus + 1e-9
        dudt = (u_eps_plus - u_eps_minus) / total_eps

        # 可选裁剪（若需要稳定性可保留，此处直接使用）
        # dudt = torch.clamp(dudt, -10.0, 10.0)

    u_tgt = v_tgt - (t - r) * dudt
    return u_tgt

def create_training_data(model, n_samples=1000, device='cpu'):
    # 采样噪声和数据
    e = sample_gaussian_2d(n_samples, device=device)
    x = sample_spiral_2d(n_samples, device=device)
    
    # 采样时间对：0 ≤ r ≤ t ≤ 1
    t, r = sample_t_r(n_samples, device=device)
    t_b = rearrange(t.squeeze(-1), "b -> b 1") if t.dim() > 1 else rearrange(t, "b -> b 1")

    # 构造流路径点
    zt = (1 - t_b) * x + t_b * e

    # ---- 新增：计算瞬时速度和真实速度差 ----
    v_pred = model(zt, t, t)      # u(zt, t, t)
    v_tgt = e - x                 # 真实向量场方向

    # 使用微分形式计算目标平均速度 u_tgt
    u_tgt = compute_mean_velocity_target(zt, r, t, model, v_pred, v_tgt)

    # 预测整个区间 [r, t] 的平均速度
    u_pred = model(zt, r, t)

    # 计算损失
    u_loss = adaptive_l2_loss(u_pred - u_tgt)
    v_loss = F.mse_loss(v_pred, v_tgt)
    loss = u_loss * 0.01 + v_loss
    return loss


def adaptive_l2_loss(error, gamma=0.5, c=1e-3):
    """
    Adaptive L2 loss: sg(w) * ||Δ||_2^2, where w = 1 / (||Δ||^2 + c)^p, p = 1 - γ
    Args:
        error: Tensor of shape (B, C, W, H)
        gamma: Power used in original ||Δ||^{2γ} loss
        c: Small constant for stability
    Returns:
        Scalar loss
    """
    delta_sq = torch.mean(error ** 2, dim=tuple(range(1, error.ndim)))    
    # delta_sq = torch.sum(error ** 2, dim=tuple(range(1, error.ndim)))
    p = 1.0 - gamma
    w = 1.0 / (delta_sq + c).pow(p)
    loss = delta_sq
    return (w.detach() * loss).mean()


def train_mean_flow(model, n_epochs=1000, batch_size=256, lr=1e-3, device='cpu'):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    
    losses = []
    
    tic = time.time()
    for epoch in range(n_epochs):
        loss = create_training_data(model, batch_size, device)
        
        optimizer.zero_grad()
        
        adp_wt = (loss + 0.01) ** 1.0
        loss = loss / adp_wt.detach()
        
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        if epoch % 100 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.6f}, time: {time.time() - tic:.2f}s")
            tic = time.time()
    
    return losses

def sample_mean_flow(model, noise, n_steps=100):
    device = next(model.parameters()).device
    with torch.no_grad():
        x = noise.to(device)
        dt = 1.0 / n_steps
        
        trajectory = [x.clone().cpu()]
        
        for i in range(n_steps, 0, -1):
            r = torch.full((x.shape[0],), (i-1) * dt, device=device).unsqueeze(1)
            t = torch.full((x.shape[0],), i * dt, device=device).unsqueeze(1)
            velocity = model(x, r, t)
            x = x - velocity * dt
            trajectory.append(x.clone().cpu())
    
    return torch.stack(trajectory)

def setup_subplot(ax, title, x_lim=(-2.5, 2.5), y_lim=(-2.5, 2.5)):
    ax.set_title(title)
    ax.set_aspect('equal')
    ax.set_xlim(x_lim)
    ax.set_ylim(y_lim)

def plot_source_data(axes, x0, x1_target, x_lim, y_lim):
    axes[0, 0].scatter(x0[:, 0].cpu(), x0[:, 1].cpu(), alpha=0.6, s=20)
    setup_subplot(axes[0, 0], 'Source: 2D Gaussian', x_lim, y_lim)
    
    axes[0, 1].scatter(x1_target[:, 0].cpu(), x1_target[:, 1].cpu(), alpha=0.6, s=20, color='red')
    setup_subplot(axes[0, 1], 'Target: Spiral', x_lim, y_lim)

def plot_trajectory(ax, model, noise, x_lim, y_lim):
    trajectory = sample_mean_flow(model, noise, n_steps=64)
    for i in range(0, len(trajectory), max(1, len(trajectory)//10)):
        traj_data = trajectory[i].numpy()
        ax.scatter(traj_data[:100, 0], traj_data[:100, 1], 
                  alpha=0.4, s=5, c=plt.cm.viridis(i/len(trajectory)))
    setup_subplot(ax, 'Transformation Trajectory', x_lim, y_lim)

def plot_step_comparisons(axes, model, noise, step_counts, x_lim, y_lim):
    for i, n_steps in enumerate(step_counts):
        trajectory = sample_mean_flow(model, noise, n_steps=n_steps)
        x1_generated = trajectory[-1].numpy()
        
        axes[1, i].scatter(x1_generated[:, 0], x1_generated[:, 1], alpha=0.6, s=20)
        setup_subplot(axes[1, i], f'{n_steps} steps', x_lim, y_lim)

def visualize_transformation_with_steps(model, n_samples=1000):
    device = next(model.parameters()).device
    noise = sample_gaussian_2d(n_samples, device=device)
    target = sample_spiral_2d(n_samples, device=device)
    
    step_counts = [1, 2, 4, 8]
    x_lim = (-2.5, 2.5)
    y_lim = (-2.5, 2.5)
    
    _, axes = plt.subplots(2, 4, figsize=(16, 8))
    
    plot_source_data(axes, noise, target, x_lim, y_lim)
    plot_trajectory(axes[0, 2], model, noise, x_lim, y_lim)
    axes[0, 3].axis('off')
    
    plot_step_comparisons(axes, model, noise, step_counts, x_lim, y_lim)
    
    plt.tight_layout()
    plt.savefig('split_mean_flow_2d.png')
    plt.show()

def main():
    print("Training Mean Flow: 2D Gaussian → Spiral")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = SimpleNet()
    
    print("Training model...")
    losses = train_mean_flow(model, n_epochs=10000, batch_size=512, device=device)
    
    print("Visualizing transformation with different step counts...")
    visualize_transformation_with_steps(model)
    
    plt.figure(figsize=(8, 6))
    plt.plot(losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.yscale('log')
    plt.grid(True)
    plt.show()
    

    

if __name__ == "__main__":
    main()