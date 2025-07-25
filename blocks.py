import torch
import torch.nn as nn
import torch.nn.functional as F

class AreaAttention(nn.Module):
    def __init__(self, dim, num_areas=4):
        super().__init__()
        self.num_areas = num_areas
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.scale = dim ** -0.5

    def forward(self, x):
        B, C, H, W = x.shape
        x_flat = x.flatten(2).transpose(1, 2)
        N = x_flat.size(1)
        assert N % self.num_areas == 0
        x_split = x_flat.view(B, self.num_areas, N // self.num_areas, C)
        qkv = self.to_qkv(x_split)
        q, k, v = qkv.chunk(3, dim=-1)
        attn = torch.einsum("b a i d, b a j d -> b a i j", q, k) * self.scale
        attn = attn.softmax(dim=-1)
        out = torch.einsum("b a i j, b a j d -> b a i d", attn, v)
        out = out.reshape(B, N, C)
        out = self.proj(out)
        return out.transpose(1, 2).reshape(B, C, H, W)

class A2R2(nn.Module):
    def __init__(self, dim, num_areas=4, mlp_ratio=1.0):
        super().__init__()
        self.area_attn = AreaAttention(dim, num_areas=num_areas)
        hidden_dim = int(dim * mlp_ratio)
        self.conv = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, dim, kernel_size=1)
        )
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        attn_out = self.area_attn(x)
        mlp_out = self.conv(attn_out)
        return x + self.gamma * mlp_out


        
