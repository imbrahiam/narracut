"""Train the temporal editor on CUDA or CPU and export portable F32 weights."""

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from narracut.learning.model import DILATIONS


class Editor(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.audio = nn.Linear(width - 31, 16) if width > 31 else None
        self.input = nn.Linear(47 if self.audio is not None else width, 48)
        self.layers = nn.ModuleList(
            nn.Conv1d(48, 48, 3, padding=d, dilation=d) for d in DILATIONS
        )
        self.norms = nn.ModuleList(nn.LayerNorm(48) for _ in DILATIONS)
        self.out = nn.Linear(48, 1)
        self.dropout = nn.Dropout(0.22)

    def forward(self, x):
        if self.audio is not None:
            h = F.gelu(self.audio(self.dropout(x[..., 31:])))
            x = torch.cat([x[..., :31], self.dropout(h)], dim=-1)
        x = self.input(x)
        for layer, norm in zip(self.layers, self.norms):
            h = layer(norm(x).transpose(1, 2)).transpose(1, 2)
            x = x + self.dropout(F.gelu(h))
        return self.out(x)[..., 0]

    def save_weights(self, path):
        # Frozen inference expects (output, kernel, input) for temporal kernels.
        weights = {
            name: (v.transpose(1, 2) if v.ndim == 3 else v).contiguous().cpu()
            for name, v in self.state_dict().items()
        }
        save_file(weights, str(path))


def trainer(x, y, dev_x, seed):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = Editor(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
    x, y, dev_x = [
        torch.as_tensor(a, dtype=torch.float32, device=device) for a in (x, y, dev_x)
    ]

    def step(indices):
        idx = torch.as_tensor(indices, device=device)
        targets = y[idx]
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(
            net(x[idx]), targets.clamp_min(0), reduction="none"
        )
        (loss * (targets >= 0)).mean().backward()
        optimizer.step()

    @torch.no_grad()
    def validate():
        net.eval()
        # Match portable float32 inference even on GPUs with TF32 convolutions.
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            return net(dev_x[None])[0].cpu().numpy()

    return net, step, validate
