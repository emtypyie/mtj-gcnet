"""The G&CNET: 6 -> 128 -> 128 -> 128 -> 3 MLP, softplus hidden, unit-vector output.

Same architecture as Origer & Izzo (2404.16908): 3 hidden layers x 128 softplus,
linear output. We normalise the output to a unit thrust direction and train with
the cosine-similarity loss used there (and by Rudge et al. 2509.02369).

Input standardisation (mean/std of the training states) is stored as buffers so
the network is self-contained. Parameter count: 6*128+128 + 2*(128*128+128) + 128*3+3
= 34,307 (matches 2405.18084).
"""
import torch
import torch.nn as nn


class GCNet(nn.Module):
    def __init__(self, n_in=6, n_hidden=128, n_layers=3, n_out=3):
        super().__init__()
        layers, d = [], n_in
        for _ in range(n_layers):
            layers += [nn.Linear(d, n_hidden), nn.Softplus()]
            d = n_hidden
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)
        self.register_buffer("x_mean", torch.zeros(n_in))
        self.register_buffer("x_std", torch.ones(n_in))

    def set_normalisation(self, mean, std):
        self.x_mean.copy_(torch.as_tensor(mean, dtype=self.x_mean.dtype))
        self.x_std.copy_(torch.as_tensor(std, dtype=self.x_std.dtype))

    def raw(self, x):
        return self.net((x - self.x_mean) / self.x_std)

    def forward(self, x):
        out = self.raw(x)
        return out / out.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def linear_layers(self):
        return [m for m in self.net if isinstance(m, nn.Linear)]


def cosine_loss(pred_unit, target_unit):
    """Rudge's open-loop metric: mean(1 - cos(pred, target))."""
    return (1.0 - (pred_unit * target_unit).sum(-1)).mean()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
