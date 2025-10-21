"""Simplified BitLinear implementation without external dependencies"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BitLinear(nn.Linear):
    """
    BitLinear layer implementing 1.58-bit quantization
    Weights are quantized to {-1, 0, +1} (ternary)
    """

    def __init__(self, in_features, out_features, bias=True):
        super().__init__(in_features, out_features, bias=bias)

    def quantize_weights(self, W):
        """
        Quantize weights to {-1, 0, +1}
        Following BitNet 1.58b paper approach
        """
        # Get the scale (mean absolute value)
        gamma = torch.mean(torch.abs(W))

        # Quantize
        W_quant = torch.sign(W) * torch.clamp(
            torch.abs(W) / (gamma + 1e-5),
            0, 1
        )

        # Round to {-1, 0, 1}
        W_quant = torch.round(W_quant)

        return W_quant * gamma

    def forward(self, x):
        """
        Forward pass with weight quantization
        """
        # Quantize weights on the fly
        W_quant = self.quantize_weights(self.weight)

        # Standard linear operation with quantized weights
        return F.linear(x, W_quant, self.bias)


class SimpleRMSNorm(nn.Module):
    """Root Mean Square Layer Normalization"""

    def __init__(self, dim, eps=1e-8):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # Calculate RMS
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        # Normalize and scale
        x_norm = x / rms
        return self.weight * x_norm


if __name__ == "__main__":
    # Test BitLinear
    layer = BitLinear(64, 128)
    x = torch.randn(4, 32, 64)
    y = layer(x)
    print(f"Input: {x.shape}, Output: {y.shape}")

    # Test RMSNorm
    norm = SimpleRMSNorm(64)
    x = torch.randn(4, 32, 64)
    y = norm(x)
    print(f"Normalized: {y.shape}")
