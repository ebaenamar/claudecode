import torch
import torch.nn as nn
from simple_bitlinear import BitLinear

class BitNetIntentClassifier(nn.Module):
    """BitNet classifier for GPSR intent classification"""

    def __init__(self, vocab_size=300, hidden_dim=64, num_layers=6,
                 num_heads=4, num_classes=11, max_seq_len=32, dropout=0.1):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len

        # Embedding
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.pos_encoding = nn.Parameter(torch.randn(1, max_seq_len, hidden_dim) * 0.02)

        # BitNet transformer layers
        self.layers = nn.ModuleList([
            BitNetTransformerLayer(hidden_dim, num_heads, hidden_dim * 2, dropout)
            for _ in range(num_layers)
        ])

        # Classification head
        self.ln_final = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids, attention_mask=None):
        batch_size, seq_len = input_ids.shape

        # Embed + positional encoding
        x = self.embedding(input_ids)
        x = x + self.pos_encoding[:, :seq_len, :]
        x = self.dropout(x)

        # Transform through BitNet layers
        for layer in self.layers:
            x = layer(x, attention_mask)

        # Pool (mean over non-padding tokens)
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            x = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:
            x = x.mean(dim=1)

        # Classify
        x = self.ln_final(x)
        x = self.dropout(x)
        logits = self.classifier(x)

        return logits


class BitNetTransformerLayer(nn.Module):
    """Single BitNet transformer layer"""

    def __init__(self, hidden_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()

        # Multi-head attention
        self.attention = BitNetAttention(hidden_dim, num_heads)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(dropout)

        # Feed-forward
        self.ff1 = BitLinear(hidden_dim, ff_dim)
        self.ff2 = BitLinear(ff_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x, attention_mask=None):
        # Attention block
        attn_out = self.attention(x, attention_mask)
        x = x + self.dropout1(attn_out)
        x = self.ln1(x)

        # Feed-forward block
        ff_out = self.ff1(x)
        ff_out = self.activation(ff_out)
        ff_out = self.ff2(ff_out)
        x = x + self.dropout2(ff_out)
        x = self.ln2(x)

        return x


class BitNetAttention(nn.Module):
    """Multi-head attention using BitLinear"""

    def __init__(self, hidden_dim, num_heads):
        super().__init__()
        assert hidden_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Use BitLinear for projections
        self.qkv = BitLinear(hidden_dim, hidden_dim * 3)
        self.out_proj = BitLinear(hidden_dim, hidden_dim)

    def forward(self, x, attention_mask=None):
        batch_size, seq_len, hidden_dim = x.shape

        # Project to Q, K, V
        qkv = self.qkv(x)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Apply mask if provided
        if attention_mask is not None:
            scores = scores.masked_fill(
                attention_mask.unsqueeze(1).unsqueeze(2) == 0,
                float('-inf')
            )

        attn_weights = torch.softmax(scores, dim=-1)

        # Apply attention to values
        attn_out = torch.matmul(attn_weights, v)
        attn_out = attn_out.transpose(1, 2).reshape(batch_size, seq_len, hidden_dim)

        # Output projection
        out = self.out_proj(attn_out)

        return out


def count_parameters(model):
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test model
    model = BitNetIntentClassifier()
    print(f"Parameters: {count_parameters(model):,}")

    # Test forward pass
    x = torch.randint(0, 300, (4, 16))
    logits = model(x)
    print(f"Input: {x.shape}, Output: {logits.shape}")
