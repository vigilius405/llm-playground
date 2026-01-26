"""
Rotary Positional Embeddings (RoPE) implementation.

RoPE applies rotation to query and key embeddings for relative position encoding.
"""

import torch
import torch.nn as nn


class RotaryPositionalEmbedding(nn.Module):
    """
    Rotary Positional Embeddings (RoPE).
    
    Applies rotary position encoding to query and key tensors.
    """
    
    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        """
        Args:
            dim: Dimension of the embeddings (should be even)
            max_seq_len: Maximum sequence length
            base: Base for frequency computation
        """
        super().__init__()
        
        if dim % 2 != 0:
            raise ValueError(f"Dimension must be even, got {dim}")
        
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        
        # Precompute frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        
        # Precompute position encodings for max sequence length
        self._compute_cos_sin_cache(max_seq_len)
    
    def _compute_cos_sin_cache(self, seq_len: int):
        """Precompute cos and sin values for all positions."""
        t = torch.arange(seq_len, dtype=self.inv_freq.dtype, device=self.inv_freq.device)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)  # [seq_len, dim/2]
        
        # Repeat frequencies for both elements of each pair
        emb = torch.cat([freqs, freqs], dim=-1)  # [seq_len, dim]
        
        self.register_buffer('cos_cached', emb.cos())
        self.register_buffer('sin_cached', emb.sin())
    
    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """
        Rotate half the hidden dims of the input.
        
        Args:
            x: [..., dim]
            
        Returns:
            Rotated tensor
        """
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        return torch.cat([-x2, x1], dim=-1)
    
    def apply_rotary_pos_emb(self, q: torch.Tensor, k: torch.Tensor,
                            seq_len: int = None) -> tuple:
        """
        Apply rotary position embeddings to queries and keys.
        
        Args:
            q: Query tensor [batch_size, num_heads, seq_len, head_dim]
            k: Key tensor [batch_size, num_heads, seq_len, head_dim]
            seq_len: Sequence length (if None, inferred from q)
            
        Returns:
            Tuple of (rotated_q, rotated_k)
        """
        if seq_len is None:
            seq_len = q.shape[2]
        
        # Expand cache if needed
        if seq_len > self.max_seq_len:
            self._compute_cos_sin_cache(seq_len)
        
        # Get cos and sin for current sequence length
        cos = self.cos_cached[:seq_len, ...]  # [seq_len, dim]
        sin = self.sin_cached[:seq_len, ...]  # [seq_len, dim]
        
        # Reshape for broadcasting with [batch, heads, seq_len, head_dim]
        cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, dim]
        sin = sin.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, dim]
        
        # Apply rotation
        q_embed = (q * cos) + (self._rotate_half(q) * sin)
        k_embed = (k * cos) + (self._rotate_half(k) * sin)
        
        return q_embed, k_embed
    
    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple:
        """
        Forward pass - apply RoPE to queries and keys.
        
        Args:
            q: Queries [batch, heads, seq_len, head_dim]
            k: Keys [batch, heads, seq_len, head_dim]
            
        Returns:
            Tuple of (q_rotated, k_rotated)
        """
        return self.apply_rotary_pos_emb(q, k)
