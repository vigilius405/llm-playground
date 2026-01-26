"""
SwiGLU (Swish-Gated Linear Unit) Feed-Forward Network.

Used in PaLM, Llama, and other modern transformers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    """
    SwiGLU Feed-Forward Network.
    
    Uses a gated linear unit with SiLU (Swish) activation.
    Hidden dimension is (2/3) * 4 * d_model as per PaLM/Llama.
    """
    
    def __init__(self, d_model: int, dropout: float = 0.1, 
                 hidden_multiplier: float = 8/3):
        """
        Args:
            d_model: Model dimension
            dropout: Dropout probability
            hidden_multiplier: Multiplier for hidden dimension (default 8/3 ≈ 2.67)
        """
        super().__init__()
        
        # Calculate hidden dimension
        # Standard FFN: 4 * d_model
        # SwiGLU with 2/3 rule: (2/3) * 4 * d_model = 8/3 * d_model
        hidden_dim = int(hidden_multiplier * d_model)
        
        # Make hidden_dim divisible by 8 for efficiency
        hidden_dim = ((hidden_dim + 7) // 8) * 8
        
        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)  # Gate
        self.w2 = nn.Linear(hidden_dim, d_model, bias=False)  # Down projection
        self.w3 = nn.Linear(d_model, hidden_dim, bias=False)  # Up projection
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        SwiGLU formula: (Swish(xW1) ⊙ xW3) W2
        where ⊙ is element-wise multiplication and Swish(x) = x * sigmoid(x)
        
        Args:
            x: Input tensor [batch_size, seq_len, d_model]
            
        Returns:
            Output tensor [batch_size, seq_len, d_model]
        """
        # Gate path with SiLU (Swish) activation
        gate = F.silu(self.w1(x))
        
        # Value path (no activation)
        value = self.w3(x)
        
        # Element-wise multiplication
        hidden = gate * value
        
        # Project back to d_model
        output = self.w2(hidden)
        
        return self.dropout(output)


class PositionWiseFeedForward(nn.Module):
    """
    Standard Position-wise Feed-Forward Network (for comparison).
    
    This is the traditional FFN: FFN(x) = max(0, xW1 + b1)W2 + b2
    """
    
    def __init__(self, d_model: int, d_ff: int = None, dropout: float = 0.1):
        """
        Args:
            d_model: Model dimension
            d_ff: Hidden dimension (default: 4 * d_model)
            dropout: Dropout probability
        """
        super().__init__()
        
        if d_ff is None:
            d_ff = 4 * d_model
        
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor [batch_size, seq_len, d_model]
            
        Returns:
            Output tensor [batch_size, seq_len, d_model]
        """
        return self.w2(self.dropout(F.relu(self.w1(x))))
