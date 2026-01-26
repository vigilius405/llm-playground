"""
Glycan Transformer model for MLM pretraining.
"""

import torch
import torch.nn as nn
from typing import Optional

from attention import MultiHeadAttention
from swiglu import SwiGLU
from config import GlycanLMConfig


class TransformerEncoderLayer(nn.Module):
    """
    Single transformer encoder layer with:
    - Multi-Head Attention with RoPE
    - SwiGLU FFN
    - Layer normalization
    - Residual connections
    """
    
    def __init__(self, config: GlycanLMConfig):
        super().__init__()
        
        # Multi-head attention
        self.attention = MultiHeadAttention(
            d_model=config.d_model,
            num_heads=config.num_heads,
            dropout=config.dropout,
            max_seq_len=config.max_seq_len
        )
        
        # Feed-forward network
        if config.use_swiglu:
            self.ffn = SwiGLU(
                d_model=config.d_model,
                dropout=config.dropout,
                hidden_multiplier=config.ffn_hidden_multiplier
            )
        else:
            # Standard FFN (for comparison)
            from swiglu import PositionWiseFeedForward
            self.ffn = PositionWiseFeedForward(
                d_model=config.d_model,
                dropout=config.dropout
            )
        
        # Layer normalization (pre-norm architecture)
        self.norm1 = nn.LayerNorm(config.d_model)
        self.norm2 = nn.LayerNorm(config.d_model)
        
        self.dropout = nn.Dropout(config.dropout)
    
    def forward(self, x: torch.Tensor, 
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass with pre-normalization.
        
        Args:
            x: Input [batch_size, seq_len, d_model]
            attention_mask: Mask [batch_size, seq_len]
            
        Returns:
            Output [batch_size, seq_len, d_model]
        """
        # Pre-norm attention
        attn_out = self.attention(self.norm1(x), attention_mask)
        x = x + self.dropout(attn_out)
        
        # Pre-norm FFN
        ffn_out = self.ffn(self.norm2(x))
        x = x + self.dropout(ffn_out)
        
        return x


class GlycanTransformer(nn.Module):
    """
    Transformer encoder for glycan sequences.
    
    Architecture:
    - Token + positional embeddings (RoPE handles position in attention)
    - N transformer encoder layers
    - MLM prediction head
    """
    
    def __init__(self, vocab_size: int, config: GlycanLMConfig):
        super().__init__()
        
        self.config = config
        self.vocab_size = vocab_size
        
        # Token embeddings
        self.token_embedding = nn.Embedding(vocab_size, config.d_model)
        
        # Transformer encoder layers
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(config)
            for _ in range(config.num_layers)
        ])
        
        # Final layer norm
        self.norm = nn.LayerNorm(config.d_model)
        
        # MLM prediction head
        self.mlm_head = nn.Linear(config.d_model, vocab_size)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with normal distribution."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                return_embeddings: bool = False) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            input_ids: Token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            return_embeddings: If True, return [CLS] embeddings instead of logits
            
        Returns:
            If return_embeddings: [CLS] embeddings [batch_size, d_model]
            Otherwise: MLM logits [batch_size, seq_len, vocab_size]
        """
        # Token embeddings
        x = self.token_embedding(input_ids)  # [batch, seq_len, d_model]
        
        # Pass through transformer layers
        for layer in self.layers:
            x = layer(x, attention_mask)
        
        # Final layer norm
        x = self.norm(x)
        
        # Return [CLS] embeddings for downstream tasks
        if return_embeddings:
            return x[:, 0, :]  # [batch, d_model]
        
        # MLM prediction
        logits = self.mlm_head(x)  # [batch, seq_len, vocab_size]
        
        return logits
    
    def get_num_params(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters())


def create_model(vocab_size: int, config: GlycanLMConfig = None) -> GlycanTransformer:
    """
    Create a GlycanTransformer model.
    
    Args:
        vocab_size: Size of the vocabulary
        config: Model configuration (uses default if None)
        
    Returns:
        GlycanTransformer model
    """
    if config is None:
        config = GlycanLMConfig()
    
    model = GlycanTransformer(vocab_size, config)
    
    print(f"Created GlycanTransformer with {model.get_num_params():,} parameters")
    print(f"Configuration: {config.num_layers} layers, {config.num_heads} heads, "
          f"d_model={config.d_model}")
    
    return model
