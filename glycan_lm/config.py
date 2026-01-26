"""
Configuration for Glycan LLM.
"""

from dataclasses import dataclass


@dataclass
class GlycanLMConfig:
    """Configuration for Glycan Language Model."""
    
    # Model architecture
    d_model: int = 256
    num_layers: int = 6
    num_heads: int = 8
    dropout: float = 0.1
    max_seq_len: int = 128
    
    # FFN configuration
    use_swiglu: bool = True
    ffn_hidden_multiplier: float = 8/3  # 2/3 rule for SwiGLU
    
    # Training
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    num_epochs: int = 10
    warmup_steps: int = 500
    
    # MLM
    mlm_probability: float = 0.15
    
    # Data
    glycan_column: str = 'glycan'
    
    # Linear probe
    probe_hidden_dim: int = 128
    probe_dropout: float = 0.1
    probe_epochs: int = 20
    probe_lr: float = 1e-3
    
    def __post_init__(self):
        """Validate configuration."""
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by "
                f"num_heads ({self.num_heads})"
            )
