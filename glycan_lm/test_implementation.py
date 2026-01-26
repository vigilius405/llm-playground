"""
Quick test script to verify the implementation without running full training.

This script tests:
1. Tokenizer functionality
2. Dataset creation
3. Model instantiation
4. Forward pass

Run after installing dependencies:
    pip install -r requirements.txt
    python test_implementation.py
"""

import torch
from glycowork.motif.query import df_glycan

from tokenizer import GlycanTokenizer
from dataset import GlycanMLMDataset, collate_fn
from model import create_model
from config import GlycanLMConfig

def test_tokenizer():
    """Test tokenizer on sample glycans."""
    print("=" * 60)
    print("Testing Tokenizer")
    print("=" * 60)
    
    # Get sample glycans
    df = df_glycan.head(100)
    
    # Build tokenizer
    tokenizer = GlycanTokenizer()
    tokenizer.build_vocab(df)
    
    # Test encoding/decoding
    sample_glycan = df.iloc[0]['glycan']
    print(f"\nOriginal glycan: {sample_glycan}")
    
    encoded = tokenizer.encode(sample_glycan, add_cls=True)
    print(f"Encoded: {encoded[:10]}...")
    print(f"Length: {len(encoded)}")
    
    decoded = tokenizer.decode(encoded)
    print(f"Decoded: {decoded}")
    
    print(f"\nVocabulary size: {tokenizer.vocab_size}")
    print("✓ Tokenizer test passed\n")
    
    return tokenizer, df


def test_dataset(tokenizer, df):
    """Test MLM dataset."""
    print("=" * 60)
    print("Testing Dataset")
    print("=" * 60)
    
    dataset = GlycanMLMDataset(
        df,
        tokenizer,
        max_length=128,
        mlm_probability=0.15
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Get a sample
    sample = dataset[0]
    print(f"\nSample keys: {sample.keys()}")
    print(f"Input shape: {sample['input_ids'].shape}")
    print(f"Labels shape: {sample['labels'].shape}")
    print(f"Attention mask shape: {sample['attention_mask'].shape}")
    
    # Check masking
    num_masked = (sample['labels'] != -100).sum().item()
    print(f"Number of masked tokens: {num_masked}")
    
    print("✓ Dataset test passed\n")
    
    return dataset


def test_model(tokenizer):
    """Test model instantiation and forward pass."""
    print("=" * 60)
    print("Testing Model")
    print("=" * 60)
    
    config = GlycanLMConfig(
        d_model=256,
        num_layers=6,
        num_heads=8,
        max_seq_len=128
    )
    
    model = create_model(tokenizer.vocab_size, config)
    print(f"\nModel parameters: {model.get_num_params():,}")
    
    # Test forward pass
    batch_size = 4
    seq_len = 64
    
    dummy_input = torch.randint(0, tokenizer.vocab_size, (batch_size, seq_len))
    dummy_mask = torch.ones(batch_size, seq_len)
    
    print(f"\nTesting forward pass...")
    print(f"Input shape: {dummy_input.shape}")
    
    with torch.no_grad():
        # MLM forward pass
        logits = model(dummy_input, dummy_mask)
        print(f"Output logits shape: {logits.shape}")
        
        # Embedding extraction
        embeddings = model(dummy_input, dummy_mask, return_embeddings=True)
        print(f"[CLS] embeddings shape: {embeddings.shape}")
    
    print("✓ Model test passed\n")
    
    return model


def test_components():
    """Test individual architecture components."""
    print("=" * 60)
    print("Testing Architecture Components")
    print("=" * 60)
    
    from rope import RotaryPositionalEmbedding
    from swiglu import SwiGLU
    from attention import MultiHeadAttention
    
    d_model = 256
    num_heads = 8
    batch_size = 2
    seq_len = 32
    
    # Test RoPE
    print("\nTesting RoPE...")
    rope = RotaryPositionalEmbedding(dim=d_model // num_heads, max_seq_len=128)
    q = torch.randn(batch_size, num_heads, seq_len, d_model // num_heads)
    k = torch.randn(batch_size, num_heads, seq_len, d_model // num_heads)
    q_rot, k_rot = rope(q, k)
    print(f"RoPE input shape: {q.shape}")
    print(f"RoPE output shape: {q_rot.shape}")
    assert q_rot.shape == q.shape, "RoPE shape mismatch"
    
    # Test SwiGLU
    print("\nTesting SwiGLU...")
    swiglu = SwiGLU(d_model=d_model)
    x = torch.randn(batch_size, seq_len, d_model)
    out = swiglu(x)
    print(f"SwiGLU input shape: {x.shape}")
    print(f"SwiGLU output shape: {out.shape}")
    assert out.shape == x.shape, "SwiGLU shape mismatch"
    
    # Test Attention
    print("\nTesting Multi-Head Attention...")
    attn = MultiHeadAttention(d_model=d_model, num_heads=num_heads)
    x = torch.randn(batch_size, seq_len, d_model)
    mask = torch.ones(batch_size, seq_len)
    out = attn(x, mask)
    print(f"Attention input shape: {x.shape}")
    print(f"Attention output shape: {out.shape}")
    assert out.shape == x.shape, "Attention shape mismatch"
    
    print("✓ Component tests passed\n")


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("GLYCAN LLM IMPLEMENTATION TEST")
    print("=" * 60 + "\n")
    
    try:
        # Test components
        test_components()
        
        # Test tokenizer
        tokenizer, df = test_tokenizer()
        
        # Test dataset
        dataset = test_dataset(tokenizer, df)
        
        # Test model
        model = test_model(tokenizer)
        
        print("=" * 60)
        print("ALL TESTS PASSED! ✓")
        print("=" * 60)
        print("\nYou can now train the model with:")
        print("  python train.py --epochs 2 --batch_size 8 --max_samples 1000")
        print("\nOr for full training:")
        print("  python train.py")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())
