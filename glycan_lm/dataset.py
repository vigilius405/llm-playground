"""
PyTorch Dataset for glycan MLM (Masked Language Modeling).
"""

import torch
from torch.utils.data import Dataset
import numpy as np
from typing import Dict, List


class GlycanMLMDataset(Dataset):
    """
    Dataset for Masked Language Modeling on glycan sequences.
    
    Implements 15% random masking strategy.
    """
    
    def __init__(self, glycan_dataframe, tokenizer, 
                 glycan_column='glycan',
                 max_length=128,
                 mlm_probability=0.15):
        """
        Args:
            glycan_dataframe: DataFrame containing glycan sequences
            tokenizer: GlycanTokenizer instance
            glycan_column: Column name with glycan strings
            max_length: Maximum sequence length
            mlm_probability: Probability of masking each token (default 15%)
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mlm_probability = mlm_probability
        
        # Encode all glycan sequences
        self.sequences = []
        self.metadata = []
        
        for idx, row in glycan_dataframe.iterrows():
            glycan = row[glycan_column]
            if isinstance(glycan, str) and len(glycan) > 0:
                token_ids = tokenizer.encode(
                    glycan, 
                    add_cls=True, 
                    max_length=max_length
                )
                self.sequences.append(token_ids)
                self.metadata.append(row.to_dict())
    
    def _mask_tokens(self, token_ids: List[int]) -> tuple:
        """
        Apply MLM masking to tokens.
        
        Strategy (15% of tokens):
        - 80% of the time: replace with [MASK]
        - 10% of the time: replace with random token
        - 10% of the time: keep original
        
        Args:
            token_ids: Original token IDs
            
        Returns:
            Tuple of (masked_ids, labels) where labels has -100 for unmasked positions
        """
        labels = torch.tensor(token_ids, dtype=torch.long)
        masked_ids = torch.tensor(token_ids, dtype=torch.long)
        
        # Create masking probability matrix
        probability_matrix = torch.full(labels.shape, self.mlm_probability)
        
        # Don't mask special tokens ([CLS], [PAD])
        special_tokens_mask = torch.zeros_like(labels, dtype=torch.bool)
        special_tokens_mask[labels == self.tokenizer.cls_token_id] = True
        special_tokens_mask[labels == self.tokenizer.pad_token_id] = True
        
        probability_matrix.masked_fill_(special_tokens_mask, value=0.0)
        
        # Determine which tokens to mask
        masked_indices = torch.bernoulli(probability_matrix).bool()
        
        # Set labels to -100 for tokens we don't predict
        labels[~masked_indices] = -100
        
        # 80% of the time, replace with [MASK]
        indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
        masked_ids[indices_replaced] = self.tokenizer.mask_token_id
        
        # 10% of the time, replace with random token
        indices_random = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked_indices & ~indices_replaced
        random_tokens = torch.randint(
            len(self.tokenizer), 
            labels.shape, 
            dtype=torch.long
        )
        masked_ids[indices_random] = random_tokens[indices_random]
        
        # Rest of the time (10%) keep original
        
        return masked_ids, labels
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        """
        Get a single item.
        
        Returns:
            Dictionary with:
            - input_ids: Masked token IDs
            - labels: Original token IDs (with -100 for unmasked positions)
            - attention_mask: Mask for padding
        """
        token_ids = self.sequences[idx]
        
        # Pad sequence
        padded_ids = token_ids + [self.tokenizer.pad_token_id] * (self.max_length - len(token_ids))
        padded_ids = padded_ids[:self.max_length]
        
        # Create attention mask
        attention_mask = [1] * len(token_ids) + [0] * (self.max_length - len(token_ids))
        attention_mask = attention_mask[:self.max_length]
        
        # Apply MLM masking
        input_ids, labels = self._mask_tokens(padded_ids)
        
        return {
            'input_ids': input_ids,
            'labels': labels,
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long)
        }


def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Collate function for DataLoader.
    
    Args:
        batch: List of samples from __getitem__
        
    Returns:
        Batched tensors
    """
    return {
        'input_ids': torch.stack([item['input_ids'] for item in batch]),
        'labels': torch.stack([item['labels'] for item in batch]),
        'attention_mask': torch.stack([item['attention_mask'] for item in batch])
    }
