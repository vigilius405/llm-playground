"""
Custom tokenizer for glycan IUPAC-condensed sequences.

Handles:
- Monosaccharides (e.g., 'Neu5Ac', 'Gal', 'GlcNAc')
- Linkages (e.g., '(a2-3)', '(b1-4)')
- Branching characters ('[', ']')
"""

import re
from typing import List, Dict, Tuple
from collections import Counter


class GlycanTokenizer:
    """Tokenizer for glycan IUPAC-condensed sequences."""
    
    # Special tokens
    PAD_TOKEN = "[PAD]"
    CLS_TOKEN = "[CLS]"
    MASK_TOKEN = "[MASK]"
    SEP_TOKEN = "[SEP]"
    UNK_TOKEN = "[UNK]"
    
    def __init__(self):
        self.token2id: Dict[str, int] = {}
        self.id2token: Dict[int, str] = {}
        self._initialized = False
        
    def _tokenize_glycan(self, glycan_string: str) -> List[str]:
        """
        Tokenize a glycan IUPAC-condensed string.
        
        Pattern matches:
        - Linkages: (a2-3), (b1-4), etc.
        - Monosaccharides: Neu5Ac, GlcNAc, Gal, Man, etc.
        - Branching: [ and ]
        
        Args:
            glycan_string: IUPAC-condensed glycan string
            
        Returns:
            List of tokens
        """
        # Pattern to match linkages (e.g., (a2-3), (b1-4))
        # Pattern to match monosaccharides (alphanumeric sequences)
        # Pattern to match branching characters
        pattern = r'\([ab]\d+-\d+\)|[A-Za-z][A-Za-z0-9]*|[\[\]]'
        
        tokens = re.findall(pattern, glycan_string)
        return tokens
    
    def build_vocab(self, glycan_dataframe, glycan_column='glycan'):
        """
        Build vocabulary from a dataframe of glycan sequences.
        
        Args:
            glycan_dataframe: DataFrame with glycan sequences
            glycan_column: Column name containing glycan strings
        """
        # Collect all tokens
        all_tokens = []
        for glycan in glycan_dataframe[glycan_column]:
            if isinstance(glycan, str):
                tokens = self._tokenize_glycan(glycan)
                all_tokens.extend(tokens)
        
        # Count token frequencies
        token_counts = Counter(all_tokens)
        
        # Build vocabulary starting with special tokens
        special_tokens = [
            self.PAD_TOKEN,
            self.CLS_TOKEN,
            self.MASK_TOKEN,
            self.SEP_TOKEN,
            self.UNK_TOKEN
        ]
        
        self.token2id = {token: idx for idx, token in enumerate(special_tokens)}
        
        # Add regular tokens sorted by frequency
        for token, _ in token_counts.most_common():
            if token not in self.token2id:
                self.token2id[token] = len(self.token2id)
        
        # Create reverse mapping
        self.id2token = {idx: token for token, idx in self.token2id.items()}
        self._initialized = True
        
        print(f"Built vocabulary with {len(self.token2id)} tokens")
        print(f"Most common tokens: {token_counts.most_common(10)}")
    
    def encode(self, glycan_string: str, add_cls: bool = True, 
               max_length: int = None) -> List[int]:
        """
        Encode a glycan string to token IDs.
        
        Args:
            glycan_string: IUPAC-condensed glycan string
            add_cls: Whether to add [CLS] token at the start
            max_length: Maximum sequence length (including [CLS])
            
        Returns:
            List of token IDs
        """
        if not self._initialized:
            raise ValueError("Vocabulary not built. Call build_vocab() first.")
        
        tokens = self._tokenize_glycan(glycan_string)
        
        # Add [CLS] token
        if add_cls:
            tokens = [self.CLS_TOKEN] + tokens
        
        # Truncate if needed
        if max_length is not None:
            tokens = tokens[:max_length]
        
        # Convert to IDs
        token_ids = [
            self.token2id.get(token, self.token2id[self.UNK_TOKEN])
            for token in tokens
        ]
        
        return token_ids
    
    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        Decode token IDs back to glycan string.
        
        Args:
            token_ids: List of token IDs
            skip_special_tokens: Whether to skip special tokens in output
            
        Returns:
            Glycan string
        """
        special_tokens = {
            self.PAD_TOKEN, self.CLS_TOKEN, self.MASK_TOKEN,
            self.SEP_TOKEN, self.UNK_TOKEN
        }
        
        tokens = []
        for token_id in token_ids:
            token = self.id2token.get(token_id, self.UNK_TOKEN)
            if skip_special_tokens and token in special_tokens:
                continue
            tokens.append(token)
        
        return ''.join(tokens)
    
    def pad_sequences(self, sequences: List[List[int]], 
                     max_length: int = None) -> Tuple[List[List[int]], List[int]]:
        """
        Pad sequences to the same length.
        
        Args:
            sequences: List of token ID sequences
            max_length: Maximum length to pad to (defaults to longest sequence)
            
        Returns:
            Tuple of (padded_sequences, attention_masks)
        """
        if max_length is None:
            max_length = max(len(seq) for seq in sequences)
        
        padded_sequences = []
        attention_masks = []
        
        pad_id = self.token2id[self.PAD_TOKEN]
        
        for sequence in sequences:
            # Truncate or pad
            if len(sequence) > max_length:
                padded_seq = sequence[:max_length]
                mask = [1] * max_length
            else:
                padded_seq = sequence + [pad_id] * (max_length - len(sequence))
                mask = [1] * len(sequence) + [0] * (max_length - len(sequence))
            
            padded_sequences.append(padded_seq)
            attention_masks.append(mask)
        
        return padded_sequences, attention_masks
    
    def __len__(self):
        return len(self.token2id)
    
    @property
    def vocab_size(self):
        return len(self.token2id)
    
    @property
    def pad_token_id(self):
        return self.token2id[self.PAD_TOKEN]
    
    @property
    def cls_token_id(self):
        return self.token2id[self.CLS_TOKEN]
    
    @property
    def mask_token_id(self):
        return self.token2id[self.MASK_TOKEN]
