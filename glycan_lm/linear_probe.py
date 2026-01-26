"""
Linear probe evaluation for species classification.

Freezes the encoder and trains a 2-layer MLP to classify glycans
by species_group using [CLS] embeddings.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import Adam
import argparse
from tqdm import tqdm
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import LabelEncoder

from glycowork.motif.query import df_glycan

from tokenizer import GlycanTokenizer
from model import create_model
from config import GlycanLMConfig


class LinearProbe(nn.Module):
    """2-layer MLP for classification."""
    
    def __init__(self, input_dim, hidden_dim, num_classes, dropout=0.1):
        super().__init__()
        
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
    
    def forward(self, x):
        return self.mlp(x)


def extract_embeddings(model, dataloader, device):
    """Extract [CLS] embeddings from the model."""
    model.eval()
    embeddings = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting embeddings"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            # Get [CLS] embeddings
            cls_embeddings = model(
                input_ids, 
                attention_mask,
                return_embeddings=True
            )
            
            embeddings.append(cls_embeddings.cpu())
    
    return torch.cat(embeddings, dim=0)


def main(args):
    """Main evaluation function."""
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint['config']
    
    # Load tokenizer
    tokenizer_path = args.checkpoint.replace('.pt', '_tokenizer.pt')
    print(f"Loading tokenizer from {tokenizer_path}")
    tokenizer_data = torch.load(tokenizer_path, map_location=device)
    
    tokenizer = GlycanTokenizer()
    tokenizer.token2id = tokenizer_data['token2id']
    tokenizer.id2token = tokenizer_data['id2token']
    tokenizer._initialized = True
    
    # Load model
    print("Loading model...")
    model = create_model(checkpoint['vocab_size'], config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Freeze encoder
    for param in model.parameters():
        param.requires_grad = False
    
    print("Encoder frozen")
    
    # Load glycan data with species labels
    print("\nLoading glycan data...")
    df = df_glycan
    
    # Filter to samples with species_group
    if 'species_group' not in df.columns:
        print("Warning: 'species_group' column not found in df_glycan")
        print("Available columns:", df.columns.tolist())
        print("Using 'species' column instead if available...")
        
        if 'species' in df.columns:
            label_column = 'species'
        else:
            raise ValueError("No species information found in dataset")
    else:
        label_column = 'species_group'
    
    # Remove samples without labels
    df = df[df[label_column].notna()].copy()
    
    print(f"Using {len(df)} samples with {label_column} labels")
    print(f"Classes: {df[label_column].value_counts().to_dict()}")
    
    # Encode glycans
    print("\nEncoding glycans...")
    encoded_sequences = []
    labels = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Encoding"):
        glycan = row['glycan']
        if isinstance(glycan, str) and len(glycan) > 0:
            token_ids = tokenizer.encode(
                glycan,
                add_cls=True,
                max_length=config.max_seq_len
            )
            # Pad
            padded = token_ids + [tokenizer.pad_token_id] * (config.max_seq_len - len(token_ids))
            padded = padded[:config.max_seq_len]
            
            encoded_sequences.append(padded)
            labels.append(row[label_column])
    
    # Convert to tensors
    input_ids = torch.tensor(encoded_sequences, dtype=torch.long)
    attention_mask = (input_ids != tokenizer.pad_token_id).long()
    
    # Encode labels
    label_encoder = LabelEncoder()
    labels_encoded = label_encoder.fit_transform(labels)
    num_classes = len(label_encoder.classes_)
    
    print(f"\nNumber of classes: {num_classes}")
    print(f"Class mapping: {dict(enumerate(label_encoder.classes_))}")
    
    # Create simple dataset for embedding extraction
    from torch.utils.data import TensorDataset
    full_dataset = TensorDataset(input_ids, attention_mask)
    full_loader = DataLoader(
        full_dataset, 
        batch_size=64, 
        shuffle=False,
        collate_fn=lambda batch: {
            'input_ids': torch.stack([b[0] for b in batch]),
            'attention_mask': torch.stack([b[1] for b in batch])
        }
    )
    
    # Extract embeddings
    print("\nExtracting [CLS] embeddings...")
    embeddings = extract_embeddings(model, full_loader, device)
    
    # Split into train/val
    X_train, X_val, y_train, y_val = train_test_split(
        embeddings.numpy(),
        labels_encoded,
        test_size=0.2,
        random_state=42,
        stratify=labels_encoded
    )
    
    print(f"\nTrain size: {len(X_train)}, Val size: {len(X_val)}")
    
    # Create dataloaders
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Create probe
    print("\nTraining linear probe...")
    probe = LinearProbe(
        input_dim=config.d_model,
        hidden_dim=config.probe_hidden_dim,
        num_classes=num_classes,
        dropout=config.probe_dropout
    ).to(device)
    
    optimizer = Adam(probe.parameters(), lr=config.probe_lr)
    criterion = nn.CrossEntropyLoss()
    
    # Training loop
    best_val_acc = 0
    
    for epoch in range(config.probe_epochs):
        # Train
        probe.train()
        train_loss = 0
        
        for embeddings_batch, labels_batch in train_loader:
            embeddings_batch = embeddings_batch.to(device)
            labels_batch = labels_batch.to(device)
            
            logits = probe(embeddings_batch)
            loss = criterion(logits, labels_batch)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        # Evaluate
        probe.eval()
        val_preds = []
        val_true = []
        
        with torch.no_grad():
            for embeddings_batch, labels_batch in val_loader:
                embeddings_batch = embeddings_batch.to(device)
                
                logits = probe(embeddings_batch)
                preds = torch.argmax(logits, dim=-1).cpu().numpy()
                
                val_preds.extend(preds)
                val_true.extend(labels_batch.numpy())
        
        val_acc = accuracy_score(val_true, val_preds)
        val_f1 = f1_score(val_true, val_preds, average='macro')
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch + 1}/{config.probe_epochs} - "
                  f"Train Loss: {train_loss / len(train_loader):.4f}, "
                  f"Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
    
    # Final evaluation
    print(f"\n=== Final Results ===")
    print(f"Best Validation Accuracy: {best_val_acc:.4f}")
    print(f"Validation F1 Score: {val_f1:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(
        val_true, 
        val_preds,
        target_names=label_encoder.classes_
    ))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Linear probe evaluation')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    
    args = parser.parse_args()
    
    main(args)
