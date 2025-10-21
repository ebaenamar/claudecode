import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import json
from pathlib import Path
import argparse
from tqdm import tqdm
import numpy as np
from bitnet_classifier import BitNetIntentClassifier, count_parameters
import re

# GPSR intent classes
INTENTS = [
    "bring", "deliver", "go", "find", "follow", "guide",
    "meet", "say", "answer", "greet", "take"
]

class GPSRDataset(Dataset):
    """GPSR dataset for intent classification"""

    def __init__(self, data_path, vocab_size=300, max_seq_len=32):
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len

        # Load data - format is alternating lines: command, then lambda expression
        with open(data_path, 'r') as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]

        self.examples = []
        for i in range(0, len(lines), 2):
            if i + 1 >= len(lines):
                break

            command = lines[i]
            lambda_expr = lines[i + 1]

            # Extract intent from lambda expression
            # Pattern: ( intent ...
            intent = self.extract_intent(lambda_expr)
            if intent and intent in INTENTS:
                self.examples.append({
                    'text': command,
                    'intent': intent
                })

        print(f"Loaded {len(self.examples)} examples from {data_path}")

        # Build vocabulary
        self.vocab = {"<PAD>": 0, "<UNK>": 1}
        self.intent2id = {intent: i for i, intent in enumerate(INTENTS)}

    def extract_intent(self, lambda_expr):
        """Extract intent from lambda expression"""
        # Common patterns:
        # ( follow ...
        # ( go ...
        # ( bring ...
        # ( find ...
        match = re.search(r'\(\s*(\w+)', lambda_expr)
        if match:
            intent = match.group(1).lower()
            # Map variations
            if intent == "deliver":
                return "deliver"
            elif intent in ["go", "goto"]:
                return "go"
            elif intent == "bring":
                return "bring"
            elif intent == "find":
                return "find"
            elif intent == "follow":
                return "follow"
            elif intent == "guide":
                return "guide"
            elif intent == "meet":
                return "meet"
            elif intent == "say":
                return "say"
            elif intent == "answer":
                return "answer"
            elif intent == "greet":
                return "greet"
            elif intent == "take":
                return "take"
        return None

    def build_vocab(self, train_texts):
        """Build vocabulary from training texts"""
        from collections import Counter

        # Count words
        word_counts = Counter()
        for text in train_texts:
            words = text.lower().split()
            word_counts.update(words)

        # Take top vocab_size - 2 words (reserve for PAD and UNK)
        most_common = word_counts.most_common(self.vocab_size - 2)
        for idx, (word, _) in enumerate(most_common, start=2):
            self.vocab[word] = idx

        print(f"Built vocabulary: {len(self.vocab)} words")

    def tokenize(self, text):
        """Convert text to token IDs"""
        words = text.lower().split()
        tokens = [self.vocab.get(word, self.vocab["<UNK>"]) for word in words]

        # Truncate or pad
        if len(tokens) > self.max_seq_len:
            tokens = tokens[:self.max_seq_len]
        else:
            tokens = tokens + [self.vocab["<PAD>"]] * (self.max_seq_len - len(tokens))

        return tokens

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        example = self.examples[idx]

        # Tokenize text
        tokens = self.tokenize(example['text'])

        # Create attention mask
        attention_mask = [1 if t != self.vocab["<PAD>"] else 0 for t in tokens]

        # Get label
        label = self.intent2id[example['intent']]

        return {
            'input_ids': torch.tensor(tokens, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'label': torch.tensor(label, dtype=torch.long)
        }


def evaluate(model, dataloader, device):
    """Evaluate model on dataset"""
    model.eval()
    total_correct = 0
    total_examples = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            logits = model(input_ids, attention_mask)
            preds = torch.argmax(logits, dim=-1)

            total_correct += (preds == labels).sum().item()
            total_examples += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = total_correct / total_examples

    # Per-intent accuracy
    per_intent_acc = {}
    for intent_id, intent_name in enumerate(INTENTS):
        intent_mask = np.array(all_labels) == intent_id
        if intent_mask.sum() > 0:
            intent_correct = np.sum((np.array(all_preds)[intent_mask] == np.array(all_labels)[intent_mask]))
            per_intent_acc[intent_name] = intent_correct / intent_mask.sum()

    return accuracy, per_intent_acc


def train(args):
    """Train BitNet on GPSR dataset"""

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")

    # Load datasets
    print("\nLoading datasets...")
    train_dataset = GPSRDataset(
        args.data_dir / 'para' / 'train.txt',
        vocab_size=args.vocab_size,
        max_seq_len=args.max_seq_len
    )

    # Build vocabulary from training data
    train_texts = [ex['text'] for ex in train_dataset.examples]
    train_dataset.build_vocab(train_texts)

    val_dataset = GPSRDataset(
        args.data_dir / 'para' / 'val.txt',
        vocab_size=args.vocab_size,
        max_seq_len=args.max_seq_len
    )
    val_dataset.vocab = train_dataset.vocab
    val_dataset.intent2id = train_dataset.intent2id

    test_dataset = GPSRDataset(
        args.data_dir / 'para' / 'test.txt',
        vocab_size=args.vocab_size,
        max_seq_len=args.max_seq_len
    )
    test_dataset.vocab = train_dataset.vocab
    test_dataset.intent2id = train_dataset.intent2id

    print(f"\nDataset sizes: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}")

    # Dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    # Model
    print(f"\nInitializing BitNet model...")
    model = BitNetIntentClassifier(
        vocab_size=args.vocab_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        num_classes=len(INTENTS),
        max_seq_len=args.max_seq_len,
        dropout=args.dropout
    )
    model = model.to(device)

    num_params = count_parameters(model)
    print(f"Model parameters: {num_params:,}")

    # Optimizer and scheduler
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.1
    )

    criterion = nn.CrossEntropyLoss()

    # Training loop
    print(f"\nTraining for {args.epochs} epochs...")
    best_val_acc = 0.0

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        total_correct = 0
        total_examples = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for batch in pbar:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            optimizer.zero_grad()

            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()

            # Stats
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=-1)
            total_correct += (preds == labels).sum().item()
            total_examples += labels.size(0)

            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'acc': f"{100 * total_correct / total_examples:.2f}%"
            })

        scheduler.step()

        # Validation
        if (epoch + 1) % args.eval_every == 0:
            val_acc, val_per_intent = evaluate(model, val_loader, device)
            print(f"\nEpoch {epoch+1} - Val Accuracy: {100*val_acc:.2f}%")

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'vocab': train_dataset.vocab,
                    'intent2id': train_dataset.intent2id
                }, args.output_dir / 'best_model.pt')
                print(f"Saved best model (val_acc={100*val_acc:.2f}%)")

    # Final test evaluation
    print("\nLoading best model for test evaluation...")
    checkpoint = torch.load(args.output_dir / 'best_model.pt')
    model.load_state_dict(checkpoint['model_state_dict'])

    test_acc, test_per_intent = evaluate(model, test_loader, device)
    print(f"\nFinal Test Accuracy: {100*test_acc:.2f}%")
    print("\nPer-intent Test Accuracy:")
    for intent, acc in sorted(test_per_intent.items()):
        print(f"  {intent:12s}: {100*acc:.2f}%")

    # Save final results
    results = {
        'test_accuracy': float(test_acc),
        'per_intent_accuracy': {k: float(v) for k, v in test_per_intent.items()},
        'num_parameters': num_params,
        'best_val_accuracy': float(best_val_acc)
    }

    with open(args.output_dir / 'test_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {args.output_dir / 'test_results.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Data
    parser.add_argument('--data_dir', type=Path, default=Path('gpsr-commands-dataset'))
    parser.add_argument('--output_dir', type=Path, default=Path('bitnet_output'))

    # Model architecture
    parser.add_argument('--vocab_size', type=int, default=300)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--num_layers', type=int, default=6)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--max_seq_len', type=int, default=32)
    parser.add_argument('--dropout', type=float, default=0.1)

    # Training
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--max_grad_norm', type=float, default=1.0)
    parser.add_argument('--eval_every', type=int, default=10)

    args = parser.parse_args()

    # Create output directory
    args.output_dir.mkdir(exist_ok=True, parents=True)

    train(args)
