#!/usr/bin/env python3
"""
STEP 2: TRAIN MODEL
Run this once to train on your 550 images
Takes 30-60 minutes on GPU
"""

import json
from pathlib import Path
import torch

print("=" * 70)
print("STEP 2: TRAIN MODEL")
print("=" * 70)

# Check setup
print("\n1. Checking setup...")
if not Path('data/all_annotations.json').exists():
    print("❌ Run step1_prepare_data.py first!")
    exit(1)
print("✓ Annotations found")

images_dir = Path('data/images')
image_count = len(list(images_dir.glob('*.png')))
print(f"✓ Found {image_count} images")

# Check GPU
print("\n2. Checking GPU...")
if torch.cuda.is_available():
    print(f"✓ GPU available: {torch.cuda.get_device_name(0)}")
    device = 'cuda'
else:
    print("⚠ GPU not available, using CPU (slower)")
    device = 'cpu'

# Load annotations
print("\n3. Loading annotations...")
with open('data/all_annotations.json') as f:
    annotations = json.load(f)
print(f"✓ Loaded {len(annotations)} annotations")

# Create dataset
print("\n4. Creating dataset...")
try:
    from invoice_predictor import InvoiceDataset
    dataset = InvoiceDataset(annotations, 'data/images')
    print(f"✓ Created dataset: {len(dataset)} samples")
except Exception as e:
    print(f"❌ Error creating dataset: {e}")
    exit(1)

# Split
print("\n5. Splitting data (80% train, 10% val, 10% test)...")
from torch.utils.data import random_split, DataLoader

n = len(dataset)
train_size = int(0.8 * n)
val_size = int(0.1 * n)
test_size = n - train_size - val_size

train_data, val_data, test_data = random_split(
    dataset,
    [train_size, val_size, test_size]
)

print(f"  Train: {len(train_data)} samples")
print(f"  Val:   {len(val_data)} samples")
print(f"  Test:  {len(test_data)} samples")

# Create dataloaders
print("\n6. Creating dataloaders...")
train_loader = DataLoader(
    train_data,
    batch_size=32,
    shuffle=True,
    num_workers=4
)
val_loader = DataLoader(
    val_data,
    batch_size=32
)

print(f"✓ Created dataloaders (batch_size=16)")

# Train
print("\n7. Starting training...")
print("   This will take 30-60 minutes on GPU")
print("   (or 2-3 hours on CPU)")
print()

try:
    from invoice_predictor import FieldDetectionModel
    from training import TrainingConfig, InvoiceTrainer
    
    config = TrainingConfig()
    config.device = device
    
    model = FieldDetectionModel()
    trainer = InvoiceTrainer(model, config)
    
    trainer.fit(train_loader, val_loader)
    
    print("\n" + "=" * 70)
    print("✓ TRAINING COMPLETE!")
    print("=" * 70)
    print(f"\nModel saved to: checkpoints/model_best.pt")
    print(f"\nNext: Run: python step3_extract_invoice.py")
    
except Exception as e:
    print(f"\n❌ Training error: {e}")
    import traceback
    traceback.print_exc()
    exit(1)