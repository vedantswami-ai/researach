#!/usr/bin/env python3
"""
FIELD DETECTION MODEL TRAINING
Train to predict bounding boxes for each field type
"""

import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as transforms
from torchvision.models import resnet50, ResNet50_Weights
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

print("=" * 70)
print("FIELD DETECTION MODEL TRAINING")
print("=" * 70)

# Load dataset
print("\n1. Loading training dataset...")
with open('training_dataset.json') as f:
    dataset_info = json.load(f)

print(f"✓ Loaded {dataset_info['total_samples']} samples")
print(f"✓ Header fields: {len(dataset_info['header_fields'])}")
print(f"✓ Line item fields: {len(dataset_info['line_item_fields'])}")

# Create field mapping
all_fields = (dataset_info['header_fields'] + 
              ['item_' + f for f in dataset_info['line_item_fields']])
field_to_idx = {f: i for i, f in enumerate(all_fields)}
print(f"✓ Total field types: {len(all_fields)}")

class FieldDetectionDataset(Dataset):
    """Dataset for field detection with bounding boxes"""
    
    def __init__(self, samples, field_to_idx, transform=None):
        self.samples = samples
        self.field_to_idx = field_to_idx
        self.transform = transform or self._default_transform()
    
    def _default_transform(self):
        return transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        image_path = Path(sample['image_path'])
        
        # Load image
        try:
            image = Image.open(image_path).convert('RGB')
        except:
            image = Image.new('RGB', (512, 512), color='white')
        
        w, h = image.size
        
        # Create bounding box targets for each field
        targets = torch.zeros(len(self.field_to_idx), 4)  # [x, y, w, h] per field
        
        # Fill in targets for available fields
        for field_name, field_data in sample['fields'].items():
            if field_name in self.field_to_idx:
                field_idx = self.field_to_idx[field_name]
                bbox = field_data['bbox']
                targets[field_idx] = torch.tensor([
                    bbox['x'] / 100,
                    bbox['y'] / 100,
                    bbox['width'] / 100,
                    bbox['height'] / 100
                ])
        
        # Transform image
        if self.transform:
            image = self.transform(image)
        
        return image, targets

class FieldDetectionModel(nn.Module):
    """ResNet-based field detection model"""
    
    def __init__(self, num_fields):
        super().__init__()
        
        # Backbone
        weights = ResNet50_Weights.DEFAULT
        self.backbone = resnet50(weights=weights)
        self.backbone.fc = nn.Identity()  # Remove classification head
        
        # Feature extraction outputs 2048 channels
        self.head = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, num_fields * 4)  # Predict [x, y, w, h] for each field
        )
        
        self.num_fields = num_fields
    
    def forward(self, x):
        features = self.backbone(x)
        bbox_outputs = self.head(features)
        # Reshape to [batch_size, num_fields, 4]
        bbox_outputs = bbox_outputs.view(-1, self.num_fields, 4)
        # Normalize to [0, 1]
        bbox_outputs = torch.sigmoid(bbox_outputs)
        return bbox_outputs

# Create dataset
print("\n2. Creating dataset...")
dataset = FieldDetectionDataset(dataset_info['samples'], field_to_idx)
print(f"✓ Created dataset with {len(dataset)} samples")

# Split
train_size = int(0.8 * len(dataset))
val_size = int(0.1 * len(dataset))
test_size = len(dataset) - train_size - val_size

train_data, val_data, test_data = random_split(
    dataset,
    [train_size, val_size, test_size]
)

print(f"✓ Split: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")

# Create dataloaders
print("\n3. Creating dataloaders...")
batch_size = 8
train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_data, batch_size=batch_size, num_workers=0)

print(f"✓ Dataloaders created (batch_size={batch_size})")

# Model
print("\n4. Creating model...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✓ Using device: {device}")

model = FieldDetectionModel(len(field_to_idx)).to(device)
print(f"✓ Model created with {len(field_to_idx)} field types")

# Training
print("\n5. Setting up training...")
criterion = nn.SmoothL1Loss()  # Better for bounding box regression
optimizer = optim.Adam(model.parameters(), lr=1e-4)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

num_epochs = 30

print(f"✓ Training for {num_epochs} epochs")

# Training loop
best_val_loss = float('inf')
checkpoint_dir = Path('checkpoints')
checkpoint_dir.mkdir(exist_ok=True)

print("\n" + "=" * 70)
print("TRAINING")
print("=" * 70)

for epoch in range(num_epochs):
    # Train
    model.train()
    train_loss = 0
    
    for images, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
        images = images.to(device)
        targets = targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        train_loss += loss.item()
    
    train_loss /= len(train_loader)
    
    # Validate
    model.eval()
    val_loss = 0
    
    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(device)
            targets = targets.to(device)
            outputs = model(images)
            loss = criterion(outputs, targets)
            val_loss += loss.item()
    
    val_loss /= len(val_loader)
    scheduler.step()
    
    print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
    
    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'field_to_idx': field_to_idx,
            'num_fields': len(field_to_idx)
        }, checkpoint_dir / 'field_detection_best.pt')
        print(f"   ✓ New best model saved (val_loss: {val_loss:.4f})")

print("✓ TRAINING COMPLETE!")
print(f"\nModel saved: checkpoints/field_detection_best.pt")
print(f"Best validation loss: {best_val_loss:.4f}")
print("\nNow you can use this model to:")
print("1. Detect field locations on new invoices")
print("2. Extract text using OCR from predicted boxes")
print("3. Get accurate structured data")
print("=" * 70)