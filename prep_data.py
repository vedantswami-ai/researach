#!/usr/bin/env python3
"""
STEP 1: PREPARE DATA
Run this once to prepare your 550 images for training
"""

import json
from pathlib import Path
from difflib import SequenceMatcher

print("=" * 70)
print("STEP 1: PREPARE DATA")
print("=" * 70)

# Setup directories
print("\n1. Creating directories...")
Path('data/images').mkdir(parents=True, exist_ok=True)
Path('data/annotations').mkdir(parents=True, exist_ok=True)
print("✓ Created data/images/ and data/annotations/")

# Check files exist
print("\n2. Checking files...")
ls_file = Path('label-studio-export.json')
if not ls_file.exists():
    print("❌ label-studio-export.json not found!")
    print("   Place your Label Studio JSON in the root directory")
    exit(1)

images_dir = Path('data/images')
image_files = list(images_dir.glob('*.png'))
if len(image_files) == 0:
    print("⚠ No PNG files found in data/images/")
    print("  Place your 550 invoice images there")
else:
    print(f"✓ Found {len(image_files)} images in data/images/")

# Load Label Studio JSON
print("\n3. Loading Label Studio JSON...")
with open('label-studio-export.json') as f:
    annotations = json.load(f)

print(f"✓ Loaded {len(annotations)} annotations")

# FIX: Handle Label Studio filename mismatch
print("\n4. Fixing Label Studio filenames...")

actual_images = {f.name: f for f in images_dir.glob('*.png')}
print(f"   Found {len(actual_images)} actual image files")

def extract_real_filename(label_studio_name):
    """Extract real filename from Label Studio format (remove UUID prefix)"""
    if '-' in label_studio_name:
        parts = label_studio_name.split('-', 1)
        if len(parts[0]) == 8:  # UUID length
            return parts[1]
    return label_studio_name

mapping = {}
unmapped = []

for ann in annotations:
    ls_filename = ann['file_upload']
    
    # Try exact match first
    if ls_filename in actual_images:
        mapping[ls_filename] = ls_filename
        continue
    
    # Extract real filename
    real_filename = extract_real_filename(ls_filename)
    
    # Try extracted filename
    if real_filename in actual_images:
        mapping[ls_filename] = real_filename
        continue
    
    # Try fuzzy match
    best_match = None
    best_ratio = 0
    
    for actual_name in actual_images.keys():
        ratio = SequenceMatcher(None, real_filename, actual_name).ratio()
        if ratio > best_ratio and ratio > 0.8:
            best_ratio = ratio
            best_match = actual_name
    
    if best_match:
        mapping[ls_filename] = best_match
    else:
        unmapped.append(ls_filename)

print(f"✓ Mapped {len(mapping)} files")

if unmapped:
    print(f"⚠ {len(unmapped)} files could not be mapped")
else:
    print("✓ All files successfully mapped!")

# Update annotations with correct filenames
for ann in annotations:
    if ann['file_upload'] in mapping:
        ann['file_upload'] = mapping[ann['file_upload']]

# Validate
print("\n5. Validating annotations...")
valid = 0
missing = 0
for ann in annotations:
    if 'id' in ann and 'file_upload' in ann and 'annotations' in ann:
        image_file = images_dir / ann['file_upload']
        if image_file.exists():
            valid += 1
        else:
            missing += 1

print(f"✓ {valid}/{len(annotations)} annotations are valid")
if missing > 0:
    print(f"⚠ {missing} files still missing (may not have actual image files)")

# Save to training format
print("\n6. Saving to training format...")
output_file = 'data/all_annotations.json'
with open(output_file, 'w') as f:
    json.dump(annotations, f)

print(f"✓ Saved {len(annotations)} annotations to {output_file}")

print("\n" + "=" * 70)
print("✓ STEP 1 COMPLETE!")
print("=" * 70)
print(f"\nNext: Run: python step2_train_model.py")
print(f"This will train your model on {valid} images")