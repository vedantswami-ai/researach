#!/usr/bin/env python3
"""
DIAGNOSTIC: Check OCR structure and table extraction
"""

import json
from pathlib import Path

print("=" * 70)
print("DIAGNOSTIC: OCR AND TABLE EXTRACTION")
print("=" * 70)

# Get OCR file path
ocr_path = input("\nEnter OCR JSON path: ").strip()

if not Path(ocr_path).exists():
    print(f"❌ File not found: {ocr_path}")
    exit(1)

# Load OCR
with open(ocr_path) as f:
    ocr_data = json.load(f)

print(f"\n✓ Loaded OCR file")

# Check structure
print("\n1. OCR Structure:")
print(f"   Type: {type(ocr_data)}")

if isinstance(ocr_data, dict):
    print(f"   Keys: {list(ocr_data.keys())}")
    
    if 'words' in ocr_data:
        print(f"\n2. Words:")
        print(f"   Total: {len(ocr_data['words'])}")
        print(f"   First 5: {ocr_data['words'][:5]}")
    
    if 'boxes' in ocr_data:
        print(f"\n3. Boxes:")
        print(f"   Total: {len(ocr_data['boxes'])}")
        print(f"   First 3: {ocr_data['boxes'][:3]}")
    
    # Check for table keywords
    print(f"\n4. Searching for table keywords...")
    table_keywords = ['product', 'description', 'hsn', 'qty', 'unit', 'rate', 'amount', 'total', 'gst']
    found_keywords = []
    
    if 'words' in ocr_data:
        for word in ocr_data['words']:
            word_lower = word.lower()
            for kw in table_keywords:
                if kw in word_lower:
                    found_keywords.append(word)
                    break
    
    if found_keywords:
        print(f"   ✓ Found {len(found_keywords)} table keywords:")
        for kw in found_keywords[:10]:
            print(f"      - {kw}")
    else:
        print(f"   ⚠ No table keywords found")
    
    # Check y-coordinate distribution
    print(f"\n5. Y-coordinate distribution:")
    if 'boxes' in ocr_data:
        y_coords = [box[1] for box in ocr_data['boxes']]
        print(f"   Min Y: {min(y_coords)}")
        print(f"   Max Y: {max(y_coords)}")
        print(f"   Median Y: {sorted(y_coords)[len(y_coords)//2]}")
        
        # Find gaps (potential table regions)
        y_sorted = sorted(set(y_coords))
        gaps = []
        for i in range(1, len(y_sorted)):
            gap = y_sorted[i] - y_sorted[i-1]
            if gap > 100:  # Large gap
                gaps.append((y_sorted[i-1], y_sorted[i], gap))
        
        if gaps:
            print(f"\n6. Large Y-gaps detected (potential regions):")
            for y1, y2, gap in gaps[:5]:
                print(f"   Gap between Y={y1} and Y={y2} (size: {gap}px)")
        else:
            print(f"\n6. No large Y-gaps detected")

elif isinstance(ocr_data, list):
    print(f"   ❌ OCR is a list (wrong format)")
    print(f"   Length: {len(ocr_data)}")
    if len(ocr_data) > 0:
        print(f"   First item type: {type(ocr_data[0])}")
        print(f"   First item keys: {list(ocr_data[0].keys()) if isinstance(ocr_data[0], dict) else 'N/A'}")

print("\n" + "=" * 70)
print("SUMMARY:")
print("=" * 70)

if isinstance(ocr_data, dict) and 'words' in ocr_data and 'boxes' in ocr_data:
    print("✓ OCR structure looks correct")
    print("✓ Has words and boxes")
    if len(ocr_data['words']) > 0:
        print(f"✓ Has data ({len(ocr_data['words'])} words)")
    else:
        print("❌ No words in OCR")
else:
    print("❌ OCR structure issue - may not be extracting correctly")

print("=" * 70)