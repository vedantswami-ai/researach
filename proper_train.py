#!/usr/bin/env python3
"""
PROPER TRAINING PIPELINE
Train on actual bounding box annotations from Label Studio
Extract fields using real field locations, not random labels
"""

import json
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np

def parse_label_studio_annotation(annotation_data: Dict) -> Dict:
    """
    Parse Label Studio annotation to extract field information
    
    Args:
        annotation_data: Single annotation object from Label Studio
    
    Returns:
        {
            'fields': {
                'po_number': {'bbox': (x, y, w, h), 'text': '...'},
                'invoice_number': {'bbox': (...), 'text': '...'},
                ...
            },
            'line_items': [
                {'description': '...', 'hsn': '...', 'qty': '...', ...},
                ...
            ]
        }
    """
    
    fields = {}
    line_items_raw = {}
    
    if not annotation_data.get('annotations'):
        return {'fields': {}, 'line_items': []}
    
    results = annotation_data['annotations'][0].get('result', [])
    
    # Group results by ID (bounding box + text pairs share same ID)
    grouped = {}
    for result in results:
        result_id = result.get('id')
        if result_id not in grouped:
            grouped[result_id] = {}
        
        result_type = result.get('type')
        result_value = result.get('value', {})
        
        if result_type == 'rectanglelabels':
            grouped[result_id]['bbox'] = {
                'x': result_value.get('x'),
                'y': result_value.get('y'),
                'width': result_value.get('width'),
                'height': result_value.get('height')
            }
            grouped[result_id]['label'] = result_value.get('rectanglelabels', ['unknown'])[0]
        
        elif result_type == 'textarea':
            text_list = result_value.get('text', [])
            grouped[result_id]['text'] = text_list[0] if text_list else ''
    
    # Extract header fields
    for result_id, data in grouped.items():
        if 'bbox' in data and 'text' in data:
            field_label = data['label']
            
            # Classify as header or line item field
            if field_label in ['po_number', 'invoice_number', 'invoice_date', 'grand_total', 
                               'vendor_name', 'vendor_gst', 'bill_to_gst']:
                # Header field
                fields[field_label] = {
                    'bbox': data['bbox'],
                    'text': data['text']
                }
            elif field_label.startswith('item_'):
                # Line item field
                # Labels are like: item_description1, item_hsn_code1, item_qty1, etc.
                # Remove trailing numbers and keep only field name
                item_num = 1  # Default to first item
                field_name = field_label.replace('item_', '')
                
                # Remove trailing numbers from field name
                while field_name and field_name[-1].isdigit():
                    field_name = field_name[:-1]
                
                if item_num not in line_items_raw:
                    line_items_raw[item_num] = {}
                
                line_items_raw[item_num][field_name] = {
                    'bbox': data['bbox'],
                    'text': data['text']
                }
    
    # Convert line items to list format
    line_items = []
    for item_num in sorted(line_items_raw.keys()):
        item = {}
        for field_name, data in line_items_raw[item_num].items():
            item[field_name] = data['text']
        line_items.append(item)
    
    return {
        'fields': fields,
        'line_items': line_items
    }

import re

import re
from pathlib import Path

def resolve_real_filename(file_upload: str, images_dir: Path):

    # 1. Direct match
    if (images_dir / file_upload).exists():
        return file_upload

    candidate = file_upload

    # 2. Remove Label Studio UUID prefix
    candidate = re.sub(r'^[a-f0-9]{8}-', '', candidate)

    if (images_dir / candidate).exists():
        return candidate

    # 3. Fallback: match by suffix
    for img in images_dir.iterdir():
        if img.name.endswith(candidate):
            return img.name

    return None


def create_training_samples(annotations_list: List[Dict], images_dir: Path) -> List[Dict]:

    training_samples = []

    for annotation in annotations_list:

        image_id = annotation.get('id')
        file_upload = annotation.get('file_upload', '')

        real_filename = resolve_real_filename(file_upload, images_dir)

        if real_filename is None:
            print(f"⚠ Image not found: {file_upload}")
            continue

        image_path = images_dir / real_filename

        parsed = parse_label_studio_annotation(annotation)

        sample = {
            "image_id": image_id,
            "image_path": str(image_path),
            "file_upload": file_upload,
            "resolved_filename": real_filename,
            "fields": parsed["fields"],
            "line_items": parsed["line_items"]
        }

        training_samples.append(sample)

    return training_samples

def create_field_detection_dataset(training_samples: List[Dict]) -> Dict:
    """
    Create dataset for training field detection model
    
    The model should learn to:
    1. Detect bounding boxes for each field type
    2. Classify field types
    3. Output confidence for each field
    """
    
    dataset = {
        'total_samples': len(training_samples),
        'header_fields': {},
        'line_item_fields': {},
        'samples': training_samples
    }
    
    # Collect all field types
    header_field_types = set()
    line_item_field_types = set()
    
    for sample in training_samples:
        header_field_types.update(sample['fields'].keys())
        
        for item in sample['line_items']:
            line_item_field_types.update(item.keys())
    
    dataset['header_fields'] = list(header_field_types)
    dataset['line_item_fields'] = list(line_item_field_types)
    
    return dataset

# TEST
if __name__ == "__main__":
    print("=" * 70)
    print("TESTING ANNOTATION PARSER")
    print("=" * 70)
    
    # Load your formatted.json
    with open('formatted_clean.json') as f:
        annotations = json.load(f)
    
    # Parse first annotation
    print("\n1. Parsing first annotation...")
    parsed = parse_label_studio_annotation(annotations[0])
    
    print(f"\n   Header Fields:")
    for field, data in parsed['fields'].items():
        print(f"      {field}: {data['text']}")
    
    print(f"\n   Line Items: {len(parsed['line_items'])}")
    if parsed['line_items']:
        for i, item in enumerate(parsed['line_items'][:2]):
            print(f"      Item {i+1}: {item}")
    
    # Create training samples
    print("\n2. Creating training samples...")
    samples = create_training_samples(annotations, Path('train/data/images'))
    print(f"   Created {len(samples)} training samples")
    
    # Create dataset
    print("\n3. Creating dataset...")
    dataset = create_field_detection_dataset(samples)
    print(f"   Header fields: {dataset['header_fields']}")
    print(f"   Line item fields: {dataset['line_item_fields']}")
    
    # Save dataset
    with open('training_dataset.json', 'w') as f:
        json.dump(dataset, f, indent=2)
    
    print(f"\n✓ Dataset saved to: training_dataset.json")
    print("=" * 70)