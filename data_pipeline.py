import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import cv2
from PIL import Image
import logging
from tqdm import tqdm
from dataclasses import asdict

logger = logging.getLogger(__name__)


class AnnotationProcessor:
    """Process Label Studio JSON annotations"""
    
    @staticmethod
    def load_annotations(json_path: str) -> List[Dict]:
        """Load Label Studio export JSON"""
        with open(json_path, 'r') as f:
            data = json.load(f)
        return data if isinstance(data, list) else [data]
    
    @staticmethod
    def extract_fields_from_annotation(annotation: Dict) -> Dict[str, Dict]:
        """
        Extract field information from single annotation
        
        Returns:
            {
                'po_number': {'bbox': {...}, 'text': '...', 'confidence': 0.9},
                ...
            }
        """
        fields = {}
        
        if 'annotations' not in annotation or not annotation['annotations']:
            return fields
        
        first_ann = annotation['annotations'][0]
        results = first_ann.get('result', [])
        
        # Group results by ID (bbox + text pairs)
        grouped = {}
        for result in results:
            result_id = result.get('id')
            if result_id not in grouped:
                grouped[result_id] = {}
            
            if result.get('type') == 'rectanglelabels':
                grouped[result_id]['bbox'] = result['value']
                grouped[result_id]['label'] = result['value'].get('rectanglelabels', [None])[0]
            elif result.get('type') == 'textarea':
                grouped[result_id]['text'] = result['value'].get('text', [''])[0]
        
        # Consolidate fields
        for result_id, data in grouped.items():
            if 'label' in data and 'text' in data:
                label = data['label']
                fields[label] = {
                    'bbox': {
                        'x': data['bbox']['x'],
                        'y': data['bbox']['y'],
                        'width': data['bbox']['width'],
                        'height': data['bbox']['height']
                    },
                    'text': data['text'],
                    'original_width': data['bbox'].get('original_width', 1654),
                    'original_height': data['bbox'].get('original_height', 2338)
                }
        
        return fields
    
    @staticmethod
    def validate_annotation(annotation: Dict) -> Tuple[bool, List[str]]:
        """Validate annotation structure"""
        errors = []
        
        if 'file_upload' not in annotation:
            errors.append("Missing file_upload")
        
        if not annotation.get('annotations'):
            errors.append("No annotations found")
        else:
            ann = annotation['annotations'][0]
            if 'result' not in ann or not ann['result']:
                errors.append("No results in annotation")
        
        return len(errors) == 0, errors


class DatasetBuilder:
    """Build training dataset from annotations"""
    
    def __init__(self, image_dir: str, output_dir: str):
        self.image_dir = Path(image_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.processor = AnnotationProcessor()
        self.dataset = []
        self.stats = {
            'total': 0,
            'valid': 0,
            'invalid': 0,
            'missing_images': 0,
            'field_counts': {}
        }
    
    def process_annotations(self, annotations_json: str) -> None:
        """Process all annotations and build dataset"""
        annotations = self.processor.load_annotations(annotations_json)
        
        logger.info(f"Processing {len(annotations)} annotations...")
        
        for ann in tqdm(annotations):
            self.stats['total'] += 1
            
            # Validate
            is_valid, errors = self.processor.validate_annotation(ann)
            if not is_valid:
                logger.warning(f"Invalid annotation {ann.get('id')}: {errors}")
                self.stats['invalid'] += 1
                continue
            
            # Check image exists
            image_file = ann.get('file_upload')
            image_path = self.image_dir / image_file
            if not image_path.exists():
                logger.warning(f"Image not found: {image_file}")
                self.stats['missing_images'] += 1
                continue
            
            # Extract fields
            fields = self.processor.extract_fields_from_annotation(ann)
            if not fields:
                logger.warning(f"No fields extracted from {ann.get('id')}")
                self.stats['invalid'] += 1
                continue
            
            # Add to dataset
            entry = {
                'id': ann.get('id'),
                'image': str(image_path),
                'file_upload': image_file,
                'fields': fields
            }
            
            self.dataset.append(entry)
            self.stats['valid'] += 1
            
            # Track field types
            for field_type in fields.keys():
                self.stats['field_counts'][field_type] = \
                    self.stats['field_counts'].get(field_type, 0) + 1
        
        self._print_stats()
    
    def split_dataset(self, train_ratio: float = 0.8, 
                     val_ratio: float = 0.1, 
                     test_ratio: float = 0.1) -> Dict[str, List]:
        """Split dataset into train/val/test"""
        
        total = len(self.dataset)
        indices = np.random.permutation(total)
        
        train_size = int(total * train_ratio)
        val_size = int(total * val_ratio)
        
        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size + val_size]
        test_indices = indices[train_size + val_size:]
        
        splits = {
            'train': [self.dataset[i] for i in train_indices],
            'val': [self.dataset[i] for i in val_indices],
            'test': [self.dataset[i] for i in test_indices]
        }
        
        # Save splits
        for split_name, split_data in splits.items():
            split_path = self.output_dir / f'{split_name}.json'
            with open(split_path, 'w') as f:
                json.dump(split_data, f, indent=2)
            logger.info(f"Saved {split_name} split: {len(split_data)} samples")
        
        return splits
    
    def _print_stats(self):
        """Print dataset statistics"""
        logger.info("=" * 50)
        logger.info("Dataset Statistics:")
        logger.info(f"  Total: {self.stats['total']}")
        logger.info(f"  Valid: {self.stats['valid']}")
        logger.info(f"  Invalid: {self.stats['invalid']}")
        logger.info(f"  Missing Images: {self.stats['missing_images']}")
        logger.info("\nField Distribution:")
        for field, count in sorted(self.stats['field_counts'].items(), 
                                   key=lambda x: x[1], reverse=True):
            logger.info(f"  {field}: {count}")
        logger.info("=" * 50)


class FieldExtractionValidator:
    """Validate field extraction quality"""
    
    @staticmethod
    def validate_field_visibility(image: np.ndarray, bbox: Dict) -> Tuple[bool, str]:
        """Check if field region contains visible content"""
        h, w = image.shape[:2]
        
        x1 = int((bbox['x'] / 100) * w)
        y1 = int((bbox['y'] / 100) * h)
        x2 = int(x1 + (bbox['width'] / 100) * w)
        y2 = int(y1 + (bbox['height'] / 100) * h)
        
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        if x2 <= x1 or y2 <= y1:
            return False, "Invalid bbox coordinates"
        
        roi = image[y1:y2, x1:x2]
        
        # Check if region has meaningful content
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
        contrast = gray.std()
        
        if contrast < 5:
            return False, "Low contrast (possibly empty region)"
        
        return True, "Valid"
    
    @staticmethod
    def validate_text_quality(text: str) -> Tuple[bool, str]:
        """Validate extracted text"""
        if not text or not text.strip():
            return False, "Empty text"
        
        if len(text) > 200:
            return False, "Text too long"
        
        return True, "Valid"


class QualityReport:
    """Generate dataset quality report"""
    
    def __init__(self, dataset: List[Dict], image_dir: str):
        self.dataset = dataset
        self.image_dir = Path(image_dir)
        self.report = {
            'total_samples': len(dataset),
            'field_quality': {},
            'bbox_issues': [],
            'text_issues': []
        }
        self.validator = FieldExtractionValidator()
    
    def generate_report(self) -> Dict:
        """Generate quality report"""
        logger.info("Generating quality report...")
        
        for entry in tqdm(self.dataset):
            image_path = entry['image']
            
            if not Path(image_path).exists():
                continue
            
            image = cv2.imread(image_path)
            if image is None:
                continue
            
            for field_type, field_data in entry['fields'].items():
                if field_type not in self.report['field_quality']:
                    self.report['field_quality'][field_type] = {
                        'count': 0,
                        'quality_issues': 0
                    }
                
                self.report['field_quality'][field_type]['count'] += 1
                
                # Check visibility
                is_visible, msg = self.validator.validate_field_visibility(
                    image, field_data['bbox']
                )
                
                # Check text
                is_text_valid, msg_text = self.validator.validate_text_quality(
                    field_data['text']
                )
                
                if not is_visible or not is_text_valid:
                    self.report['field_quality'][field_type]['quality_issues'] += 1
                    if not is_visible:
                        self.report['bbox_issues'].append({
                            'field': field_type,
                            'reason': msg
                        })
                    if not is_text_valid:
                        self.report['text_issues'].append({
                            'field': field_type,
                            'reason': msg_text
                        })
        
        return self.report
    
    def print_report(self):
        """Print human-readable report"""
        logger.info("=" * 60)
        logger.info("DATASET QUALITY REPORT")
        logger.info("=" * 60)
        
        logger.info(f"\nTotal Samples: {self.report['total_samples']}")
        
        logger.info("\nField Quality:")
        for field, stats in sorted(self.report['field_quality'].items()):
            quality_rate = (1 - stats['quality_issues'] / stats['count']) * 100
            logger.info(
                f"  {field}: {stats['count']} samples, "
                f"Quality: {quality_rate:.1f}%"
            )
        
        if self.report['bbox_issues']:
            logger.info(f"\nBBox Issues: {len(self.report['bbox_issues'])}")
        
        if self.report['text_issues']:
            logger.info(f"Text Issues: {len(self.report['text_issues'])}")
        
        logger.info("=" * 60)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Example usage
    builder = DatasetBuilder(
        image_dir='./data/images',
        output_dir='./data/processed'
    )
    
    # Process annotations
    # builder.process_annotations('./annotations.json')
    # builder.split_dataset()