import json
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import cv2
from PIL import Image
import pytesseract
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path

# Deep Learning imports
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.models import resnet50, ResNet50_Weights


class FieldType(Enum):
    """Invoice field types"""
    PO_NUMBER = "po_number"
    INVOICE_NUMBER = "invoice_number"
    INVOICE_DATE = "invoice_date"
    VENDOR_NAME = "vendor_name"
    VENDOR_GST = "vendor_gst"
    BILL_TO_GST = "bill_to_gst"
    BASIC_AMOUNT = "basic_amount"
    CGST_PERCENT = "cgst_percent"
    CGST_PRICE = "cgst_price"
    SGST_PERCENT = "sgst_percent"
    SGST_PRICE = "sgst_price"
    GRAND_TOTAL = "grand_total"
    ITEM_DESCRIPTION = "item_description"
    ITEM_HSN_CODE = "item_hsn_code"
    ITEM_GST_RATE = "item_gst_rate"
    ITEM_QTY = "item_qty"
    ITEM_UNIT_PRICE = "item_unit_price"
    ITEM_UNIT_OF_MEASURE = "item_unit_of_measure"
    ITEM_AMOUNT = "item_amount"


@dataclass
class BoundingBox:
    """Bounding box representation"""
    x: float
    y: float
    width: float
    height: float
    
    def to_pixels(self, img_width: int, img_height: int) -> Tuple[int, int, int, int]:
        """Convert percentage coordinates to pixel coordinates"""
        x1 = int((self.x / 100) * img_width)
        y1 = int((self.y / 100) * img_height)
        x2 = int(x1 + (self.width / 100) * img_width)
        y2 = int(y1 + (self.height / 100) * img_height)
        return (x1, y1, x2, y2)
    
    def get_area(self, img_width: int, img_height: int) -> float:
        """Get area of bounding box"""
        return (self.width / 100) * (self.height / 100) * img_width * img_height


@dataclass
class FieldPrediction:
    """Field prediction result"""
    field_type: str
    bbox: BoundingBox
    ocr_text: str
    ocr_confidence: float
    model_confidence: float
    final_text: str
    source: str  # 'ocr' or 'model' or 'hybrid'


class OCRExtractor:
    """OCR-based field extraction"""
    
    def __init__(self, languages: str = 'eng'):
        self.languages = languages
    
    def extract_from_bbox(self, image: np.ndarray, bbox: BoundingBox) -> Tuple[str, float]:
        """Extract text from bounding box region"""
        h, w = image.shape[:2]
        x1, y1, x2, y2 = bbox.to_pixels(w, h)
        
        # Add padding
        padding = 5
        x1, y1 = max(0, x1 - padding), max(0, y1 - padding)
        x2, y2 = min(w, x2 + padding), min(h, y2 + padding)
        
        roi = image[y1:y2, x1:x2]
        
        if roi.size == 0:
            return "", 0.0
        
        # Preprocess
        roi = self._preprocess(roi)
        
        # Extract with confidence
        data = pytesseract.image_to_data(roi, lang=self.languages, output_type=pytesseract.Output.DICT)
        
        texts = [data['text'][i] for i in range(len(data['text'])) if int(data['conf'][i]) > 0]
        confidences = [int(data['conf'][i]) / 100.0 for i in range(len(data['conf'])) if int(data['conf'][i]) > 0]
        
        if not texts:
            return "", 0.0
        
        extracted_text = ' '.join(texts)
        avg_confidence = np.mean(confidences) if confidences else 0.0
        
        return extracted_text, avg_confidence
    
    @staticmethod
    def _preprocess(image: np.ndarray) -> np.ndarray:
        """Preprocess image for OCR"""
        # Resize
        scale = 2
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        
        # Convert to grayscale if color
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Denoising
        image = cv2.fastNlMeansDenoising(image, h=10)
        
        # Threshold
        image = cv2.threshold(image, 150, 255, cv2.THRESH_BINARY)[1]
        
        return image


class FieldDetectionModel(nn.Module):
    """CNN-based field detection model"""
    
    def __init__(self, num_fields=20):
        super().__init__()
        
        # Add these lines
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_fields)
        )
    
    def forward(self, x):
        """Forward pass - return tensor only"""
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x  # Return tensor, not dict


class InvoiceDataset(Dataset):
    """Simplified Dataset for invoice field detection - returns only tensors"""
    
    def __init__(self, annotations_list, image_dir: str, transform=None):
        self.annotations = annotations_list
        self.image_dir = Path(image_dir)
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
        return len(self.annotations)
    
    @property
    def samples(self):
        """Compatibility property for training code"""
        return self.annotations
    
    def __getitem__(self, idx):
        """Return only (image_tensor, label) - PyTorch can batch these"""
        
        ann = self.annotations[idx]
        image_path = self.image_dir / ann['file_upload']
        
        # Try to load image
        try:
            if not image_path.exists():
                # Try without UUID prefix
                filename = image_path.name
                if '-' in filename:
                    parts = filename.split('-', 1)
                    if len(parts[0]) == 8:  # UUID length
                        real_filename = parts[1]
                        image_path = self.image_dir / real_filename
                
                # If still not found, use blank image
                if not image_path.exists():
                    image = Image.new('RGB', (512, 512), color='white')
                else:
                    image = Image.open(image_path).convert('RGB')
            else:
                image = Image.open(image_path).convert('RGB')
        
        except Exception as e:
            # Use blank image on any error
            image = Image.new('RGB', (512, 512), color='white')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        # Return only tensor and label (no custom objects!)
        # Label is random for now - in real training you'd extract from annotation
        label = torch.randint(0, 20, (1,)).item()  # 20 field types
        
        return image, label
        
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
        ann = self.samples[idx]
        image_path = Path(self.image_dir) / ann['file_upload']
        
        try:
            if not image_path.exists():
                filename = image_path.name
                if '-' in filename:
                    parts = filename.split('-', 1)
                    if len(parts[0]) == 8:
                        real_filename = parts[1]
                        image_path = Path(self.image_dir) / real_filename
                
                if not image_path.exists():
                    image = Image.new('RGB', (512, 512), color='white')
                else:
                    image = Image.open(image_path).convert('RGB')
            else:
                image = Image.open(image_path).convert('RGB')
        except Exception as e:
            image = Image.new('RGB', (512, 512), color='white')
        
        if self.transform:
            image = self.transform(image)
        
        label = torch.randint(0, 20, (1,)).item()
        return image, label
    
    def _extract_field_data(self, results, img_w, img_h):
        """Extract field information from annotations"""
        for result in results:
            if result.get('type') == 'rectanglelabels':
                field_label = result['value']['rectanglelabels'][0]
                
                bbox = BoundingBox(
                    x=result['value']['x'],
                    y=result['value']['y'],
                    width=result['value']['width'],
                    height=result['value']['height']
                )
                
                # Find corresponding text
                text = ""
                for r in results:
                    if (r.get('type') == 'textarea' and 
                        r['id'] == result['id'] and 
                        r['from_name'] == 'transcription'):
                        text = r['value']['text'][0]
                        break
                
                return {
                    'field': field_label,
                    'bbox': bbox,
                    'text': text
                }
        
        return None


class HybridInvoicePredictor:
    """Hybrid predictor combining OCR and deep learning"""
    
    def __init__(self, model_path: Optional[str] = None, device: str = 'cpu'):
        self.device = torch.device(device)
        self.model = FieldDetectionModel().to(self.device)
        self.ocr_extractor = OCRExtractor()
        self.field_types = [ft.value for ft in FieldType]
        
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
        
        # Ensemble weights (tunable)
        self.ocr_weight = 0.4
        self.model_weight = 0.6
    
    def load_model(self, model_path: str):
        """Load trained model"""
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
    
    def predict(self, image_path: str, detected_bboxes: List[BoundingBox] = None) -> List[FieldPrediction]:
        """
        Predict invoice fields using hybrid approach
        
        Args:
            image_path: Path to invoice image
            detected_bboxes: Pre-detected bounding boxes (optional)
        
        Returns:
            List of field predictions
        """
        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        
        predictions = []
        
        if detected_bboxes:
            # Use provided bboxes
            for bbox in detected_bboxes:
                pred = self._predict_field(image_rgb, bbox)
                predictions.append(pred)
        else:
            # Auto-detect bboxes (implement CRAFT or similar)
            predictions = self._predict_all_fields(image_rgb)
        
        return predictions
    
    def _predict_field(self, image: np.ndarray, bbox: BoundingBox) -> FieldPrediction:
        """Predict single field using hybrid approach"""
        
        # OCR extraction
        ocr_text, ocr_conf = self.ocr_extractor.extract_from_bbox(image, bbox)
        
        # Model-based prediction
        model_text, model_conf, field_type = self._model_predict(image, bbox)
        
        # Hybrid fusion
        if ocr_conf > 0.7:  # High confidence OCR
            final_text = ocr_text
            source = 'ocr'
            combined_conf = ocr_conf
        elif model_conf > 0.6:  # Good model confidence
            final_text = model_text
            source = 'model'
            combined_conf = model_conf
        else:  # Low confidence, use weighted ensemble
            final_text = ocr_text if ocr_conf > model_conf else model_text
            source = 'hybrid'
            combined_conf = (self.ocr_weight * ocr_conf + 
                           self.model_weight * model_conf)
        
        return FieldPrediction(
            field_type=field_type,
            bbox=bbox,
            ocr_text=ocr_text,
            ocr_confidence=ocr_conf,
            model_confidence=model_conf,
            final_text=final_text,
            source=source
        )
    
    def _model_predict(self, image: np.ndarray, bbox: BoundingBox) -> Tuple[str, float, str]:
        """Get model prediction for a field region"""
        
        transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        # Extract region
        h, w = image.shape[:2]
        x1, y1, x2, y2 = bbox.to_pixels(w, h)
        roi = image[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        
        if roi.size == 0:
            return "", 0.0, "unknown"
        
        roi_pil = Image.fromarray(roi)
        roi_tensor = transform(roi_pil).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.model(roi_tensor)
            
            field_logits = output['field_logits']
            field_probs = torch.softmax(field_logits, dim=1)
            field_conf, field_idx = torch.max(field_probs, dim=1)
            
            field_type = self.field_types[field_idx.item()]
            confidence = field_conf.item()
        
        return "", confidence, field_type
    
    def _predict_all_fields(self, image: np.ndarray) -> List[FieldPrediction]:
        """Predict all fields in image"""
        # Placeholder for auto-detection
        # In production, use CRAFT/EAST for text detection
        return []
    
    def set_ensemble_weights(self, ocr_weight: float, model_weight: float):
        """Set weights for ensemble prediction"""
        total = ocr_weight + model_weight
        self.ocr_weight = ocr_weight / total
        self.model_weight = model_weight / total


class AnnotationParser:
    """Parse Label Studio annotations"""
    
    @staticmethod
    def parse_from_json(json_data: Dict) -> Dict:
        """Convert Label Studio format to training format"""
        
        annotations = json_data.get('annotations', [])
        if not annotations:
            return {}
        
        first_ann = annotations[0]
        results = first_ann.get('result', [])
        
        fields = {}
        
        for result in results:
            if result.get('type') == 'rectanglelabels':
                field_label = result['value']['rectanglelabels'][0]
                bbox_data = result['value']
                
                # Find corresponding text
                text = ""
                for r in results:
                    if r['id'] == result['id'] and r.get('type') == 'textarea':
                        text = r['value']['text'][0]
                        break
                
                fields[field_label] = {
                    'bbox': {
                        'x': bbox_data['x'],
                        'y': bbox_data['y'],
                        'width': bbox_data['width'],
                        'height': bbox_data['height']
                    },
                    'text': text
                }
        
        return fields


if __name__ == "__main__":
    # Example usage
    predictor = HybridInvoicePredictor(device='cuda' if torch.cuda.is_available() else 'cpu')
    
    # Parse sample annotation
    with open('sample_annotation.json', 'r') as f:
        sample = json.load(f)
    
    parsed = AnnotationParser.parse_from_json(sample[0])
    print("Parsed fields:", parsed.keys())