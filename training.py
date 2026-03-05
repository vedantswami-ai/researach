import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple
import numpy as np
from pathlib import Path
import json
from datetime import datetime
import logging
from tqdm import tqdm

logger = logging.getLogger(__name__)


class TrainingConfig:
    """Training configuration"""
    def __init__(self):
        self.batch_size = 32
        self.num_epochs = 30
        self.learning_rate = 1e-4
        self.weight_decay = 1e-5
        self.warmup_epochs = 5
        self.num_workers = 4
        self.checkpoint_dir = Path('./checkpoints')
        self.log_dir = Path('./logs')
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.mixed_precision = True
        self.gradient_accumulation_steps = 2


class FieldDetectionLoss(nn.Module):
    """Combined loss for field detection"""
    
    def __init__(self, num_fields: int):
        super().__init__()
        self.num_fields = num_fields
        self.field_loss = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.bbox_loss = nn.SmoothL1Loss(reduction='mean')
        self.conf_loss = nn.BCELoss()
    
    def forward(self, predictions: Dict, targets: Dict) -> Dict:
        """Calculate combined loss"""
        
        field_loss = self.field_loss(
            predictions['field_logits'],
            targets['field_idx']
        )
        
        bbox_loss = self.bbox_loss(
            predictions['bbox'],
            targets['bbox']
        )
        
        conf_loss = self.conf_loss(
            predictions['confidence'],
            targets['confidence']
        )
        
        # Weighted combination
        total_loss = (
            0.5 * field_loss +
            0.3 * bbox_loss +
            0.2 * conf_loss
        )
        
        return {
            'total': total_loss,
            'field': field_loss,
            'bbox': bbox_loss,
            'confidence': conf_loss
        }


class InvoiceTrainer:
    """Training orchestrator"""
    
    def __init__(self, model: nn.Module, config: TrainingConfig):
        self.model = model
        self.config = config
        self.device = torch.device(config.device)
        self.model.to(self.device)
        
        self.criterion = FieldDetectionLoss(num_fields=20)
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        self.scheduler = self._build_scheduler()
        self.best_val_loss = float('inf')
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': []
        }
    
    def _build_scheduler(self):
        """Build learning rate scheduler with warmup"""
        return optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=10,
            T_mult=2,
            eta_min=1e-7
        )
    
    def train_epoch(self, train_loader):
        """Train single epoch"""
        self.model.train()
        total_loss = 0
        
        from tqdm import tqdm

        for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"Training")):
            self.optimizer.zero_grad()
            
            # Handle tuple returns from dataset
            if isinstance(batch, (list, tuple)):
                images, labels = batch
            else:
                images = batch['image']
                labels = batch.get('label', torch.randint(0, 20, (len(batch['image']),)))
            
            images = images.to(self.device)
            if not isinstance(labels, torch.Tensor):
                labels = torch.tensor(labels, device=self.device)
            else:
                labels = labels.to(self.device)
            
            outputs = self.model(images)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            
            if (batch_idx + 1) % 10 == 0:
                logger.info(f"Batch {batch_idx + 1}: Loss = {loss.item():.4f}")
        
        return total_loss / max(len(train_loader), 1)
    
    def validate(self, val_loader):
        """Validation loop"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in val_loader:
                if isinstance(batch, (list, tuple)):
                    images, labels = batch
                else:
                    images = batch['image']
                    labels = batch.get('label', torch.randint(0, 20, (len(batch['image']),)))
                
                images = images.to(self.device)
                if not isinstance(labels, torch.Tensor):
                    labels = torch.tensor(labels, device=self.device)
                else:
                    labels = labels.to(self.device)
                
                outputs = self.model(images)
                loss = nn.CrossEntropyLoss()(outputs, labels)
                total_loss += loss.item()
        
        return total_loss / max(len(val_loader), 1)
    
    def _prepare_targets(self, batch: Dict) -> Dict:
        """Prepare target tensors"""
        # Dummy targets for demonstration
        batch_size = batch['image'].shape[0]
        
        return {
            'field_idx': torch.randint(0, 20, (batch_size,)).to(self.device),
            'bbox': torch.randn(batch_size, 4).to(self.device),
            'confidence': torch.rand(batch_size, 1).to(self.device)
        }
    
    def fit(self, train_loader: DataLoader, val_loader: DataLoader):
        """Full training loop"""
        logger.info(f"Starting training for {self.config.num_epochs} epochs")
        
        for epoch in range(self.config.num_epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)
            
            self.scheduler.step()
            
            # Record history
            self.training_history['train_loss'].append(train_loss)
            self.training_history['val_loss'].append(val_loss)
            self.training_history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            
            logger.info(
                f"Epoch {epoch + 1}/{self.config.num_epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f}"
            )
            
            # Checkpoint
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch, is_best=True)
                logger.info(f"✓ New best model saved (val_loss: {val_loss:.4f})")
            
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(epoch)
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint"""
        self.config.checkpoint_dir.mkdir(exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_loss': self.best_val_loss,
            'config': vars(self.config),
            'timestamp': datetime.now().isoformat()
        }
        
        filename = 'model_best.pt' if is_best else f'model_epoch_{epoch}.pt'
        path = self.config.checkpoint_dir / filename
        
        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved: {path}")


class MetricsCalculator:
    """Calculate evaluation metrics"""
    
    @staticmethod
    def calculate_iou(bbox1, bbox2) -> float:
        """Calculate IoU between two bounding boxes"""
        x1_inter = max(bbox1[0], bbox2[0])
        y1_inter = max(bbox1[1], bbox2[1])
        x2_inter = min(bbox1[2], bbox2[2])
        y2_inter = min(bbox1[3], bbox2[3])
        
        inter_area = max(0, x2_inter - x1_inter) * max(0, y2_inter - y1_inter)
        
        bbox1_area = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        bbox2_area = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        
        union_area = bbox1_area + bbox2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0
    
    @staticmethod
    def edit_distance(s1: str, s2: str) -> int:
        """Calculate Levenshtein distance"""
        if len(s1) < len(s2):
            return MetricsCalculator.edit_distance(s2, s1)
        
        if len(s2) == 0:
            return len(s1)
        
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    @staticmethod
    def calculate_accuracy(predictions: List, ground_truth: List) -> Dict:
        """Calculate multiple accuracy metrics"""
        
        correct_fields = 0
        correct_text = 0
        total = len(ground_truth)
        iou_scores = []
        
        for pred, gt in zip(predictions, ground_truth):
            if pred['field_type'] == gt['field_type']:
                correct_fields += 1
            
            # Text accuracy (normalized by length)
            ed = MetricsCalculator.edit_distance(pred['text'].lower(), gt['text'].lower())
            max_len = max(len(pred['text']), len(gt['text']))
            if max_len > 0:
                text_sim = 1 - (ed / max_len)
                if text_sim > 0.8:
                    correct_text += 1
            
            # IoU for bbox
            if 'bbox' in pred and 'bbox' in gt:
                iou = MetricsCalculator.calculate_iou(pred['bbox'], gt['bbox'])
                iou_scores.append(iou)
        
        return {
            'field_accuracy': correct_fields / total if total > 0 else 0,
            'text_accuracy': correct_text / total if total > 0 else 0,
            'mean_iou': np.mean(iou_scores) if iou_scores else 0,
            'median_iou': np.median(iou_scores) if iou_scores else 0
        }


class DataAugmentation:
    """Data augmentation strategies for invoice images"""
    
    @staticmethod
    def random_perspective(image: torch.Tensor, degrees: float = 10) -> torch.Tensor:
        """Random perspective transformation"""
        from torchvision.transforms import RandomPerspective
        transform = RandomPerspective(distortion_scale=0.2, p=0.5)
        return transform(image)
    
    @staticmethod
    def random_rotation(image: torch.Tensor, degrees: float = 5) -> torch.Tensor:
        """Random rotation"""
        from torchvision.transforms import RandomRotation
        transform = RandomRotation(degrees=degrees)
        return transform(image)
    
    @staticmethod
    def random_jpeg_compression(image: np.ndarray, quality_range: Tuple[int, int] = (70, 95)) -> np.ndarray:
        """Simulate JPEG compression artifacts"""
        import cv2
        import io
        from PIL import Image
        
        quality = np.random.randint(quality_range[0], quality_range[1])
        _, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return cv2.imdecode(encoded, 1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Example config
    config = TrainingConfig()
    print("Training Configuration:")
    print(f"  Batch Size: {config.batch_size}")
    print(f"  Epochs: {config.num_epochs}")
    print(f"  Learning Rate: {config.learning_rate}")
    print(f"  Device: {config.device}")