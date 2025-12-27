

import torch
import torch.optim as optim
from torch.amp import autocast, GradScaler
import json
from pathlib import Path
from transformers import AutoImageProcessor, AutoModelForObjectDetection
from transformers import get_cosine_schedule_with_warmup
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms.functional as F
from tqdm import tqdm
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
from sklearn.model_selection import KFold
from sklearn.metrics import confusion_matrix, classification_report
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from torchvision.ops import box_iou
import shutil
import gc
import warnings

warnings.filterwarnings('ignore', category=UserWarning, message='.*lr_scheduler.step.*')

PROJECT_ROOT = Path(__file__).parent.parent.parent
DATASET_ROOT = PROJECT_ROOT.parent / "ShipRSImageNet_V1" / "ShipRSImageNet_V1"
COCO_ROOT = DATASET_ROOT / "COCO_Format"
IMAGE_ROOT = DATASET_ROOT / "VOC_Format" / "JPEGImages"

TRAIN_JSON = COCO_ROOT / "ShipRSImageNet_bbox_train_level_2.json"
VAL_JSON = COCO_ROOT / "ShipRSImageNet_bbox_val_level_2.json"

RESULTS_DIR = PROJECT_ROOT / "results" / "deformable_detr" / "cross_validation"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

K_FOLDS = 3
EPOCHS = 50
BATCH_SIZE = 4
NUM_WORKERS = 4

ACCUMULATION_STEPS = 16

LR_BACKBONE = 1e-5
LR_HEAD = 1e-4
WEIGHT_DECAY = 1e-4

USE_SCHEDULER = True
WARMUP_EPOCHS = 5

# Memory Optimization
USE_AMP = True
GRAD_CLIP = 0.1

MAX_IMAGE_SIZE = 512

# Model configuration
MODEL_NAME = "SenseTime/deformable-detr"
NUM_CLASSES = 25

# Class names
CLASS_NAMES = [
    "Other Ship", "Other Warship", "Submarine", "Aircraft Carrier", "Cruiser",
    "Destroyer", "Frigate", "Patrol", "Landing", "Commander", "Auxiliary Ships",
    "Other Merchant", "Container Ship", "RoRo", "Cargo", "Barge", "Tugboat",
    "Ferry", "Yacht", "Sailboat", "Fishing Vessel", "Oil Tanker", "Hovercraft",
    "Motorboat", "Dock"
]


def load_combined_data(train_json, val_json):
    print("Loading and merging datasets with ID re-indexing...")
    with open(train_json) as f:
        train_data = json.load(f)
    with open(val_json) as f:
        val_data = json.load(f)
    
    merged_images = list(train_data['images'])
    merged_annotations = list(train_data['annotations'])
    
    max_img_id = max(img['id'] for img in train_data['images'])
    max_ann_id = max(ann['id'] for ann in train_data['annotations'])
    
    print(f"Train Max Image ID: {max_img_id}")
    
    img_id_offset = max_img_id + 10000
    ann_id_offset = max_ann_id + 10000
    
    print(f"Re-indexing Val set with offset: {img_id_offset}...")
    
    for img in val_data['images']:
        new_img = img.copy()
        new_img['id'] += img_id_offset
        merged_images.append(new_img)
        
    for ann in val_data['annotations']:
        new_ann = ann.copy()
        new_ann['id'] += ann_id_offset       
        new_ann['image_id'] += img_id_offset
        merged_annotations.append(new_ann)
    
    categories = train_data['categories']
    
    print(f"   Total Images: {len(merged_images)}")
    print(f"   Total Annotations: {len(merged_annotations)}")
    
    return {
        'images': merged_images,
        'annotations': merged_annotations,
        'categories': categories
    }

class ShipDetectionDataset(Dataset):    
    def __init__(self, coco_data, image_indices, image_root, processor, max_size=640):
        self.image_root = Path(image_root)
        self.processor = processor
        self.max_size = max_size  # VRAM optimization
        
        # Filter images by indices
        self.images = [coco_data['images'][i] for i in image_indices]
        image_ids = set(img['id'] for img in self.images)
        
        # Filter annotations for these images
        self.annotations = [ann for ann in coco_data['annotations'] 
                           if ann['image_id'] in image_ids]
        
        # Build image_id to annotations mapping
        self.img_to_anns = {}
        for ann in self.annotations:
            img_id = ann['image_id']
            if img_id not in self.img_to_anns:
                self.img_to_anns[img_id] = []
            self.img_to_anns[img_id].append(ann)
        
        # Category mapping
        self.cat_mapping = {cat['id']: i for i, cat in enumerate(coco_data['categories'])}
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_info = self.images[idx]
        img_id = img_info['id']
        img_path = self.image_root / img_info['file_name']
        
        try:
            image = Image.open(img_path).convert('RGB')
            orig_w, orig_h = image.size
            
            if max(orig_w, orig_h) > self.max_size:
                scale = self.max_size / max(orig_w, orig_h)
                new_w = int(orig_w * scale)
                new_h = int(orig_h * scale)
                image = image.resize((new_w, new_h), Image.BILINEAR)
            
            image_np = np.array(image)
            final_h, final_w = image_np.shape[:2]
            
        except Exception as e:
            print(f"Image load error at {img_info['file_name']}: {e}")
            return None, None
        
        anns = self.img_to_anns.get(img_id, [])
        
        boxes = []
        class_labels = []
        
        # Calculate scale factors
        scale_x = final_w / orig_w
        scale_y = final_h / orig_h
        
        for ann in anns:
            x, y, box_w, box_h = ann['bbox']
            
            # Scale bbox to resized image
            x = x * scale_x
            y = y * scale_y
            box_w = box_w * scale_x
            box_h = box_h * scale_y
            
            # Skip invalid boxes
            if box_w < 4 or box_h < 4:
                continue
            
            # Ensure box is within image bounds
            if x < 0:
                box_w += x
                x = 0
            if y < 0:
                box_h += y
                y = 0
            if x + box_w > final_w:
                box_w = final_w - x
            if y + box_h > final_h:
                box_h = final_h - y
            
            if box_w < 4 or box_h < 4:
                continue
            
            # Convert to DETR format: [cx, cy, w, h] normalized [0, 1]
            cx = (x + box_w / 2) / final_w
            cy = (y + box_h / 2) / final_h
            box_w_norm = box_w / final_w
            box_h_norm = box_h / final_h
            
            # Clip to valid range [0, 1]
            cx = max(0.0, min(1.0, cx))
            cy = max(0.0, min(1.0, cy))
            box_w_norm = max(0.0, min(1.0, box_w_norm))
            box_h_norm = max(0.0, min(1.0, box_h_norm))
            
            if not (0.001 < cx < 0.999 and 0.001 < cy < 0.999 and 
                    0.001 < box_w_norm < 0.999 and 0.001 < box_h_norm < 0.999):
                continue
            
            values = [cx, cy, box_w_norm, box_h_norm]
            if any(np.isnan(v) or np.isinf(v) for v in values):
                continue
            
            boxes.append([float(cx), float(cy), float(box_w_norm), float(box_h_norm)])
            class_labels.append(self.cat_mapping[ann['category_id']])
        
        if len(boxes) == 0:
            return None, None
        
        image_tensor = F.to_tensor(image_np)
        image_tensor = F.normalize(image_tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        
        target = {
            'boxes': torch.tensor(boxes, dtype=torch.float32),
            'class_labels': torch.tensor(class_labels, dtype=torch.int64),
        }
        
        return image_tensor, target


def collate_fn(batch):
    batch = [x for x in batch if x[0] is not None]
    
    if len(batch) == 0:
        return None, None, None
    
    pixel_values = [x[0] for x in batch]
    labels = [x[1] for x in batch]
    
    # Find max dimensions for batch
    max_h = max(img.shape[1] for img in pixel_values)
    max_w = max(img.shape[2] for img in pixel_values)
    
    # Pad all images to same size and create attention masks
    padded_images = []
    pixel_masks = []
    new_labels = []
    
    for img, label in zip(pixel_values, labels):
        c, h, w = img.shape
        
        # Pad image
        padded = torch.zeros(c, max_h, max_w, dtype=img.dtype)
        padded[:, :h, :w] = img
        padded_images.append(padded)
        
        # Create attention mask (1 = real pixel, 0 = padding)
        mask = torch.zeros(max_h, max_w, dtype=torch.long)
        mask[:h, :w] = 1
        pixel_masks.append(mask)
        
        if label is not None and len(label['boxes']) > 0:
            boxes = label['boxes'].clone()  # [cx, cy, w, h] (0-1 normalized to original image)
            
            # 1. Convert from normalized to pixel coordinates (original h, w)
            boxes[:, 0] = boxes[:, 0] * w  # cx
            boxes[:, 2] = boxes[:, 2] * w  # width
            boxes[:, 1] = boxes[:, 1] * h  # cy
            boxes[:, 3] = boxes[:, 3] * h  # height
            
            # 2. Re-normalize to padded dimensions (using max_h, max_w)
            boxes[:, 0] = boxes[:, 0] / max_w  # cx
            boxes[:, 2] = boxes[:, 2] / max_w  # width
            boxes[:, 1] = boxes[:, 1] / max_h  # cy
            boxes[:, 3] = boxes[:, 3] / max_h  # height
            
            new_target = {
                'boxes': boxes,
                'class_labels': label['class_labels']
            }
            new_labels.append(new_target)
        else:
            new_labels.append(label)
    
    pixel_values = torch.stack(padded_images)
    pixel_mask = torch.stack(pixel_masks)
    
    return pixel_values, pixel_mask, new_labels


def train_one_epoch(model, dataloader, optimizer, scheduler, scaler, device, epoch):
    model.train()
    total_loss = 0
    num_batches = 0
    accumulated_batches = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}", leave=False)
    for i, (images, pixel_mask, targets) in enumerate(pbar):
        if images is None:
            continue
            
        images = images.to(device)
        pixel_mask = pixel_mask.to(device)
        
        for target in targets:
            for k, v in target.items():
                if isinstance(v, torch.Tensor):
                    target[k] = v.to(device)
        
        if USE_AMP:
            with autocast(device_type='cuda'):
                outputs = model(pixel_values=images, pixel_mask=pixel_mask, labels=targets)
                current_loss = outputs.loss.item()
                loss = outputs.loss / ACCUMULATION_STEPS
            
            if torch.isnan(loss):
                print(f"NaN loss at batch {i}, skipping...")
                continue
            
            scaler.scale(loss).backward()
            accumulated_batches += 1

            if (i + 1) % ACCUMULATION_STEPS == 0:
                if accumulated_batches > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
                    scaler.step(optimizer)
                    scaler.update()
                optimizer.zero_grad()
                accumulated_batches = 0

        else:
            outputs = model(pixel_values=images, pixel_mask=pixel_mask, labels=targets)
            current_loss = outputs.loss.item()
            loss = outputs.loss / ACCUMULATION_STEPS
            
            if torch.isnan(loss):
                print(f"NaN loss at batch {i}, skipping...")
                continue
            
            loss.backward()
            accumulated_batches += 1

            if (i + 1) % ACCUMULATION_STEPS == 0:
                if accumulated_batches > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
                    optimizer.step()
                optimizer.zero_grad()
                accumulated_batches = 0
        
        if scheduler is not None:
            scheduler.step()
        
        total_loss += current_loss
        num_batches += 1
        pbar.set_postfix({'loss': f'{current_loss:.4f}', 'avg': f'{total_loss/num_batches:.4f}'})
        del outputs, loss
        torch.cuda.empty_cache()

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate(model, dataloader, device, epoch_idx=0):
    model.eval()
    total_loss = 0
    
    debug_dir = Path(f"debug_visuals_epoch_{epoch_idx}")
    debug_dir.mkdir(parents=True, exist_ok=True)
    
    metric = MeanAveragePrecision(iou_type="bbox", class_metrics=True, max_detection_thresholds=[1, 10, 500])
    
    all_matched_preds = []
    all_matched_labels = []
    
    print(f"\nEvaluating & Visualizing to {debug_dir}...")
    
    pbar = tqdm(dataloader, desc="Eval", leave=False)
    for batch_idx, (images, pixel_mask, targets) in enumerate(pbar):
        # Skip empty batches
        if images is None:
            continue
            
        images = images.to(device)
        pixel_mask = pixel_mask.to(device)
        
        target_list = []
        for t in targets:
            d = {k: v.to(device) for k, v in t.items()}
            target_list.append(d)
        
        outputs = model(pixel_values=images, pixel_mask=pixel_mask, labels=target_list)
        total_loss += outputs.loss.item()
        
        preds = []
        target_metric = []
        
        # Padded Batch Dimensions
        batch_h, batch_w = images.shape[-2:]
        
        for i in range(len(images)):
            
            logits = outputs.logits[i]
            pred_boxes_norm = outputs.pred_boxes[i]  # [cx, cy, w, h] (0-1 normalized)
            
            probs = logits.sigmoid()
            scores, labels = probs.max(-1)
            
            # Threshold
            keep = scores > 0.0
            
            scores_u = scores[keep]
            labels_u = labels[keep]
            boxes_u_norm = pred_boxes_norm[keep]
            
            # Convert to pixel coordinates
            boxes_pixel = boxes_u_norm.clone()
            boxes_pixel[:, 0] *= batch_w
            boxes_pixel[:, 2] *= batch_w
            boxes_pixel[:, 1] *= batch_h
            boxes_pixel[:, 3] *= batch_h
            
            # cxcywh -> xyxy
            x_c, y_c, w, h = boxes_pixel.unbind(-1)
            b = [(x_c - 0.5 * w), (y_c - 0.5 * h), (x_c + 0.5 * w), (y_c + 0.5 * h)]
            boxes_xyxy_pred = torch.stack(b, dim=-1)

            preds.append({
                "boxes": boxes_xyxy_pred,
                "scores": scores_u,
                "labels": labels_u,
            })
            
            t = target_list[i]
            gt_boxes_norm = t['boxes']  # [cx, cy, w, h] (0-1 normalized)
            
            gt_boxes_pixel = gt_boxes_norm.clone()
            gt_boxes_pixel[:, 0] *= batch_w
            gt_boxes_pixel[:, 2] *= batch_w
            gt_boxes_pixel[:, 1] *= batch_h
            gt_boxes_pixel[:, 3] *= batch_h
            
            x_c, y_c, w, h = gt_boxes_pixel.unbind(-1)
            b = [(x_c - 0.5 * w), (y_c - 0.5 * h), (x_c + 0.5 * w), (y_c + 0.5 * h)]
            boxes_xyxy_gt = torch.stack(b, dim=-1)
            
            target_metric.append({
                "boxes": boxes_xyxy_gt,
                "labels": t['class_labels']
            })
            
            if batch_idx < 5:
                fig, ax = plt.subplots(1, figsize=(12, 12))
                
                img_cpu = images[i].cpu().permute(1, 2, 0).numpy()
                img_cpu = (img_cpu - img_cpu.min()) / (img_cpu.max() - img_cpu.min())
                ax.imshow(img_cpu)
                
                ax.set_title(f"Batch {batch_idx} - Image {i}\nSize: {batch_w}x{batch_h}")
                
                for box in boxes_xyxy_gt:
                    x1, y1, x2, y2 = box.cpu()
                    rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, linewidth=2, edgecolor='lime', facecolor='none')
                    ax.add_patch(rect)
                
                for box, score in zip(boxes_xyxy_pred, scores_u):
                    if score > 0.1: 
                        x1, y1, x2, y2 = box.cpu()
                        rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, linewidth=1, edgecolor='red', linestyle='--', facecolor='none')
                        ax.add_patch(rect)
                        ax.text(x1, y1, f"{score:.2f}", color='white', fontsize=8, backgroundcolor='red')
                
                plt.savefig(debug_dir / f"batch_{batch_idx}_img_{i}.jpg")
                plt.close()
            
            if len(boxes_xyxy_pred) > 0 and len(boxes_xyxy_gt) > 0:
                ious = box_iou(boxes_xyxy_pred, boxes_xyxy_gt)
                for gt_idx, gt_label in enumerate(t['class_labels']):
                    iou_scores = ious[:, gt_idx]
                    max_iou, pred_idx = iou_scores.max(dim=0)
                    if max_iou > 0.5 and scores_u[pred_idx] > 0.25:
                        all_matched_preds.append(labels_u[pred_idx].cpu().item())
                        all_matched_labels.append(gt_label.cpu().item())

        metric.update(preds, target_metric)
    
    try:
        metrics = metric.compute()
        mAP_50 = metrics['map_50'].item() if hasattr(metrics['map_50'], 'item') else metrics['map_50']
        mAP_50_95 = metrics['map'].item() if hasattr(metrics['map'], 'item') else metrics['map']
        
        precision = metrics.get('map_per_class', torch.tensor([0.0] * NUM_CLASSES))
        recall = metrics.get('mar_100_per_class', torch.tensor([0.0] * NUM_CLASSES))
        
        if hasattr(precision, 'tolist'):
            precision = precision.tolist()
        if hasattr(recall, 'tolist'):
            recall = recall.tolist()
            
        detailed_metrics = {
            'map_50': mAP_50,
            'map_50_95': mAP_50_95,
            'precision_per_class': precision,
            'recall_per_class': recall,
            'map_small': metrics.get('map_small', torch.tensor(-1.0)).item() if hasattr(metrics.get('map_small', -1.0), 'item') else metrics.get('map_small', -1.0),
            'map_medium': metrics.get('map_medium', torch.tensor(-1.0)).item() if hasattr(metrics.get('map_medium', -1.0), 'item') else metrics.get('map_medium', -1.0),
            'map_large': metrics.get('map_large', torch.tensor(-1.0)).item() if hasattr(metrics.get('map_large', -1.0), 'item') else metrics.get('map_large', -1.0),
        }
    except Exception as e:
        print(f"Metrics error: {e}")
        mAP_50, mAP_50_95 = 0.0, 0.0
        detailed_metrics = {
            'map_50': 0.0,
            'map_50_95': 0.0,
            'precision_per_class': [0.0] * NUM_CLASSES,
            'recall_per_class': [0.0] * NUM_CLASSES,
            'map_small': -1.0,
            'map_medium': -1.0,
            'map_large': -1.0,
        }
    
    return total_loss / len(dataloader), mAP_50, mAP_50_95, all_matched_preds, all_matched_labels, detailed_metrics


def plot_confusion_matrix(all_labels, all_preds, fold_dir):
    if len(all_labels) == 0 or len(all_preds) == 0:
        print("No predictions to plot confusion matrix")
        return
    
    cm = confusion_matrix(all_labels, all_preds, labels=range(NUM_CLASSES))
    
    plt.figure(figsize=(20, 18))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                cbar_kws={'label': 'Count'})
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(fold_dir / 'confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_loss_curves(train_losses, val_losses, fold_dir):
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    plt.plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fold_dir / 'loss_curves.png', dpi=150, bbox_inches='tight')
    plt.close()


def train_fold(fold_idx, train_indices, val_indices, coco_data, processor, device):
    print(f"Fold {fold_idx}/{K_FOLDS}")
    print(f"Train samples: {len(train_indices)}")
    print(f"Val samples: {len(val_indices)}")
    
    fold_dir = RESULTS_DIR / f"fold_{fold_idx}"
    fold_dir.mkdir(exist_ok=True)
    
    train_dataset = ShipDetectionDataset(coco_data, train_indices, IMAGE_ROOT, processor, max_size=MAX_IMAGE_SIZE)
    val_dataset = ShipDetectionDataset(coco_data, val_indices, IMAGE_ROOT, processor, max_size=MAX_IMAGE_SIZE)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                             num_workers=NUM_WORKERS, collate_fn=collate_fn, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                           num_workers=NUM_WORKERS, collate_fn=collate_fn, pin_memory=True)
    
    # Load model
    print("\nLoading model...")
    model = AutoModelForObjectDetection.from_pretrained(
        MODEL_NAME, num_labels=NUM_CLASSES, ignore_mismatched_sizes=True
    )

    print("   Reinitializing class_embed layers...")
    with torch.no_grad():
        for i, layer in enumerate(model.class_embed):
            if hasattr(layer, 'weight'):
                torch.nn.init.xavier_uniform_(layer.weight)
            if hasattr(layer, 'bias') and layer.bias is not None:
                torch.nn.init.zeros_(layer.bias)
    
    PRETRAINED_PATH = "old_model.pt"


    model.to(device)

    if Path(PRETRAINED_PATH).exists():        
        checkpoint = torch.load(PRETRAINED_PATH, map_location=device)
        
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
            
        # Modele yükle
        msg = model.load_state_dict(state_dict, strict=False)
        
    
    # Differential Learning Rate Optimizer
    print("\nSetting up optimizer with differential learning rates...")
    backbone_params = []
    head_params = []
    
    for name, param in model.named_parameters():
        if 'backbone' in name:
            backbone_params.append(param)
        else:
            head_params.append(param)
    
    param_groups = [
        {'params': backbone_params, 'lr': LR_BACKBONE, 'name': 'backbone'},
        {'params': head_params, 'lr': LR_HEAD, 'name': 'head'},
    ]
    
    print(f"Backbone params: {sum(p.numel() for p in backbone_params)/1e6:.1f}M (lr={LR_BACKBONE})")
    print(f"Head params: {sum(p.numel() for p in head_params)/1e6:.1f}M (lr={LR_HEAD})")
    
    optimizer = optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
    
    # Scheduler
    num_training_steps = len(train_loader) * EPOCHS
    scheduler = None
    if USE_SCHEDULER:
        num_warmup_steps = WARMUP_EPOCHS * len(train_loader)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )
    
    scaler = GradScaler(device='cuda') if USE_AMP else None

    print(f"\nTraining fold {fold_idx}...")
    
    checkpoint_path = fold_dir / 'checkpoint.pt'
    start_epoch = 0
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    
    if checkpoint_path.exists():
        print(f"Found checkpoint, resuming...")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'], assign=True)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'scheduler_state_dict' in checkpoint and scheduler:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        if 'scaler_state_dict' in checkpoint and scaler:
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint['best_val_loss']
        train_losses = checkpoint['train_losses']
        val_losses = checkpoint['val_losses']
        print(f"Resuming from epoch {start_epoch}/{EPOCHS}")
        print(f"Best val loss so far: {best_val_loss:.4f}")
    
    for epoch in range(start_epoch, EPOCHS):
        epoch_start = time.time()
        
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, device, epoch)
        val_loss, mAP_50, mAP_50_95, val_preds, val_labels, _ = evaluate(model, val_loader, device, epoch_idx=epoch)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        epoch_time = time.time() - epoch_start
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{EPOCHS} - Train: {train_loss:.4f}, Val: {val_loss:.4f}, mAP@50: {mAP_50:.3f}, mAP@50-95: {mAP_50_95:.3f}, Time: {epoch_time/60:.1f}min")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), fold_dir / 'best_model.pt')
            print(f"New best model saved (val_loss: {val_loss:.4f})")
        
        if (epoch + 1) % 10 == 0 or epoch == EPOCHS - 1:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                'scaler_state_dict': scaler.state_dict() if scaler else None,
                'best_val_loss': best_val_loss,
                'train_losses': train_losses,
                'val_losses': val_losses,
            }
            torch.save(checkpoint, checkpoint_path)
            print(f"Checkpoint saved (epoch {epoch+1})")
    
    print("\nFinal evaluation...")
    model.load_state_dict(torch.load(fold_dir / 'best_model.pt', map_location=device), assign=True)
    final_loss, final_mAP_50, final_mAP_50_95, final_preds, final_labels, final_detailed_metrics = evaluate(model, val_loader, device, epoch_idx=999)
    
    plot_loss_curves(train_losses, val_losses, fold_dir)
    plot_confusion_matrix(final_labels, final_preds, fold_dir)
    
    fold_result = {
        'fold': fold_idx,
        'final_val_loss': float(final_loss),
        'best_val_loss': float(best_val_loss),
        'final_mAP_50': float(final_mAP_50),
        'final_mAP_50_95': float(final_mAP_50_95),
        'num_matched_predictions': len(final_preds),
        'num_ground_truth': len(final_labels),
        'epochs_completed': EPOCHS,
        'detailed_metrics': final_detailed_metrics,
        'class_names': CLASS_NAMES,
        'train_losses': train_losses,
        'val_losses': val_losses
    }
    
    with open(fold_dir / 'metrics.json', 'w') as f:
        json.dump(fold_result, f, indent=2)
    
    # Clean up checkpoint file after successful completion
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    
    # Clean up
    del model, optimizer, scheduler, scaler
    torch.cuda.empty_cache()
    gc.collect()
    
    print(f"\nFold {fold_idx} completed!")
    print(f"Best Val Loss: {best_val_loss:.4f}")
    print(f"Final Val Loss: {final_loss:.4f}")
    print(f"Final mAP@50: {final_mAP_50:.3f}")
    print(f"Final mAP@50-95: {final_mAP_50_95:.3f}")
    
    return fold_result


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    print("\nLoading image processor...")
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    
    # Load combined dataset
    print("Loading combined dataset (train + val)...")
    coco_data = load_combined_data(TRAIN_JSON, VAL_JSON)
    total_images = len(coco_data['images'])
    print(f"Total images: {total_images}")
    print(f"Total annotations: {len(coco_data['annotations'])}")
    
    # K-Fold split
    print(f"\nSetting up {K_FOLDS}-fold cross validation...")
    kfold = KFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
    indices = np.arange(total_images)
    
    fold_results = []
    
    # Check for completed folds
    for fold_idx in range(1, K_FOLDS + 1):
        fold_dir = RESULTS_DIR / f"fold_{fold_idx}"
        metrics_file = fold_dir / 'metrics.json'
        if metrics_file.exists():
            print(f"Fold {fold_idx} already completed")
            with open(metrics_file) as f:
                fold_results.append(json.load(f))
    
    if len(fold_results) == K_FOLDS:
        print(f"\nAll {K_FOLDS} folds already completed!")
        print_summary(fold_results)
        return
    
    print(f"\nStarting from fold {len(fold_results) + 1}")
    
    for fold_idx, (train_indices, val_indices) in enumerate(kfold.split(indices), 1):
        # Skip already completed folds
        fold_dir = RESULTS_DIR / f"fold_{fold_idx}"
        if (fold_dir / 'metrics.json').exists():
            print(f"\nSkipping fold {fold_idx} (already completed)")
            continue
        
        fold_result = train_fold(fold_idx, train_indices, val_indices, 
                                coco_data, processor, device)
        fold_results.append(fold_result)
    
    print_summary(fold_results)


def print_summary(fold_results):
    print("CROSS VALIDATION RESULTS")
    
    val_losses = [r['final_val_loss'] for r in fold_results]
    print(f"\nValidation Loss:")
    print(f"Mean: {np.mean(val_losses):.4f} ± {np.std(val_losses):.4f}")
    print(f"Min:  {np.min(val_losses):.4f}")
    print(f"Max:  {np.max(val_losses):.4f}")
    
    # Save summary
    summary = {
        'k_folds': K_FOLDS,
        'epochs_per_fold': EPOCHS,
        'model': MODEL_NAME,
        'fold_results': fold_results,
        'summary': {
            'val_loss': {
                'mean': float(np.mean(val_losses)),
                'std': float(np.std(val_losses))
            }
        }
    }
    
    with open(RESULTS_DIR / 'cv_results.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nCross validation completed!")
    print(f"Results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    print("Deformable DETR Cross Validation")
    main()
