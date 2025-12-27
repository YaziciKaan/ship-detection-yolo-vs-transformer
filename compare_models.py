import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import json
import sys
from tqdm import tqdm
import random
import torchvision.ops as ops
import time

sys.path.append(str(Path(__file__).parent / "models" / "deformable_detr"))

from transformers import AutoModelForObjectDetection, AutoImageProcessor
import torchvision.transforms.functional as F
from ultralytics import YOLO

CONF_THRESHOLD = 0.2
IOU_THRESHOLD = 0.5
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

PROJECT_ROOT = Path(__file__).parent
DATASET_ROOT = PROJECT_ROOT.parent / "ShipRSImageNet_V1" / "ShipRSImageNet_V1"
COCO_ROOT = DATASET_ROOT / "COCO_Format"
IMAGE_ROOT = DATASET_ROOT / "VOC_Format" / "JPEGImages"
TRAIN_JSON = COCO_ROOT / "ShipRSImageNet_bbox_train_level_2.json"
VAL_JSON = COCO_ROOT / "ShipRSImageNet_bbox_val_level_2.json"

DETR_MODEL_NAME = "SenseTime/deformable-detr"
NUM_CLASSES = 25
MAX_IMAGE_SIZE = 512

DETR_MODEL_PATH = PROJECT_ROOT / "results" / "deformable_detr" / "cross_validation" / "fold_1" / "best_model.pt"
YOLO_MODEL_PATH = PROJECT_ROOT / "results" / "yolov8" / "cross_validation" / "fold_1" / "weights" / "best.pt"

OUTPUT_DIR = PROJECT_ROOT / "results" / "model_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = [
    '#FF0000', '#00FF00', '#0000FF', '#FFFF00', '#FF00FF', 
    '#00FFFF', '#FF8000', '#8000FF', '#FF0080', '#80FF00',
    '#0080FF', '#FF8080', '#80FF80', '#8080FF', '#FFFF80',
    '#FF80FF', '#80FFFF', '#FFA500', '#A52A2A', '#DEB887',
    '#5F9EA0', '#7FFF00', '#D2691E', '#DC143C', '#00FFFF'
]

CLASS_NAMES = [
    "Other Ship", "Warship", "Merchant", "Dock",
    "Aircraft Carrier", "Destroyer", "Frigate", "Landing Ship",
    "Submarine", "Other Warship", "Container Ship", "Bulk Cargo Carrier",
    "Fishing Vessel", "Oil Tanker", "Motorboat", "Other Merchant",
    "Barge", "Tugboat", "Sailboat", "Ferry", "Yacht",
    "Passenger Ship", "Other Dock", "Container Dock", "Cargo Dock"
]


def load_val_data():
    with open(TRAIN_JSON, 'r') as f:
        train_data = json.load(f)
    with open(VAL_JSON, 'r') as f:
        val_data = json.load(f)
    
    from sklearn.model_selection import KFold
    
    merged_images = list(train_data['images'])
    merged_annotations = list(train_data['annotations'])
    
    max_img_id = max(img['id'] for img in train_data['images'])
    max_ann_id = max(ann['id'] for ann in train_data['annotations'])
    
    img_id_offset = max_img_id + 10000
    ann_id_offset = max_ann_id + 10000
    
    for img in val_data['images']:
        new_img = img.copy()
        new_img['id'] += img_id_offset
        merged_images.append(new_img)
    
    for ann in val_data['annotations']:
        new_ann = ann.copy()
        new_ann['id'] += ann_id_offset
        new_ann['image_id'] += img_id_offset
        merged_annotations.append(new_ann)
    
    kfold = KFold(n_splits=3, shuffle=True, random_state=42)
    indices = np.arange(len(merged_images))
    fold_splits = list(kfold.split(indices))
    _, val_indices = fold_splits[0]  # fold 1 validation set
    
    val_images = [merged_images[i] for i in val_indices]
    val_img_ids = set([img['id'] for img in val_images])
    
    val_annotations = [ann for ann in merged_annotations if ann['image_id'] in val_img_ids]
    
    img_id_to_anns = {}
    for ann in val_annotations:
        img_id = ann['image_id']
        if img_id not in img_id_to_anns:
            img_id_to_anns[img_id] = []
        img_id_to_anns[img_id].append(ann)
    
    return val_images, img_id_to_anns


def preprocess_for_detr(image_path, processor, max_size=512):
    image = Image.open(image_path).convert('RGB')
    orig_w, orig_h = image.size
    
    scale = max_size / max(orig_w, orig_h)
    new_w = int(orig_w * scale)
    new_h = int(orig_h * scale)
    image_resized = image.resize((new_w, new_h), Image.BILINEAR)
    
    img_tensor = F.to_tensor(image_resized)
    img_tensor = F.normalize(img_tensor, 
                             mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    
    return img_tensor, image_resized, (orig_w, orig_h), (new_w, new_h)


def predict_detr(model, image_tensor, device):
    model.eval()
    
    start_time = time.time()
    
    image_batch = image_tensor.unsqueeze(0).to(device)
    h, w = image_batch.shape[-2:]
    pixel_mask = torch.ones((1, h, w), dtype=torch.long, device=device)
    
    with torch.no_grad():
        outputs = model(pixel_values=image_batch, pixel_mask=pixel_mask)
    
    logits = outputs.logits[0]
    pred_boxes = outputs.pred_boxes[0]
    
    probs = logits.sigmoid()
    scores, labels = probs.max(-1)
    
    keep = scores > CONF_THRESHOLD
    scores = scores[keep].cpu().numpy()
    labels = labels[keep].cpu().numpy()
    boxes = pred_boxes[keep].cpu().numpy()
    
    inference_time = time.time() - start_time
    
    return boxes, labels, scores, inference_time



def predict_yolo(model, image_path):
    start_time = time.time()
    
    results = model(image_path, conf=CONF_THRESHOLD, verbose=False)
    
    if len(results) == 0 or results[0].boxes is None:
        return np.array([]), np.array([]), np.array([])
    
    boxes = results[0].boxes
    
    img_h, img_w = results[0].orig_shape
    
    pred_boxes = []
    pred_labels = []
    pred_scores = []
    
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        
        cx = ((x1 + x2) / 2) / img_w
        cy = ((y1 + y2) / 2) / img_h
        w = (x2 - x1) / img_w
        h = (y2 - y1) / img_h
        
        pred_boxes.append([cx, cy, w, h])
        pred_labels.append(int(box.cls[0].cpu().numpy()))
        pred_scores.append(float(box.conf[0].cpu().numpy()))
    
    inference_time = time.time() - start_time
    
    return np.array(pred_boxes), np.array(pred_labels), np.array(pred_scores), inference_time


def calculate_metrics(pred_boxes, gt_boxes, iou_threshold=0.5):
    if len(pred_boxes) == 0 and len(gt_boxes) == 0:
        return {
            'precision': 1.0,
            'recall': 1.0,
            'f1': 1.0,
            'accuracy': 1.0,
            'tp': 0,
            'fp': 0,
            'fn': 0
        }
    
    if len(pred_boxes) == 0:
        return {
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0,
            'accuracy': 0.0,
            'tp': 0,
            'fp': 0,
            'fn': len(gt_boxes)
        }
    
    if len(gt_boxes) == 0:
        return {
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0,
            'accuracy': 0.0,
            'tp': 0,
            'fp': len(pred_boxes),
            'fn': 0
        }
    
    # Convert normalized cxcywh to xyxy for IoU calculation
    def cxcywh_to_xyxy(boxes):
        cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
        return np.stack([x1, y1, x2, y2], axis=1)
    
    pred_xyxy = torch.from_numpy(cxcywh_to_xyxy(pred_boxes)).float()
    gt_xyxy = torch.from_numpy(cxcywh_to_xyxy(gt_boxes)).float()
    
    # Calculate IoU matrix
    ious = ops.box_iou(pred_xyxy, gt_xyxy)  # [N_pred, M_gt]
    
    max_iou_per_pred, matched_gt_indices = ious.max(dim=1)
    
    # Count TPs and FPs
    tp_mask = max_iou_per_pred >= iou_threshold
    tp = tp_mask.sum().item()
    fp = len(pred_boxes) - tp
    
    # Count FNs
    matched_gt_mask = torch.zeros(len(gt_boxes), dtype=torch.bool)
    matched_gt_mask[matched_gt_indices[tp_mask]] = True
    fn = (~matched_gt_mask).sum().item()
    
    # Calculate metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'accuracy': accuracy,
        'tp': tp,
        'fp': fp,
        'fn': fn
    }


def draw_boxes(image, boxes, labels, scores, resized_size, title=""):
    draw = ImageDraw.Draw(image)
    w, h = resized_size
    
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
    except:
        font = ImageFont.load_default()
        font_small = ImageFont.load_default()
    
    for box, label, score in zip(boxes, labels, scores):
        cx, cy, bw, bh = box
        cx *= w
        cy *= h
        bw *= w
        bh *= h
        
        x1 = cx - bw / 2
        y1 = cy - bh / 2
        x2 = cx + bw / 2
        y2 = cy + bh / 2
        
        color = COLORS[label % len(COLORS)]
        
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        
        class_name = CLASS_NAMES[label] if label < len(CLASS_NAMES) else f"Class {label}"
        text = f"{class_name}: {score:.2f}"
        
        bbox = draw.textbbox((x1, y1), text, font=font_small)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        draw.rectangle([x1, y1 - text_height - 4, x1 + text_width + 4, y1], 
                      fill=color)
        
        draw.text((x1 + 2, y1 - text_height - 2), text, fill='white', font=font_small)
    
    if title:
        title_bbox = draw.textbbox((10, 10), title, font=font)
        draw.rectangle([5, 5, title_bbox[2] + 10, title_bbox[3] + 10], 
                      fill='black', outline='white', width=2)
        draw.text((10, 10), title, fill='white', font=font)
    
    return image


def compare_models(detr_model, yolo_model, processor, val_images, img_id_to_anns, num_samples=None):    
    if num_samples is None:
        sample_images = val_images
    else:
        sample_images = random.sample(val_images, min(num_samples, len(val_images)))
    
    detr_metrics_list = []
    yolo_metrics_list = []
    detr_times = []
    yolo_times = []
    
    for img_info in tqdm(sample_images, desc="Processing images"):
        img_id = img_info['id']
        img_filename = img_info['file_name']
        img_path = IMAGE_ROOT / img_filename
        
        if not img_path.exists():
            print(f"Image not found: {img_path}")
            continue
        
        gt_anns = img_id_to_anns.get(img_id, [])
        
        orig_image = Image.open(img_path).convert('RGB')
        orig_w, orig_h = orig_image.size
        
        scale = MAX_IMAGE_SIZE / max(orig_w, orig_h)
        display_w = int(orig_w * scale)
        display_h = int(orig_h * scale)
        display_image = orig_image.resize((display_w, display_h), Image.BILINEAR)
        
        # --- DETR Predictions ---
        img_tensor, _, _, _ = preprocess_for_detr(img_path, processor, MAX_IMAGE_SIZE)
        detr_boxes, detr_labels, detr_scores, detr_time = predict_detr(detr_model, img_tensor, DEVICE)
        detr_times.append(detr_time)
        
        # --- YOLO Predictions ---
        yolo_boxes, yolo_labels, yolo_scores, yolo_time = predict_yolo(yolo_model, str(img_path))
        yolo_times.append(yolo_time)
        
        gt_boxes = []
        gt_labels = []
        for ann in gt_anns:
            x, y, w, h = ann['bbox']
            cx = (x + w/2) / orig_w
            cy = (y + h/2) / orig_h
            bw = w / orig_w
            bh = h / orig_h
            gt_boxes.append([cx, cy, bw, bh])
            gt_labels.append(ann['category_id'] - 1)
        
        gt_boxes = np.array(gt_boxes) if gt_boxes else np.zeros((0, 4))
        gt_labels = np.array(gt_labels) if gt_labels else np.array([])
        gt_scores = np.ones(len(gt_boxes))
        
        # Calculate metrics
        detr_metrics = calculate_metrics(detr_boxes, gt_boxes, IOU_THRESHOLD)
        yolo_metrics = calculate_metrics(yolo_boxes, gt_boxes, IOU_THRESHOLD)
        
        detr_metrics_list.append(detr_metrics)
        yolo_metrics_list.append(yolo_metrics)
        
        img_gt = display_image.copy()
        img_detr = display_image.copy()
        img_yolo = display_image.copy()
        
        if len(gt_boxes) > 0:
            img_gt = draw_boxes(img_gt, gt_boxes, gt_labels, gt_scores, 
                               (display_w, display_h), title=f"Ground Truth ({len(gt_boxes)})")
        
        if len(detr_boxes) > 0:
            detr_title = f"DETR ({len(detr_boxes)}) | P:{detr_metrics['precision']:.2f} R:{detr_metrics['recall']:.2f} F1:{detr_metrics['f1']:.2f}"
            img_detr = draw_boxes(img_detr, detr_boxes, detr_labels, detr_scores, 
                                 (display_w, display_h), title=detr_title)
        
        if len(yolo_boxes) > 0:
            yolo_title = f"YOLOv8 ({len(yolo_boxes)}) | P:{yolo_metrics['precision']:.2f} R:{yolo_metrics['recall']:.2f} F1:{yolo_metrics['f1']:.2f}"
            img_yolo = draw_boxes(img_yolo, yolo_boxes, yolo_labels, yolo_scores, 
                                 (display_w, display_h), title=yolo_title)
        
        combined_width = display_w * 3 + 40
        combined_height = display_h + 80
        combined = Image.new('RGB', (combined_width, combined_height), color='white')
        
        draw = ImageDraw.Draw(combined)
        try:
            title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
            metric_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
        except:
            title_font = ImageFont.load_default()
            metric_font = ImageFont.load_default()
        
        title_text = f"{img_filename} | GT: {len(gt_boxes)} | DETR: {len(detr_boxes)} ({detr_time*1000:.1f}ms) | YOLO: {len(yolo_boxes)} ({yolo_time*1000:.1f}ms)"
        draw.text((10, 10), title_text, fill='black', font=title_font)
        
        # Add metrics row
        metrics_y = 35
        draw.text((10, metrics_y), "Ground Truth", fill='blue', font=title_font)
        
        detr_metrics_text = f"DETR | P: {detr_metrics['precision']:.3f} | R: {detr_metrics['recall']:.3f} | F1: {detr_metrics['f1']:.3f} | Time: {detr_time*1000:.1f}ms"
        draw.text((display_w + 20, metrics_y), detr_metrics_text, fill='darkgreen', font=metric_font)
        
        yolo_metrics_text = f"YOLO | P: {yolo_metrics['precision']:.3f} | R: {yolo_metrics['recall']:.3f} | F1: {yolo_metrics['f1']:.3f} | Time: {yolo_time*1000:.1f}ms"
        draw.text((display_w * 2 + 30, metrics_y), yolo_metrics_text, fill='darkblue', font=metric_font)
        
        combined.paste(img_gt, (10, 60))
        combined.paste(img_detr, (display_w + 20, 60))
        combined.paste(img_yolo, (display_w * 2 + 30, 60))
        
        output_path = OUTPUT_DIR / f"{img_filename.replace('.jpg', '_comparison.jpg').replace('.bmp', '_comparison.jpg')}"
        combined.save(output_path, quality=95)
    
    def avg_metrics(metrics_list):
        if not metrics_list:
            return None
        return {
            'precision': np.mean([m['precision'] for m in metrics_list]),
            'recall': np.mean([m['recall'] for m in metrics_list]),
            'f1': np.mean([m['f1'] for m in metrics_list]),
            'accuracy': np.mean([m['accuracy'] for m in metrics_list]),
            'total_tp': sum([m['tp'] for m in metrics_list]),
            'total_fp': sum([m['fp'] for m in metrics_list]),
            'total_fn': sum([m['fn'] for m in metrics_list])
        }
    
    detr_avg = avg_metrics(detr_metrics_list)
    yolo_avg = avg_metrics(yolo_metrics_list)
    
    # Calculate average inference times
    detr_avg_time = np.mean(detr_times) if detr_times else 0
    yolo_avg_time = np.mean(yolo_times) if yolo_times else 0
    
    # Print summary
    print(f"Total of  {len(sample_images)} images:")
    print(f"\nDeformable DETR:")
    print(f"Precision:       {detr_avg['precision']:.4f}")
    print(f"Recall:          {detr_avg['recall']:.4f}")
    print(f"F1 Score:        {detr_avg['f1']:.4f}")
    print(f"Accuracy:        {detr_avg['accuracy']:.4f}")
    print(f"Inference Time:  {detr_avg_time*1000:.2f} ms/image")
    print(f"TP/FP/FN:        {detr_avg['total_tp']}/{detr_avg['total_fp']}/{detr_avg['total_fn']}")
    
    print(f"\nYOLOv8:")
    print(f"Precision:       {yolo_avg['precision']:.4f}")
    print(f"Recall:          {yolo_avg['recall']:.4f}")
    print(f"F1 Score:        {yolo_avg['f1']:.4f}")
    print(f"Accuracy:        {yolo_avg['accuracy']:.4f}")
    print(f"Inference Time:  {yolo_avg_time*1000:.2f} ms/image")
    print(f"TP/FP/FN:        {yolo_avg['total_tp']}/{yolo_avg['total_fp']}/{yolo_avg['total_fn']}")
    
    print(f"\nSpeed Comparison:")
    print(f"YOLO is {detr_avg_time/yolo_avg_time:.2f}x faster than DETR")
    
    # Save metrics
    metrics_summary = {
        'num_images': len(sample_images),
        'conf_threshold': CONF_THRESHOLD,
        'iou_threshold': IOU_THRESHOLD,
        'detr_metrics': detr_avg,
        'yolo_metrics': yolo_avg,
        'detr_avg_inference_time_ms': detr_avg_time * 1000,
        'yolo_avg_inference_time_ms': yolo_avg_time * 1000,
        'speed_ratio': detr_avg_time / yolo_avg_time if yolo_avg_time > 0 else 0,
        'per_image_metrics': {
            'detr': detr_metrics_list,
            'yolo': yolo_metrics_list
        }
    }
    
    metrics_file = OUTPUT_DIR / "comparison_metrics.json"
    with open(metrics_file, 'w') as f:
        json.dump(metrics_summary, f, indent=2)
    
    print(f"   Total images: {len(sample_images)}")



def main():
    if not DETR_MODEL_PATH.exists():
        print(f"DETR model not found: {DETR_MODEL_PATH}")
        return
    
    if not YOLO_MODEL_PATH.exists():
        print(f"YOLO model not found: {YOLO_MODEL_PATH}")
        return

    
    processor = AutoImageProcessor.from_pretrained(DETR_MODEL_NAME)
    detr_model = AutoModelForObjectDetection.from_pretrained(
        DETR_MODEL_NAME, num_labels=NUM_CLASSES, ignore_mismatched_sizes=True
    )
    detr_model.load_state_dict(torch.load(DETR_MODEL_PATH, map_location=DEVICE))
    detr_model.to(DEVICE)
    detr_model.eval()

    
    yolo_model = YOLO(YOLO_MODEL_PATH)
    
    val_images, img_id_to_anns = load_val_data()
    
    # Compare models on validation images
    compare_models(detr_model, yolo_model, processor, val_images, img_id_to_anns, num_samples=None)


if __name__ == "__main__":
    main()
