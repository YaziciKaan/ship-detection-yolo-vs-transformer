from ultralytics import YOLO
from pathlib import Path
import json
import numpy as np

# Paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
CONFIG_PATH = PROJECT_ROOT / "data" / "yolo_format" / "dataset.yaml"
RESULTS_DIR = PROJECT_ROOT / "results" / "yolov8" / "cross_validation"

K_FOLDS = 3
EPOCHS = 150
BATCH_SIZE = 16
IMG_SIZE = 640
MODEL_SIZE = "yolov8m"

AUGMENTATION = {
    'hsv_h': 0.015,
    'hsv_s': 0.7,
    'hsv_v': 0.4,
    'degrees': 15,
    'translate': 0.1,
    'scale': 0.2,
    'flipud': 0.5,
    'fliplr': 0.5,
    'mosaic': 1.0,
    'mixup': 0.1,
}

def manual_kfold_cv():
    from sklearn.model_selection import KFold
    import shutil
    
    train_images_dir = PROJECT_ROOT / "data" / "yolo_format" / "train" / "images"
    train_labels_dir = PROJECT_ROOT / "data" / "yolo_format" / "train" / "labels"
    val_images_dir = PROJECT_ROOT / "data" / "yolo_format" / "val" / "images"
    val_labels_dir = PROJECT_ROOT / "data" / "yolo_format" / "val" / "labels"
    
    train_image_files = list(train_images_dir.glob("*.bmp"))
    val_image_files = list(val_images_dir.glob("*.bmp"))
    all_image_files = sorted(train_image_files + val_image_files)
    
    print(f"Total images: {len(all_image_files)} (train: {len(train_image_files)}, val: {len(val_image_files)})")
    
    # Prepare k-fold
    kfold = KFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
    
    fold_results = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(all_image_files), 1):
        print(f"Fold {fold}/{K_FOLDS}")
        print(f"Train samples: {len(train_idx)}")
        print(f"Val samples: {len(val_idx)}")
        
        fold_dir = PROJECT_ROOT / "data" / "yolo_format_cv" / f"fold_{fold}"
        
        if fold_dir.exists():
            shutil.rmtree(fold_dir)
        
        fold_train_img = fold_dir / "train" / "images"
        fold_train_lbl = fold_dir / "train" / "labels"
        fold_val_img = fold_dir / "val" / "images"
        fold_val_lbl = fold_dir / "val" / "labels"
        
        # Create directories
        for d in [fold_train_img, fold_train_lbl, fold_val_img, fold_val_lbl]:
            d.mkdir(parents=True, exist_ok=True)
        
        # Create symbolic links
        for idx in train_idx:
            img_file = all_image_files[idx]
            # Find label in either train or val labels directory
            lbl_file = img_file.parent.parent / "labels" / f"{img_file.stem}.txt"
            
            # Create symlink for image
            (fold_train_img / img_file.name).symlink_to(img_file.absolute())
            # Create symlink for label
            if lbl_file.exists():
                (fold_train_lbl / lbl_file.name).symlink_to(lbl_file.absolute())
        
        # Create symbolic links for val files
        for idx in val_idx:
            img_file = all_image_files[idx]
            # Find label in either train or val labels directory
            lbl_file = img_file.parent.parent / "labels" / f"{img_file.stem}.txt"
            
            # Create symlink for image
            (fold_val_img / img_file.name).symlink_to(img_file.absolute())
            # Create symlink for label
            if lbl_file.exists():
                (fold_val_lbl / lbl_file.name).symlink_to(lbl_file.absolute())
        
        # Create fold-specific YAML
        fold_yaml = fold_dir / "dataset.yaml"
        yaml_content = f"""# YOLOv8 Dataset - Fold {fold}/{K_FOLDS} - Level 1
path: {fold_dir.absolute()}
train: train/images
val: val/images
nc: 4
names:
  0: Other Ship
  1: Warship
  2: Merchant
  3: Dock
"""
        with open(fold_yaml, 'w') as f:
            f.write(yaml_content)
        
        print(f"\nTraining fold {fold}...")
        model = YOLO(f"{MODEL_SIZE}.pt")
        
        results = model.train(
            data=str(fold_yaml),
            epochs=EPOCHS,
            batch=BATCH_SIZE,
            imgsz=IMG_SIZE,
            project=str(RESULTS_DIR),
            name=f"fold_{fold}",
            optimizer="AdamW",
            lr0=0.001,
            lrf=0.01,
            warmup_epochs=3,
            **AUGMENTATION,
            patience=25,
            save=True,
            save_period=-1,
            cache=False,
            device=0,
            workers=4,
            val=True,
            plots=True,
            verbose=False,
            seed=42,
        )
        
        # Get validation metrics
        metrics = model.val()
        
        fold_result = {
            'fold': fold,
            'mAP50': float(metrics.box.map50),
            'mAP50-95': float(metrics.box.map),
            'precision': float(metrics.box.mp),
            'recall': float(metrics.box.mr),
        }
        
        fold_results.append(fold_result)
        
        print(f"\nFold {fold} Results:")
        print(f"mAP50: {fold_result['mAP50']:.4f}")
        print(f"mAP50-95: {fold_result['mAP50-95']:.4f}")
        print(f"Precision: {fold_result['precision']:.4f}")
        print(f"Recall: {fold_result['recall']:.4f}")
        
        # Clean up fold symlinks after training to save space
        shutil.rmtree(fold_dir)
    
    print("CROSS VALIDATION RESULTS")

    
    for metric in ['mAP50', 'mAP50-95', 'precision', 'recall']:
        values = [r[metric] for r in fold_results]
        mean_val = np.mean(values)
        std_val = np.std(values)
        
        print(f"\n{metric}:")
        print(f"Mean: {mean_val:.4f} ± {std_val:.4f}")
        print(f"Min:  {min(values):.4f}")
        print(f"Max:  {max(values):.4f}")
        print(f"All:  {[f'{v:.4f}' for v in values]}")
    
    # Save results to JSON
    results_file = RESULTS_DIR / "cv_results.json"
    with open(results_file, 'w') as f:
        json.dump({
            'k_folds': K_FOLDS,
            'epochs_per_fold': EPOCHS,
            'model': MODEL_SIZE,
            'fold_results': fold_results,
            'summary': {
                'mAP50': {
                    'mean': float(np.mean([r['mAP50'] for r in fold_results])),
                    'std': float(np.std([r['mAP50'] for r in fold_results])),
                },
                'mAP50-95': {
                    'mean': float(np.mean([r['mAP50-95'] for r in fold_results])),
                    'std': float(np.std([r['mAP50-95'] for r in fold_results])),
                },
            }
        }, f, indent=2)
    
    print(f"\nResults saved to: {results_file}")
    
    return fold_results

if __name__ == "__main__":
    print("YOLOv8 Cross Validation")
    results = manual_kfold_cv()
