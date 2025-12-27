import json
from pathlib import Path
from tqdm import tqdm

DATASET_ROOT = Path("/home/kaan/Projects/ML-YL/ShipRSImageNet_V1/ShipRSImageNet_V1")
COCO_DIR = DATASET_ROOT / "COCO_Format"
IMAGE_DIR = DATASET_ROOT / "VOC_Format" / "JPEGImages"
OUTPUT_DIR = Path("/home/kaan/Projects/ML-YL/ship-detection-yolo-vs-transformer/data/yolo_format")

LEVEL = 1

def convert_bbox_coco_to_yolo(img_width, img_height, bbox):
    x, y, w, h = bbox
    
    # Calculate center
    x_center = x + w / 2
    y_center = y + h / 2
    
    # Normalize
    x_center /= img_width
    y_center /= img_height
    w /= img_width
    h /= img_height
    
    return x_center, y_center, w, h

def process_split(split_name):
    json_file = COCO_DIR / f"ShipRSImageNet_bbox_{split_name}_level_{LEVEL}.json"
    
    if not json_file.exists():
        print(f"File not found: {json_file}")
        return
    
    with open(json_file, 'r') as f:
        coco_data = json.load(f)
    
    split_dir = OUTPUT_DIR / split_name
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
    
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    images = {img['id']: img for img in coco_data['images']}
    
    annotations_by_image = {}
    for ann in coco_data['annotations']:
        img_id = ann['image_id']
        if img_id not in annotations_by_image:
            annotations_by_image[img_id] = []
        annotations_by_image[img_id].append(ann)
    
    processed = 0
    skipped = 0
    
    for img_id, img_info in tqdm(images.items(), desc=f"Converting {split_name}"):
        img_filename = img_info['file_name']
        img_width = img_info['width']
        img_height = img_info['height']
        
        src_img = IMAGE_DIR / img_filename
        
        if not src_img.exists():
            skipped += 1
            continue
        
        dst_img = images_dir / img_filename
        if not dst_img.exists():
            dst_img.symlink_to(src_img.absolute())
        
        anns = annotations_by_image.get(img_id, [])
        
        label_filename = Path(img_filename).stem + '.txt'
        label_file = labels_dir / label_filename
        
        with open(label_file, 'w') as f:
            for ann in anns:
                category_id = ann['category_id']
                bbox = ann['bbox']
                
                x_center, y_center, w, h = convert_bbox_coco_to_yolo(
                    img_width, img_height, bbox
                )
                
                yolo_class_id = category_id - 1
                
                f.write(f"{yolo_class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")
        
        processed += 1
    
    print(f"{split_name}: Processed {processed} images, skipped {skipped}")
    
    split_txt = OUTPUT_DIR / f"{split_name}.txt"
    with open(split_txt, 'w') as f:
        for img_file in sorted(images_dir.glob('*.bmp')):
            f.write(f"{img_file.absolute()}\n")
    
    print(f"Created {split_txt}")

def create_yaml_config():    
    train_json = COCO_DIR / f"ShipRSImageNet_bbox_train_level_{LEVEL}.json"
    with open(train_json, 'r') as f:
        data = json.load(f)
    
    categories = {cat['id']: cat['name'] for cat in data['categories']}
    
    yaml_content = f"""
path: {OUTPUT_DIR.absolute()}

train: train/images
val: val/images

nc: {len(categories)}

names:
"""
    for cat_id in sorted(categories.keys()):
        yolo_class_id = cat_id - 1
        yaml_content += f"  {yolo_class_id}: {categories[cat_id]}\n"
    
    yaml_file = OUTPUT_DIR / "dataset.yaml"
    with open(yaml_file, 'w') as f:
        f.write(yaml_content)
    
    print(f"\nCreated YAML config: {yaml_file}")
    return yaml_file

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    process_split("train")
    process_split("val")
    
    yaml_file = create_yaml_config()
    
    print("\nConversion completed!")
    print(f"\nOutput directory: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
