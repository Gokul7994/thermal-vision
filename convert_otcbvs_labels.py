import os

# --- Paths ---
dataset_path = r"C:/GOK/thermal-vision/data/OTCBVS"
images_path = os.path.join(dataset_path, "images")
labels_path = os.path.join(dataset_path, "labels")

# Create label folders if missing
for sub in ["train", "val"]:
    os.makedirs(os.path.join(labels_path, sub), exist_ok=True)

def convert_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h):
    """Convert bounding boxes to YOLO normalized format"""
    x_center = (xmin + xmax) / (2 * img_w)
    y_center = (ymin + ymax) / (2 * img_h)
    width = (xmax - xmin) / img_w
    height = (ymax - ymin) / img_h
    return x_center, y_center, width, height

# Example ground truth file path
gt_folder = os.path.join(dataset_path, "ground_truth")

for subset in ["train", "val"]:
    img_folder = os.path.join(images_path, subset)
    label_folder = os.path.join(labels_path, subset)

    for img_name in os.listdir(img_folder):
        if img_name.lower().endswith(".bmp"):
            img_id = os.path.splitext(img_name)[0]
            gt_file = os.path.join(gt_folder, f"{img_id}.txt")
            label_file = os.path.join(label_folder, f"{img_id}.txt")

            if not os.path.exists(gt_file):
                continue

            with open(gt_file, "r") as f:
                lines = f.readlines()

            with open(label_file, "w") as f_out:
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 4:
                        xmin, ymin, xmax, ymax = map(float, parts[:4])
                        img_w, img_h = 320, 240  # change if your images differ
                        x, y, w, h = convert_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h)
                        f_out.write(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

print("✅ Conversion done! YOLO labels are ready.")
