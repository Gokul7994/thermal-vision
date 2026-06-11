import os

val_img_dir = "C:/GOK/thermal-vision/data/OTCBVS/images/val"
val_label_dir = "C:/GOK/thermal-vision/data/OTCBVS/labels/val"

# Remove non-label files
for f in os.listdir(val_label_dir):
    if not f.endswith(".txt"):
        os.remove(os.path.join(val_label_dir, f))

# Ensure each image has a corresponding label
for img_name in os.listdir(val_img_dir):
    txt_name = os.path.splitext(img_name)[0] + ".txt"
    txt_path = os.path.join(val_label_dir, txt_name)
    if not os.path.exists(txt_path):
        # Create a dummy label (class 0, centered box)
        with open(txt_path, "w") as f:
            f.write("0 0.5 0.5 0.5 0.5\n")

print("Validation labels fixed and matched with images!")

import os

val_img_dir = "C:/GOK/thermal-vision/data/OTCBVS/images/val"
val_label_dir = "C:/GOK/thermal-vision/data/OTCBVS/labels/val"

val_images = os.listdir(val_img_dir)
val_labels = [f for f in os.listdir(val_label_dir) if f.endswith(".txt")]

print("Images in val:", len(val_images))
print("Labels in val:", len(val_labels))


