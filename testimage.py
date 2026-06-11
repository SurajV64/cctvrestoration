import cv2
import matplotlib.pyplot as plt
from gfpgan import GFPGANer

# ----------------------------
# Initialize GFPGAN
# ----------------------------
gfpganer = GFPGANer(
    model_path='GFPGANv1.3.pth',  # path to pretrained model
    upscale=1,
    arch='clean',
    channel_multiplier=2,
    bg_upsampler=None
)

# ----------------------------
# Load Input Image
# ----------------------------
input_path = 'koala.jpg'
output_path = 'restored_image.jpg'

input_img = cv2.imread(input_path)
input_img = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB)

# ----------------------------
# Enhance / Restore Image
# ----------------------------
cropped_faces, restored_faces, restored_img = gfpganer.enhance(
    input_img,
    has_aligned=False,
    only_center_face=False,
    paste_back=True
)

# ----------------------------
# Save Result
# ----------------------------
restored_img_bgr = cv2.cvtColor(restored_img, cv2.COLOR_RGB2BGR)
cv2.imwrite(output_path, restored_img_bgr)

print(f"✅ Image restored and saved to {output_path}")

# ----------------------------
# Show Input vs Restored
# ----------------------------
plt.figure(figsize=(12, 6))

# Original
plt.subplot(1, 2, 1)
plt.imshow(input_img)
plt.title("Original Image")
plt.axis("off")

# Restored
plt.subplot(1, 2, 2)
plt.imshow(restored_img)
plt.title("Restored Image (GFPGAN)")
plt.axis("off")

plt.show()
