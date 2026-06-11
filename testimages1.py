import cv2
import numpy as np
import matplotlib.pyplot as plt
from gfpgan import GFPGANer
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# Load GFPGAN model
gfpganer = GFPGANer(
    model_path='GFPGANCleanv1-NoCE-C2.pth',
    upscale=2,  # can also use 1 if you want same size output
    arch='clean',
    channel_multiplier=2,
    bg_upsampler=None
)

# Input image
input_path = "images.jpeg"
input_img = cv2.imread(input_path, cv2.IMREAD_COLOR)

# Enhance image
_, _, restored_img = gfpganer.enhance(
    input_img,
    has_aligned=False,
    only_center_face=False,
    paste_back=True
)

# Save restored image
cv2.imwrite("restored.png", restored_img)

# ---- Resize restored to input size for fair comparison ----
restored_resized = cv2.resize(restored_img, (input_img.shape[1], input_img.shape[0]))

# ---- Compare with PSNR and SSIM ----
input_gray = cv2.cvtColor(input_img, cv2.COLOR_BGR2GRAY)
restored_gray = cv2.cvtColor(restored_resized, cv2.COLOR_BGR2GRAY)

psnr_val = psnr(input_gray, restored_gray, data_range=255)
ssim_val = ssim(input_gray, restored_gray, data_range=255)

print(f"PSNR: {psnr_val:.2f} dB")
print(f"SSIM: {ssim_val:.4f}")

# ---- Show side by side ----
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.title("Original Blurred Image")
plt.imshow(cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title(f"Restored Image\nPSNR: {psnr_val:.2f} dB | SSIM: {ssim_val:.4f}")
plt.imshow(cv2.cvtColor(restored_resized, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.show()
