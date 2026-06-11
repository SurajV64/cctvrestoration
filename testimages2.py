import cv2
import matplotlib.pyplot as plt
import numpy as np
from gfpgan import GFPGANer
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer
from skimage import exposure

# -------------------------------
# Quality Enhancement Function
# -------------------------------
def enhance_quality(img):
    """
    Enhance image quality: sharpness, denoise, brightness/contrast
    """
    if img.dtype != np.uint8:
        img = (img * 255).clip(0, 255).astype(np.uint8)

    # 1. Sharpening filter
    kernel = np.array([[0, -1, 0],
                       [-1, 5,-1],
                       [0, -1, 0]])
    sharpened = cv2.filter2D(img, -1, kernel)

    # 2. Denoise (bilateral filter preserves edges)
    denoised = cv2.bilateralFilter(sharpened, d=9, sigmaColor=75, sigmaSpace=75)

    # 3. Histogram equalization for contrast improvement
    if len(denoised.shape) == 3 and denoised.shape[2] == 3:
        img_yuv = cv2.cvtColor(denoised, cv2.COLOR_BGR2YUV)
        img_yuv[:,:,0] = cv2.equalizeHist(img_yuv[:,:,0])
        result = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)
    else:
        result = cv2.equalizeHist(denoised)

    # 4. Gamma correction (<1 brighter, >1 darker)
    result = exposure.adjust_gamma(result, gamma=0.9)

    return result

# -------------------------------
# Load Real-ESRGAN (background enhancer)
# -------------------------------
bg_model = RRDBNet(
    num_in_ch=3,
    num_out_ch=3,
    num_feat=64,
    num_block=23,
    num_grow_ch=32,
    scale=2
)

bg_upsampler = RealESRGANer(
    scale=2,
    model_path='RealESRGAN_x2plus.pth',
    model=bg_model,
    tile=0,
    tile_pad=10,
    pre_pad=0,
    half=False   # <<< fixes reflection_pad2d error
)

# -------------------------------
# Load GFPGAN (face restorer)
# -------------------------------
gfpganer = GFPGANer(
    model_path='GFPGANv1.4.pth',
    upscale=2,
    arch='clean',
    channel_multiplier=2,
    bg_upsampler=bg_upsampler
)

# -------------------------------
# Input image
# -------------------------------
input_path = "images1.jpeg"
input_img = cv2.imread(input_path, cv2.IMREAD_COLOR)

# -------------------------------
# Enhance with GFPGAN + RealESRGAN
# -------------------------------
_, _, restored_img = gfpganer.enhance(
    input_img,
    has_aligned=False,
    only_center_face=False,
    paste_back=True
)

# Apply additional image quality enhancement
restored_img = enhance_quality(restored_img)

# Save output
cv2.imwrite("restored_final.png", restored_img)

# -------------------------------
# Show comparison
# -------------------------------
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.title("Original Blurred")
plt.imshow(cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title("Restored + Enhanced")
plt.imshow(cv2.cvtColor(restored_img, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.show()
