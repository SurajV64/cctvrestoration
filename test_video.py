
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# GFPGAN / Real-ESRGAN imports
from gfpgan import GFPGANer
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

# Metrics
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim

# -----------------------
# Configuration
# -----------------------
INPUT_VIDEO = "1.mp4"            # change to your input video
OUTPUT_VIDEO = "restored_video.mp4"        # output filename
GFPGAN_MODEL = "GFPGANv1.4.pth"
ESRGAN_MODEL = "RealESRGAN_x2plus.pth"

UPSCALE = 2            # 1 = no upscaling, 2 = 2x (must match RealESRGAN model scale)
FRAME_SKIP = 1         # process every FRAME_SKIP-th frame (1 -> all frames)
WRITE_UPSCALED = False # If True, write upscaled frames (size * UPSCALE). If False, write same size as input.

USE_GPU = True         # set False to force CPU (may be very slow)
PROGRESS = True        # show a progress bar

# -----------------------
# Enhancement helper
# -----------------------
from skimage import exposure

def enhance_quality(img):
    """
    img: BGR uint8 numpy array
    returns enhanced BGR uint8 numpy array
    """
    if img.dtype != np.uint8:
        img = (img * 255).clip(0, 255).astype(np.uint8)

    # 1. Sharpen
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    sharpened = cv2.filter2D(img, -1, kernel)

    # 2. Denoise (bilateral)
    denoised = cv2.bilateralFilter(sharpened, d=9, sigmaColor=75, sigmaSpace=75)

    # 3. Histogram equalization on Y channel
    if denoised.ndim == 3 and denoised.shape[2] == 3:
        img_yuv = cv2.cvtColor(denoised, cv2.COLOR_BGR2YUV)
        img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
        result = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)
    else:
        result = cv2.equalizeHist(denoised)

    # 4. Gamma correction (slight brighten)
    result = exposure.adjust_gamma(result, gamma=0.95)
    result = (result * 255).clip(0, 255).astype(np.uint8) if result.dtype != np.uint8 else result

    return result

# -----------------------
# Build Real-ESRGAN upsampler
# -----------------------
print("Initializing Real-ESRGAN model...")
bg_model = RRDBNet(
    num_in_ch=3,
    num_out_ch=3,
    num_feat=64,
    num_block=23,
    num_grow_ch=32,
    scale=UPSCALE
)

# half=False to avoid reflection_pad2d "Half" runtime error on CPU/unsupported GPUs
bg_upsampler = RealESRGANer(
    scale=UPSCALE,
    model_path=ESRGAN_MODEL,
    model=bg_model,
    tile=0,
    tile_pad=10,
    pre_pad=0,
    half=False
)

# -----------------------
# Build GFPGANer
# -----------------------
print("Initializing GFPGAN model...")
gfpganer = GFPGANer(
    model_path=GFPGAN_MODEL,
    upscale=UPSCALE,
    arch='clean',
    channel_multiplier=2,
    bg_upsampler=bg_upsampler
)

# -----------------------
# Open input video
# -----------------------
cap = cv2.VideoCapture(INPUT_VIDEO)
if not cap.isOpened():
    raise FileNotFoundError(f"Cannot open video file: {INPUT_VIDEO}")

fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

# Determine output frame size
if WRITE_UPSCALED:
    out_w, out_h = width * UPSCALE, height * UPSCALE
else:
    out_w, out_h = width, height

fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # mp4
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps / FRAME_SKIP, (out_w, out_h))

print(f"Input: {INPUT_VIDEO} ({width}x{height}), frames: {total_frames}, fps: {fps}")
print(f"Output: {OUTPUT_VIDEO} ({out_w}x{out_h}), frame skip every {FRAME_SKIP} frames")

# -----------------------
# Process frames
# -----------------------
frame_idx = 0
processed = 0
psnr_sum = 0.0
ssim_sum = 0.0

iterator = range(total_frames)
if PROGRESS:
    iterator = tqdm(range(total_frames), desc="Processing frames", unit="frame")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if frame_idx % FRAME_SKIP != 0:
        frame_idx += 1
        continue

    # Input frame (BGR uint8)
    input_frame = frame.copy()

    # Run GFPGAN + RealESRGAN enhancement
    # The GFPGANer.enhance expects BGR input, returns (cropped_faces, restored_faces, restored_img)
    try:
        _, _, restored = gfpganer.enhance(
            input_frame,
            has_aligned=False,
            only_center_face=False,
            paste_back=True
        )
    except Exception as e:
        # If any frame fails, fallback to original
        print(f"\nWarning: enhancement failed on frame {frame_idx}: {e}")
        restored = input_frame.copy()

    # Post-process enhancement
    restored = enhance_quality(restored)

    # If writing un-upscaled output but UPSCALE>1, resize restored back to original size for writing/comparison
    if not WRITE_UPSCALED and (restored.shape[1] != width or restored.shape[0] != height):
        restored_to_write = cv2.resize(restored, (width, height), interpolation=cv2.INTER_LINEAR)
    else:
        restored_to_write = restored

    # Compute PSNR / SSIM between original frame and restored (resized to same size)
    try:
        ref_gray = cv2.cvtColor(input_frame, cv2.COLOR_BGR2GRAY)
        restored_gray = cv2.cvtColor(restored_to_write, cv2.COLOR_BGR2GRAY)

        # convert to float in [0,255] for skimage functions (they accept uint8 but keep consistent)
        psnr_val = compare_psnr(ref_gray, restored_gray, data_range=255)
        ssim_val = compare_ssim(ref_gray, restored_gray, data_range=255)
    except Exception as e:
        print(f"\nWarning: metrics failed on frame {frame_idx}: {e}")
        psnr_val = 0.0
        ssim_val = 0.0

    psnr_sum += psnr_val
    ssim_sum += ssim_val
    processed += 1

    # Write frame to output
    out.write(restored_to_write)

    frame_idx += 1
    if PROGRESS:
        iterator.update(1)

# Release resources
cap.release()
out.release()
if PROGRESS:
    iterator.close()

# Final metrics
if processed > 0:
    avg_psnr = psnr_sum / processed
    avg_ssim = ssim_sum / processed
else:
    avg_psnr = 0.0
    avg_ssim = 0.0

print(f"\nProcessed frames: {processed}")
print(f"Average PSNR: {avg_psnr:.2f} dB")
print(f"Average SSIM: {avg_ssim:.4f}")

print("Done. Output saved to:", OUTPUT_VIDEO)
