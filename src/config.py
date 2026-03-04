import os

# === CONFIGURACIÓN DE RUTAS ===
BASE_PATH = "C:/IA_Generativa/ComfyUI/models"

# Modelos Wan2.2
MODELOS = {
    "T2V Low Noise (14B)": os.path.join(
        BASE_PATH, "diffusion_models/wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors"
    ),
    "T2V High Noise (14B)": os.path.join(
        BASE_PATH, "diffusion_models/wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors"
    ),
    "I2V Low Noise (14B)": os.path.join(
        BASE_PATH, "diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"
    ),
    "I2V High Noise (14B)": os.path.join(
        BASE_PATH, "diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
    ),
}

# VAE y Text Encoder
VAE_PATH = os.path.join(BASE_PATH, "vae/wan_2.1_vae.safetensors")
T5_PATH = os.path.join(
    BASE_PATH, "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"
)

# LoRAs (escanea automáticamente)
LORAS_DIR = "loras"

# === DETECCIÓN DE HARDWARE ===
import torch
import psutil


def get_hardware_info():
    """Detecta GPU y RAM disponible"""
    gpu_name = "No GPU"
    vram_gb = 0
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)

    ram_gb = psutil.virtual_memory().total / (1024**3)

    return {"gpu": gpu_name, "vram_gb": round(vram_gb, 1), "ram_gb": round(ram_gb, 1)}
