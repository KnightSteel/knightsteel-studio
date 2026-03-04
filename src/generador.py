import torch
from diffusers import WanPipeline
import os
from config import VAE_PATH, T5_PATH


class GeneradorKnightSteel:  # <-- TIENE QUE SER EXACTAMENTE ASÍ
    def __init__(self, modelo_path):
        print(f"\n🔥 Cargando modelo: {os.path.basename(modelo_path)}")

        self.pipe = WanPipeline.from_pretrained(
            modelo_path,
            vae=VAE_PATH,
            text_encoder=T5_PATH,
            torch_dtype=torch.bfloat16,
            device_map="balanced",
        )
        self.loras_activos = {}

    def cargar_lora(self, lora_path, peso=1.0):
        if lora_path and os.path.exists(lora_path):
            nombre_lora = os.path.basename(lora_path)
            self.pipe.load_lora_weights(lora_path, adapter_name=nombre_lora)
            self.pipe.set_adapters([nombre_lora], [peso])
            self.loras_activos[nombre_lora] = peso
            print(f"✅ LoRA cargado: {nombre_lora} (peso: {peso})")

    def generar(
        self,
        prompt,
        negativo="",
        frames=81,
        width=480,
        height=848,
        steps=4,
        cfg=1.0,
        imagen_inicio=None,
        lora_path=None,
        lora_peso=1.0,
    ):

        if lora_path:
            self.cargar_lora(lora_path, lora_peso)

        print(f"🎬 Generando {frames} frames...")

        kwargs = {
            "prompt": prompt,
            "negative_prompt": negativo,
            "num_frames": frames,
            "width": width,
            "height": height,
            "num_inference_steps": steps,
            "guidance_scale": cfg,
        }

        if imagen_inicio is not None:
            kwargs["image"] = imagen_inicio
            print("📸 Modo Image-to-Video activado")

        with torch.no_grad():
            video = self.pipe(**kwargs).frames[0]

        return video
