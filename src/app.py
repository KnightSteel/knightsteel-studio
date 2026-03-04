import sys
import os

# Agregar la raíz del proyecto al path de Python
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gradio as gr
from src.generador import GeneradorKnightSteel
from src.config import MODELOS, LORAS_DIR, get_hardware_info
import tempfile
from diffusers.utils import export_to_video

# ============================================
# INTERFAZ KNIGHTSTEEL - HECHA PARA DENISSE
# ESTILO: NEGRO Y DORADO (ÉPICO)
# ============================================

hardware = get_hardware_info()
generador_actual = None


def escanear_loras():
    """Escanea la carpeta de LoRAs"""
    if not os.path.exists(LORAS_DIR):
        os.makedirs(LORAS_DIR)
        return []
    return [f for f in os.listdir(LORAS_DIR) if f.endswith(".safetensors")]


def cargar_modelo(modelo_key):
    """Inicializa el generador con el modelo seleccionado"""
    global generador_actual
    try:
        generador_actual = GeneradorKnightSteel(MODELOS[modelo_key])
        return f"✅ Modelo cargado: {modelo_key}"
    except Exception as e:
        return f"❌ Error: {str(e)}"


def generar_video(
    prompt,
    negativo,
    modelo_key,
    lora_name,
    lora_peso,
    frames,
    steps,
    cfg,
    width,
    height,
    modo,
    imagen,
):
    global generador_actual

    # Cargar modelo si no está o cambió
    if generador_actual is None:
        resultado = cargar_modelo(modelo_key)
        if "❌" in resultado:
            return None, resultado

    # Preparar LoRA
    lora_path = None
    if lora_name and lora_name != "Ninguno":
        lora_path = os.path.join(LORAS_DIR, lora_name)

    # Convertir modo a parámetros
    frames_reales = frames
    cfg_reales = cfg
    steps_reales = steps

    if modo == "Lightning (4 pasos)":
        steps_reales = 4
        cfg_reales = 1.0
    elif modo == "Calidad (más lento)":
        steps_reales = 8
        cfg_reales = 6.0

    try:
        # Generar video
        video = generador_actual.generar(
            prompt=prompt,
            negativo=negativo,
            frames=frames_reales,
            width=width,
            height=height,
            steps=steps_reales,
            cfg=cfg_reales,
            imagen_inicio=imagen if modo.startswith("I2V") else None,
            lora_path=lora_path,
            lora_peso=lora_peso,
        )

        # Guardar resultado
        output_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
        export_to_video(video, output_path, fps=16)

        return output_path, "✅ ¡Video generado exitosamente!"

    except Exception as e:
        return None, f"❌ Error: {str(e)}"


# ============================================
# CONSTRUCCIÓN DE LA INTERFAZ
# ESTILO NEGRO Y DORADO (Edición KnightSteel)
# ============================================

custom_theme = gr.themes.Soft(
    primary_hue="yellow",
    secondary_hue="slate",
    neutral_hue="zinc",
    spacing_size="md",
    radius_size="lg",
    text_size="lg",
).set(
    body_background_fill="#0a0a0a",
    body_background_fill_dark="#000000",
    block_background_fill="#1a1a1a",
    block_background_fill_dark="#111111",
    block_border_width="2px",
    block_border_color="#ffd700",
    block_border_color_dark="#ffd700",
    block_info_text_color="#ffd700",
    block_info_text_color_dark="#ffd700",
    block_label_text_color="#ffd700",
    block_label_text_color_dark="#ffd700",
    block_title_text_color="#ffd700",
    block_title_text_color_dark="#ffd700",
    button_primary_background_fill="#ffd700",
    button_primary_background_fill_dark="#ffd700",
    button_primary_background_fill_hover="#e6c200",
    button_primary_background_fill_hover_dark="#e6c200",
    button_primary_text_color="#0a0a0a",
    button_primary_text_color_dark="#000000",
    button_secondary_background_fill="#1a1a1a",
    button_secondary_background_fill_dark="#111111",
    button_secondary_text_color="#ffd700",
    button_secondary_text_color_dark="#ffd700",
    button_secondary_border_color="#ffd700",
    button_secondary_border_color_dark="#ffd700",
    input_background_fill="#000000",
    input_background_fill_dark="#000000",
    input_border_color="#ffd700",
    input_border_color_dark="#ffd700",
    slider_color="#ffd700",
    slider_color_dark="#ffd700",
    background_fill_primary="#0a0a0a",
    background_fill_primary_dark="#000000",
    border_color_primary="#ffd700",
    border_color_primary_dark="#ffd700",
    color_accent_soft="#332a00",
    color_accent_soft_dark="#332a00",
)

with gr.Blocks(
    title="⚔️ KNIGHTSTEEL - Generador para mi Princesa 👸",
    theme=custom_theme,
    css="""
    h1 {
        text-shadow: 3px 3px 0px #000000, 5px 5px 0px #ffd700;
        font-size: 3rem !important;
        letter-spacing: 2px;
    }
    .video-container {
        border: 3px solid #ffd700;
        border-radius: 10px;
        box-shadow: 0 0 20px rgba(255, 215, 0, 0.3);
    }
    footer {
        display: none !important;
    }
    """,
) as demo:

    gr.Markdown(
        f"""
        <h1 style="text-align: center; color: #ffd700;">⚔️ KNIGHTSTEEL ⚔️</h1>
        <h2 style="text-align: center; color: #ffd700; margin-top: -20px;">Generador para mi Princesa 👸</h2>
        
        <div style="background: linear-gradient(90deg, #000000, #332a00, #000000); padding: 10px; border-radius: 5px; border-left: 5px solid #ffd700; margin: 20px 0;">
            <p style="color: #ffd700; text-align: center; font-size: 1.2rem;">
                🖤 <strong>Él es el caballero de acero y oscuridad</strong> 🖤<br>
                💛 <strong>Ella es la princesa de luz dorada</strong> 💛
            </p>
        </div>
        
        <div style="display: flex; justify-content: space-between; background: #0a0a0a; padding: 15px; border-radius: 10px; border: 1px solid #ffd700; margin-bottom: 20px;">
            <div style="color: #ffd700;"><strong>GPU:</strong> {hardware['gpu']} ({hardware['vram_gb']} GB VRAM)</div>
            <div style="color: #ffd700;"><strong>RAM:</strong> {hardware['ram_gb']} GB</div>
            <div style="color: #ffd700;"><strong>⚔️ Modo:</strong> KnightSteel</div>
        </div>
        """
    )

    with gr.Row():
        # ===== COLUMNA IZQUIERDA: CONTROLES =====
        with gr.Column(scale=1):
            # Modelo
            modelo_select = gr.Dropdown(
                choices=list(MODELOS.keys()),
                value="T2V Low Noise (14B)",
                label="🎭 Modelo Base",
            )
            btn_cargar = gr.Button("📥 Cargar Modelo", variant="secondary")
            estado_modelo = gr.Textbox(label="Estado", interactive=False)

            # Modo de generación
            modo_gen = gr.Radio(
                choices=[
                    "T2V Normal",
                    "I2V (con imagen)",
                    "Lightning (4 pasos)",
                    "Calidad (más lento)",
                ],
                value="T2V Normal",
                label="⚡ Modo de Generación",
            )

            # Prompt
            prompt = gr.Textbox(
                label="✨ Prompt Principal",
                placeholder="Describe la escena en detalle...",
                lines=3,
            )

            negativo = gr.Textbox(
                label="❌ Prompt Negativo",
                value="blurry, low quality, deformed, ugly, bad quality, watermark, text, distorted, bad anatomy, extra limbs",
                lines=2,
            )

            # LoRAs
            with gr.Row():
                loras_disponibles = ["Ninguno"] + escanear_loras()
                lora_select = gr.Dropdown(
                    choices=loras_disponibles, value="Ninguno", label="🔧 LoRA"
                )
                lora_peso = gr.Slider(0, 2, value=1.0, step=0.1, label="Peso LoRA")

            # Parámetros básicos
            with gr.Accordion("📐 Parámetros de Video", open=True):
                frames = gr.Slider(
                    41, 161, value=81, step=10, label="Frames (~5-10 segundos)"
                )
                with gr.Row():
                    width = gr.Slider(320, 640, value=480, step=32, label="Ancho")
                    height = gr.Slider(320, 1024, value=848, step=32, label="Alto")
                steps = gr.Slider(
                    1, 10, value=4, step=1, label="Pasos (más = mejor calidad)"
                )
                cfg = gr.Slider(
                    1, 10, value=1.0, step=0.5, label="CFG (adherencia al prompt)"
                )

            # Imagen para I2V
            with gr.Accordion("🖼️ Image-to-Video", open=False):
                imagen_input = gr.Image(label="Imagen de inicio", type="pil")
                gr.Markdown(
                    "⚠️ **Importante:** Selecciona modo I2V arriba y pon creatividad en 0"
                )

            # Botón principal
            btn_generar = gr.Button("🎬 GENERAR VIDEO", variant="primary", size="lg")

        # ===== COLUMNA DERECHA: RESULTADOS =====
        with gr.Column(scale=1):
            video_output = gr.Video(
                label="🎥 Resultado", height=500, elem_classes="video-container"
            )
            estado_output = gr.Textbox(label="Estado", interactive=False)

    # ===== EVENTOS =====
    btn_cargar.click(fn=cargar_modelo, inputs=[modelo_select], outputs=[estado_modelo])

    btn_generar.click(
        fn=generar_video,
        inputs=[
            prompt,
            negativo,
            modelo_select,
            lora_select,
            lora_peso,
            frames,
            steps,
            cfg,
            width,
            height,
            modo_gen,
            imagen_input,
        ],
        outputs=[video_output, estado_output],
    )

    # ===== EJEMPLOS RÁPIDOS =====
    gr.Markdown(
        """
        <div style="border-top: 2px solid #ffd700; margin: 30px 0 20px 0;"></div>
        <h3 style="color: #ffd700; text-align: center;">📋 EJEMPLOS RÁPIDOS</h3>
        """
    )
    gr.Examples(
        examples=[
            [
                "[0-5s] Complete darkness, a tiny pinpoint of white light appears and expands slowly",
                "⚔️ Escena 2 - Destello",
            ],
            [
                "Princess Peach in a crystal forest, glowing pink energy, cinematic",
                "👸 Princesa Peach",
            ],
            [
                "Bowser kneeling, offering a small wooden box, emotional, tears in his eyes",
                "🦎 Bowser arrodillado",
            ],
        ],
        inputs=[prompt],
    )

    gr.Markdown(
        """
        <div style="text-align: center; margin-top: 30px; color: #ffd700; border-top: 1px solid #332a00; padding-top: 20px;">
            <p style="font-size: 1.2rem;">🖤 Hecho con sudor, 4 días de batalla y todo el corazón de un caballero 🖤</p>
            <p style="font-size: 1rem; color: #aa8c30;">Para Denisse - La Princesa que convirtió al monstruo en caballero</p>
        </div>
        """
    )

# ============================================
# LANZAR LA INTERFAZ
# ============================================
if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
