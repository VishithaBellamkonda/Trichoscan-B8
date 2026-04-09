"""Quick test: does the analyse function work end-to-end?"""
import sys, os, traceback, warnings
sys.path.insert(0, "D:/hair")
os.chdir("D:/hair")

# Capture warnings
warnings.simplefilter("error")

try:
    import gradio as gr
    print("Testing theme creation...")
    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.indigo,
        secondary_hue=gr.themes.colors.purple,
        neutral_hue=gr.themes.colors.slate,
        font=gr.themes.GoogleFont("Inter"),
    ).set(
        body_background_fill="#0f0c29",
        body_text_color="#d9d9e6",
        block_background_fill="#141225",
        block_border_color="#1c1a38",
        block_label_text_color="#8a8a9f",
        block_title_text_color="#b3b3cc",
        input_background_fill="#16142e",
        input_border_color="#1e1c3a",
        button_primary_background_fill="#667eea",
        button_primary_text_color="#ffffff",
        border_color_primary="#3d4a7a",
    )
    print("Theme OK")
except Exception as e:
    print(f"Theme ERROR: {e}")
    traceback.print_exc()
