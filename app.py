"""
app.py  –  Animated Gradio UI for Hair Analysis AI
"""
import sys, os
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
os.chdir(_HERE)

import gradio as gr
from predict import predict
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import io
import numpy as np

# ── Custom CSS ────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Animated gradient background ── */
.gradio-container {
    font-family: 'Inter', sans-serif !important;
    background: linear-gradient(-45deg, #0f0c29, #1a1a2e, #16213e, #0f0c29) !important;
    background-size: 400% 400% !important;
    animation: gradientShift 15s ease infinite !important;
    min-height: 100vh !important;
}

@keyframes gradientShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* ── Glassmorphism panels ── */
.gr-panel, .gr-box, .gr-form, .gr-input, .gr-padded {
    background: rgba(255,255,255,0.04) !important;
    backdrop-filter: blur(20px) !important;
    -webkit-backdrop-filter: blur(20px) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 16px !important;
}

/* ── Header animation ── */
.hero-title {
    text-align: center;
    padding: 30px 20px 10px;
    animation: fadeSlideDown 0.8s ease-out;
}
.hero-title h1 {
    font-size: 2.8em !important;
    font-weight: 800 !important;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 25%, #f093fb 50%, #4facfe 75%, #667eea 100%);
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    animation: shimmerText 4s linear infinite;
    margin-bottom: 8px !important;
    letter-spacing: -1px;
}
.hero-title p {
    color: rgba(255,255,255,0.55) !important;
    font-size: 1.05em;
    font-weight: 300;
    letter-spacing: 0.3px;
}

@keyframes shimmerText {
    0%   { background-position: 0% center; }
    100% { background-position: 200% center; }
}
@keyframes fadeSlideDown {
    from { opacity: 0; transform: translateY(-20px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ── Upload area ── */
.upload-area .gr-image {
    border: 2px dashed rgba(102,126,234,0.4) !important;
    border-radius: 16px !important;
    background: rgba(102,126,234,0.05) !important;
    transition: all 0.4s cubic-bezier(0.4,0,0.2,1) !important;
    min-height: 280px !important;
}
.upload-area .gr-image:hover {
    border-color: rgba(102,126,234,0.8) !important;
    background: rgba(102,126,234,0.1) !important;
    box-shadow: 0 0 30px rgba(102,126,234,0.15) !important;
    transform: scale(1.01);
}

/* ── Analyse button ── */
.analyse-btn button {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    border: none !important;
    border-radius: 14px !important;
    padding: 14px 36px !important;
    font-size: 1.1em !important;
    font-weight: 700 !important;
    letter-spacing: 0.5px !important;
    color: white !important;
    cursor: pointer !important;
    transition: all 0.4s cubic-bezier(0.4,0,0.2,1) !important;
    box-shadow: 0 4px 20px rgba(102,126,234,0.35) !important;
    text-transform: uppercase !important;
    position: relative;
    overflow: hidden;
}
.analyse-btn button:hover {
    transform: translateY(-2px) scale(1.02) !important;
    box-shadow: 0 8px 35px rgba(102,126,234,0.5) !important;
}
.analyse-btn button:active {
    transform: translateY(0) scale(0.98) !important;
}

/* ── Report card ── */
.report-card {
    animation: fadeSlideUp 0.6s ease-out;
}
@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(20px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ── Chart images ── */
.chart-container img {
    border-radius: 14px !important;
    transition: all 0.3s ease !important;
}
.chart-container img:hover {
    transform: scale(1.03) !important;
    box-shadow: 0 8px 30px rgba(0,0,0,0.3) !important;
}
.chart-container {
    animation: fadeSlideUp 0.8s ease-out;
}

/* ── Section labels ── */
.section-label {
    text-align: center;
    padding: 15px 0 5px;
}
.section-label h3 {
    color: rgba(255,255,255,0.7) !important;
    font-weight: 600 !important;
    font-size: 1.15em !important;
    letter-spacing: 1px !important;
    text-transform: uppercase !important;
}

/* ── Footer ── */
.footer-text {
    text-align: center;
    padding: 20px;
}
.footer-text p {
    color: rgba(255,255,255,0.25) !important;
    font-size: 0.85em;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: rgba(0,0,0,0.1); }
::-webkit-scrollbar-thumb {
    background: rgba(102,126,234,0.4);
    border-radius: 3px;
}

/* ── Pulse animation for loading ── */
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.5; }
}
.loading { animation: pulse 1.5s ease-in-out infinite; }
"""


# ── Chart builder with dark theme ─────────────────────────────────────────────
DARK_BG    = "#13111C"
GRID_CLR   = (1, 1, 1, 0.06)
TEXT_CLR   = (1, 1, 1, 0.8)
LABEL_CLR  = (1, 1, 1, 0.55)

PALETTE = {
    "density": ("#667eea", "#764ba2"),
    "quality": ("#43e97b", "#38f9d7"),
    "scalp":   ("#f5af19", "#f12711"),
}

def make_chart(probs: dict, title: str, key: str) -> Image.Image:
    c1, c2 = PALETTE[key]
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(DARK_BG)

    labels = list(probs.keys())
    values = list(probs.values())
    n = len(labels)

    # gradient-like bar colours
    colors = [c1 if i < n // 2 else c2 for i in range(n)]
    if n == 3:
        colors = [c1, "#9b72cf", c2]
    if n == 4:
        colors = [c1, "#9b72cf", "#d4638a", c2]

    bars = ax.barh(labels, values, color=colors, height=0.55, edgecolor="none")
    ax.set_xlim(0, 105)
    ax.set_xlabel("Confidence (%)", color=LABEL_CLR, fontsize=9, fontfamily="sans-serif")
    ax.set_title(title, color=TEXT_CLR, fontsize=13, fontweight="bold", pad=12, fontfamily="sans-serif")

    ax.tick_params(colors=TEXT_CLR, labelsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color(GRID_CLR)
    ax.spines["left"].set_color(GRID_CLR)
    ax.xaxis.grid(True, color=GRID_CLR, linewidth=0.5)
    ax.set_axisbelow(True)

    for bar, val in zip(bars, values):
        ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=9, color=TEXT_CLR, fontweight="bold")

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130, facecolor=DARK_BG)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()


# ── Build HTML report card ────────────────────────────────────────────────────
def build_html_report(result: dict) -> str:
    """Generate an animated HTML report card with inline CSS."""
    density = result["density"]
    quality = result["quality"]
    scalp   = result["scalp"]
    d_probs = result["density_probs"]
    q_probs = result["quality_probs"]
    s_probs = result["scalp_probs"]
    advice  = result["advice"]

    # Colour per label
    label_colors = {
        "Sparse": "#ef4444", "Moderate": "#f59e0b", "Dense": "#22c55e",
        "Damaged": "#ef4444", "Normal": "#f59e0b", "Healthy": "#22c55e",
        "Dandruff": "#ef4444", "Oily": "#f59e0b", "Dry": "#fb923c", "Healthy": "#22c55e",
    }

    def bar_row(label, value, color, delay):
        return f"""
        <div style="margin-bottom:8px;animation:fadeSlideUp 0.5s ease {delay}s both;">
            <div style="display:flex;justify-content:space-between;margin-bottom:3px;">
                <span style="color:rgba(255,255,255,0.7);font-size:0.85em;">{label}</span>
                <span style="color:{color};font-weight:700;font-size:0.85em;">{value:.1f}%</span>
            </div>
            <div style="background:rgba(255,255,255,0.08);border-radius:6px;height:8px;overflow:hidden;">
                <div style="width:{value}%;height:100%;border-radius:6px;
                    background:linear-gradient(90deg,{color},{color}cc);
                    animation:barGrow 1s ease {delay}s both;"></div>
            </div>
        </div>"""

    def metric_card(icon, title, value, probs, color_map, advice_text, card_delay):
        bars = ""
        for i, (lbl, val) in enumerate(probs.items()):
            c = color_map.get(lbl, "#667eea")
            bars += bar_row(lbl, val, c, card_delay + 0.1 * i)
        return f"""
        <div style="background:rgba(255,255,255,0.04);backdrop-filter:blur(20px);
            border:1px solid rgba(255,255,255,0.08);border-radius:16px;padding:20px;
            animation:fadeSlideUp 0.6s ease {card_delay}s both;
            transition:transform 0.3s,box-shadow 0.3s;cursor:default;"
            onmouseenter="this.style.transform='translateY(-4px)';this.style.boxShadow='0 12px 40px rgba(0,0,0,0.3)'"
            onmouseleave="this.style.transform='translateY(0)';this.style.boxShadow='none'">
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:14px;">
                <span style="font-size:1.5em;">{icon}</span>
                <span style="color:rgba(255,255,255,0.9);font-weight:700;font-size:1.05em;">{title}</span>
                <span style="margin-left:auto;background:{color_map.get(value, '#667eea')}22;
                    color:{color_map.get(value, '#667eea')};padding:3px 12px;border-radius:20px;
                    font-size:0.8em;font-weight:600;">{value}</span>
            </div>
            {bars}
            <div style="margin-top:14px;padding:10px 14px;background:rgba(102,126,234,0.08);
                border-radius:10px;border-left:3px solid rgba(102,126,234,0.5);
                animation:fadeSlideUp 0.5s ease {card_delay + 0.4}s both;">
                <span style="color:rgba(255,255,255,0.6);font-size:0.82em;line-height:1.5;">
                    💡 {advice_text}</span>
            </div>
        </div>"""

    html = f"""
    <style>
        @keyframes fadeSlideUp {{
            from {{ opacity:0; transform:translateY(15px); }}
            to   {{ opacity:1; transform:translateY(0); }}
        }}
        @keyframes barGrow {{
            from {{ width:0%; }}
        }}
        @keyframes pulseGlow {{
            0%, 100% {{ box-shadow: 0 0 15px rgba(102,126,234,0.2); }}
            50% {{ box-shadow: 0 0 30px rgba(102,126,234,0.4); }}
        }}
    </style>

    <div style="font-family:'Inter',sans-serif;padding:4px;">
        <!-- Overall Score Banner -->
        <div style="text-align:center;padding:20px;margin-bottom:18px;
            background:linear-gradient(135deg,rgba(102,126,234,0.15),rgba(118,75,162,0.15));
            border-radius:16px;border:1px solid rgba(102,126,234,0.2);
            animation:fadeSlideUp 0.4s ease both, pulseGlow 3s ease infinite;">
            <div style="color:rgba(255,255,255,0.5);font-size:0.8em;text-transform:uppercase;
                letter-spacing:2px;margin-bottom:6px;">Analysis Complete</div>
            <div style="font-size:1.6em;font-weight:800;
                background:linear-gradient(135deg,#667eea,#764ba2,#f093fb);
                -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                background-clip:text;">Hair Analysis Report</div>
        </div>

        <!-- Metric Cards Grid -->
        <div style="display:grid;grid-template-columns:1fr;gap:14px;">
            {metric_card("🔬", "Hair Density", density, d_probs, label_colors, advice["density"], 0.2)}
            {metric_card("✨", "Hair Quality", quality, q_probs, label_colors, advice["quality"], 0.4)}
            {metric_card("🩺", "Scalp Health", scalp,   s_probs, label_colors, advice["scalp"],   0.6)}
        </div>
    </div>
    """
    return html


def _empty_chart() -> Image.Image:
    """Return a blank dark placeholder image instead of None."""
    img = Image.new("RGB", (450, 280), color=(19, 17, 28))
    return img

# ── Main analysis function ────────────────────────────────────────────────────
def analyse(image):
    if image is None:
        return (
            "<p style='color:rgba(255,255,255,0.5);text-align:center;padding:40px;'>"
            "📷 Please upload an image to begin analysis.</p>",
            _empty_chart(), _empty_chart(), _empty_chart()
        )

    try:
        pil_img = Image.fromarray(image) if not isinstance(image, Image.Image) else image
        result  = predict(pil_img)
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(f"[analyse] ERROR:\n{tb}")
        return (
            f"<p style='color:#ef4444;text-align:center;padding:20px;'>"
            f"⚠️ Error during analysis: {e}</p>",
            _empty_chart(), _empty_chart(), _empty_chart()
        )

    try:
        html_report = build_html_report(result)
        chart_d = make_chart(result["density_probs"], "Hair Density",  "density")
        chart_q = make_chart(result["quality_probs"], "Hair Quality",  "quality")
        chart_s = make_chart(result["scalp_probs"],   "Scalp Health",  "scalp")
    except Exception as e:
        import traceback
        print(f"[analyse] Chart/report error:\n{traceback.format_exc()}")
        return (
            f"<p style='color:#ef4444;text-align:center;padding:20px;'>"
            f"⚠️ Report generation error: {e}</p>",
            _empty_chart(), _empty_chart(), _empty_chart()
        )

    return html_report, chart_d, chart_q, chart_s


# ── Build UI ──────────────────────────────────────────────────────────────────
with gr.Blocks(
    title="Hair Analysis AI",
    css=CUSTOM_CSS,
    theme=gr.themes.Base(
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
    ),
) as demo:

    # ── Hero Header ──
    gr.HTML("""
    <div class="hero-title">
        <h1>✦ Hair Analysis AI</h1>
        <p>Upload a <strong>close-up</strong> photo of your hair / scalp for instant AI-powered analysis.<br>
        Best results with macro or zoomed-in shots.</p>
    </div>
    """)

    with gr.Row(equal_height=False):
        # ── Left: Upload ──
        with gr.Column(scale=1, min_width=320, elem_classes="upload-area"):
            img_input = gr.Image(
                label="📸 Upload Image",
                type="numpy",
                height=320,
                sources=["upload", "webcam"],
            )
            btn = gr.Button(
                "🔍  Analyse Hair",
                variant="primary",
                size="lg",
                elem_classes="analyse-btn",
            )
            gr.HTML("""
            <div style="text-align:center;padding:10px 0;opacity:0.4;font-size:0.82em;">
                Supports JPG, PNG, WEBP
            </div>
            """)

        # ── Right: Report ──
        with gr.Column(scale=2, min_width=400, elem_classes="report-card"):
            report = gr.HTML(
                value="""
                <div style="text-align:center;padding:60px 20px;color:rgba(255,255,255,0.3);">
                    <div style="font-size:3em;margin-bottom:12px;">🧬</div>
                    <div style="font-size:1.1em;">Your analysis report will appear here</div>
                    <div style="font-size:0.85em;margin-top:6px;opacity:0.6;">
                        Upload an image and click <strong>Analyse</strong></div>
                </div>
                """,
            )

    # ── Confidence Charts ──
    gr.HTML('<div class="section-label"><h3>📊 Confidence Breakdown</h3></div>')

    with gr.Row(equal_height=True, elem_classes="chart-container"):
        chart1 = gr.Image(label="Density", type="pil", show_label=True)
        chart2 = gr.Image(label="Quality", type="pil", show_label=True)
        chart3 = gr.Image(label="Scalp",   type="pil", show_label=True)

    # ── Footer ──
    gr.HTML("""
    <div class="footer-text">
        <p>Hair Analysis AI · Powered by EfficientNet-B0 · For educational use only</p>
    </div>
    """)

    btn.click(fn=analyse, inputs=img_input, outputs=[report, chart1, chart2, chart3])


if __name__ == "__main__":
    for port in range(7860, 7866):
        try:
            print(f"[app] Trying port {port}...")
            demo.launch(server_name="0.0.0.0", server_port=port, share=True)
            break
        except OSError:
            print(f"[app] Port {port} busy, trying next...")
