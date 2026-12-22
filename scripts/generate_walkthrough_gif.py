"""Assemble an optimized public-demo walkthrough GIF from verified ``docs/evidence/*.png`` screenshots.

Privacy Invariant 13: uses exclusively public ``demo_main`` dark-theme screenshots.
Outputs: ``docs/media/qsp-walkthrough.gif``.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "docs" / "evidence"
OUT = ROOT / "docs" / "media" / "qsp-walkthrough.gif"

FRAMES: list[tuple[str, str]] = [
    ("m8_5-desktop-dark-overview.png", "1/7 · Executive Bento Overview & 3D Spatial Stage (#/)"),
    ("m8_6-dsp-lab-dark.png", "2/7 · Causal DSP Signal Lab & Ex-Post Look-Ahead Contrast (#/dsp)"),
    ("m8_6-drawer-katex-dark.png", "3/7 · Dual-Layer KaTeX Strategy Deep-Dive & Archetype KPIs"),
    ("m8-desktop-dark-portfolio.png", "4/7 · Portfolio Optimizer & 87% ETF Overlap (#/portfolio · demo_main)"),
    ("m10-terminal-dark-desktop.png", "5/7 · Causal Market Intelligence Terminal (#/terminal)"),
    ("m9-data-dark.png", "6/7 · Autonomous R&D Alpha Lab & Networkless Sandbox (#/data)"),
    ("m11-benchmarks-dark-desktop.png", "7/7 · 5-Tier System Performance Benchmarks (#/benchmarks)"),
]

TARGET_W, TARGET_H = 1120, 700
BAR_H = 38


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in (
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(cand).is_file():
            try:
                return ImageFont.truetype(cand, size)
            except Exception:
                pass
    return ImageFont.load_default()


def main() -> None:
    font = _load_font(17)
    small_font = _load_font(13)
    images: list[Image.Image] = []
    for fname, caption in FRAMES:
        src = EV / fname
        if not src.is_file():
            raise FileNotFoundError(f"missing screenshot for GIF: {src}")
        im = Image.open(src).convert("RGB")
        im.thumbnail((TARGET_W, TARGET_H - BAR_H), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (TARGET_W, TARGET_H), (11, 15, 25))
        x_off = (TARGET_W - im.width) // 2
        y_off = BAR_H + (TARGET_H - BAR_H - im.height) // 2
        canvas.paste(im, (x_off, y_off))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([(0, 0), (TARGET_W, BAR_H)], fill=(17, 24, 39))
        draw.line([(0, BAR_H - 1), (TARGET_W, BAR_H - 1)], fill=(56, 189, 248), width=2)
        draw.text((16, 9), caption, fill=(241, 245, 249), font=font)
        draw.text((TARGET_W - 235, 11), "quant-strategy-platform · [SIM]", fill=(148, 163, 184), font=small_font)
        # Adaptive quantization per frame keeps file compact while preserving UI text legibility.
        images.append(canvas.quantize(colors=128, method=Image.Quantize.MEDIANCUT))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        OUT,
        save_all=True,
        append_images=images[1:],
        duration=1700,
        loop=0,
        optimize=True,
    )
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size:,} B, {len(images)} frames)")


if __name__ == "__main__":
    main()
