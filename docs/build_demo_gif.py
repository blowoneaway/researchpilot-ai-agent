"""Build an annotated walkthrough GIF from a real headless-browser screenshot."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
source = Image.open(ROOT / "demo-home.png").convert("RGB")
font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 28)
small = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 22)

def frame(title, box=None):
    image = source.copy()
    draw = ImageDraw.Draw(image, "RGBA")
    draw.rounded_rectangle((390, 28, 1048, 82), 14, fill=(13, 41, 39, 235))
    draw.text((420, 42), title, font=small, fill="white")
    if box:
        draw.rounded_rectangle(box, 16, outline=(216, 243, 106, 255), width=7)
    return image

frames = [
    frame("ResearchPilot · Agentic RAG research workspace"),
    frame("1  Upload experiment CSV and research documents", (330, 115, 1310, 255)),
    frame("2  Ask a question; LangGraph chooses csv / rag / both", (330, 690, 1310, 870)),
    frame("3  Inspect routes, tool traces, evidence and citations"),
]
frames[0].save(ROOT / "demo.gif", save_all=True, append_images=frames[1:], duration=[1300, 1800, 1800, 2200], loop=0, optimize=True)
print(ROOT / "demo.gif")
