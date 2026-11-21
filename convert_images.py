from PIL import Image
from pathlib import Path

src = Path("images")
dst = Path("pgm")
dst.mkdir(exist_ok=True)

for f in src.glob("*.tiff"):
    img = Image.open(f).convert("L")
    out = dst / (f.stem + ".pgm")
    img.save(out)
    print(f"{f.name} -> {out.name}")

print("Done.")