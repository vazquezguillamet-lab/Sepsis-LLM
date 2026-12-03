from pathlib import Path
import io

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def save_sized(fig, output, size):
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=250, bbox_inches='tight', facecolor='white')
    buffer.seek(0)
    with Image.open(buffer) as im:
        im.convert('RGB').resize(size, Image.Resampling.LANCZOS).save(output, dpi=(250, 250))
