import argparse
from pathlib import Path

from PIL import Image

SIZE = (971, 485)
PLOT_WIDTH = 640
GAP = 70
ROWS = [10, 465, 980, 1435]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/figures")
    out = Path(parser.parse_args().out)
    panels = {c: Image.open(out / f"Figure3{c}.png").convert("RGB") for c in "ABCDEFGH"}
    if any(panel.size != SIZE for panel in panels.values()):
        raise ValueError(f"Expected Figure 3 panels of {SIZE[0]} x {SIZE[1]} pixels")
    figure = Image.new("RGB", (PLOT_WIDTH + GAP + SIZE[0], ROWS[-1] + SIZE[1] + 10), "white")
    for k, (letter, panel) in enumerate(panels.items()):
        if letter in "CDGH":
            panel.paste("white", (60, 0, SIZE[0], 72))
        if letter != "B":
            panel.paste("white", (PLOT_WIDTH, 0, *SIZE))
        height = SIZE[1] if letter in "CDGH" else 430
        panel = panel.crop((0, 0, SIZE[0] if k % 2 else PLOT_WIDTH, height))
        figure.paste(panel, ((k % 2) * (PLOT_WIDTH + GAP), ROWS[k // 2]))
    figure.save(out / "Figure3.png", dpi=(250, 250))


if __name__ == "__main__":
    main()
