"""Assemble the eight rendered Figure 3 panels using the publication layout."""
from PIL import Image, ImageDraw, ImageFont

from figure_common import ROOT


# Right-edge crop in hundred-thousandths of the panel width.
RIGHT_CROP = {
    "A": 35352, "B": 0, "C": 35337, "D": 35337,
    "E": 35337, "F": 30290, "G": 35337, "H": 35337,
}
LEGEND_PANEL_WIDTH_EMU = 4036223


def main():
    out_dir = ROOT / "outputs" / "figures"
    render_dir = out_dir / '.figure3_render'
    render_dir.mkdir(exist_ok=True)
    for c in 'ABCDEFGH':
        target = out_dir / f'Figure3{c}.jpeg'
        full = render_dir / target.name
        with Image.open(full) as source:
            im = source.convert('RGB')
        w, h = im.size
        box = (0, 0,
               round(w * (1 - RIGHT_CROP[c] / 100000)), h)
        im.crop(box).save(target, quality=95, subsampling=0, dpi=(150, 150))
    # Match the original two equal plotting columns, with the legend extending
    # to the right only in B. Paragraph-relative Word Y offsets are not page
    # coordinates and must not be used to align images in different paragraphs.
    scale = LEGEND_PANEL_WIDTH_EMU * 250 / 914400 / 971
    margin, gap = 24, 32
    core_fraction = 1 - RIGHT_CROP["A"] / 100000
    left_width = round(971 * core_fraction * scale)
    right_width = round(971 * scale)
    width = margin * 2 + left_width + gap + right_width
    rows = []
    font = ImageFont.truetype('DejaVuSans-Bold.ttf', 36)
    for pair in ['AB', 'CD', 'EF', 'GH']:
        # Like the displayed Word layout, titles appear in rows 1/3 and Note
        # Type in rows 2/4. Safe bounds retain the current rendering's tick text.
        top = 0 if pair in ['AB', 'EF'] else 0.154
        bottom = 0.11 if pair in ['AB', 'EF'] else 0.026
        row_height = round(485 * (1 - top - bottom) * scale)
        row = Image.new('RGB', (width, row_height + margin * 2), 'white')
        for column, c in enumerate(pair):
            with Image.open(out_dir / f'Figure3{c}.jpeg') as source:
                im = source.convert('RGB')
            # Individual outputs already carry panel tags. Remove only their
            # blank-corner tag area in this copy; Word's separate tags are then
            # placed using their actual anchor positions after image cropping.
            ImageDraw.Draw(im).rectangle((0, 0, 65, 65), fill='white')
            w, h = im.size
            box = (0, round(h * top), w, round(h * (1 - bottom)))
            im = im.crop(box)
            im = im.resize((round(im.width * scale), row_height), Image.Resampling.LANCZOS)
            x = margin if column == 0 else margin + left_width + gap
            row.paste(im, (x, margin))
        draw = ImageDraw.Draw(row)
        for column, c in enumerate(pair):
            x = margin if column == 0 else margin + left_width + gap
            draw.text((x + 4, margin), c, fill='black', font=font, anchor='lt')
        rows.append(row)
    canvas = Image.new('RGB', (width, sum(r.height for r in rows) + gap * 3), 'white')
    y = 0
    for row in rows:
        canvas.paste(row, (0, y))
        y += row.height + gap
    canvas.save(out_dir / 'Figure3.png', dpi=(250, 250))
    print("Saved Figure3.png and the eight cropped panels.")


if __name__ == "__main__":
    main()
