"""Panels: rows = methods, cols = the 8 random classes (seed per class from the manifest)."""
import json
from pathlib import Path
from PIL import Image, ImageDraw
O = Path('final_ours/poster_samples_rand48')


def main() -> None:
    m = json.load(open(O / 'manifest.json'))
    for model, rows in (('edm2', [('ref', 'Heun 63 NFE (ref)'), ('ours', 'Ours 4 NFE'), ('gas', 'GAS 4 NFE'), ('ipndm', 'iPNDM 4 NFE')]),
                        ('sit', [('ref', 'Euler 250 NFE (ref)'), ('ours', 'Ours 4 NFE'), ('unipc3', 'UniPC-3 4 NFE')])):
        seeds = m[model]['seeds']
        allcls = [int(c) for c in seeds]
        s, lw = 224, 150
        for p0 in range(0, len(allcls), 8):
            cls = allcls[p0:p0 + 8]
            im = Image.new('RGB', (lw + s * len(cls), 20 + s * len(rows)), 'white')
            d = ImageDraw.Draw(im)
            for j, c in enumerate(cls):
                d.text((lw + j * s + 4, 4), f'class {c} / seed {seeds[str(c)]}', fill='black')
            for i, (mth, lab) in enumerate(rows):
                d.text((4, 20 + i * s + s // 2), lab, fill='black')
                for j, c in enumerate(cls):
                    im.paste(Image.open(O / f'{model}_{mth}_seed{seeds[str(c)]}_cls{c}.png').convert('RGB').resize((s, s)), (lw + j * s, 20 + i * s))
            im.save(O / f'panel_{model}_{p0 // 8}.png')


if __name__ == '__main__':
    main()
