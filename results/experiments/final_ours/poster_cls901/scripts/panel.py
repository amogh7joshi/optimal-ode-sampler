import numpy as np
from PIL import Image, ImageDraw


def save_png(arr_chw, path):
    Image.fromarray(np.asarray(arr_chw.cpu().permute(1, 2, 0)).astype(np.uint8)).save(path)


def make_panel(imgs, methods, seeds, cls, path, thumb):
    """imgs[method][seed] uint8 CHW tensor; rows = methods, cols = seeds."""
    lw, th = 110, 22
    W, H = lw + thumb * len(seeds), th + thumb * len(methods)
    can = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(can)
    for j, s in enumerate(seeds):
        d.text((lw + j * thumb + 4, 5), f'seed {s} cls {cls}', fill='black')
    for i, m in enumerate(methods):
        d.text((4, th + i * thumb + thumb // 2), m, fill='black')
        for j, s in enumerate(seeds):
            im = Image.fromarray(np.asarray(imgs[m][s].cpu().permute(1, 2, 0)).astype(np.uint8)).resize((thumb, thumb), Image.LANCZOS)
            can.paste(im, (lw + j * thumb, th + i * thumb))
    can.save(path)
