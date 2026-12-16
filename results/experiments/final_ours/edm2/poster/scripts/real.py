from pathlib import Path
from PIL import Image
R = Path('/scratch/gpfs/FHEIDE/data_original/imagenet')
want = [88, 207, 980, 437]
lab = {}
for l in open(R / 'val_labels/val.txt'):
    f, c = l.split(); lab.setdefault(int(c), f)
for c in want:
    im = Image.open(R / 'val' / lab[c]).convert('RGB')
    s = 512 / min(im.size); im = im.resize((max(512, round(im.width * s)), max(512, round(im.height * s))), Image.LANCZOS)
    l, t = (im.width - 512) // 2, (im.height - 512) // 2
    im.crop((l, t, l + 512, t + 512)).save(f'final_ours/edm2/poster/real/cls{c}_{lab[c][:-5]}.png')
