"""Bank feature function: src/objective.Features vs the historical final_flow.patch_feats_img (inline copy) on the decoded existing CFG-1.375 val refs."""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "scripts")
import make_teacher_data as m

bb = m.backbones.LatentFlow("sit", guidance=1.375)
feat = m.Features()
imgs = m.decode_uint8(bb, torch.load("data/training/sit/val.pt")["ref"][:100])
new = m.bank_feats(feat, imgs)
x = F.interpolate(imgs.cuda().float() / 255, size=(224, 224), mode="bicubic", antialias=True, align_corners=False)
mean, std = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
with torch.no_grad():
    o = feat.net.forward_features((x - mean) / std)
    old = torch.cat([F.normalize(o["x_norm_clstoken"].float(), dim=-1), F.normalize(o["x_norm_patchtokens"].float().mean(1), dim=-1)], -1).cpu()
d = float((new - old).abs().max())
print("Features vs historical patch_feats_img max abs diff", d)
Path(sys.argv[1]).write_text(json.dumps(dict(feature_max_abs_diff=d)))
