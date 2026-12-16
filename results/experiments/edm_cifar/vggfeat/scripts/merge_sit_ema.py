"""Merge the SiT _ema ADM score parts into sit_xl2/adm_eval/scores_adm_all.json (new keys only)."""
import json

D = "sit_xl2/adm_eval"
allp = f"{D}/scores_adm_all.json"
allj = json.load(open(allp))
for p in range(2):
    for k, v in json.load(open(f"{D}/scores_adm_part{p}of2_ema_cfg.json")).items():
        allj.setdefault(k, v)
json.dump(allj, open(allp, "w"), indent=1)
print(len(allj))
