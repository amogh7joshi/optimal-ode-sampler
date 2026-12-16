"""ADM-score every 5-shard arm matching the pattern (two parts, as the headline rows) and merge into sit_xl2/adm_eval/scores_adm_all.json."""
import fcntl
import glob
import json
import sys

sys.path.insert(0, 'sit_xl2/adm_eval/scripts')

import score_adm
from adm_common import ADM_DIR

pattern = sys.argv[1]
for part in (0, 1):
    score_adm.main(part, 2, pattern)
allp = f'{ADM_DIR}/scores_adm_all.json'
with open(allp + '.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    merged = json.load(open(allp))
    for f in glob.glob(f'{ADM_DIR}/scores_adm_part*of2{pattern}.json'):
        merged.update(json.load(open(f)))
    json.dump(merged, open(allp, 'w'), indent=1)
print('merged', pattern, flush=True)
