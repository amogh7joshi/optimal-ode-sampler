"""SiT grid scoring through the model's own adm_eval/scripts/score_adm.py (parts 0,1 of 2 with a pattern), then a locked merge of the part files into adm_eval/scores_adm_all.json (new keys only)."""
import fcntl
import json
import os
import sys

sys.path.insert(0, 'sit_xl2/adm_eval/scripts')

import score_adm
from adm_common import ADM_DIR


def main(pattern):
    for p in (0, 1):
        score_adm.main(p, 2, pattern)
    with open(f'{ADM_DIR}/scores_adm_all.json.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        path = f'{ADM_DIR}/scores_adm_all.json'
        allr = json.load(open(path))
        for p in (0, 1):
            part = f'{ADM_DIR}/scores_adm_part{p}of2{pattern}.json'
            if os.path.exists(part):
                for k, v in json.load(open(part)).items():
                    allr.setdefault(k, v)
        json.dump(allr, open(path + '.tmp', 'w'), indent=1)
        os.replace(path + '.tmp', path)
    print('merged', pattern, flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
