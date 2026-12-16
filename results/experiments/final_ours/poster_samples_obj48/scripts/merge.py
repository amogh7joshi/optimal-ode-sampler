import json
from pathlib import Path
O = Path('final_ours/poster_samples_obj48')
m = {k: json.load(open(O / f'manifest_{k}.json')) for k in ('edm2', 'sit')}
json.dump(m, open(O / 'manifest.json', 'w'), indent=1)
