"""FD-DINOv2 50k for the reported recipe B, EMA iterate only: SiT + FlowDCN, N3/4/5/6/8, seeds 123-125, nice 0 (chunked DINOv2 forward in dino_common); one CPU merge per model."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_flow as ff  # noqa: E402


def main() -> None:
    jobs = {}
    for model in ('sit', 'fdcn'):
        ids = []
        for n in (3, 4, 5, 6, 8):
            for s in ff.SEEDS:
                for sh in ('0,1', '2,3', '4'):
                    k = len(sh.split(','))
                    ids.append(ff.sbatch(model, f'dinoB2_N{n}_s{s}_ema_{sh.replace(",", "")}', ff.gen_wall(model, n, k), f'gen --model {model} --ctl B_N{n}_s{s}_ema --split eval --shards {sh} --dino', 0))
        merge = ff.sbatch(model, 'dinomergeB2_ema', 65, f'dinomerge --model {model}', 0, 'afterany:' + ':'.join(ids), gpu=False)
        jobs[model] = dict(gen=ids, merge=merge)
    json.dump(jobs, open(ff.OUT['sit'] / 'jobs_dino_B_ema.json', 'w'), indent=1)
    print(json.dumps({m: (v['gen'][0], v['gen'][-1], len(v['gen']), v['merge']) for m, v in jobs.items()}), flush=True)


if __name__ == '__main__':
    main()
