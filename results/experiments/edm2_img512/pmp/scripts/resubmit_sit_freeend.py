"""Resubmit the SiT free-end arm after the reparametrisation t_N = 1 - exp(u) (u0 = log(1 - 1/1.002)), plus the report job (afterany on the EDM2/classical jobs kept from the first submission)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import submit_free_end as sf  # noqa: E402

KEPT = [5354478, 5354479, 5354483, 5354484, 5354488, 5354489, 5354493, 5354494, 5354498, 5354499, 5354503, 5354504,
        5354480, 5354481, 5354485, 5354486, 5354490, 5354491, 5354495, 5354496, 5354500, 5354501, 5354505, 5354506,
        5354509, 5354512, 5354515, 5354518]


def main():
    lines, gen = [], []
    for n in (4, 6):
        wall = int((1.3 * (465 + 27 * (n - 3)) + 120 + 59) / 60)
        for pre, sd, calib in sf.SIT_SEEDS:
            name = f'g1375c4_s_freeend_{pre}N{n}'
            d = sf.sbatch(sf.LOGS / f'{name}.log', f'fd_{name}', 36, f'{sf.PY} -u {sf.R}/controlled/scripts/design2.py --name {name} --n {n} --init euler --objective mmd --bank teacher --budget-s 1800 --seed {sd} --calib {calib} --variants --free-end', mem=64, envs='SIT_GUIDANCE=g1375c4')
            g = [sf.sbatch(sf.LOGS / f'{name}_final_gen{s}.log', f'fg_{name}_{s}', wall, f'{sf.PY} -u {sf.R}/bench/scripts/gen_arm.py --arm ctl_{name}_final --cfg 1.375 --cfg-all-channels --shard {s} --adm', f'afterok:{d}', mem=64, envs='SIT_GUIDANCE=g1375c4') for s in range(5)]
            lines.append(f'SiT (reparam log(1-t_N)) {name} seed {sd} design {d} gen {" ".join(g)}')
            gen += g
    sc = sf.sbatch(sf.LOGS / 'sit_score_freeend.log', 'fs_sit', 180, f'{sf.PY} -I {sf.R}/grid/dss/scripts/score_sit_grid.py g1375c4_s_freeend', 'afterok:' + ':'.join(gen), gpu=False, mem=64)
    rep = sf.sbatch(sf.LOGS / 'report.log', 'fe_report', 65, f'{sf.PY} -I {sf.PMP}/scripts/write_report.py', 'afterany:' + ':'.join([str(j) for j in KEPT] + [sc]), gpu=False, mem=16)
    lines += [f'SiT ADM scoring {sc}', f'report {rep}']
    with open(sf.PMP / 'jobs_free_end.txt', 'a') as f:
        f.write('# resubmitted after SiT reparametrisation\n' + '\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
