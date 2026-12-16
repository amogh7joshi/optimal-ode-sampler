"""Resubmit without --deadline the pending jobs Slurm drops at their deadline (users cannot extend one): snap now, resub after the drop."""
import json
import re
import subprocess
import sys
from pathlib import Path

TMP = Path(sys.argv[1])
MODE = sys.argv[2]
KEYS = ['JobId', 'JobName', 'Account', 'Partition', 'TimeLimit', 'Nice', 'Dependency', 'KillOnInvalidDependent', 'NumTasks', 'CPUs/Task',
        'MinMemoryNode', 'MinMemoryCPU', 'TresPerNode', 'ExcNodeList', 'ReqNodeList', 'StdOut', 'StdErr', 'WorkDir', 'Reason', 'Deadline', 'JobState', 'UserId']


def parse(line: str) -> dict:
    out = {}
    for k in KEYS:
        m = re.search(r'(?:^| )' + re.escape(k) + r'=(\S*)', line)
        if m:
            out[k] = m.group(1)
    return out


def sh(cmd: list) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def main() -> None:
    jobs = [parse(l) for l in sh(['scontrol', 'show', 'job', '-o']).splitlines()]
    jobs = [j for j in jobs if j.get('UserId', '').startswith('aj0699(') and j.get('JobState') == 'PENDING'
            and not j['JobName'].startswith('1208_mid_tall') and j.get('Deadline', 'None') not in ('None', 'N/A', 'Unknown')
            and j.get('Reason') != 'DependencyNeverSatisfied']
    ids = {j['JobId'] for j in jobs}
    print('candidates', len(jobs))
    if MODE == 'list':
        return
    if MODE == 'snap':
        (TMP / 'scripts').mkdir(exist_ok=True)
        old = {j['JobId']: j for j in json.load(open(TMP / 'snap.json'))} if (TMP / 'snap.json').exists() else {}
        for j in jobs:
            if j['JobId'] not in old:
                subprocess.run(['scontrol', 'write', 'batch_script', j['JobId'], str(TMP / 'scripts' / f"{j['JobId']}.sh")], check=True, capture_output=True)
                old[j['JobId']] = j
        json.dump(list(old.values()), open(TMP / 'snap.json', 'w'))
        print('snapped', len(old))
        return
    snap = json.load(open(TMP / 'snap.json'))
    state = {}
    for l in sh(['sacct', '-X', '-n', '-P', '-o', 'JobID,State', '-j', ','.join(j['JobId'] for j in snap)]).splitlines():
        a, b = l.split('|')[:2]
        state[a] = b.split()[0]
    live = {l.split()[0]: l.split()[1] for l in sh(['squeue', '-u', 'aj0699', '-h', '-o', '%i %r']).splitlines()}
    dead = {j['JobId'] for j in snap if state.get(j['JobId'], '') in ('DEADLINE', 'CANCELLED') or live.get(j['JobId']) == 'DependencyNeverSatisfied'}
    jobs = [j for j in snap if j['JobId'] in dead]
    ids = dead
    print('to resubmit', len(jobs), 'states', sorted({state.get(i, '?') for i in dead}))
    if MODE == 'dry':
        return
    newid = json.load(open(TMP / 'map.json')) if (TMP / 'map.json').exists() else {}
    deps = {}
    for j in jobs:
        d = j.get('Dependency', '(null)')
        parts = [] if d in ('(null)', '') else re.split(r'([,?])', d)
        deps[j['JobId']] = parts
    remaining = [j for j in jobs if j['JobId'] not in newid]
    while remaining:
        progressed = False
        for j in list(remaining):
            parts = deps[j['JobId']]
            need = [m.group(1) for p in parts for m in [re.match(r'\w+:(\d+)', p)] if m and m.group(1) in ids]
            if any(n not in newid for n in need):
                continue
            dep = ''
            sep = ','
            terms = []
            for p in parts:
                if p in (',', '?'):
                    sep = p
                    continue
                m = re.match(r'(\w+):(\d+)(?:\+\d+)?\((\w+)\)', p)
                if not m:
                    continue
                typ, old, st = m.groups()
                if old not in newid and state.get(old) == 'COMPLETED':
                    continue
                terms.append(f'{typ}:{newid.get(old, old)}')
            dep = sep.join(terms)
            script = TMP / 'scripts' / f"{j['JobId']}.sh"
            cmd = ['sbatch', '--parsable', f"--job-name={j['JobName']}", f"--account={j['Account']}", f"--partition={j['Partition']}",
                   f"--time={j['TimeLimit']}", f"--nice={j['Nice']}", f"--ntasks={j['NumTasks']}", f"--cpus-per-task={j['CPUs/Task']}",
                   f"--output={j['StdOut']}", f"--error={j['StdErr']}", f"--chdir={j['WorkDir']}"]
            if j.get('MinMemoryNode'):
                cmd.append(f"--mem={j['MinMemoryNode']}")
            elif j.get('MinMemoryCPU'):
                cmd.append(f"--mem-per-cpu={j['MinMemoryCPU']}")
            if j.get('TresPerNode', '').startswith('gres/'):
                cmd.append('--gres=' + j['TresPerNode'][len('gres/'):])
            if j.get('ExcNodeList', '(null)') != '(null)':
                cmd.append(f"--exclude={j['ExcNodeList']}")
            if dep:
                cmd.append(f'--dependency={dep}')
            if j.get('KillOnInvalidDependent') == 'Yes':
                cmd.append('--kill-on-invalid-dep=yes')
            cmd.append(str(script))
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print('FAIL', j['JobId'], j['JobName'], r.stderr.strip())
                remaining.remove(j)
                continue
            newid[j['JobId']] = r.stdout.strip().split(';')[0]
            remaining.remove(j)
            progressed = True
            json.dump(newid, open(TMP / 'map.json', 'w'))
        if not progressed:
            print('stuck', [j['JobId'] for j in remaining][:20], len(remaining))
            break
    print('cloned', len(newid), 'of', len(jobs))


if __name__ == '__main__':
    main()
