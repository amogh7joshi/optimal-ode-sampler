"""Writes the released DSS FlowDCN-B/2 solvers (vendor NeuralSolver ns_sampling.FM_DATA, identical to paper Appendix J) as control JSONs dss_fix_released_N<n>."""
import ast
import json

import numpy as np

F = 'flowdcn'
SRC = f'{F}/vendor/NeuralSolver/src/diffusion/flow_matching/ns_sampling.py'


def main():
    text = open(SRC).read()
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.Assign) and n.targets[0].id == 'FM_DATA')
    data = eval(compile(ast.Expression(node.value), SRC, 'eval'), {'dict': dict})
    for n in (5, 6, 8, 10):
        d = data[f'step{n}']
        dt, C = np.array(d['timedeltas'], dtype=np.float64), np.tril(np.array(d['coeffs'], dtype=np.float64), -1)
        out = dict(family='dss', n=n, stage='released_flowdcn_b_solver', model='searched on FlowDCN-B/2, applied to FlowDCN-XL', dt=dt.tolist(), C=C.tolist(),
                   dt_sum=float(dt.sum()), source='MCG-NJU/NeuralSolver src/diffusion/flow_matching/ns_sampling.py FM_DATA (= arXiv 2505.21114 App. J FlowDCN-B/2)')
        json.dump(out, open(f'{F}/controlled/controls/dss_fix_released_N{n}.json', 'w'), indent=1)
        print(n, 'dt sum', dt.sum(), 'max|C|', np.abs(C).max(), flush=True)


if __name__ == '__main__':
    main()
