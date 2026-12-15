"""Figure 1b, small M: the reduced N = 90 set (triton/reduced_basis/final_reduced.json) solved with the first M = 200 ... 1000 collocation points
of the production sequence (as nred_final.py table3, which covers M = 1500 ... 48 000). sigma on the validation set.
Writes ../triton/N90_M500_1000.json ({M: {E0, dE_keV, kept, sigma_val, E1, im}}), read by figtriton5.py:
    python figtriton5.py fig1.png ../triton/N90_M500_1000.json"""
import os, sys, json
os.environ.setdefault('TRIOPT_PROCS', '0')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    import nred, nred_final as F
    G = json.load(open(F.FN)); bas = nred.CET(G['sets']['90']['terms']); out = {}
    for d in F.series('reduced N90', bas, (200, 300, 400, 500, 1000)):
        out[str(d['M'])] = dict(E0=d['E0'], dE_keV=d['dE_keV'], kept=d['kept'], sigma_val=round(d['sigma'], 4), E1=d['E1'], im=d['im'])
    json.dump(out, open(os.path.join(os.path.dirname(F.FN), '..', 'N90_M500_1000.json'), 'w'))


if __name__ == '__main__':
    main()
