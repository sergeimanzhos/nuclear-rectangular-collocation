"""Runner for nred_final.py (worker processes import it, so nothing runs at import). Log: ../triton/reduced_basis/final_reduced.log"""
import sys, os
if __name__ == '__main__':
    import nred_final
    sys.stdout = sys.stderr = open(os.path.join(os.path.dirname(nred_final.FN), 'final_reduced.log'), 'a', buffering=1)
    nred_final.main()
