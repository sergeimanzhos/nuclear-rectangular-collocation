"""Runner for nred.py (worker processes import nred, so nothing runs at import). Output goes to ../triton/reduced_basis/<tag>/run.log."""
import sys, os
if __name__ == '__main__':
    import nred
    tag = sys.argv[1]; d = os.path.join(nred.OUTROOT, tag); os.makedirs(d, exist_ok=True)
    sys.stdout = sys.stderr = open(os.path.join(d, 'run.log'), 'a', buffering=1)
    nred.main([sys.argv[0]] + sys.argv[2:])
