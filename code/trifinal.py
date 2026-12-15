"""Final evaluation of the triton table entries: see trifinal_body.py. This wrapper only guards the body so that the
worker processes of the process pool (spawned on Windows, which re-import the main module) do not re-run it."""
import os, sys
if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import trifinal_body
