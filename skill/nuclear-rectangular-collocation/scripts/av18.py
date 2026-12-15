"""ctypes wrapper of the official Argonne routine potentials/av18pot.f (compiled with gfortran -fdefault-real-8).
av18op(lpot, r) -> 18 operator components (MeV); av18pw(lpot,l,s,j,t,t1z,t2z,r) -> 2x2 partial-wave potential (MeV)."""
import ctypes, os, numpy as np
_here = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'potentials')
_lib = ctypes.CDLL(os.path.join(_here, 'libav18pot.so'))
_i, _d = ctypes.c_int, ctypes.c_double
def av18op(lpot, r):
    v = np.zeros(18); _lib.av18op_(ctypes.byref(_i(lpot)), ctypes.byref(_d(r)), v.ctypes.data_as(ctypes.POINTER(_d))); return v
def av18pw(lpot, l, s, j, t, t1z, t2z, r):
    v = np.zeros((2, 2), order='F')
    _lib.av18pw_(*[ctypes.byref(_i(x)) for x in (lpot, l, s, j, t, t1z, t2z)], ctypes.byref(_d(r)), v.ctypes.data_as(ctypes.POINTER(_d)))
    return v
def consts(lpot=2):
    o = [_d() for _ in range(8)]; _lib.consts_(ctypes.byref(_i(lpot)), *[ctypes.byref(x) for x in o]); return [x.value for x in o]
def av18op_vec(lpot, r):
    return np.array([av18op(lpot, x) for x in np.atleast_1d(r)])
