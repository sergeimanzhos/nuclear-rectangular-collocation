# Argonne potentials: av18pot.f (official Argonne routine, R. B. Wiringa)

Subroutines: av18pw(lpot,l,s,j,t,t1z,t2z,r,vpw) partial-wave form; av18op(lpot,r,vnn) operator form (use this for
collocation); empot(lpot,r,vem) EM part; consts(lpot,...) constants.
lpot: 1 AV18, 2 AV8', 3 AV6', 4 AV4', 5 AVX', 6 AV2', 7 AV1', 8 modified AV8' (101/102/108: super-soft-core variants).
av18op returns vnn(1..18) for the operators
 1:1  2:t1.t2  3:s1.s2  4:(s1.s2)(t1.t2)  5:S12  6:S12(t1.t2)  7:L.S  8:L.S(t1.t2)  9-14: L^2 and (L.S)^2 terms
 15-18: charge-dependent/asymmetric (zero for the primed reprojections).
For AV8' only vnn(1..8) are nonzero.

Compiling: the file uses real*8 variables with default-precision literal constants, so compile with constants promoted
to double precision (see note 4 in the file header), e.g.
  gfortran -O2 -fdefault-real-8 -c av18pot.f
or a Python module:
  f2py -c av18pot.f -m av18pot --f77flags="-fdefault-real-8"      (older numpy/f2py)
  FFLAGS="-fdefault-real-8" f2py -c av18pot.f -m av18pot            (meson-based f2py)
(gfortran was not available in the Claude container, so this has not been compiled or tested yet.)

Conventions for the 4He benchmark (Kamada et al. 2001): AV8', electromagnetic interaction omitted (do NOT add empot /
Coulomb), hbar^2/m = 41.47 MeV fm^2 (the traditional value; 41.47108 changes <H> by ~2.6 keV).
Checks to do first: (1) AV8' = AV18 combination of Pudliner et al. Eq. (2.19); (2) AV8' deuteron 2.24 MeV (no EM),
coupled S-D radial equations with av18pw(lpot=2,l=0,s=1,j=1,t=0,t1z=1,t2z=-1,r,v) (for lpot>1 av18pw adds only the
pp Coulomb term, so the np deuteron channel is purely strong).
