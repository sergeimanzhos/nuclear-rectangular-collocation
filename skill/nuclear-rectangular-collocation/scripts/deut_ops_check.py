import numpy as np, deut_colloc as dc
X = dc.points(7000, 200); rv = X[:, 0] - X[:, 1]; r = np.linalg.norm(rv, axis=1); rh = rv / r[:, None]
bas = dc.DeutBasis([0.8], kS=(0,), kD=(2,))              # one S-type, one D-type function
B, T, g = dc.derivs(bas, X)
Lf = -1j * np.stack([rv[:, 1, None, None] * g[:, 2] - rv[:, 2, None, None] * g[:, 1],
                     rv[:, 2, None, None] * g[:, 0] - rv[:, 0, None, None] * g[:, 2],
                     rv[:, 0, None, None] * g[:, 1] - rv[:, 1, None, None] * g[:, 0]], 1)
LS = sum(np.einsum('ab,nbf->naf', dc.STOT[k], Lf[:, k]) for k in range(3))
print('L.S on S-state, max |.|/max|psi|  :', np.abs(LS[:, :, 0]).max() / np.abs(B[:, :, 0]).max())
print('L.S on D-state / D-state (should be -3):', np.round((LS[:, :, 1] * B[:, :, 1].conj()).sum() / (np.abs(B[:, :, 1]) ** 2).sum(), 6))
S = dc.S12(rh); SD = np.einsum('nab,nb->na', S, B[:, :, 1]); SS = np.einsum('nab,nb->na', S, B[:, :, 0])
print('<D|S12|D>/<D|D> (should be -2)      :', np.round((SD * B[:, :, 1].conj()).sum() / (np.abs(B[:, :, 1]) ** 2).sum(), 6))
print('S12 S-state = D-state/r^2 (ratio 1) :', np.round(np.abs(SS[:, :]).sum() / (np.abs(B[:, :, 1]) / r[:, None] ** 2).sum(), 6))
print('sigma.sigma on triplet (should be 1):', np.round(dc.SIGSIG[0, 0].real, 6))
