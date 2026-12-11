import numpy as np
from scipy.fft import fft, ifft, fftfreq

def PSM_migration(omega, p_omega, c0, dx, dz, Nz, pad_x=64):
    """
    omega    : (n_freq,)     rad/s, positive
    p_omega  : (n_freq, Nx)  same array you pass to FDM_phase_migration
    c0       : scalar speed (PSM needs a constant c per layer)
    Returns complex P of shape (Nz, Nx), summed over frequency.
    Row 0 is the sensor line, depth increases with row index.
    """
    n_freq, Nx = p_omega.shape
    Nxp = Nx + 2 * pad_x                      # lateral zero-padding

    kx = 2 * np.pi * fftfreq(Nxp, d=dx)       # (Nxp,)
    z = dz * np.arange(Nz)                    # (Nz,)

    P = np.zeros((Nz, Nxp), dtype=np.complex128)

    for i in range(n_freq):
        w = omega[i]

        # pad the sensor line, then FFT along x
        line = np.pad(p_omega[i], pad_x)
        P_kx = fft(line)                      # (Nxp,)

        # vertical wavenumber, evanescent part discarded
        kz2 = (w / c0) ** 2 - kx ** 2
        prop = kz2 > 0
        kz = np.sqrt(np.where(prop, kz2, 0.0))

        # extrapolate every depth at once: (Nz, Nxp)
        phase = np.exp(-1j * np.outer(z, kz))
        phase[:, ~prop] = 0.0

        P += ifft(P_kx[None, :] * phase, axis=1)   # back to x

    return P[:, pad_x:pad_x + Nx]             # crop the padding