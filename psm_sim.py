import FDM_functions as fdm
import psm_functions as psm   # wherever you put it
import param as par
import numpy as np
import matplotlib.pyplot as plt

p_omega, omega = fdm.fast_fourier_transform('data/homogenous_sensor_data.csv')
Nx = p_omega.shape[1]

f_min = 0.0                      # Hz (note: band_select expects Hz, not rad/s)
f_max = 1.0e6                    # Hz, pick from the spectrum plot
p_omega, omega = fdm.band_select(p_omega, omega, f_min, f_max)

P = psm.PSM_migration(omega, p_omega, par.c0, par.h, par.h, Nz=Nx)

img_real = np.real(P)
img_abs = np.abs(P)

fig, axs = plt.subplots(1, 2, figsize=(12, 6))
for ax, img, name, vmin in [(axs[0], img_real, 'PSM real', -np.abs(img_real).max()),
                            (axs[1], img_abs, 'PSM magnitude', 0)]:
    im = ax.imshow(img, cmap='magma', origin='lower',
                   vmin=vmin, vmax=np.abs(img).max())
    ax.set_title(name)
    ax.set_xlabel('x (index)')
    ax.set_ylabel('depth index (0 = sensor line)')
    fig.colorbar(im, ax=ax)
plt.show()