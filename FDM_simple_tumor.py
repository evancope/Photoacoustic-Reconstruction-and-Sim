import FDM_functions as fdm
import param as par
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import time as time

ti = time.time()
p_omega, omega = fdm.fast_fourier_transform('data/simple_tumor_sensor_data.csv')
c_r = pd.read_csv('data/simple_tumor_speed_of_sound.csv', delimiter= ',', header = None).values
c = c_r * par.c0 * np.ones((len(p_omega[0]), len(p_omega[0])))
p_omega, omega = fdm.band_select(p_omega, omega, 0, 2e6)

pad = 64
Nx = p_omega.shape[1]
c_ref = c.max()
print("N:", par.N, "steps:", par.time_steps, "p_omega:", p_omega.shape, "omega_len:", len(omega), "c:", c.shape)
pressure_zero = fdm.FDM_phase_migration(omega, p_omega, c, par.h, par.h)
pressure_zero_display = np.real(pressure_zero)[::-1] 
np.savetxt('data/FDM_simple.csv', pressure_zero_display, fmt='%.10g', delimiter=',')
print(f'time to calculate FDM with PSM  = {time.time() - ti}')
vmax = np.max(np.abs(pressure_zero_display))
vmin = - vmax

fig, ax = plt.subplots(figsize=(7, 7), dpi=120)
im = ax.imshow(pressure_zero_display, cmap='magma', origin='lower',
               vmin=vmin, vmax=vmax)
ax.set_xlabel('x (index)')
ax.set_ylabel('y (index)')
fig.colorbar(im, ax=ax, label='pressure')
plt.show()

true_image = pd.read_csv('data/simple_tumor_initial.csv', delimiter= ',', header = None).values
error = true_image - (4.0 / par.time_steps) * np.real(pressure_zero)[::-1] 

vmax = np.max(np.abs(true_image))
vmin = - vmax

fig, ax = plt.subplots(figsize=(7, 7), dpi=120)
im = ax.imshow(error, cmap='magma', origin='lower',
               vmin=vmin, vmax=vmax)
ax.set_xlabel('x (index)')
ax.set_ylabel('y (index)')
fig.colorbar(im, ax=ax, label='pressure')
plt.show()

fig, axs = plt.subplots(1, 2, figsize=(12, 6))
for ax, img, name, vmin in [(axs[0], true_image, 'true', 0),
                            (axs[1], pressure_zero_display, 'FDM', 0)]:
    im = ax.imshow(img, cmap='magma', origin='lower',
                   vmin=vmin, vmax=np.abs(img).max())
    ax.set_title(name)
    ax.set_xlabel('x (index)')
    ax.set_ylabel('depth index (0 = sensor line)')
    fig.colorbar(im, ax=ax)
plt.show()