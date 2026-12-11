import fdtd_functions as fdtd
import numpy as np
import pandas as pd
import param as par
import matplotlib.pyplot as plt
import time as time

ti = time.time()

true_image = pd.read_csv('data/simple_tumor_initial.csv', delimiter= ',', header = None).values
sensor_data = pd.read_csv('data/simple_tumor_sensor_data.csv', delimiter= ',', header = None).values
c_r = pd.read_csv('data/simple_tumor_speed_of_sound.csv', delimiter= ',', header = None).values
rho = pd.read_csv('data/simple_tumor_density.csv', delimiter= ',', header = None).values

time_steps = len(sensor_data)
N_pml = par.N_pml
size = par.size
c_r_max = np.max(c_r)

sig, psi = np.zeros((2, size)), np.zeros((2, size, size))
L = N_pml * par.h
sigma_max = -(par.order + 1) * par.c0 * np.max(c_r_max) * np.log(1e-6) / (2.0 * L)
for i in range(N_pml):
    xi = (N_pml - i) / N_pml
    sig[0, i] = sigma_max * xi**(par.order)
    sig[0, -i - 1] = sigma_max * xi**(par.order)
    sig[1, i] = sigma_max * xi**(par.order)
    sig[1, -i - 1] = sigma_max * xi**(par.order)

P = np.zeros((size, size))
v = np.zeros((2, size, size))
c_r = np.pad(c_r, ((N_pml,N_pml),(N_pml,N_pml)), 'edge')
rho = np.pad(rho, ((N_pml,N_pml),(N_pml,N_pml)), 'edge')
P[-N_pml - 1] = np.concatenate((np.zeros(N_pml), sensor_data[-1], np.zeros(N_pml)))

for t in range(time_steps):
    fdtd.vel_step_grid(P, v, rho, sig)
    fdtd.pressure_step_grid(P, v, rho, c_r, sig, psi)
    P[-N_pml - 1] += np.concatenate((np.zeros(N_pml), sensor_data[-t], np.zeros(N_pml)))

P_crop = P[N_pml:-N_pml, N_pml:-N_pml]
np.savetxt('data/TR_simple.csv', P_crop, fmt='%.10g', delimiter=',')

print(f'time to complete time reversal = {time.time() - ti}')


fig, axs = plt.subplots(1, 2, figsize=(12, 6))
for ax, img, name, vmin in [(axs[0], true_image, 'true', 0),
                            (axs[1], P_crop, 'FDM', 0)]:
    im = ax.imshow(img, cmap='magma', origin='lower',
                   vmin=vmin, vmax=np.abs(img).max())
    ax.set_title(name)
    ax.set_xlabel('x (index)')
    ax.set_ylabel('depth index (0 = sensor line)')
    fig.colorbar(im, ax=ax)
plt.show()

