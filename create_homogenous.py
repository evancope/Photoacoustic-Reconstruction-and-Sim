import param as par
import fdtd_functions as fdtd
import numpy as np

######################################################################################################
#######################_create files_#################################################################
######################################################################################################

######################################################################################################
#################_set phantom parameters_#############################################################
######################################################################################################

size, N_pml = par.size, par.N_pml
P, v = np.zeros((size, size)), np.zeros((2, size, size))
c_r, rho = np.ones((size, size)), par.rho_0 * np.ones((size, size))

######################################################################################################
###################_set PML parameters_###############################################################
######################################################################################################

sig, psi = np.zeros((2, size)), np.zeros((2, size, size))
L = N_pml * par.h
sigma_max = -(par.order + 1) * par.c0 * np.max(c_r) * np.log(1e-6) / (2.0 * L)
for i in range(N_pml):
    xi = (N_pml - i) / N_pml
    sig[0, i] = sigma_max * xi**(par.order)
    sig[0, -i - 1] = sigma_max * xi**(par.order)
    sig[1, i] = sigma_max * xi**(par.order)
    sig[1, -i - 1] = sigma_max * xi**(par.order)

######################################################################################################
##############_create initial conditions_#############################################################
######################################################################################################

x, y = np.meshgrid(np.arange(size), np.arange(size))
origin1 = size // 2
sigma_src = 10.0
magnitude = 1000.0
P =  magnitude * np.exp(-((x - origin1)**2 + (y - origin1)**2) / (2 * sigma_src**2))
np.savetxt('data/homogenous_initial.csv', P[N_pml:-N_pml, N_pml:-N_pml], fmt='%.10g', delimiter=',')
np.savetxt('data/homogenous_density.csv', rho, fmt='%.10g', delimiter=',')
np.savetxt('data/homogenous_speed_of_sound.csv', c_r[N_pml:-N_pml, N_pml:-N_pml], fmt='%.10g', delimiter=',')

######################################################################################################
#####################_run simulation_#################################################################
######################################################################################################

P_history = np.zeros((par.time_steps, par.N, par.N))
time_steps = par.time_steps
sensor_data = np.zeros((time_steps, par.N))
for t in range(time_steps):
    sensor_data[t, :] = P[-(N_pml + 1), N_pml:-N_pml]
    fdtd.vel_step_grid(P, v, rho, sig)
    fdtd.pressure_step_grid(P, v, rho, c_r, sig, psi)
    print(f'{100 * (t + 1) / time_steps}%') #progress bar
    P_history[t] = P[N_pml:-N_pml, N_pml:-N_pml]
#save text
np.savetxt('data/homogenous_sensor_data.csv', sensor_data, fmt='%.10g', delimiter=',')

######################################################################################################
######################################################################################################
######################################################################################################

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# 2. Set color scale based on the actual max amplitude in the cropped region

axis_stuff = {'family': 'serif',
        'color':  'black',
        'weight': 'normal',
        'size': 22,
        }

title = {'family': 'serif',
        'color':  'black',
        'weight': 'normal',
        'size': 24,
        }

vmax = np.percentile(np.abs(P_history), 99.5)
vmin = -vmax
print(f"color scale: [{vmin:.3e}, {vmax:.3e}]")

fig, ax = plt.subplots(figsize=(7, 7), dpi=120)
im = ax.imshow(P_history[0], cmap='magma', origin='lower',
               vmin=vmin, vmax=vmax)
ax.set_xlabel('x (index)', fontdict= axis_stuff)
ax.set_ylabel('y (index)', fontdict= axis_stuff)
fig.colorbar(im, ax=ax, label='pressure')
title = ax.set_title('t = 0', fontdict= title)

def update(t):
    im.set_data(P_history[t])
    title.set_text(f't = {t * par.dt: 3f}s')
    return im, title

# 3. Use interval=30 for smooth 30fps playback
anim = FuncAnimation(fig, update, frames=len(P_history),
                     interval=30, blit=False)

anim.save('gifs/pat_top_zslice_homo.gif', writer='pillow', fps=15)
print("saved pat_top_zslice_homo.gif")
plt.close(fig)