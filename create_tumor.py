import param as par
import fdtd_functions as fdtd
import numpy as np
from scipy.ndimage import gaussian_filter

######################################################################################################
#################_set phantom parameters_#############################################################
######################################################################################################

size, N_pml = par.size, par.N_pml
P, v = np.zeros((size, size)), np.zeros((2, size, size))
c_r, rho = np.ones((size, size)), par.rho_0 * np.ones((size, size))
c_r_max = 1.076

######################################################################################################
###################_set PML parameters_###############################################################
######################################################################################################

sig, psi = np.zeros((2, size)), np.zeros((2, size, size))
L = N_pml * par.h
sigma_max = -(par.order + 1) * par.c0 * np.max(c_r_max) * np.log(1e-6) / (2.0 * L)
for i in range(N_pml):
    xi = (N_pml - i) / N_pml
    sig[0, i] = sigma_max * xi**(par.order)
    sig[0, -i - 1] = sigma_max * xi**(par.order)
    sig[1, i] = sigma_max * xi**(par.order)
    sig[1, -i - 1] = sigma_max * xi**(par.order)

######################################################################################################
##############_create initial conditions_#############################################################
######################################################################################################

draw = np.zeros((size, size))
# Tumor parameters: (y_center, x_center, base_radius)
tumors = [
    (N_pml + 9 * par.N // 12, N_pml + 9 * par.N // 12, par.N // 12),
    (N_pml + 9 * par.N // 12, N_pml + 7.8 * par.N // 12, par.N // 12),
    (N_pml + 6 * par.N // 12, N_pml + 4 * par.N // 12, 2 * par.N // 24),
    (N_pml + 4 * par.N // 12, N_pml + 10 * par.N // 12, 7 * par.N // 240),
    (N_pml + 3 * par.N // 12, N_pml + 3 * par.N // 12, 2 * par.N // 40),
    (N_pml + 5 * par.N // 12, N_pml + 9 * par.N // 12, 2 * par.N // 60),
    (N_pml + 5 * par.N // 12, N_pml + 7 * par.N // 12, 2 * par.N // 80),
]
# yy and xx represent the row and column index of every pixel
yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing='ij')
# --- 3. Draw the Tumors ---
for (cy, cx, base_radius) in tumors:
    # Distance from the tumor center to every pixel
    dist = np.sqrt((yy - cy)**2 + (xx - cx)**2)
    
    # Angle of every pixel relative to the tumor center
    angle = np.arctan2(yy - cy, xx - cx)
    
    # Add sine waves to make the boundary irregular (spiculated)
    # base + 3 lobes + 5 bumps + 10 spikes
    radius_modifier = (
        5.0 * np.sin(3 * angle) + 
        3.0 * np.cos(5 * angle) 
    )
    
    # The actual radius at each angle
    actual_radius = base_radius + radius_modifier
    
    # Create a mask where the distance is less than the actual radius
    tumor_mask = dist < actual_radius

    # Set the pressure inside the tumor
    draw[tumor_mask] = 1.0
P = 10 * gaussian_filter(np.copy(draw), sigma = 1.5)
rho += 50 * np.copy(draw)
c_r += (c_r_max - 1) * np.copy(draw)

np.savetxt('data/tumor_speed_of_sound.csv', c_r[N_pml:-N_pml, N_pml:-N_pml], fmt='%.10g', delimiter=',')
np.savetxt('data/tumor_initial.csv', P[N_pml:-N_pml, N_pml:-N_pml], fmt='%.10g', delimiter=',')
np.savetxt('data/tumor_density.csv', rho[N_pml:-N_pml, N_pml:-N_pml], fmt='%.10g', delimiter=',')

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
np.savetxt('data/tumor_sensor_data.csv', sensor_data, fmt='%.10g', delimiter=',')

######################################################################################################
######################################################################################################
######################################################################################################

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# 1. Crop out the PML so the edges don't look dark/faded
crop = N_pml
top = P_history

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

vmax = np.percentile(np.abs(top), 99.5)
vmin = -vmax
print(f"color scale: [{vmin:.3e}, {vmax:.3e}]")

fig, ax = plt.subplots(figsize=(7, 7), dpi=120)
im = ax.imshow(P_history[0], cmap='magma', origin='lower',
               vmin=vmin, vmax=vmax)
ax.set_xlabel('x (index)', fontdict= axis_stuff)
ax.set_ylabel('y (index)', fontdict= axis_stuff)
cbar = fig.colorbar(im, ax=ax)
cbar.set_label('pressure', fontdict=axis_stuff)   # label font (size 22, serif)
cbar.ax.tick_params(labelsize=18)
title = ax.set_title('t = 0', fontdict= title)

def update(t):
    im.set_data(P_history[t])
    title.set_text(f't = {t * par.dt * 1e9: .3f}(ns)')
    return im, title


# 3. Use interval=30 for smooth 30fps playback
anim = FuncAnimation(fig, update, frames=len(top),
                     interval=30, blit=False)


anim.save('gifs/pat_top_zslice_tumor.gif', writer='pillow', fps=30)
print("saved pat_top_zslice_tumor.gif")
plt.close(fig)