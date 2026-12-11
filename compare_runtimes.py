import FDM_functions as fdm
import fdtd_functions as fdtd
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import time as time
from scipy.ndimage import gaussian_filter


G = 10
time_to_run = np.zeros((3, G))
time_to_run[0] = 1 + np.arange(10)
print(time_to_run[0])

c0 = 1450  
c_max = 2         # m/s  (max speed; use 1650 for skin)
h  = 1e-4                # m    grid spacing (500 pm) — tune to your phantom
S_target = 0.5       # safe Courant number (< 1/sqrt(3) ≈ 0.577)
dt = S_target * h / (1450 * c_max)   # s
time_steps = 2000  // 2
rho_0 = 1000
order = 2

#make initial pressure and velocity grids
N = 256 #normal nodes
N_pml = 100 #pml boundary nodes
size = N + 2 * N_pml
    ######################################################################################################
    #################_set phantom parameters_#############################################################
    ######################################################################################################

P, v = np.zeros((size, size)), np.zeros((2, size, size))
rho = rho_0 * np.ones((size, size))
c_r_max = 1.076

    ######################################################################################################
    ###################_set PML parameters_###############################################################
    ######################################################################################################

sig, psi = np.zeros((2, size)), np.zeros((2, size, size))
L = N_pml * h
sigma_max = -(order + 1) * c0 * np.max(c_r_max) * np.log(1e-6) / (2.0 * L)
for i in range(N_pml):
    xi = (N_pml - i) / N_pml
    sig[0, i] = sigma_max * xi**(order)
    sig[0, -i - 1] = sigma_max * xi**(order)
    sig[1, i] = sigma_max * xi**(order)
    sig[1, -i - 1] = sigma_max * xi**(order)

    ######################################################################################################
    ##############_create initial conditions_#############################################################
    ######################################################################################################

draw = np.zeros((size, size))
    # Tumor parameters: (y_center, x_center, base_radius)
tumors = [
    (N_pml + 7 * N // 12, N_pml + 5 * N // 12, 20),
    (N_pml + 7 * N // 12, N_pml + 7 * N // 12, 20),
    (N_pml + 5 * N // 12, N_pml + 6 * N // 12, 20),
    ]
 # yy and xx represent the row and column index of every pixel
yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing='ij')
# --- 3. Draw the Tumors ---
for (cy, cx, base_radius) in tumors:
    # Distance from the tumor center to every pixel
    dist = np.sqrt((yy - cy)**2 + (xx - cx)**2)
        
    # The actual radius at each angle
    actual_radius = base_radius 
        
    # Create a mask where the distance is less than the actual radius
    tumor_mask = dist < actual_radius
        
    # Set the pressure inside the tumor
    draw[tumor_mask] = 1.0
draw = draw.astype(float)
P = 10 * gaussian_filter(draw, sigma= 1.5)
rho += 50 * np.copy(draw)
c_r = np.ones((size, size)) + (c_r_max - 1) * np.copy(draw)

np.savetxt('data/simple_tumor_density.csv', rho, fmt='%.10g', delimiter=',')
np.savetxt('data/simple_tumor_speed_of_sound.csv', c_r[N_pml:-N_pml, N_pml:-N_pml], fmt='%.10g', delimiter=',')
np.savetxt('data/simple_tumor_initial.csv', P[N_pml:-N_pml, N_pml:-N_pml], fmt='%.10g', delimiter=',')

    ######################################################################################################
    #####################_run simulation_#################################################################
    ######################################################################################################

P_history = np.zeros((time_steps, N, N))
    
sensor_data = np.zeros((time_steps, N))
for t in range(time_steps):
    sensor_data[t, :] = P[-(N_pml + 1), N_pml:-N_pml]
    fdtd.vel_step_grid(P, v, rho, sig)
    fdtd.pressure_step_grid(P, v, rho, c_r, sig, psi)
    P_history[t] = P[N_pml:-N_pml, N_pml:-N_pml]
#save text
np.savetxt('data/simple_tumor_sensor_data.csv', sensor_data, fmt='%.10g', delimiter=',')



ti_fdm = time.time()
p_omega, omega = fdm.fast_fourier_transform('data/simple_tumor_sensor_data.csv')
c_r = pd.read_csv('data/simple_tumor_speed_of_sound.csv', delimiter= ',', header = None).values
c = c_r * c0 * np.ones((len(p_omega[0]), len(p_omega[0])))
p_omega, omega = fdm.band_select(p_omega, omega, 0, 2e6)
pad = 64
Nx = p_omega.shape[1]
c_ref = c.max()
print("N:", N, "steps:", time_steps, "p_omega:", p_omega.shape, "omega_len:", len(omega), "c:", c.shape)
pressure_zero = fdm.FDM_phase_migration(omega, p_omega, c, h, h)
pressure_zero_display = np.real(pressure_zero)[::-1]
tf_fdm = time.time() 

    ##########################################################################
ti_tr = time.time()
sensor_data = pd.read_csv('data/simple_tumor_sensor_data.csv', delimiter= ',', header = None).values
c_r = pd.read_csv('data/simple_tumor_speed_of_sound.csv', delimiter= ',', header = None).values
rho = pd.read_csv('data/simple_tumor_density.csv', delimiter= ',', header = None).values
    

c_r_max = np.max(c_r)
sig, psi = np.zeros((2, size)), np.zeros((2, size, size))
L = N_pml * h
sigma_max = -(order + 1) * c0 * np.max(c_r_max) * np.log(1e-6) / (2.0 * L)
for i in range(N_pml):
    xi = (N_pml - i) / N_pml
    sig[0, i] = sigma_max * xi**(order)
    sig[0, -i - 1] = sigma_max * xi**(order)
    sig[1, i] = sigma_max * xi**(order)
    sig[1, -i - 1] = sigma_max * xi**(order)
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
tf_tr = time.time()

print(tf_fdm - ti_fdm)
print(tf_tr - ti_tr)



for gridincrease in range(1, G + 1):
    c0 = 1450  
    c_max = 2         # m/s  (max speed; use 1650 for skin)
    h  = 1e-4                # m    grid spacing (500 pm) — tune to your phantom
    S_target = 0.5       # safe Courant number (< 1/sqrt(3) ≈ 0.577)
    dt = S_target * h / (1450 * c_max)   # s
    time_steps = gridincrease * 2000  // 2
    rho_0 = 1000
    order = 2

    #make initial pressure and velocity grids
    N = gridincrease * 256 #normal nodes
    N_pml = 100 #pml boundary nodes
    size = N + 2 * N_pml
    ######################################################################################################
    #################_set phantom parameters_#############################################################
    ######################################################################################################

    P, v = np.zeros((size, size)), np.zeros((2, size, size))
    rho = rho_0 * np.ones((size, size))
    c_r_max = 1.076

    ######################################################################################################
    ###################_set PML parameters_###############################################################
    ######################################################################################################

    sig, psi = np.zeros((2, size)), np.zeros((2, size, size))
    L = N_pml * h
    sigma_max = -(order + 1) * c0 * np.max(c_r_max) * np.log(1e-6) / (2.0 * L)
    for i in range(N_pml):
        xi = (N_pml - i) / N_pml
        sig[0, i] = sigma_max * xi**(order)
        sig[0, -i - 1] = sigma_max * xi**(order)
        sig[1, i] = sigma_max * xi**(order)
        sig[1, -i - 1] = sigma_max * xi**(order)

    ######################################################################################################
    ##############_create initial conditions_#############################################################
    ######################################################################################################

    draw = np.zeros((size, size))
    # Tumor parameters: (y_center, x_center, base_radius)
    tumors = [
        (N_pml + 7 * N // 12, N_pml + 5 * N // 12, 20),
        (N_pml + 7 * N // 12, N_pml + 7 * N // 12, 20),
        (N_pml + 5 * N // 12, N_pml + 6 * N // 12, 20),
    ]
    # yy and xx represent the row and column index of every pixel
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing='ij')
    # --- 3. Draw the Tumors ---
    for (cy, cx, base_radius) in tumors:
        # Distance from the tumor center to every pixel
        dist = np.sqrt((yy - cy)**2 + (xx - cx)**2)
        
        # The actual radius at each angle
        actual_radius = base_radius 
        
        # Create a mask where the distance is less than the actual radius
        tumor_mask = dist < actual_radius
        
        # Set the pressure inside the tumor
        draw[tumor_mask] = 1.0
    draw = draw.astype(float)
    P = 10 * gaussian_filter(draw, sigma= 1.5)
    rho += 50 * np.copy(draw)
    c_r = np.ones((size, size)) + (c_r_max - 1) * np.copy(draw)

    np.savetxt('data/simple_tumor_density.csv', rho, fmt='%.10g', delimiter=',')
    np.savetxt('data/simple_tumor_speed_of_sound.csv', c_r[N_pml:-N_pml, N_pml:-N_pml], fmt='%.10g', delimiter=',')
    np.savetxt('data/simple_tumor_initial.csv', P[N_pml:-N_pml, N_pml:-N_pml], fmt='%.10g', delimiter=',')

    ######################################################################################################
    #####################_run simulation_#################################################################
    ######################################################################################################

    P_history = np.zeros((time_steps, N, N))
    
    sensor_data = np.zeros((time_steps, N))
    for t in range(time_steps):
        sensor_data[t, :] = P[-(N_pml + 1), N_pml:-N_pml]
        fdtd.vel_step_grid(P, v, rho, sig)
        fdtd.pressure_step_grid(P, v, rho, c_r, sig, psi)
        P_history[t] = P[N_pml:-N_pml, N_pml:-N_pml]
    #save text
    np.savetxt('data/simple_tumor_sensor_data.csv', sensor_data, fmt='%.10g', delimiter=',')



    ti_fdm = time.time()
    p_omega, omega = fdm.fast_fourier_transform('data/simple_tumor_sensor_data.csv')
    c_r = pd.read_csv('data/simple_tumor_speed_of_sound.csv', delimiter= ',', header = None).values
    c = c_r * c0 * np.ones((len(p_omega[0]), len(p_omega[0])))
    p_omega, omega = fdm.band_select(p_omega, omega, 0, 2e6)
    pad = 64
    Nx = p_omega.shape[1]
    c_ref = c.max()
    print("N:", N, "steps:", time_steps, "p_omega:", p_omega.shape, "omega_len:", len(omega), "c:", c.shape)
    pressure_zero = fdm.FDM_phase_migration(omega, p_omega, c, h, h)
    pressure_zero_display = np.real(pressure_zero)[::-1]
    tf_fdm = time.time() 

    ##########################################################################
    ti_tr = time.time()
    sensor_data = pd.read_csv('data/simple_tumor_sensor_data.csv', delimiter= ',', header = None).values
    c_r = pd.read_csv('data/simple_tumor_speed_of_sound.csv', delimiter= ',', header = None).values
    rho = pd.read_csv('data/simple_tumor_density.csv', delimiter= ',', header = None).values
    

    c_r_max = np.max(c_r)
    sig, psi = np.zeros((2, size)), np.zeros((2, size, size))
    L = N_pml * h
    sigma_max = -(order + 1) * c0 * np.max(c_r_max) * np.log(1e-6) / (2.0 * L)
    for i in range(N_pml):
        xi = (N_pml - i) / N_pml
        sig[0, i] = sigma_max * xi**(order)
        sig[0, -i - 1] = sigma_max * xi**(order)
        sig[1, i] = sigma_max * xi**(order)
        sig[1, -i - 1] = sigma_max * xi**(order)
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
    tf_tr = time.time()

    time_to_run[1, gridincrease - 1] = tf_fdm - ti_fdm
    time_to_run[2, gridincrease - 1] = tf_tr - ti_tr
    print(gridincrease)
    np.savetxt('data/runtimes_increase.csv', time_to_run, fmt='%.10g', delimiter=',')
