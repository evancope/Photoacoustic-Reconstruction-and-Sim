import param as par
from numba import njit

S = par.c0 * par.dt / par.h #calculate the courant number
s = 2 * S / par.c0 #modified courant number
c0 = par.c0
dt = par.dt
h = par.h


# 3D FDTD
@njit
def vel_step(m, n, P, v, rho, sig):
    v_x = v[0, m, n] - s * (P[m + 1, n] - P[m, n]) / (rho[m + 1, n] + rho[m, n])
    v_y = v[1, m, n] - s * (P[m, n + 1] - P[m, n]) / (rho[m, n + 1] + rho[m, n])
    #sigma for pml boundary conditions
    sig_face_x = 0.5 * (sig[0, m] + sig[0, m+1])
    v[0, m, n] = v_x / (1 + sig_face_x * dt)
    sig_face_x = 0.5 * (sig[1, n] + sig[1, n+1])
    v[1, m, n] = v_y / (1 + sig_face_x * dt)

@njit
def P_step(m, n, P, v, rho, c_r, sig, psi):
    b = -rho[m,n] * ((c0 * c_r[m,n])**2) / h
    dv_x = v[0,m,n] - v[0,m-1,n]
    dv_y = v[1,m,n] - v[1,m,n-1]
    
    # psi update
    psi[0,m,n] += dt * b * sig[0, m] * dv_x
    psi[1,m,n] += dt * b * sig[1, n] * dv_y

    sigma_total = sig[0, m] + sig[1, n]

    # implicit decay
    P[m,n] = (P[m,n]
             + dt * b * (dv_x + dv_y)
             + dt * (psi[0,m,n] + psi[1,m,n])) \
            / (1.0 + sigma_total * dt)

@njit
def vel_step_grid(P, v, rho, sig):
    for m in range(len(P[0]) - 1):
        for n in range(len(P[0]) - 1):
                vel_step(m, n, P, v, rho, sig)

@njit
def pressure_step_grid(P, v, rho, c_r, sig, psi):
    for m in range(1, len(P[0])):
        for n in range(1, len(P[0])):
                P_step(m, n, P, v, rho, c_r, sig, psi)

