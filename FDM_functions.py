import numpy as np
import pandas as pd
import param as par
from numba import njit
from scipy.fft import rfft, rfftfreq


def fast_fourier_transform(filename):
    sensor_data = pd.read_csv(filename, delimiter= ',', header = None).values
    time_steps = len(sensor_data)
    p_omega_pos = rfft(sensor_data, axis=0) 
    omega_pos = 2 * np.pi * rfftfreq(time_steps, d=par.dt)
    p_omega_pos = p_omega_pos[1:]
    omega_pos = omega_pos[1:]
    return np.conjugate(p_omega_pos), omega_pos

def band_select(p_omega, omega, f_min, f_max, taper_frac=0.1):
    f = omega / (2*np.pi)
    keep = (f >= f_min) & (f <= f_max)
    p_omega, f = p_omega[keep], f[keep]

    # cosine taper over the outer taper_frac of the band
    n = len(f)
    nt = max(1, int(taper_frac * n))
    w = np.ones(n)
    ramp = 0.5 * (1 - np.cos(np.pi * np.arange(nt) / nt))
    w[:nt] = ramp
    w[-nt:] = ramp[::-1]

    return p_omega * w[:, None], omega[keep]

@njit
def half_phase_shift(omega, p, c, dz):
    return p * np.exp(-1j * omega * dz / (2 * c))

@njit (fastmath= True, cache= True)
def thomas(a,b,c,d):
    N = len(a)
    cp = np.zeros(N,dtype=np.complex128)   
    dp = np.zeros(N,dtype=np.complex128)   
    X = np.zeros(N,dtype=np.complex128)    
    cp[0] = c[0]/b[0]                  
    dp[0] = d[0]/b[0]                
    #Forward Sweep
    for i in np.arange(1,(N),1):
        dnum = b[i] - a[i] * cp[i-1]   
        cp[i] = c[i]/dnum               
        dp[i] = (d[i]-a[i] * dp[i-1])/dnum    
    # Back substitution
    X[(N-1)] = dp[N-1]                  
    for i in np.arange((N-2),-1,-1):    
        X[i] = dp[i] - cp[i]*X[i+1]

    return X

@njit
def lateral_step(omega, p, c, dx, dz):
    a = -1j * c * dz / (4 * omega * dx ** 2)
    b = (c ** 2) / (omega ** 2 * 4*dx ** 2)

    upper, lower = np.zeros(len(a), np.complex128), np.zeros(len(a), np.complex128)
    middle = 1 - 2 * (b - a)
    lower[1:] = (b - a)[1:] 
    upper[:-1] = (b - a)[:-1] 
    p_mod = np.zeros(len(p) + 2, np.complex128)
    p_mod[1:-1] = p

    d_vector = (1 - 2*(b + a)) * p + (b + a) * (p_mod[2:] + p_mod[:-2])
    return thomas(lower, middle, upper, d_vector)

@njit
def run_over_depth(omega, p0, c, dx, dz):
    p_omega = np.zeros((len(c), len(c[0])), np.complex128)
    p_omega[0] = p0    
    for z in range(len(c) - 1):
        c_z = c[z]
        p = half_phase_shift(omega, p_omega[z], c_z, dz)
        p = lateral_step(omega, p, c_z, dx, dz)
        p_omega[z + 1] = half_phase_shift(omega, p, c_z, dz)
    return p_omega

@njit (parallel= True)
def FDM_phase_migration(omega, p, c, dx, dz):
    P = np.zeros((len(omega), len(c), len(c[0])), np.complex128)
    #integrates over each omega
    for i in range(len(omega)):
        P[i] = run_over_depth(omega[i], p[i], c, dx, dz)
    return P.sum(axis=0)



