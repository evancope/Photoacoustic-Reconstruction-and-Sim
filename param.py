import numpy as np
# param.py
c0 = 1450  
c_max = 2         
h  = 1e-4                
S_target = 0.5       
dt = S_target * h / (1450 * c_max)   # s
time_steps =  2000  // 2
rho_0 = 1000
order = 2

#make initial pressure and velocity grids
N = 256 * 4  #normal nodes
N_pml = 100 #pml boundary nodes
size = N + 2 * N_pml

