import matplotlib.pyplot as plt
import pandas as pd


run_time_stuff = pd.read_csv('data/runtimes_increase.csv', delimiter= ',', header = None).values

grid_scaling = run_time_stuff[0]
run_time_fdm = run_time_stuff[1]
run_time_tr = run_time_stuff[2]

axis_stuff = {'family': 'serif',
        'color':  'black',
        'weight': 'normal',
        'size': 22,
        }

title = {'family': 'serif',
        'color':  'black',
        'weight': 'normal',
        'size': 28,
        }


plt.scatter(grid_scaling, run_time_fdm , color = "#3E84A5", label= 'FDM with PSM')
plt.scatter(grid_scaling, run_time_tr , color = "#BC3A38", label= r'FDTD Time Reversal')
plt.xlabel('Scaling Factor', fontdict= axis_stuff) 
plt.ylabel(r'time to run (s)', fontdict= axis_stuff)
plt.legend(loc = 'best', fontsize = '24')
plt.xticks(fontsize = '22')
plt.yticks(fontsize = '22')
plt.title(f'Time to Run vs Scaling Factor', fontdict= title)
plt.show()