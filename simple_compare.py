import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

axis_stuff = {'family': 'serif',
        'color':  'black',
        'weight': 'normal',
        'size': 10,
        }

title = {'family': 'serif',
        'color':  'black',
        'weight': 'normal',
        'size': 18,
        }

FDM = pd.read_csv('data/FDM_simple.csv', delimiter= ',', header = None).values
TR = pd.read_csv('data/TR_simple.csv', delimiter= ',', header = None).values
true_image = pd.read_csv('data/simple_tumor_initial.csv', delimiter= ',', header = None).values

fig, axs = plt.subplots(1, 3, figsize=(10, 6))
for ax, img, name, vmin in [(axs[0], true_image, 'Actual Initial', 0),
                            (axs[1], TR, 'Time Reversal', 0),
                            (axs[2], FDM, 'FDM with PSM', 0)]:
    im = ax.imshow(img, cmap='magma', origin='lower',
                   vmin=vmin, vmax=np.abs(img).max())
    ax.set_title(name, fontdict = title)
    #fig.colorbar(im, ax=ax)
plt.show()