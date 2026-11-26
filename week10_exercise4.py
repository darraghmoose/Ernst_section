import numpy as np
import matplotlib.pyplot as plt
import astropy.io.ascii as ascii 
from astropy.cosmology import FlatLambdaCDM 
import scipy

#define function to accept redshift, H0 and Omega and returns distance

def calculate_distance(z, H, Omega0):
    #initialise the cosmology
    cosmo = FlatLambdaCDM(H, Omega0)
    d = cosmo.luminosity_distance(z)

    return d

z_range = np.linspace(0, 2, 100)
H=np.linspace(55, 75, 5)
omega=np.linspace(0, 1.0, 4)

fig1 = plt.figure(1, figsize=(10,8))
for i in range(len(omega)):
    plt.subplot(2,2,i+1)
    plt.title(f"Omega0 = {omega[i]:.2f}")
    for j in range(len(H)):
        d = calculate_distance(z_range, H[j], omega[i])
        plt.plot(z_range, d, label=f"H={H[j]}")
        plt.legend()
fig1.supxlabel("Redshift")
fig1.supylabel("Distance [Mpc]")
plt.savefig("images/week10_ex4.pdf")
plt.show()
