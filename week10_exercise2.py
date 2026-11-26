import numpy as np
import matplotlib.pyplot as plt
import astropy.io.ascii as ascii 
from astropy.cosmology import FlatLambdaCDM 

#constants
c = 299792.458 #Km/s

def magnitude_to_distance(m, m_err):
    M = -19.0
    M_err = 0.4
    d_mpc = 10 ** (((m - M)/5) + 1) * 1E-6
    unc_d_mpc = np.log(10)/5 * d_mpc * np.sqrt(np.square(m_err) + M_err**2)
    return d_mpc, unc_d_mpc

def least_squares(x, y):
    N = len(x)
    Sx = np.sum(x)
    Sy = np.sum(y)
    Sxy = np.sum(x*y)
    Sxx = np.sum(x**2)
    #calculate slope & intercept
    slope = (N*Sxy - Sx*Sy) / (N*Sxx - Sx**2)
    intercept = (Sxx*Sy - Sx*Sxy) / (N*Sxx - Sx**2)
    
    return slope, intercept

def calculate_H(z, d):
    velocity = c * z  #supernova velocity in Km/s 
    inverse_H, inverse_intercept = least_squares(velocity, d)
    
    #find H value
    H = 1/inverse_H
    return H

def linear_distance(z, H):
    return c*z/H
def massless_distance(z, H):
    return c*z/H * (1 + z/2)
def mass_dom_distance(z, H):
    return 2*c/H * (1 + z - np.sqrt(1+z))

def chi_square(data_point, uncertainty, fit):

    return np.sum(np.square((data_point - fit))/ np.square(uncertainty))


#read data from file
data = ascii.read('SNIafull.dat')
redshift = data['z']             #type:ignore
apparent_m = data['mag']         #type:ignore
apparent_m_err = data['e_mag']   #type:ignore

d, d_err = magnitude_to_distance(apparent_m, apparent_m_err)
H = calculate_H(redshift, d)

H_guess = np.linspace(H-5, H+45, 400) #adjust bounds as needed
linear_chi_values = []
massless_chi_values = []
mass_dom_chi_values = []

#calculate chi^2
for H_trial in H_guess:
    linear_chi_values.append(chi_square(d, d_err, linear_distance(redshift, H_trial)))
    massless_chi_values.append(chi_square(d, d_err, massless_distance(redshift, H_trial)))
    mass_dom_chi_values.append(chi_square(d, d_err, mass_dom_distance(redshift, H_trial)))

linear_best_H = H_guess[np.argmin(linear_chi_values)];      linear_min_chi = np.min(linear_chi_values)   
massless_best_H = H_guess[np.argmin(massless_chi_values)];  massless_min_chi = np.min(massless_chi_values)   
mass_dom_best_H = H_guess[np.argmin(mass_dom_chi_values)];  mass_dom_min_chi = np.min(mass_dom_chi_values)   

#print min H_0 per model
print(f'Linear model: \t\tH_0={linear_best_H:.1f} Km/s/MPc\tChi^2={linear_min_chi:.1f}')
print(f'Massless model: \tH_0={massless_best_H:.1f} Km/s/MPc\tChi^2={massless_min_chi:.1f}')
print(f'Mass dominated model: \tH_0={mass_dom_best_H:.1f} Km/s/MPc\tChi^2={mass_dom_min_chi:.1f}')

#plot chi squared against H value
plt.plot(H_guess, linear_chi_values, label='Linear')
plt.plot(H_guess, massless_chi_values, label='Massless')
plt.plot(H_guess, mass_dom_chi_values, label='Mass Dominated')
plt.xlabel(r'$H_0$ [Km/s/MPc]')
plt.ylabel(r"$\chi^2$")
plt.legend()
plt.show()