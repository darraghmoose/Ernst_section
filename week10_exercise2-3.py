import numpy as np
import matplotlib.pyplot as plt
import astropy.io.ascii as ascii 
from astropy.cosmology import FlatLambdaCDM 
import scipy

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
    v = c * z  #supernova velocity in Km/s 
    inverse_H, inverse_intercept = least_squares(v, d)
    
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

#save models in disctionaty
fit_models = {
    "Linear": linear_distance,
    "Massless": massless_distance,
    "Mass Dominated": mass_dom_distance
}

#dictionaries to store best values
chi_values = {}
best_H = {}
min_chi = {}

#iterate through models 
for name, model in fit_models.items():
    chi_list = []
    #find best H value with lowest chi2
    for H_trial in H_guess:
        chi=chi_square(d, d_err, model(redshift, H_trial))
        chi_list.append(chi)
    #save best values
    chi_values[name] = np.array(chi_list)
    best_H[name] = H_guess[np.argmin(chi_values[name])]
    min_chi[name] = np.min(chi_values[name])

#get best values with min chi values
linear_best_H, linear_min_chi     = best_H["Linear"], min_chi["Linear"]
massless_best_H, massless_min_chi = best_H["Massless"], min_chi["Massless"]
mass_dom_best_H, mass_dom_min_chi = best_H["Mass Dominated"], min_chi["Mass Dominated"]   

#print min H_0 per model
print(f'Linear model: \t\tH_0={linear_best_H:.1f} Km/s/MPc\tChi^2={linear_min_chi:.1f}')
print(f'Massless model: \tH_0={massless_best_H:.1f} Km/s/MPc\tChi^2={massless_min_chi:.1f}')
print(f'Mass dominated model: \tH_0={mass_dom_best_H:.1f} Km/s/MPc\tChi^2={mass_dom_min_chi:.1f}')

#plot chi squared against H value
plt.plot(H_guess, chi_values["Linear"],   label='Linear')
plt.plot(H_guess, chi_values["Massless"], label='Massless')
plt.plot(H_guess, chi_values["Mass Dominated"], label='Mass Dominated')
plt.xlabel(r'$H_0$ [Km/s/MPc]')
plt.ylabel(r"$\chi^2$")
plt.legend()
#plt.show()

"""
Results:
Model           Min Chi2
-------------------------
linear:         Chi2=41.2
Massless:       Chi2=23.8
Mass dominated  Chi2=30.6
-------------------------

Based on the Min chi2 value the massless universe model is the best fit to the data
"""
prob = scipy.stats.chi2.cdf(x=np.linspace(0, 10, 100), df=1)
plt.figure(2)
plt.plot(np.linspace(0, 10, 100), prob)
plt.show()


#Example for how to calculate the distance for a given z, H0 and Omega0
H0=72. #km/s/MPc
Omega0=1.0 #Matter dominated universe
z_trial=0.35 #z for this demonstration
cosmo=FlatLambdaCDM(H0,Omega0) #Initialise the cosmology with the
print("------------------------------")
print(cosmo.luminosity_distance(0.35)) #Print the distance including units.
print(cosmo.luminosity_distance(0.35).value) #Print the distance excluding units.