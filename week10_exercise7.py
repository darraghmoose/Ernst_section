import numpy as np
import matplotlib.pyplot as plt
import astropy.io.ascii as ascii 
from astropy.cosmology import FlatLambdaCDM 
import scipy

#global constants
c = 299792.458 #Km/s

def import_data(data):
    z = data['z']           #type:ignore
    m = data['mag']         #type:ignore
    m_err = data['e_mag']   #type:ignore
    d, d_err = magnitude_to_distance(m, m_err)
    return z, d, d_err

def magnitude_to_distance(m, m_err):
    M = -19.0
    M_err = 0.4
    d_mpc = 10 ** (((m - M)/5) + 1) * 1E-6
    unc_d_mpc = np.log(10)/5 * d_mpc * np.sqrt(np.square(m_err) + M_err**2)
    return d_mpc, unc_d_mpc

def linear_distance(z, H):
    return c*z/H
def massless_distance(z, H):
    return c*z/H * (1 + z/2)
def mass_dom_distance(z, H):
    return 2*c/H * (1 + z - np.sqrt(1+z))

def lambdaCDM_distance(z, H, Omega0):
    cosmo = FlatLambdaCDM(H, Omega0)   
    d = cosmo.luminosity_distance(z)
    return d.value

def chi_square(data_point, uncertainty, fit):
    return np.sum(np.square((data_point - fit))/ np.square(uncertainty))

def gen_chi2_array(z, h_values, omega_values, data, data_err):
    chi2 = np.zeros((len(h_values),len(omega_values))) #initialised array to store data

    for H_value in range(len(h_values)):    #iterate over rows
        for omega_value in range(len(omega_values)):    #iterate over columns
            model_d = lambdaCDM_distance(z, h_values[H_value], omega_values[omega_value]) #d given by lambdaCDM model
            chi2[H_value][omega_value] = chi_square(data, data_err, model_d)    #calculate & save chi2 value compared to actual values

    return chi2

def find_best_fit_parameters(z, h_values, omega_values, data, data_err):
    #generate chi2 array
    chi2_array = gen_chi2_array(z, h_values, omega_values, data, data_err)

    min_chi2_index = np.argmin(chi2_array)
    min_chi2 = chi2_array.flatten()[min_chi2_index] 
    best_H = h_values[min_chi2_index//len(omega_values)]
    best_omega = omega_values[min_chi2_index%len(omega_values)]

    return chi2_array, min_chi2, best_H, best_omega

def find_uncertainties(chi2_array, min_chi2, h_values, omega_values, delta_chi2):
    mask = (chi2_array <= min_chi2 + delta_chi2)

    #find acceptable H
    rows_inside = mask.any(axis=1)
    h_inside = h_values[rows_inside]
    h_min, h_max = h_inside.min(), h_inside.max()

    #find acceptable omega
    columns_inside = mask.any(axis=0)
    omega_inside = omega_values[columns_inside]
    omega_min, omega_max = omega_inside.min(), omega_inside.max()

    return h_min, h_max, omega_min, omega_max

def chi2_red(chi2, deg_freedom):
    reduced_chi2 = chi2 / deg_freedom
    return reduced_chi2    




#read data from file & generate data points to compare model against
data = ascii.read('SNIafull.dat')
redshift, d, d_err = import_data(data)

#isolate redshifts <0.1
redshift_list_below_bools = (redshift < 0.1)
redshift = redshift[redshift_list_below_bools]
d = d[redshift_list_below_bools]
d_err = d_err[redshift_list_below_bools]


#parameter boundaries for model
H=np.linspace(74-30, 74+30, 121)
omega=np.linspace(0, 1.0, 61)

models = {
    "linear": linear_distance,
    "massless": massless_distance,
    "mass_dom": mass_dom_distance,
    "lambdaCDM": lambdaCDM_distance,
}

#find optimal chi2 values
chi2_results, chi2_best, H_best, omega_best = find_best_fit_parameters(redshift, H, omega, d, d_err)
min_chi2 = np.min(chi2_results)

#display uncertainties
accuracies = [2.30, 6.17, 11.8]
for i in range(len(accuracies)):
    H_low, H_high, omega_low, omega_high = find_uncertainties(chi2_results, chi2_best, H, omega, accuracies[i])
    print(f'{i+1}\u03c3')
    print(f'H = {H_best:.2f} +{(H_high-H_best):.2f} / -{(H_best-H_low):.2f}')
    print(f'Omega = {omega_best:.2f} +{(omega_high-omega_best):.2f} / -{(omega_best-omega_low):.2f}')


#plot colour map 
fig1, ax1 = plt.subplots()
cmap = plt.get_cmap('viridis').copy()   #type: ignore
cmap.set_over('white')  
mesh = ax1.pcolormesh(omega, H, chi2_results, vmax=125, vmin=20)#, cmap=cmap)
fig1.colorbar(mesh, ax=ax1) #type: ignore
ax1.contour(omega, H, chi2_results, [min_chi2+2.3])#, min_chi2+6.17, min_chi2+11.8])
ax1.set_title(r"$\chi^2$")
ax1.set_ylabel(r'$H_0$ [Km/s/MPc]')
ax1.set_xlabel(r"$\Omega_0$")
fig1.savefig("images/week10_ex7_colourmesh.pdf")

fig2, ax2 = plt.subplots()
redshift_array = np.linspace(0, 0.1, 100)
best_model = lambdaCDM_distance(redshift_array, H_best, omega_best)
plt.plot(redshift_array, best_model)
plt.errorbar(redshift, d, yerr=d_err, fmt='ko')
plt.xlim(0, 0.1)
#plt.ylabel()
plt.savefig("images/week10_ex7.pdf_model_fit.pdf")

plt.figure(3)
residuals = lambdaCDM_distance(redshift, H_best, omega_best) - d
plt.errorbar(redshift, residuals, yerr=d_err, fmt='ko')
plt.xlim(0, 0.1)
plt.savefig("images/week10_ex7.pdf_residuals.pdf")
plt.show()