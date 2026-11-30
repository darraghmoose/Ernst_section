import numpy as np
import matplotlib.pyplot as plt
import astropy.io.ascii as ascii 
from astropy.cosmology import FlatLambdaCDM 
from scipy.optimize import curve_fit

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

def gen_chi2_array(z, h_values, omega_values, data, data_err):  #could rewrite to take in model and arbitrary parameters, not just h and omega?
    chi2 = np.zeros((len(h_values),len(omega_values))) #initialised array to store data

    for H_value in range(len(h_values)):    #iterate over rows
        for omega_value in range(len(omega_values)):    #iterate over columns
            model_d = lambdaCDM_distance(z, h_values[H_value], omega_values[omega_value]) #d given by lambdaCDM model
            chi2[H_value][omega_value] = chi_square(data, data_err, model_d)    #calculate & save chi2 value compared to actual values

    return chi2

def find_best_fit_parameters(z, h_range, omega_range, data, data_err):
    #generate chi2 array
    chi2_array = gen_chi2_array(z, h_range, omega_range, data, data_err)

    #find best fit regions
    min_chi2_index = np.argmin(chi2_array)
    min_chi2 = chi2_array.flatten()[min_chi2_index] 
    best_H = h_range[min_chi2_index//len(omega_range)]
    best_omega = omega_range[min_chi2_index%len(omega_range)]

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

def fit_1_param(model, z, d, d_err, H_array):
    chi2_list = []
    for H_value in H_array:
        chi2_list.append(chi_square(d, d_err, model(z, H_value)))
    chi2_array = np.array(chi2_list)
    min_chi_index = np.argmin(chi2_array)
    inside = H_array[chi2_array <= chi2_array[min_chi_index] + 1]   #values within 1 sigma for 1 parameter

    return chi2_array, chi2_array[min_chi_index], H_array[min_chi_index], np.min(inside), np.max(inside)

def fit_2_param(z, d, d_err, H_array, omega_array):
    #generate chi2 array
    chi2_array = gen_chi2_array(z, H_array, omega_array, d, d_err)

    #find best fit arguements
    min_chi2_index = np.argmin(chi2_array)
    chi2_best = chi2_array.flatten()[min_chi2_index] 
    H_best = H_array[min_chi2_index//len(omega_array)]
    omega_best = omega_array[min_chi2_index%len(omega_array)]

    #get uncertainties
    H_low, H_high, omega_low, omega_high = find_uncertainties(chi2_array, chi2_best, H_array, omega_array, 2.3) #1.0 or 2.3?

    return chi2_array, chi2_best, H_best, H_low, H_high, omega_best, omega_low, omega_high

def fit_models_1_param(z, d, d_err):
    models = {
    "Linear": linear_distance,
    "Massless": massless_distance,
    "Mass Dominated": mass_dom_distance,
    }

    for name, fit in models.items():
        params, param_cov = curve_fit(fit, z, d, sigma=d_err)
        # print(params)
        params_err = np.sqrt(np.diag(param_cov)) #1 stdev
        # print(params_err)
        print(f'{name}\nH:\t{params[0]:.2f} +/- {params_err[0]:.2f}\n')


def fit_models_2_param(z, d, d_err):
    models = {
    "LambdaCDM": lambdaCDM_distance,
    }

    for name, fit in models.items():
        params, param_cov = curve_fit(fit, z, d, sigma=d_err, bounds=([50, 0], [100, 1]))
        # print(params)
        params_err = np.sqrt(np.diag(param_cov)) #1 stdev
        # print(params_err)
        print(f'{name}\nH:\t{params[0]:.2f} +/- {params_err[0]:.2f}\n')
        print(f'Omega:\t{params[1]:.2f} +/- {params_err[1]:.2f}\n')

#read data from file & generate data points to compare model against
data = ascii.read('SNIafull.dat')
redshift, d, d_err = import_data(data)

#calculate best fits for each model
fit_models_1_param(redshift, d, d_err)
fit_models_2_param(redshift, d, d_err)