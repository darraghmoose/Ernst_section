import numpy as np
import matplotlib.pyplot as plt
import astropy.io.ascii as ascii 
from astropy.cosmology import FlatLambdaCDM 
from scipy.optimize import curve_fit

#global constants
c = 299792.458 #Km/s

def magnitude_to_distance(m, m_err):
    M = -19.0
    M_err = 0.4
    d_mpc = 10 ** (((m - M)/5) + 1) * 1E-6
    unc_d_mpc = np.log(10)/5 * d_mpc * np.sqrt(np.square(m_err) + M_err**2)
    return d_mpc, unc_d_mpc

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

def fit_1_param(model, z, d, d_err, H_array):
    chi2_list = []
    for H_value in H_array:
        chi2_list.append(chi_square(d, d_err, model(z, H_value)))
    chi2_array = np.array(chi2_list)
    min_chi_index = np.argmin(chi2_array)
    inside = H_array[chi2_array <= chi2_array[min_chi_index] + 1]   #values within 1 sigma for 1 parameter

    return chi2_array, chi2_array[min_chi_index], H_array[min_chi_index], np.min(inside), np.max(inside)

def AIC_test(chi2, params):
    return chi2 + 2*params
def AIC_cor_test(chi2, n, params):
    return (chi2 + 2*params + (2*params * (params+1))/(n - params - 1))
def BIC_test(chi2, n, params):
    return chi2 + np.log(n)*params

def fit_models(z, d, d_err):
    #ranges to check over
    H_array=np.linspace(60, 80, 100)    
    omega_array = np.linspace(0, 1, 100)

    #models with 1 parameter
    models = {
    "Massless": massless_distance,
    "Mass Dominated": mass_dom_distance,
    }

    print('Model\t   #Parameters\tNu\tChi2 min\tReduced chi2 min\tAIC\tBIC\tAIC corrected')
    H_bounds = [60, 80]
    omega_bounds = [0, 1]
    for name, fit in models.items():
        params, param_cov = curve_fit(fit, z, d, sigma=d_err, bounds=[H_bounds[0], H_bounds[-1]])
        params_err = np.sqrt(np.diag(param_cov)) #1 stdev
        chi_min = chi_square(d, d_err, fit(z, *params)) #only find best chi2, not whole grid
        nu = len(d)-len(params)
        reduced_chi2 = chi_min/nu
  
        BIC_value = BIC_test(chi_min, len(d), len(params))
        AIC_value = AIC_test(chi_min, len(params))
        AIC_cor_value = AIC_cor_test(chi_min, len(d), len(params))
        
        #display results
        print(f'{name}\t{len(params)}\t{nu}\t{chi_min:.1f}\t\t{reduced_chi2:.2f}\t\t\t{AIC_value:.1f}\t{BIC_value:.1f}\t{AIC_cor_value:.1f}')
   
    #models with 2 parameters
    models = {
    "LambdaCDM": lambdaCDM_distance,
    }
    for name, fit in models.items():
        params, param_cov = curve_fit(fit, z, d, sigma=d_err, bounds=([H_bounds[0], omega_bounds[0]], [H_bounds[-1], omega_bounds[-1]]))
        params_err = np.sqrt(np.diag(param_cov)) #1 stdev
        chi_min = chi_square(d, d_err, fit(z, *params)) #only find best chi2, not whole grid
        nu = len(d)-len(params)
        reduced_chi2 = chi_min/nu
 
        BIC_value = BIC_test(chi_min, len(d), len(params))
        AIC_value = AIC_test(chi_min, len(params))
        AIC_cor_value = AIC_cor_test(chi_min, len(d), len(params))
        
        #display results
        print(f'{name}\t{len(params)}\t{nu}\t{chi_min:.1f}\t\t{reduced_chi2:.2f}\t\t\t{AIC_value:.1f}\t{BIC_value:.1f}\t{AIC_cor_value:.1f}')

#import data
data = ascii.read('SNIafull.dat')
z = data['z']           #type:ignore
m = data['mag']         #type:ignore
m_err = data['e_mag']   #type:ignore
d, d_err = magnitude_to_distance(m, m_err)

#fit models to data
fit_models(z, d, d_err)