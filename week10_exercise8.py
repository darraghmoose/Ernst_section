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

# def normalise_chi_red():


#     return norm_chi_array

def fit_1_param(model, z, d, d_err, H_array):
    chi2_list = []
    for H_value in H_array:
        chi2_list.append(chi_square(d, d_err, model(z, H_value)))
    chi2_array = np.array(chi2_list)
    min_chi_index = np.argmin(chi2_array)

    #adjust each d_err st it give reduced chi2 =1. Only care about H_best
    #want chi_square(d, new_d_err, model(z, H_best)) / len(d)-1 = 1

    

    inside = H_array[chi2_array <= chi2_array[min_chi_index] + 1]   #values within 1 sigma for 1 parameter

    return chi2_array, chi2_array[min_chi_index], H_array[min_chi_index], np.min(inside), np.max(inside)

def fit_2_param(z, d, d_err, H_array, omega_array):
    chi2_grid, chi2_best, H_best, omega_best = find_best_fit_parameters(z, H_array, omega_array, d, d_err)
    nu = len(d) -2
    #get uncertainties
    H_low, H_high, omega_low, omega_high = find_uncertainties(chi2_grid, chi2_best, H_array, omega_array, 1.0)
    print(f'LambdaCDM \nH = {H_best:.2f} (+{H_high-H_best:.2f} / -{H_best-H_low:.2f})')
    print(f'Omega = {omega_best:.2f} (+{omega_high-omega_best:.2f} / -{omega_best-omega_low:.2f})')
    print(f'Min Chi2: \t{chi2_best:.3f} \nReduced Chi2: \t{chi2_best/nu:.3f}\n')

    #plots here
    """
    fig1, ax1 = plt.subplots() 
    cmap = plt.get_cmap('viridis').copy()   #type: ignore
    cmap.set_over('white')  
    mesh = ax1.pcolormesh(omega_array, H_array, chi2_grid, vmax=85, vmin=20, cmap=cmap)
    fig1.colorbar(mesh, ax=ax1) #type: ignore
    ax1.contour(omega_array, H_array, chi2_grid, [chi2_best+2.3, chi2_best+6.17, chi2_best+11.8])
    ax1.set_title("chi^2")
    ax1.set_ylabel(r'$H_0$ [Km/s/MPc]')
    ax1.set_xlabel("Omega_0")
    fig1.savefig("images/week10_ex5.pdf")

    #Model fit to data
    fig2, ax2 = plt.subplots() 
    redshift_array = np.linspace(0, 0.1, 200)
    best_model = lambdaCDM_distance(redshift_array, H_best, omega_best)
    ax2.errorbar(redshift, d, yerr=d_err, fmt='ko')
    ax2.set_xlabel("Redshift")
    ax2.set_ylabel("Distance [Mpc]")
    ax2.plot(redshift_array, best_model)

    #residuals 
    fig3, ax3 = plt.subplots() 
    residuals =  d - lambdaCDM_distance(redshift, H_best, omega_best)
    ax3.errorbar(redshift, residuals, yerr=d_err, fmt='ko')
    ax3.set_xlabel("Redshift")
    ax3.set_ylabel("Residual distance [Mpc]")
    plt.show()
    """
    return None


def fit_models(z, d, d_err):
    #iterate through models with one parameter
    H_array=np.linspace(74-20, 74+20, 100)
    models = {
    "Linear": linear_distance,
    "Massless": massless_distance,
    "Mass Dominated": mass_dom_distance,
    }

    for name, fit in models.items():
        chi2, min_chi2, H_best, H_low, H_high = fit_1_param(fit, z, d, d_err, H_array)
        #calculate nu for reduced chi2
        nu = len(d) -1
        #print results at 1 sigma error
        print(f'{name} \nH:\t\t{H_best:.2f} (+{H_high-H_best:.2f} / -{H_best-H_low:.2f})')
        print(f'Min Chi2: \t{min_chi2:.3f} \nReduced Chi2: \t{min_chi2/nu:.3f}\n')


        
        new_d_err = d_err/(min_chi2/nu) #rerun chi2 on new model. min chi2 should = 1



        chi2_norm, min_chi2_norm, H_best_norm, H_low_norm, H_high_norm = fit_1_param(fit, z, d, new_d_err, H_array)
        #display results for new normalised array
        print(f'{name} - Normalised \nH:\t\t{H_best_norm:.2f} (+{H_high_norm-H_best_norm:.2f} / -{H_best_norm-H_low_norm:.2f})')
        print(f'Min Chi2: \t{min_chi2_norm:.3f} \nReduced Chi2: \t{min_chi2_norm/nu:.3f}\n')

        """
        fig1, ax1 = plt.subplots() 
        redshift_array = np.linspace(0, 1.0, 200)
        best_model = fit(redshift_array, H_best)
        ax1.errorbar(redshift, d, yerr=new_d_err, fmt='ko')
        ax1.set_xlabel("Redshift")
        ax1.set_ylabel("Distance [Mpc]")
        ax1.plot(redshift_array, best_model)
        plt.show()
        """
    #model with 2 parameters
    omega_array = np.linspace(0, 1, 100)
    fit_2_param(z, d, d_err, H_array, omega_array)


#read data from file & generate data points to compare model against
data = ascii.read('SNIafull.dat')
redshift, d, d_err = import_data(data)

# #isolate redshifts <0.1
# low_redshift_mask = (redshift < 0.1)
# redshift = redshift[low_redshift_mask]
# d = d[low_redshift_mask]
# d_err = d_err[low_redshift_mask]

#calculate best fits for each model
fit_models(redshift, d, d_err)