import numpy as np
import matplotlib.pyplot as plt
import astropy.io.ascii as ascii #
from astropy.cosmology import FlatLambdaCDM 

def unweighted_least_squares(x, y):
    N = len(x)
    Sx = np.sum(x)
    Sy = np.sum(y)
    Sxy = np.sum(x*y)
    Sxx = np.sum(x**2)

    #calculae slope & intercept
    m = (N*Sxy - Sx*Sy) / (N*Sxx - Sx**2)
    c = (Sxx*Sy - Sx*Sxy) / (N*Sxx - Sx**2)
    
    return m, c

def weighted_least_squares(x, y, y_err):
    unc_y=y_err*np.ones_like(x)
    if len(unc_y)==1:
        S=len(x)*unc_y
    else:
        S=np.sum(1/unc_y**2)

    Sx = np.sum(x/unc_y**2)
    Sy = np.sum(y/unc_y**2)
    Sxy = np.sum(x*y/unc_y**2)
    Sxx = np.sum(x**2/unc_y**2)

    #calculate slope & intercept
    m = (S*Sxy - Sx*Sy) / (S*Sxx - Sx**2)
    c = (Sxx*Sy - Sx*Sxy) / (S*Sxx - Sx**2)

    #weighted uncertainties
    m_err = np.sqrt(S / (S*Sxx - Sx**2))
    c_err = np.sqrt(Sxx / (S*Sxx - Sx**2))
    
    return m, m_err, c, c_err


def magnitude_to_distance(m, m_err):
    M = -19.0
    M_err = 0.4
    d_mpc = 10 ** (((m - M)/5) + 1) * 1E-6
    unc_d_mpc = np.log(10)/5 * d_mpc * np.sqrt(np.square(m_err) + M_err**2)
    return d_mpc, unc_d_mpc


def calculate_H_unweighted(z, m, m_err):
    c = 299792  #Km/s
    velocity = c * z  #supernova velocity in Km/s 

    #find distances from magnitude
    d, d_err = magnitude_to_distance(m, m_err)

    #calculate best fit to this data
    inverse_H, inverse_H_err, inverse_intercept, inverse_intercept_err = weighted_least_squares(velocity, d, d_err)

    fit = inverse_H*velocity + inverse_intercept

    
    #find H value
    H = 1/inverse_H
    H_err = inverse_H_err/inverse_H**2

    H_intercept = 1/inverse_intercept
    H_intercept_err = inverse_intercept_err/inverse_intercept**2
    

    print(f'H = {H} +/- {H_err}')
    print(f'Intercept = {H_intercept} +/- {H_intercept_err}')

    #plotting figures
    plt.figure(1)
    plt.errorbar(velocity, d, yerr=d_err, fmt='ko')
    plt.plot(velocity, fit)
    plt.ylabel("Distance [$MPc$]")
    plt.xlabel("Velocity [$Km/s$]")

    #Calculate residuals
    residuals = d - fit
    plt.figure(2)
    plt.errorbar(velocity, residuals, yerr=d_err, fmt='ko')
    plt.show()



def calculate_H_weighted(z, m, m_err):
    c = 299792  #Km/s
    velocity = c * z  #supernova velocity in Km/s 

    #find distances from magnitude
    d, d_err = magnitude_to_distance(m, m_err)

    #calculate best fit to this data
    inverse_H, inverse_H_err, inverse_intercept, inverse_intercept_err = weighted_least_squares(velocity, d, d_err)

    fit = inverse_H*velocity + inverse_intercept
    
    #find H value
    H = 1/inverse_H
    H_err = inverse_H_err/inverse_H**2
    

    print(f'H = {H} +/- {H_err}')

    #plotting figures
    plt.figure(1)
    plt.errorbar(velocity, d, yerr=d_err, fmt='ko')
    plt.plot(velocity, fit)
    plt.ylabel("Distance [$MPc$]")
    plt.xlabel("Velocity [$Km/s$]")

    #Calculate residuals
    residuals = d - fit
    plt.figure(2)
    plt.errorbar(velocity, residuals, yerr=d_err, fmt='ko')
    plt.show()



#read data from file
data = ascii.read('SNIafull.dat')
redshift=data['z']               #type:ignore
apparent_m = data['mag']         #type:ignore
apparent_m_err = data['e_mag']   #type:ignore

calculate_H_unweighted(redshift, apparent_m, apparent_m_err)
