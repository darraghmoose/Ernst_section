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
def lambdaCDM_distance(z, params):
    H, Omega0 = params
    cosmo = FlatLambdaCDM(H, Omega0)
    d = cosmo.luminosity_distance(z)
    return d.value

def chi_square(data_point, uncertainty, fit):
    return np.sum(np.square((data_point - fit))/ np.square(uncertainty))

def gen_chi2_array(z, h_values, omega_values, data, data_err):  #could rewrite to take in model and arbitrary parameters, not just h and omega?
    chi2 = np.zeros((len(h_values),len(omega_values))) #initialised array to store data

    for H_value in range(len(h_values)):    #iterate over rows
        for omega_value in range(len(omega_values)):    #iterate over columns
            model_d = lambdaCDM_distance(z, (h_values[H_value], omega_values[omega_value])) #d given by lambdaCDM model
            chi2[H_value][omega_value] = chi_square(data, data_err, model_d)    #calculate & save chi2 value compared to actual values
    return chi2

def mcmc(func,x,y,sig,pars0,stepsize,nstep=1e4):
    nstep=int(nstep)
    npars=pars0.shape[0] #=2 for lambdaCDM
    chain=np.zeros((int(nstep),npars))  #blank array to store store MCMC in 
    chi2=np.zeros(int(nstep))   #blank array to store chi2 values in

    chain[0,:]=pars0.copy() #add initial parameters values to chain array
    mdl=func(x,pars0)   #calculate model for initial parameters
    chi2[0]=np.sum( (y-mdl)**2/sig**2)  #calculate chi2 for initial parameters
    njump=0
    for i in range(1,nstep):
        pars_new=np.random.normal(chain[i-1,:],stepsize) #draw random number from normal dist.(mean=param, sigma=stepsize) for each param
        mdl=func(x,pars_new)    #calculate model with new params
        chi2_new=np.sum( (y-mdl)**2/sig**2) #calculate chi2 for new params
        if (chi2_new > chi2[i-1]):  #if new chi2 is greater than old
            p0=np.exp(-(chi2_new-chi2[i-1])/2.)
            p=np.random.uniform(0,1,1)  #draw random num
            if  p<=p0:  #if random num < p0  
                chain[i,:]=pars_new #accept jump
                chi2[i]=chi2_new
                njump=njump+1
            else:   #reject jump
                chain[i,:]=chain[i-1,:] #save old params
                chi2[i]=chi2[i-1]
        else:#if new chi2 is smaller
            chain[i,:]=pars_new #accept jump & save parameters
            njump=njump+1
            chi2[i]=chi2_new
    print('Jump fraction: %.3f' %(njump/nstep))
    return chain

def fit_1_param(model, name, z, d, d_err):
    chain_array = mcmc(model, z, d, d_err, np.array([75]), np.array([15]), 10000)
    # plt.figure()
    # plt.scatter(np.arange(len(chain_array)), chain_array)

    chain_array = np.sort(chain_array, axis=None)

    chain_median = np.median(chain_array)
    chain_low  = chain_array[int(len(chain_array)*0.16)]
    chain_high = chain_array[int(len(chain_array)*0.84)]

    print(f'{name.capitalize()}\nH = {chain_median:.2f} (+{(chain_high-chain_median):.2f} / -{(chain_median-chain_low):.2f})')

    #plot hist of results
    plt.figure()
    plt.hist(chain_array, bins=20, density=True)
    plt.vlines(chain_median, ymin=0, ymax=1, color='black', linestyles='solid', label='Median')
    plt.vlines(chain_high, ymin=0, ymax=1, color='black', linestyles='dashed', label='84%')
    plt.vlines(chain_low, ymin=0, ymax=1, color='black', linestyles='dashed', label='16%')
    plt.legend()
    plt.ylim(0, 0.25)

def fit_2_param(model, name, z, d, d_err):
    chain_array = mcmc(model, z, d, d_err, np.array([75, 0.3]), np.array([15, 0.005]), 10000)
    #break array into omega and H parts
    H_array = chain_array[:,0]
    omega_array = chain_array[:,1]

    #sort each array and find median & uncertainty
    H_array = np.sort(H_array, axis=None)
    H_median = np.median(H_array)
    H_low = H_array[int(len(chain_array)*0.16)]
    H_high = H_array[int(len(chain_array)*0.84)]
    
    omega_array = np.sort(omega_array, axis=None)
    omega_median = np.median(omega_array)
    omega_low = omega_array[int(len(chain_array)*0.84)]
    omega_high = omega_array[int(len(chain_array)*0.16)]

    #display values and uncertainties
    print(name.capitalize())
    print(f'H = {H_median:.2f} (+{(H_high-H_median):.2f} / -{(H_median-H_low):.2f})')
    print(f'Omega_0 = {omega_median:.2f} (+{(omega_high-omega_median):.2f} / -{(omega_median-omega_low):.2f})')
    
    
    #create histograms for each parameter
    fig, ax = plt.subplots(2, 2)
    ax[0,0].hist(H_array, density=True) 
    ax[0,0].vlines(H_median, ymin=0, ymax=0.2, color='black', linestyles='solid', label='Median')
    ax[0,0].vlines(H_low, ymin=0, ymax=0.2, color='black', linestyles='dashed', label='16%')
    ax[0,0].vlines(H_high, ymin=0, ymax=0.2, color='black', linestyles='dashed', label='84%')
    
    
    ax[1,1].hist(omega_array, density=True)
    ax[1,1].vlines(omega_median, ymin=0, ymax=1, color='black', linestyles='solid', label='Median')
    ax[1,1].vlines(omega_low, ymin=0, ymax=1, color='black', linestyles='dashed', label='16%')
    ax[1,1].vlines(omega_high, ymin=0, ymax=1, color='black', linestyles='dashed', label='84%')
    

    #create 2d histogram
    ax[1,0].hist2d(H_array, omega_array, bins=[50,30])


    #leave top right empty | not working 
    #fig.delaxes(ax[0,1])
    plt.show()
    

    
#import data
data = ascii.read('SNIafull.dat')
z = data['z']           #type:ignore
m = data['mag']         #type:ignore
m_err = data['e_mag']   #type:ignore
d, d_err = magnitude_to_distance(m, m_err)

#declare 1 parameter models
models_1p = {
    "Massless": massless_distance,
    "Mass Dominated": mass_dom_distance
}

models_2p = {
    "LambdaCDM": lambdaCDM_distance
}

# for name, fit in models_1p.items():
#     fit_1_param(fit, name, z, d, d_err)

for name, fit in models_2p.items():
    fit_2_param(fit, name, z, d, d_err)

#plt.show()