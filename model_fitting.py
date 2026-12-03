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
        if len(pars_new)==2 and (pars_new[1] <= 0 or pars_new[1] >=1 or pars_new[0]<=0):   #added check so omega cannot be below 0
            chain[i,:] = chain[i-1,:]    #repeat previous point if omega is outside 0-1 or H<0
            chi2[i] = chi2[i-1]
            continue
        mdl=func(x,pars_new)   #calculate model with new params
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

def plot_hist_1_param(params_array, optimal_params_array):
    fig, ax = plt.subplots()
    ax.hist(params_array, bins=20, density=True)
    ax.axvline(optimal_params_array[0], color='black', linestyle='solid', label='Median') #type: ignore
    ax.axvline(optimal_params_array[1], color='black', linestyle='dashed', label='84%')
    ax.axvline(optimal_params_array[2], color='black', linestyle='dashed', label='16%')
    ax.legend()  
    return fig, ax  

def fit_1_param(model, x, y, y_err):
    param_chain = mcmc(model, x, y, y_err, np.array([75]), np.array([15]), 10000)
    optimal_params = np.zeros(3)
    sorted_param = np.sort(param_chain, axis=None)
    optimal_params[0] = np.median(sorted_param)
    optimal_params[1]  = sorted_param[int(len(sorted_param)*0.16)]
    optimal_params[2] = sorted_param[int(len(sorted_param)*0.84)]

    #create hist of results
    fig, ax = plot_hist_1_param(param_chain, optimal_params)

    return optimal_params, fig, ax

def plot_hist_2_param(params_array, optimal_params_array):
    param1 = optimal_params_array[0]; param2 = optimal_params_array[1]
    
    fig, ax = plt.subplots(2, 2)
    ax[0,0].hist(params_array[0], density=True) 
    ax[0,0].axvline(param1[0], color='black', linestyle='-', label='Median')
    ax[0,0].axvline(param1[1], color='black', linestyle='--', label='84%')
    ax[0,0].axvline(param1[2], color='black', linestyle='--', label='16%')
    
    ax[1,1].hist(params_array[1], density=True)
    ax[1,1].axvline(param2[0], color='black', linestyle='-', label='Median')
    ax[1,1].axvline(param2[1], color='black', linestyle='--', label='84%')
    ax[1,1].axvline(param2[2], color='black', linestyle='--', label='16%')
    
    #create 2d histogram
    ax[1,0].hist2d(params_array[0], params_array[1], bins=[50,30])

    return fig, ax

def fit_2_param(model, x, y, y_err, params_guess, params_steps, steps):
    #perform mcmc with given model 
    params_chain = mcmc(model, x, y, y_err, params_guess, params_steps, steps)[int(0.1*steps):] #last [] eliminates first 10% of values  
    #iterate through each parameter for best fit and uncertainties
    optimal_params = np.zeros((2, 3))
    for i, param in enumerate(params_chain.T):
        sorted_param_array = np.sort(param)
        param_median = np.median(sorted_param_array)
        param_high = sorted_param_array[int(len(sorted_param_array)*0.84)] 
        param_low = sorted_param_array[int(len(sorted_param_array)*0.16)]
        optimal_params[i][:] = param_median, param_high, param_low

    #create figure from data
    fig, ax = plot_hist_2_param(params_chain.T, optimal_params)

    return optimal_params, fig, ax
    

    
#import data
data = ascii.read('SNIafull.dat')
z = data['z']           #type:ignore
m = data['mag']         #type:ignore
m_err = data['e_mag']   #type:ignore
d, d_err = magnitude_to_distance(m, m_err)

#declare models
models_1p = {   "Massless": massless_distance,
                "Mass Dominated": mass_dom_distance}
models_2p = {   "LambdaCDM": lambdaCDM_distance}

for name, fit in models_1p.items():
    best_params, fig, ax = fit_1_param(fit, z, d, d_err)
    param_best, param_high, param_low = best_params
    print(f'{name.capitalize()}\nH = {param_best:.2f} (+{(param_high-param_best):.2f} / -{(param_best-param_low):.2f})\n')

for name, fit in models_2p.items():
    best_params, fig, ax = fit_2_param(fit, z, d, d_err,np.array([75, 0.3]), np.array([12, 0.15]), 10000)
    #unpack parameters
    param1_best, param1_high, param1_low = best_params[0]
    param2_best, param2_low, param2_low = best_params[1]
    print(f'Model: {name}')
    print(f'H = {param1_best:.2f} (+{(param1_high-param1_best):.2f} / -{(param1_best - param1_low):.2f})')
    print(f'Omega_0 = {param2_best:.2f} (+{(param2_low - param2_best):.2f} / -{(param2_best - param2_low):.2f})')

plt.show()