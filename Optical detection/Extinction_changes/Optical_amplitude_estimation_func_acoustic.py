import importlib
import numpy as np
import scipy as sc
from mpl_toolkits.mplot3d import Axes3D
import os
import matplotlib.pyplot as plt
import time
import pandas as pd
#Mes imports

#os.chdir(r'D:\Documents\Code\python\Modules')


#import Slider_plot
#importlib.reload(Slider_plot)
#from Slider_plot import *



def get_COMSOL_spectra(dir_root, folder_name, spectra_name_root, correction_coefficient = 1) :
    """Get COMSOL spectra results 

    Args:
        dir_root (_type_): _description_
        folder_name (_type_): _description_
        spectra_name_root (_type_): _description_

    Returns:
        _type_: _description_
    """

    
    os.chdir(r'\\'.join([dir_root, folder_name]))
    f = pd.read_csv(spectra_name_root + '.csv', skiprows = 4 )
    f_eps1 = pd.read_csv(spectra_name_root + ' - deps1 0,01eps1' + '.csv', skiprows = 4 )
    f_eps2 = pd.read_csv(spectra_name_root + ' - deps2 0,01eps2' + '.csv', skiprows = 4 )
    f_morphology = pd.read_csv(spectra_name_root + ' - with mesh deformation' + '.csv', skiprows = 4)

    data = {}

    data['dV'] = f_morphology['ND volume (m^3)'].__array__()[0] - f['ND volume (m^3)'].__array__()[0]
    data['V'] =  f['ND volume (m^3)'].__array__()[0]
    data['phi_acoustic'] = f_morphology['acoustic_phase'].__array__()[0]
    data['raw Amplitude'] = f_morphology['A'].__array__()[0] #Factor added to the displacement field of eigen mode results
    data['e'] = f_morphology['e (m)'].__array__()[0]
    data['D'] = f_morphology['% D (m)'].__array__()[0]
    data['correction coefficient'] = correction_coefficient

    data['Lambda'] = (f['lda (m)'].__array__())
    data['energy'] = 1240/data['Lambda']*1e-9
    data['sigma_scat'] = (f['s_scat - PML (s^6*A^2/kg^2)'].__array__())
    data['sigma_abs'] = (f['s_abs (s^6*A^2/kg^2)'].__array__())
    data['sigma_ext'] = data['sigma_abs'] + data['sigma_scat']

    d_ext_with_deps1 = ((f_eps1['s_scat - PML (s^6*A^2/kg^2)'].__array__()) + (f_eps1['s_abs (s^6*A^2/kg^2)'].__array__()))
    deps1 = f_eps1['deps1'].__array__()
    data['dsigma/deps1'] = (d_ext_with_deps1 - data['sigma_ext'])/deps1

    d_ext_with_deps2 = ((f_eps2['s_scat - PML (s^6*A^2/kg^2)'].__array__()) + (f_eps2['s_abs (s^6*A^2/kg^2)'].__array__()))
    deps2 = f_eps2['deps2'].__array__()
    data['dsigma/deps2'] = (d_ext_with_deps2 - data['sigma_ext'])/deps2

    d_ext_with_morphology = ((f_morphology['s_scat - PML (s^6*A^2/kg^2)'].__array__()) + (f_morphology['s_abs (s^6*A^2/kg^2)'].__array__()))
    data['dsigma morphology'] = (d_ext_with_morphology - data['sigma_ext'])
    data['dsigma/dV morphology'] = data['dsigma morphology'] / data['dV'] 

    return data


def compute_acoustic_changes(Permittivity_change, Spectra_info, band_contribution = 'both', Ldp_coeff=-1.7e-4, Xdp_coeff = -3.2e-4, Lps_coeff=0) :
    """Compute the change in extinction spectra for a 1K temperature increase"""

    alpha = 1.42e-5 #gold linear thermal expansion coeff

    correction_coefficient = Spectra_info['correction coefficient']
    V = Spectra_info['V']
    dV = Spectra_info['dV'] * correction_coefficient #For 1K temperature increase, the volume change is dV * correction_coefficient
    

    print('dV/V / (3*alpha) = ', dV/V / (3*alpha))
    Ds = {}
    Ds['Lambda'] = Spectra_info['Lambda']
    Ds['energy'] = Spectra_info['energy']

    # Drude e density contribution
    deps1_e_density = Permittivity_change['Drude']['e density']['delta_eps1'](1240/Ds['Lambda']*1e-9) * dV/V
    deps2_e_density = Permittivity_change['Drude']['e density']['delta_eps2'](1240/Ds['Lambda']*1e-9) * dV/V


    # Interband contribution
    deps1_interband_Ldp = - Permittivity_change['ib']['deps1/deV']['Ldp'](1240/Ds['Lambda']*1e-9) * Ldp_coeff * 1/(3*alpha) * dV/V
    deps1_interband_Lps = - Permittivity_change['ib']['deps1/deV']['Lps'](1240/Ds['Lambda']*1e-9) * Lps_coeff * 1/(3*alpha) * dV/V
    deps1_interband_Xdp = - Permittivity_change['ib']['deps1/deV']['Xdp'](1240/Ds['Lambda']*1e-9) * Xdp_coeff * 1/(3*alpha) * dV/V

    deps2_interband_Ldp = - Permittivity_change['ib']['deps2/deV']['Ldp'](1240/Ds['Lambda']*1e-9) * Ldp_coeff * 1/(3*alpha) * dV/V
    deps2_interband_Lps = - Permittivity_change['ib']['deps2/deV']['Lps'](1240/Ds['Lambda']*1e-9) * Lps_coeff * 1/(3*alpha) * dV/V
    deps2_interband_Xdp = - Permittivity_change['ib']['deps2/deV']['Xdp'](1240/Ds['Lambda']*1e-9) * Xdp_coeff * 1/(3*alpha) * dV/V

    if band_contribution == 'both' :
        deps1_interband = deps1_interband_Ldp + deps1_interband_Lps + deps1_interband_Xdp
        deps2_interband = deps2_interband_Ldp + deps2_interband_Lps + deps2_interband_Xdp

    if band_contribution == 'Ldp' :
        deps1_interband = deps1_interband_Ldp 
        deps2_interband = deps2_interband_Ldp 

    if band_contribution == 'Stoll' :
        deps1_interband = Permittivity_change['Stoll ib']['delta_eps1']['total'](1240/Ds['Lambda']*1e-9)
        deps2_interband = Permittivity_change['Stoll ib']['delta_eps2']['total'](1240/Ds['Lambda']*1e-9)
 
    if band_contribution == 'nothing' :
        deps1_interband = 0
        deps2_interband = 0

    deps1_tot = (deps1_e_density + deps1_interband)
    deps2_tot = (deps2_e_density + deps2_interband)

    Ds['morphology'] = Spectra_info['dsigma/dV morphology'] * dV 
    Ds['eps1'] = Spectra_info['dsigma/deps1'] * deps1_tot
    Ds['eps2'] =  Spectra_info['dsigma/deps2'] * deps2_tot
    Ds['tot'] = Ds['eps2'] + Ds['eps1'] + Ds['morphology']
    return Ds








def save_ext_change_data_excel(fname, dir_to_save, Ds) :
    
    os.chdir(dir_to_save)
    df = pd.DataFrame({'lambda (m)' : Ds['Lambda']*1e9,\
                       'Ds_morphology (nm2)' : Ds['morphology']*1e18,\
                       'Ds_eps1 (nm2)' : Ds['eps1']*1e18,\
                        'Ds_eps2 (nm2)' : Ds['eps2']*1e18,\
                        'Ds tot (nm2)': Ds['tot']*1e18
                        })
    df.to_csv(fname + '.csv', index=False)
