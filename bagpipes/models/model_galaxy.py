from __future__ import print_function, division, absolute_import

import numpy as np
import warnings
import spectres

from copy import deepcopy
from numpy.polynomial.chebyshev import chebval, chebfit

from .. import utils
from .. import config
from .. import filters
from .. import plotting

from .stellar_model import stellar
from .dust_emission_model import dust_emission
from .dust_attenuation_model import dust_attenuation
from .nebular_model import nebular
from .igm_model import igm
from .dla_model import dla_trans
from .igm_damping_wing import igm_dw_trans
from .agn_model import agn
from .star_formation_history import star_formation_history
from .powerlaw_continuum_model import powerlaw_continuum
from .emission_line_model import emission_lines
from .pyneb_continuum_model import pyneb_continuum
from .pyneb_nebular_model import pyneb_nebular
from .hotstars_model import hotstars
from ..input.spectral_indices import measure_index


class model_galaxy(object):
    """ Builds model galaxy spectra and calculates predictions for
    spectroscopic and photometric observables.

    BREAKING CHANGES
    ----------------
    The model component naming has changed:

    OLD (upstream bagpipes):
        model_components = {
            'dust': {
                'type': 'Calzetti',
                'Av': 0.5,
                'qpah': 2.0,  # dust emission params in 'dust' dict
                'umin': 1.0,
                'gamma': 0.01,
            }
        }

    NEW (this version):
        model_components = {
            'dust_atten': {  # Renamed from 'dust'
                'type': 'Calzetti',
                'Av': 0.5,
            },
            'dust_emission': {  # Separate component
                'type': 'DL07',  # or 'DC22'
                'qpah': 2.0,
                'umin': 1.0,
                'gamma': 0.01,
            }
        }

    AGN dust attenuation is now specified within the 'agn' component:
        model_components = {
            'agn': {
                'type': 'carnall',
                ...
                'dust_type': 'Calzetti',  # or 'Salim', 'plaw', etc.
                'dust_Av': 0.5,
                'logfscat': -2.0,  # scattered light fraction
            }
        }

    Parameters
    ----------

    model_components : dict
        A dictionary containing information about the model you wish to
        generate.

    filt_list : list - optional
        A list of paths to filter curve files, which should contain a
        column of wavelengths in angstroms followed by a column of
        transmitted fraction values. Only required if photometric output
        is desired.

    spec_wavs : array - optional
        An array of wavelengths at which spectral fluxes should be
        returned. Only required of spectroscopic output is desired.

    spec_units : str - optional
        The units the output spectrum will be returned in. Default is
        "ergscma" for ergs per second per centimetre squared per
        angstrom, can also be set to "mujy" for microjanskys.

    phot_units : str - optional
        The units the output photometry will be returned in. Default is
        "ergscma" for ergs per second per centimetre squared per
        angstrom, can also be set to "mujy" for microjanskys.

    index_list : list - optional
        list of dicts containining definitions for spectral indices.
    """

    def __init__(self, model_components, filt_list=None, spec_wavs=None,
                 spec_units="ergscma", phot_units="ergscma", index_list=None):

        if (spec_wavs is not None) and (index_list is not None):
            raise ValueError("Cannot specify both spec_wavs and index_list.")

        if model_components["redshift"] > config.max_redshift:
            raise ValueError("Bagpipes attempted to create a model with too "
                             "high redshift. Please increase max_redshift in "
                             "bagpipes/config.py before making this model.")

        self.spec_wavs = spec_wavs
        self.filt_list = filt_list
        self.spec_units = spec_units
        self.phot_units = phot_units
        self.index_list = index_list

        if self.index_list is not None:
            self.spec_wavs = self._get_index_spec_wavs(model_components)

        # Create a filter_set object to manage the filter curves.
        if filt_list is not None:
            self.filter_set = filters.filter_set(filt_list)

        # Calculate the optimal wavelength sampling for the model.
        self.wavelengths = self._get_wavelength_sampling()

        # Resample the filter curves onto wavelengths.
        if filt_list is not None:
            self.filter_set.resample_filter_curves(self.wavelengths)

        # Set up a filter_set for calculating rest-frame UVJ magnitudes.
        uvj_filt_list = np.loadtxt(utils.filter_dir
                                   + "/UVJ.filt_list", dtype="str")

        self.uvj_filter_set = filters.filter_set(uvj_filt_list)
        self.uvj_filter_set.resample_filter_curves(self.wavelengths)

        # Create relevant physical models.
        self.sfh = star_formation_history(model_components)
        self.stellar = stellar(self.wavelengths)
        self.igm = igm(self.wavelengths)
        self.nebular = False
        self.dust_atten = False
        self.dust_emission = False
        self.agn = False

        if "nebular" in list(model_components):
            if "velshift" not in model_components["nebular"]:
                model_components["nebular"]["velshift"] = 0.

            self.nebular = nebular(self.wavelengths,
                                   model_components["nebular"]["velshift"])

            if "metallicity" in list(model_components["nebular"]):
                self.neb_sfh = star_formation_history(model_components)

        # Dust emission: separate component with new API
        if "dust_emission" in list(model_components):
            self.dust_emission = dust_emission(self.wavelengths,
                                               model_components['redshift'],
                                               model_components["dust_emission"])

        # Dust attenuation: renamed from 'dust' to 'dust_atten'
        if "dust_atten" in list(model_components):
            self.dust_atten = dust_attenuation(self.wavelengths,
                                               model_components["dust_atten"])

        # AGN: pass param dict to constructor (new API)
        if "agn" in list(model_components):
            self.agn = agn(self.wavelengths, model_components["agn"])
            self.agn_dust_atten = None
            # AGN dust attenuation is specified within the 'agn' component
            if "dust_type" in list(model_components["agn"]):
                if model_components['agn']['dust_type'] == 'Salim':
                    agn_dust_model_components = {
                        'type': model_components["agn"]['dust_type'],
                        'Av': model_components["agn"]['dust_Av'],
                        'delta': model_components["agn"]['dust_delta'],
                        'B': model_components["agn"]['dust_B']
                    }
                elif model_components['agn']['dust_type'] == 'plaw':
                    agn_dust_model_components = {
                        'type': model_components["agn"]['dust_type'],
                        'Av': model_components["agn"]['dust_Av'],
                        'n': model_components["agn"]['dust_n']
                    }
                else:
                    agn_dust_model_components = {
                        'type': model_components["agn"]['dust_type'],
                        'Av': model_components["agn"]['dust_Av']
                    }
                self.agn_dust_atten = dust_attenuation(self.wavelengths,
                                                       agn_dust_model_components)

        # Power-law continuum component
        self.powerlaw = False
        if "powerlaw" in list(model_components):
            self.powerlaw = powerlaw_continuum(self.wavelengths,
                                               model_components["powerlaw"])

        # Flexible emission lines component
        self.emission_lines = False
        if "emission_lines" in list(model_components):
            self.emission_lines = emission_lines(self.wavelengths,
                                                 model_components["emission_lines"])

        # PyNeb nebular continuum component
        self.pyneb_continuum = False
        if "pyneb_continuum" in list(model_components):
            self.pyneb_continuum = pyneb_continuum(self.wavelengths,
                                                   model_components["pyneb_continuum"])

        # PyNeb nebular continuum + H I lines tied to L(Hbeta); dust-attenuated
        self.pyneb_nebular = False
        if "pyneb_nebular" in list(model_components):
            self.pyneb_nebular = pyneb_nebular(self.wavelengths,
                                               model_components["pyneb_nebular"])

        # hotstars (fork, 2026-10-06): hot ionizing source + its Cloudy nebular emission
        self.hotstars = False
        if "hotstars" in list(model_components):
            self.hotstars = hotstars(self.wavelengths, model_components["hotstars"])

        self.update(model_components)

    def _get_wavelength_sampling(self):
        """ Calculate the optimal wavelength sampling for the model
        given the required resolution values specified in the config
        file. The way this is done is key to the speed of the code. """

        max_z = config.max_redshift

        if self.spec_wavs is None and self.filt_list is None:
            self.max_wavs = [10**8]
            self.R = [config.R_other]

        elif self.spec_wavs is None:
            self.max_wavs = [(self.filter_set.min_phot_wav
                              / (1.+max_z)),
                             1.01*self.filter_set.max_phot_wav, 10**8]

            self.R = [config.R_other, config.R_phot, config.R_other]

        elif self.filt_list is None:
            self.max_wavs = [self.spec_wavs[0]/(1.+max_z),
                             self.spec_wavs[-1], 10**8]

            self.R = [config.R_other, config.R_spec, config.R_other]

        else:
            if (self.spec_wavs[0] > self.filter_set.min_phot_wav
                    and self.spec_wavs[-1] < self.filter_set.max_phot_wav):

                self.max_wavs = [self.filter_set.min_phot_wav/(1.+max_z),
                                 self.spec_wavs[0]/(1.+max_z),
                                 self.spec_wavs[-1],
                                 self.filter_set.max_phot_wav, 10**8]

                self.R = [config.R_other, config.R_phot, config.R_spec,
                          config.R_phot, config.R_other]

            elif (self.spec_wavs[0] < self.filter_set.min_phot_wav
                  and self.spec_wavs[-1] < self.filter_set.max_phot_wav):

                self.max_wavs = [self.spec_wavs[0]/(1.+max_z),
                                 self.spec_wavs[-1],
                                 self.filter_set.max_phot_wav, 10**8]

                self.R = [config.R_other, config.R_spec,
                          config.R_phot, config.R_other]

            elif (self.spec_wavs[0] > self.filter_set.min_phot_wav
                  and self.spec_wavs[-1] > self.filter_set.max_phot_wav):

                self.max_wavs = [self.filter_set.min_phot_wav/(1.+max_z),
                                 self.spec_wavs[0]/(1.+max_z),
                                 self.spec_wavs[-1], 10**8]

                self.R = [config.R_other, config.R_phot,
                          config.R_spec, config.R_other]

            elif (self.spec_wavs[0] < self.filter_set.min_phot_wav
                  and self.spec_wavs[-1] > self.filter_set.max_phot_wav):

                self.max_wavs = [self.spec_wavs[0]/(1.+max_z),
                                 self.spec_wavs[-1], 10**8]

                self.R = [config.R_other, config.R_spec, config.R_other]

        # Generate the desired wavelength sampling.
        x = [1.]

        for i in range(len(self.R)):
            if i == len(self.R)-1 or self.R[i] > self.R[i+1]:
                while x[-1] < self.max_wavs[i]:
                    x.append(x[-1]*(1.+0.5/self.R[i]))

            else:
                while x[-1]*(1.+0.5/self.R[i]) < self.max_wavs[i]:
                    x.append(x[-1]*(1.+0.5/self.R[i]))

        return np.array(x)

    def _get_R_curve_wav_sampling(self, oversample=4):
        """ Calculate wavelength sampling for the model to be resampled
        onto in order to apply variable spectral broadening. Only used
        if a resolution curve is supplied in model_components. Has to
        be re-run when a model is updated as it depends on redshift.

        Parameters
        ----------

        oversample : float
            Number of spectral samples per full width at half maximum.
        """

        R_curve = np.copy(self.model_comp["R_curve"])

        if "resolution_p0" in list(self.model_comp):
            x = R_curve[:, 0]
            x = 2.*(x - (x[0] + (x[-1] - x[0])/2.))/(x[-1] - x[0])

            coefs = []
            while "resolution_p" + str(len(coefs)) in list(self.model_comp):
                coefs.append(self.model_comp["resolution_p" + str(len(coefs))])

            poly_coefs = np.array(coefs)

            R_curve[:, 1] *= chebval(x, coefs)

        # Apply f_LSF scaling factor if specified
        if "f_LSF" in list(self.model_comp):
            R_curve[:, 1] *= self.model_comp['f_LSF']

        x = [0.95*self.spec_wavs[0]]

        while x[-1] < 1.05*self.spec_wavs[-1]:
            R_val = np.interp(x[-1], R_curve[:, 0], R_curve[:, 1])
            dwav = x[-1]/R_val/oversample
            x.append(x[-1] + dwav)

        return np.array(x)

    def _get_index_spec_wavs(self, model_components):
        """ Generate an appropriate spec_wavs array for covering the
        spectral indices specified in index_list. """

        min = 9.9*10**99
        max = 0.

        indiv_ind = []
        for j in range(len(self.index_list)):
            if self.index_list[j]["type"] == "composite":
                n = 1
                while "component" + str(n) in list(self.index_list[j]):
                    indiv_ind.append(self.index_list[j]["component" + str(n)])
                    n += 1

            else:
                indiv_ind.append(self.index_list[j])

        for i in range(len(indiv_ind)):
            wavs = np.array(indiv_ind[i]["continuum"]).flatten()

            if "feature" in list(indiv_ind[i]):
                extra_wavs = np.array(indiv_ind[i]["feature"])
                wavs = np.concatenate((wavs, extra_wavs))

            min = np.min([min, np.min(wavs)])
            max = np.max([max, np.max(wavs)])

        min = np.round(0.95*min, 2)
        max = np.round(1.05*max, 2)
        sampling = np.round(np.mean([min, max])/5000., 2)

        return np.arange(min, max*(1. + config.max_redshift), sampling)

    def update(self, model_components):
        """ Update the model outputs to reflect new parameter values in
        the model_components dictionary. Note that only the changing of
        numerical values is supported. """

        self.model_comp = model_components
        self.sfh.update(model_components)
        if self.dust_atten:
            self.dust_atten.update(model_components["dust_atten"])
        if self.agn:
            self.agn.update(model_components["agn"])
            if self.agn_dust_atten:
                if model_components['agn']['dust_type'] == 'Salim':
                    agn_dust_model_components = {
                        'type': model_components["agn"]['dust_type'],
                        'Av': model_components["agn"]['dust_Av'],
                        'delta': model_components["agn"]['dust_delta'],
                        'B': model_components["agn"]['dust_B']
                    }
                elif model_components['agn']['dust_type'] == 'plaw':
                    agn_dust_model_components = {
                        'type': model_components["agn"]['dust_type'],
                        'Av': model_components["agn"]['dust_Av'],
                        'n': model_components["agn"]['dust_n']
                    }
                else:
                    agn_dust_model_components = {
                        'type': model_components["agn"]['dust_type'],
                        'Av': model_components["agn"]['dust_Av']
                    }
                self.agn_dust_atten.update(agn_dust_model_components)

        # Update new custom components
        if self.powerlaw:
            self.powerlaw.update(model_components["powerlaw"])

        if self.emission_lines:
            self.emission_lines.update(model_components["emission_lines"])

        if self.pyneb_continuum:
            self.pyneb_continuum.update(model_components["pyneb_continuum"])

        if self.pyneb_nebular:
            self.pyneb_nebular.update(model_components["pyneb_nebular"])

        if self.hotstars:
            self.hotstars.update(model_components["hotstars"])

        # If the SFH is unphysical do not caclulate the full spectrum
        if self.sfh.unphysical:
            warnings.warn("The requested model includes stars which formed "
                          "before the Big Bang, no spectrum generated.",
                          RuntimeWarning)

            self.spectrum_full = np.zeros_like(self.wavelengths)
            self.uvj = np.zeros(3)

        else:
            self._calculate_full_spectrum(model_components)

        if self.spec_wavs is not None:
            self._calculate_spectrum(model_components)

        if self.filt_list is not None:
            self._calculate_photometry(model_components["redshift"])

        if not self.sfh.unphysical:
            self._calculate_uvj_mags()

        # Deal with any spectral index calculations.
        if self.index_list is not None:
            self.index_names = [ind["name"] for ind in self.index_list]

            self.indices = np.zeros(len(self.index_list))
            for i in range(self.indices.shape[0]):
                self.indices[i] = measure_index(self.index_list[i],
                                                self.spectrum,
                                                model_components["redshift"])

    def _calculate_full_spectrum(self, model_comp):
        """ This method combines the models for the various emission
        and absorption processes to generate the internal full galaxy
        spectrum held within the class. The _calculate_photometry and
        _calculate_spectrum methods generate observables using this
        internal full spectrum. """

        t_bc = 0.01
        if "t_bc" in list(model_comp):
            t_bc = model_comp["t_bc"]

        spectrum_bc, spectrum = self.stellar.spectrum(self.sfh.ceh.grid, t_bc)
        em_lines = np.zeros(config.line_wavs.shape)

        if self.nebular:
            # velshift can be a fitted parameter: move the lines to it.
            self.nebular.update(model_comp["nebular"].get("velshift", 0.))

            grid = np.copy(self.sfh.ceh.grid)

            if "metallicity" in list(model_comp["nebular"]):
                nebular_metallicity = model_comp["nebular"]["metallicity"]
                neb_comp = deepcopy(model_comp)
                for comp in list(neb_comp):
                    if isinstance(neb_comp[comp], dict):
                        neb_comp[comp]["metallicity"] = nebular_metallicity

                self.neb_sfh.update(neb_comp)
                grid = self.neb_sfh.ceh.grid

            # Get fesc (escape fraction), default to 0
            if "fesc" not in list(model_comp['nebular']):
                model_comp['nebular']["fesc"] = 0
            fesc = model_comp['nebular']["fesc"]

            # Apply fesc to emission lines
            em_lines += self.nebular.line_fluxes(grid, t_bc,
                                                 model_comp["nebular"]["logU"]) * (1 - fesc)

            # Ionizing photons: fesc fraction escapes, rest goes into nebular
            spectrum_bc[self.wavelengths < 912.] = spectrum_bc[self.wavelengths < 912.] * fesc
            spectrum_bc += self.nebular.spectrum(grid, t_bc,
                                                 model_comp["nebular"]["logU"]) * (1 - fesc)

        # Add attenuation due to stellar birth clouds.
        if self.dust_atten:
            dust_flux = 0.  # Total attenuated flux for energy balance.

            # Add extra attenuation to birth clouds.
            eta = 1.
            if "eta" in list(model_comp["dust_atten"]):
                eta = model_comp["dust_atten"]["eta"]
                bc_Av_reduced = (eta - 1.)*model_comp["dust_atten"]["Av"]
                if self.dust_atten.type == "VW07":
                    bc_trans_red = 10**(-bc_Av_reduced*self.dust_atten.A_cont_bc/2.5)
                else:
                    bc_trans_red = 10**(-bc_Av_reduced*self.dust_atten.A_cont/2.5)

                spectrum_bc_dust = spectrum_bc*bc_trans_red
                dust_flux += np.trapezoid(spectrum_bc - spectrum_bc_dust,
                                          x=self.wavelengths)

                spectrum_bc = spectrum_bc_dust

            # Attenuate emission line fluxes.
            bc_Av = eta*model_comp["dust_atten"]["Av"]
            em_lines *= 10**(-bc_Av*self.dust_atten.A_line/2.5)

        # Add birth cloud spectrum to older stellar spectrum
        spectrum += spectrum_bc

        # PyNeb nebular (continuum + H I lines): same diffuse-ISM screen as the stars
        # unless "attenuate" is False, in which case it is added after dust below.
        pyneb_neb_attenuated = False
        if self.pyneb_nebular:
            self.spectrum_full_pyneb_nebular = np.copy(self.pyneb_nebular.spectrum)
            if model_comp["pyneb_nebular"].get("attenuate", True):
                pyneb_neb_attenuated = True
                spectrum += self.pyneb_nebular.spectrum

        # hotstars: source light + nebular, behind the same diffuse-ISM screen as the stars
        if self.hotstars:
            self.spectrum_full_hotstars = np.copy(self.hotstars.spectrum)
            self.spectrum_full_hotstars_nebular = np.copy(self.hotstars.nebular)
            spectrum += self.hotstars.spectrum

        # Add attenuation due to the diffuse ISM.
        if self.dust_atten:
            trans = 10**(-model_comp["dust_atten"]["Av"]*self.dust_atten.A_cont/2.5)
            if pyneb_neb_attenuated:
                self.spectrum_full_pyneb_nebular *= trans
            if self.hotstars:
                self.spectrum_full_hotstars *= trans
                self.spectrum_full_hotstars_nebular *= trans
            dust_spectrum = spectrum*trans
            dust_spectrum_bc = spectrum_bc*trans

            dust_flux += np.trapezoid(spectrum - dust_spectrum,
                                      x=self.wavelengths)

            # Add scattered light component if specified
            if "logfscat" in list(model_comp["dust_atten"]):
                scat = spectrum * np.power(10., model_comp["dust_atten"]["logfscat"])
                dust_spectrum += scat

            spectrum = dust_spectrum
            self.spectrum_bc = dust_spectrum_bc

        # Add dust emission if both attenuation and emission are specified
        if self.dust_atten and self.dust_emission:
            # DC22 depends on redshift (the CMB), which can be fitted.
            self.dust_emission.redshift = model_comp["redshift"]
            self.dust_spectrum = dust_flux * self.dust_emission.spectrum(
                model_comp["dust_emission"])
            spectrum += self.dust_spectrum

        # Add any AGN component
        if self.agn:
            if self.agn_dust_atten:
                trans = 10**(-self.model_comp["agn"]["dust_Av"]
                             * self.agn_dust_atten.A_cont/2.5)
                spectrum_agn = self.agn.spectrum * trans
                # Add scattered light
                if "logfscat" in list(self.model_comp["agn"]):
                    spectrum_agn += (self.agn.spectrum
                                     * np.power(10., self.model_comp["agn"]["logfscat"]))
            else:
                spectrum_agn = self.agn.spectrum
            spectrum += spectrum_agn
            self.spectrum_full_agn = spectrum_agn

        # Add power-law continuum (no dust attenuation)
        if self.powerlaw:
            spectrum += self.powerlaw.spectrum

        # Add emission lines (no dust attenuation)
        if self.emission_lines:
            spectrum += self.emission_lines.spectrum

        # Add PyNeb nebular continuum (no dust attenuation)
        if self.pyneb_continuum:
            spectrum += self.pyneb_continuum.spectrum

        # PyNeb nebular with attenuate=False: add after dust
        if self.pyneb_nebular and not pyneb_neb_attenuated:
            spectrum += self.pyneb_nebular.spectrum

        # Apply IGM attenuation to everything
        spectrum *= self.igm.trans(model_comp["redshift"])
        if self.pyneb_nebular:
            self.spectrum_full_pyneb_nebular *= self.igm.trans(model_comp["redshift"])
        if self.hotstars:
            self.spectrum_full_hotstars *= self.igm.trans(model_comp["redshift"])
            self.spectrum_full_hotstars_nebular *= self.igm.trans(model_comp["redshift"])
        if self.agn:
            self.spectrum_full_agn *= self.igm.trans(model_comp["redshift"])

        if self.dust_atten:
            self.spectrum_bc *= self.igm.trans(model_comp["redshift"])

        if "dla" in list(model_comp):
            if "redshift" in list(model_comp["dla"]):
                wavelengths_DLA_rest = self.wavelengths * (1.0 + model_comp["redshift"]) / (1.0 + model_comp["dla"]["redshift"])
            else:
                wavelengths_DLA_rest = self.wavelengths
            self.dla_trans = dla_trans(wavelengths_DLA_rest,
                                        N_HI=10**model_comp["dla"]["logN_HI"],
                                        T=model_comp["dla"]['T'],
                                        b_turb=model_comp["dla"]["b_turb"] if "b_turb" in list(model_comp["dla"]) else 0.0)
            spectrum *= self.dla_trans
            if self.dust_atten:
                self.spectrum_bc *= self.dla_trans

        if "igm_dw" in list(model_comp):
            dw = model_comp["igm_dw"]
            self.igm_dw_trans = igm_dw_trans(self.wavelengths, model_comp["redshift"], dw["x_HI"],
                                             z_end=dw["z_end"] if "z_end" in list(dw) else 6.0,
                                             R_ion=dw["R_ion"] if "R_ion" in list(dw) else 0.0)
            spectrum *= self.igm_dw_trans
            if self.dust_atten:
                self.spectrum_bc *= self.igm_dw_trans

        # Convert from luminosity to observed flux at redshift z.
        self.lum_flux = 1.
        if model_comp["redshift"] > 0.:
            ldist_cm = 3.086*10**24*np.interp(model_comp["redshift"],
                                              utils.z_array, utils.ldist_at_z,
                                              left=0, right=0)

            self.lum_flux = 4*np.pi*ldist_cm**2

        spectrum /= self.lum_flux*(1. + model_comp["redshift"])

        if self.dust_atten:
            self.spectrum_bc /= self.lum_flux*(1. + model_comp["redshift"])
            if self.dust_emission:
                self.dust_spectrum /= self.lum_flux*(1. + model_comp["redshift"])

        if self.agn:
            self.spectrum_full_agn /= self.lum_flux*(1. + model_comp['redshift'])

        if self.pyneb_nebular:
            if "dla" in list(model_comp):
                self.spectrum_full_pyneb_nebular *= self.dla_trans
            if "igm_dw" in list(model_comp):
                self.spectrum_full_pyneb_nebular *= self.igm_dw_trans
            self.spectrum_full_pyneb_nebular /= self.lum_flux*(1. + model_comp['redshift'])

        if self.hotstars:
            for attr in ("spectrum_full_hotstars", "spectrum_full_hotstars_nebular"):
                arr = getattr(self, attr)
                if "dla" in list(model_comp):
                    arr = arr * self.dla_trans
                if "igm_dw" in list(model_comp):
                    arr = arr * self.igm_dw_trans
                setattr(self, attr, arr / (self.lum_flux*(1. + model_comp['redshift'])))

        em_lines /= self.lum_flux

        # convert to erg/s/A/cm^2, or erg/s/A if redshift = 0.
        spectrum *= 3.826*10**33

        if self.dust_atten:
            self.spectrum_bc *= 3.826*10**33
            if self.dust_emission:
                self.dust_spectrum *= 3.826*10**33

        if self.agn:
            self.spectrum_full_agn *= 3.826*10**33

        if self.pyneb_nebular:
            self.spectrum_full_pyneb_nebular *= 3.826*10**33

        if self.hotstars:
            self.spectrum_full_hotstars *= 3.826*10**33
            self.spectrum_full_hotstars_nebular *= 3.826*10**33

        em_lines *= 3.826*10**33

        self.line_fluxes = dict(zip(config.line_names, em_lines))

        self.spectrum_full = spectrum

    def _calculate_photometry(self, redshift, uvj=False):
        """ This method generates predictions for observed photometry.
        It resamples filter curves onto observed frame wavelengths and
        integrates over them to calculate photometric fluxes. """

        if self.phot_units == "mujy" or uvj:
            unit_conv = "cgs_to_mujy"

        else:
            unit_conv = None

        if uvj:
            phot = self.uvj_filter_set.get_photometry(self.spectrum_full,
                                                      redshift,
                                                      unit_conv=unit_conv)

        else:
            phot = self.filter_set.get_photometry(self.spectrum_full,
                                                  redshift,
                                                  unit_conv=unit_conv)

        if uvj:
            return phot

        self.photometry = phot

    def _calculate_spectrum(self, model_comp):
        """ This method generates predictions for observed spectroscopy.
        It optionally applies a Gaussian velocity dispersion then
        resamples onto the specified set of observed wavelengths. """

        zplusone = model_comp["redshift"] + 1.

        # Initialize AGN spectrum tracking if AGN exists
        spectrum_agn = None
        if self.agn:
            spectrum_agn = self.spectrum_full_agn

        if "veldisp" in list(model_comp):
            vres = 3*10**5/config.R_spec/2.
            sigma_pix = model_comp["veldisp"]/vres
            k_size = 4*int(sigma_pix+1)
            x_kernel_pix = np.arange(-k_size, k_size+1)

            kernel = np.exp(-(x_kernel_pix**2)/(2*sigma_pix**2))
            kernel /= np.trapezoid(kernel)  # Explicitly normalise kernel

            spectrum = np.convolve(self.spectrum_full, kernel, mode="valid")
            if self.agn:
                spectrum_agn = np.convolve(self.spectrum_full_agn, kernel, mode="valid")
            redshifted_wavs = zplusone*self.wavelengths[k_size:-k_size]

        else:
            spectrum = self.spectrum_full
            redshifted_wavs = zplusone*self.wavelengths

        if "R_curve" in list(model_comp):
            oversample = 4  # Number of samples per FWHM at resolution R
            new_wavs = self._get_R_curve_wav_sampling(oversample=oversample)

            # spectrum = np.interp(new_wavs, redshifted_wavs, spectrum)
            spectrum = spectres.spectres(new_wavs, redshifted_wavs,
                                         spectrum, fill=0)
            if self.agn:
                spectrum_agn = spectres.spectres(new_wavs, redshifted_wavs,
                                                 spectrum_agn, fill=0)
            redshifted_wavs = new_wavs

            sigma_pix = oversample/2.35  # sigma width of kernel in pixels
            k_size = 4*int(sigma_pix+1)
            x_kernel_pix = np.arange(-k_size, k_size+1)

            kernel = np.exp(-(x_kernel_pix**2)/(2*sigma_pix**2))
            kernel /= np.trapezoid(kernel)  # Explicitly normalise kernel

            # Disperse non-uniformly sampled spectrum
            spectrum = np.convolve(spectrum, kernel, mode="valid")
            if self.agn:
                spectrum_agn = np.convolve(spectrum_agn, kernel, mode="valid")
            redshifted_wavs = redshifted_wavs[k_size:-k_size]

        # Converted to using spectres in response to issue with interp,
        # see https://github.com/ACCarnall/bagpipes/issues/15
        # fluxes = np.interp(self.spec_wavs, redshifted_wavs,
        #                    spectrum, left=0, right=0)

        fluxes = spectres.spectres(self.spec_wavs, redshifted_wavs,
                                   spectrum, fill=0)
        if self.agn:
            fluxes_agn = spectres.spectres(self.spec_wavs, redshifted_wavs,
                                           spectrum_agn, fill=0)

        if self.spec_units == "mujy":
            fluxes /= ((10**-29*2.9979*10**18/self.spec_wavs**2))

        self.spectrum = np.c_[self.spec_wavs, fluxes]
        if self.agn:
            self.spectrum_agn = np.c_[self.spec_wavs, fluxes_agn]

    def _calculate_uvj_mags(self):
        """ Obtain (unnormalised) rest-frame UVJ magnitudes. """

        self.uvj = -2.5*np.log10(self._calculate_photometry(0., uvj=True))

    def plot(self, show=True, color="default"):
        return plotting.plot_model_galaxy(self, show=show, color=color)

    def plot_full_spectrum(self, show=True):
        return plotting.plot_full_spectrum(self, show=show)
