#!/usr/bin/env python3
"""Tests for anisotropic / basis-valued / parameter-dependent ORFs in makeglobalgp_fourier.

Three kinds of model through `makeglobalgp_fourier` are exercised here:

  * a scalar, parameter-free ORF (hd_orf) -- Phi = Gamma (x) Spectrum, inverted via
    the build-time Kronecker shortcut;
  * a basis-valued ("pixel") ORF, and sums of several ORF terms -- Phi is block
    diagonal in frequency with a different (n_psr, n_psr) block per mode, inverted
    one mode at a time;
  * a parameter-dependent ORF, where Gamma itself is sampled.

The recurring assertion is that the structure-exploiting `Phi_inv` agrees with the
generic dense `Phi.make_inv()`, because it is meant to be the same operation and
not an approximation.

Notation (array sizes):
  n_psr        number of pulsars
  n_mode       number of Fourier basis columns per pulsar, sine and cosine counted
               separately (NMODE = 2 * NFREQ here)
  n_orf_basis  number of basis elements of a basis-valued ORF (NPIX sky pixels here)

No healpy: the sky directions are a fixed deterministic set so the suite stays
dependency-clean.
"""

import typing
from pathlib import Path

import numpy as np
import pytest

import jax
import jax.numpy as jnp
jax.config.update('jax_enable_x64', True)

import discovery as ds


NFREQ = 5
NMODE = 2 * NFREQ
NPIX = 12


def _pulsars(n_psr=3):
    data_dir = Path(__file__).resolve().parent.parent / "data"
    filenames = ["v1p1_de440_pint_bipm2019-B1855+09.feather",
                 "v1p1_de440_pint_bipm2019-J0023+0923.feather",
                 "v1p1_de440_pint_bipm2019-J0030+0451.feather",
                 "v1p1_de440_pint_bipm2019-B1937+21.feather"]
    return [ds.Pulsar.read_feather(data_dir / filename) for filename in filenames[:n_psr]]


def _directions(npix=NPIX):
    """A fixed, reproducible set of unit vectors standing in for a HEALPix grid."""
    vectors = np.random.default_rng(42).normal(size=(npix, 3))
    return vectors / np.linalg.norm(vectors, axis=1)[:, None]


_VECS = _directions()


def _fpc(pos, dirs):
    """Fplus/Fcross for one pulsar against every sky direction (numpy, build-time)."""
    pos_x, pos_y, pos_z = pos
    theta = np.arccos(np.clip(dirs[:, 2], -1.0, 1.0))
    phi = np.arctan2(dirs[:, 1], dirs[:, 0])
    sin_phi, cos_phi = np.sin(phi), np.cos(phi)
    sin_theta, cos_theta = np.sin(theta), np.cos(theta)
    m_projection = sin_phi * pos_x - cos_phi * pos_y
    n_projection = -cos_theta * cos_phi * pos_x - cos_theta * sin_phi * pos_y + sin_theta * pos_z
    omega_projection = -sin_theta * cos_phi * pos_x - sin_theta * sin_phi * pos_y - cos_theta * pos_z
    return (0.5 * (m_projection ** 2 - n_projection ** 2) / (1 + omega_projection),
            (m_projection * n_projection) / (1 + omega_projection))


def _fibonacci(n_points):
    """Near-equal-area points on the sphere -- a healpy-free stand-in for a fine grid."""
    point_index = np.arange(n_points) + 0.5
    polar = np.arccos(1 - 2 * point_index / n_points)
    azimuth = np.pi * (1 + 5 ** 0.5) * point_index
    return np.stack([np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar), np.cos(polar)], axis=1)


def make_pixel_orf(vecs):
    """Per-pixel power basis: R_pixel = (Fp1 Fp2 + Fc1 Fc2) * 3 / (2 npix).

    Rank-one per pixel, so summing over pixels with unit coefficients is positive
    definite and converges to HD. The diagonal is doubled for the pulsar term.
    """
    npix = len(vecs)

    def pixel_orf(pos1, pos2):
        fplus1, fcross1 = _fpc(np.asarray(pos1), vecs)
        fplus2, fcross2 = _fpc(np.asarray(pos2), vecs)
        response = (fplus1 * fplus2 + fcross1 * fcross2) * 3.0 / (2.0 * npix)
        return 2.0 * response if np.all(pos1 == pos2) else response

    return pixel_orf


pixel_orf = make_pixel_orf(_VECS)


def pixel_prior(f, df, log10_rho, coefs):
    """Free spectrum times a per-pixel weight map -> (n_mode, n_orf_basis)."""
    return jnp.repeat(10.0 ** (2 * log10_rho), 2)[:, None] * jnp.repeat(coefs, 2, axis=0)


def pixel_prior_freqcorr(f, df, log10_rho, coefs, log10_ell):
    """As above but correlating frequency bins -> (n_mode, n_mode, n_orf_basis)."""
    power = jnp.repeat(10.0 ** (2 * log10_rho), 2)
    mode_index = jnp.arange(NMODE)
    correlation = jnp.exp(-0.5 * ((mode_index[:, None] - mode_index[None, :]) / 10 ** log10_ell) ** 2)
    power_matrix = jnp.sqrt(power)[:, None] * correlation * jnp.sqrt(power)[None, :]
    pixel_weights = jnp.repeat(coefs, 2, axis=0)
    return power_matrix[:, :, None] * jnp.sqrt(pixel_weights)[:, None, :] * jnp.sqrt(pixel_weights)[None, :, :]


def hd_traceable(pos1, pos2):
    """hd_orf written without Python branching, so it can be traced/vmapped."""
    cos_angle = jnp.clip(jnp.dot(pos1, pos2), -1.0, 1.0)
    one_minus_cos_over_2 = jnp.clip((1.0 - cos_angle) / 2.0, 1e-30, None)
    hellings_downs = 1.5 * one_minus_cos_over_2 * jnp.log(one_minus_cos_over_2) - 0.25 * one_minus_cos_over_2 + 0.5
    return jnp.where(jnp.all(pos1 == pos2), 1.0, hellings_downs)


def mixed_orf(pos1, pos2, alpha):
    """HD with a sampled monopole admixture -- a parameter-dependent Gamma."""
    monopole = jnp.where(jnp.all(pos1 == pos2), 1.0 + 1.0e-6, 1.0)
    return hd_traceable(pos1, pos2) + alpha * monopole


PIXPARS = {'gw_log10_rho': jnp.full(NFREQ, -7.0),
           'gw_coefs': jnp.ones((NFREQ, NPIX))}


def _globallikelihood(psrs, gp):
    return ds.GlobalLikelihood(
        [ds.PulsarLikelihood([psr.residuals,
                              ds.makenoise_measurement(psr, psr.noisedict),
                              ds.makegp_timing(psr, svd=True)]) for psr in psrs],
        globalgp=gp)


def _spectrum(psrs, time_span, log10_A, gamma):
    freqs, freq_widths, _ = ds.fourierbasis(psrs[0], NFREQ, time_span)
    return np.array(ds.powerlaw(jnp.asarray(freqs), jnp.asarray(freq_widths), log10_A, gamma))


class TestBasisValuedORF:
    """A single basis-valued (pixel) ORF: the stacked, block-per-mode inverse."""

    def _gp(self, psrs, time_span, prior=pixel_prior):
        return ds.makeglobalgp_fourier(psrs, prior, pixel_orf, components=NFREQ, T=time_span, name='gw')

    def test_invprior_matches_dense(self):
        """The stacked Phi_inv reproduces the generic dense inverse and its logdet.

        This is the central claim of the fast path: it is the same operation, so any
        divergence here means the block decomposition is wrong, not merely different.
        """
        psrs = _pulsars()
        gp = self._gp(psrs, ds.getspan(psrs))

        fast, logdet_fast = gp.Phi_inv(PIXPARS)
        ref, logdet_ref = gp.Phi.make_inv()(PIXPARS)

        assert np.allclose(np.array(fast), np.array(ref), rtol=1e-10, atol=0)
        assert np.isclose(float(logdet_fast), float(logdet_ref), rtol=1e-12)

    def test_invprior_is_actual_inverse(self):
        """Phi_inv @ Phi == identity.

        Checked without reference to make_inv, so it also pins the index convention of
        the scatter that puts the per-mode blocks back into the dense layout -- a
        transposed or misplaced block would still look plausible elementwise.
        """
        psrs = _pulsars()
        gp = self._gp(psrs, ds.getspan(psrs))

        Phi = np.array(gp.Phi.getN(PIXPARS))
        phi_inverse = np.array(gp.Phi_inv(PIXPARS)[0])

        assert np.allclose(phi_inverse @ Phi, np.eye(Phi.shape[0]), atol=1e-8)

    def test_invprior_params_match_phi(self):
        """Phi_inv must advertise the same parameters as Phi.

        A name missing here does not fail at build time -- it surfaces much later as a
        KeyError when the sampler assembles a parameter dict, or worse as a stale value.
        """
        psrs = _pulsars()
        gp = self._gp(psrs, ds.getspan(psrs))

        assert sorted(gp.Phi_inv.params) == sorted(gp.Phi.params)

    def test_phi_is_block_diagonal_in_frequency(self):
        """Each pulsar-pair block of Phi is diagonal in frequency.

        This is the precondition the stacked inverse relies on. Asserting it directly
        means a change to make2d or priorfunc fails loudly here, rather than silently
        producing a wrong inverse in the tests above.
        """
        psrs = _pulsars()
        gp = self._gp(psrs, ds.getspan(psrs))

        Phi = np.array(gp.Phi.getN(PIXPARS))
        block = Phi[:NMODE, :NMODE]

        assert np.allclose(block, np.diag(np.diag(block)))
        assert np.isclose((np.abs(Phi) > 0).mean(), 1.0 / NMODE, rtol=1e-6)

    def test_pixel_sum_approximates_hd(self):
        """Unit pixel coefficients reproduce HD, fixing the 3/(2 npix) normalization.

        Without this the pixel basis can be self-consistent yet describe a background of
        the wrong amplitude, which no other test in this file would catch. Uses a fine
        near-equal-area grid: the coarse 12-direction set used elsewhere is fine for
        structural tests but far too crude to integrate the antenna pattern.
        """
        psrs = _pulsars(4)
        pos = [psr.pos for psr in psrs]
        fine = make_pixel_orf(_fibonacci(4000))

        orf_matrix = np.array([[fine(pos_a, pos_b).sum() for pos_a in pos] for pos_b in pos])
        hd = np.array([[ds.hd_orf(pos_a, pos_b) for pos_a in pos] for pos_b in pos])

        offdiag = ~np.eye(len(pos), dtype=bool)
        assert np.abs(orf_matrix[offdiag] - hd[offdiag]).max() < 0.02
        assert np.allclose(np.diag(orf_matrix), 1.0, atol=0.02)

    def test_logL_matches_dense(self):
        """Full logL agrees with Phi_inv suppressed, i.e. the fast path is really wired in.

        A correct inverse that the likelihood never reaches would pass every test above.
        """
        psrs = _pulsars()
        time_span = ds.getspan(psrs)

        fast = _globallikelihood(psrs, self._gp(psrs, time_span))
        slow_gp = self._gp(psrs, time_span)
        slow_gp.Phi_inv = None
        slow = _globallikelihood(psrs, slow_gp)

        all_params = ds.sample_uniform([param_name for param_name in fast.logL.params if param_name not in PIXPARS])
        all_params.update(PIXPARS)

        assert np.isclose(float(fast.logL(all_params)), float(slow.logL(all_params)), rtol=1e-10)

    def test_frequency_correlated_falls_back(self):
        """An (n_mode, n_mode, n_orf_basis) prior has no block structure, so the dense route is taken.

        The fallback mirrors NoiseMatrix2D_var.make_inv, so the agreement should be exact
        rather than merely close.
        """
        psrs = _pulsars()
        gp = self._gp(psrs, ds.getspan(psrs), prior=pixel_prior_freqcorr)
        pars = {**PIXPARS, 'gw_log10_ell': jnp.array(0.3)}

        fast, logdet_fast = gp.Phi_inv(pars)
        ref, logdet_ref = gp.Phi.make_inv()(pars)

        assert np.allclose(np.array(fast), np.array(ref), rtol=1e-10, atol=0)
        assert np.isclose(float(logdet_fast), float(logdet_ref), rtol=1e-12)

        # and the frequency blocks really are dense. Compared relative to the block's own
        # scale: the entries are O(1e-14), so np.allclose's default atol would call any
        # such block diagonal.
        Phi = np.array(gp.Phi.getN(pars))
        block = Phi[:NMODE, :NMODE]
        offdiag = np.abs(block - np.diag(np.diag(block))).max()
        assert offdiag / np.abs(block).max() > 0.1

    def test_cglogL_rejects_basis_orf(self):
        """cglogL needs `factors`, which a basis-valued ORF has no Kronecker structure for.

        It must fail rather than quietly return something wrong -- and for that reason, not
        because the optional CG/logdet dependencies happen to be missing.
        """
        psrs = _pulsars()
        time_span = ds.getspan(psrs)
        gp = self._gp(psrs, time_span)
        assert gp.factors is None

        array_likelihood = ds.ArrayLikelihood(
            [ds.PulsarLikelihood([psr.residuals,
                                  ds.makenoise_measurement(psr, psr.noisedict),
                                  ds.makegp_timing(psr, svd=True)]) for psr in psrs],
            commongp=ds.makecommongp_fourier(psrs, ds.powerlaw, NFREQ, T=time_span, name='rednoise'),
            globalgp=gp)

        with pytest.raises(NotImplementedError, match="Kronecker factors"):
            array_likelihood.cglogL()

    def test_matches_manual_phi(self):
        """Phi equals sum over pixels of kron(Gamma_pixel, diag(Spectrum_pixel)), built by hand.

        Phi and Phi_inv share their assembly, so agreement between them says nothing about
        whether either is the intended matrix; this pins it independently.
        """
        psrs = _pulsars()
        gp = self._gp(psrs, ds.getspan(psrs))

        Phi = np.array(gp.Phi.getN(PIXPARS))
        pos = [psr.pos for psr in psrs]
        orf_matrix = np.array([[pixel_orf(pos_a, pos_b) for pos_b in pos] for pos_a in pos])
        spectrum = np.array(pixel_prior(None, None, PIXPARS['gw_log10_rho'], PIXPARS['gw_coefs']))

        expected = sum(np.kron(orf_matrix[:, :, pixel], np.diag(spectrum[:, pixel])) for pixel in range(NPIX))
        assert np.allclose(Phi, expected, rtol=1e-12, atol=0)

    def test_arraylikelihood_matches_globallikelihood(self):
        """The same pixel model gives the same logL on the matrix and metamath routes.

        These two backends can drift independently, and nothing else here would notice.
        """
        psrs = _pulsars()
        time_span = ds.getspan(psrs)

        global_likelihood = _globallikelihood(psrs, self._gp(psrs, time_span))
        all_params = ds.sample_uniform([param_name for param_name in global_likelihood.logL.params if param_name not in PIXPARS])
        all_params.update(PIXPARS)

        array_likelihood = ds.ArrayLikelihood(
            [ds.PulsarLikelihood([psr.residuals,
                                  ds.makenoise_measurement(psr, psr.noisedict),
                                  ds.makegp_timing(psr, svd=True)]) for psr in psrs],
            commongp=ds.makecommongp_fourier(psrs, ds.powerlaw, NFREQ, T=time_span, name='rednoise'),
            globalgp=self._gp(psrs, time_span))

        params_with_red_noise = dict(all_params)
        params_with_red_noise.update(ds.sample_uniform([param_name for param_name in array_likelihood.logL.params if param_name not in params_with_red_noise]))
        # strip the extra commongp contribution by comparing against a GlobalLikelihood
        # carrying the same per-pulsar red noise
        global_likelihood_red_noise = ds.GlobalLikelihood(
            [ds.PulsarLikelihood([psr.residuals,
                                  ds.makenoise_measurement(psr, psr.noisedict),
                                  ds.makegp_timing(psr, svd=True),
                                  ds.makegp_fourier(psr, ds.powerlaw, NFREQ, T=time_span, name='rednoise')])
             for psr in psrs],
            globalgp=self._gp(psrs, time_span))

        assert np.isclose(float(global_likelihood_red_noise.logL(params_with_red_noise)), float(array_likelihood.logL(params_with_red_noise)), rtol=1e-10)


class TestMultipleORFs:
    """Sums of ORF terms: Phi = sum over terms of Gamma_term (x) Spectrum_term, block diagonal in frequency."""

    def test_sum_of_kroneckers(self):
        """HD + monopole equals kron(hd_orf_matrix, diag(hd_spectrum)) + kron(monopole_orf_matrix, diag(monopole_spectrum)).

        Pins the mathematical content of priorfunc independently of how it is built, so a
        future rewrite of the assembly cannot quietly change the model.
        """
        psrs = _pulsars()
        time_span = ds.getspan(psrs)
        gp = ds.makeglobalgp_fourier(psrs, [ds.powerlaw, ds.powerlaw],
                                     [ds.hd_orf, ds.monopole_orf], components=NFREQ, T=time_span, name='gw')
        pars = {'gw_hdorf_log10_A': -14.5, 'gw_hdorf_gamma': 4.33,
                'gw_monopoleorf_log10_A': -15.0, 'gw_monopoleorf_gamma': 4.0}

        Phi = np.array(gp.Phi.getN(pars))
        pos = [psr.pos for psr in psrs]
        hd_orf_matrix = np.array([[ds.hd_orf(pos_a, pos_b) for pos_a in pos] for pos_b in pos])
        monopole_orf_matrix = np.array([[ds.monopole_orf(pos_a, pos_b) for pos_a in pos] for pos_b in pos])
        hd_spectrum = _spectrum(psrs, time_span, pars['gw_hdorf_log10_A'], pars['gw_hdorf_gamma'])
        monopole_spectrum = _spectrum(psrs, time_span, pars['gw_monopoleorf_log10_A'], pars['gw_monopoleorf_gamma'])

        assert np.allclose(Phi, np.kron(hd_orf_matrix, np.diag(hd_spectrum)) + np.kron(monopole_orf_matrix, np.diag(monopole_spectrum)))

    def test_invprior_matches_dense(self):
        """The stacked inverse of a two-term sum matches the generic dense inverse."""
        psrs = _pulsars()
        time_span = ds.getspan(psrs)
        gp = ds.makeglobalgp_fourier(psrs, [ds.powerlaw, ds.powerlaw],
                                     [ds.hd_orf, ds.monopole_orf], components=NFREQ, T=time_span, name='gw')
        pars = {'gw_hdorf_log10_A': -14.5, 'gw_hdorf_gamma': 4.33,
                'gw_monopoleorf_log10_A': -15.0, 'gw_monopoleorf_gamma': 4.0}

        fast, logdet_fast = gp.Phi_inv(pars)
        ref, logdet_ref = gp.Phi.make_inv()(pars)

        assert np.allclose(np.array(fast), np.array(ref), rtol=1e-10, atol=0)
        assert np.isclose(float(logdet_fast), float(logdet_ref), rtol=1e-12)

    def test_scalar_plus_basis_orf(self):
        """An isotropic HD term summed with a pixel-basis anisotropy term.

        Regression: this combination previously raised
        `TypeError: add got incompatible shapes for broadcasting`, because the multi-term
        assembly scaled by the ORF value instead of contracting the basis axis. It is also
        the model that gives anisotropy searches an isotropic anchor.
        """
        psrs = _pulsars()
        time_span = ds.getspan(psrs)
        gp = ds.makeglobalgp_fourier(psrs, [ds.powerlaw, pixel_prior],
                                     [ds.hd_orf, pixel_orf], components=NFREQ, T=time_span, name='gw')
        pars = {'gw_hdorf_log10_A': -14.5, 'gw_hdorf_gamma': 4.33,
                'gw_pixelorf_log10_rho': jnp.full(NFREQ, -7.5),
                'gw_pixelorf_coefs': jnp.ones((NFREQ, NPIX))}

        Phi = np.array(gp.Phi.getN(pars))
        assert Phi.shape == (len(psrs) * NMODE,) * 2
        assert np.isfinite(Phi).all()

        fast, logdet_fast = gp.Phi_inv(pars)
        ref, logdet_ref = gp.Phi.make_inv()(pars)
        assert np.allclose(np.array(fast), np.array(ref), rtol=1e-10, atol=0)
        assert np.isclose(float(logdet_fast), float(logdet_ref), rtol=1e-12)

        # the sum decomposes: HD part + pixel part
        pos = [psr.pos for psr in psrs]
        hd_orf_matrix = np.array([[ds.hd_orf(pos_a, pos_b) for pos_a in pos] for pos_b in pos])
        hd_spectrum = _spectrum(psrs, time_span, pars['gw_hdorf_log10_A'], pars['gw_hdorf_gamma'])
        pixel_orf_matrix = np.array([[pixel_orf(pos_a, pos_b).sum() for pos_a in pos] for pos_b in pos])
        pixel_spectrum = np.repeat(10.0 ** (2 * np.asarray(pars['gw_pixelorf_log10_rho'])), 2)
        assert np.allclose(Phi, np.kron(hd_orf_matrix, np.diag(hd_spectrum)) + np.kron(pixel_orf_matrix, np.diag(pixel_spectrum)))

    def test_frequency_correlated_term_falls_back(self):
        """One matrix-valued spectrum collapses the whole sum to the dense route."""
        psrs = _pulsars()
        time_span = ds.getspan(psrs)
        gp = ds.makeglobalgp_fourier(psrs, [ds.powerlaw, pixel_prior_freqcorr],
                                     [ds.hd_orf, pixel_orf], components=NFREQ, T=time_span, name='gw')
        pars = {'gw_hdorf_log10_A': -14.5, 'gw_hdorf_gamma': 4.33,
                'gw_pixelorf_log10_rho': jnp.full(NFREQ, -7.5),
                'gw_pixelorf_coefs': jnp.ones((NFREQ, NPIX)),
                'gw_pixelorf_log10_ell': jnp.array(0.3)}

        fast, logdet_fast = gp.Phi_inv(pars)
        ref, logdet_ref = gp.Phi.make_inv()(pars)

        assert np.allclose(np.array(fast), np.array(ref), rtol=1e-10, atol=0)
        assert np.isclose(float(logdet_fast), float(logdet_ref), rtol=1e-12)

    def test_logL_matches_dense(self):
        """Full logL for a two-term model agrees with the dense route."""
        psrs = _pulsars()
        time_span = ds.getspan(psrs)

        def gp():
            return ds.makeglobalgp_fourier(psrs, [ds.powerlaw, ds.powerlaw],
                                           [ds.hd_orf, ds.monopole_orf],
                                           components=NFREQ, T=time_span, name='gw')

        fast = _globallikelihood(psrs, gp())
        slow_gp = gp()
        slow_gp.Phi_inv = None
        slow = _globallikelihood(psrs, slow_gp)

        all_params = ds.sample_uniform(fast.logL.params)
        assert np.isclose(float(fast.logL(all_params)), float(slow.logL(all_params)), rtol=1e-10)


class TestParameterDependentORF:
    """Gamma itself carries sampled parameters."""

    def _gp(self, psrs, time_span, name='gw'):
        return ds.makeglobalgp_fourier(psrs, ds.powerlaw, mixed_orf, components=NFREQ, T=time_span, name=name)

    def test_orf_parameter_namespace(self):
        """ORF arguments land in a separate `_orf_` namespace from prior arguments.

        `mixed_orf` takes `alpha` and powerlaw takes `log10_A`/`gamma`; all three must be
        distinct parameters. The namespace exists so that an ORF argument named `gamma`
        cannot silently fuse with the power-law index.
        """
        psrs = _pulsars()
        gp = self._gp(psrs, ds.getspan(psrs))

        assert sorted(gp.Phi.params) == ['gw_gamma', 'gw_log10_A', 'gw_orf_alpha']
        assert sorted(gp.Phi_inv.params) == sorted(gp.Phi.params)

    def test_orf_parameter_namespace_multiterm(self):
        """With several ORFs the names carry the ORF name too: {name}_{orfname}_orf_{arg}."""
        psrs = _pulsars()
        time_span = ds.getspan(psrs)
        gp = ds.makeglobalgp_fourier(psrs, [ds.powerlaw, ds.powerlaw],
                                     [mixed_orf, ds.monopole_orf], components=NFREQ, T=time_span, name='gw')

        assert 'gw_mixedorf_orf_alpha' in gp.Phi.params
        assert 'gw_mixedorf_log10_A' in gp.Phi.params

    def test_constant_orf_gains_no_parameters(self):
        """A parameter-free ORF stays a build-time constant and adds nothing to sample.

        Guards the constant-folding path: dragging hd_orf into the traced graph would slow
        every existing model without changing any result, so nothing else would catch it.
        """
        psrs = _pulsars()
        gp = ds.makeglobalgp_fourier(psrs, ds.powerlaw, ds.hd_orf,
                                     components=NFREQ, T=ds.getspan(psrs), name='gw')

        assert sorted(gp.Phi.params) == ['gw_gamma', 'gw_log10_A']
        assert gp.factors is not None      # Kronecker shortcut still available
        assert hasattr(gp, 'separable_prior')

    def test_no_separable_prior(self):
        """A sampled Gamma has no constant Cholesky factor, so no separable prior.

        powerlaw is tagged as a diagonal spectrum; this guards the separable-prior check
        against reading `.ndim` off the vmapped ORF callable.
        """
        psrs = _pulsars()
        gp = self._gp(psrs, ds.getspan(psrs))

        assert ds.powerlaw.fourier_covariance == 'diagonal'
        assert not hasattr(gp, 'separable_prior')

    def test_matches_manual_phi(self):
        """Phi equals kron(Gamma(alpha), diag(spectrum)) built by hand at the same alpha."""
        psrs = _pulsars()
        time_span = ds.getspan(psrs)
        gp = self._gp(psrs, time_span)
        pars = {'gw_log10_A': -14.5, 'gw_gamma': 4.33, 'gw_orf_alpha': 0.3}

        Phi = np.array(gp.Phi.getN(pars))
        pos = [jnp.asarray(psr.pos) for psr in psrs]
        orf_matrix = np.array([[float(mixed_orf(pos_a, pos_b, 0.3)) for pos_a in pos] for pos_b in pos])
        spectrum = _spectrum(psrs, time_span, pars['gw_log10_A'], pars['gw_gamma'])

        assert np.allclose(Phi, np.kron(orf_matrix, np.diag(spectrum)))

    def test_reduces_to_hd(self):
        """At alpha = 0 the parameterized ORF reproduces the plain HD model.

        A continuity check on the parameterization: the sampled model must contain the
        fixed one as a special case, not merely resemble it.
        """
        psrs = _pulsars()
        time_span = ds.getspan(psrs)
        pars = {'gw_log10_A': -14.5, 'gw_gamma': 4.33}

        live = np.array(self._gp(psrs, time_span).Phi.getN({**pars, 'gw_orf_alpha': 0.0}))
        const = np.array(ds.makeglobalgp_fourier(psrs, ds.powerlaw, ds.hd_orf,
                                                 components=NFREQ, T=time_span, name='gw').Phi.getN(pars))

        assert np.allclose(live, const)

    def test_vmap_matches_python_loop(self):
        """The vectorized ORF evaluation equals a naive double loop over pulsar pairs.

        Pins the index convention as well as the arithmetic: vmap yields
        orf(pos[row], pos[col]), the same convention the build-time loop for a constant ORF uses.
        """
        psrs = _pulsars(4)
        pos = jnp.stack([jnp.asarray(psr.pos) for psr in psrs])
        alpha = 0.3

        vmapped = jax.vmap(jax.vmap(mixed_orf, in_axes=(None, 0, None)),
                           in_axes=(0, None, None))(pos, pos, alpha)
        looped = np.array([[float(mixed_orf(pos_a, pos_b, alpha)) for pos_b in pos] for pos_a in pos])

        assert np.allclose(np.array(vmapped), looped)

    def test_invprior_matches_dense(self):
        """The parameter-dependent route still inverts correctly."""
        psrs = _pulsars()
        gp = self._gp(psrs, ds.getspan(psrs))
        pars = {'gw_log10_A': -14.5, 'gw_gamma': 4.33, 'gw_orf_alpha': 0.3}

        fast, logdet_fast = gp.Phi_inv(pars)
        ref, logdet_ref = gp.Phi.make_inv()(pars)

        assert np.allclose(np.array(fast), np.array(ref), rtol=1e-10, atol=0)
        assert np.isclose(float(logdet_fast), float(logdet_ref), rtol=1e-12)

    def test_logL_gradient_wrt_orf_parameter(self):
        """The derivative of logL with respect to the ORF parameter alpha is finite and non-zero.

        The point of a parameter-dependent ORF is to sample it, and an ORF that got
        constant-folded or was silently non-traceable would give exactly zero gradient
        while every value-based test above still passed.
        """
        psrs = _pulsars()
        gp = self._gp(psrs, ds.getspan(psrs))
        global_likelihood = _globallikelihood(psrs, gp)

        pars = {'gw_log10_A': -14.5, 'gw_gamma': 4.33, 'gw_orf_alpha': 0.3}
        all_params = ds.sample_uniform([param_name for param_name in global_likelihood.logL.params if param_name not in pars])
        all_params.update(pars)

        grad = jax.grad(global_likelihood.logL)(all_params)
        dalpha = float(grad['gw_orf_alpha'])

        assert np.isfinite(dalpha)
        assert abs(dalpha) > 0.0


    def test_sequence_argument_is_sized_by_the_orf(self):
        """A typing.Sequence ORF argument takes its `(size)` suffix from `orf.sizes`.

        Its length belongs to the ORF, not to the Fourier basis: sizing it from
        `components` gave the wrong length, and a non-integer `components` put the whole
        array into the parameter name.
        """
        psrs = _pulsars()
        time_span = ds.getspan(psrs)

        def seq_orf(pos1, pos2, clm: typing.Sequence):
            return hd_traceable(pos1, pos2) + clm[0] * jnp.where(jnp.all(pos1 == pos2), 1.0 + 1.0e-6, 1.0)

        with pytest.raises(ValueError, match="sizes"):
            ds.makeglobalgp_fourier(psrs, ds.powerlaw, seq_orf, components=NFREQ, T=time_span, name='gw')

        seq_orf.sizes = {'clm': 3}
        for components in (NFREQ, np.arange(1, NFREQ + 1)):
            gp = ds.makeglobalgp_fourier(psrs, ds.powerlaw, seq_orf, components=components, T=time_span, name='gw')
            assert sorted(gp.Phi.params) == ['gw_gamma', 'gw_log10_A', 'gw_orf_clm(3)']

    def test_indefinite_phi_is_not_silently_inverted(self):
        """With Cholesky factorization a non-positive-definite Phi gives NaN, not a finite log|det|.

        The stacked inverse must behave like the dense route here: a sampler wandering to
        an ORF parameter where Gamma is indefinite has to see the point rejected.
        """
        psrs = _pulsars()
        gp = self._gp(psrs, ds.getspan(psrs))
        pars = {'gw_log10_A': -14.5, 'gw_gamma': 4.33, 'gw_orf_alpha': -2.0}

        assert np.linalg.eigvalsh(np.array(gp.Phi.getN(pars))).min() < 0
        assert ds.utils.matrix_norm == 2.0      # Cholesky, the default
        assert not np.isfinite(float(gp.Phi_inv(pars)[1]))
        assert not np.isfinite(float(gp.Phi.make_inv()(pars)[1]))


class TestScalarORFUnchanged:
    """Non-regression on the path that was not modified."""

    def test_kronecker_structure_and_shortcut(self):
        """HD-only Phi is still Gamma (x) spectrum, with the build-time inverse still in place.

        Cheap insurance that adding the basis-valued and parameter-dependent routes left
        the hot path -- the one every existing model uses -- untouched.
        """
        psrs = _pulsars()
        time_span = ds.getspan(psrs)
        gp = ds.makeglobalgp_fourier(psrs, ds.powerlaw, ds.hd_orf, components=NFREQ, T=time_span, name='gw')
        pars = {'gw_log10_A': -14.5, 'gw_gamma': 4.33}

        Phi = np.array(gp.Phi.getN(pars))
        pos = [psr.pos for psr in psrs]
        orf_matrix = np.array([[ds.hd_orf(pos_a, pos_b) for pos_a in pos] for pos_b in pos])
        spectrum = _spectrum(psrs, time_span, pars['gw_log10_A'], pars['gw_gamma'])

        assert np.allclose(Phi, np.kron(orf_matrix, np.diag(spectrum)))
        assert gp.Phi_inv is not None and gp.factors is not None

        fast, logdet_fast = gp.Phi_inv(pars)
        ref, logdet_ref = gp.Phi.make_inv()(pars)
        assert np.allclose(np.array(fast), np.array(ref), rtol=1e-10, atol=0)
        assert np.isclose(float(logdet_fast), float(logdet_ref), rtol=1e-12)

    def test_asymmetric_orf_is_rejected(self):
        """An ORF that is not symmetric in its two positions does not define a covariance."""
        psrs = _pulsars()

        def lopsided_orf(pos1, pos2):
            return 1.0 if np.all(pos1 == pos2) else 0.1 * pos1[0]

        with pytest.raises(ValueError, match="not symmetric"):
            ds.makeglobalgp_fourier(psrs, ds.powerlaw, lopsided_orf, components=NFREQ,
                                    T=ds.getspan(psrs), name='gw')


# ---------------------------------------------------------------------------
# Pinning tests for makeglobalgp_fourier: every route against the formula
# ---------------------------------------------------------------------------
#
# Notation (sizes used in the shape comments below):
#   n_psr        -- number of pulsars
#   n_mode       -- number of Fourier basis columns per pulsar (sine and cosine
#                   counted separately, so 2 * NFREQ)
#   n_orf_basis  -- number of basis elements of a basis-valued ORF (here NPIX)
#
# The prior covariance is Phi = sum over terms of Gamma_term (x) Spectrum_term, in the
# pulsar-major, mode-inner layout: row index = psr_index * n_mode + mode_index. The
# reference below builds that sum directly with numpy Kronecker products, so it
# shares no code with the implementation.

def powerlaw_freqcorr(f, df, log10_A, gamma, log10_ell):
    """A power law whose frequency bins are correlated -> (n_mode, n_mode).

    Scalar-ORF counterpart of `pixel_prior_freqcorr`: a squared-exponential
    correlation between bins, scaled so that the diagonal is the power law.
    """
    power = ds.powerlaw(f, df, log10_A, gamma)
    mode_index = jnp.arange(len(f))
    correlation = jnp.exp(-0.5 * ((mode_index[:, None] - mode_index[None, :]) / 10 ** log10_ell) ** 2)
    return jnp.sqrt(power)[:, None] * correlation * jnp.sqrt(power)[None, :]


def _orf_matrix(orf, psrs, *orf_args):
    """Gamma as an array: (n_psr, n_psr) or (n_psr, n_psr, n_orf_basis).

    Entry [row, col] is orf(pos_row, pos_col), the convention the implementation uses
    for both constant and parameter-dependent ORFs (which must be symmetric anyway).
    """
    positions = [jnp.asarray(psr.pos) if orf_args else psr.pos for psr in psrs]
    return np.array([[np.asarray(orf(pos_row, pos_col, *orf_args)) for pos_col in positions]
                     for pos_row in positions])


def _reference_phi(terms):
    """Phi from the formula: sum over terms and ORF basis elements of
    Gamma_term[..., orf_basis] (x) Spectrum_term[..., orf_basis].

    Each term is (orf_matrix, spectrum). A scalar ORF has shape (n_psr, n_psr) and a
    basis-valued one (n_psr, n_psr, n_orf_basis); a spectrum is diagonal, (n_mode,) or
    (n_mode, n_orf_basis), or frequency-correlated, (n_mode, n_mode) or
    (n_mode, n_mode, n_orf_basis).
    """
    phi = 0.0
    for orf_matrix, spectrum in terms:
        spectrum = np.asarray(spectrum)
        if orf_matrix.ndim == 2:              # promote a scalar ORF to a one-element basis
            orf_matrix, spectrum = orf_matrix[..., None], spectrum[..., None]
        is_correlated = spectrum.ndim == 3    # (n_mode, n_mode, n_orf_basis)
        for basis_index in range(orf_matrix.shape[-1]):
            spectrum_matrix = (spectrum[..., basis_index] if is_correlated
                               else np.diag(spectrum[:, basis_index]))
            phi = phi + np.kron(orf_matrix[..., basis_index], spectrum_matrix)
    return phi


def _reference_inverse(phi, n_psr, n_mode, block_diagonal):
    """(Phi^-1, log|Phi|), computed in numpy.

    When Phi is block-diagonal in frequency each (n_psr, n_psr) block is inverted on
    its own -- far better conditioned than inverting the whole matrix, so the
    reference is accurate enough for a ~1e-12 comparison. Otherwise dense numpy.
    """
    if not block_diagonal:
        return np.linalg.inv(phi), np.linalg.slogdet(phi)[1]

    phi_inverse, log_det = np.zeros_like(phi), 0.0
    for mode_index in range(n_mode):
        rows = np.arange(n_psr) * n_mode + mode_index
        block = phi[np.ix_(rows, rows)]
        phi_inverse[np.ix_(rows, rows)] = np.linalg.inv(block)
        log_det += np.linalg.slogdet(block)[1]
    return phi_inverse, log_det


def _relative_error(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    return np.abs(actual - expected).max() / np.abs(expected).max()


_HD_PARS = {'gw_log10_A': -14.5, 'gw_gamma': 4.33}
_MIXED_PARS = {**_HD_PARS, 'gw_orf_alpha': 0.3}


def _route_cases():
    """One entry per route through makeglobalgp_fourier.

    Each case: (priors, orfs, params, reference_terms, block_diagonal, expected_params,
    has_factors, has_separable_prior). `reference_terms(psrs, freqs, freq_widths)`
    returns the (orf_matrix, spectrum) list for `_reference_phi`.

    `expected_params` pins the *current order* of Phi.params: a single term with a
    parameter-free ORF keeps the prior's argument order, everything else is sorted.
    """
    def spectrum(prior, params, prefix, *args):
        return lambda freqs, freq_widths: prior(freqs, freq_widths, *[params[prefix + arg] for arg in args])

    multi_pars = {'gw_hdorf_log10_A': -14.5, 'gw_hdorf_gamma': 4.33,
                  'gw_pixelorf_log10_rho': jnp.full(NFREQ, -7.5),
                  'gw_pixelorf_coefs': jnp.linspace(0.5, 1.5, NFREQ * NPIX).reshape(NFREQ, NPIX)}
    multi_corr_pars = {'gw_mixedorf_log10_A': -14.5, 'gw_mixedorf_gamma': 4.33,
                       'gw_mixedorf_orf_alpha': 0.3,
                       'gw_pixelorf_log10_rho': jnp.full(NFREQ, -7.5),
                       'gw_pixelorf_coefs': jnp.linspace(0.5, 1.5, NFREQ * NPIX).reshape(NFREQ, NPIX),
                       'gw_pixelorf_log10_ell': jnp.array(0.3)}
    pix_pars = {'gw_log10_rho': jnp.full(NFREQ, -7.0),
                'gw_coefs': jnp.linspace(0.5, 1.5, NFREQ * NPIX).reshape(NFREQ, NPIX)}
    pix_corr_pars = {**pix_pars, 'gw_log10_ell': jnp.array(0.3)}
    hd_corr_pars = {**_HD_PARS, 'gw_log10_ell': jnp.array(0.3)}
    mixed_corr_pars = {**_MIXED_PARS, 'gw_log10_ell': jnp.array(0.3)}

    return {
        'kronecker_hd': (
            ds.powerlaw, ds.hd_orf, _HD_PARS,
            lambda psrs, freqs, widths: [(_orf_matrix(ds.hd_orf, psrs),
                                          ds.powerlaw(freqs, widths, -14.5, 4.33))],
            True, ['gw_log10_A', 'gw_gamma'], True, True),
        'kronecker_hd_correlated': (
            powerlaw_freqcorr, ds.hd_orf, hd_corr_pars,
            lambda psrs, freqs, widths: [(_orf_matrix(ds.hd_orf, psrs),
                                          powerlaw_freqcorr(freqs, widths, -14.5, 4.33, 0.3))],
            False, ['gw_log10_A', 'gw_gamma', 'gw_log10_ell'], True, False),
        'constant_pixel': (
            pixel_prior, pixel_orf, pix_pars,
            lambda psrs, freqs, widths: [(_orf_matrix(pixel_orf, psrs),
                                          pixel_prior(freqs, widths, *pix_pars.values()))],
            True, ['gw_log10_rho', 'gw_coefs'], False, False),
        'constant_pixel_correlated': (
            pixel_prior_freqcorr, pixel_orf, pix_corr_pars,
            lambda psrs, freqs, widths: [(_orf_matrix(pixel_orf, psrs),
                                          pixel_prior_freqcorr(freqs, widths, *pix_corr_pars.values()))],
            False, ['gw_log10_rho', 'gw_coefs', 'gw_log10_ell'], False, False),
        'parameter_orf': (
            ds.powerlaw, mixed_orf, _MIXED_PARS,
            lambda psrs, freqs, widths: [(_orf_matrix(mixed_orf, psrs, 0.3),
                                          ds.powerlaw(freqs, widths, -14.5, 4.33))],
            True, ['gw_gamma', 'gw_log10_A', 'gw_orf_alpha'], False, False),
        'parameter_orf_correlated': (
            powerlaw_freqcorr, mixed_orf, mixed_corr_pars,
            lambda psrs, freqs, widths: [(_orf_matrix(mixed_orf, psrs, 0.3),
                                          powerlaw_freqcorr(freqs, widths, -14.5, 4.33, 0.3))],
            False, ['gw_gamma', 'gw_log10_A', 'gw_log10_ell', 'gw_orf_alpha'], False, False),
        'multi_term': (
            [ds.powerlaw, pixel_prior], [ds.hd_orf, pixel_orf], multi_pars,
            lambda psrs, freqs, widths: [
                (_orf_matrix(ds.hd_orf, psrs), ds.powerlaw(freqs, widths, -14.5, 4.33)),
                (_orf_matrix(pixel_orf, psrs), pixel_prior(freqs, widths, multi_pars['gw_pixelorf_log10_rho'],
                                                           multi_pars['gw_pixelorf_coefs']))],
            True, ['gw_hdorf_gamma', 'gw_hdorf_log10_A', 'gw_pixelorf_coefs', 'gw_pixelorf_log10_rho'],
            False, False),
        'multi_term_correlated': (
            [ds.powerlaw, pixel_prior_freqcorr], [mixed_orf, pixel_orf], multi_corr_pars,
            lambda psrs, freqs, widths: [
                (_orf_matrix(mixed_orf, psrs, 0.3), ds.powerlaw(freqs, widths, -14.5, 4.33)),
                (_orf_matrix(pixel_orf, psrs), pixel_prior_freqcorr(
                    freqs, widths, multi_corr_pars['gw_pixelorf_log10_rho'],
                    multi_corr_pars['gw_pixelorf_coefs'], multi_corr_pars['gw_pixelorf_log10_ell']))],
            False, ['gw_mixedorf_gamma', 'gw_mixedorf_log10_A', 'gw_mixedorf_orf_alpha',
                    'gw_pixelorf_coefs', 'gw_pixelorf_log10_ell', 'gw_pixelorf_log10_rho'],
            False, False),
    }


_ROUTES = _route_cases()


class TestFourierGlobalGPRoutes:
    """Pin every route of makeglobalgp_fourier: values, parameter names, attributes.

    For each route: Phi, Phi^-1 and log|Phi| against the Kronecker-sum formula, the
    exact Phi.params order, and the attributes downstream code reads. The expectations
    were taken from the pre-refactor implementation, so they serve as its regression
    baseline.
    """

    @staticmethod
    def _build(route_name, psrs, time_span):
        priors, orfs = _ROUTES[route_name][:2]
        return ds.makeglobalgp_fourier(psrs, priors, orfs, components=NFREQ, T=time_span, name='gw')

    @pytest.mark.parametrize('route_name', list(_ROUTES))
    def test_phi_inverse_and_logdet_match_formula(self, route_name):
        """Phi, Phi^-1 and log|Phi| agree with the Kronecker-sum formula to ~1e-12."""
        _, _, params, reference_terms, block_diagonal = _ROUTES[route_name][:5]
        psrs = _pulsars()
        time_span = ds.getspan(psrs)
        gp = self._build(route_name, psrs, time_span)

        freqs, freq_widths, _ = ds.fourierbasis(psrs[0], NFREQ, time_span)
        n_psr, n_mode = len(psrs), len(freqs)
        phi_reference = _reference_phi(reference_terms(psrs, jnp.asarray(freqs), jnp.asarray(freq_widths)))
        inverse_reference, logdet_reference = _reference_inverse(phi_reference, n_psr, n_mode, block_diagonal)

        phi = np.asarray(gp.Phi.getN(params))
        phi_inverse, logdet = gp.Phi_inv(params)

        assert phi.shape == (n_psr * n_mode, n_psr * n_mode)
        assert _relative_error(phi, phi_reference) < 1e-12
        # a dense inverse of a frequency-correlated Phi is limited by its condition number
        inverse_tolerance = 1e-12 if block_diagonal else 1e-9
        assert _relative_error(phi_inverse, inverse_reference) < inverse_tolerance
        assert abs(float(logdet) - logdet_reference) < 1e-12 * abs(logdet_reference)

    @pytest.mark.parametrize('route_name', list(_ROUTES))
    def test_parameter_names_and_order(self, route_name):
        """The exact Phi.params list, order included, for every route."""
        expected_params = _ROUTES[route_name][5]
        psrs = _pulsars()
        gp = self._build(route_name, psrs, ds.getspan(psrs))

        assert list(gp.Phi.params) == expected_params
        assert list(gp.Phi.getN.params) == expected_params
        assert sorted(gp.Phi_inv.params) == sorted(expected_params)

    @pytest.mark.parametrize('route_name', list(_ROUTES))
    def test_attribute_contract(self, route_name):
        """What downstream code reads off the returned GP.

        `factors` is always present (callable on the Kronecker route, else None);
        `separable_prior` exists only for a constant scalar ORF with a diagonal-tagged
        spectrum; `Phi_inv` is the very object the noise matrix uses as its inverse;
        `means` exists only when asked for.
        """
        orfs = _ROUTES[route_name][1]
        orf_list = orfs if isinstance(orfs, list) else [orfs]
        has_factors, has_separable_prior = _ROUTES[route_name][6:]
        psrs = _pulsars()
        gp = self._build(route_name, psrs, ds.getspan(psrs))

        assert hasattr(gp, 'factors')
        assert callable(gp.factors) if has_factors else gp.factors is None
        assert hasattr(gp, 'separable_prior') == has_separable_prior
        assert gp.Phi_inv is gp.Phi.inv
        assert not hasattr(gp, 'means')
        assert gp.Phi.getN.type is jax.Array
        assert gp.Phi_inv.type is jax.Array
        assert gp.orfnames == [orf.__name__ for orf in orf_list]
        n_mode = 2 * NFREQ
        assert gp.index == {f'{psr.name}_gw_coefficients({n_mode})': slice(n_mode * psr_index, n_mode * (psr_index + 1))
                            for psr_index, psr in enumerate(psrs)}
        assert gp.name == [psr.name for psr in psrs]
        assert gp.gpname == 'gw'

    def test_means_attribute_when_requested(self):
        """`means` appears, with per-pulsar parameter names, only when a means function is given."""
        psrs = _pulsars()

        def offset_mean(f, df, offset):
            return offset * jnp.ones_like(f)

        gp = ds.makeglobalgp_fourier(psrs, ds.powerlaw, ds.hd_orf, components=NFREQ,
                                     T=ds.getspan(psrs), name='gw', means=offset_mean)
        assert gp.means.params == sorted(f'{psr.name}_meanFourierGlobalGP_offset' for psr in psrs)
        means = gp.means({f'{psr.name}_meanFourierGlobalGP_offset': 2.0 for psr in psrs})
        assert means.shape == (len(psrs) * 2 * NFREQ,)

    def test_constant_orfs_add_no_parameters(self):
        """Parameter-free ORFs (scalar, basis-valued, several at once) add nothing to sample."""
        psrs = _pulsars()
        time_span = ds.getspan(psrs)
        for route_name in ['kronecker_hd', 'constant_pixel', 'constant_pixel_correlated', 'multi_term']:
            gp = self._build(route_name, psrs, time_span)
            assert not any('_orf_' in param for param in gp.Phi.params), route_name

        gp = ds.makeglobalgp_fourier(psrs, [ds.powerlaw, ds.powerlaw], [ds.hd_orf, ds.monopole_orf],
                                     components=NFREQ, T=time_span, name='gw')
        assert gp.Phi.params == ['gw_hdorf_gamma', 'gw_hdorf_log10_A',
                                 'gw_monopoleorf_gamma', 'gw_monopoleorf_log10_A']

    def test_mismatched_shapes_raise_clear_errors(self):
        """A spectrum that does not fit its ORF raises a ValueError naming the sizes.

        Checked on both routes: a pixel ORF with the wrong number of basis columns in the
        spectrum, and a scalar ORF with a spectrum of the wrong length.
        """
        psrs = _pulsars()
        time_span = ds.getspan(psrs)

        def short_pixel_prior(f, df, log10_rho):
            return jnp.repeat(10.0 ** (2 * log10_rho), 2)[:, None] * jnp.ones((1, NPIX - 1))

        gp = ds.makeglobalgp_fourier(psrs, short_pixel_prior, pixel_orf, components=NFREQ, T=time_span, name='gw')
        with pytest.raises(ValueError, match='n_orf_basis'):
            gp.Phi.getN({'gw_log10_rho': jnp.full(NFREQ, -7.0)})

        def long_powerlaw(f, df, log10_A, gamma):
            return jnp.append(ds.powerlaw(f, df, log10_A, gamma), 1.0)

        gp = ds.makeglobalgp_fourier(psrs, long_powerlaw, ds.hd_orf, components=NFREQ, T=time_span, name='gw')
        with pytest.raises(ValueError, match='n_mode'):
            gp.Phi_inv(_HD_PARS)

    def test_wrong_ndim_and_non_square_orf_raise_clear_errors(self):
        """The remaining shape checks raise clear ValueErrors.

        A spectrum with the wrong number of axes, an ORF value that is not square over
        pulsars, and an ORF value with too many axes.
        """
        psrs = _pulsars()
        time_span = ds.getspan(psrs)
        params = {'gw_log10_A': -14.5, 'gw_gamma': 4.33}

        def matrix_per_basis_powerlaw(f, df, log10_A, gamma):       # 4 axes: one too many
            return ds.powerlaw(f, df, log10_A, gamma)[:, None, None, None] * jnp.ones((1, 1, 1, NPIX))

        gp = ds.makeglobalgp_fourier(psrs, matrix_per_basis_powerlaw, pixel_orf, components=NFREQ, T=time_span, name='gw')
        with pytest.raises(ValueError, match='axes'):
            gp.Phi.getN(params)

        # an ORF evaluated over pulsar pairs is always square, so the non-square branch is
        # reached only by calling the check directly
        with pytest.raises(ValueError, match=r'must give \(n_psr, n_psr\)'):
            ds.multipulsar_gp._fourier_gp_check_shapes(jnp.ones((len(psrs), len(psrs) - 1)), jnp.ones(NMODE), NMODE)

        def four_axis_orf(pos1, pos2, alpha):
            return alpha * jnp.ones((2, 2)) * jnp.dot(pos1, pos2)

        gp = ds.makeglobalgp_fourier(psrs, ds.powerlaw, four_axis_orf, components=NFREQ, T=time_span, name='gw')
        with pytest.raises(ValueError, match=r'must give \(n_psr, n_psr\)'):
            gp.Phi.getN({**params, 'gw_orf_alpha': 1.0})

    @pytest.mark.parametrize('route_name', ['kronecker_hd', 'kronecker_hd_correlated'])
    def test_factors_reconstruct_phi(self, route_name):
        """gp.factors returns Cholesky factors of Gamma and of the spectrum whose Kronecker product is Phi.

        Regression (fixed in the refactor): with a diagonal spectrum such as powerlaw
        this used to raise, because the 1-D spectrum was handed straight to cho_factor.
        """
        params = _ROUTES[route_name][2]
        psrs = _pulsars()
        gp = self._build(route_name, psrs, ds.getspan(psrs))

        (orf_factor, orf_lower), (spectrum_factor, spectrum_lower) = gp.factors(params)

        def from_cholesky(factor, lower):
            triangle = np.tril(factor) if lower else np.triu(factor).T
            return triangle @ triangle.T

        phi = np.kron(from_cholesky(np.asarray(orf_factor), orf_lower),
                      from_cholesky(np.asarray(spectrum_factor), spectrum_lower))
        assert _relative_error(phi, gp.Phi.getN(params)) < 1e-12


def _likelihood(psrs, time_span, priors, orfs, kind):
    """A GlobalLikelihood, or an ArrayLikelihood with per-pulsar red noise, around one global GP."""
    pulsar_likelihoods = [ds.PulsarLikelihood([psr.residuals,
                                               ds.makenoise_measurement(psr, psr.noisedict),
                                               ds.makegp_timing(psr, svd=True)]) for psr in psrs]
    gp = ds.makeglobalgp_fourier(psrs, priors, orfs, components=NFREQ, T=time_span, name='gw')
    if kind == 'global':
        return ds.GlobalLikelihood(pulsar_likelihoods, globalgp=gp)
    return ds.ArrayLikelihood(pulsar_likelihoods,
                              commongp=ds.makecommongp_fourier(psrs, ds.powerlaw, NFREQ, T=time_span, name='rednoise'),
                              globalgp=gp)


@pytest.mark.parametrize('kind', ['global', 'array'])
@pytest.mark.parametrize('route_name', ['multi_term', 'multi_term_correlated', 'parameter_orf',
                                        'constant_pixel_correlated'])
def test_metamath_matches_matrix_backend(route_name, kind):
    """logL is the same on the matrix and metamath kernels for the non-Kronecker routes.

    Both GlobalLikelihood and ArrayLikelihood support every route on both backends.
    """
    priors, orfs, params = _ROUTES[route_name][:3]
    psrs = _pulsars()
    time_span = ds.getspan(psrs)

    saved_kernels = ds.config()
    values = {}
    try:
        for kernels in ['matrix', 'metamath']:
            ds.config(kernels=kernels)
            likelihood = _likelihood(psrs, time_span, priors, orfs, kind)
            np.random.seed(1)
            all_params = dict(params)
            all_params.update(ds.sample_uniform(sorted(name for name in likelihood.logL.params
                                                       if name not in params)))
            values[kernels] = float(likelihood.logL(all_params))
    finally:
        ds.config(kernels=saved_kernels)

    assert np.isfinite(values['matrix'])
    assert np.isclose(values['metamath'], values['matrix'], rtol=1e-12, atol=0)
