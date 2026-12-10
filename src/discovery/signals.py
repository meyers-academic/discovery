from functools import partial, reduce
import operator
import os
import re
import inspect
import math as _math
import types
import typing
import warnings
from collections.abc import Iterable

import numpy as np
import scipy.interpolate as si
import jax
import jax.numpy as jnp

from . import utils
from . import _kernels as kernels
from . import const
from .structured import SeparableFourierPrior, diagonal_fourier_covariance

# residuals

def residuals(psr):
    return psr.residuals


# EFAC/EQUAD/ECORR noise
#
# The measurement-noise constructors `makenoise_measurement` and
# `makenoise_measurement_simple` now live in `measurement_noise.py` (collapsed
# form -- no _novar/_var class enumeration; the variant is chosen by the
# `_kernels` factory). They are re-exported at the bottom of this module so
# `signals.makenoise_measurement` and `ds.makenoise_measurement` keep resolving.

# nanograv backends
def selection_backend_flags(psr):
    return psr.backend_flags


# ECORR

# quantization
# note the resulting ecorr degrees of freedom are slightly different than in enterprise
# (and of course I forgot about it)

# bins = (psr.toas + 0.5).astype(np.int64)
# uniques, counts = np.unique(bins, return_counts=True)
# Umat = jnp.array(np.vstack([bins == unique for unique, count in zip(uniques, counts) if count > 1]).astype(jnp.float64).T)

def quantize(toas, dt=1.0):
    isort = np.argsort(toas)
    bins = np.zeros_like(toas, np.int64)

    b, v = 0, toas.min()
    for j in isort:
        if toas[j] - v > dt:
            v = toas[j]
            b = b + 1

        bins[j] = b

    return bins

# no backends
def makegp_ecorr_simple(psr, noisedict={}):
    log10_ecorr = f'{psr.name}_log10_ecorr'
    params = [log10_ecorr]

    bins = quantize(psr.toas)
    Umat = np.vstack([bins == i for i in range(bins.max() + 1)]).T
    ones = np.ones(Umat.shape[1], dtype=np.float64)

    if all(par in noisedict for par in params):
        phi = (10.0**(2.0 * noisedict[log10_ecorr])) * ones

        return utils.ConstantGP(kernels.NoiseMatrix1D_novar(phi), Umat)
    else:
        ones = utils.jnparray(ones)
        def getphi(params):
            return (10.0**(2.0 * params[log10_ecorr])) * ones
        getphi.params = params

        return utils.VariableGP(kernels.NoiseMatrix1D_var(getphi), Umat)

# nanograv backends
def makegp_ecorr(psr, noisedict={}, enterprise=False, scale=1.0, selection=selection_backend_flags, variable=False, name='ecorrGP'):
    log10_ecorrs, Umats = [], []

    backend_flags = selection(psr)
    backends = [b for b in sorted(set(backend_flags)) if b != '']
    masks = [np.array(backend_flags == backend) for backend in backends]
    for backend, mask in zip(backends, masks):
        log10_ecorrs.append(f'{psr.name}_{backend}_log10_ecorr')


        # For handling the single backend case
        if len(np.unique(masks)) == 1:
            # for those pulsar with only one backend
            first_valid_bin = 0
        else:
            # if the mask contains zeros
            # the zeros in quantize below end up in the
            # first entry, which we skip later.
            first_valid_bin = 1

        bins = quantize(psr.toas * mask)

        if enterprise:
            # legacy accounting of degrees of freedom
            uniques, counts = np.unique(bins, return_counts=True)
            epoch_masks = [bins == i for i, cnt in zip(
                uniques[first_valid_bin:],
                counts[first_valid_bin:]) if cnt > 1]

            if epoch_masks:
                U_backend = np.vstack(epoch_masks).T
            else:
                # if there is no ToAs observed at the same time
                U_backend = np.zeros((len(bins), 0))

            Umats.append(U_backend)
        else:
            Umats.append(np.vstack([bins == i for i in range(first_valid_bin, bins.max() + 1)]).T)
    Umatall = np.hstack(Umats)
    params = log10_ecorrs

    pmasks, cnt = [], 0
    for Umat in Umats:
        z = np.zeros(Umatall.shape[1], dtype=np.float64)
        z[cnt:cnt+Umat.shape[1]] = 1.0
        pmasks.append(z)
        cnt = cnt + Umat.shape[1]
    logscale = np.log10(scale)

    if all(par in noisedict for par in params):
        phi = sum(10.0**(2 * (logscale + noisedict[log10_ecorr])) * pmask for (log10_ecorr, pmask) in zip(log10_ecorrs, pmasks))

        if variable:
            def getphi(params):
                return phi
            getphi.params = []

            gp = utils.VariableGP(kernels.NoiseMatrix1D_var(getphi), Umatall)
            gp.index = {f'{psr.name}_{name}_coefficients({Umatall.shape[1]})': slice(0,Umatall.shape[1])} # better for cosine
            gp.name, gp.pos = psr.name, psr.pos
            gp.gpname, gp.gpcommon = name, []

            return gp
        else:
            gp = utils.ConstantGP(kernels.NoiseMatrix1D_novar(phi), Umatall)
            gp.index = {f'{psr.name}_{name}_coefficients({Umatall.shape[1]})': slice(0, Umatall.shape[1])}
            gp.name, gp.pos = psr.name, psr.pos
            gp.gpname, gp.gpcommon = name, []
            return gp
    else:
        pmasks = [utils.jnparray(pmask) for pmask in pmasks]
        def getphi(params):
            return sum(10.0**(2 * (logscale + params[log10_ecorr])) * pmask for (log10_ecorr, pmask) in zip(log10_ecorrs, pmasks))
        getphi.params = params

        gp = utils.VariableGP(kernels.NoiseMatrix1D_var(getphi), Umatall)
        gp.index = {f'{psr.name}_{name}_coefficients({Umatall.shape[1]})': slice(0,Umatall.shape[1])} # better for cosine
        gp.name, gp.pos = psr.name, psr.pos
        gp.gpname, gp.gpcommon = name, []

        return gp


# timing model

def makegp_improper(psr, fmat, constant=1.0e40, name='improperGP', variable=False, project=False):
    """Flat-prior GP on basis ``fmat``. ``project=True`` marginalizes it by projection
    (float32-safe); unrelated to ``project`` in :func:`makegp_improper_varF`."""
    if variable:
        phi = utils.jnparray(constant * np.ones(fmat.shape[1]))

        def getphi(params):
            return phi
        getphi.params = []

        gp = utils.VariableGP(kernels.NoiseMatrix1D_var(getphi), fmat)
        gp.index = {f'{psr.name}_{name}_coefficients({fmat.shape[1]})': slice(0, fmat.shape[1])}
    else:
        gp = utils.ConstantGP(kernels.NoiseMatrix1D_novar(constant * np.ones(fmat.shape[1])), fmat)

    gp.name = psr.name
    gp.gpname = name
    # `project=True` marks this improper GP to be marginalized by orthogonal
    # projection (the exact flat-prior limit) rather than by feeding its huge
    # prior variance through the Woodbury solve -- the float32-safe path. See
    # dev_architecture/single_precision/docs/adr/0004-timing-model-projection.md.
    # Off by default, so existing models are byte-identical.
    gp.project = project

    return gp

def makegp_timing(psr, constant=None, variance=None, svd=False, scale=1.0, variable=False, project=False):
    if svd:
        fmat, _, _ = np.linalg.svd(scale * psr.Mmat, full_matrices=False)
    else:
        fmat = np.array(psr.Mmat / np.sqrt(np.sum(psr.Mmat**2, axis=0)), dtype=np.float64)

    if variance is None:
        if constant is None:
            constant = 1.0e40
        # else constant can stay what it is
    else:
        if constant is None:
            constant = variance * psr.Mmat.shape[0] / psr.Mmat.shape[1]
            return makegp_improper(psr, fmat, constant=constant, name='timingmodel', variable=variable, project=project)
        else:
            raise ValueError("signals.makegp_timing() can take a specification of _either_ `constant` or `variance`.")

    return makegp_improper(psr, fmat, constant=constant, name='timingmodel', variable=variable, project=project)

# chromatic quadratic filter closed over a variable chromatic index
def chromatic_quad_basis(
        psr,
        fref: float = 1400.0,
        chrom_idx: typing.Optional[float] = None,
) -> typing.Union[jnp.ndarray, typing.Callable]:
    """Normalized quadratic basis for a chromatic (radio-frequency dependent) process.

    Analogous to the DM, DM1, DM2 timing-model terms but for an arbitrary chromatic
    index. Adding it as a GP rather than through the timing model lets the chromatic
    index parameter be shared with a free chromatic Fourier GP (see
    :func:`fourierbasis_chrom`) by giving both signals the same ``name``.


    Parameters
    ----------
    psr : :class:`pulsar.Pulsar`
        Discovery Pulsar object containing TOAs and radio frequencies.
    fref : float, optional
        Reference frequency in MHz for the chromatic scaling. Default is 1400.0.
    chrom_idx : float, optional
        Chromatic (radio-frequency) index. If ``None`` (default) a callable
        ``fmat(chrom_idx) -> jnp.ndarray`` is returned so the index can be a free
        parameter; if a value is given, the fixed :math:`N_\\mathrm{TOA} \\times 3`
        basis matrix is returned directly.

    Returns
    -------
    Callable or jnp.ndarray
        When *chrom_idx* is ``None``, a function ``fmat(chrom_idx)`` returning the
        normalized :math:`N_\\mathrm{TOA} \\times 3` basis (with a ``.ncol`` attribute
        giving the column count). Otherwise the evaluated basis matrix.
    """
    ret = np.zeros((len(psr.toas), 3))
    t0 = (psr.toas.max() + psr.toas.min()) / 2
    for ii in range(3):
        ret[:, ii] = (psr.toas - t0) ** (ii)
    f_scale = (fref / psr.freqs)

    def fmat_func(chrom_idx):
        retp = ret * f_scale[:, None] ** chrom_idx
        norm = jnp.sqrt(jnp.sum(retp**2, axis=0))
        return retp / norm
    fmat_func.ncol = ret.shape[1]

    if chrom_idx is not None:
        return fmat_func(chrom_idx)
    return fmat_func

# Fourier GP

def getspan(psrs):
    if isinstance(psrs, Iterable):
        return max(psr.toas.max() for psr in psrs) - min(psr.toas.min() for psr in psrs)
    else:
        return psrs.toas.max() - psrs.toas.min()

def getstart(psrs):
    if isinstance(psrs, Iterable):
        return min(psr.toas.min() for psr in psrs)
    else:
        return psrs.toas.min()


def fourierbasis(psr, components, T=None):
    if T is None:
        T = getspan(psr)
    if isinstance(components, (int, np.integer)):
        f  = np.arange(1, components + 1, dtype=np.float64) / T
    elif isinstance(components, (list, tuple, np.ndarray)):
        f = np.array(components, dtype=np.float64)
    else:
        raise TypeError(f"`components` must be an int (number of Fourier modes) or an "
                        f"array-like of explicit modes, got {type(components).__name__}.")
    components = len(f)
    df = np.diff(np.concatenate((np.array([0]), f)))

    fmat = np.zeros((psr.toas.shape[0], 2*components), dtype=np.float64)
    for i in range(components):
        fmat[:, 2*i  ] = np.sin(2.0 * np.pi * f[i] * psr.toas)
        fmat[:, 2*i+1] = np.cos(2.0 * np.pi * f[i] * psr.toas)

    return np.repeat(f, 2), np.repeat(df, 2), fmat


def _log_frequencies(psr, components, T, logmode, f_min, nlog):
    """Mode frequencies and bin widths for the log_fourierbasis* wrappers.

    ``components`` is the total number of modes, as for :func:`fourierbasis`, so these
    bases drop into the GP builders unchanged: ``nlog`` of them are log-spaced and the
    remaining ``components - nlog`` are linear. See :func:`linBinning`.
    """
    if not isinstance(components, (int, np.integer)):
        raise TypeError(f"log_fourierbasis: components must be an int (the total number "
                        f"of modes), got {type(components).__name__}.")
    if not 0 <= nlog <= components:
        raise ValueError(f"log_fourierbasis: nlog must be between 0 and components "
                         f"({components}), got {nlog}.")

    if T is None:
        T = getspan(psr)

    f, w = linBinning(T, logmode, f_min, components - nlog, nlog)

    return f, np.asarray(w) ** 2   # bin widths; see linBinning

def log_fourierbasis(psr, components=30, T=None, logmode=0, f_min=None, nlog=0):
    """Fourier basis with optional log-spaced modes below the lowest linear mode.

    Drop-in replacement for :func:`fourierbasis` that can place ``nlog`` of the
    ``components`` modes on a logarithmic grid between ``f_min`` and the linear
    grid, to resolve low-frequency power with few extra modes. The binning is
    :func:`linBinning`.

    Parameters
    ----------
    psr : :class:`pulsar.Pulsar`
        Discovery Pulsar object containing TOAs.
    components : int
        Total number of frequency modes, log-spaced plus linear, as for
        :func:`fourierbasis`. ``nlog`` of them are log-spaced and the remaining
        ``components - nlog`` are linear. Must be an int.
    T : float, optional
        Time span in seconds that sets the linear grid spacing ``1 / T``. Defaults to
        the span of ``psr``'s TOAs.
    logmode : int, optional
        Index of the lowest linear mode, which sits at ``(1 + logmode) / T``; the
        log-spaced modes fill in below ``(logmode + 0.5) / T``. Default 0 gives the
        standard ``k / T`` grid. Must be >= 0.
    f_min : float, optional
        Lowest frequency covered by the log-spaced modes, in Hz. Required if
        ``nlog > 0``, ignored otherwise.
    nlog : int, optional
        Number of log-spaced modes, between 0 and ``components``. Default 0 gives a
        purely linear basis.

    Returns
    -------
    f : np.ndarray
        Mode frequencies in Hz, log-spaced modes first, each repeated for the sine and
        cosine columns (length ``2 * components``).
    df : np.ndarray
        Bin widths in Hz, repeated like ``f``; see :func:`linBinning`.
    fmat : np.ndarray
        :math:`N_\\mathrm{TOA} \\times 2\\,\\mathrm{components}` design matrix of
        alternating sine and cosine columns.

    Raises
    ------
    TypeError
        If ``components`` is not an int.
    ValueError
        If ``nlog`` is outside ``[0, components]``, ``logmode < 0``, or ``nlog > 0``
        and ``f_min`` is None.

    Notes
    -----
    This differs from enterprise_extensions, where ``components`` counts only the
    linear modes and the ``nlog`` log-spaced modes are added on top. Here
    ``components`` is the total, so the basis can be passed as ``fourierbasis`` to
    the GP builders (e.g. :func:`makegp_fourier`) unchanged. To reproduce
    enterprise_extensions' ``model_general(logfreq=True, nmodes_log=m,
    common_components=n)``, use ``components=n + m``, ``nlog=m``, ``logmode=m``
    and ``f_min=1 / (10 * T)``.
    """
    f, df = _log_frequencies(psr, components, T, logmode, f_min, nlog)

    fmat = np.zeros((psr.toas.shape[0], 2*len(f)), dtype=np.float64)
    for i in range(len(f)):
        fmat[:, 2*i  ] = np.sin(2.0 * jnp.pi * f[i] * psr.toas)
        fmat[:, 2*i+1] = np.cos(2.0 * jnp.pi * f[i] * psr.toas)

    return np.repeat(f, 2), np.repeat(df, 2), fmat

def log_fourierbasis_dm(psr, components=30, T=None, logmode=0, f_min=None, nlog=0, fref=1400):
    """DM (radio-frequency index 2) version of :func:`log_fourierbasis`.

    The columns of :func:`log_fourierbasis` are scaled by ``(fref / psr.freqs)**2``.

    Parameters
    ----------
    psr : :class:`pulsar.Pulsar`
        Discovery Pulsar object containing TOAs and radio frequencies.
    components : int
        Total number of frequency modes, log-spaced plus linear, as for
        :func:`fourierbasis`. ``nlog`` of them are log-spaced and the remaining
        ``components - nlog`` are linear. Must be an int.
    T : float, optional
        Time span in seconds that sets the linear grid spacing ``1 / T``. Defaults to
        the span of ``psr``'s TOAs.
    logmode : int, optional
        Index of the lowest linear mode, which sits at ``(1 + logmode) / T``; the
        log-spaced modes fill in below ``(logmode + 0.5) / T``. Default 0 gives the
        standard ``k / T`` grid. Must be >= 0.
    f_min : float, optional
        Lowest frequency covered by the log-spaced modes, in Hz. Required if
        ``nlog > 0``, ignored otherwise.
    nlog : int, optional
        Number of log-spaced modes, between 0 and ``components``. Default 0 gives a
        purely linear basis.
    fref : float, optional
        Reference radio frequency in MHz. Default 1400.

    Returns
    -------
    f : np.ndarray
        Mode frequencies in Hz, log-spaced modes first, each repeated for the sine and
        cosine columns (length ``2 * components``).
    df : np.ndarray
        Bin widths in Hz, repeated like ``f``; see :func:`linBinning`.
    fmat : np.ndarray
        :math:`N_\\mathrm{TOA} \\times 2\\,\\mathrm{components}` design matrix of
        alternating sine and cosine columns, scaled by ``(fref / psr.freqs)**2``.

    Notes
    -----
    ``components`` is the total number of modes, unlike enterprise_extensions where
    the log-spaced modes are added on top; see :func:`log_fourierbasis`.
    """
    f, df = _log_frequencies(psr, components, T, logmode, f_min, nlog)

    fmat = np.zeros((psr.toas.shape[0], 2*len(f)), dtype=np.float64)
    for i in range(len(f)):
        fmat[:, 2*i  ] = np.sin(2.0 * jnp.pi * f[i] * psr.toas)
        fmat[:, 2*i+1] = np.cos(2.0 * jnp.pi * f[i] * psr.toas)

    Dm = (fref / psr.freqs)**2

    return np.repeat(f, 2), np.repeat(df, 2), fmat * Dm[:, None]

def log_fourierbasis_chrom(psr, components=30, T=None, logmode=0, f_min=None, nlog=0, fref=800):
    """Chromatic version of :func:`log_fourierbasis` with a free chromatic index.

    Returns the basis as a function of the chromatic index ``alpha``, which scales
    the columns of :func:`log_fourierbasis` by ``(fref / psr.freqs)**alpha``.

    Parameters
    ----------
    psr : :class:`pulsar.Pulsar`
        Discovery Pulsar object containing TOAs and radio frequencies.
    components : int
        Total number of frequency modes, log-spaced plus linear, as for
        :func:`fourierbasis`. ``nlog`` of them are log-spaced and the remaining
        ``components - nlog`` are linear. Must be an int.
    T : float, optional
        Time span in seconds that sets the linear grid spacing ``1 / T``. Defaults to
        the span of ``psr``'s TOAs.
    logmode : int, optional
        Index of the lowest linear mode, which sits at ``(1 + logmode) / T``; the
        log-spaced modes fill in below ``(logmode + 0.5) / T``. Default 0 gives the
        standard ``k / T`` grid. Must be >= 0.
    f_min : float, optional
        Lowest frequency covered by the log-spaced modes, in Hz. Required if
        ``nlog > 0``, ignored otherwise.
    nlog : int, optional
        Number of log-spaced modes, between 0 and ``components``. Default 0 gives a
        purely linear basis.
    fref : float, optional
        Reference radio frequency in MHz. Default 800.

    Returns
    -------
    f : np.ndarray
        Mode frequencies in Hz, log-spaced modes first, each repeated for the sine and
        cosine columns (length ``2 * components``).
    df : np.ndarray
        Bin widths in Hz, repeated like ``f``; see :func:`linBinning`.
    fmatfunc : callable
        ``fmatfunc(alpha)`` returns the :math:`N_\\mathrm{TOA} \\times
        2\\,\\mathrm{components}` design matrix scaled by ``(fref / psr.freqs)**alpha``.

    Notes
    -----
    ``components`` is the total number of modes, unlike enterprise_extensions where
    the log-spaced modes are added on top; see :func:`log_fourierbasis`.
    """
    f, df = _log_frequencies(psr, components, T, logmode, f_min, nlog)

    fmat = np.zeros((psr.toas.shape[0], 2*len(f)), dtype=np.float64)
    for i in range(len(f)):
        fmat[:, 2*i  ] = np.sin(2.0 * jnp.pi * f[i] * psr.toas)
        fmat[:, 2*i+1] = np.cos(2.0 * jnp.pi * f[i] * psr.toas)

    fmat, fnorm = utils.jnparray(fmat), utils.jnparray(fref / psr.freqs)
    def fmatfunc(alpha):
        return fmat * fnorm[:, None]**alpha

    return np.repeat(f, 2), np.repeat(df, 2), fmatfunc

def log_fourierbasis_chrom_fixed(psr, components=30, T=None, alpha=4.0, logmode=0, f_min=None, nlog=0, fref=800):
    """Chromatic version of :func:`log_fourierbasis` with a fixed chromatic index.

    The columns of :func:`log_fourierbasis` are scaled by ``(fref / psr.freqs)**alpha``.

    Parameters
    ----------
    psr : :class:`pulsar.Pulsar`
        Discovery Pulsar object containing TOAs and radio frequencies.
    components : int
        Total number of frequency modes, log-spaced plus linear, as for
        :func:`fourierbasis`. ``nlog`` of them are log-spaced and the remaining
        ``components - nlog`` are linear. Must be an int.
    T : float, optional
        Time span in seconds that sets the linear grid spacing ``1 / T``. Defaults to
        the span of ``psr``'s TOAs.
    alpha : float, optional
        Chromatic index. Default 4.
    logmode : int, optional
        Index of the lowest linear mode, which sits at ``(1 + logmode) / T``; the
        log-spaced modes fill in below ``(logmode + 0.5) / T``. Default 0 gives the
        standard ``k / T`` grid. Must be >= 0.
    f_min : float, optional
        Lowest frequency covered by the log-spaced modes, in Hz. Required if
        ``nlog > 0``, ignored otherwise.
    nlog : int, optional
        Number of log-spaced modes, between 0 and ``components``. Default 0 gives a
        purely linear basis.
    fref : float, optional
        Reference radio frequency in MHz. Default 800.

    Returns
    -------
    f : np.ndarray
        Mode frequencies in Hz, log-spaced modes first, each repeated for the sine and
        cosine columns (length ``2 * components``).
    df : np.ndarray
        Bin widths in Hz, repeated like ``f``; see :func:`linBinning`.
    fmat : np.ndarray
        :math:`N_\\mathrm{TOA} \\times 2\\,\\mathrm{components}` design matrix of
        alternating sine and cosine columns, scaled by ``(fref / psr.freqs)**alpha``.

    Notes
    -----
    ``components`` is the total number of modes, unlike enterprise_extensions where
    the log-spaced modes are added on top; see :func:`log_fourierbasis`.
    """
    f, df = _log_frequencies(psr, components, T, logmode, f_min, nlog)

    fmat = np.zeros((psr.toas.shape[0], 2*len(f)), dtype=np.float64)
    for i in range(len(f)):
        fmat[:, 2*i  ] = np.sin(2.0 * jnp.pi * f[i] * psr.toas)
        fmat[:, 2*i+1] = np.cos(2.0 * jnp.pi * f[i] * psr.toas)

    fmat, fnorm = utils.jnparray(fmat), utils.jnparray(fref / psr.freqs)
    fmat = fmat * fnorm[:, None]**alpha

    return np.repeat(f, 2), np.repeat(df, 2), fmat

def linBinning(T, logmode, f_min, nlin, nlog):
    """Frequency binning for low-rank Fourier bases with log-spaced low end.

    Copied from enterprise_extensions. Credit: van Haasteren & Vallisneri,
    MNRAS 446, 2 (2015).

    Parameters
    ----------
    T : float
        Duration of the experiment in seconds.
    logmode : int
        Index of the lowest linear mode, which sits at ``(1 + logmode) / T``.
        Log-spaced modes fill in below ``(logmode + 0.5) / T``. Must be >= 0.
    f_min : float
        Lowest frequency covered by the log-spaced modes, in Hz. Only used if
        ``nlog > 0``.
    nlin : int
        Number of linearly spaced frequencies.
    nlog : int
        Number of log-spaced frequencies.

    Returns
    -------
    f : jnp.ndarray
        Mode frequencies in Hz, log-spaced modes first, at bin centres.
    w : jnp.ndarray
        Square roots of the bin widths.

    Raises
    ------
    ValueError
        If ``logmode < 0``, or if ``nlog > 0`` and ``f_min`` is None.

    Notes
    -----
    Modes sit at bin centres and the weights are sqrt(bin width), so ``w**2`` is
    the volume element to apply to :math:`S(f)`. ``np.diff(f)`` is not that: it
    measures back to the previous centre, and its lowest bin runs from DC rather
    than ``f_min``, overstating band power by ~73% at :math:`\\gamma = 13/3`.
    """
    if logmode < 0:
        raise ValueError(
            f"linBinning: logmode must be >= 0, got {logmode}. logmode is the index of "
            f"the lowest linear mode, so the linear grid starts at (1 + logmode) / T and "
            f"any log-spaced modes fill in below (logmode + 0.5) / T. A negative value "
            f"puts the first linear mode at zero frequency, and leaves no positive range "
            f"for the log modes. Use logmode=0 for the standard k/T grid."
        )

    # First the linear spacing and weights
    df_lin = 1.0 / T
    f_min_lin = (1.0 + logmode) / T
    f_lin = jnp.linspace(f_min_lin, f_min_lin + (nlin - 1) * df_lin, nlin)
    w_lin = jnp.sqrt(df_lin * jnp.ones(nlin))

    if nlog > 0:
        if f_min is None:
            raise ValueError(
                f"linBinning: nlog={nlog} log-spaced modes need f_min, the lowest frequency "
                f"they cover, in Hz; got None.")
        # Now the log-spacing, and weights
        f_min_log = jnp.log(f_min)
        f_max_log = jnp.log((logmode + 0.5) / T)
        df_log = (f_max_log - f_min_log) / (nlog)
        f_log = jnp.exp(
            jnp.linspace(f_min_log + 0.5 * df_log, f_max_log - 0.5 * df_log, nlog)
        )
        w_log = jnp.sqrt(df_log * f_log)
        return jnp.append(f_log, f_lin), jnp.append(w_log, w_lin)
    else:
        return f_lin, w_lin

# Time domain kernels (covariances)

def ridge_kernel(
        log10_sigma_ridge: float = -7.,
) -> typing.Callable:
    """Ridge (diagonal) covariance kernel factory.

    Parameters
    ----------
    log10_sigma_ridge : float
        Log10 of the amplitude; diagonal entries are
        :math:`\\sigma^2 = 10^{2\\,\\texttt{log10\_sigma\_ridge}}`.

    Returns
    -------
    Callable
        A function ``kernel(tau) -> jnp.ndarray`` returning the
        :math:`N \\times N` diagonal covariance matrix for an *N*-element
        lag vector *tau*.
    """
    def kernel(tau, log10_sigma_ridge=log10_sigma_ridge):
        scale = 10**(2 * log10_sigma_ridge)
        return scale * jnp.eye(len(tau), dtype=tau.dtype)

    return kernel

def square_exponential_kernel(
        log10_sigma_sq_exp: float = -7.,
        log10_ell: float = 1.,
) -> typing.Callable:
    """Squared-exponential (RBF) covariance kernel factory.

    Parameters
    ----------
    log10_sigma_sq_exp : float
        Log10 of the amplitude.
    log10_ell : float
        Log10 of the length scale in **days**.

    Returns
    -------
    Callable
        A function ``kernel(tau) -> jnp.ndarray`` returning the
        :math:`N \\times N` covariance matrix for an *N*-element lag vector
        *tau* in seconds.

    Notes
    -----
    .. math::

        K(\\tau) = \\sigma^2 \\exp\\!\\left(-\\frac{\\tau^2}{2\\ell^2}\\right)
            + d\\,\\delta_{ij}

    where :math:`d = (\\sigma / 50000)^2` is a small diagonal regulariser.
    """
    def kernel(tau, log10_sigma_sq_exp=log10_sigma_sq_exp, log10_ell=log10_ell):
        sigma2 = 10**(2 * log10_sigma_sq_exp)
        ell = 10**log10_ell * 86400  # days -> seconds
        sigma = 10**log10_sigma_sq_exp
        d = jnp.eye(len(tau), dtype=tau.dtype) * (sigma / 50000.)**2
        return sigma2 * jnp.exp(-0.5 * (tau / ell)**2) + d

    return kernel

def quasi_periodic_kernel(
        log10_sigma_quasi_periodic: float = -7.,
        log10_ell: float = 1.,
        log10_gamma_p: float = 0.,
        log10_p: float = 0.,
) -> typing.Callable:
    """Quasi-periodic (SE × periodic) covariance kernel factory.

    Matches the ``periodic_kernel`` convention in enterprise_extensions.

    Parameters
    ----------
    log10_sigma_quasi_periodic : float
        Log10 of the amplitude.
    log10_ell : float
        Log10 of the squared-exponential length scale in **days**.
    log10_gamma_p : float
        Log10 of the periodic damping amplitude (direct scale: larger →
        stronger periodic decay, matching enterprise convention).
    log10_p : float
        Log10 of the period in **years**.

    Returns
    -------
    Callable
        A function ``kernel(tau) -> jnp.ndarray`` returning the
        :math:`N \\times N` covariance matrix for an *N*-element lag vector
        *tau* in seconds.

    Notes
    -----
    .. math::

        K(\\tau) = \\sigma^2 \\exp\\!\\left(
            -\\frac{\\tau^2}{2\\ell^2}
            - \\gamma_p \\sin^2\\!\\left(\\frac{\\pi\\tau}{p}\\right)
        \\right) + d\\,\\delta_{ij}

    where :math:`d = (\\sigma / 50000)^2` is a small diagonal regulariser.
    """
    def kernel(tau, log10_sigma_quasi_periodic=log10_sigma_quasi_periodic, log10_ell=log10_ell,
               log10_gamma_p=log10_gamma_p, log10_p=log10_p):
        sigma2 = 10**(2 * log10_sigma_quasi_periodic)
        ell = 10**log10_ell * 86400  # days -> seconds
        gamma_p = 10**log10_gamma_p
        p = 10**log10_p * 365.25 * 86400  # years -> seconds
        sigma = 10**log10_sigma_quasi_periodic
        d = jnp.eye(len(tau), dtype=tau.dtype) * (sigma / 50000.)**2
        return sigma2 * jnp.exp(-0.5 * (tau / ell)**2 - gamma_p * jnp.sin(jnp.pi * tau / p)**2) + d

    return kernel


def matern_kernel(
        log10_sigma_matern: float = -7.,
        log10_ell: float = 1.,
        nu: float = 1.5,
) -> typing.Callable:
    """Matérn covariance kernel factory.

    Parameters
    ----------
    log10_sigma_matern : float
        Log10 of the amplitude.
    log10_ell : float
        Log10 of the length scale in **days**.
    nu : float
        Smoothness parameter; must be one of ``{0.5, 1.5, 2.5}``.

    Returns
    -------
    Callable
        A function ``kernel(tau) -> jnp.ndarray`` returning the
        :math:`N \\times N` covariance matrix for an *N*-element lag vector
        *tau* in seconds.

    Raises
    ------
    ValueError
        If *nu* is not in ``{0.5, 1.5, 2.5}``.

    Notes
    -----
    Supports the Matérn-½ (``nu=0.5``), Matérn-3/2 (``nu=1.5``), and
    Matérn-5/2 (``nu=2.5``) closed-form kernels.  A small diagonal
    regulariser :math:`d = (\\sigma / 50000)^2` is added for numerical
    stability.
    """

    if nu not in (0.5, 1.5, 2.5):
        raise ValueError("matern_kernel currently supports nu in {0.5, 1.5, 2.5}.")

    def kernel(tau, log10_sigma_matern=log10_sigma_matern, log10_ell=log10_ell,):
        sigma2 = 10**(2 * log10_sigma_matern)
        ell = 10**log10_ell * 86400  # days -> seconds
        r = jnp.abs(tau) / ell

        if nu == 0.5:
            k = jnp.exp(-r)
        elif nu == 1.5:
            c = jnp.sqrt(3.0)
            k = (1.0 + c * r) * jnp.exp(-c * r)
        else:  # nu == 2.5
            c = jnp.sqrt(5.0)
            k = (1.0 + c * r + (5.0 / 3.0) * r**2) * jnp.exp(-c * r)

        sigma = 10**log10_sigma_matern
        d = jnp.eye(len(tau), dtype=tau.dtype) * (sigma / 50000.)**2
        return sigma2 * k + d

    return kernel

# time domain interpolation bases

def linear_blocked_interpolation_basis(
        toas,
        bin_edges,
):
    bin_edges = bin_edges * 86400 # MJD to seconds
    # uses a custom set of bin_edges
    M = np.zeros((len(toas), len(bin_edges)))
    # make linear interpolation basis
    for ii in range(len(bin_edges) - 1):
        idx = np.logical_and(toas >= bin_edges[ii], toas <= bin_edges[ii + 1])
        M[idx, ii] = (toas[idx] - bin_edges[ii + 1]) / (bin_edges[ii] - bin_edges[ii + 1])
        M[idx, ii + 1] = (toas[idx] - bin_edges[ii]) / (bin_edges[ii + 1] - bin_edges[ii])

    # only return non-zero columns for rank reduction
    idx = M.sum(axis=0) != 0

    return M[:, idx], bin_edges[idx]


def custom_blocked_interpolation_basis(
        toas,
        nodes,
        kind="linear",
):
    nodes = nodes * 86400  # MJD to seconds
    basis = np.identity(len(nodes))
    interp = si.interpolate.interp1d(
        nodes,
        basis,
        kind=kind,
        axis=0,
        bounds_error=False,
        fill_value=0.0,
        assume_sorted=True,
    )
    M = interp(toas)
    # only return non-zero columns for rank reduction
    idx = M.sum(axis=0) != 0
    if not np.any(idx):
        raise RuntimeError(
            "Interpolation basis has no support in the TOA range. Perhaps check units."
        )

    return M[:, idx], nodes[idx]

def makegp_improper_varF(psr, fmat, constant=1.0e40, name='improperGP_varF',
                         param_names=[], noisedict={}, project=None):
    """Improper GP with a parameter-dependent design matrix.

    Like :func:`makegp_improper`, but the design matrix comes from a callable basis
    whose columns depend on fit parameters -- for example :func:`chrom_poly_basis`,
    whose columns depend on the chromatic index. The varying parameter is named
    ``{psr.name}_{name}_{param}``, so it is shared with any other signal carrying the
    same name, such as a chromatic Fourier GP.

    The timing-model column span is removed and the basis is orthonormalised at every
    evaluation. Neither is optional: the timing model carries an improper prior over its
    own directions, and an improper prior over a basis whose scale varies with the
    parameters scores them on that scale rather than on the data.

    Parameters
    ----------
    psr : Pulsar
        Discovery Pulsar object.
    fmat : callable
        Basis factory, ``fmat(*param_values) -> (N_toa, N_col)`` array. May carry an
        ``ncol`` attribute giving its column count; if absent, the width is found by
        evaluating it once.
    constant : float, optional
        Prior variance on each coefficient, in s^2. The basis columns are
        orthonormal, so this is the variance per unit-norm column. The default,
        1e40, is effectively flat and matches enterprise. See Notes before
        comparing models.
    name : str, optional
        Base name for the GP parameters.
    param_names : list of str, optional
        Names of the parameters passed positionally to ``fmat``.
    noisedict : dict, optional
        Fixed parameter values, keyed by full parameter name. If every parameter in
        ``param_names`` is present, the basis is evaluated once and a
        :class:`~discovery.matrix.ConstantGP` is returned.
    project : array, GP, or list of these, optional
        Further bases to remove alongside the timing model. Each is an array or a GP
        with a non-callable ``F``. Unrelated to ``makegp_improper(project=True)``.

    Returns
    -------
    ConstantGP or VariableGP
        A ``ConstantGP`` if every parameter is fixed by ``noisedict``, otherwise a
        ``VariableGP`` whose design matrix varies with the free parameters.

    Raises
    ------
    ValueError
        If a basis passed to ``project`` has a callable ``F``.

    Notes
    -----
    ``constant`` is harmless for parameter estimation, including the chromatic
    index: the posterior on the coefficients is set by the data, and the
    orthonormalisation keeps the Fisher determinant away from zero. It is not
    harmless for model selection. The log evidence includes an Occam term of
    roughly :math:`-\\tfrac{1}{2}\\ln(\\texttt{constant})` per column, so with the
    default 1e40 the model is penalised by tens of nats per column for prior volume
    the data never constrain. That biases Bayes factors against including this GP,
    for example when testing for a chromatic GP. For evidence comparisons, set
    ``constant`` to a physically motivated variance.
    """
    # factorised once: the timing model does not depend on the fit parameters
    Q_null, _ = np.linalg.qr(normalise_tm_basis(psr))

    if project is not None:
        parts = project if isinstance(project, (list, tuple)) else [project]
        mats = []
        for p in parts:
            F_p = getattr(p, 'F', p)
            if callable(F_p):
                raise ValueError(
                    f'makegp_improper_varF: {psr.name}: a basis passed to project has a '
                    f'callable F, so it has no fixed column span to remove. Only bases '
                    f'with a constant design matrix can be projected out.')
            mats.append(np.asarray(F_p, dtype=np.float64))
        P = np.hstack(mats)
        # Twice, because Q_null is only orthonormal to ~eps*cond(timing model) and the
        # SVD below amplifies what one pass leaves behind.
        P = P - Q_null @ (Q_null.T @ P)
        P = P - Q_null @ (Q_null.T @ P)
        Up, Sp, _ = np.linalg.svd(P, full_matrices=False)
        Q_null = np.hstack([Q_null, Up[:, Sp > 1e-10 * Sp[0]]])

    Q_j = utils.jnparray(Q_null)

    def shape_np(F):
        return np.linalg.qr(F - Q_null @ (Q_null.T @ F))[0]

    def shape_jnp(F):
        return jnp.linalg.qr(F - Q_j @ (Q_j.T @ F))[0]

    ncol = getattr(fmat, 'ncol', None)
    if ncol is None:
        ncol = np.asarray(fmat(*[1.0 for _ in param_names])).shape[1]

    # noisedict keys are the full parameter names, as everywhere else in this module,
    # so that a dict taken straight from a single-pulsar chain fixes the basis
    argmap = [f'{psr.name}_{name}_{param}' for param in param_names]

    if all(arg in noisedict for arg in argmap):
        F_const = shape_np(np.asarray(fmat(*[noisedict[arg] for arg in argmap]),
                                      dtype=np.float64))
        gp = utils.ConstantGP(kernels.NoiseMatrix1D_novar(constant * np.ones(ncol)),
                               F_const)
    else:
        phi = utils.jnparray(constant * np.ones(ncol))

        def getphi(params):
            return phi
        getphi.params = []

        def get_fmat(params):
            return shape_jnp(fmat(*[params[arg] for arg in argmap]))
        get_fmat.params = argmap

        gp = utils.VariableGP(kernels.NoiseMatrix1D_var(getphi), get_fmat)
        gp.index = {f'{psr.name}_{name}_coefficients({ncol})': slice(0, ncol)}

    gp.name, gp.pos, gp.gpname, gp.gpcommon = psr.name, psr.pos, name, []

    return gp

def normalise_tm_basis(psr, scale=1.0):
    """Timing-model design matrix with unit-norm columns.

    Parameters
    ----------
    psr : Pulsar
        Discovery Pulsar object.
    scale : float, optional
        Factor applied to ``psr.Mmat`` before normalising. Default is 1.0.

    Returns
    -------
    ndarray
        ``(N_toa, N_col)`` matrix whose columns have unit norm. ``N_col`` is the
        number of non-zero columns of ``psr.Mmat``.

    Notes
    -----
    All-zero columns, which arise when a fitted par-file parameter has no TOAs
    behind it, are dropped and reported. Dividing by their zero norm would give
    NaNs, and they span nothing, so removing them leaves the column space
    unchanged.
    """
    Mmat = np.asarray(scale * psr.Mmat, dtype=np.float64)
    norms = np.sqrt(np.sum(Mmat**2, axis=0))
    keep = norms > 0

    ndrop = int((~keep).sum())
    if ndrop:
        idx = np.where(~keep)[0]
        names = (list(np.asarray(psr.fitpars)[idx]) if hasattr(psr, 'fitpars')
                 else list(idx))
        print(f'Warning: {psr.name} has {ndrop} all-zero timing-model column(s), '
              f'dropped: {names}')

    return Mmat[:, keep] / norms[keep]

def chrom_poly_basis(psr, fref=None):
    """Callable chromatic polynomial basis ``U * (fref/freq)**alpha``.

    For use with :func:`makegp_improper_varF`.

    Parameters
    ----------
    psr : Pulsar
        Discovery Pulsar object.
    fref : float, optional
        Reference frequency in MHz. Defaults to the geometric mean of the TOA
        frequencies.

    Returns
    -------
    callable
        ``fmat(alpha) -> (N_toa, 3)`` array, with attributes ``ncol`` (3), ``fref``
        and ``svd``, a dict of the temporal SVD factors ``S`` and ``Vt``.

    Notes
    -----
    ``U`` is the SVD-orthonormalised [1, t, t**2] temporal design matrix. The SVD is a
    fixed right-multiplication of the raw polynomial, so it leaves the column span, and
    hence the marginal likelihood under an orthonormalising GP, unchanged.
    """
    t0_sec  = float(np.mean(psr.toas))
    toas_yr = (psr.toas - t0_sec) / const.yr

    if fref is None:
        # Geometric mean of observing frequencies
        fref = float(np.exp(np.mean(np.log(np.asarray(psr.freqs)))))

    M_poly = np.vstack([np.ones_like(toas_yr), toas_yr, toas_yr**2]).T
    U, S, Vt = np.linalg.svd(M_poly, full_matrices=False)

    U_j     = utils.jnparray(U)
    fnorm_j = utils.jnparray(fref / np.asarray(psr.freqs))

    def fmat(alpha):
        return U_j * fnorm_j[:, None] ** alpha
    fmat.ncol = 3
    fmat.fref = fref
    fmat.svd = {'S': S, 'Vt': Vt}

    return fmat

def makegp_chrom_poly_svd(psr, fref=None, constant=1e40, name='chrom_gp', project=None,
                          noisedict={}):
    """SVD-orthogonalised chromatic polynomial GP, marginalised analytically.

    A :func:`chrom_poly_basis` carried by :func:`makegp_improper_varF`, so the timing
    model is projected out and the basis orthonormalised at every alpha.
    Shares ``alpha`` with a companion chromatic Fourier (or FFTint) GP via the
    parameter name ``{psr.name}_{name}_alpha``.

    Parameters
    ----------
    psr : Pulsar
        Discovery Pulsar object.
    fref : float, optional
        Reference frequency in MHz. Defaults to the geometric mean of the TOA
        frequencies.
    constant : float, optional
        Prior variance on each coefficient, in s^2. Default is 1e40. See the Notes of
        :func:`makegp_improper_varF` before comparing models.
    name : str, optional
        Base name for the GP parameters. Default is 'chrom_gp'.
    project : array, GP, or list of these, optional
        Further bases to remove alongside the timing model. Each is an array or a GP
        with a non-callable ``F``. Unrelated to ``makegp_improper(project=True)``.
    noisedict : dict, optional
        Fixed parameter values. If ``{psr.name}_{name}_alpha`` is present, the basis
        is evaluated once and a :class:`~discovery.matrix.ConstantGP` is returned.

    Returns
    -------
    ConstantGP or VariableGP
        The GP from :func:`makegp_improper_varF`, with an extra ``svd`` attribute
        holding the temporal SVD factors from :func:`chrom_poly_basis`.
    """
    fmat = chrom_poly_basis(psr, fref=fref)

    gp = makegp_improper_varF(psr, fmat, constant=constant, name=name,
                              param_names=['alpha'], noisedict=noisedict,
                              project=project)
    gp.svd = fmat.svd

    return gp

def makegp_timedomain_dm(psr, covariance, dt=1.0, Umat=None, nodes=None, common=[], name='dm_gp', fref=1400, noisedict={}):
    """
    Construct a time-domain Gaussian process for dispersion measure variations.

    This function builds a GP model for DM variations by combining
    a covariance function in the time domain with a model for the DM variations.
    The TOAs are quantized into time bins, and the GP is constructed using the time separations
    between bins weighted by the DM signature.

    Parameters
    ----------
    psr : :class:`pulsar.Pulsar`
        Discovery Pulsar object containing TOAs and radio frequencies.
    covariance : callable
        Function that returns the time domain autocorrelation for a given
        separation (tau). Must have signature `covariance(tau, *params)` where
        tau is the time separation array.
    dt : float, optional
        Time bin width in seconds for quantizing TOAs. Default is 1.0.
    Umat : ndarray, optional
        Design matrix mapping the low-rank GP to the TOA residuals. If None,
        it will be constructed by quantizing the TOAs and weighting by the DM signature.
        Default is None.
    nodes : ndarray, optional
        Time in seconds of each column of ``Umat``. The GP covariance is evaluated
        at the separations between nodes. Required if ``Umat`` is given. If
        ``Umat`` is None, each node is the mean TOA of its bin, weighted by the
        DM signature. Default is None.
    common : list, optional
        List of parameter names that should be treated as common (shared) across
        pulsars rather than pulsar-specific. Default is [].
    name : str, optional
        Base name for the GP parameters. Used as prefix for parameter naming.
        Default is 'dm_gp'.
    fref : float, optional
        Reference frequency in MHz for scaling the DM signature. Default is 1400 MHz.
    noisedict : dict, optional
        If it supplies values for all of the GP's hyperparameters (fixed-point
        analysis), the covariance is evaluated once and a :class:`utils.ConstantGP`
        is returned so its contribution to the covariance is cached rather than
        sampled; otherwise a :class:`utils.VariableGP` is returned. Default is {}.

    Returns
    -------
    :class:`utils.VariableGP` or :class:`utils.ConstantGP`
        A GP object containing the noise covariance matrix (as a NoiseMatrix2D_var,
        or NoiseMatrix2D_novar when the hyperparameters are fixed via noisedict) and
        the design matrix (Umat) that maps the GP to the TOA residuals via DM delays.
        See :class:`utils.VariableGP` / :class:`utils.ConstantGP`.

    Notes
    -----
    The design matrix Umat maps the low-rank GP (evaluated at quantized TOAs)
    to the full TOA residuals, scaled by the frequency-dependent DM signature.
    """
    argspec = inspect.getfullargspec(covariance)
    argmap = [(arg if arg in common else f'{name}_{arg}' if f'{name}_{arg}' in common else f'{psr.name}_{name}_{arg}')
              for arg in argspec.args if arg not in ['tau']]

    # get radio frequency scaling
    dt_DM = (fref / psr.freqs)**(2.0)

    if Umat is None:
        bins = quantize(psr.toas, dt)
        Umat = np.vstack([bins == i for i in range(bins.max() + 1)]).T.astype('d')
        Umat = Umat * dt_DM[:, None]
        nodes = psr.toas @ Umat / Umat.sum(axis=0)
    else:
        Umat = Umat * dt_DM[:, None]
        assert nodes is not None, "If Umat is provided, nodes must also be provided."

    get_tmat = covariance
    tau = jnp.abs(nodes[:, jnp.newaxis] - nodes[jnp.newaxis, :])

    def getphi(params):
        return get_tmat(tau, *[params[arg] for arg in argmap])
    getphi.params = argmap

    # fixed noise parameter analysis: if all hyperparameters are supplied in noisedict,
    # evaluate the covariance once and return a cached ConstantGP.
    if noisedict and all(par in noisedict for par in argmap):
        gp = utils.ConstantGP(kernels.NoiseMatrix2D_novar(getphi(noisedict)), Umat)
    else:
        gp = utils.VariableGP(kernels.NoiseMatrix2D_var(getphi), Umat)
    gp.index = {f'{psr.name}_{name}_coefficients({Umat.shape[1]})': slice(0, Umat.shape[1])}
    return gp

def fourierbasis_dm(psr, components, T=None, fref=1400.0):
    """Fourier design matrix for a DM (dispersion measure) Gaussian process.

    Identical to :func:`fourierbasis`, but each row is scaled by the cold-plasma
    dispersion factor ``(fref / psr.freqs) ** 2``, i.e. a fixed chromatic index
    alpha = 2. Use :func:`fourierbasis_chrom` when the chromatic index is a free
    parameter, in which case the process is general chromatic noise rather than DM.
    """
    f, df, fmat = fourierbasis(psr, components, T=T)

    Dm = (fref / psr.freqs)**2

    return f, df, fmat * Dm[:, None]

def fourierbasis_chrom(psr, components, T=None, fref=1400.0):
    """Fourier design matrix for a chromatic Gaussian process with variable index.

    Returns a callable design-matrix factory ``fmatfunc(alpha)`` that scales the
    achromatic :func:`fourierbasis` columns by ``(fref / psr.freqs) ** alpha``,
    where the chromatic index ``alpha`` is a free parameter. Because alpha is not
    fixed to 2 the resulting process is general chromatic noise, not DM; use
    :func:`fourierbasis_dm` for the alpha = 2 (DM) case.
    """
    f, df, fmat = fourierbasis(psr, components, T=T)

    fmat, fnorm = utils.jnparray(fmat), utils.jnparray(fref / psr.freqs)
    def fmatfunc(alpha):
        return fmat * fnorm[:, None]**alpha

    return f, df, fmatfunc

def make_fourierbasis_dm(alpha=2.0, tndm=False):
    """Build a DM Fourier-basis function with a fixed chromatic index ``alpha``.

    Returns a ``basis(psr, components, T, fref)`` callable whose columns are the
    achromatic :func:`fourierbasis` scaled by ``(fref / psr.freqs) ** alpha``. With
    ``tndm=True`` the tempo2/TempoNest DM normalisation is also applied. A genuine
    DM basis should keep ``alpha = 2``; for a variable chromatic index use
    :func:`fourierbasis_chrom`.
    """
    def basis(psr, components, T=None, fref=1400.0):
        f, df, fmat = fourierbasis(psr, components, T=T)

        if tndm:
            Dm = (fref / psr.freqs) ** alpha * np.sqrt(12.0) * np.pi / 1400.0 / 1400.0 / 2.41e-4
        else:
            Dm = (fref / psr.freqs) ** alpha

        return f, df, fmat * Dm[:, None]

    return basis

def make_fourierbasis_chrom(alpha=4.0, tndm=False):
    """Build a chromatic Fourier-basis function with a fixed chromatic index ``alpha``.

    Thin wrapper around :func:`make_fourierbasis_dm` with a default ``alpha = 4`` (a
    common scattering-like index). The returned basis scales the achromatic
    :func:`fourierbasis` columns by ``(fref / psr.freqs) ** alpha``. Use this for a
    fixed-index chromatic process; for DM use :func:`make_fourierbasis_dm` (alpha = 2).
    """
    return make_fourierbasis_dm(alpha=alpha, tndm=tndm)

def dmfourierbasis(psr, components, T=None, fref=1400.0):
    warnings.warn("dmfourierbasis is deprecated; use fourierbasis_dm instead.",
                  DeprecationWarning, stacklevel=2)
    return fourierbasis_dm(psr, components, T=T, fref=fref)

def dmfourierbasis_alpha(psr, components, T=None, fref=1400.0):
    warnings.warn("dmfourierbasis_alpha is deprecated; use fourierbasis_chrom instead.",
                  DeprecationWarning, stacklevel=2)
    return fourierbasis_chrom(psr, components, T=T, fref=fref)

def make_dmfourierbasis(alpha=2.0, tndm=False):
    warnings.warn("make_dmfourierbasis is deprecated; use make_fourierbasis_dm instead.",
                  DeprecationWarning, stacklevel=2)
    return make_fourierbasis_dm(alpha=alpha, tndm=tndm)

def makegp_fourier(psr, prior, components, T=None, mean=None, fourierbasis=fourierbasis, common=[], exclude=['f', 'df'], name='fourierGP', noisedict={}):
    argspec = inspect.getfullargspec(prior)
    # ncomp handles whether components is int, dictionary (keyed off parameters), or array of Fourier modes
    ncomp = lambda arg: components[arg] if isinstance(components, dict) else \
                        components if isinstance(components, (int, np.integer)) else len(components)
    argmap = [(arg if arg in common else f'{name}_{arg}' if f'{name}_{arg}' in common else f'{psr.name}_{name}_{arg}') +
              (f'({ncomp(arg)})' if argspec.annotations.get(arg) == typing.Sequence else '')
              for arg in argspec.args if arg not in exclude]

    # we'll create frequency bases using the longest vector parameter (e.g., for makefreespectrum_crn)
    if isinstance(components, dict):
        components = max(components.values())

    f, df, fmat = fourierbasis(psr, components, T=T)

    # f, df = utils.jnparray(f), utils.jnparray(df)
    def priorfunc(params):
        return prior(f, df, *[params[arg] for arg in argmap])
    priorfunc.params = argmap
    priorfunc.type = getattr(prior, 'type', None)

    if callable(fmat):
        argspec = inspect.getfullargspec(fmat)
        fargmap = [(arg if arg in common else f'{name}_{arg}' if f'{name}_{arg}' in common else f'{psr.name}_{name}_{arg}') +
                   (f'({len(f) // 2})' if argspec.annotations.get(arg) == typing.Sequence else '')
                   for arg in argspec.args if arg not in ['f', 'df']]

        def fmatfunc(params):
            return fmat(*[params[arg] for arg in fargmap])
        fmatfunc.params = fargmap

    # fixed noise hyperparameter analysis: if all hyperparameters (prior params, plus any variable
    # design-matrix params such as a chromatic index) are supplied in noisedict,
    # evaluate the prior and design matrix once and return a cached ConstantGP.
    fixed_params = priorfunc.params + (fmatfunc.params if callable(fmat) else [])
    if noisedict and mean is None and all(par in noisedict for par in fixed_params):
        phi = priorfunc(noisedict)
        fmat_const = fmatfunc(noisedict) if callable(fmat) else fmat
        noise_matrix = kernels.NoiseMatrix2D_novar if np.ndim(phi) == 2 else kernels.NoiseMatrix1D_novar
        gp = utils.ConstantGP(noise_matrix(phi), fmat_const)
    else:
        gp = utils.VariableGP(kernels.NoiseMatrix12D_var(priorfunc), fmatfunc if callable(fmat) else fmat)
    gp.index = {f'{psr.name}_{name}_coefficients({len(f)})': slice(0,len(f))} # better for cosine
    gp.name, gp.pos = psr.name, psr.pos
    gp.gpname, gp.gpcommon = name, common

    if mean is not None:
        margspec = inspect.getfullargspec(mean)
        margs = margspec.args + [arg for arg in margspec.kwonlyargs if arg not in margspec.kwonlydefaults]
        margmap = {arg: (arg if arg in common else f'{name}_{arg}' if f'{name}_{arg}' in common else f'{psr.name}_{name}_{arg}')
#                        won't work here since components already applies to frequencies
#                        + (f'({components})' if (margspec.annotations.get(arg) == typing.Sequence and components is not None) else '')
                   for arg in margs if not hasattr(psr, arg) and arg not in exclude}

        psrpars = {arg: getattr(psr, arg) for arg in margspec.args if hasattr(psr, arg)}

        def meanfunc(params):
            return mean(f, df, *psrpars.values(), **{arg: params[argname] for arg, argname in margmap.items()})
        meanfunc.params = sorted(margmap.values())

        gp.mean = meanfunc

    return gp


# for use in ArrayLikelihood. Same process for all pulsars.
def makecommongp_fourier(psrs, prior, components, T, fourierbasis=fourierbasis, means=None, common=[], exclude=['f', 'df'], vector=False,
                         name='fourierCommonGP', meansname='meanFourierCommonGP'):
    argspec = inspect.getfullargspec(prior)

    # ncomp handles whether components is int, dictionary (keyed off parameters), or array of Fourier modes
    ncomp = lambda arg: components[arg] if isinstance(components, dict) else \
                        components if isinstance(components, (int, np.integer)) else len(components)

    if vector:
        argmap = [arg if arg in common else f'{name}_{arg}' if f'{name}_{arg}' in common else
                  f'{name}_{arg}({len(psrs)})' for arg in argspec.args if arg not in exclude]
    else:
        argmaps = [[(arg if arg in common else f'{name}_{arg}' if f'{name}_{arg}' in common else f'{psr.name}_{name}_{arg}') +
                    (f'({ncomp(arg)})' if argspec.annotations.get(arg) == typing.Sequence else '') for psr in psrs]
                   for arg in argspec.args if arg not in exclude]

    # we'll create frequency bases using the longest vector parameter (e.g., for makefreespectrum_crn)
    if isinstance(components, dict):
        components = max(components.values())

    fs, dfs, fmats = zip(*[fourierbasis(psr, components, T=T) for psr in psrs])
    f, df = fs[0], dfs[0]

    if vector:
        vprior = jax.vmap(prior, in_axes=[None, None] +
                                         [0 if f'({len(psrs)})' in arg else None for arg in argmap])

        def priorfunc(params):
            return vprior(f, df, *[params[arg] for arg in argmap])

        priorfunc.params = sorted(argmap)
        priorfunc.type = getattr(prior, 'type', None)
    else:
        vprior = jax.vmap(prior, in_axes=[None, None] +
                                         [0 if isinstance(argmap, list) else None for argmap in argmaps])

        def priorfunc(params):
            vpars = [utils.jnparray([params[arg] for arg in argmap]) if isinstance(argmap, list) else params[argmap]
                    for argmap in argmaps]
            return vprior(f, df, *vpars)

        priorfunc.params = sorted(set(sum([argmap if isinstance(argmap, list) else [argmap] for argmap in argmaps], [])))
        priorfunc.type = getattr(prior, 'type', None)

    gp = utils.VariableGP(kernels.VectorNoiseMatrix12D_var(priorfunc), fmats)
    gp.index = {f'{psr.name}_{name}_coefficients({len(f)})': slice(len(f)*i,len(f)*(i+1))
                for i, psr in enumerate(psrs)}
    gp.gpname, gp.gpcommon = name, common

    if means is not None:
        margspec = inspect.getfullargspec(means)
        margs = margspec.args + [arg for arg in margspec.kwonlyargs if arg not in margspec.kwonlydefaults]

        # parameters carried by the pulsar objects (e.g., pos), should be at the beginning of function
        psrpars = [{arg: getattr(psr, arg) for arg in margspec.args if hasattr(psrs[0], arg) and arg not in exclude}
                   for psr in psrs]

        # other means parameters, either common or pulsar-specific
        margmaps = [{arg: f'{meansname}_{arg}' if (f'{meansname}_{arg}' in common or arg in common) else f'{psr.name}_{meansname}_{arg}'
                     for arg in margs if not hasattr(psr, arg) and arg not in exclude} for psr in psrs]

        def meanfunc(params):
            return utils.jnparray([means(f, df, *psrpar.values(), **{arg: params[argname] for arg, argname in margmap.items()})
                                    for psrpar, margmap in zip(psrpars, margmaps)])
        meanfunc.params = sorted(set.union(*[set(margmap.values()) for margmap in margmaps]))

        gp.means = meanfunc

    return gp


# these support leave-one-out PPC

def makegp_fourier_delay(psr, components, T=None, name='fourierGP'):
    _, _, fmat = fourierbasis(psr, components, T=T)
    argname = f'{psr.name}_{name}_mean({fmat.shape[1]})'

    Fmat = utils.jnparray(fmat)

    def delayfunc(params):
        return utils.jnp.dot(Fmat, params[argname])
    delayfunc.params = [argname]

    return delayfunc

def makegp_fourier_variance(psr, components, T=None, name='fourierGP', noisedict={}):
    _, _, fmat = fourierbasis(psr, components, T=T)
    argname = f'{psr.name}_{name}_variance({fmat.shape[1]},{fmat.shape[1]})'

    if argname in noisedict:
        return utils.ConstantGP(kernels.NoiseMatrix2D_novar(noisedict[argname]), fmat)
    else:
        def priorfunc(params):
            return params[argname]
        priorfunc.params = [argname]

        return utils.VariableGP(kernels.NoiseMatrix2D_var(priorfunc), fmat)

# Global Fourier GP

# makes a block-diagonal GP over all pulsars; returns a GlobalVariableGP object in which
# the prior is the concatenation of single-pulsar priors; with common variables, it can be used
# to implement CURN as a globalgp object, or to set up the optimal statistic
def makegp_fourier_allpsr(psrs, prior, components, T=None, fourierbasis=fourierbasis, common=[], name='allpsrFourierGP'):
    # ncomp handles whether components is int, dictionary (keyed off parameters), or array of Fourier modes
    ncomp = components if isinstance(components, (int, np.integer)) else len(components)

    argspec = inspect.getfullargspec(prior)
    argmaps = [[(arg if arg in common else f'{name}_{arg}' if f'{name}_{arg}' in common else f'{psr.name}_{name}_{arg}') +
                (f'({ncomp})' if argspec.annotations.get(arg) == typing.Sequence else '')
                for arg in argspec.args if arg not in ['f', 'df']] for psr in psrs]

    fs, dfs, fmats = zip(*[fourierbasis(psr, components, T=T) for psr in psrs])
    f, df = utils.jnparray(fs[0]), utils.jnparray(dfs[0])

    def priorfunc(params):
        return jnp.concatenate([prior(f, df, *[params[arg] for arg in argmap]) for argmap in argmaps])
    priorfunc.params = sorted(set(sum(argmaps, [])))

    def invprior(params):
        p = priorfunc(params)
        return 1.0 / p, jnp.sum(jnp.log(p))
    invprior.params = priorfunc.params

    gp = utils.GlobalVariableGP(kernels.NoiseMatrix1D_var(priorfunc), fmats)
    gp.Phi_inv = invprior

    gp.index = {f'{psr.name}_{name}_coefficients({2*ncomp})':
                slice((2*ncomp)*i, (2*ncomp)*(i+1)) for i, psr in enumerate(psrs)}
    gp.pos = [psr.pos for psr in psrs]
    gp.name = [psr.name for psr in psrs]

    return gp


# ---------------------------------------------------------------------------
# Global Fourier GP as a sum of ORF terms: helpers for makeglobalgp_fourier
# ---------------------------------------------------------------------------
#
# The prior covariance of the Fourier coefficients of all pulsars together is
#
#     Phi = sum over terms of Gamma_term (x) Spectrum_term ,
#
# one term per (spectrum prior, ORF) pair: Gamma_term correlates pulsars,
# Spectrum_term is diagonal in frequency or a full matrix that correlates frequency
# bins, and (x) is the Kronecker product. The layout is pulsar-major / mode-inner: the
# coefficient (psr_index, mode_index) sits at row psr_index * n_mode + mode_index.
# A basis-valued ORF (e.g. one Gamma per sky pixel) contributes
# sum over orf_basis of Gamma_term[..., orf_basis] (x) Spectrum_term[..., orf_basis].
#
# Roadmap of this block:
#   1. naming         -- parameter names for the prior and ORF arguments of each term
#   2. evaluation     -- Gamma_term (constant or per call) and Spectrum_term, with shape checks
#   3. assembly       -- sum the terms as per-mode blocks, or as a dense four-index array
#   4. inversion      -- block by block, or one dense factorization
#   5. Route 1        -- _fourier_gp_kronecker_prior: one term, constant scalar ORF; also
#                        gives `factors` (for cglogL) and `separable_prior` (for clogL)
#   6. Route 2        -- _fourier_gp_sum_of_terms_prior: everything else
#   7. means          -- _fourier_gp_means: the optional mean of the coefficients
#   8. makeglobalgp_fourier, which picks the route and wraps the result in a GP object
#
# Notation (array sizes):
#   n_psr         number of pulsars
#   n_components  number of Fourier frequencies (the `components` argument)
#   n_mode        number of basis columns per pulsar, equal to len(freqs): sine and
#                 cosine counted separately, so 2 * n_components for a Fourier basis
#                 (for the time-interpolation bases of makeglobalgp_fftcov these are
#                 time nodes instead)
#   n_orf_basis   number of basis elements of a basis-valued ORF (e.g. sky pixels)
#   n_term        number of (prior, ORF) terms in the sum
#
# Shapes:
#   orf_value  Gamma_term     (n_psr, n_psr)                   scalar ORF
#                             (n_psr, n_psr, n_orf_basis)      basis-valued ORF
#   spectrum   Spectrum_term  (n_mode,)                        scalar ORF, diagonal in frequency
#                             (n_mode, n_mode)                 scalar ORF, frequency-correlated
#                             (n_mode, n_orf_basis)            basis-valued ORF, diagonal in frequency
#                             (n_mode, n_mode, n_orf_basis)    basis-valued ORF, frequency-correlated
#              for a basis-valued ORF the spectrum's last axis is the ORF basis axis
#   blocks                    (n_mode, n_psr, n_psr)           blocks[mode] is the (n_psr, n_psr) block
#                                                              of Phi at one mode (Phi block-diagonal)
#   dense                     (n_mode, n_mode, n_psr, n_psr)   Phi as a four-index array
#   phi                       (n_psr * n_mode, n_psr * n_mode)


class _FourierGPTerm(typing.NamedTuple):
    """One term Gamma_term (x) Spectrum_term of the global Fourier GP prior, prepared at build time.

    prior         spectrum function, prior(freqs, freq_widths, *prior_args) -> Spectrum_term
    prior_params  parameter names for the prior's arguments, in argument order
    orf           if orf_params is None: Gamma_term itself, a constant array of shape
                  (n_psr, n_psr) or (n_psr, n_psr, n_orf_basis); otherwise a function
                  (positions, positions, *orf_args) -> Gamma_term, vectorized over pulsar pairs
    orf_params    parameter names for the ORF's arguments, or None for a constant ORF
    """
    prior: typing.Callable
    prior_params: list
    orf: typing.Any
    orf_params: typing.Optional[list]


# 1. naming

def _fourier_gp_term_prefix(name, orf, n_term):
    """Parameter-name prefix of a term: `name` alone, or `{name}_{orfname}` with several terms.

    `orfname` is the ORF function's name with underscores removed (hd_orf -> hdorf), so
    the two terms of an HD + monopole model get `gw_hdorf_...` and `gw_monopoleorf_...`.
    """
    return name if n_term == 1 else f'{name}_{re.sub("_", "", orf.__name__)}'


def _fourier_gp_prior_parameter_names(prior, prefix, n_components, exclude):
    """`{prefix}_{arg}` for each argument of the spectrum prior, in argument order.

    Arguments in `exclude` (the frequencies and their widths) are skipped; a
    Sequence-annotated (vector) argument gets its length appended, `{prefix}_{arg}(n_components)`.
    """
    argspec = inspect.getfullargspec(prior)
    return [f'{prefix}_{arg}' + (f'({n_components})' if argspec.annotations.get(arg) == typing.Sequence else '')
            for arg in argspec.args if arg not in exclude]


def _fourier_gp_orf_parameter_names(orf, prefix, exclude):
    """`{prefix}_orf_{arg}` for each ORF argument after the two pulsar positions; None if there are none.

    The `_orf_` namespace keeps an ORF argument and a prior argument that share a name
    (say `gamma`) from silently becoming one parameter.

    A Sequence-annotated argument gets the usual `(size)` suffix, but its length is a
    property of the ORF (number of pixels, of spherical-harmonic coefficients, ...), not
    of the Fourier basis, so the ORF has to declare it: `orf.sizes = {arg: size}`.
    A missing size is a ValueError at build time.
    """
    orfspec = inspect.getfullargspec(orf)
    orf_args = [arg for arg in orfspec.args[2:] if arg not in exclude]
    if not orf_args:
        return None

    def size_suffix(arg):
        if orfspec.annotations.get(arg) != typing.Sequence:
            return ''
        size = getattr(orf, 'sizes', {}).get(arg)
        if size is None:
            raise ValueError(f"makeglobalgp_fourier: cannot size the typing.Sequence argument '{arg}' of ORF "
                             f"'{orf.__name__}'. Set {orf.__name__}.sizes = {{'{arg}': size}}, or drop the "
                             "annotation and pass the array under the unsuffixed parameter name.")
        return f'({int(size)})'

    return [f'{prefix}_orf_{arg}' + size_suffix(arg) for arg in orf_args]


def _fourier_gp_parameter_names(terms):
    """All parameters of the prior, in the order Phi.params reports them.

    Ordering rule: a single term with a constant ORF keeps the prior's argument order;
    anything else is the sorted union of prior and ORF parameters.
    """
    if len(terms) == 1 and terms[0].orf_params is None:
        return terms[0].prior_params
    return sorted(set.union(*[set(term.prior_params) | set(term.orf_params or []) for term in terms]))


# 2. evaluation

def _fourier_gp_prepare_orf(orf, psrs, orf_params):
    """Turn an ORF into a constant array or a vectorized function, once, at build time.

    A parameter-free ORF is evaluated here into an array, (n_psr, n_psr) or
    (n_psr, n_psr, n_orf_basis), a constant metamath can fold (evaluating it per call
    would make every likelihood call far slower). A parameter-dependent ORF becomes a
    function vmapped over both pulsar axes; it must be jax-traceable, so the
    `if np.all(pos1 == pos2)` pulsar-term trick has to be written with jnp.where.

    Either way Gamma[psr_row, psr_col] = orf(pos of psr_row, pos of psr_col), which must
    be symmetric or Phi is not a covariance: checked here for a constant ORF
    (ValueError), assumed for a parameter-dependent one.
    """
    if orf_params is None:
        orf_matrix = np.array([[orf(psr_row.pos, psr_col.pos) for psr_col in psrs] for psr_row in psrs])
        if not np.allclose(orf_matrix, np.swapaxes(orf_matrix, 0, 1), rtol=1e-10, atol=1e-12):
            raise ValueError(f"makeglobalgp_fourier: ORF '{orf.__name__}' is not symmetric in its two pulsar positions.")
        return utils.jnparray(orf_matrix)

    n_orf_args = len(orf_params)
    over_second_pulsar = jax.vmap(orf, in_axes=(None, 0) + (None,) * n_orf_args)
    return jax.vmap(over_second_pulsar, in_axes=(0, None) + (None,) * n_orf_args)


def _fourier_gp_orf_value(term, positions, params):
    """Gamma_term for this call: the build-time constant, or the ORF evaluated on all pulsar pairs.

    positions: (n_psr, 3) unit vectors. Returns (n_psr, n_psr) or (n_psr, n_psr, n_orf_basis).
    """
    if term.orf_params is None:
        return term.orf
    return term.orf(positions, positions, *[params[param_name] for param_name in term.orf_params])


def _fourier_gp_spectrum(term, freqs, freq_widths, params):
    """Spectrum_term for this call: (n_mode,), (n_mode, n_orf_basis), (n_mode, n_mode) or (n_mode, n_mode, n_orf_basis)."""
    return term.prior(freqs, freq_widths, *[params[param_name] for param_name in term.prior_params])


def _fourier_gp_is_frequency_correlated(orf_value, spectrum):
    """Whether a term couples frequency bins, which decides how Phi is inverted.

    A diagonal spectrum has one value per mode: (n_mode,) for a scalar Gamma,
    (n_mode, n_orf_basis) for a basis-valued one. A frequency-correlated spectrum carries
    one more axis, a full (n_mode, n_mode) matrix per ORF basis element. A single such
    term destroys the block structure of the whole prior, so it forces the dense route
    even when every other term is diagonal.
    """
    is_scalar_orf = orf_value.ndim == 2
    diagonal_spectrum_ndim = 1 if is_scalar_orf else 2
    return spectrum.ndim == diagonal_spectrum_ndim + 1


def _fourier_gp_check_shapes(orf_value, spectrum, n_mode):
    """Raise a clear ValueError if a term's ORF and spectrum shapes do not fit together.

    Shapes are static under jax tracing, so this adds no operations to the graph.
    """
    is_scalar_orf = orf_value.ndim == 2
    if orf_value.ndim not in (2, 3) or orf_value.shape[0] != orf_value.shape[1]:
        raise ValueError(f'makeglobalgp_fourier: the ORF must give (n_psr, n_psr) or (n_psr, n_psr, n_orf_basis), '
                         f'got shape {orf_value.shape}.')
    expected_ndims = (1, 2) if is_scalar_orf else (2, 3)
    if spectrum.ndim not in expected_ndims:
        raise ValueError(f'makeglobalgp_fourier: for an ORF of shape {orf_value.shape} the spectrum must have '
                         f'{expected_ndims[0]} (diagonal) or {expected_ndims[1]} (frequency-correlated) axes, '
                         f'got shape {spectrum.shape}.')
    n_mode_axes = 2 if _fourier_gp_is_frequency_correlated(orf_value, spectrum) else 1
    if any(spectrum.shape[axis] != n_mode for axis in range(n_mode_axes)):
        raise ValueError(f'makeglobalgp_fourier: the spectrum, shape {spectrum.shape}, must have n_mode = {n_mode} '
                         f'entries along its {n_mode_axes} leading axis/axes.')
    if not is_scalar_orf and spectrum.shape[-1] != orf_value.shape[-1]:
        raise ValueError(f'makeglobalgp_fourier: the ORF has n_orf_basis = {orf_value.shape[-1]} basis elements, '
                         f'but the spectrum, shape {spectrum.shape}, has {spectrum.shape[-1]} along its last axis.')


# 3. assembly

def _fourier_gp_term_blocks(orf_value, spectrum):
    """One term with a diagonal spectrum, as one (n_psr, n_psr) matrix per mode.

    blocks[mode] = sum over orf_basis of Spectrum_term[mode, orf_basis] Gamma_term[:, :, orf_basis]
    (just Spectrum_term[mode] Gamma_term for a scalar ORF). Shape (n_mode, n_psr, n_psr).
    Terms with diagonal spectra add block by block, which is what makes the cheap
    inverse possible.
    """
    # einsum letters: a = psr_row, b = psr_col (n_psr); k = mode (n_mode); p = orf_basis (n_orf_basis)
    if orf_value.ndim == 3:
        return jnp.einsum('abp,kp->kab', orf_value, spectrum)
    return jnp.einsum('ab,k->kab', orf_value, spectrum)


def _fourier_gp_term_dense(orf_value, spectrum):
    """One term with a frequency-correlated spectrum, as dense[mode_row, mode_col, psr_row, psr_col].

    dense[mode_row, mode_col] = sum over orf_basis of
    Spectrum_term[mode_row, mode_col, orf_basis] Gamma_term[:, :, orf_basis].
    Shape (n_mode, n_mode, n_psr, n_psr).
    """
    # einsum letters: a = psr_row, b = psr_col (n_psr); k = mode_row, l = mode_col (n_mode);
    # p = orf_basis (n_orf_basis)
    if orf_value.ndim == 3:
        return jnp.einsum('abp,klp->klab', orf_value, spectrum)
    return jnp.einsum('ab,kl->klab', orf_value, spectrum)


def _fourier_gp_blocks_to_dense(blocks):
    """Per-mode blocks (n_mode, n_psr, n_psr) -> the four-index form, zero off the mode diagonal.

    Lets a diagonal term be added to frequency-correlated ones.
    """
    # einsum letters: a = psr_row, b = psr_col (n_psr); k = mode_row, l = mode_col (n_mode)
    return jnp.einsum('kab,kl->klab', blocks, jnp.eye(blocks.shape[0]))


class _AssembledPhi(typing.NamedTuple):
    """The summed terms, with the two operations that depend on how they are stored.

    array      blocks (n_mode, n_psr, n_psr) or dense (n_mode, n_mode, n_psr, n_psr)
    to_matrix  array -> Phi (n_psr * n_mode, n_psr * n_mode)
    invert     array -> (Phi^-1, log|Phi|)
    """
    array: typing.Any
    to_matrix: typing.Callable
    invert: typing.Callable


def _fourier_gp_assemble(evaluated_terms):
    """Sum the terms, keeping as much structure as they allow; the only place the route is chosen.

    evaluated_terms: list of (orf_value, spectrum). If no term correlates frequency bins,
    the sum is kept as per-mode blocks and inverted block by block; otherwise as a dense
    four-index array, inverted with one factorization. Returns an `_AssembledPhi`.
    """
    correlated = [_fourier_gp_is_frequency_correlated(orf_value, spectrum) for orf_value, spectrum in evaluated_terms]

    # reduce(operator.add, ...) rather than sum(...): no `0 + first_term` op in the graph
    if any(correlated):
        dense = reduce(operator.add, (_fourier_gp_term_dense(orf_value, spectrum) if is_correlated
                                      else _fourier_gp_blocks_to_dense(_fourier_gp_term_blocks(orf_value, spectrum))
                                      for (orf_value, spectrum), is_correlated in zip(evaluated_terms, correlated)))
        return _AssembledPhi(dense, _fourier_gp_dense_to_matrix,
                             lambda dense: _fourier_gp_invert_dense(_fourier_gp_dense_to_matrix(dense)))

    blocks = reduce(operator.add, (_fourier_gp_term_blocks(orf_value, spectrum) for orf_value, spectrum in evaluated_terms))
    return _AssembledPhi(blocks, _fourier_gp_scatter_blocks, _fourier_gp_invert_blocks)


def _fourier_gp_scatter_blocks(blocks):
    """Per-mode blocks (n_mode, n_psr, n_psr) -> Phi (n_psr * n_mode, n_psr * n_mode).

    Puts the blocks back into the pulsar-major / mode-inner layout that
    `GlobalWoodburyKernel` consumes, so exploiting the structure stays invisible to callers.
    """
    n_mode, n_psr, _ = blocks.shape
    mode_index = np.arange(n_mode)

    # Phi as a four-index array phi[psr_row, mode_row, psr_col, mode_col]. The two index
    # arrays in `.at[:, mode_index, :, mode_index]` are broadcast together, so they pick
    # out mode_row == mode_col only; and because they are separated by a slice, the
    # indexed axis goes first, so the selection has shape (n_mode, n_psr, n_psr) -- the
    # shape of `blocks`. Everything off the mode diagonal stays zero.
    phi = jnp.zeros((n_psr, n_mode, n_psr, n_mode)).at[:, mode_index, :, mode_index].set(blocks)
    return phi.reshape(n_psr * n_mode, n_psr * n_mode)


def _fourier_gp_dense_to_matrix(dense):
    """Four-index (n_mode, n_mode, n_psr, n_psr) -> Phi (n_psr * n_mode, n_psr * n_mode).

    Reorders the axes to (psr_row, mode_row, psr_col, mode_col), the pulsar-major layout,
    and flattens.
    """
    n_mode, n_psr = dense.shape[0], dense.shape[2]
    return jnp.transpose(dense, (2, 0, 3, 1)).reshape(n_psr * n_mode, n_psr * n_mode)


# 4. inversion

def _fourier_gp_invert_blocks(blocks):
    """(Phi^-1, log|Phi|) for a Phi block-diagonal in frequency, one block at a time.

    With Phi_mode = blocks[mode] and its factor factor_mode (Cholesky or LU, whichever
    `ds.config()` selected, through `utils.matrix_factor`, batched over modes):

        Phi^-1 = block-diagonal of Phi_mode^-1 ,   each Phi_mode^-1 solved from factor_mode ,
        log|Phi| = sum over modes of log|Phi_mode|
                 = matrix_norm * sum over modes and diagonal entries of log|diag factor_mode| ,

    with matrix_norm = 2 for Cholesky, 1 for LU -- the same factorization as the dense
    route, so with Cholesky a Phi that is not positive definite gives NaN here too,
    instead of a finite inverse and log-determinant.

    n_mode factorizations of (n_psr, n_psr) matrices instead of one of size
    n_psr * n_mode: ~200x fewer flops at full-array sizes, the difference between a
    likelihood call dominated by the Phi inverse or by the (irreducibly dense) Sigma
    solve downstream.
    """
    n_psr = blocks.shape[-1]
    factor = utils.matrix_factor(blocks)
    block_inverses = utils.matrix_solve(factor, jnp.broadcast_to(jnp.eye(n_psr), blocks.shape))
    log_det = utils.matrix_norm * jnp.sum(jnp.log(jnp.abs(jnp.diagonal(factor[0], axis1=-2, axis2=-1))))
    return _fourier_gp_scatter_blocks(block_inverses), log_det


def _fourier_gp_invert_dense(phi):
    """(Phi^-1, log|Phi|) for an assembled Phi with no structure left to exploit.

    Factors Phi once -- Cholesky or LU, whichever `ds.config()` selected, which is why
    this goes through `utils.matrix_factor` / `utils.matrix_solve` instead of importing
    a factorization directly -- solves against the identity for the inverse, and reads
    the log-determinant off the factor's diagonal: matrix_norm (2 for Cholesky, 1 for LU)
    times the sum of log|diagonal|. This mirrors `NoiseMatrix2D_var.make_inv`, so the
    route costs no more than supplying no `Phi_inv` at all.
    """
    factor = utils.matrix_factor(phi)
    # jnp.logdet is not a jax function but the package's sum-of-log-abs helper, attached
    # to jax.numpy in utils.config
    return (utils.matrix_solve(factor, jnp.eye(factor[0].shape[0])),
            utils.matrix_norm * jnp.logdet(jnp.diag(factor[0])))


# 5. Route 1: Kronecker shortcut

def _fourier_gp_kronecker_prior(term, freqs, freq_widths):
    """Phi = Gamma (x) Spectrum for one term with a constant scalar ORF.

    Gamma (n_psr, n_psr) is a build-time constant, so its inverse and log-determinant
    (in numpy) and its Cholesky factor (utils.jsp.linalg.cho_factor) are computed once
    here, and
        Phi^-1 = Gamma^-1 (x) Spectrum^-1 ,
        log|Phi| = n_mode log|Gamma| + n_psr log|Spectrum| ,
    leaving only the spectrum, (n_mode,) or (n_mode, n_mode), to handle per call. A
    frequency-correlated spectrum is inverted with jnp.linalg.inv / slogdet, whatever
    Cholesky/LU choice ds.config() made: an n_mode^3 cost, harmless at these sizes.

    `jnp.make2d` (a package helper attached to jax.numpy in utils.config) turns a
    diagonal spectrum, given as a vector, into the diagonal matrix, and leaves a matrix
    unchanged.

    Returns (priorfunc, invprior, factors, separable): `factors(params)` gives the
    Cholesky factors of Gamma and of the spectrum for cglogL; `separable` is a
    `SeparableFourierPrior` when the spectrum is tagged diagonal and Gamma is positive
    definite, else None.
    """
    orf_matrix = term.orf
    n_psr = orf_matrix.shape[0]
    n_mode = len(freqs)
    param_names = term.prior_params     # one term, constant ORF: the prior's argument order

    def spectrum(params):
        spectrum_value = _fourier_gp_spectrum(term, freqs, freq_widths, params)
        _fourier_gp_check_shapes(orf_matrix, spectrum_value, n_mode)
        return spectrum_value
    spectrum.params = param_names

    def priorfunc(params):
        # block (psr_row, psr_col) is Gamma[psr_row, psr_col] Spectrum: one op in the traced graph
        return jnp.kron(orf_matrix, jnp.make2d(spectrum(params)))
    priorfunc.params = param_names
    priorfunc.type = jax.Array

    orf_inverse, orf_logdet = utils.jnparray(np.linalg.inv(orf_matrix)), np.linalg.slogdet(orf_matrix)[1]

    def invprior(params):
        spectrum_value = spectrum(params)
        if spectrum_value.ndim == 1:
            spectrum_inverse, spectrum_logdet = 1.0 / spectrum_value, jnp.sum(jnp.log(spectrum_value))
        else:
            spectrum_inverse, spectrum_logdet = jnp.linalg.inv(spectrum_value), jnp.linalg.slogdet(spectrum_value)[1]

        return (jnp.kron(orf_inverse, jnp.make2d(spectrum_inverse)),
                n_mode * orf_logdet + n_psr * spectrum_logdet)
    invprior.params = param_names
    invprior.type = jax.Array

    orf_cholesky = utils.jsp.linalg.cho_factor(orf_matrix)

    def factors(params):
        # make2d: a diagonal spectrum arrives as a vector, cho_factor needs the matrix
        return orf_cholesky, utils.jsp.linalg.cho_factor(jnp.make2d(spectrum(params)))
    factors.params = param_names

    # `fourier_covariance == 'diagonal'` is the tag structured.diagonal_fourier_covariance
    # puts on the standard PSDs (powerlaw, ...): their spectrum is one value per mode
    separable = None
    if getattr(term.prior, 'fourier_covariance', None) == 'diagonal':
        try:
            separable = SeparableFourierPrior.build(orf_matrix, spectrum)
        except np.linalg.LinAlgError:
            pass    # ORF is not positive definite: keep the dense prior

    return priorfunc, invprior, factors, separable


# 6. Route 2: sum of terms

def _fourier_gp_sum_of_terms_prior(terms, freqs, freq_widths, positions):
    """Phi = sum over terms of Gamma_term (x) Spectrum_term, for any number and kind of terms.

    While no term correlates frequency bins, Phi is block-diagonal in frequency: the
    (n_psr, n_psr) blocks of all terms add, and Phi is inverted one block at a time.
    A single frequency-correlated term makes Phi dense, and it is factored whole.

    Returns (priorfunc, invprior).
    """
    param_names = _fourier_gp_parameter_names(terms)
    n_mode = len(freqs)

    def assemble(params):
        """Evaluate every term once and sum them (an `_AssembledPhi`)."""
        evaluated_terms = []
        for term in terms:
            orf_value = _fourier_gp_orf_value(term, positions, params)
            spectrum = _fourier_gp_spectrum(term, freqs, freq_widths, params)
            _fourier_gp_check_shapes(orf_value, spectrum, n_mode)
            evaluated_terms.append((orf_value, spectrum))
        return _fourier_gp_assemble(evaluated_terms)

    def priorfunc(params):
        assembled = assemble(params)
        return assembled.to_matrix(assembled.array)
    priorfunc.params = param_names
    priorfunc.type = jax.Array

    def invprior(params):
        assembled = assemble(params)
        return assembled.invert(assembled.array)
    invprior.params = param_names
    invprior.type = jax.Array

    return priorfunc, invprior


# 7. means

def _fourier_gp_means(psrs, means, freqs, freq_widths, common, exclude, meansname):
    """Mean of the Fourier coefficients of all pulsars, concatenated: (n_psr * n_mode,).

    `means(freqs, freq_widths, *pulsar_attributes, **params)`: leading arguments that are
    attributes of the pulsar objects (e.g. `pos`) are filled from each pulsar; the rest
    are parameters, named `{meansname}_{arg}` if common, else `{psr}_{meansname}_{arg}`.
    """
    meanspec = inspect.getfullargspec(means)
    mean_args = meanspec.args + [arg for arg in meanspec.kwonlyargs if arg not in meanspec.kwonlydefaults]

    pulsar_attributes = [{arg: getattr(psr, arg) for arg in meanspec.args if hasattr(psrs[0], arg) and arg not in exclude}
                         for psr in psrs]
    param_maps = [{arg: f'{meansname}_{arg}' if (f'{meansname}_{arg}' in common or arg in common) else f'{psr.name}_{meansname}_{arg}'
                   for arg in mean_args if not hasattr(psr, arg) and arg not in exclude} for psr in psrs]

    def meanfunc(params):
        return jnp.concatenate([means(freqs, freq_widths, *attributes.values(),
                                      **{arg: params[param_name] for arg, param_name in param_map.items()})
                                for attributes, param_map in zip(pulsar_attributes, param_maps)])
    meanfunc.params = sorted(set.union(*[set(param_map.values()) for param_map in param_maps]))

    return meanfunc


# 8. the public builder

def makeglobalgp_fourier(psrs, priors, orfs, components, T, fourierbasis=fourierbasis, means=None, common=[], exclude=['f', 'df'],
                         name='fourierGlobalGP', meansname='meanFourierGlobalGP'):
    """Global GP whose Fourier coefficients have prior covariance Phi = sum over terms of Gamma_term (x) Spectrum_term.

    One term per (prior, ORF) pair: Gamma_term correlates the pulsars, Spectrum_term the
    Fourier modes.

    Parameters
    ----------
    psrs : list of Pulsar
    priors, orfs : function or list of functions
        One term per (prior, ORF) pair. A prior, called with the basis frequencies and
        their widths (freqs, freq_widths) followed by its own parameters, returns the
        spectrum; `orf(pos1, pos2, *args)` returns the overlap reduction function Gamma.
    components : int or array
        n_components, the number of Fourier frequencies, or the frequencies themselves.
    T : float
        Time span defining the Fourier basis.
    fourierbasis, means, common, exclude, name, meansname
        As for `makecommongp_fourier`; `means`, called with freqs, freq_widths and its own
        arguments, gives a mean for the coefficients.

    The model
    ---------
    Phi has shape (n_psr * n_mode, n_psr * n_mode) in the pulsar-major / mode-inner
    layout (row psr_index * n_mode + mode_index), where n_mode = len(freqs) = 2 * n_components
    counts the sine and cosine columns. Each term may have
      * a scalar ORF, Gamma (n_psr, n_psr), or a basis-valued one (n_psr, n_psr, n_orf_basis),
        e.g. one Gamma per sky pixel, contributing
        sum over orf_basis of Gamma[..., orf_basis] (x) Spectrum[..., orf_basis];
      * a constant ORF (no arguments beyond the two positions: evaluated once, here) or a
        parameter-dependent one (evaluated per call, vectorized over pulsar pairs);
      * a spectrum diagonal in frequency, (n_mode,) or (n_mode, n_orf_basis), or one that
        correlates frequency bins, (n_mode, n_mode) or (n_mode, n_mode, n_orf_basis); the
        last axis of a spectrum for a basis-valued ORF is the ORF basis axis.

    How Phi is inverted
    -------------------
    ==========================  =================================================  =====================
    when                        Phi^-1 and log|Phi|                                factorization cost
    ==========================  =================================================  =====================
    Route 1: one term,          Gamma^-1 (x) Spectrum^-1, Gamma^-1 precomputed;    none for a diagonal
    constant scalar ORF         log|Phi| = n_mode log|Gamma|                       spectrum, n_mode^3
    (Kronecker shortcut)                   + n_psr log|Spectrum|                  for a correlated one
    Route 2, no term            invert the n_mode blocks,                          n_mode n_psr^3
    frequency-correlated        each (n_psr, n_psr), separately
    Route 2, some term          factor the dense Phi (Cholesky or LU,              (n_psr n_mode)^3
    frequency-correlated        per ds.config)
    ==========================  =================================================  =====================

    Returns
    -------
    utils.GlobalVariableGP, with
      Phi            noise matrix with getN = the prior function (Phi.params: its parameters)
      Phi_inv        params -> (Phi^-1, log|Phi|), used by the marginalized and clogL
                     priors; the same object is set as Phi.inv, which metamath's
                     NoiseMatrix.make_inv uses
      factors        params -> (Cholesky of Gamma, Cholesky of the spectrum) on Route 1,
                     else None; read by ArrayLikelihood.cglogL (likelihood.py and
                     likelihood_metamath.py)
      separable_prior  only for a constant scalar ORF with a diagonal-tagged spectrum and
                     positive-definite Gamma; read by metamath.CompoundGP._build_mixed_logprior
      means          only if `means` was given
      index, pos, name, gpname, gpcommon, orfnames  bookkeeping and introspection

    Parameter names
    ---------------
    Prior arguments become `{name}_{arg}`, ORF arguments `{name}_orf_{arg}`; with several
    terms the ORF's name (underscores removed) is inserted, `{name}_{orfname}_{arg}`.
    A Sequence-annotated prior argument gets n_components appended, `{name}_{arg}(n_components)`;
    a Sequence-annotated ORF argument gets the size the ORF declares in `orf.sizes = {arg: size}`.
    For example `priors=[powerlaw, powerlaw], orfs=[hd_orf, monopole_orf], name='gw'` gives
    `gw_hdorf_log10_A`, `gw_hdorf_gamma`, `gw_monopoleorf_log10_A`, `gw_monopoleorf_gamma`.
    """
    priors = priors if isinstance(priors, list) else [priors]
    orfs = orfs if isinstance(orfs, list) else [orfs]
    if len(priors) != len(orfs):
        raise ValueError(f'makeglobalgp_fourier needs one ORF per prior; got {len(priors)} priors and {len(orfs)} ORFs.')

    # components is the number of frequencies, or the array of frequencies itself
    n_components = components if isinstance(components, (int, np.integer)) else len(components)

    freqs_per_psr, freq_widths_per_psr, fmats = zip(*[fourierbasis(psr, components, T=T) for psr in psrs])
    freqs, freq_widths = utils.jnparray(freqs_per_psr[0]), utils.jnparray(freq_widths_per_psr[0])
    positions = utils.jnparray(np.array([psr.pos for psr in psrs]))

    terms = []
    for prior, orf in zip(priors, orfs):
        prefix = _fourier_gp_term_prefix(name, orf, len(orfs))
        orf_params = _fourier_gp_orf_parameter_names(orf, prefix, exclude)
        terms.append(_FourierGPTerm(prior=prior,
                                    prior_params=_fourier_gp_prior_parameter_names(prior, prefix, n_components, exclude),
                                    orf=_fourier_gp_prepare_orf(orf, psrs, orf_params),
                                    orf_params=orf_params))

    # Route 1 stays separate from Route 2 because it alone precomputes Gamma^-1 and gives
    # `factors` (for cglogL) and `separable_prior` (for the clogL prior)
    is_kronecker = len(terms) == 1 and terms[0].orf_params is None and terms[0].orf.ndim == 2
    if is_kronecker:
        # Route 1: Kronecker shortcut, Phi = Gamma (x) Spectrum with a constant scalar Gamma
        priorfunc, invprior, factors, separable = _fourier_gp_kronecker_prior(terms[0], freqs, freq_widths)
    else:
        # Route 2: sum of terms, inverted block by block in frequency or, failing that, densely
        priorfunc, invprior = _fourier_gp_sum_of_terms_prior(terms, freqs, freq_widths, positions)
        factors, separable = None, None

    # the same structured inverse goes on both handles: the likelihoods read gp.Phi_inv,
    # and metamath's NoiseMatrix.make_inv reads the noise matrix's own `inv`
    noise_matrix = kernels.NoiseMatrix12D_var(priorfunc)
    noise_matrix.inv = invprior
    gp = utils.GlobalVariableGP(noise_matrix, fmats)
    gp.Phi_inv, gp.factors = invprior, factors
    if separable is not None:
        gp.separable_prior = separable

    n_mode = len(freqs)
    gp.index = {f'{psr.name}_{name}_coefficients({n_mode})': slice(n_mode * psr_index, n_mode * (psr_index + 1))
                for psr_index, psr in enumerate(psrs)}
    gp.pos = [psr.pos for psr in psrs]
    gp.name = [psr.name for psr in psrs]
    # introspection tags read by discovery.summary
    gp.gpname, gp.gpcommon = name, common
    gp.orfnames = [orf.__name__ for orf in orfs]

    if means is not None:
        gp.means = _fourier_gp_means(psrs, means, freqs, freq_widths, common, exclude, meansname)

    return gp

makegp_fourier_global = makeglobalgp_fourier


def CompoundGlobalGP(gplist):
    """Combine multiple GlobalVariableGPs (e.g. HD + monopole) into one.

    Backend-agnostic replacement for the legacy ``matrix.CompoundGlobalGP``:
    builds the combined block-structured prior through the ``_kernels`` factory
    and ``utils.GlobalVariableGP``, so it yields matrix.py classes in matrix
    mode and metamath classes in metamath mode. Reads only mode-neutral GP
    attributes (``gp.Phi.getN``, ``gp.Phi.getN.params``, ``gp.Phi_inv``) -- the
    same surface ``makeglobalgp_fourier`` populates in either mode.
    """
    if not all(isinstance(gp, utils.GlobalVariableGP) for gp in gplist):
        raise NotImplementedError("Cannot concatenate these types of GlobalGPs.")

    fmats = [np.hstack(F) for F in zip(*[gp.Fs for gp in gplist])]
    npsr = len(fmats)
    ngps = [gp.Fs[0].shape[1] for gp in gplist]
    allgp = sum(ngps)
    offsets = [0] + list(np.cumsum(ngps))[:-1]

    def _phi_params(gp):
        return list(getattr(gp.Phi.getN, 'params', []))

    def _is_2d(gp):
        return getattr(gp.Phi.getN, 'type', None) is jax.Array

    allparams = sorted(set().union(*[set(_phi_params(gp)) for gp in gplist])) if gplist else []

    if all(not _is_2d(gp) for gp in gplist):
        # all-diagonal global priors: interleave per-pulsar diagonal blocks
        def priorfunc(params):
            ret = jnp.zeros(npsr * allgp, 'd')
            for gp, ngp, offset in zip(gplist, ngps, offsets):
                phi = gp.Phi.getN(params)
                for i in range(npsr):
                    ret = ret.at[i*allgp+offset:i*allgp+offset+ngp].set(phi[i*ngp:(i+1)*ngp])
            return ret
        priorfunc.params = allparams

        multigp = utils.GlobalVariableGP(kernels.NoiseMatrix1D_var(priorfunc), fmats)
    else:
        # dense (cross-pulsar) global priors, e.g. HD: place each gp's
        # (npsr*ngp)^2 block matrix into the combined block-diagonal-by-gp layout.
        def priorfunc(params):
            ret = jnp.zeros((npsr*allgp, npsr*allgp), 'd')
            for gp, ngp, offset in zip(gplist, ngps, offsets):
                phi = gp.Phi.getN(params)
                if phi.ndim == 1:
                    phi = jnp.diag(phi)
                for i in range(npsr):
                    for j in range(npsr):
                        ret = ret.at[i*allgp+offset:i*allgp+offset+ngp,
                                     j*allgp+offset:j*allgp+offset+ngp].set(
                            phi[i*ngp:(i+1)*ngp, j*ngp:(j+1)*ngp])
            return ret
        priorfunc.params = allparams
        priorfunc.type = jax.Array

        phiinvs = [gp.Phi_inv for gp in gplist]
        if all(pi is not None for pi in phiinvs):
            def invprior(params):
                ret = jnp.zeros((npsr*allgp, npsr*allgp), 'd')
                ps, ls = zip(*[pi(params) for pi in phiinvs])
                for p, ngp, offset in zip(ps, ngps, offsets):
                    pinv = jnp.diag(p) if p.ndim == 1 else p
                    for i in range(npsr):
                        for j in range(npsr):
                            ret = ret.at[i*allgp+offset:i*allgp+offset+ngp,
                                         j*allgp+offset:j*allgp+offset+ngp].set(
                                pinv[i*ngp:(i+1)*ngp, j*ngp:(j+1)*ngp])
                return ret, sum(ls)
            invprior.params = allparams
            invprior.type = jax.Array
        else:
            invprior = None

        nm = kernels.NoiseMatrix2D_var(priorfunc)
        nm.inv = invprior
        multigp = utils.GlobalVariableGP(nm, fmats)
        multigp.Phi_inv = invprior

    index, cnt = {}, 0
    for vars in zip(*[gp.index.items() for gp in gplist]):
        for var, sli in vars:
            width = sli.stop - sli.start
            index[var] = slice(cnt, cnt + width)
            cnt = cnt + width
    multigp.index = index

    return multigp


# epoch-averaged covariance matrix from covfunc(t1, t2, *args)

def epochavgbasis(psr, components, T=None, dt=1.0):
    bins = quantize(psr.toas, dt)
    Umat = np.vstack([bins == i for i in range(bins.max() + 1)]).T.astype('d')
    t_avg = psr.toas @ Umat / Umat.sum(axis=0)

    return t_avg, None, Umat

def cov2cov(covfunc):
    argspec = inspect.getfullargspec(covfunc)
    arglist = argspec.args

    if arglist[0] == 't1' and arglist[1] == 't2':
        def covmat(f, df, *args):
            return covfunc(f, f, *args)
    elif arglist[0] == 'tau':
        def covmat(f, df, *args):
            return covfunc(jnp.abs(f[:, jnp.newaxis] - f[jnp.newaxis, :]), *args)
    else:
        raise ValueError('cov2avg() must take a covariance function with arguments t1, t2 or tau.')

    covmat.__signature__ = inspect.signature(covfunc)
    covmat.type = jax.Array

    return covmat

def makegp_avgcov(psr, prior, epochavgbasis=epochavgbasis, common=[], name='avgcovGP'):
    # assume prior(t1, t2, *args) or prior(tau, *args) returns a covariance matrix
    return makegp_fourier(psr, cov2cov(prior), components=0, T=1.0, fourierbasis=epochavgbasis,
                          common=common, exclude=['t1', 't2', 'tau'], name=name)

def makecommongp_avgcov(psrs, prior, epochavgbasis=epochavgbasis, common=[], vector=False, name='avgcovCommonGP'):
    return makecommongp_fourier(psr, cov2cov(prior), components=0, T=1.0, fourierbasis=epochavgbasis,
                                common=common, exclude=['t1', 't2', 'tau'], name=name)

def makeglobalgp_avgcov(psrs, prior, epochavgbasis=epochavgbasis, common=[], vector=False, name='avgcovCommonGP'):
    return makeglobalgp_fourier(psr, cov2cov(prior), components=0, T=1.0, fourierbasis=epochavgbasis,
                                exclude=['t1', 't2', 'tau'], name=name)


# time-interpolated covariance matrix from FFT

def timeinterpbasis(psr, components, T=None, start_time=None):
    if start_time is None:
        start_time = np.min(psr.toas)
    else:
        if start_time > np.min(psr.toas):
            raise ValueError('Coarse time basis start must be earlier than earliest TOA.')

    if T is None:
        T = getspan(psr)

    t_fine = psr.toas
    t_coarse = np.linspace(start_time, start_time + T, components)
    dt_coarse = t_coarse[1] - t_coarse[0]

    idx = np.arange(len(t_fine))
    idy = np.searchsorted(t_coarse, t_fine)
    idy[idy == 0] = 1

    Bmat = np.zeros((len(t_fine), len(t_coarse)), 'd')

    Bmat[idx, idy] = (t_fine - t_coarse[idy - 1]) / dt_coarse
    Bmat[idx, idy - 1] = (t_coarse[idy] - t_fine) / dt_coarse

    return t_coarse, dt_coarse, Bmat

def make_timeinterpbasis(start_time=None, order=1):
    def timeinterpbasis(psr, components, T=None):
        t0 = start_time if start_time is not None else np.min(psr.toas)
        if t0 > np.min(psr.toas):
            raise ValueError('Coarse time basis start must be earlier than earliest TOA.')

        if T is None:
            T = getspan(psr)

        t_fine = psr.toas
        t_coarse = np.linspace(t0, t0 + T, components)
        dt_coarse = t_coarse[1] - t_coarse[0]

        Bmat = si.interp1d(t_coarse, np.identity(components), kind=order)(t_fine).T

        return t_coarse, dt_coarse, Bmat

    return timeinterpbasis

def make_timeinterpbasis_dm(start_time=None, order=1, fref=1400.0):
    """Build a DM time-interpolation basis (fixed chromatic index alpha = 2).

    Time-domain analogue of :func:`make_fourierbasis_dm` used by the FFT-covariance
    GPs: it scales the achromatic :func:`make_timeinterpbasis` basis by the
    cold-plasma dispersion factor ``(fref / psr.freqs) ** 2``. Used by
    :func:`makegp_fftcov_dm`.
    """
    timeinterpbasis_achrom = make_timeinterpbasis(start_time=start_time, order=order)

    def timeinterpbasis_dm(psr, nmodes, T=None):
        t_coarse, dt_coarse, Bmat = timeinterpbasis_achrom(psr, nmodes, T=T)
        scale = (fref / psr.freqs) ** 2
        return t_coarse, dt_coarse, scale[:, None] * Bmat

    return timeinterpbasis_dm

def make_timeinterpbasis_chromatic(start_time=None, order=1, fref=1400.0):
    """Build a chromatic time-interpolation basis with a variable chromatic index.

    Time-domain analogue of :func:`fourierbasis_chrom` used by the FFT-covariance
    GPs. The returned basis yields a callable ``Bmat_func(alpha)`` that scales the
    achromatic :func:`make_timeinterpbasis` basis by ``(fref / psr.freqs) ** alpha``,
    with ``alpha`` a free parameter. Used by :func:`makegp_fftcov_chrom`.
    """
    timeinterpbasis_achrom = make_timeinterpbasis(start_time=start_time, order=order)

    def timeinterpbasis_chrom(psr, nmodes, T=None):
        t_coarse, dt_coarse, Bmat = timeinterpbasis_achrom(psr, nmodes, T=T)
        scale = (fref / psr.freqs)
        def Bmat_func(alpha):
            return (scale[:, None]**alpha) * Bmat
        return t_coarse, dt_coarse, Bmat_func

    return timeinterpbasis_chrom

def make_dmtimeinterpbasis(alpha=2.0, tndm=False, start_time=None, order=1):
    warnings.warn("make_dmtimeinterpbasis is deprecated; use make_timeinterpbasis_dm "
                  "(alpha=2 DM) or make_timeinterpbasis_chromatic (variable alpha) instead.",
                  DeprecationWarning, stacklevel=2)
    basis = make_timeinterpbasis(start_time, order)

    def dmbasis(psr, components, T=None, fref=1400.0):
        t_coarse, dt_coarse, Bmat = basis(psr, components, T=T)

        if tndm:
            Dm = (fref / psr.freqs) ** alpha * np.sqrt(12.0) * np.pi / 1400.0 / 1400.0 / 2.41e-4
        else:
            Dm = (fref / psr.freqs) ** alpha

        return t_coarse, dt_coarse, Bmat * Dm[:, None]

    return dmbasis

def psd2cov(psdfunc, components, T, oversample=4, fmax_factor=1, cutoff=4):
    if not (isinstance(oversample, int) and isinstance(fmax_factor, int)):
        raise ValueError('psd2cov: oversample and fmax_factor must be integers.')

    if components % 2 == 0:
        raise ValueError('psd2cov: number of components must be odd.')
        
    if cutoff is not None and not isinstance(cutoff, int):
        raise ValueError('psd2cov: cutoff must be None or an integer.')

    if isinstance(cutoff, int) and cutoff > oversample:
        raise ValueError('psd2cov: cutoff must be <= oversample.')

    scaled_components = (components - 1) * fmax_factor + 1
    n_freqs = int((scaled_components - 1) / 2 * oversample + 1)
    fmax = (scaled_components - 1) / T / 2
    freqs = np.linspace(0, fmax, n_freqs)
    df = 1 / T / oversample

    if cutoff is not None:
        i_cutoff = int(np.ceil(oversample / cutoff))
        fs = utils.jnparray(freqs[i_cutoff:])
    else:
        fs = utils.jnparray(freqs)

    def covmat(*args):
        clip_max = 1e4
        clip_min = 1e-18
        psd_hi = jnp.clip(psdfunc(fs, 1.0, *args[2:]), clip_min, clip_max)
        
        if cutoff is not None:
            psd = jnp.concatenate([jnp.full((i_cutoff,), psd_hi[0], dtype=psd_hi.dtype), psd_hi])
        else:
            psd = psd_hi

        fullpsd = jnp.concatenate((psd, psd[-2:0:-1]))
        Cfreq = jnp.fft.ifft(fullpsd, norm='backward')
        Ctau = Cfreq.real * len(fullpsd) * df / 2

        return utils.jsp.linalg.toeplitz(Ctau[:scaled_components:fmax_factor])
    covmat.__signature__ = inspect.signature(psdfunc)
    covmat.type = jax.Array

    return covmat

def makegp_fftcov(psr, prior, components, T=None, t0=None, order=1, oversample=4, fmax_factor=1, cutoff=4, fourierbasis=None, common=[], name='fftcovGP', noisedict={}):
    T = getspan(psr) if T is None else T
    return makegp_fourier(psr, psd2cov(prior, components, T, oversample, fmax_factor, cutoff), components, T=T,
                          fourierbasis=(make_timeinterpbasis(start_time=t0, order=order) if fourierbasis is None else fourierbasis),
                          common=common, name=name, noisedict=noisedict)

def makegp_fftcov_dm(psr, prior, components, T=None, t0=None, order=1, oversample=4, fmax_factor=1, cutoff=4, common=[], name='dm_gp', fref=1400.0, noisedict={}):
    """FFT-covariance (time-domain) GP for DM noise (fixed chromatic index alpha = 2).

    DM counterpart of :func:`makegp_fftcov`: the achromatic time-interpolation basis
    is replaced by :func:`make_timeinterpbasis_dm`, scaling each row by the cold-plasma
    dispersion factor ``(fref / psr.freqs) ** 2``. ``prior`` is a power-spectral-density
    function (e.g. :func:`powerlaw`) that is converted to a time-domain covariance via
    :func:`psd2cov`. For a free chromatic index use :func:`makegp_fftcov_chrom`.

    Passing a ``noisedict`` with all the prior hyperparameters (fixed hyperparameter analysis)
    returns a cached :class:`utils.ConstantGP` instead of a :class:`utils.VariableGP`.
    """
    T = getspan(psr) if T is None else T
    return makegp_fourier(psr, psd2cov(prior, components, T, oversample, fmax_factor, cutoff),
                          components, T=T, fourierbasis=make_timeinterpbasis_dm(start_time=t0, order=order, fref=fref), common=common, name=name, noisedict=noisedict)

def makegp_fftcov_chrom(psr, prior, components, T=None, t0=None, order=1, oversample=4, fmax_factor=1, cutoff=4, common=[], name='chrom_gp', fref=1400.0, noisedict={}):
    """FFT-covariance (time-domain) GP for chromatic noise with a variable index.

    Chromatic counterpart of :func:`makegp_fftcov`: the achromatic time-interpolation
    basis is replaced by :func:`make_timeinterpbasis_chromatic`, scaling each row by
    ``(fref / psr.freqs) ** alpha`` with the chromatic index ``alpha`` a free parameter.
    ``prior`` is a power-spectral-density function (e.g. :func:`powerlaw`) converted to a
    time-domain covariance via :func:`psd2cov`. For the alpha = 2 (DM) case use
    :func:`makegp_fftcov_dm`.

    Passing a ``noisedict`` with all the prior hyperparameters and the chromatic index
    (fixed hyperparameter analysis) returns a cached :class:`utils.ConstantGP` instead of a
    :class:`utils.VariableGP`.
    """
    T = getspan(psr) if T is None else T
    return makegp_fourier(psr, psd2cov(prior, components, T, oversample, fmax_factor, cutoff),
                          components, T=T, fourierbasis=make_timeinterpbasis_chromatic(start_time=t0, order=order, fref=fref), common=common, name=name, noisedict=noisedict)

def makecommongp_fftcov(psrs, prior, components, T, t0=None, order=1, oversample=4, fmax_factor=1, cutoff=4, fourierbasis=None, common=[], vector=False, name='fftcovCommonGP'):
    return makecommongp_fourier(psrs, psd2cov(prior, components, T, oversample, fmax_factor, cutoff), components, T,
                                fourierbasis=(make_timeinterpbasis(start_time=t0, order=order) if fourierbasis is None else fourierbasis),
                                common=common, vector=vector, name=name)

def makeglobalgp_fftcov(psrs, prior, orf, components, T, t0, order=1, oversample=4, fmax_factor=1, cutoff=4, fourierbasis=None, name='fftcovGlobalGP'):
    return makeglobalgp_fourier(psrs, psd2cov(prior, components, T, oversample, fmax_factor, cutoff), orf, components, T,
                                fourierbasis=(make_timeinterpbasis(start_time=t0, order=order) if fourierbasis is None else fourierbasis),
                                name=name)


# time-interpolated covariance matrix from time-domain

def makegp_intcov(psr, prior, components, T=None, timeinterpbasis=timeinterpbasis, common=[], name='intcovGP'):
    T = getspan(psr) if T is None else T
    return makegp_fourier(psr, cov2cov(prior),
                          components, T, fourierbasis=timeinterpbasis, common=common, exclude=['t1', 't2', 'tau'], name=name)

def makecommongp_intcov(psr, prior, components, T, timeinterpbasis=timeinterpbasis, common=[], name='intcovCommonGP'):
    return makecommongp_fourier(psr, cov2cov(prior),
                                components, T, fourierbasis=timeinterpbasis, common=common, exclude=['t1', 't2', 'tau'], name=name)

def makeglobalgp_intcov(psr, prior, orf, components, T, timeinterpbasis=timeinterpbasis, common=[], name='intcovGlobalGP'):
    return makeglobalgp_fourier(psr, cov2cov(prior), orf,
                                components, T, fourierbasis=timeinterpbasis, exclude=['t1', 't2', 'tau'], name=name)


# log-space PSD constants (computed once at module load)
_LOG10_FYR  = _math.log10(const.fyr)
_LOG10_NORM = -_math.log10(12.0) - 2.0 * _math.log10(_math.pi)
_LN10       = _math.log(10.0)
_KAPPA      = 0.1  # fixed transition smoothness of the broken power-law model form


# single power laws

def make_powerlaw(*, gamma=None, scale=1.0, low_clip=-18.0, high_clip=-9.0):
    r"""Power-law PSD factory.

    Returns a function evaluating

    .. math::

        \Phi(f) = \frac{A^2}{12\pi^2}\, f_{\rm yr}^{\gamma-3}\, f^{-\gamma}\, \Delta f

    where :math:`A = 10^{\log_{10}A}`.  Evaluated in log-space; output
    clipped to :math:`[10^{\rm low\_clip},\, 10^{\rm high\_clip}]` s\ :sup:`2`.

    Parameters
    ----------
    gamma : float or None
        Fixed spectral index.  If None (default), ``gamma`` is a sampled
        parameter of the returned function.
    scale : float
        Multiplies :math:`\Phi` by ``scale**2``.
    low_clip : float
        Log10 floor of output in s\ :sup:`2` (default -18).
    high_clip : float
        Log10 ceiling of output in s\ :sup:`2` (default -9).

    Returns
    -------
    callable
        ``powerlaw(f, df, log10_A[, gamma])``
    """
    _s2 = 2.0 * _math.log10(scale)

    if gamma is None:
        def powerlaw(f, df, log10_A, gamma):
            log10_phi = (2.0 * log10_A + (gamma - 3.0) * _LOG10_FYR
                         - gamma * jnp.log10(f) + jnp.log10(df) + _LOG10_NORM + _s2)
            return utils.to_working(10.0 ** jnp.clip(log10_phi, low_clip, high_clip))
    else:
        _g = float(gamma)
        _g_term = (_g - 3.0) * _LOG10_FYR
        def powerlaw(f, df, log10_A):
            log10_phi = (2.0 * log10_A + _g_term
                         - _g * jnp.log10(f) + jnp.log10(df) + _LOG10_NORM + _s2)
            return utils.to_working(10.0 ** jnp.clip(log10_phi, low_clip, high_clip))

    return diagonal_fourier_covariance(powerlaw)


powerlaw = make_powerlaw()


def powerlaw_cutoff(f, df, log10_A, gamma, Nfreq_cutoff, *, tau=1.0):
    if tau <= 0:
        raise ValueError('powerlaw_cutoff: tau must be > 0.')
    mode_index = (jnp.arange(f.shape[0], dtype=jnp.float64) // 2) + 1.0
    gate = jax.nn.sigmoid((Nfreq_cutoff - mode_index + 0.5) / tau)
    return powerlaw(f, df, log10_A, gamma) * gate + 1e-30 # regularization (power, s^2)


def make_brokenpowerlaw(*, gamma=None, scale=1.0, low_clip=-18.0, high_clip=-9.0):
    r"""Broken power-law PSD factory.

    Returns a function evaluating

    .. math::

        \Phi(f) = \frac{A^2}{12\pi^2}\, f_{\rm yr}^{\gamma-3}\, f^{-\gamma}
                  \left(1 + \left(\frac{f}{f_b}\right)^{1/\kappa}\right)^{\kappa\gamma}
                  \Delta f

    where :math:`f_b = 10^{\log_{10}f_b}` and :math:`\kappa = 0.1`.
    The broken factor is computed via ``logaddexp`` to avoid float32 overflow.
    Output clipped to :math:`[10^{\rm low\_clip},\, 10^{\rm high\_clip}]` s\ :sup:`2`.

    Parameters
    ----------
    gamma : float or None
        Fixed spectral index.  If None (default), ``gamma`` is sampled.
    scale : float
        Multiplies :math:`\Phi` by ``scale**2``.
    low_clip : float
        Log10 floor in s\ :sup:`2` (default -18).
    high_clip : float
        Log10 ceiling in s\ :sup:`2` (default -9).

    Returns
    -------
    callable
        ``brokenpowerlaw(f, df, log10_A[, gamma], log10_fb)``
    """
    _s2 = 2.0 * _math.log10(scale)

    if gamma is None:
        def brokenpowerlaw(f, df, log10_A, gamma, log10_fb):
            z = (jnp.log(f) - log10_fb * _LN10) / _KAPPA
            log10_phi = (2.0 * log10_A + (gamma - 3.0) * _LOG10_FYR
                         - gamma * jnp.log10(f) + jnp.log10(df) + _LOG10_NORM
                         + _KAPPA * gamma * jnp.logaddexp(0.0, z) / _LN10 + _s2)
            return utils.to_working(10.0 ** jnp.clip(log10_phi, low_clip, high_clip))
    else:
        _g = float(gamma)
        _g_term = (_g - 3.0) * _LOG10_FYR
        _kg = _KAPPA * _g
        def brokenpowerlaw(f, df, log10_A, log10_fb):
            z = (jnp.log(f) - log10_fb * _LN10) / _KAPPA
            log10_phi = (2.0 * log10_A + _g_term
                         - _g * jnp.log10(f) + jnp.log10(df) + _LOG10_NORM
                         + _kg * jnp.logaddexp(0.0, z) / _LN10 + _s2)
            return utils.to_working(10.0 ** jnp.clip(log10_phi, low_clip, high_clip))

    return diagonal_fourier_covariance(brokenpowerlaw)


brokenpowerlaw = make_brokenpowerlaw()


def make_freespectrum(*, scale=1.0, low_clip=-18.0, high_clip=-9.0):
    r"""Free-spectrum PSD factory.

    Returns a function evaluating

    .. math::

        \Phi_i = 10^{2\rho_i}

    repeated for sine/cosine pairs.  Output clipped to
    :math:`[10^{\rm low\_clip},\, 10^{\rm high\_clip}]` s\ :sup:`2`.

    Parameters
    ----------
    scale : float
        Multiplies :math:`\Phi` by ``scale**2``.
    low_clip : float
        Log10 floor in s\ :sup:`2` (default -18).
    high_clip : float
        Log10 ceiling in s\ :sup:`2` (default -9).

    Returns
    -------
    callable
        ``freespectrum(f, df, log10_rho)``
    """
    _s2 = 2.0 * _math.log10(scale)

    def freespectrum(f, df, log10_rho: typing.Sequence):
        log10_phi = 2.0 * log10_rho + _s2
        return utils.to_working(jnp.repeat(10.0 ** jnp.clip(log10_phi, low_clip, high_clip), 2))

    return diagonal_fourier_covariance(freespectrum)


freespectrum = make_freespectrum()


def make_combined_crn(components, irn_psd, crn_psd, crn_prefix: typing.Optional[str] = 'crn_'):
    """
    Combine an intrinsic red noise PSD and a common red noise PSD into a
    single PSD function that shares the same Fourier basis.

    The intrinsic red noise PSD is evaluated over the full frequency basis,
    while the common red noise PSD is added only to the first
    ``2 * components`` frequency bins (sine and cosine for each component).

    Parameters
    ----------
    components : int
        Number of shared Fourier frequency components used by the CRN model.
        This determines how many low-frequency bins of the intrinsic basis
        receive the CRN contribution (specifically, the first
        ``2 * components`` entries, corresponding to sine/cosine pairs).
        This is *not* the same as the ``components`` argument passed to
        ``makegp_fourier`` — that controls the total number of Fourier
        components in the basis for the GP (and may be larger, since the
        intrinsic noise can extend to higher frequencies than the CRN).
    irn_psd : callable
        PSD function for the intrinsic red noise. Must accept ``(f, df, ...)``
        and return a PSD array over the full basis.
    crn_psd : callable
        PSD function for the common red noise. Must accept ``(f, df, ...)``
        and return a PSD array. Will only be called on the first
        ``2 * components`` frequency bins.
    crn_prefix : str or None
        Prefix applied to CRN parameter names that overlap with IRN names.
        For example, if both PSDs have ``log10_A`` and ``crn_prefix='crn_'``,
        the combined function will have ``log10_A`` (IRN) and
        ``crn_log10_A`` (CRN) as separate parameters.
        If None, overlapping names are shared (both PSDs receive the same
        value), which is valid when you intentionally want tied parameters.

    Returns
    -------
    combined : callable
        A PSD function whose signature is the union of ``irn_psd`` and
        ``crn_psd`` signatures (with CRN overlaps prefixed). Compatible
        with ``makegp_fourier``: argument names are inspectable via
        ``getfullargspec``, and ``typing.Sequence`` annotations are
        preserved for parameter expansion.
    crn_params : list of str
        The parameter names (as they appear in ``combined``'s signature)
        that belong to the CRN PSD. Pass these directly as the ``common``
        argument to ``makegp_fourier`` or ``makecommongp_fourier`` so that
        the CRN parameters are shared across pulsars rather than given
        per-pulsar names.

        Example::

            combined, crn_params = make_combined_crn(14, ds.powerlaw, ds.powerlaw)
            gp = makegp_fourier(psr, combined, components=30, common=crn_params)
    """
    irn_spec = inspect.getfullargspec(irn_psd)
    crn_spec = inspect.getfullargspec(crn_psd)

    shared = {'f', 'df'}
    irn_names = [a for a in irn_spec.args if a not in shared]
    crn_names = [a for a in crn_spec.args if a not in shared]

    # Rename overlapping CRN params
    irn_set = set(irn_names)
    crn_rename = {}  # original_name -> merged_name
    for a in crn_names:
        if a in irn_set and crn_prefix is not None:
            crn_rename[a] = crn_prefix + a
        else:
            crn_rename[a] = a

    # Build merged argument list: f, df, irn params, then (renamed) crn params
    merged_args = ['f', 'df']
    seen = set(shared)
    for arg in irn_names:
        if arg not in seen:
            merged_args.append(arg)
            seen.add(arg)
    for arg in crn_names:
        renamed = crn_rename[arg]
        if renamed not in seen:
            merged_args.append(renamed)
            seen.add(renamed)

    # Merge annotations (applying rename to CRN annotations)
    annotations = {}
    if irn_spec.annotations:
        annotations.update({k: v for k, v in irn_spec.annotations.items()
                            if k not in shared})
    if crn_spec.annotations:
        for k, v in crn_spec.annotations.items():
            if k not in shared:
                annotations[crn_rename.get(k, k)] = v

    def _impl(f, df, kw):
        irn_kw = {k: kw[k] for k in irn_names}
        crn_kw = {k: kw[crn_rename[k]] for k in crn_names}
        if utils.jnp == jnp:
            phi = irn_psd(f, df, **irn_kw)
            phi = phi.at[:2 * components].add(
                crn_psd(f[:2 * components], df[:2 * components], **crn_kw)
            )
        else:
            phi = irn_psd(f, df, **irn_kw)
            phi[:2 * components] += crn_psd(
                f[:2 * components], df[:2 * components], **crn_kw
            )
        return phi

    # Dynamically build a function with the correct inspectable signature
    param_args = merged_args[2:]
    args_str = ', '.join(merged_args)
    kwargs_dict = '{' + ', '.join(f"'{a}': {a}" for a in param_args) + '}'
    func_code = f"def combined({args_str}): return _impl(f, df, {kwargs_dict})"
    ns = {'_impl': _impl}
    exec(func_code, ns)
    combined = ns['combined']
    combined.__annotations__ = annotations
    if all(getattr(psd, 'fourier_covariance', None) == 'diagonal' for psd in (irn_psd, crn_psd)):
        diagonal_fourier_covariance(combined)

    # Deduplicated list of CRN param names as they appear in the combined signature
    crn_params = list(dict.fromkeys(crn_rename[k] for k in crn_names))

    return combined, crn_params



# combined red_noise + crn

def makepowerlaw_crn(components, crn_gamma='variable', *, scale=1.0, low_clip=-18.0, high_clip=-9.0):
    r"""Combined IRN + CRN power-law PSD factory.

    Returns a function evaluating

    .. math::

        \Phi(f) = \Phi_{\rm pl}(f;\, A, \gamma)
                  + \Phi_{\rm pl}(f_{1:2N_c};\, A_{\rm crn}, \gamma_{\rm crn})

    where :math:`N_c` = ``components`` and both terms use the standard
    power-law form.

    Parameters
    ----------
    components : int
        Number of CRN Fourier components; CRN is added to the first
        ``2 * components`` frequency bins.
    crn_gamma : float, 'variable', or None
        Fixed CRN spectral index.  ``'variable'`` or ``None`` makes it a
        sampled parameter of the returned function.
    scale : float
        Multiplies :math:`\Phi` by ``scale**2`` for both components.
    low_clip : float
        Log10 floor in s\ :sup:`2` (default -18).
    high_clip : float
        Log10 ceiling in s\ :sup:`2` (default -9).

    Returns
    -------
    callable
        ``powerlaw_crn(f, df, log10_A, gamma, crn_log10_A[, crn_gamma])``
    """
    _s2 = 2.0 * _math.log10(scale)

    if utils.jnp == jnp:
        def powerlaw_crn(f, df, log10_A, gamma, crn_log10_A, crn_gamma):
            log10_phi = (2.0 * log10_A + (gamma - 3.0) * _LOG10_FYR
                         - gamma * jnp.log10(f) + jnp.log10(df) + _LOG10_NORM + _s2)
            phi = 10.0 ** jnp.clip(log10_phi, low_clip, high_clip)
            log10_crn = (2.0 * crn_log10_A + (crn_gamma - 3.0) * _LOG10_FYR
                         - crn_gamma * jnp.log10(f[:2*components])
                         + jnp.log10(df[:2*components]) + _LOG10_NORM + _s2)
            return utils.to_working(phi.at[:2*components].add(10.0 ** jnp.clip(log10_crn, low_clip, high_clip)))
    elif utils.jnp == np:
        def powerlaw_crn(f, df, log10_A, gamma, crn_log10_A, crn_gamma):
            phi = (10.0**(2.0 * log10_A)) / 12.0 / np.pi**2 * const.fyr ** (gamma - 3.0) * f ** (-gamma) * df
            phi[:2*components] += ((10.0**(2.0 * crn_log10_A)) / 12.0 / np.pi**2 *
                                   const.fyr ** (crn_gamma - 3.0) * f[:2*components] ** (-crn_gamma) * df[:2*components])
            return phi

    if crn_gamma not in ('variable', None):
        return diagonal_fourier_covariance(utils.partial(powerlaw_crn, crn_gamma=crn_gamma))
    else:
        return diagonal_fourier_covariance(powerlaw_crn)


def make_powerlaw_brokencrn(*, scale=1.0, low_clip=-18.0, high_clip=-9.0):
    r"""IRN power-law + CRN broken power-law PSD factory.

    Returns a function evaluating

    .. math::

        \Phi(f) = \Phi_{\rm pl}(f;\, A, \gamma)
                  + \Phi_{\rm bpl}(f;\, A_{\rm crn}, \gamma_{\rm crn}, f_{b,{\rm crn}})

    Clip applied per-component before summing.

    Parameters
    ----------
    scale : float
        Multiplies :math:`\Phi` by ``scale**2`` for both components.
    low_clip : float
        Log10 floor in s\ :sup:`2` (default -18).
    high_clip : float
        Log10 ceiling in s\ :sup:`2` (default -9).

    Returns
    -------
    callable
        ``powerlaw_brokencrn(f, df, log10_A, gamma, crn_log10_A, crn_gamma, crn_log10_fb)``
    """
    _s2 = 2.0 * _math.log10(scale)

    def powerlaw_brokencrn(f, df, log10_A, gamma, crn_log10_A, crn_gamma, crn_log10_fb):
        log10_irn = (2.0 * log10_A + (gamma - 3.0) * _LOG10_FYR
                     - gamma * jnp.log10(f) + jnp.log10(df) + _LOG10_NORM + _s2)
        z_crn = (jnp.log(f) - crn_log10_fb * _LN10) / _KAPPA
        log10_crn = (2.0 * crn_log10_A + (crn_gamma - 3.0) * _LOG10_FYR
                     - crn_gamma * jnp.log10(f) + jnp.log10(df) + _LOG10_NORM
                     + _KAPPA * crn_gamma * jnp.logaddexp(0.0, z_crn) / _LN10 + _s2)
        return utils.to_working(10.0 ** jnp.clip(log10_irn, low_clip, high_clip)
                                + 10.0 ** jnp.clip(log10_crn, low_clip, high_clip))

    return diagonal_fourier_covariance(powerlaw_brokencrn)


powerlaw_brokencrn = make_powerlaw_brokencrn()


def make_brokenpowerlaw_brokencrn(*, scale=1.0, low_clip=-18.0, high_clip=-9.0):
    r"""IRN broken power-law + CRN broken power-law PSD factory.

    Returns a function evaluating

    .. math::

        \Phi(f) = \Phi_{\rm bpl}(f;\, A, \gamma, f_b)
                  + \Phi_{\rm bpl}(f;\, A_{\rm crn}, \gamma_{\rm crn}, f_{b,{\rm crn}})

    Clip applied per-component before summing.

    Parameters
    ----------
    scale : float
        Multiplies :math:`\Phi` by ``scale**2`` for both components.
    low_clip : float
        Log10 floor in s\ :sup:`2` (default -18).
    high_clip : float
        Log10 ceiling in s\ :sup:`2` (default -9).

    Returns
    -------
    callable
        ``brokenpowerlaw_brokencrn(f, df, log10_A, gamma, log10_fb, crn_log10_A, crn_gamma, crn_log10_fb)``
    """
    _s2 = 2.0 * _math.log10(scale)

    def brokenpowerlaw_brokencrn(f, df, log10_A, gamma, log10_fb,
                                 crn_log10_A, crn_gamma, crn_log10_fb):
        z_irn = (jnp.log(f) - log10_fb * _LN10) / _KAPPA
        log10_irn = (2.0 * log10_A + (gamma - 3.0) * _LOG10_FYR
                     - gamma * jnp.log10(f) + jnp.log10(df) + _LOG10_NORM
                     + _KAPPA * gamma * jnp.logaddexp(0.0, z_irn) / _LN10 + _s2)
        z_crn = (jnp.log(f) - crn_log10_fb * _LN10) / _KAPPA
        log10_crn = (2.0 * crn_log10_A + (crn_gamma - 3.0) * _LOG10_FYR
                     - crn_gamma * jnp.log10(f) + jnp.log10(df) + _LOG10_NORM
                     + _KAPPA * crn_gamma * jnp.logaddexp(0.0, z_crn) / _LN10 + _s2)
        return utils.to_working(10.0 ** jnp.clip(log10_irn, low_clip, high_clip)
                                + 10.0 ** jnp.clip(log10_crn, low_clip, high_clip))

    return diagonal_fourier_covariance(brokenpowerlaw_brokencrn)


brokenpowerlaw_brokencrn = make_brokenpowerlaw_brokencrn()


def makefreespectrum_crn(components, *, scale=1.0, low_clip=-18.0, high_clip=-9.0):
    r"""Combined IRN + CRN free-spectrum PSD factory.

    Returns a function evaluating

    .. math::

        \Phi(f) = \Phi_{\rm fs}(f;\, \boldsymbol{\rho})
                  + \Phi_{\rm fs}(f_{1:2N_c};\, \boldsymbol{\rho}_{\rm crn})

    where :math:`N_c` = ``components``.

    Parameters
    ----------
    components : int
        Number of CRN components; CRN added to first ``2 * components`` bins.
    scale : float
        Multiplies :math:`\Phi` by ``scale**2`` for both components.
    low_clip : float
        Log10 floor in s\ :sup:`2` (default -18).
    high_clip : float
        Log10 ceiling in s\ :sup:`2` (default -9).

    Returns
    -------
    callable
        ``freespectrum_crn(f, df, log10_rho, crn_log10_rho)``
    """
    _s2 = 2.0 * _math.log10(scale)

    if utils.jnp == jnp:
        def freespectrum_crn(f, df, log10_rho: typing.Sequence, crn_log10_rho: typing.Sequence):
            phi = jnp.repeat(10.0 ** jnp.clip(2.0 * log10_rho + _s2, low_clip, high_clip), 2)
            crn = jnp.repeat(10.0 ** jnp.clip(2.0 * crn_log10_rho + _s2, low_clip, high_clip), 2)
            return utils.to_working(phi.at[:2*components].add(crn))
    elif utils.jnp == np:
        def freespectrum_crn(f, df, log10_rho: typing.Sequence, crn_log10_rho: typing.Sequence):
            phi = np.repeat(10.0**(2.0 * log10_rho), 2)
            phi[:2*components] += np.repeat(10.0**(2.0 * crn_log10_rho), 2)
            return phi

    return diagonal_fourier_covariance(freespectrum_crn)


# ORFs: OK as numpy functions

def uncorrelated_orf(pos1, pos2):
    return 1.0 if np.all(pos1 == pos2) else 0.0

def hd_orf(pos1, pos2):
    if np.all(pos1 == pos2):
        return 1.0
    else:
        omc2 = (1.0 - np.dot(pos1, pos2)) / 2.0
        return 1.5 * omc2 * np.log(omc2) - 0.25 * omc2 + 0.5

def monopole_orf(pos1, pos2):
    if np.all(pos1 == pos2):
        # conditioning trick from enterprise
        return 1.0 + 1.0e-6
    else:
        return 1.0

def dipole_orf(pos1, pos2):
    if np.all(pos1 == pos2):
        return 1.0 + 1.0e-6
    else:
        return np.dot(pos1, pos2)


def makedelay(psr, delay, components=None, common=[], name='delay'):
    argspec = inspect.getfullargspec(delay)
    args = argspec.args + [arg for arg in argspec.kwonlyargs if arg not in argspec.kwonlydefaults]

    argmap = {arg: (arg if arg in common else f'{name}_{arg}' if f'{name}_{arg}' in common else f'{psr.name}_{name}_{arg}') +
                   (f'({components})' if (argspec.annotations.get(arg) == typing.Sequence and components is not None) else '')
              for arg in args if not hasattr(psr, arg)}

    psrpars = {arg: utils.jnparray(getattr(psr, arg)) for arg in args if hasattr(psr, arg)}

    def delayfunc(params):
        return delay(**psrpars, **{arg: params[argname] for arg,argname in argmap.items()})
    delayfunc.params = sorted(argmap.values())
    delayfunc.name = name

    return delayfunc

# use with makedelay to set residuals dynamically from arrays
def getresiduals(y):
    return -y


def make_extsignal_fourier(psrs, coefffunc, components, T=None, common=[],
                           name='extsignal'):
    """Build a deterministic signal carried on its OWN Fourier basis.

    Returns a ``utils.ExtSignal`` for use as ``ArrayLikelihood(extsignals=[...])``.
    Unlike a GP it has no prior: its Fourier coefficients are a deterministic
    function of a few physical parameters (``coefffunc``). The likelihood folds
    it in via cross-terms with the GP basis -- see
    ``VectorWoodburyKernel_varP.make_kernelproduct_gpcomponent``.

    Parameters
    ----------
    psrs : list of `discover.Pulsar` objects
        Same order as the ArrayLikelihood's pulsar list.
    coefffunc : callable
        Per-pulsar map from physical parameters to a length-``2*components``
        Fourier-coefficient vector. Its first two positional arguments must be
        ``f, df`` (bound here to the basis); any argument that is a pulsar
        attribute (``pos``, ``mintoa``, ...) is bound from the pulsar; the rest
        become sampled parameters. Example: ``deterministic.makefourier_binary()``.
        If they are in `common` then they are common to the array. Otherwise one parameter
        per pulsar is created.
    components : int
        Number of frequency bins for this signal's basis.
    T : float, optional
        Total baseline time (in seconds) for the Fourier basis (default: per-pulsar span).
    common : list of str
        Parameter names shared across pulsars (e.g. CW earth-term parameters).
    name : str
        Parameter-name prefix and ExtSignal name.
    """
    fs, dfs, Fs = [], [], []
    for psr in psrs:
        f, df, fmat = fourierbasis(psr, components, T)
        fs.append(np.asarray(f))
        dfs.append(np.asarray(df))
        # keep Fs host-side: TOA-scale, only consumed by host-side trace-time
        # collapse in make_kernelproduct_gpcomponent.
        Fs.append(np.asarray(fmat))
    f_arr = utils.jnparray(np.stack(fs))      # (npsr, 2*components)
    df_arr = utils.jnparray(np.stack(dfs))

    # inspect coefffunc: arguments after the leading f, df
    argspec = inspect.getfullargspec(coefffunc)
    args = argspec.args + [a for a in argspec.kwonlyargs
                           if a not in (argspec.kwonlydefaults or {})]
    sig_args = [a for a in args if a not in ('f', 'df')]

    is_attr = {a: hasattr(psrs[0], a) for a in sig_args}
    is_common = {a: (not is_attr[a]) and (a in common or f'{name}_{a}' in common)
                 for a in sig_args}

    def pname(psr, a):
        if a in common:
            return a
        if f'{name}_{a}' in common:
            return f'{name}_{a}'
        return f'{psr.name}_{name}_{a}'

    attr_arr = {a: utils.jnparray(np.stack([np.asarray(getattr(p, a))
                                             for p in psrs]))
                for a in sig_args if is_attr[a]}

    in_axes = (0, 0) + tuple(None if is_common[a] else 0 for a in sig_args)
    vfunc = jax.vmap(coefffunc, in_axes=in_axes)

    params_list = sorted(set(
        [pname(psrs[0], a) for a in sig_args if is_common[a]] +
        [pname(p, a) for p in psrs for a in sig_args
         if not is_attr[a] and not is_common[a]]))

    def coeffs(params):
        callargs = [f_arr, df_arr]
        for a in sig_args:
            if is_attr[a]:
                callargs.append(attr_arr[a])
            elif is_common[a]:
                callargs.append(params[pname(psrs[0], a)])
            else:
                callargs.append(utils.jnparray(
                    [params[pname(p, a)] for p in psrs]))
        return vfunc(*callargs)                 # (npsr, 2*components)
    coeffs.params = params_list

    return utils.ExtSignal(Fs, coeffs, name=name)


# Measurement-noise constructors live in measurement_noise.py (collapsed form);
# re-exported here so `signals.makenoise_measurement` / `ds.makenoise_measurement`
# resolve. Import at module end to avoid a circular import (measurement_noise
# imports signals for `makegp_ecorr` / `selection_backend_flags`).
from .measurement_noise import makenoise_measurement, makenoise_measurement_simple  # noqa: E402
