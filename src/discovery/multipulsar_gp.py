"""Multi-pulsar Gaussian-process builders: common and global GPs over a pulsar array.

`signals.py` holds per-pulsar signal pieces -- Fourier and time-interpolation bases,
power-spectral-density priors, single-pulsar GPs. This module holds the builders that
ingest those pieces for every pulsar at once and return GPs that act across the array:

  * common GPs (`makecommongp_*`): the same process in every pulsar, uncorrelated
    between pulsars, for `ArrayLikelihood`;
  * global GPs (`makeglobalgp_*`, `makegp_fourier_allpsr`, `CompoundGlobalGP`): one
    process correlated across pulsars by an overlap reduction function (ORF),
    Phi = sum over terms of Gamma_term (x) Spectrum_term;
  * the standard ORFs (`hd_orf`, `monopole_orf`, `dipole_orf`, `uncorrelated_orf`).

Every public name here is also re-exported from `discovery.signals` and `discovery`,
so `ds.makeglobalgp_fourier` and `signals.hd_orf` keep working.

Notation (array sizes):
  n_psr         number of pulsars
  n_components  number of Fourier frequencies (the `components` argument)
  n_mode        number of basis columns per pulsar, equal to len(freqs): sine and
                cosine counted separately, so 2 * n_components for a Fourier basis
                (for the time-interpolation bases of makeglobalgp_fftcov these are
                time nodes instead)
  n_orf_basis   number of basis elements of a basis-valued ORF (e.g. sky pixels)
  n_term        number of (prior, ORF) terms in the sum

Shapes:
  orf_value  Gamma_term     (n_psr, n_psr)                   scalar ORF
                            (n_psr, n_psr, n_orf_basis)      basis-valued ORF
  spectrum   Spectrum_term  (n_mode,)                        scalar ORF, diagonal in frequency
                            (n_mode, n_mode)                 scalar ORF, frequency-correlated
                            (n_mode, n_orf_basis)            basis-valued ORF, diagonal in frequency
                            (n_mode, n_mode, n_orf_basis)    basis-valued ORF, frequency-correlated
             for a basis-valued ORF the spectrum's last axis is the ORF basis axis
  blocks                    (n_mode, n_psr, n_psr)           blocks[mode] is the (n_psr, n_psr) block
                                                             of Phi at one mode (Phi block-diagonal)
  dense                     (n_mode, n_mode, n_psr, n_psr)   Phi as a four-index array
  phi                       (n_psr * n_mode, n_psr * n_mode)
"""

import inspect
import operator
import re
import typing
from functools import reduce

import numpy as np
import jax
import jax.numpy as jnp

from . import utils
from . import _kernels as kernels
from .structured import SeparableFourierPrior
from .signals import (fourierbasis, epochavgbasis, cov2cov, timeinterpbasis,
                      make_timeinterpbasis, psd2cov)


__all__ = ['makecommongp_fourier', 'makegp_fourier_allpsr', 'makeglobalgp_fourier', 'makegp_fourier_global',
           'CompoundGlobalGP', 'makecommongp_avgcov', 'makeglobalgp_avgcov', 'makecommongp_fftcov',
           'makeglobalgp_fftcov', 'makecommongp_intcov', 'makeglobalgp_intcov',
           'uncorrelated_orf', 'hd_orf', 'monopole_orf', 'dipole_orf']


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
# Notation and array shapes: see the module docstring.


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


def makecommongp_avgcov(psrs, prior, epochavgbasis=epochavgbasis, common=[], vector=False, name='avgcovCommonGP'):
    return makecommongp_fourier(psr, cov2cov(prior), components=0, T=1.0, fourierbasis=epochavgbasis,
                                common=common, exclude=['t1', 't2', 'tau'], name=name)

def makeglobalgp_avgcov(psrs, prior, epochavgbasis=epochavgbasis, common=[], vector=False, name='avgcovCommonGP'):
    return makeglobalgp_fourier(psr, cov2cov(prior), components=0, T=1.0, fourierbasis=epochavgbasis,
                                exclude=['t1', 't2', 'tau'], name=name)


def makecommongp_fftcov(psrs, prior, components, T, t0=None, order=1, oversample=4, fmax_factor=1, cutoff=4, fourierbasis=None, common=[], vector=False, name='fftcovCommonGP'):
    return makecommongp_fourier(psrs, psd2cov(prior, components, T, oversample, fmax_factor, cutoff), components, T,
                                fourierbasis=(make_timeinterpbasis(start_time=t0, order=order) if fourierbasis is None else fourierbasis),
                                common=common, vector=vector, name=name)

def makeglobalgp_fftcov(psrs, prior, orf, components, T, t0, order=1, oversample=4, fmax_factor=1, cutoff=4, fourierbasis=None, name='fftcovGlobalGP'):
    return makeglobalgp_fourier(psrs, psd2cov(prior, components, T, oversample, fmax_factor, cutoff), orf, components, T,
                                fourierbasis=(make_timeinterpbasis(start_time=t0, order=order) if fourierbasis is None else fourierbasis),
                                name=name)


def makecommongp_intcov(psr, prior, components, T, timeinterpbasis=timeinterpbasis, common=[], name='intcovCommonGP'):
    return makecommongp_fourier(psr, cov2cov(prior),
                                components, T, fourierbasis=timeinterpbasis, common=common, exclude=['t1', 't2', 'tau'], name=name)

def makeglobalgp_intcov(psr, prior, orf, components, T, timeinterpbasis=timeinterpbasis, common=[], name='intcovGlobalGP'):
    return makeglobalgp_fourier(psr, cov2cov(prior), orf,
                                components, T, fourierbasis=timeinterpbasis, exclude=['t1', 't2', 'tau'], name=name)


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
