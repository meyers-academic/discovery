# Stand-in pulsar: a negative eigenvalue of $\Sigma_0^{-1} - \phi_0^{-1}$

## 1. Setup (VvH25, arXiv:2412.11894, Eqs. 22–23)

**Step 1.** Summarize a pulsar's red-noise Fourier coefficients $a$ ($n_\text{coeff} = 2\,n_\text{freq} = 60$) as $\mathcal N(a \mid \hat a_0, \Sigma_0)$ under a reference prior $\phi_0 = \phi(\eta_0)$. Here $\phi_0$ is diagonal, with $\eta_0$: $\log_{10}A = -11.1$, $\gamma = 3$.

**Step 2.** For a new spectrum $\rho$:

$$\Sigma^{-1} = \Sigma_0^{-1} + \phi^{-1}(\rho) - \phi_0^{-1}, \qquad \hat a = \Sigma\,\Sigma_0^{-1}\hat a_0 .$$

## 2. The stand-in pulsar (how discovery evaluates Eq. 23)

Define the information the data alone contribute, and the matching "projected data":

$$M = \Sigma_0^{-1} - \phi_0^{-1}, \qquad b_0 = \Sigma_0^{-1}\hat a_0 .$$

An ordinary pulsar has $\Sigma^{-1} = F^T N^{-1} F + \phi^{-1}$ and $b = F^T N^{-1}\delta t$. So we build a fictitious pulsar with $N = \mathbb 1$, $F^T F = M$ and $F^T y = b_0$. It reproduces Eq. 23 exactly, and the marginalized likelihood up to a $\rho$-independent constant. $\phi^{-1}(\rho)$ enters as the usual GP prior, so the stand-in works with all existing code (CURN, HD, mixed with real pulsars).

The construction is $M = U\Lambda U^T$, then $F = \Lambda^{1/2}U^T$ (shape $(n_\text{kept}, n_\text{coeff})$), then $y = \Lambda^{-1/2}U^T b_0$.

Directions with $\lambda \approx 0$ are not constrained by the data, so they are dropped. The code checks that $b_0$ has no component along them. **Taking $\Lambda^{1/2}$ requires $\lambda_i \ge 0$. Eq. 23 itself only requires $M + \phi^{-1}(\rho) > 0$.**

## 3. The error

The run sampled DM and chromatic GPs (150 frequencies each) in step 1, for NG15 pulsars without DMX. On J0437−4715, J0610−2100, J1811−2405, J2124−3358 and J2214+3000 it stops with:

> J2214+3000: Sigma0^-1 - phi0^-1 has a negative eigenvalue (-7.276e+03, largest 6.286e+14) … choose a reference spectrum eta0 with more power.

The current test fails when $\lambda_\text{min} < -10^{-14}\,\lambda_\text{max}$.

## 4. Diagnosis (J2214+3000, our own rerun with $n_\text{sample} = 300$ step-1 NUTS draws)

With the noise $\theta$ sampled, $\Sigma_0 = \mathbb E_k[\Sigma(\theta_k)] + \mathrm{Cov}_k[\hat a(\theta_k)]$ (VvH25 Eq. 19, the law of total covariance).

| $\Sigma_0$ built from | $\lambda_\text{min}(M)$ | $\lambda_\text{max}(M)$ |
|---|---|---|
| one fixed $\theta$ | $+2.1$ | $1.7\times10^{15}$ |
| all draws, $\mathbb E[\Sigma_k]$ only | $+1.9$ | $8.8\times10^{14}$ |
| all draws, $\mathbb E[\Sigma_k] + \mathrm{Cov}[\hat a_k]$ | $-146$ | $7.4\times10^{14}$ |
| same, halves and alternate draws only | $-411,\ -80,\ +1.8,\ -2.4\times10^{4}$ | |

- **The data carry no information along this direction.** Measured against the prior, the failing direction's data-to-prior information ratio is $r = -6\times10^{-9}$; §5 defines $r$. The next least-constrained directions have $r = 3\times10^{-10},\ 3\times10^{-7},\ 1.4\times10^{-6}$, while the best-measured direction has $r = 1.4\times10^{5}$. They load on the lowest frequencies, which the timing model's spin-down absorbs, and on frequencies near index 8. The span is 8.4 yr, so index 8 is $f \approx 1/\text{yr}$. We *infer* this is overlap with the position/proper-motion fit; it has not been checked directly.
- **The sign is sampling noise in $\mathrm{Cov}[\hat a]$.** Splitting the chain changes both the sign of $\lambda_\text{min}$ and the direction it lies along (overlap with $u$ ranges from 0.05 to 1.0). Across the halves and alternate draws, $r_\text{min}$ ranges from $-2\times10^{-6}$ to $+3\times10^{-10}$. Along a direction where $M$ is analytically $\approx 0$, the finite-sample covariance term decides the sign.
- **So, for *these* directions, a louder $\eta_0$ does not help.** It only rescales the near-zero eigenvalue. (A large negative $r$ along a direction the data do constrain is a different matter; see §5.) The test compares against $\lambda_\text{max}$, the best-measured direction, which is the wrong scale.

## 5. Proposed fix, and why clipping is harmless

**What $r$ measures.** Along any direction $u$, the step-1 precision splits into prior and data parts: $u^T\Sigma_0^{-1}u = u^T\phi_0^{-1}u + u^T M u$. The natural directions are those where the ratio of the two is stationary, the generalized eigenproblem

$$M\,u_i = r_i\,\phi_0^{-1}u_i \quad\Longleftrightarrow\quad r_i = \text{eigenvalues of } \phi_0^{1/2} M\, \phi_0^{1/2}.$$

So $r_i$ is the data-to-prior information ratio along $u_i$. The summary's variance there is the prior's, shrunk by $1/(1+r_i)$.
- $r \gg 1$: the data dominate (the normal case).
- $r \approx 0$: the data say nothing and the summary returns the prior.
- $r < 0$: the summary is *broader* than the prior, which should not happen.

This replaces comparing $\lambda_i$ with $\lambda_\text{max}$, which measures one direction against a different, well-measured one. In practice, whiten $M$ by $\phi_0^{1/2}$ before the eigendecomposition in §2.

**The cutoffs are judgment calls, not derived.**
- $10^{-4}$: the sampling noise in $r_\text{min}$ reached $2\times10^{-6}$ on subsets of the chain, so this leaves a factor of about 50 of margin. A direction whose variance the data shrink by less than 0.01% contributes nothing measurable.
- $-10^{-2}$: being 1% broader than the prior is beyond sampling noise at these sample sizes and points to a real inconsistency in step 1.

| condition | meaning | action |
|---|---|---|
| $\lvert r_i\rvert < 10^{-4}$ | unconstrained by the data (J2214's $r = -6\times10^{-9}$ is here) | drop it, as now, and keep the $b_0$ check |
| $-10^{-2} < r_i < -10^{-4}$ | the summary is marginally broader than $\phi_0$ | clip to zero and warn |
| $r_i < -10^{-2}$ | the summary really is broader than $\phi_0$ | stop with an error. Here a louder $\eta_0$ *is* the remedy: each $\Sigma_k \preceq \phi_0$, but $\mathrm{Cov}[\hat a_k]$ can exceed the room $\phi_0 - \mathbb E[\Sigma_k]$, and that room grows with $\phi_0$ along constrained directions (or use more noise samples if the chain is short) |

The effect of dropping the direction was checked over the corners of the prior box, $\log_{10}A \in \{-11,-12,-14\}$ and $\gamma \in \{0,3,5,7\}$:
- $u^T\phi^{-1}u \ge 1.3\times10^{10}$, so the $-146$ is at most a $10^{-8}$ relative change in $\Sigma^{-1}$.
- $\lambda_\text{min}(M + \phi^{-1}) \ge 1.7\times10^{8}$, so Eq. 23 is well posed throughout.
- Dropping $b_0$'s component along $u$ shifts $\log L$ by about $5\times10^{-6}$.

## Open questions

1. Is clipping the right treatment? The alternative is to project out the directions degenerate with the timing model or astrometry before summarizing.
2. **Sufficient-statistics stand-in.** Positivity is needed only because $M$ is written as fake data $F^T F$. The marginalized likelihood needs only $F^T N^{-1}F$ and $F^T N^{-1}\delta t$ (plus normalization). A stand-in that supplies $(M, b_0)$ directly needs only $M + \phi^{-1}(\rho) > 0$: no square root, no dropped directions. The cost is a code path for a "pulsar" defined by those statistics. Keeping $\phi_0$ in the stand-in instead ($F^T F = \Sigma_0^{-1}$, prior precision $\phi^{-1} - \phi_0^{-1}$) breaks for HD: $\Phi^{-1} - \mathrm{blockdiag}(\phi_0^{-1})$ is the precision of no covariance matrix.
