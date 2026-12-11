"""
Diagnostic plots of the mocks.

    plot_pdf : one-point PDF per bin, mocks vs the sim (kappa_lp_pix). Question: do the mocks have the
               PDF of the sim?
    plot_cls : all auto / cross C_ell, mocks vs their TARGET (the theory C_ell that was Gaussianized, times
               the pixel window squared). Question: do the mocks have the C_ell they were built for?
               Whether the theory matches the sims is a separate question (theory_cl_vs_sims.ipynb).
               The window is the empirical effective one (pixelization + the sims' aliasing from ell' > 3 Nside).

    k_mocks = np.array([mocks.mock(cl_G, params, nside, gen_lmax, l_lp, pixwin) for _ in range(20)])
    plot_pdf(kappa_lp, k_mocks, logscale=False, title=..., fname=...)
    plot_cls(k_mocks, cl_NG * pixwin**2, l_lp, title=..., fname=...)
"""
import numpy as np
import healpy as hp
import matplotlib.pyplot as plt

N_HIST         = 100
PCT_LO, PCT_HI = 0.1, 99.9   # kappa range of the PDF plots: these percentiles of the sim map


def get_pdf(m, edges):
    """Histogram density normalised by the total number of pixels (not the in-range ones), same for sim and mocks."""
    return np.histogram(m, bins=edges)[0] / (len(m) * np.diff(edges))


def get_cls(maps, lmax):
    """All auto and cross spectra (n_bins, n_bins, lmax + 1)."""
    n_bins = len(maps)
    alms   = [hp.map2alm(m, lmax=lmax, use_pixel_weights=True) for m in maps]
    cls    = np.zeros((n_bins, n_bins, lmax + 1))
    for i in range(n_bins):
        for j in range(i + 1):
            cls[i, j] = cls[j, i] = hp.alm2cl(alms[i], alms[j])
    return cls


def _finish(fig, fname):
    """Save to fname and close, or show inline if fname is None (notebooks)."""
    if fname is None:
        plt.show()
    else:
        fig.savefig(fname, dpi=150)
        plt.close(fig)


def plot_pdf(kappa_lp, k_mocks, logscale, title, fname=None, label='KaRMMa mocks'):
    """
    Sim vs mocks per bin (4 bins), with a residual panel under each:
    linear y -> (mock - sim) / max(sim);  log y -> (mock - sim) / sim, to see the tails.
    """
    fig = plt.figure(figsize=(11, 9))
    gs  = fig.add_gridspec(5, 2, height_ratios=[3, 1, 0.6, 3, 1], hspace=0.08, wspace=0.25)
    for i in range(len(kappa_lp)):
        r, c   = 3*(i // 2), i % 2
        ax     = fig.add_subplot(gs[r, c])
        ax_res = fig.add_subplot(gs[r+1, c], sharex=ax)

        k_lo, k_hi = np.percentile(kappa_lp[i], [PCT_LO, PCT_HI])
        edges   = np.linspace(k_lo, k_hi, N_HIST + 1)
        centers = 0.5 * (edges[1:] + edges[:-1])

        pdf_sim   = get_pdf(kappa_lp[i], edges)
        pdf_mocks = np.array([get_pdf(k_mocks[n, i], edges) for n in range(len(k_mocks))])
        pdf_mean, pdf_std = pdf_mocks.mean(0), pdf_mocks.std(0)

        l_sim, = ax.plot(centers, pdf_sim, 'k-')
        l_emu, = ax.plot(centers, pdf_mean, 'C3--')
        f_emu  = ax.fill_between(centers, pdf_mean - pdf_std, pdf_mean + pdf_std, color='C3', alpha=0.3)

        if logscale:
            ax.set_yscale('log')
            norm_ = np.where(pdf_sim > 0, pdf_sim, np.nan)
            ax_res.set_ylabel(r'$\Delta P / P$')
            ax_res.set_ylim(-0.3, 0.3)
        else:
            norm_ = pdf_sim.max()
            ax_res.set_ylabel(r'$\Delta P / P_{\rm max}$')
            ax_res.set_ylim(-0.08, 0.08)
        ax_res.plot(centers, (pdf_mean - pdf_sim) / norm_, 'C3-')
        ax_res.fill_between(centers, (pdf_mean - pdf_std - pdf_sim) / norm_, (pdf_mean + pdf_std - pdf_sim) / norm_,
                            color='C3', alpha=0.3)
        ax_res.axhline(0, color='k', lw=0.8)

        ax.set_xlim(k_lo, k_hi)
        ax.set_title(f'bin {i+1}')
        ax.set_ylabel(r'$P(\kappa)$')
        ax_res.set_xlabel(r'$\kappa$')
        ax_res.ticklabel_format(axis='x', style='sci', scilimits=(0, 0), useMathText=True)
        plt.setp(ax.get_xticklabels(), visible=False)
        ax.xaxis.get_offset_text().set_visible(False)

    fig.legend([l_sim, (l_emu, f_emu)], ['Gower St sim', f'{label} (mean $\\pm 1\\sigma$ of {len(k_mocks)})'],
               loc='lower center', ncol=3, fontsize=9, frameon=False)
    fig.suptitle(title)
    fig.subplots_adjust(bottom=0.09, top=0.93)
    _finish(fig, fname)


def band_average(cl, edges):
    """(2 ell + 1)-weighted average of cl (..., n_ell; index = ell) in the bands [edges[k], edges[k+1])."""
    w = 2 * np.arange(cl.shape[-1]) + 1.
    return np.stack([(w[a:b] * cl[..., a:b]).sum(-1) / w[a:b].sum() for a, b in zip(edges[:-1], edges[1:])], -1)


def mocks_vs_target(cl_mocks, cl_target, edges):
    """
    Band-averaged mean C_ell of the mocks over the target, and its error: (std over mocks) / sqrt(N_mocks) / target.
    cl_mocks (N_mocks, n_bins, n_bins, n_ell), cl_target (n_bins, n_bins, >= n_ell).
    """
    cb = band_average(cl_mocks, edges)
    tb = band_average(cl_target[..., :cl_mocks.shape[-1]], edges)
    return cb.mean(0) / tb, cb.std(0, ddof=1) / np.sqrt(len(cl_mocks)) / tb


def plot_cls(k_mocks, cl_target, lmax, title, fname=None, label='KaRMMa mocks'):
    """
    Do the mocks have the C_ell they were built for? Auto / cross corner plot of the mocks' C_ell against the
    target cl_target (the theory C_ell times the pixel window squared, i.e. what was Gaussianized, as it should
    come out after the low-pass to lmax). Ratio panels: mean of the mocks / target in ell bands, error bars =
    error of the mean over the mocks (not the scatter of one mock). Grey band: +-1%.
    Returns the mocks' C_ell (N_mocks, n_bins, n_bins, lmax + 1).
    """
    n_bins   = len(k_mocks[0])
    cl_mocks = np.array([get_cls(k_mocks[n], lmax) for n in range(len(k_mocks))])
    cl_mean  = cl_mocks.mean(0)
    edges    = np.unique(np.round(np.geomspace(2, lmax + 1, 21)).astype(int))
    ell_b    = band_average(np.arange(lmax + 1.), edges)
    ratio, err = mocks_vs_target(cl_mocks, cl_target, edges)

    ells  = np.arange(lmax + 1)
    sel   = ells >= 2
    fig   = plt.figure(figsize=(14, 16))
    outer = fig.add_gridspec(n_bins, n_bins, hspace=0.3, wspace=0.3, top=0.94, bottom=0.05)
    for i in range(n_bins):
        for j in range(i + 1):
            inner = outer[i, j].subgridspec(2, 1, height_ratios=[3, 1.5], hspace=0)
            ax    = fig.add_subplot(inner[0])
            ax_r  = fig.add_subplot(inner[1], sharex=ax)

            l_tgt, = ax.loglog(ells[sel], cl_target[i, j, :lmax + 1][sel], 'k-')
            l_mck, = ax.loglog(ells[sel], cl_mean[i, j, sel], 'C3--', lw=1)
            ax.set_title(f'({i+1},{j+1})', fontsize=10)
            ax.tick_params(labelbottom=False)
            if j == 0:
                ax.set_ylabel(r'$C_\ell$')

            ax_r.axhspan(0.99, 1.01, color='0.88')
            ax_r.axhline(1, color='k', lw=0.8)
            ax_r.errorbar(ell_b, ratio[i, j], err[i, j], fmt='o', ms=3, color='C3')
            ax_r.set_xscale('log')
            ax_r.set_ylim(0.95, 1.05)
            if i == n_bins - 1:
                ax_r.set_xlabel(r'$\ell$')
            if j == 0:
                ax_r.set_ylabel('mocks / target')

    ax_leg = fig.add_subplot(outer[0, 1:])
    ax_leg.axis('off')
    ax_leg.legend([l_tgt, l_mck], ['target: theory $C_\\ell \\times W_\\ell^2$', f'{label} (mean of {len(k_mocks)})'],
                  loc='center', fontsize=12, frameon=False)
    fig.suptitle(title, y=0.975)
    _finish(fig, fname)
    return cl_mocks
