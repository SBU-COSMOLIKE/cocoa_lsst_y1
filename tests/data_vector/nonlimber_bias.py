"""LSST Y1 binding and its real-space clustering window diagnostic."""
import hashlib

import numpy as np

from shared_test_units.nonlimber_bias import (
    BiasStudy,
    check_focused_agreement,
    describe,
    set_figure_style,
)


study = BiasStudy(
    likelihood="lsst_y1.combo_3x2pt",
    survey_name="LSST Y1",
    linear_names=tuple(f"LSST_B1_{i}" for i in range(1, 6)),
    bias_names=tuple(f"LSST_B2_{i}" for i in range(1, 6)),
    dimension=32,
    amplitude=2.1,
    cap=250,
    radial=1,
    fisher_integration=4,
    sizes_getter="compute_data_vector_3x2pt_real_sizes",
)
configuration = study.configuration
model_at_center = study.model_at_center
prediction = study.prediction


def windows_stage(
    u,  # LSST test configuration and model constructor
    ci,  # loaded LSST native interface for this process
    output,  # directory holding this study’s models, predictions and plots
    samples,  # number of logarithmically spaced wavenumber cuts
):
    """Split both clustering observables at k_cut/D(z); save every lens bin.

    A negative cut gives the full result. Each positive cut splits that same
    observable into infrared and ultraviolet contributions. The output axes
    are cutoff, lens bin and either angular bin or multipole.
    """
    from shared_test_units.projection_suites import (
        W_GG_SCALE_CUT_NONLIMBER_RTOL,
        W_GG_SCALE_CUT_PARTITION_RTOL,
    )

    cut = np.geomspace(
        .015,
        4.,
        samples,
    )
    ells = np.array([
        10.,
        100.,
        249.,
        250.,
        500.,
    ])
    tables = {"kcut_h_Mpc": cut, "ells": ells}
    for mode in ("fkem", "svd16"):
        (
            info,
            center,
            _,
        ) = configuration(u, mode)
        (
            model,
            original,
            _,
        ) = model_at_center(
            u=u,
            ci=ci,
            info=info,
            center=center,
        )
        like = model.likelihood[study.likelihood]
        tables["theta_arcmin"] = np.asarray(ci.get_binning_real_space()).ravel()
        if tables["theta_arcmin"].shape != (like.ntheta,):
            raise ValueError("Native angular-bin centers have the wrong shape.")
        direct = np.array(ci.w_gg_tomo()).diagonal(axis1=1, axis2=2).T
        for observable in ("w", "Cl"):
            def window(
                kcut,  # present-day wavenumber cut in h/Mpc, negative to disable
                ir,  # 1 for the infrared part, 0 for the ultraviolet part
            ):
                """Read all lens-bin autos for one side of the physical wavenumber cut."""
                if "w" == observable:
                    return np.array(ci.w_gg_kwindow_tomo(kmax=kcut, keep_ir=ir))
                autos, _ = ci.C_gg_kwindow_tomo_ells(
                    kmax=kcut,
                    keep_ir=ir,
                    ells=ells,
                )
                autos = np.array(autos)
                if autos.shape != (len(study.bias_names), len(ells)):
                    raise ValueError(
                        "Clustering spectra must have one row per lens auto.",
                    )
                return autos
            prefix = mode+"_"+observable
            full = window(-1., 1)
            if "w" == observable:
                relative = np.max(abs(direct-full), axis=1) / np.max(abs(direct), axis=1)
                if not np.all(relative <= W_GG_SCALE_CUT_NONLIMBER_RTOL):
                    raise ValueError(
                        f"The {mode} window-off correlation differs: {relative}",
                    )
            # A C-library error terminates the interpreter. Preserve completed
            # nodes for long comparisons and verify their physics before reuse.
            snapshot = output / (prefix + "_partial.npz")
            digest = hashlib.sha256(describe(info, center).encode()).hexdigest()
            ir, uv = [], []
            if snapshot.exists():
                with np.load(snapshot) as saved:
                    np.testing.assert_array_equal(saved["cut"], cut)
                    np.testing.assert_array_equal(saved["full"], full)
                    if saved["config_sha256"].item() != digest:
                        raise ValueError(f"Stale window inputs in {snapshot}.")
                    ir = list(saved["ir"])
                    uv = list(saved["uv"])
            for index in range(len(ir), len(cut)):
                progress = f"{prefix}: {index+1}/{len(cut)}, kcut={cut[index]:.17g}"
                print(progress + " IR", flush=True)
                ir.append(window(cut[index], 1))
                print(progress + " UV", flush=True)
                uv.append(window(cut[index], 0))
                temporary = snapshot.with_suffix(".tmp.npz")
                np.savez(
                    temporary,
                    cut=cut,
                    full=full,
                    ir=ir,
                    uv=uv,
                    config_sha256=digest,
                )
                temporary.replace(snapshot)
            ir = np.array(ir)
            uv = np.array(uv)
            scale = np.abs(ir) + np.abs(uv)
            if not np.all(np.abs(ir+uv-full) <= W_GG_SCALE_CUT_PARTITION_RTOL*scale):
                raise ValueError(f"Window partition failed for {prefix}.")
            tables[prefix+"_full"] = full
            tables[prefix+"_ir"] = ir
            tables[prefix+"_uv"] = uv
        np.testing.assert_array_equal(
            original,
            prediction(
                model=model,
                ci=ci,
                point=center,
            ),
        )
        model.close()
    np.savez_compressed(output / "clustering_windows.npz", **tables)
    plot_windows(output)


def plot_windows(output):
    """Show the fraction above each scale in the middle lens bin, for both engines."""
    import matplotlib
    import matplotlib.pyplot as plt

    with matplotlib.rc_context(), np.load(output / "clustering_windows.npz") as tables:
        set_figure_style()
        fig, axes = plt.subplots(
            2,
            2,
            figsize=(11., 7.5),
            sharex=True,
            sharey=True,
            layout="constrained",
        )
        theta = tables["theta_arcmin"]
        angles = [int(np.argmin(abs(np.log(theta/t)))) for t in (
            5.,
            30.,
            100.,
        )]
        modes = (("fkem", "FKEM"), ("svd16", "SVD, rank 16"))
        for row, (mode, title) in enumerate(modes):
            for col, observable in enumerate(("Cl", "w")):
                ax = axes[row, col]
                ir = abs(tables[mode+"_"+observable+"_ir"][:, 2, :])
                uv = abs(tables[mode+"_"+observable+"_uv"][:, 2, :])
                fraction = np.divide(
                    uv,
                    ir+uv,
                    out=np.full_like(uv, np.nan),
                    where=0 < ir+uv,
                )
                indices = [
                    0,
                    1,
                    2,
                ] if 0 == col else angles
                for (
                    index,
                    color,
                    line,
                ) in zip(
                    indices,
                    (
                        "#0072B2",
                        "#E69F00",
                        "#CC79A7",
                    ),
                    (
                        "-",
                        "--",
                        ":",
                    ),
                    strict=True,
                ):
                    label = (rf"$\ell={tables['ells'][index]:.0f}$" if 0 == col
                             else rf"$\theta={theta[index]:.0f}^\prime$")
                    ax.semilogx(
                        tables["kcut_h_Mpc"],
                        fraction[:, index],
                        color=color,
                        linestyle=line,
                        linewidth=2.5,
                        label=label,
                    )
                ax.set_ylim(-.03, 1.03)
                ax.tick_params(labelsize=15)
                if 0 == row:
                    ax.set_title(
                        ("Clustering power", "Angular correlation")[col],
                        fontsize=21,
                    )
                    ax.legend(
                        loc="upper center",
                        bbox_to_anchor=(.5,1.24),
                        ncol=3,
                        frameon=False,
                        fontsize=14,
                    )
                if 0 == col:
                    ax.set_ylabel(title+"\nAbsolute UV fraction", fontsize=17)
                if 1 == row:
                    ax.set_xlabel(r"$k_{\rm cut}(z=0)\ [h\,{\rm Mpc}^{-1}]$", fontsize=19)
        fig.savefig(output / "clustering_windows.png", dpi=180)
        fig.savefig(output / "clustering_windows.pdf")
        plt.close(fig)


def main(u, ci, argv):
    """Run the shared bias study or one of the LSST angular-window stages."""
    study.main(
        u=u,
        ci=ci,
        argv=argv,
        windows_stage=windows_stage,
        plot_windows=plot_windows,
    )
