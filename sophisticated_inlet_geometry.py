
import os
import traceback
import numpy as np
import matplotlib.pyplot as plt

_REAL_PRINT = print
_ORIGINAL_PLT_SHOW = plt.show

# ============================================================
# TERMINAL OUTPUT CONTROL
# ============================================================
# Default is compact: keep the split-search table and final compact summary,
# while suppressing the long legacy diagnostic blocks.
#
#   python sophisticated_inlet_geometry.py
#   INLET_OUTPUT_MODE=verbose python sophisticated_inlet_geometry.py
#   INLET_OUTPUT_MODE=compact python sophisticated_inlet_geometry.py
#
OUTPUT_MODE = os.environ.get("INLET_OUTPUT_MODE", "compact").strip().lower()
VERBOSE_OUTPUT = OUTPUT_MODE in {"verbose", "debug", "full"}
COMPACT_OUTPUT = OUTPUT_MODE in {"compact", "summary", ""}

# ============================================================
# PRESENTATION FIGURE EXPORT MODE
# ============================================================
# Enable with either of the following:
#
#   INLET_PRESENTATION_MODE=1 python sophisticated_inlet_geometry.py
#   INLET_PRESENTATION_MODE=true python sophisticated_inlet_geometry.py
#
# This mode leaves the design calculation unchanged, but suppresses the
# development-oriented interactive figures and exports a curated, consistently
# styled figure package for presentation slides.
PRESENTATION_MODE = os.environ.get("INLET_PRESENTATION_MODE", "0").strip().lower() in {
    "1", "true", "yes", "on", "presentation", "slides"
}
PRESENTATION_OUTPUT_DIR = os.environ.get("INLET_PRESENTATION_OUTPUT_DIR", "presentation_figures")
PRESENTATION_DPI = int(os.environ.get("INLET_PRESENTATION_DPI", "350"))
PRESENTATION_EXPORT_PDF = os.environ.get("INLET_PRESENTATION_EXPORT_PDF", "1").strip().lower() not in {"0", "false", "no", "off"}
PRESENTATION_CLOSE_FIGURES_AFTER_EXPORT = os.environ.get("INLET_PRESENTATION_SHOW", "0").strip().lower() not in {"1", "true", "yes", "on"}
PRESENTATION_INCLUDE_MOC_NET_FIGURE = True
PRESENTATION_INCLUDE_CFD_SETUP_FIGURE = True
PRESENTATION_LABEL_STATIONS = True
PRESENTATION_CLEAN_OLD_NUMBERED_FIGURES = True
_PRESENTATION_OUTPUT_DIR_PREPARED = False


def _presentation_prepare_output_dir():
    """Create the slide-figure folder and remove stale numbered exports once per run."""
    global _PRESENTATION_OUTPUT_DIR_PREPARED
    output_dir = _presentation_prepare_output_dir()
    if PRESENTATION_MODE and PRESENTATION_CLEAN_OLD_NUMBERED_FIGURES and not _PRESENTATION_OUTPUT_DIR_PREPARED:
        for name in os.listdir(output_dir):
            is_numbered_figure = (
                len(name) > 3
                and name[:2].isdigit()
                and name[2] == "_"
                and name.lower().endswith((".png", ".pdf"))
            )
            if is_numbered_figure:
                try:
                    os.remove(os.path.join(output_dir, name))
                except OSError:
                    pass
    _PRESENTATION_OUTPUT_DIR_PREPARED = True
    return output_dir


def _presentation_style_axes(ax, title=None):
    """Apply a consistent, clean slide-figure style."""
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    if title:
        ax.set_title(title)
    ax.axis("equal")
    ax.grid(True, color="0.88", linewidth=0.75)
    ax.tick_params(labelsize=9)


def _presentation_save_figure(fig, filename_stem):
    """Save one presentation figure as high-resolution PNG and optional PDF."""
    if not PRESENTATION_MODE:
        return
    output_dir = os.path.abspath(PRESENTATION_OUTPUT_DIR)
    os.makedirs(output_dir, exist_ok=True)
    png_path = os.path.join(output_dir, filename_stem + ".png")
    fig.savefig(png_path, dpi=PRESENTATION_DPI, bbox_inches="tight", facecolor="white")
    _REAL_PRINT(f"presentation figure              = {png_path}")
    if PRESENTATION_EXPORT_PDF:
        pdf_path = os.path.join(output_dir, filename_stem + ".pdf")
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        _REAL_PRINT(f"presentation figure              = {pdf_path}")


def _presentation_finish_figure(fig, filename_stem):
    """Save a prepared figure and close it unless interactive review is requested."""
    _presentation_save_figure(fig, filename_stem)
    if PRESENTATION_MODE and PRESENTATION_CLOSE_FIGURES_AFTER_EXPORT:
        plt.close(fig)
    elif PRESENTATION_MODE:
        _ORIGINAL_PLT_SHOW()


def cumulative_arclength(x, y):
    """Return cumulative arclength of a polyline.

    Kept near the top because it is needed during early body-contour setup,
    before the main MOC helper block.
    """
    ds = np.sqrt(np.diff(x)**2 + np.diff(y)**2)
    return np.concatenate([[0.0], np.cumsum(ds)])

from helpers import (
    trajectory_state,
    total_pressure,
    beta_from_pressure_ratio,
    theta_from_beta,
    theta_max_numeric,
    oblique_shock_downstream_mach,
    density_ratio_oblique,
    temperature_ratio_from_pr_rhoratio,
    wall_spacing_bundle,
)

# ============================================================
# USER INPUTS
# ============================================================
SCRIPT_VERSION = "v116 presentation-mode figures + reduced-domain bleed block plot"
gamma = 1.4
R = 287.05

# Plot hygiene: keep legends off by default. The line labels remain in the code
# so you can temporarily enable this during debugging.
SHOW_PLOT_LEGEND = False

# MOC diagnostic plots.  These are separate from the main characteristic-net plot.
SHOW_MOC_DIAGNOSTIC_PLOTS = False
SHOW_MOC_DIAGNOSTIC_PLOT_LEGENDS = True

# Additional geometry overview plot showing both the external and internal
# supersonic compression system in one figure.
SHOW_COMBINED_SUPERSONIC_GEOMETRY_PLOT = True
SHOW_COMBINED_SUPERSONIC_GEOMETRY_MARKERS = True

# Fourth plot: initial Pointwise/Glyph-style blocking geometry.
# This shows only the physical walls plus the current blocking connectors.
SHOW_BLOCKING_GEOMETRY_PLOT = True
SHOW_BLOCKING_GEOMETRY_LABELS = False

# Pointwise Glyph export: creates one named connector per logical wall/blocking curve.
# This avoids importing the curved MOC/shoulder walls as hundreds of small CAD edges.
EXPORT_POINTWISE_GLYPH_CONNECTORS = True
POINTWISE_GLYPH_FILENAME = "inlet_reduced_supersonic_geometry_v103_connectors_with_upstream_block.glf"

# Bleed-marker connector splitting for SU2/Pointwise export.
# These switches only change the named Pointwise/Glyph connectors; they do not
# alter the generated inlet geometry.  Use the BLEED_* connector names as the
# SU2 bleed boundary markers and keep the remaining WALL_* connectors as normal
# no-slip/slip wall markers.
ENABLE_POINTWISE_BLEED_CONNECTOR_SPLITS = True
BLEED1_UPSTREAM_RAMP2_ARCLENGTH = 0.4      # [m] before cowl-shock/body intersection
# Downstream end of bleed section 1.  The requested/default option extends the
# connector all the way through the short straight shock-cancellation shoulder
# segment, ending exactly at x1_sh / BND_vertical_shoulder_straight_end_to_cowl.
# Set to "fixed_arclength" only if you want to recover the previous 0.20 m
# downstream shoulder extent.
BLEED1_DOWNSTREAM_END_MODE = "shoulder_straight_end"
BLEED1_DOWNSTREAM_SHOULDER_ARCLENGTH = 0.20  # [m], used only for fixed_arclength mode

# Mid-internal-compression bleed patch (Patch 2).
# Patch 1 remains the cowl-shock/bodyside-intersection bleed. Patch 3 remains
# the terminal-shock / throat bleed.  Patch 2 is a separate optional porous
# region between those two patches.
#
# The midpoint is placed where a prescribed fraction of the intended internal
# compression has occurred along the shoulder-end -> TX bodyside schedule. For
# pressure_parabolic_late, for example, 0.675 corresponds to t=sqrt(0.675)
# along the shoulder-end -> TX compression interval.  The same x-reference is
# used to locate the midpoint on the cowl wall.  Each wall is then extended
# upstream/downstream by BLEED_MID_ARCLENGTH_DX along that wall.
ENABLE_POINTWISE_MID_COMPRESSION_BLEED = True
BLEED_MID_INTERNAL_COMPRESSION_FRACTION = 0.675  # [-], 0..1 compression fraction at patch midpoint
BLEED_MID_ARCLENGTH_DX = 0.30                   # [m], extend +/- this arclength from midpoint

# Terminal/throat bleed extent (Patch 3).
# Reduced/truncated-domain export: same behavior as before; the bleed ends at
# the throat outlet/SD plane and extends upstream by this arclength.
# Full-domain export with subsonic diffuser: the throat outlet/SD plane becomes
# the midpoint of the bleed patch; the patch extends upstream and downstream by
# this arclength, so part of the porous region can enter the subsonic diffuser.
BLEED_THROAT_ARCLENGTH_DX = 0.5  # [m]
# Backward-compatible alias for old scripts/notes.
BLEED_THROAT_UPSTREAM_DX_FROM_OUTLET = BLEED_THROAT_ARCLENGTH_DX


# Standalone subsonic-diffuser sizing section.
# This is intentionally kept separate from the reduced-domain Pointwise/Glyph
# export workflow. It does not alter the meshing connectors and does not add
# the diffuser to the reduced CFD domain.
ENABLE_SUBSONIC_DIFFUSER_DESIGN = True
SHOW_SUBSONIC_DIFFUSER_DESIGN_PLOT = True
SHOW_COMPLETE_INLET_GEOMETRY_PLOT = True
SHOW_COMPLETE_INLET_GEOMETRY_LABELS = False
SHOW_COMPLETE_INLET_TERMINAL_SHOCK = True
COMPLETE_INLET_TERMINAL_SHOCK_X_FRACTION = 0.5   # 0=at TX, 1=at SD
ENGINE_FACE_MACH_TARGET = 0.40

# In presentation mode, the dedicated figure-export stage below replaces the
# legacy optional overview figures.  The underlying geometry and CFD export
# switches remain unchanged.  The MOC solution itself is also unchanged.
if PRESENTATION_MODE:
    SHOW_PLOT_LEGEND = False
    SHOW_MOC_DIAGNOSTIC_PLOTS = False
    SHOW_COMBINED_SUPERSONIC_GEOMETRY_PLOT = False
    SHOW_BLOCKING_GEOMETRY_PLOT = False
    SHOW_SUBSONIC_DIFFUSER_DESIGN_PLOT = False
    SHOW_COMPLETE_INLET_GEOMETRY_PLOT = False
SUBSONIC_DIFFUSER_EQ_CONICAL_ANGLE_DEG = 2.0

# For the first sizing pass, place the terminal shock near TX and use the
# designed inviscid bodyside target Mach immediately upstream of that shock.
# Alternative future options could use a CFD-averaged Mach at TX/SD.
SUBSONIC_DIFFUSER_PRE_SHOCK_MACH_SOURCE = "M_cbTX_target"

# Full-domain meshing extension.  When enabled, the Pointwise/Glyph connector
# export includes the subsonic diffuser, an engine-face marker plane, and a
# single downstream outflow-nozzle block.  The nozzle-wall connector contains
# the constant-area, converging, throat, and diverging portions, but only the
# final nozzle-exit plane is exported as a transverse blocking connector, so the
# nozzle remains one mesh block.
INCLUDE_SUBSONIC_DIFFUSER_IN_POINTWISE_EXPORT = True
INCLUDE_OUTFLOW_NOZZLE_IN_POINTWISE_EXPORT = True

# Initial outflow-nozzle sizing.  The NASA paper treats the nozzle throat area
# as a tuning parameter for back-pressure / inlet flow rate, not as a fixed
# universal inviscid value.  As a first guess, this script uses the isentropic
# choked area associated with the target engine-face Mach number and then scales
# it.  Reducing this scale raises back-pressure and reduces inlet mass flow.
OUTFLOW_NOZZLE_THROAT_AREA_SCALE = 1.00
OUTFLOW_NOZZLE_CONSTANT_LENGTH_FACTOR = 1.00      # constant-area section after engine face, in h_EF units
OUTFLOW_NOZZLE_CONVERGING_LENGTH_FACTOR = 1.00    # converging portion, in h_EF units
OUTFLOW_NOZZLE_DIVERGING_LENGTH_FACTOR = 1.00     # diverging portion, in h_EF units
OUTFLOW_NOZZLE_EXIT_TO_THROAT_HEIGHT_RATIO = 1.40
OUTFLOW_NOZZLE_N_SMOOTH = 120

# Wall y+ / first-cell-height estimates for later viscous/RANS meshing.
# These estimates do not affect the inviscid geometry.  They only use the
# final generated wall lengths and local inviscid edge states to produce an
# engineering estimate of the first cell height required for a requested y+.
ENABLE_WALL_YPLUS_ESTIMATE = True
YPLUS_TARGET = 1.0

# External walls are treated as turbulent flat plates.  For ramp 2 the script
# reports both a local length and a cumulative leading-edge-to-ramp-2 length.
# The local estimate is usually more conservative; the cumulative estimate is
# often more representative of a developing boundary layer over both ramps.
YPLUS_REPORT_RAMP2_CUMULATIVE = True

# Internal walls are treated as a smooth turbulent 2-D channel.  For consistency
# with the older design.py workflow, the internal-flow Reynolds-number reference
# length is the local passage height h, not a 3-D rectangular-duct hydraulic
# diameter.  This is also more consistent with a truly 2-D CFD mesh.
YPLUS_INTERNAL_MODEL = "channel"
YPLUS_INTERNAL_REFERENCE_LENGTH = "height"  # current implementation: L_ref = h_local

# Export workflow: Pointwise Glyph only.
# DXF/Fusion export paths have been removed so the script only generates
# the named connector Glyph file used by the Pointwise meshing workflow.


M0 = 4.0
q_target = 50000.0   # from trajectory analysis

A0 = 33
h0 = 4.0
w = A0 / h0 #assumed constant throughout whole inlet


# ============================================================
# EXTERNAL/INTERNAL COMPRESSION-SPLIT CLOSURE
# ============================================================
# "target_split" varies M2_target until the actual generated throat geometry
# satisfies the desired external/internal compression split.  "target_M2" keeps
# the old behavior and performs one design at the fixed M2_target above.
EXTERNAL_COMPRESSION_DESIGN_MODE = "target_split"   # "target_split" or "target_M2"
EXTERNAL_COMPRESSION_FRACTION_TARGET = 0.60
EXTERNAL_COMPRESSION_FRACTION_TOL = 1.0e-3

# Search range for M2_target.  M2 decreases as the external shock strength
# increases.  Higher M2_target -> weaker external compression -> lower split.
# Define both bounds as fractions of M0 so the search interval remains meaningful
# if the freestream design Mach number is changed.
M2_TARGET_SEARCH_HIGH_FRACTION = 0.90
M2_TARGET_SEARCH_LOW_FRACTION = 0.60
M2_TARGET_SEARCH_HIGH = M2_TARGET_SEARCH_HIGH_FRACTION * M0
M2_TARGET_SEARCH_LOW = M2_TARGET_SEARCH_LOW_FRACTION * M0
M2_TARGET_COARSE_SAMPLES = 50
M2_TARGET_BISECTION_ITERS = 5

# The external split is expected to increase monotonically as M2_target is
# reduced.  Therefore, once the coarse scan has found one valid candidate below
# and one valid candidate above the desired split, there is no value in scanning
# the remaining lower-M2 range; immediately switch to bisection.
M2_TARGET_STOP_COARSE_ON_BRACKET = True

# Detailed failure reporting during the split search.  The compact table prints
# the error class and a short message; the grouped report below the table shows
# counts and representative candidate values for each failure category.
SPLIT_SEARCH_PRINT_FAILURE_MESSAGES = True
SPLIT_SEARCH_FAILURE_MESSAGE_CHARS = 130
SPLIT_SEARCH_PRINT_FAILURE_SUMMARY = True
SPLIT_SEARCH_PRINT_TRACE_LOCATION = True

# ============================================================
# FREESTREAM FROM TRAJECTORY
# ============================================================
state = trajectory_state(M0, q_target=q_target)

T0   = state["T"]
p0   = state["p"]
rho0 = state["rho"]
a0   = state["a"]
h    = state["h"]
pt0 = total_pressure(p0, M0, gamma)
u0 = M0 * a0

W0 = rho0 * u0 * A0


# ============================================================
# EXTERNAL SUPERSONIC COMPRESSION SYSTEM
# ============================================================
def compute_external_compression_geometry_for_p10(
    p10_ratio,
    M0,
    T0,
    p0,
    rho0,
    a0,
    W0,
    h0,
    w,
    gamma=1.4,
    R=287.05,
    sep_margin=0.9,
):
    pt0 = total_pressure(p0, M0, gamma)
    u0 = M0 * a0

    # ============================================================
    # Shock 1
    # ============================================================
    p10_lim = sep_margin * (1.0 + 0.3 * M0**2)
    if p10_ratio >= p10_lim:
        return None

    beta1 = beta_from_pressure_ratio(M0, p10_ratio, gamma)
    if not np.isfinite(beta1):
        return None

    theta1 = theta_from_beta(M0, beta1, gamma)
    theta1_max, _ = theta_max_numeric(M0, gamma)
    if theta1 >= theta1_max:
        return None

    M1 = oblique_shock_downstream_mach(M0, beta1, theta1, gamma)
    if not np.isfinite(M1) or M1 <= 1.0:
        return None

    rho1 = rho0 * density_ratio_oblique(M0, beta1, gamma)
    p1 = p0 * p10_ratio
    T1 = T0 * temperature_ratio_from_pr_rhoratio(p1 / p0, rho1 / rho0)
    pt1 = total_pressure(p1, M1, gamma)
    u1 = M1 * np.sqrt(gamma * R * T1)

    # ============================================================
    # Shock 2
    # ============================================================
    p21_ratio = p10_ratio

    p21_lim = sep_margin * (1.0 + 0.3 * M1**2)
    if p21_ratio >= p21_lim:
        return None

    beta2 = beta_from_pressure_ratio(M1, p21_ratio, gamma)
    if not np.isfinite(beta2):
        return None

    theta2_int = theta_from_beta(M1, beta2, gamma)
    theta2_int_max, _ = theta_max_numeric(M1, gamma)
    if theta2_int >= theta2_int_max:
        return None

    theta2 = theta1 + theta2_int

    M2 = oblique_shock_downstream_mach(M1, beta2, theta2_int, gamma)
    if not np.isfinite(M2) or M2 <= 1.0:
        return None

    rho2 = rho1 * density_ratio_oblique(M1, beta2, gamma)
    p2 = p1 * p21_ratio
    T2 = T1 * temperature_ratio_from_pr_rhoratio(p2 / p1, rho2 / rho1)
    pt2 = total_pressure(p2, M2, gamma)
    u2 = M2 * np.sqrt(gamma * R * T2)

    # ============================================================
    # Ramp 1, Ramp 2, Cowl Lip Position
    # ============================================================
    A2 = W0 / (rho2 * u2)
    h2 = A2 / w
    h2int = h2 * np.cos(theta2)

    Llip = h2 * np.sin(theta2)

    denom_L2r = np.tan(beta2+theta1) - np.tan(theta2)
    if abs(denom_L2r) < 1e-12:
        return None

    L2r = (Llip * np.tan(beta2+theta1) + h2int) / denom_L2r
    h2r = L2r * np.tan(theta2)

    h1r = h0 - h2r - h2int

    if abs(np.tan(theta1)) < 1e-12:
        return None

    L1r = h1r / np.tan(theta1)

    if L1r <= 0.0 or L2r <= 0.0 or h1r <= 0.0 or h2 <= 0.0:
        return None

    return {
        "p10_ratio": p10_ratio,
        "p10_lim": p10_lim,
        "p21_ratio": p21_ratio,
        "p21_lim": p21_lim,

        "M0": M0,
        "M1": M1,
        "M2": M2,

        "beta1": beta1,
        "beta2": beta2,
        "theta1": theta1,
        "theta2_int": theta2_int,
        "theta2": theta2,

        "pt0": pt0,
        "rho1": rho1,
        "rho2": rho2,
        "p1": p1,
        "p2": p2,
        "T1": T1,
        "T2": T2,
        "pt1": pt1,
        "pt2": pt2,
        "u1": u1,
        "u2": u2,
        "pt2_pt0": pt2 / pt0,

        "A2": A2,
        "h2": h2,
        "h2int": h2int,

        "Llip": Llip,
        "L1r": L1r,
        "L2r": L2r,
        "h1r": h1r,
        "h2r": h2r,
    }

def generate_external_compression_solutions_until_M2(
    M2_target,
    p10_start=1.05,
    p10_step=0.01,
    p10_max=None,
    max_iter=1000,
    **kwargs,
):
    solutions = []
    p10 = p10_start

    for _ in range(max_iter):
        if p10_max is not None and p10 > p10_max:
            break

        sol = compute_external_compression_geometry_for_p10(
            p10_ratio=p10,
            **kwargs,
        )

        # Stop if separation / geometry / detachment constraint is hit
        if sol is None:
            break

        solutions.append(sol)

        # M2 decreases as p10 increases.
        # Stop once target M2 has been reached or crossed.
        if sol["M2"] <= M2_target:
            break

        p10 += p10_step

    return solutions

def select_last_valid_solution(solutions):
    if not solutions:
        return None
    return solutions[-1]



def run_full_inlet_design(M2_target_candidate, *, make_outputs=True, terminal_verbose=True):
    """Run one complete inlet design for a candidate external-end Mach target.

    make_outputs=False is used during the compression-split search.  It suppresses
    legacy diagnostic prints and plot display, but still executes the same numeric
    geometry/MOC routine so that failure diagnostics are meaningful.
    """
    M2_target = float(M2_target_candidate)

    # Local print routing: keep the original legacy prints for the final design,
    # suppress them during search candidates so only the search table is printed.
    def print(*args, **kwargs):
        if terminal_verbose:
            _REAL_PRINT(*args, **kwargs)

    # Suppress plot display during candidate evaluations.  Figures are closed by
    # the search driver after every failed/successful candidate.
    if make_outputs:
        if PRESENTATION_MODE and PRESENTATION_CLOSE_FIGURES_AFTER_EXPORT:
            # Existing diagnostic plots are still harmlessly constructed as part of
            # the legacy routine, but do not open windows during slide export.
            plt.show = lambda *args, **kwargs: plt.close(plt.gcf())
        else:
            plt.show = _ORIGINAL_PLT_SHOW
    else:
        plt.show = lambda *args, **kwargs: None

    # Disable optional output/export/overview plots during search candidates.
    SHOW_COMBINED_SUPERSONIC_GEOMETRY_PLOT = bool(make_outputs) and globals().get("SHOW_COMBINED_SUPERSONIC_GEOMETRY_PLOT", False)
    SHOW_BLOCKING_GEOMETRY_PLOT = bool(make_outputs) and globals().get("SHOW_BLOCKING_GEOMETRY_PLOT", False)
    SHOW_SUBSONIC_DIFFUSER_DESIGN_PLOT = bool(make_outputs) and globals().get("SHOW_SUBSONIC_DIFFUSER_DESIGN_PLOT", False)
    SHOW_COMPLETE_INLET_GEOMETRY_PLOT = bool(make_outputs) and globals().get("SHOW_COMPLETE_INLET_GEOMETRY_PLOT", False)
    EXPORT_POINTWISE_GLYPH_CONNECTORS = bool(make_outputs) and globals().get("EXPORT_POINTWISE_GLYPH_CONNECTORS", False)

    # ============================================================
    # RUN EXTERNAL COMPRESSION DESIGN SWEEP
    # ============================================================
    if __name__ == "__main__":

        solutions = generate_external_compression_solutions_until_M2(
            M2_target=M2_target,

            p10_start=1.05,
            p10_step=0.005,
            p10_max=None,
            max_iter=1000,

            M0=M0,
            T0=T0,
            p0=p0,
            rho0=rho0,
            a0=a0,
            W0=W0,
            h0=h0,
            w=w,

            gamma=gamma,
            R=R,
            sep_margin=0.8,
        )

        best = select_last_valid_solution(solutions)

        if best is None:
            raise RuntimeError("No valid external compression solution found.")

        print("\n===================================================")
        print("BEST EXTERNAL COMPRESSION SOLUTION")
        print("===================================================")

        print(f"M2_target        = {M2_target:.4f}")
        print(f"p10_ratio        = {best['p10_ratio']:.6f}")
        print(f"p10_lim          = {best['p10_lim']:.6f}")
        print(f"p21_ratio        = {best['p21_ratio']:.6f}")
        print(f"p21_lim          = {best['p21_lim']:.6f}")
        print(f"pt2/pt0          = {best['pt2_pt0']:.6f}")

        print("\n--- Mach numbers ---")
        print(f"M0               = {best['M0']:.4f}")
        print(f"M1               = {best['M1']:.4f}")
        print(f"M2               = {best['M2']:.4f}")

        print("\n--- Shock / ramp angles ---")
        print(f"beta1  [deg]     = {np.degrees(best['beta1']):.4f}")
        print(f"theta1 [deg]     = {np.degrees(best['theta1']):.4f}")
        print(f"beta2  [deg]     = {np.degrees(best['beta2']):.4f}")
        print(f"theta2_int [deg] = {np.degrees(best['theta2_int']):.4f}")
        print(f"theta2 total[deg]= {np.degrees(best['theta2']):.4f}")

        print("\n--- Geometry ---")
        print(f"L1r              = {best['L1r']:.4f} m")
        print(f"L2r              = {best['L2r']:.4f} m")
        print(f"Llip             = {best['Llip']:.4f} m")
        print(f"h1r              = {best['h1r']:.4f} m")
        print(f"h2r              = {best['h2r']:.4f} m")
        print(f"h2               = {best['h2']:.4f} m")
        print(f"h2int            = {best['h2int']:.4f} m")
        print(f"A2            = {best['A2']:.4f} m")

        print("\n--- Flow state after external compression ---")
        print(f"p2               = {best['p2']:.2f} Pa")
        print(f"T2               = {best['T2']:.2f} K")
        print(f"rho2             = {best['rho2']:.6f} kg/m^3")
        print(f"u2               = {best['u2']:.2f} m/s")


    # ============================================================
    # PLOT RAMPS, COWL LIP, AND SHOCK LINES
    # ============================================================

    L1r = best["L1r"]
    L2r = best["L2r"]
    h1r = best["h1r"]
    h2r = best["h2r"]
    Llip = best["Llip"]

    beta1 = best["beta1"]
    beta2 = best["beta2"]
    theta1 = best["theta1"]

    # Geometry points
    x0, y0 = 0.0, 0.0

    # Ramp 1 end / ramp 2 start
    x_ramp2_start = L1r
    y_ramp2_start = -h1r

    # Ramp 2 end
    x_ramp2_end = L1r + L2r
    y_ramp2_end = -h1r - h2r

    # Cowl lip
    x_cowl_lip = L1r + L2r - Llip
    y_cowl_lip = -h0

    # Shock 1 from leading edge
    x_shock1 = [x0, x_cowl_lip]
    y_shock1 = [y0, -x_cowl_lip * np.tan(beta1)]

    # Shock 2 from ramp 2 start
    beta2_global = theta1 + beta2

    x_shock2 = [x_ramp2_start, x_cowl_lip]
    y_shock2 = [
        y_ramp2_start,
        y_ramp2_start - (x_cowl_lip - x_ramp2_start) * np.tan(beta2_global),
    ]

    plt.figure(figsize=(10, 4))

    # Ramps
    plt.plot(
        [x0, x_ramp2_start],
        [y0, y_ramp2_start],
        "k-",
        linewidth=2,
        label="Ramp 1",
    )

    plt.plot(
        [x_ramp2_start, x_ramp2_end],
        [y_ramp2_start, y_ramp2_end],
        "k-",
        linewidth=2,
        label="Ramp 2",
    )

    # Shock lines
    plt.plot(x_shock1, y_shock1, "r--", linewidth=1.5, label="Shock 1")
    plt.plot(x_shock2, y_shock2, "r--", linewidth=1.5, label="Shock 2")

    # Important geometry points: ramp 1 start, ramp 2 start, ramp 2 end, cowl lip
    important_x = [x0, x_ramp2_start, x_ramp2_end, x_cowl_lip]
    important_y = [y0, y_ramp2_start, y_ramp2_end, y_cowl_lip]
    plt.scatter(
        important_x,
        important_y,
        s=42,
        marker="o",
        facecolor="white",
        edgecolor="k",
        linewidth=1.2,
        zorder=6,
        label="_nolegend_",
    )

    # Cowl lip connection (entrance of internal compression system)
    plt.plot(
        [x_ramp2_end, x_cowl_lip],
        [y_ramp2_end, y_cowl_lip],
        "k--",
        linewidth=1.5,
        alpha=0.7,
        label=None,
    )

    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title("External Compression Geometry with Shock Lines")
    plt.axis("equal")
    plt.grid(True)
    if SHOW_PLOT_LEGEND:
        plt.legend()
    plt.tight_layout()
    plt.show()

    print("\n--- Shock-line check ---")
    print(f"Cowl lip:          x = {x_cowl_lip:.4f}, y = {y_cowl_lip:.4f}")
    print(f"Shock 1 at lip x:  y = {y_shock1[-1]:.4f}")
    print(f"Shock 2 at lip x:  y = {y_shock2[-1]:.4f}")
    print(f"Shock 1 miss dist: {y_shock1[-1] - y_cowl_lip:.4f} m")
    print(f"Shock 2 miss dist: {y_shock2[-1] - y_cowl_lip:.4f} m")



    # ============================================================
    # INTERNAL SUPERSONIC COMPRESSION SYSTEM
    # ============================================================
    #-> design procedure:
    #- cowl lip interior angle theta_clin -> choose it in order to satisfy (dp/dx)_shock = 1.72, according to NASA paper
    #- cowl lip length L_cwcl with constant angle theta_clin
    #- remaining ramp 2 length L_cb1sh (still with angle theta2) -> set by chosen value of theta_clin in order to satisfy shock on corner condition

    #- choose target external/internal compression split and iterate M2_target until the
    #  generated minimum throat area A_throat gives the desired split
    #- axial shoulder length dx_cbsh (y-value is the same at start and end of shoulder)
    #- slope of bodyside downstream of the shoulder theta_cbTX -> set by condition that flow at station TX is directed towards the engine face
    #- length L_shTX of throat section from the shoulder to station TX
    #- the above geometric factors determine the geometry of the bodyside of the throat section 

    #- use MOC methods to design the geometry of the cowl interior for the throat section
    #- desired bodyside Mach number M_cbTX -> target Mach at TX
    #- prescribe bodyside pressure/Mach schedule from shoulder start to TX
    #- continue Anderson march past TX until the full strip is uniform at SD

    # ============================================================
    # FLOW AT INTERNAL ENTRY (STATION 2)
    # ============================================================
    M2 = best["M2"]
    p2 = best["p2"]
    T2 = best["T2"]
    rho2 = best["rho2"]
    u2 = best["u2"]

    theta2 = best["theta2"]  # ramp 2 angle

    A2 = best["A2"]

    # ============================================================
    # DESIGN INPUTS
    # ============================================================
    cowl_shock_pressure_ratio_target = 1.4

    # Cowl straight length used to place the initial characteristic AB.
    # In split-search mode this is an internal geometry helper, not a primary
    # design target.  The robust logic is to start from a short straight section
    # and increase L_cwcl until the first valid AB characteristic is found.
    L_cwcl = 0.10
    AUTO_TUNE_L_CWCL_FOR_INITIAL_CHARACTERISTIC = True
    L_CWCL_SEARCH_MIN = 0.10      # [m], start low and march upward
    L_CWCL_SEARCH_MAX = 3.00      # [m], increase if weak-compression candidates still fail AB
    L_CWCL_SEARCH_STEP = 0.005    # [m], resolution of the upward valid-AB search
    L_CWCL_SAFETY_MARGIN = 0.0    # [m], add e.g. 0.02 for robustness after tuning

    dx_cbsh = 1.0
    L_shTX = 2.8

    # Anderson free-boundary uniformization march:
    # The first bodyside point where M reaches M_cbTX_target is only the end of the
    # prescribed body-compression schedule.  Anderson's free-boundary construction
    # must then continue downstream with constant known-wall Mach and wall angle
    # until the full terminal strip is nearly uniform.
    L_UNIFORMIZE_MAX = 6.0          # [m] extra straight body length available for wave cleanout
    N_BODY_MOC_COMPRESSION = 120    # points from AB/body start to end of prescribed compression

    # Cleanout resolution policy:
    #   TX->SD body stations are chosen from the compression-region arclength spacing,
    #   not from a fixed arbitrary count.  This keeps the downstream blue-family
    #   characteristic density comparable to the shoulder->TX compression density.
    CLEANOUT_DENSITY_FACTOR = 1.0   # 1.0=same ds as compression; 1.5=50% finer; 2.0=twice as fine
    N_BODY_MOC_UNIFORMIZE_MIN = 2   # minimum cleanout points after TX

    TX_UNIFORM_M_TOL = 0.01         # max |M - M_target| allowed across strip
    TX_UNIFORM_THETA_TOL_DEG = 0.01 # max |theta - theta_target| allowed across strip

    # Post-SD outlet cleanup for CAD/CFD:
    # The Anderson free-boundary MOC solution ends at SD.  For a vertical outlet plane
    # into the subsonic diffuser, append a short *horizontal* cowl segment from the
    # MOC cowl SD point to the vertical plane through the bodyside SD station.
    # This is intentionally NOT fed back into the MOC solve.  It preserves the final
    # passage height/area and avoids adding a post-SD contraction/expansion; the only
    # geometric imperfection is a tiny slope kink equal to the residual local cowl
    # tangent at SD, which should be negligible once SD uniformity is tight.
    ADD_HORIZONTAL_COWL_OUTLET_EXTENSION = True
    N_COWL_OUTLET_EXTENSION_POINTS = 2   # 2 = blunt straight segment; larger only affects plotting/export discretization

    theta_cbTX_deg = 0.0
    theta_cbTX = np.deg2rad(theta_cbTX_deg)

    M_cbTX_target = 1.5

    # ============================================================
    # BODYSIDE COMPRESSION / MACH-SCHEDULE MODEL
    # ============================================================
    # Anderson-style free-boundary design is very sensitive to the prescribed
    # velocity/Mach distribution along the known wall.  Use this switch to test
    # whether the cowl sag is coming from an aggressive early compression schedule.
    #
    # Options:
    #   "mach_linear"              : M varies linearly with body arclength
    #   "mach_smoothstep"          : M has zero slope at both ends
    #   "pressure_parabolic_late"  : static pressure p rises as t^2; gentle early rise
    #   "pressure_parabolic_early" : static pressure p rises as 2t-t^2; strong early rise
    #   "pressure_smoothstep"      : static pressure has zero slope at both ends
    #   "pressure_late_smooth_tx"  : late-weighted pressure rise, but with zero
    #                                 slope at both ends; useful compromise between
    #                                 pressure_parabolic_late and pressure_smoothstep
    #
    # A nearly parabolic pressure rise is often a nicer design input than a linear Mach
    # drop.  In this script it is converted to Mach by assuming the flow along the
    # body remains homentropic with the post-cowl-shock total pressure pt3.
    #
    # Default for v90: late-weighted pressure rise with smooth TX splice.
    BODY_COMPRESSION_PROFILE = "pressure_parabolic_late"

    # Shape parameters for pressure_late_smooth_tx:
    #   exponent > 1 gives zero endpoint slope.
    #   bias > 1 delays the pressure rise toward TX.
    #   bias = 1 reduces to a symmetric smooth S-like pressure schedule.
    PRESSURE_LATE_SMOOTH_EXPONENT = 2.0
    PRESSURE_LATE_SMOOTH_BIAS = 2.0

    # ============================================================
    # 1. COWL SHOCK (STARTING FROM STATION 2)
    # ============================================================
    beta_cowl = beta_from_pressure_ratio(
        M2,
        cowl_shock_pressure_ratio_target,
        gamma,
    )

    if not np.isfinite(beta_cowl):
        raise RuntimeError("Invalid cowl shock beta.")

    theta_clin = theta_from_beta(M2, beta_cowl, gamma)

    # Flow after cowl shock = station 3 (your naming)
    M3 = oblique_shock_downstream_mach(
        M2,
        beta_cowl,
        theta_clin,
        gamma,
    )

    rho3 = rho2 * density_ratio_oblique(M2, beta_cowl, gamma)
    p3 = p2 * cowl_shock_pressure_ratio_target
    T3 = T2 * temperature_ratio_from_pr_rhoratio(
        p3 / p2,
        rho3 / rho2,
    )
    u3 = M3 * np.sqrt(gamma * R * T3)
    pt3 = total_pressure(p3, M3, gamma)

    # Global shock angle
    beta_cowl_global = beta_cowl - theta2

    # ============================================================
    # COWL LIP STRAIGHT SECTION
    # ============================================================
    theta_cwcl_global = theta_clin - theta2

    dx_cwcl = L_cwcl * np.cos(theta_cwcl_global)
    dy_cwcl = L_cwcl * np.sin(theta_cwcl_global)

    x_cowl_cl_end = x_cowl_lip + dx_cwcl
    y_cowl_cl_end = y_cowl_lip + dy_cwcl

    print(f"theta_clin relative [deg] = {np.degrees(theta_clin):.4f}")
    print(f"theta_cwcl global [deg]   = {np.degrees(theta_cwcl_global):.4f}")
    print(f"L_cwcl initial/provisional = {L_cwcl:.4f} m")

    # ============================================================
    # 2. COWL SHOCK INTERSECTION → SHOULDER START
    # ============================================================

    # Internal section starts at end of ramp 2
    x_internal_start = x_ramp2_end
    y_internal_start = y_ramp2_end

    m_shock = np.tan(beta_cowl_global)
    m_body = -np.tan(theta2)

    denom = m_body - m_shock
    if abs(denom) < 1e-12:
        raise RuntimeError("Shock and bodyside nearly parallel.")

    x_cbsh_start = (
        y_cowl_lip
        - m_shock * x_cowl_lip
        - y_internal_start
        + m_body * x_internal_start
    ) / denom

    y_cbsh_start = y_internal_start + m_body * (x_cbsh_start - x_internal_start)

    # Length along ramp (not axial)
    L_cb1sh_axial = x_cbsh_start - x_internal_start
    L_cb1sh = L_cb1sh_axial / np.cos(theta2)

    if L_cb1sh <= 0:
        raise RuntimeError("Invalid cowl shock intersection.")

    # ============================================================
    # 3. COMPRESSION-SPLIT CLOSURE NOTE
    # ============================================================
    # Earlier versions computed a split-implied A_TX here via
    #     A_TX = A0 - (A0 - A2) / external_compression_fraction
    # and rejected candidates if that value was nonphysical.  That is no longer
    # appropriate: A_TX_body is a bodyside schedule station, while the split
    # closure now uses the *generated* minimum throat area A_throat after the MOC
    # cowl has been constructed.  Therefore no A_TX target is imposed here.

    # ============================================================
    # 4. SHOULDER GEOMETRY WITH SHOCK-CANCELLATION KINK
    # ============================================================
    # SUPIN/NASA-style throat model:
    #   - The cowl shock intersects the bodyside at the start of the shoulder.
    #   - A sharp bodyside deflection at this point supplies the shock-cancellation
    #     corner.
    #   - Immediately downstream of the kink, use a short straight segment whose
    #     tangent is aligned with the post-cowl-shock / cowl-interior flow direction.
    #   - Then smoothly turn over the rest of the shoulder to theta_cbTX.
    #
    # The discontinuous slope change from the incoming ramp to theta_shoulder_start
    # is intentional.  It is the inviscid shock-cancellation kink.

    SHOULDER_STRAIGHT_FRACTION = 0.10   # fraction of dx_cbsh used for straight cancellation segment
    SHOULDER_STRAIGHT_FRACTION = float(np.clip(SHOULDER_STRAIGHT_FRACTION, 0.0, 0.95))

    # Use the global angle here.  theta_clin is relative to the incoming station-2
    # flow; theta_cwcl_global is the actual geometric/post-shock direction in this
    # x-y coordinate system.
    theta_shoulder_start = theta_cwcl_global
    theta_shoulder_end   = theta_cbTX

    dx_shoulder_straight = SHOULDER_STRAIGHT_FRACTION * dx_cbsh
    dx_shoulder_turn     = dx_cbsh - dx_shoulder_straight

    # Keep roughly the same total shoulder resolution as before.
    n_shoulder_total    = 80
    n_shoulder_straight = max(3, int(round(n_shoulder_total * SHOULDER_STRAIGHT_FRACTION)))
    n_shoulder_turn     = max(8, n_shoulder_total - n_shoulder_straight + 1)

    # Start point: cowl-shock / bodyside intersection.
    x0_sh = float(x_cbsh_start)
    y0_sh = float(y_cbsh_start)

    # End of the short straight shock-cancellation segment.
    x1_sh = x0_sh + dx_shoulder_straight
    y1_sh = y0_sh + dx_shoulder_straight * np.tan(theta_shoulder_start)

    # ---- Segment 1: straight cancellation section ----
    x_shoulder_straight = np.linspace(x0_sh, x1_sh, n_shoulder_straight)
    y_shoulder_straight = y0_sh + (x_shoulder_straight - x0_sh) * np.tan(theta_shoulder_start)
    theta_shoulder_straight = np.full_like(x_shoulder_straight, theta_shoulder_start, dtype=float)

    # ---- Segment 2: smooth turn from theta_shoulder_start to theta_cbTX ----
    s_turn = np.linspace(0.0, 1.0, n_shoulder_turn)

    # Smoothstep angle schedule: zero d(theta)/ds at both ends.
    smooth_turn = 3.0 * s_turn**2 - 2.0 * s_turn**3
    theta_shoulder_turn = theta_shoulder_start + smooth_turn * (theta_shoulder_end - theta_shoulder_start)

    x_shoulder_turn = x1_sh + dx_shoulder_turn * s_turn

    # Integrate dy/dx = tan(theta(x)) over the turning segment.
    y_shoulder_turn = np.empty_like(x_shoulder_turn)
    y_shoulder_turn[0] = y1_sh

    for i in range(1, len(x_shoulder_turn)):
        dx_i = x_shoulder_turn[i] - x_shoulder_turn[i - 1]
        m_avg = 0.5 * (
            np.tan(theta_shoulder_turn[i - 1])
            + np.tan(theta_shoulder_turn[i])
        )
        y_shoulder_turn[i] = y_shoulder_turn[i - 1] + m_avg * dx_i

    # Combine segments, dropping duplicate point at the straight/turn join.
    x_shoulder = np.concatenate([
        x_shoulder_straight,
        x_shoulder_turn[1:],
    ])

    y_shoulder = np.concatenate([
        y_shoulder_straight,
        y_shoulder_turn[1:],
    ])

    theta_shoulder = np.concatenate([
        theta_shoulder_straight,
        theta_shoulder_turn[1:],
    ])

    dy_dx_shoulder = np.tan(theta_shoulder)

    # Shoulder end is now determined by the integrated slope schedule; it is not
    # forced to remain at the same y as the shock-intersection point.
    x_cbsh_end = float(x_shoulder[-1])
    y_cbsh_end = float(y_shoulder[-1])

    print("\n--- Shoulder geometry with shock-cancellation kink ---")
    print(f"SHOULDER_STRAIGHT_FRACTION       = {SHOULDER_STRAIGHT_FRACTION:.4f}")
    print(f"theta incoming ramp/global [deg] = {-np.degrees(theta2):.6f}")
    print(f"theta shoulder start [deg]       = {np.degrees(theta_shoulder_start):.6f}")
    print(f"theta shoulder end [deg]         = {np.degrees(theta_shoulder_end):.6f}")
    print(f"shoulder kink angle [deg]        = {np.degrees(theta_shoulder_start + theta2):+.6f}")
    print(f"x_cbsh_start, y_cbsh_start       = {x_cbsh_start:.6f}, {y_cbsh_start:.6f}")
    print(f"x_cbsh_end, y_cbsh_end           = {x_cbsh_end:.6f}, {y_cbsh_end:.6f}")

    # ============================================================
    # 5. BODYSIDE FROM SHOULDER END TO TX
    # ============================================================
    # L_shTX is length along the bodyside wall

    dx_shTX = L_shTX * np.cos(theta_cbTX)
    dy_shTX = L_shTX * np.sin(theta_cbTX)

    x_TX = x_cbsh_end + dx_shTX
    y_cbTX = y_cbsh_end + dy_shTX

    # TX here is the bodyside station where the prescribed known-wall compression
    # schedule reaches M_cbTX_target.  It is not forced to be the generated
    # minimum-area throat.  The effective throat area is computed later from the
    # MOC cowl geometry as A_throat = min(A_TX_body, A_SD, A_outlet).

    # ============================================================
    # BODYSIDE MACH DISTRIBUTION: SHOULDER START -> TX BODY
    # ============================================================
    # Prescribed first-pass distribution used for the inverse-MOC boundary data.
    # It follows the bodyside contour, starting just downstream of the cowl-shock /
    # bodyside-shoulder intersection and ending at the fixed TX_body station.
    #
    # The small downstream offset avoids using the exact shock/wall intersection as
    # an MOC starting point. The starting Mach is NOT guessed: it is the computed
    # post-cowl-shock Mach M3.
    MOC_START_EPS_FRACTION = 1.0e-3   # fraction of total bodyside MOC length
    MOC_START_EPS_MIN = 1.0e-4        # [m], avoids exactly zero offset

    # Compression-region body contour from shoulder start to TX.
    x_body_compression_contour = np.concatenate([x_shoulder, np.linspace(x_cbsh_end, x_TX, 80)[1:]])
    y_body_compression_contour = np.concatenate([y_shoulder, np.linspace(y_cbsh_end, y_cbTX, 80)[1:]])

    s_body_compression_contour = cumulative_arclength(x_body_compression_contour, y_body_compression_contour)
    s_body_compression_end = float(s_body_compression_contour[-1])

    # Append the available constant-M / constant-angle cleanout body tail.  SD is not
    # forced to the end of this tail; it is selected later by strip uniformity.
    x_body_uniform_end = x_TX + L_UNIFORMIZE_MAX * np.cos(theta_cbTX)
    y_body_uniform_end = y_cbTX + L_UNIFORMIZE_MAX * np.sin(theta_cbTX)
    x_body_uniform_tail = np.linspace(x_TX, x_body_uniform_end, 160)[1:]
    y_body_uniform_tail = np.linspace(y_cbTX, y_body_uniform_end, 160)[1:]

    x_body_full_contour = np.concatenate([x_body_compression_contour, x_body_uniform_tail])
    y_body_full_contour = np.concatenate([y_body_compression_contour, y_body_uniform_tail])
    s_body_full = cumulative_arclength(x_body_full_contour, y_body_full_contour)

    if s_body_full[-1] <= 0.0:
        raise RuntimeError("Bodyside Mach contour length is non-positive.")

    # Start just downstream of the cowl-shock / shoulder discontinuity.
    s_moc_start = max(MOC_START_EPS_MIN, MOC_START_EPS_FRACTION * s_body_full[-1])
    s_moc_start = min(s_moc_start, 0.05 * s_body_full[-1])

    x_body_moc_start = np.interp(s_moc_start, s_body_full, x_body_full_contour)
    y_body_moc_start = np.interp(s_moc_start, s_body_full, y_body_full_contour)

    # For plotting, keep the full NASA-style bodyside schedule from shoulder start to TX.
    M_body_mach_contour = M3 + (M_cbTX_target - M3) * (s_body_full / s_body_full[-1])
    x_body_mach_contour = x_body_full_contour
    y_body_mach_contour = y_body_full_contour
    s_body_mach = s_body_full

    # For MOC construction, use the truncated schedule from the first valid point to TX.
    # This represents the first characteristic that just misses the cowl shock and reaches
    # the bodyside immediately downstream of the discontinuity.
    M_body_moc_start = M3
    M_body_moc_end = M_cbTX_target

    # ============================================================
    # 6. TX → SD CLEANOUT POLICY
    # ============================================================
    # No fixed TX->SD cowl endpoint is imposed here.  The bodyside is extended
    # downstream after TX, and SD is selected later as the first strip satisfying
    # the uniformity tolerances.

    # ============================================================
    # 7. NASA/Anderson-STYLE FREE-BOUNDARY COWL DESIGN
    #    Minimal planar MOC lattice + streamfunction extraction
    # ============================================================
    # This section is intentionally closer to the logic of NASA TN D-4960 than the
    # earlier local-ray construction:
    #   1) prescribe the bodyside contour and a Mach-number distribution on it;
    #   2) form the characteristic invariants K+ = nu + theta and K- = nu - theta;
    #   3) march a small characteristic field away from the known bodyside;
    #   4) take the cowl as the streamline psi = psi_ref.
    #
    # Notes / limitations:
    # - This is a 2-D planar starter lattice, not Anderson's full production code.
    # - It uses isentropic turning compatibility and a predictor-corrector streamfunction
    #   march instead of independent frozen-state rays.
    # - It is meant to replace the visibly unstable local ray+psi method and give a
    #   smoother physically coupled free-boundary estimate.

    # ---------------------------
    # Thermodynamic / MOC helpers
    # ---------------------------
    def static_state_from_M_pt_Tt(M, pt, Tt, gamma=1.4, R=287.05):
        """Return p, T, rho, a, V from M, total pressure and total temperature."""
        M = np.asarray(M, dtype=float)
        fac = 1.0 + 0.5 * (gamma - 1.0) * M**2
        T = Tt / fac
        p = pt / (fac ** (gamma / (gamma - 1.0)))
        rho = p / (R * T)
        a = np.sqrt(gamma * R * T)
        V = M * a
        return p, T, rho, a, V


    def flow_components(M, theta, pt_ref, Tt_ref, gamma=1.4, R=287.05):
        """Density and velocity components from local M and flow angle."""
        _, _, rho, _, V = static_state_from_M_pt_Tt(M, pt_ref, Tt_ref, gamma, R)
        return rho, V*np.cos(theta), V*np.sin(theta), V


    def nu_angle(M, gamma=1.4):
        """Isentropic supersonic turning function nu(M), radians."""
        M = np.asarray(M, dtype=float)
        M = np.maximum(M, 1.000001)
        gm1 = gamma - 1.0
        gp1 = gamma + 1.0
        return np.sqrt(gp1/gm1)*np.arctan(np.sqrt(gm1/gp1*(M*M-1.0))) - np.arctan(np.sqrt(M*M-1.0))


    def mach_mu(M):
        return np.arcsin(1.0 / np.maximum(np.asarray(M, dtype=float), 1.000001))



    def dydx_polyline(x, y):
        dx = np.gradient(x)
        dy = np.gradient(y)
        return dy / np.maximum(np.abs(dx), 1e-12) * np.sign(dx + 1e-30)


    def streamfunction_increment_planar(xa, ya, xb, yb, rho, u, v):
        """Planar streamfunction increment dpsi = rho*(u dy - v dx)."""
        return rho * (u*(yb - ya) - v*(xb - xa))


    def mach_from_static_pressure_pt(p, pt, gamma=1.4):
        """Invert isentropic p/pt relation to Mach number."""
        p = np.asarray(p, dtype=float)
        pt = float(pt)
        ratio = np.maximum(pt / np.maximum(p, 1.0e-300), 1.0 + 1.0e-12)
        return np.sqrt((2.0/(gamma - 1.0)) * (ratio**((gamma - 1.0)/gamma) - 1.0))


    def static_pressure_from_M_pt(M, pt, gamma=1.4):
        """Isentropic static pressure from Mach number and total pressure."""
        M = np.asarray(M, dtype=float)
        fac = 1.0 + 0.5*(gamma - 1.0)*M**2
        return pt / (fac**(gamma/(gamma - 1.0)))


    def schedule_shape(t, kind):
        """Return a monotonic 0->1 compression schedule shape."""
        t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
        if kind == "linear":
            return t
        if kind == "smoothstep":
            return 3.0*t**2 - 2.0*t**3
        if kind == "smootherstep":
            return 6.0*t**5 - 15.0*t**4 + 10.0*t**3
        if kind == "parabolic_late":
            return t**2
        if kind == "parabolic_early":
            return 2.0*t - t**2
        raise ValueError(f"Unknown schedule shape: {kind}")


    def late_smoothstep01(t, exponent=2.0, bias=2.0):
        """Late-weighted monotonic 0->1 shape with zero slope at both endpoints.

        f = t^n / (t^n + bias*(1-t)^n)

        For n > 1, f'(0)=f'(1)=0.  bias > 1 keeps f smaller through the
        first half of the interval, so the pressure rise is delayed toward TX,
        but unlike a pure t^2 law the slope still fades smoothly to zero at TX.
        """
        t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
        n = max(float(exponent), 1.000001)
        b = max(float(bias), 1.0e-9)
        a = t**n
        # Use max(1-t,0) for numerical safety at t=1.
        c = np.maximum(1.0 - t, 0.0)**n
        denom = a + b*c
        f = np.divide(a, denom, out=np.zeros_like(a, dtype=float), where=denom > 0.0)
        f = np.clip(f, 0.0, 1.0)

        # Lock exact endpoints to avoid tiny roundoff drift in prescribed wall states.
        if f.ndim == 0:
            if float(t) <= 0.0:
                return np.asarray(0.0)
            if float(t) >= 1.0:
                return np.asarray(1.0)
        else:
            f[t <= 0.0] = 0.0
            f[t >= 1.0] = 1.0
        return f


    def body_mach_schedule(t, M_start, M_end, pt_ref, gamma=1.4, mode="mach_linear"):
        """Prescribe either M(t) directly or p(t), then convert p(t)->M(t).

        For pressure modes, p_start and p_end are obtained from the endpoint Mach
        numbers using the same pt_ref.  This makes the endpoint Mach numbers exact
        while changing how the compression is distributed along the body.
        """
        t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)

        if mode == "mach_linear":
            f = schedule_shape(t, "linear")
            M = M_start + (M_end - M_start) * f
        elif mode == "mach_smoothstep":
            f = schedule_shape(t, "smoothstep")
            M = M_start + (M_end - M_start) * f
        elif mode.startswith("pressure_"):
            p_start = static_pressure_from_M_pt(M_start, pt_ref, gamma)
            p_end = static_pressure_from_M_pt(M_end, pt_ref, gamma)
            if mode == "pressure_parabolic_late":
                f = schedule_shape(t, "parabolic_late")
            elif mode == "pressure_parabolic_early":
                f = schedule_shape(t, "parabolic_early")
            elif mode == "pressure_smoothstep":
                f = schedule_shape(t, "smoothstep")
            elif mode == "pressure_smootherstep":
                f = schedule_shape(t, "smootherstep")
            elif mode == "pressure_late_smooth_tx":
                f = late_smoothstep01(
                    t,
                    exponent=PRESSURE_LATE_SMOOTH_EXPONENT,
                    bias=PRESSURE_LATE_SMOOTH_BIAS,
                )
            else:
                raise ValueError(f"Unknown BODY_COMPRESSION_PROFILE={mode!r}")
            p_static = p_start + (p_end - p_start) * f
            M = mach_from_static_pressure_pt(p_static, pt_ref, gamma)
        else:
            raise ValueError(f"Unknown BODY_COMPRESSION_PROFILE={mode!r}")

        M = np.asarray(M, dtype=float)
        M[0] = M_start
        M[-1] = M_end
        return M


    def ray_polyline_intersection(x0, y0, alpha, xp, yp):
        """First forward intersection of a ray with a polyline."""
        rx = np.cos(alpha)
        ry = np.sin(alpha)
        hits = []
        for j in range(len(xp)-1):
            x1, y1 = xp[j], yp[j]
            x2, y2 = xp[j+1], yp[j+1]
            sx = x2 - x1
            sy = y2 - y1
            # x0 + lam*r = x1 + tau*s
            den = rx*(-sy) - ry*(-sx)
            if abs(den) < 1e-12:
                continue
            bx = x1 - x0
            by = y1 - y0
            lam = (bx*(-sy) - by*(-sx)) / den
            tau = (rx*by - ry*bx) / den
            if lam >= -1e-9 and -1e-9 <= tau <= 1.0 + 1e-9:
                hits.append((lam, x0 + lam*rx, y0 + lam*ry, j, tau))
        if not hits:
            return None
        hits.sort(key=lambda z: z[0])
        return hits[0]


    # ============================================================
    # STEP 1 DIAGNOSTICS / CLOSURE CHECKS
    # ============================================================
    def pct_residual(value, target):
        """Signed percent residual, robust near zero target values."""
        value = float(value)
        target = float(target)
        denom = max(abs(target), 1.0e-300)
        return 100.0 * (value - target) / denom


    def segment_angle_deg(xa, ya, xb, yb):
        return np.degrees(np.arctan2(yb - ya, xb - xa))


    def print_status_line(name, value, warn_limit=None, fail_limit=None, units=""):
        """Compact diagnostic status printer."""
        status = "OK"
        aval = abs(float(value)) if np.isfinite(value) else np.inf
        if fail_limit is not None and aval > fail_limit:
            status = "FAIL"
        elif warn_limit is not None and aval > warn_limit:
            status = "WARN"
        suffix = f" {units}" if units else ""
        print(f"{name:<46s} = {value: .6g}{suffix}   [{status}]")


    def _orient2d(a, b, c):
        """Signed twice-area of triangle abc."""
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


    def _segments_intersect_strict(a, b, c, d, tol=1.0e-10):
        """Return True for a proper segment intersection away from shared endpoints."""
        a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
        c = np.asarray(c, dtype=float); d = np.asarray(d, dtype=float)
        if not np.all(np.isfinite([*a, *b, *c, *d])):
            return False

        # Ignore intersections caused only by almost coincident endpoints.
        for p0 in (a, b):
            for p1 in (c, d):
                if np.linalg.norm(p0 - p1) <= tol:
                    return False

        o1 = _orient2d(a, b, c)
        o2 = _orient2d(a, b, d)
        o3 = _orient2d(c, d, a)
        o4 = _orient2d(c, d, b)
        return (o1 * o2 < -tol*tol) and (o3 * o4 < -tol*tol)


    def diagnose_same_family_crossings(strips, *, tol=1.0e-9, max_examples=5, neighbor_window=1):
        """Fast sanity check for same-family characteristic topology.

        The old v83 routine compared every segment against every other segment, which
        is O(N^2) and can become painfully slow once many strips/points are accepted.

        This version checks only:
          1) self-crossing inside each individual strip, and
          2) crossings between neighboring strips in generation order.

        For an ordered same-family characteristic net, a crossing between distant strips
        should usually be preceded by a crossing between neighbors, so this is the
        useful diagnostic without the runtime explosion.  Increase neighbor_window only
        for debugging small cases.
        """
        strip_segments = []
        total_segments = 0
        self_crossings = 0
        pair_crossings = 0
        examples = []

        for si, st in enumerate(strips):
            x = np.asarray(st.get("x", []), dtype=float)
            y = np.asarray(st.get("y", []), dtype=float)
            n = min(len(x), len(y))
            local = []
            for k in range(n - 1):
                a = np.array([x[k], y[k]], dtype=float)
                b = np.array([x[k + 1], y[k + 1]], dtype=float)
                if np.linalg.norm(b - a) <= tol or not np.all(np.isfinite([*a, *b])):
                    continue
                local.append((si, k, a, b))
            strip_segments.append(local)
            total_segments += len(local)

            # Self-crossing check is still local to one strip. This is normally cheap.
            # For very long strips, use bounding-box rejection before the exact test.
            for ia in range(len(local)):
                _, ka, aa, ba = local[ia]
                aminx, amaxx = min(aa[0], ba[0]) - tol, max(aa[0], ba[0]) + tol
                aminy, amaxy = min(aa[1], ba[1]) - tol, max(aa[1], ba[1]) + tol
                for ib in range(ia + 2, len(local)):
                    _, kb, ab, bb = local[ib]
                    if max(ab[0], bb[0]) < aminx or min(ab[0], bb[0]) > amaxx:
                        continue
                    if max(ab[1], bb[1]) < aminy or min(ab[1], bb[1]) > amaxy:
                        continue
                    if _segments_intersect_strict(aa, ba, ab, bb, tol=tol):
                        self_crossings += 1
                        if len(examples) < max_examples:
                            examples.append((si, ka, si, kb, "self"))

        # Neighbor-only pair crossing check. O(N * strip_length^2) for window=1,
        # not O(total_segments^2). Usually this is orders of magnitude faster.
        w = max(1, int(neighbor_window))
        for si in range(len(strip_segments)):
            seg_i = strip_segments[si]
            for sj in range(si + 1, min(len(strip_segments), si + 1 + w)):
                seg_j = strip_segments[sj]
                for _, ki, ai, bi in seg_i:
                    imin_x, imax_x = min(ai[0], bi[0]) - tol, max(ai[0], bi[0]) + tol
                    imin_y, imax_y = min(ai[1], bi[1]) - tol, max(ai[1], bi[1]) + tol
                    for _, kj, aj, bj in seg_j:
                        if max(aj[0], bj[0]) < imin_x or min(aj[0], bj[0]) > imax_x:
                            continue
                        if max(aj[1], bj[1]) < imin_y or min(aj[1], bj[1]) > imax_y:
                            continue
                        if _segments_intersect_strict(ai, bi, aj, bj, tol=tol):
                            pair_crossings += 1
                            if len(examples) < max_examples:
                                examples.append((si, ki, sj, kj, "neighbor-pair"))

        return {
            "same_family_strips": int(len(strips)),
            "same_family_segments": int(total_segments),
            "same_family_pair_crossings": int(pair_crossings),
            "same_family_self_crossings": int(self_crossings),
            "neighbor_window": int(w),
            "examples": examples,
        }


    def diagnose_strip_uniformity(st, M_target, theta_target, *, min_points=3):
        """Quantify one strip's uniformity relative to the requested throat state."""
        if st is None:
            return None
        M = np.asarray(st.get("M", []), dtype=float)
        th = np.asarray(st.get("theta", []), dtype=float)
        ok = np.isfinite(M) & np.isfinite(th)
        if np.sum(ok) < min_points:
            return None
        M = M[ok]
        th = th[ok]
        M_abs_err = np.abs(M - M_target)
        th_abs_err_deg = np.abs(np.degrees(th - theta_target))
        return {
            "body_index": int(st.get("body_index", -1)),
            "n_points": int(len(M)),
            "M_min": float(np.nanmin(M)),
            "M_max": float(np.nanmax(M)),
            "M_range": float(np.nanmax(M) - np.nanmin(M)),
            "M_mean": float(np.nanmean(M)),
            "M_mean_residual_pct": pct_residual(float(np.nanmean(M)), M_target),
            "M_max_abs_error": float(np.nanmax(M_abs_err)),
            "theta_min_deg": float(np.degrees(np.nanmin(th))),
            "theta_max_deg": float(np.degrees(np.nanmax(th))),
            "theta_range_deg": float(np.degrees(np.nanmax(th) - np.nanmin(th))),
            "theta_mean_deg": float(np.degrees(np.nanmean(th))),
            "theta_mean_residual_deg": float(np.degrees(np.nanmean(th) - theta_target)),
            "theta_max_abs_error_deg": float(np.nanmax(th_abs_err_deg)),
        }


    def diagnose_terminal_throat_strip(strips, M_target, theta_target, *, min_points=3):
        """Quantify terminal-strip uniformity at the current MOC end/TX candidate."""
        if not strips:
            return None
        return diagnose_strip_uniformity(strips[-1], M_target, theta_target, min_points=min_points)


    # Homentropic reference behind the cowl shock.  These values are used for the
    # AB streamfunction reference and all downstream isentropic MOC states.
    Tt3 = T3 * (1.0 + 0.5 * (gamma - 1.0) * M3**2)
    pt_ref_fb = pt3
    Tt_ref_fb = Tt3
    rho3_ref, u3_ref, v3_ref, _ = flow_components(M3, theta_cwcl_global, pt_ref_fb, Tt_ref_fb, gamma, R)
    mu3 = mach_mu(M3)
    alpha_init = theta_cwcl_global + mu3

    # Preliminary body discretization used only for robust initial AB intersection
    # during cowl-straight auto-tuning.  The final Anderson known-wall stations are
    # rebuilt from A after the AB datum is selected.
    ds_compression_preview = (s_body_compression_end - s_moc_start) / max(int(N_BODY_MOC_COMPRESSION) - 1, 1)
    L_cleanout_available_preview = max(0.0, s_body_full[-1] - s_body_compression_end)
    N_BODY_MOC_UNIFORMIZE_PREVIEW = max(
        int(N_BODY_MOC_UNIFORMIZE_MIN),
        int(np.ceil(CLEANOUT_DENSITY_FACTOR * L_cleanout_available_preview / max(ds_compression_preview, 1.0e-12))),
    )
    N_BODY_MOC_PREVIEW = int(N_BODY_MOC_COMPRESSION) + int(N_BODY_MOC_UNIFORMIZE_PREVIEW)
    s_body_moc_preview = np.linspace(s_moc_start, s_body_full[-1], N_BODY_MOC_PREVIEW)
    x_body_moc = np.interp(s_body_moc_preview, s_body_full, x_body_full_contour)
    y_body_moc = np.interp(s_body_moc_preview, s_body_full, y_body_full_contour)

    def cowl_straight_end_for_length(L):
        return (
            x_cowl_lip + L * np.cos(theta_cwcl_global),
            y_cowl_lip + L * np.sin(theta_cwcl_global),
        )

    def initial_AB_hit_for_length(L):
        x_end, y_end = cowl_straight_end_for_length(L)
        hit = ray_polyline_intersection(x_end, y_end, alpha_init, x_body_moc, y_body_moc)
        return hit, x_end, y_end

    L_cwcl_user = float(L_cwcl)
    hit_init, x_cowl_cl_end, y_cowl_cl_end = initial_AB_hit_for_length(L_cwcl_user)

    if AUTO_TUNE_L_CWCL_FOR_INITIAL_CHARACTERISTIC:
        # Robust split-search logic: start from a short cowl straight section and
        # march upward until the first valid AB characteristic exists.  This avoids
        # the old failure mode where weak external-compression candidates needed
        # L_cwcl > 1 m but the routine only searched downward from 1 m.
        L_values = np.arange(
            float(L_CWCL_SEARCH_MIN),
            float(L_CWCL_SEARCH_MAX) + 0.5*float(L_CWCL_SEARCH_STEP),
            float(L_CWCL_SEARCH_STEP),
        )
        first_valid = None
        last_invalid_below = None

        for L_try in L_values:
            hit_try, x_try, y_try = initial_AB_hit_for_length(L_try)
            if hit_try is not None:
                first_valid = (float(L_try), hit_try, x_try, y_try)
                break
            last_invalid_below = float(L_try)

        if first_valid is None:
            raise RuntimeError(
                "No valid initial characteristic AB found for "
                f"L_cwcl in [{L_CWCL_SEARCH_MIN:.4f}, {L_CWCL_SEARCH_MAX:.4f}] m. "
                "Increase L_CWCL_SEARCH_MAX or adjust theta_cwcl_global/body geometry."
            )

        L_min_valid, hit_init, x_cowl_cl_end, y_cowl_cl_end = first_valid
        L_cwcl = L_min_valid + float(L_CWCL_SAFETY_MARGIN)
        hit_init, x_cowl_cl_end, y_cowl_cl_end = initial_AB_hit_for_length(L_cwcl)

        if hit_init is None:
            raise RuntimeError(
                "Auto-tuned L_cwcl became invalid after applying safety margin/search. "
                "Decrease L_CWCL_SEARCH_STEP or set L_CWCL_SAFETY_MARGIN=0."
            )

        print("\n--- Auto-tuned cowl straight length for initial characteristic AB ---")
        print(f"L_cwcl user/default         = {L_cwcl_user:.4f} m")
        print(f"L_cwcl search range         = {L_CWCL_SEARCH_MIN:.4f} .. {L_CWCL_SEARCH_MAX:.4f} m")
        if last_invalid_below is not None:
            print(f"last invalid below          = {last_invalid_below:.4f} m")
        else:
            print("last invalid below          = none; minimum search value was already valid")
        print(f"L_cwcl first valid          = {L_min_valid:.4f} m")
        print(f"L_cwcl selected             = {L_cwcl:.4f} m")
        print(f"search step                 = {L_CWCL_SEARCH_STEP:.4f} m")
    else:
        if hit_init is None:
            raise RuntimeError(
                "No valid initial characteristic AB. Increase L_cwcl or adjust theta_cwcl_global/body geometry."
            )

    _, x_body_init, y_body_init, _, _ = hit_init
    psi_ref = streamfunction_increment_planar(
        x_body_init, y_body_init, x_cowl_cl_end, y_cowl_cl_end,
        rho3_ref, u3_ref, v3_ref
    )
    psi_ref_source = "upstream AB from bodyside A to cowl seed B"
    x_AB = np.array([x_body_init, x_cowl_cl_end])
    y_AB = np.array([y_body_init, y_cowl_cl_end])

    psi_ref_abs = abs(psi_ref)
    if psi_ref_abs <= 1e-10:
        raise RuntimeError("Reference streamfunction is too small; check initial characteristic/lip geometry.")

    # --------------------------------------------------------
    # AB-initialized MOC lattice / streamfunction marching
    # --------------------------------------------------------
    # v43 Anderson-branch convention:
    #   The validated streamfunction wall is preserved as Branch A.
    #   Branch B starts cleanly from Anderson's actual data structure, but only
    #   implements the first checkable step in this version:
    #     - A = first valid point on the known upper bodyside;
    #     - B = cowl-straight end / lower free-boundary seed;
    #     - AB = the upstream characteristic A -> B;
    #     - the Anderson known boundary starts at A and marches downstream along
    #       the bodyside to TX;
    #     - the unknown lower wall must later be solved as the constant-psi
    #       streamline through B.
    #
    # IMPORTANT: v43 intentionally does NOT plot a fake Anderson wall extracted from
    # the provisional diagnostic net.  The magenta branch is only the seed point B
    # plus the AB datum, so we can verify orientation before adding the free-boundary
    # point solve.

    # Locate A on the *full* body contour and rebuild the MOC body boundary from A
    # through the compression-end station and then through the constant-M,
    # constant-angle cleanout section.  x is monotonic on this contour, so
    # x-interpolation gives a robust arclength estimate.
    s_body_B = float(np.interp(x_body_init, x_body_full_contour, s_body_full))
    s_body_B = max(s_body_B, 0.0)
    s_body_B = min(s_body_B, s_body_full[-1] - 1.0e-6)

    # Build the known-wall stations piecewise.
    #
    # TX definition used here:
    #   TX = the geometric/body station where the prescribed bodyside Mach first
    #        reaches M_cbTX_target.
    # SD definition used here:
    #   SD = the first downstream strip, on the constant-M/constant-angle body
    #        extension, where the whole strip is sufficiently uniform.
    #
    # The upstream AB datum should not become denser merely because we extend the
    # downstream cleanout length. Therefore the compression part keeps its own
    # resolution, and the constant tail is appended separately.
    s_body_compression_moc = np.linspace(
        s_body_B,
        s_body_compression_end,
        int(N_BODY_MOC_COMPRESSION),
    )

    # Match the TX->SD cleanout blue-characteristic density to the compression-region
    # density.  The factor can be increased above 1.0 if the cleanout/free-boundary
    # interpolation shows crowding or local strip self-crossings near SD.
    ds_body_compression = (
        s_body_compression_end - s_body_B
    ) / max(int(N_BODY_MOC_COMPRESSION) - 1, 1)
    L_body_cleanout_available = max(0.0, s_body_full[-1] - s_body_compression_end)
    N_BODY_MOC_UNIFORMIZE = max(
        int(N_BODY_MOC_UNIFORMIZE_MIN),
        int(np.ceil(CLEANOUT_DENSITY_FACTOR * L_body_cleanout_available / max(ds_body_compression, 1.0e-12))),
    )

    s_body_uniform_moc = np.linspace(
        s_body_compression_end,
        s_body_full[-1],
        int(N_BODY_MOC_UNIFORMIZE) + 1,
    )[1:]
    s_body_moc = np.concatenate([s_body_compression_moc, s_body_uniform_moc])
    x_body_moc = np.interp(s_body_moc, s_body_full, x_body_full_contour)
    y_body_moc = np.interp(s_body_moc, s_body_full, y_body_full_contour)

    # Enforce exact A as first station to avoid tiny interpolation mismatch.
    x_body_moc[0] = x_body_init
    y_body_moc[0] = y_body_init
    s_body_moc[0] = s_body_B

    # Index of TX: end of the prescribed body-compression schedule.
    # Downstream of this index, the known-wall data are held fixed while the waves
    # clean out toward SD.
    BODY_COMPRESSION_END_INDEX = int(len(s_body_compression_moc) - 1)
    BODY_COMPRESSION_END_INDEX = max(1, min(BODY_COMPRESSION_END_INDEX, len(s_body_moc) - 1))

    # Prescribed bodyside Mach distribution from A to the compression-end station,
    # then constant M_cbTX_target during downstream wave cleanout.
    eta_body = np.clip(
        (s_body_moc - s_body_moc[0]) / max(s_body_compression_end - s_body_moc[0], 1.0e-12),
        0.0, 1.0,
    )
    M_body_moc = body_mach_schedule(
        eta_body, M3, M_cbTX_target, pt3, gamma, mode=BODY_COMPRESSION_PROFILE
    )
    M_body_moc[s_body_moc >= s_body_compression_end] = M_cbTX_target
    M_body_moc[0] = M3

    # Body flow-angle schedule downstream of A.
    # Anderson free-boundary data are y_w(x) and q_w(x).  The body flow angle is
    # therefore the geometric wall tangent throughout this known boundary.
    theta_body_geom_full = np.arctan(dydx_polyline(x_body_full_contour, y_body_full_contour))

    theta_body_geom_moc = np.interp(s_body_moc, s_body_full, theta_body_geom_full)
    theta_body_geom_moc[s_body_moc >= s_body_compression_end] = theta_cbTX
    theta_body_moc = theta_body_geom_moc.copy()

    # --------------------------------------------------------
    # TX transition diagnostic data
    # --------------------------------------------------------
    # These arrays are purely diagnostic.  They check whether the transition from
    # the prescribed compression schedule to the constant-M/constant-angle cleanout
    # is continuous in value and/or in gradient.  A value-continuous but
    # derivative-discontinuous schedule can still inject a visible residual wave at
    # TX.
    def _safe_gradient(y, x):
        y = np.asarray(y, dtype=float)
        x = np.asarray(x, dtype=float)
        if len(y) < 2 or len(x) < 2:
            return np.full_like(y, np.nan, dtype=float)
        return np.gradient(y, x, edge_order=1)

    mu_body_moc = mach_mu(M_body_moc)
    Cplus_body_angle_moc = theta_body_moc + mu_body_moc
    Cminus_body_angle_moc = theta_body_moc - mu_body_moc
    dM_ds_body_moc = _safe_gradient(M_body_moc, s_body_moc)
    dtheta_ds_body_moc = _safe_gradient(theta_body_moc, s_body_moc)
    dmu_ds_body_moc = _safe_gradient(mu_body_moc, s_body_moc)
    dCplus_ds_body_moc = _safe_gradient(Cplus_body_angle_moc, s_body_moc)
    dCminus_ds_body_moc = _safe_gradient(Cminus_body_angle_moc, s_body_moc)

    # Geometric segment angles on either side of each body station.
    seg_angle_body_moc = np.full(max(0, len(x_body_moc) - 1), np.nan, dtype=float)
    for _ii in range(len(seg_angle_body_moc)):
        seg_angle_body_moc[_ii] = np.arctan2(
            y_body_moc[_ii + 1] - y_body_moc[_ii],
            x_body_moc[_ii + 1] - x_body_moc[_ii],
        )

    # Check that there is no duplicate/zero arclength step at the TX splice.
    ds_body_moc_steps = np.diff(s_body_moc)

    # Check that the cleanout starts from the immediately previous strip rather than
    # from a separate artificial datum.  This is reported after the MOC march, once
    # anderson_strips exists.

    # Check that the actual first MOC body station immediately downstream of the
    # cancellation kink is compatible with the uniform post-cowl-shock state used on
    # the initial datum AB.  This intentionally checks theta_body_moc[0], not the
    # first point of the full pre-MOC contour.
    def _angle_diff_deg_local(a, b):
        return (np.degrees(a - b) + 180.0) % 360.0 - 180.0

    print("\n--- MOC starting-wall compatibility check ---")
    print(f"theta post-cowl-shock/global [deg] = {np.degrees(theta_cwcl_global):.6f}")
    print(f"theta first MOC body station [deg] = {np.degrees(theta_body_moc[0]):.6f}")
    print(f"theta mismatch [deg]               = {_angle_diff_deg_local(theta_body_moc[0], theta_cwcl_global):+.6e}")

    # Diagnostic aliases used by plotting below.
    x_body_fb = x_body_moc.copy()
    y_body_fb = y_body_moc.copy()
    s_body_fb = cumulative_arclength(x_body_fb, y_body_fb)
    M_body_fb = M_body_moc.copy()
    theta_body_fb = theta_body_moc.copy()

    # Discretize the initial characteristic AB.
    #
    # v58: use a square-ish Anderson lattice.  In a structured MOC net, the
    # cross-family characteristics are seeded by the sample points on the initial
    # datum AB, while the downstream blue strips are seeded by the body stations.
    # Therefore, for a physically consistent equal-density plot, choose the number
    # of AB samples from the number of potential downstream body strips instead of
    # forcing additional orange/yellow plot lines afterward.
    #
    # With endpoints excluded from the plotted orange family,
    #     plotted orange count = N_AB - 2.
    # Choosing N_AB = potential blue strips + 2 makes the number of plotted
    # cross-family characteristic indices match the potential number of downstream
    # blue strips.  If the free-boundary march stops early, the extra high-index
    # orange characteristics simply terminate naturally where the real computed
    # ragged lattice no longer contains that index; no invented lines are drawn.
    # Keep the initial AB datum resolution tied to the compression/TX design, not
    # to the optional downstream TX->SD cleanout tail. Otherwise adding a longer SD
    # search artificially floods the upstream plot with orange characteristics.
    ANDERSON_MATCH_AB_SAMPLES_TO_COMPRESSION_STRIPS = True
    ANDERSON_N_AB_FALLBACK = 121

    N_BLUE_STRIPS_POTENTIAL = max(1, len(x_body_moc) - 1)
    N_BLUE_STRIPS_TO_TX = max(1, int(BODY_COMPRESSION_END_INDEX))
    if ANDERSON_MATCH_AB_SAMPLES_TO_COMPRESSION_STRIPS:
        N_AB = max(5, int(N_BLUE_STRIPS_TO_TX + 2))
    else:
        N_AB = int(ANDERSON_N_AB_FALLBACK)

    s_ab = np.linspace(0.0, 1.0, N_AB)
    x_AB_line = x_body_init + s_ab * (x_cowl_cl_end - x_body_init)
    y_AB_line = y_body_init + s_ab * (y_cowl_cl_end - y_body_init)
    M_AB_line = np.full(N_AB, M3)
    theta_AB_line = np.full(N_AB, theta_cwcl_global)

    # Recompute psi_ref by integrating along the discretized AB using the uniform
    # post-shock state.  This keeps the line integral explicit and extendable.
    rho_AB, u_AB, v_AB, _ = flow_components(M3, theta_cwcl_global, pt_ref_fb, Tt_ref_fb, gamma, R)
    psi_ref = 0.0
    for k in range(N_AB - 1):
        psi_ref += streamfunction_increment_planar(
            x_AB_line[k], y_AB_line[k], x_AB_line[k+1], y_AB_line[k+1],
            rho_AB, u_AB, v_AB
        )
    psi_ref_source = "discretized AB with uniform post-cowl-shock state"
    x_AB = np.array([x_body_init, x_cowl_cl_end])
    y_AB = np.array([y_body_init, y_cowl_cl_end])
    psi_ref_abs = abs(psi_ref)
    if psi_ref_abs <= 1e-10:
        raise RuntimeError("Reference streamfunction is too small after AB initialization.")

    # --------------------------------------------------------
    # Anderson branch: explicit AB streamfunction integration
    # --------------------------------------------------------
    # For YOUR orientation, the known wall is the upper bodyside and the unknown
    # free boundary is the lower cowl streamline.  We therefore set
    #
    #   phi_known_upper_body = 1
    #
    # and integrate from A (body) to B (cowl seed) along the upstream
    # initial characteristic AB.  The cowl seed then has
    #
    #   phi_ref_lower_cowl = 1 + integral_A_to_B dphi.
    #
    # Because this script models a 2-D constant-width inlet, the default integral is
    # the 2-D streamfunction increment dphi = rho*(u*dy - v*dx).  Anderson's
    # axisymmetric Appendix-C form has the same structure but includes the radius
    # factor y; that version is also computed below for reference using |y| as the
    # radius-like coordinate.
    phi_body_known = 1.0
    phi_AB_cumulative = np.zeros(N_AB)
    for k in range(N_AB - 1):
        dphi_k = streamfunction_increment_planar(
            x_AB_line[k], y_AB_line[k], x_AB_line[k+1], y_AB_line[k+1],
            rho_AB, u_AB, v_AB
        )
        phi_AB_cumulative[k+1] = phi_AB_cumulative[k] + dphi_k

    phi_ref_lower_cowl = phi_body_known + phi_AB_cumulative[-1]

    # Axisymmetric Appendix-C-style reference value, diagnostic only.
    # dphi_axisym = rho * r * (u dy - v dx), with r represented by |y| here
    # because this plotting coordinate uses negative y below the inlet reference.
    phi_AB_cumulative_axisym = np.zeros(N_AB)
    for k in range(N_AB - 1):
        r_mid = 0.5 * (abs(y_AB_line[k]) + abs(y_AB_line[k+1]))
        dphi_k_axisym = r_mid * streamfunction_increment_planar(
            x_AB_line[k], y_AB_line[k], x_AB_line[k+1], y_AB_line[k+1],
            rho_AB, u_AB, v_AB
        )
        phi_AB_cumulative_axisym[k+1] = phi_AB_cumulative_axisym[k] + dphi_k_axisym
    phi_ref_lower_cowl_axisym = phi_body_known + phi_AB_cumulative_axisym[-1]


    # --------------------------------------------------------
    # Anderson branch step 2: first downstream characteristic strip
    # --------------------------------------------------------
    # This is the first real Anderson-style field-point step.  The legacy wall remains
    # untouched.  In this branch we use:
    #   - AB as the initial datum line (i=0), already found above;
    #   - the known upper bodyside as the prescribed wall (j=0);
    #   - planar / constant-width flow, so F = G = 0 in Anderson's compatibility
    #     equations.
    #
    # We compute one downstream characteristic strip from the next bodyside point C.
    # In your orientation the initial datum AB is a C+ characteristic when viewed in
    # the downstream direction B -> A.  The next strip through C is therefore the
    # next C+ characteristic.  Each new point on that strip is found from:
    #   - the C+ line through the already-computed point on the current strip, and
    #   - the C- line through the corresponding point on the previous strip AB.
    # This is the transpose of the lower-wall orientation used in Anderson's figure.
    # Simultaneously, the 2-D planar streamfunction is integrated from C toward the
    # lower/cowl side.  The first crossing of phi_ref_lower_cowl gives the first
    # candidate free-boundary point D.

    ANDERSON_STEP2_BODY_INDEX = 2        # C = this index downstream of A on x_body_moc
    ANDERSON_STEP2_MAX_POINTS = N_AB     # use the AB discretization as the upstream data line
    ANDERSON_FIELD_MAX_ITER = 50
    ANDERSON_FIELD_TOL_XY = 1.0e-8
    ANDERSON_FIELD_TOL_STATE = 1.0e-9
    ANDERSON_FIELD_RELAX = 0.75

    sigma_moc = (gamma - 1.0) / (gamma + 1.0)


    def moc_dimless_from_Mtheta(M, theta, gamma=1.4):
        """Return Anderson-style dimensionless u, v, c using q* as speed scale."""
        M = float(max(M, 1.000001))
        theta = float(theta)
        qhat = M * np.sqrt((gamma + 1.0) / (2.0 + (gamma - 1.0) * M*M))
        chat = np.sqrt((gamma + 1.0) / (2.0 + (gamma - 1.0) * M*M))
        return qhat * np.cos(theta), qhat * np.sin(theta), chat


    def Mtheta_from_moc_dimless_uv(u_hat, v_hat, gamma=1.4):
        """Invert Anderson dimensionless velocity components to M, theta."""
        q2 = float(u_hat*u_hat + v_hat*v_hat)
        theta = float(np.arctan2(v_hat, u_hat))
        denom = (gamma + 1.0) - (gamma - 1.0) * q2
        if denom <= 1.0e-12 or q2 <= 0.0:
            return np.nan, theta
        M2 = 2.0 * q2 / denom
        if M2 <= 1.0:
            # Keep the marching supersonic; a subsonic field point is invalid for this MOC step.
            return np.nan, theta
        return float(np.sqrt(M2)), theta


    def anderson_coeffs(M, theta, gamma=1.4):
        """Planar Anderson characteristic/compatibility coefficients."""
        mu = mach_mu(M)
        Acoef = np.tan(theta + mu)     # C+
        Bcoef = np.tan(theta - mu)     # C-
        Dcoef = -np.tan(theta - mu)
        Ecoef = -np.tan(theta + mu)
        return Acoef, Bcoef, Dcoef, Ecoef


    def anderson_field_point_planar(Q, R, guess=None, topology="standard"):
        """
        Anderson basic field point for planar flow, F=G=0.

        standard topology:
            Q supplies the C+ family and R supplies the C- family, matching
            Anderson's printed equations directly.

        upper_known_to_lower_free topology:
            R supplies the C+ family (the current downstream strip through the
            known upper body point C), while Q supplies the C- family from the
            previous strip/initial datum AB.  This is the orientation used here.

        Returns a dict for P, or None on failure.
        """
        xQ, yQ, MQ, thQ = Q
        xR, yR, MR, thR = R
        if not all(np.isfinite([xQ, yQ, MQ, thQ, xR, yR, MR, thR])):
            return None

        AQ, BQ, DQ, EQ = anderson_coeffs(MQ, thQ, gamma)
        AR, BR, DR, ER = anderson_coeffs(MR, thR, gamma)
        uQ, vQ, _ = moc_dimless_from_Mtheta(MQ, thQ, gamma)
        uR, vR, _ = moc_dimless_from_Mtheta(MR, thR, gamma)

        if guess is None:
            xP = 0.5 * (xQ + xR)
            yP = 0.5 * (yQ + yR)
            MP = 0.5 * (MQ + MR)
            thP = 0.5 * (thQ + thR)
        else:
            xP, yP, MP, thP = guess

        for _it in range(ANDERSON_FIELD_MAX_ITER):
            if not np.isfinite(MP) or MP <= 1.0:
                return None
            AP, BP, DP, EP = anderson_coeffs(MP, thP, gamma)

            Abar = 0.5 * (AP + AQ)
            Bbar = 0.5 * (BP + BR)
            Dbar = 0.5 * (DP + DQ)
            Ebar = 0.5 * (EP + ER)

            den_xy = Abar - Bbar
            den_uv = Dbar - Ebar
            if abs(den_xy) < 1.0e-12 or abs(den_uv) < 1.0e-12:
                return None

            if topology == "upper_known_to_lower_free":
                # Current strip is a C+ line through R; the previous strip/AB point Q
                # supplies the crossing C- line.
                x_new = (yQ - yR + Abar*xR - Bbar*xQ) / den_xy
                y_new = yR + Abar * (x_new - xR)

                v_new = (uQ - uR + Dbar*vR - Ebar*vQ) / den_uv
                u_new = uR + Dbar * (v_new - vR)
            else:
                # Anderson's printed orientation: C+ through Q, C- through R.
                x_new = (yR - yQ + Abar*xQ - Bbar*xR) / den_xy
                y_new = yQ + Abar * (x_new - xQ)

                v_new = (uR - uQ + Dbar*vQ - Ebar*vR) / den_uv
                u_new = uR + Ebar * (v_new - vR)
            M_new, th_new = Mtheta_from_moc_dimless_uv(u_new, v_new, gamma)
            if not np.isfinite(M_new):
                return None

            # Under-relax all unknowns.  This greatly improves robustness when the
            # first strip is still using coarse AB data.
            x_rel = (1.0 - ANDERSON_FIELD_RELAX) * xP + ANDERSON_FIELD_RELAX * x_new
            y_rel = (1.0 - ANDERSON_FIELD_RELAX) * yP + ANDERSON_FIELD_RELAX * y_new
            M_rel = (1.0 - ANDERSON_FIELD_RELAX) * MP + ANDERSON_FIELD_RELAX * M_new
            th_rel = (1.0 - ANDERSON_FIELD_RELAX) * thP + ANDERSON_FIELD_RELAX * th_new

            err_xy = max(abs(x_rel - xP), abs(y_rel - yP))
            err_st = max(abs(M_rel - MP), abs(th_rel - thP))
            xP, yP, MP, thP = x_rel, y_rel, M_rel, th_rel

            if err_xy < ANDERSON_FIELD_TOL_XY and err_st < ANDERSON_FIELD_TOL_STATE:
                return {"x": xP, "y": yP, "M": MP, "theta": thP, "iters": _it + 1}

        return {"x": xP, "y": yP, "M": MP, "theta": thP, "iters": ANDERSON_FIELD_MAX_ITER}


    # Pick the first downstream bodyside point C.  This version computes only one
    # strip, so C is intentionally close to A; increase ANDERSON_STEP2_BODY_INDEX
    # for a more separated visual diagnostic.
    ANDERSON_STEP2_BODY_INDEX = int(np.clip(ANDERSON_STEP2_BODY_INDEX, 1, len(x_body_moc)-1))
    x_C = float(x_body_moc[ANDERSON_STEP2_BODY_INDEX])
    y_C = float(y_body_moc[ANDERSON_STEP2_BODY_INDEX])
    M_C = float(M_body_moc[ANDERSON_STEP2_BODY_INDEX])
    th_C = float(theta_body_moc[ANDERSON_STEP2_BODY_INDEX])

    # First-strip arrays: j=0 is C on the known upper wall.  j>0 are field points
    # moving away from the known wall toward the lower/cowl side.
    strip_x = [x_C]
    strip_y = [y_C]
    strip_M = [M_C]
    strip_th = [th_C]
    strip_phi = [phi_body_known]
    strip_iters = [0]

    anderson_D_found = False
    anderson_D = {"x": np.nan, "y": np.nan, "M": np.nan, "theta": np.nan, "phi": np.nan, "between": None}

    # March along the first current C+ characteristic through C.  AB[j] supplies the
    # previous-strip C- crossing information, while strip[j-1] supplies the current
    # C+ line. Each segment from strip[j-1] to P[j] contributes to the planar
    # streamfunction.
    last_guess = None
    for j in range(1, min(ANDERSON_STEP2_MAX_POINTS, N_AB + 1)):
        # Anderson fig. 9 topology: the first interior point on the new same-family
        # strip is connected to the A-side endpoint of the previous strip.  Therefore
        # current point j uses previous-strip parent index j-1, not j.
        qidx = j - 1
        if qidx >= N_AB:
            break
        Q = (x_AB_line[qidx], y_AB_line[qidx], M_AB_line[qidx], theta_AB_line[qidx])
        Rpt = (strip_x[-1], strip_y[-1], strip_M[-1], strip_th[-1])
        P = anderson_field_point_planar(Q, Rpt, guess=last_guess, topology="upper_known_to_lower_free")
        if P is None:
            break

        xP = P["x"]; yP = P["y"]; MP = P["M"]; thP = P["theta"]

        # Reject obvious nonphysical jumps.  The strip should remain finite and move
        # away from the known upper body toward the cowl side.
        if not np.all(np.isfinite([xP, yP, MP, thP])):
            break

        # Streamfunction increment from previous strip point to the new field point.
        M_mid = 0.5 * (strip_M[-1] + MP)
        th_mid = 0.5 * (strip_th[-1] + thP)
        rho_mid, u_mid, v_mid, _ = flow_components(M_mid, th_mid, pt_ref_fb, Tt_ref_fb, gamma, R)
        dphi = streamfunction_increment_planar(strip_x[-1], strip_y[-1], xP, yP, rho_mid, u_mid, v_mid)
        phiP = strip_phi[-1] + dphi

        # Store full field point before possible boundary interpolation.
        strip_x.append(xP); strip_y.append(yP); strip_M.append(MP); strip_th.append(thP); strip_phi.append(phiP); strip_iters.append(P["iters"])

        # Your orientation: phi decreases from body to cowl.  The first cowl/free-boundary
        # point D is where the strip crosses phi_ref_lower_cowl.
        phi_prev = strip_phi[-2]
        phi_curr = strip_phi[-1]
        if (phi_prev - phi_ref_lower_cowl) * (phi_curr - phi_ref_lower_cowl) <= 0.0:
            denom = phi_curr - phi_prev
            frac = 0.0 if abs(denom) < 1.0e-300 else (phi_ref_lower_cowl - phi_prev) / denom
            frac = float(np.clip(frac, 0.0, 1.0))
            anderson_D = {
                "x": strip_x[-2] + frac * (strip_x[-1] - strip_x[-2]),
                "y": strip_y[-2] + frac * (strip_y[-1] - strip_y[-2]),
                "M": strip_M[-2] + frac * (strip_M[-1] - strip_M[-2]),
                "theta": strip_th[-2] + frac * (strip_th[-1] - strip_th[-2]),
                "phi": phi_ref_lower_cowl,
                "between": (len(strip_x)-2, len(strip_x)-1),
            }
            anderson_D_found = True
            break

        # Next initial guess: continue in the same local direction.
        if len(strip_x) >= 2:
            last_guess = (
                strip_x[-1] + (strip_x[-1] - strip_x[-2]),
                strip_y[-1] + (strip_y[-1] - strip_y[-2]),
                strip_M[-1],
                strip_th[-1],
            )
        else:
            last_guess = None

    strip_x = np.asarray(strip_x)
    strip_y = np.asarray(strip_y)
    strip_M = np.asarray(strip_M)
    strip_th = np.asarray(strip_th)
    strip_phi = np.asarray(strip_phi)
    strip_iters = np.asarray(strip_iters)


    # --------------------------------------------------------
    # Anderson branch step 3: march the full free-boundary field
    # --------------------------------------------------------
    # The one-strip construction above is retained as a local diagnostic, but the
    # actual Anderson branch now repeats the same operation downstream.  Each strip
    # starts from the prescribed known-wall data on the upper bodyside:
    #
    #   x_body_moc[i], y_body_moc[i], M_body_moc[i], theta_body_moc[i]
    #
    # and is marched from the body toward the lower/cowl side using the previous
    # strip as the datum.  The strip is truncated/interpolated at phi_ref_lower_cowl;
    # those D-points form the Anderson free-boundary wall candidate.
    ANDERSON_FULL_FIELD_ENABLED = True
    ANDERSON_FULL_MAX_STRIPS = len(x_body_moc) - 1
    ANDERSON_FULL_MIN_POINTS_PER_STRIP = 4

    # Respect the cowl straight section: the Anderson free-boundary wall starts at B,
    # the end of the constant-slope cowl segment.  Early candidate wall points that
    # would move upstream of B are discarded rather than allowed to contaminate the
    # wall or the next marching strip.
    ANDERSON_STRICT_COWL_START_AT_B = True
    ANDERSON_WALL_X_TOL = 1.0e-8
    ANDERSON_FULL_STOP_ON_NO_CROSSING = True

    # Find which prescribed body station corresponds to A.  The first full strip is
    # the next downstream prescribed body station after A.
    ANDERSON_A_BODY_INDEX = int(np.nanargmin(np.hypot(x_body_moc - x_body_init, y_body_moc - y_body_init)))
    ANDERSON_FULL_START_BODY_INDEX = max(ANDERSON_A_BODY_INDEX + 1, 1)


    def _make_strip_dict(x, y, M, th, phi=None, name=""):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        M = np.asarray(M, dtype=float)
        th = np.asarray(th, dtype=float)
        if phi is None:
            phi = np.full_like(x, np.nan, dtype=float)
        else:
            phi = np.asarray(phi, dtype=float)
        return {"x": x, "y": y, "M": M, "theta": th, "phi": phi, "name": name}


    def build_anderson_strip_from_previous(body_index, prev_strip, strip_name=""):
        """
        Build one downstream Anderson strip from the prescribed upper-body station
        `body_index` using `prev_strip` as the upstream/previous characteristic.

        Returns a dict containing:
          x,y,M,theta,phi : strip points from body to the interpolated D boundary
          raw_*           : raw lattice points including the bracketing point beyond D
          D               : interpolated free-boundary point, or None
          found_D         : bool
          body_index      : prescribed body station used for the strip
        """
        xC = float(x_body_moc[body_index])
        yC = float(y_body_moc[body_index])
        MC = float(M_body_moc[body_index])
        thC = float(theta_body_moc[body_index])

        sx = [xC]
        sy = [yC]
        sM = [MC]
        sth = [thC]
        sphi = [phi_body_known]
        siters = [0]

        raw_x = [xC]
        raw_y = [yC]
        raw_M = [MC]
        raw_th = [thC]
        raw_phi = [phi_body_known]

        # For plotting physically consistent cross-family characteristics, store
        # the actual opposite-family parent Q used to compute each raw point P.
        # The body point at raw index 0 has no parent.
        raw_parent_x = [np.nan]
        raw_parent_y = [np.nan]
        raw_parent_phi = [np.nan]

        Dpt = None
        last_guess = None
        n_prev = len(prev_strip["x"])

        for j in range(1, n_prev + 1):
            # Anderson fig. 9 topology: AB is the initial same-family characteristic,
            # and the next same-family strip starts at the body point C.  The first
            # interior point on the new strip must be connected by the opposite-family
            # characteristic to the A-side endpoint of the previous strip.
            #
            # Therefore raw/current point j uses previous-strip parent index j-1.
            # The old j -> j mapping skipped the A-side parent and created the growing
            # empty near-wall wedge visible in the debug plots.
            qidx = j - 1
            if qidx >= n_prev:
                break
            Q = (prev_strip["x"][qidx], prev_strip["y"][qidx], prev_strip["M"][qidx], prev_strip["theta"][qidx])
            Rpt = (sx[-1], sy[-1], sM[-1], sth[-1])
            P = anderson_field_point_planar(Q, Rpt, guess=last_guess, topology="upper_known_to_lower_free")
            if P is None:
                break

            xP = float(P["x"]); yP = float(P["y"]); MP = float(P["M"]); thP = float(P["theta"])
            if not np.all(np.isfinite([xP, yP, MP, thP])):
                break

            M_mid = 0.5 * (sM[-1] + MP)
            th_mid = 0.5 * (sth[-1] + thP)
            rho_mid, u_mid, v_mid, _ = flow_components(M_mid, th_mid, pt_ref_fb, Tt_ref_fb, gamma, R)
            dphi = streamfunction_increment_planar(sx[-1], sy[-1], xP, yP, rho_mid, u_mid, v_mid)
            phiP = float(sphi[-1] + dphi)

            raw_x.append(xP); raw_y.append(yP); raw_M.append(MP); raw_th.append(thP); raw_phi.append(phiP)
            raw_parent_x.append(float(Q[0])); raw_parent_y.append(float(Q[1]))
            raw_parent_phi.append(float(prev_strip["phi"][qidx]) if "phi" in prev_strip and qidx < len(prev_strip["phi"]) else np.nan)

            phi_prev = sphi[-1]
            phi_curr = phiP
            crossed = (phi_prev - phi_ref_lower_cowl) * (phi_curr - phi_ref_lower_cowl) <= 0.0

            if crossed:
                denom = phi_curr - phi_prev
                frac = 0.0 if abs(denom) < 1.0e-300 else (phi_ref_lower_cowl - phi_prev) / denom
                frac = float(np.clip(frac, 0.0, 1.0))
                Dpt = {
                    "x": sx[-1] + frac * (xP - sx[-1]),
                    "y": sy[-1] + frac * (yP - sy[-1]),
                    "M": sM[-1] + frac * (MP - sM[-1]),
                    "theta": sth[-1] + frac * (thP - sth[-1]),
                    "phi": phi_ref_lower_cowl,
                    "between": (len(raw_x)-2, len(raw_x)-1),
                    "frac": frac,
                    "body_index": body_index,
                }
                # Truncate the usable strip at D.  The raw arrays retain the point
                # past the boundary for diagnostics, but the next strip should use D
                # as the cowl-side endpoint.
                sx.append(Dpt["x"]); sy.append(Dpt["y"]); sM.append(Dpt["M"]); sth.append(Dpt["theta"]); sphi.append(Dpt["phi"]); siters.append(P.get("iters", 0))
                break

            sx.append(xP); sy.append(yP); sM.append(MP); sth.append(thP); sphi.append(phiP); siters.append(P.get("iters", 0))

            if len(sx) >= 2:
                last_guess = (
                    sx[-1] + (sx[-1] - sx[-2]),
                    sy[-1] + (sy[-1] - sy[-2]),
                    sM[-1],
                    sth[-1],
                )
            else:
                last_guess = None

        # If the regular interior intersections did not quite reach the target
        # streamfunction, extend the last computed strip segment a short distance
        # using the local state/direction. This is a boundary-point closure for the
        # unknown wall: the strip is still generated by Anderson C+/C- field points,
        # and only the final D point is interpolated/extrapolated to phi_ref.
        if Dpt is None and len(sx) >= 2:
            dx_last = sx[-1] - sx[-2]
            dy_last = sy[-1] - sy[-2]
            ds_last = float(np.hypot(dx_last, dy_last))
            remaining_phi = phi_ref_lower_cowl - sphi[-1]
            if ds_last > 1.0e-12 and np.isfinite(remaining_phi):
                tx = dx_last / ds_last
                ty = dy_last / ds_last
                rho_loc, u_loc, v_loc, _ = flow_components(sM[-1], sth[-1], pt_ref_fb, Tt_ref_fb, gamma, R)
                dphi_ds = rho_loc * (u_loc * ty - v_loc * tx)
                if np.isfinite(dphi_ds) and abs(dphi_ds) > 1.0e-12:
                    dl_needed = remaining_phi / dphi_ds
                    # Accept only a modest forward extension. If this trips, the
                    # previous strip is too short or the family orientation is wrong.
                    max_extension = 2.0 * max(ds_last, 0.05)
                    if 0.0 <= dl_needed <= max_extension:
                        xD = sx[-1] + dl_needed * tx
                        yD = sy[-1] + dl_needed * ty
                        Dpt = {
                            "x": float(xD),
                            "y": float(yD),
                            "M": float(sM[-1]),
                            "theta": float(sth[-1]),
                            "phi": float(phi_ref_lower_cowl),
                            "between": (len(raw_x)-1, "extrapolated"),
                            "frac": float(dl_needed / max(ds_last, 1.0e-12)),
                            "body_index": body_index,
                            "closure": "last-segment phi_ref extrapolation",
                        }
                        sx.append(Dpt["x"]); sy.append(Dpt["y"]); sM.append(Dpt["M"]); sth.append(Dpt["theta"]); sphi.append(Dpt["phi"]); siters.append(0)

        strip = _make_strip_dict(sx, sy, sM, sth, sphi, name=strip_name)
        strip.update({
            "raw_x": np.asarray(raw_x, dtype=float),
            "raw_y": np.asarray(raw_y, dtype=float),
            "raw_M": np.asarray(raw_M, dtype=float),
            "raw_theta": np.asarray(raw_th, dtype=float),
            "raw_phi": np.asarray(raw_phi, dtype=float),
            "raw_parent_x": np.asarray(raw_parent_x, dtype=float),
            "raw_parent_y": np.asarray(raw_parent_y, dtype=float),
            "raw_parent_phi": np.asarray(raw_parent_phi, dtype=float),
            "iters": np.asarray(siters, dtype=int),
            "D": Dpt,
            "found_D": Dpt is not None,
            "body_index": int(body_index),
        })
        return strip


    anderson_initial_strip = _make_strip_dict(
        x_AB_line, y_AB_line, M_AB_line, theta_AB_line,
        phi_body_known + phi_AB_cumulative,
        name="AB initial datum",
    )

    anderson_strips = []
    # Strips that were computed immediately after A but whose phi_ref crossing is
    # still upstream of B (or absent) are not part of the accepted free-boundary
    # solution.  We keep them for diagnostics/plotting so the user can see why a
    # visual gap may appear after A.
    anderson_prestart_strips = []
    anderson_skipped_upstream_wall_points = 0
    anderson_skipped_no_crossing_before_first_valid = 0
    anderson_wall_x = [float(x_cowl_cl_end)]
    anderson_wall_y = [float(y_cowl_cl_end)]
    anderson_wall_M = [float(M_AB_line[-1])]
    anderson_wall_theta = [float(theta_AB_line[-1])]
    anderson_wall_phi = [float(phi_ref_lower_cowl)]
    anderson_prev_strip = anderson_initial_strip

    # TX is the end of the prescribed body-compression schedule.
    # SD is detected as the first accepted downstream strip, after TX, that is
    # uniform in both Mach number and flow angle.
    anderson_uniform_tx_strip_index = None
    anderson_uniform_tx_body_index = None
    anderson_uniform_tx_diag = None

    if ANDERSON_FULL_FIELD_ENABLED:
        stop_idx = min(len(x_body_moc), ANDERSON_FULL_START_BODY_INDEX + ANDERSON_FULL_MAX_STRIPS)
        for ib in range(ANDERSON_FULL_START_BODY_INDEX, stop_idx):
            st = build_anderson_strip_from_previous(ib, anderson_prev_strip, strip_name=f"strip body index {ib}")

            Dpt = st["D"] if st["found_D"] else None
            d_is_downstream_of_current_wall = False
            if Dpt is not None:
                d_is_downstream_of_current_wall = (
                    float(Dpt["x"]) >= float(anderson_wall_x[-1]) - ANDERSON_WALL_X_TOL
                    and float(Dpt["x"]) >= float(x_cowl_cl_end) - ANDERSON_WALL_X_TOL
                )

            if Dpt is not None and not d_is_downstream_of_current_wall and ANDERSON_STRICT_COWL_START_AT_B:
                # This is the failure mode seen in the plot: the free-boundary closure
                # tries to create wall points upstream of B, effectively marching back
                # toward the lip.  Do not append the point and do not use this truncated
                # strip as the next marching datum.
                anderson_skipped_upstream_wall_points += 1
                if len(anderson_wall_x) <= 1:
                    anderson_prestart_strips.append(st)
                    # Before the first valid downstream D, keep testing farther body
                    # stations against the original AB datum.
                    continue
                break

            if Dpt is None:
                if len(anderson_wall_x) <= 1:
                    anderson_skipped_no_crossing_before_first_valid += 1
                    anderson_prestart_strips.append(st)
                    continue
                if ANDERSON_FULL_STOP_ON_NO_CROSSING:
                    break
                continue

            # Accept this strip only after its D point has passed the strict B/downstream test.
            anderson_strips.append(st)
            anderson_wall_x.append(float(Dpt["x"]))
            anderson_wall_y.append(float(Dpt["y"]))
            anderson_wall_M.append(float(Dpt["M"]))
            anderson_wall_theta.append(float(Dpt["theta"]))
            anderson_wall_phi.append(float(Dpt["phi"]))

            # After the known-wall compression schedule has reached M_cbTX_target,
            # continue marching with constant body Mach/angle until the *whole strip*
            # is uniform. That first uniform strip is SD.
            if int(st.get("body_index", -1)) >= int(BODY_COMPRESSION_END_INDEX):
                _tx_diag = diagnose_strip_uniformity(st, M_cbTX_target, theta_cbTX)
                if (
                    _tx_diag is not None
                    and _tx_diag["M_max_abs_error"] <= TX_UNIFORM_M_TOL
                    and _tx_diag["theta_max_abs_error_deg"] <= TX_UNIFORM_THETA_TOL_DEG
                ):
                    anderson_uniform_tx_strip_index = len(anderson_strips) - 1
                    anderson_uniform_tx_body_index = int(st.get("body_index", -1))
                    anderson_uniform_tx_diag = dict(_tx_diag)
                    break

            # Stop if the strip collapsed; otherwise use the boundary-truncated strip
            # as the previous strip for the next downstream marching step.
            if len(st["x"]) < ANDERSON_FULL_MIN_POINTS_PER_STRIP:
                break
            anderson_prev_strip = st

    anderson_wall_x = np.asarray(anderson_wall_x, dtype=float)
    anderson_wall_y = np.asarray(anderson_wall_y, dtype=float)
    anderson_wall_M = np.asarray(anderson_wall_M, dtype=float)
    anderson_wall_theta = np.asarray(anderson_wall_theta, dtype=float)
    anderson_wall_phi = np.asarray(anderson_wall_phi, dtype=float)

    # Use the first full-field strip as the canonical step-2 diagnostic arrays so
    # the existing first-strip plots/prints remain synchronized with the full march.
    if len(anderson_strips) > 0:
        st0 = anderson_strips[0]
        strip_x = np.asarray(st0["x"], dtype=float)
        strip_y = np.asarray(st0["y"], dtype=float)
        strip_M = np.asarray(st0["M"], dtype=float)
        strip_th = np.asarray(st0["theta"], dtype=float)
        strip_phi = np.asarray(st0["phi"], dtype=float)
        strip_iters = np.asarray(st0["iters"], dtype=int)
        x_C = float(strip_x[0]); y_C = float(strip_y[0]); M_C = float(strip_M[0]); th_C = float(strip_th[0])
        ANDERSON_STEP2_BODY_INDEX = int(st0["body_index"])
        anderson_D_found = bool(st0["found_D"])
        anderson_D = st0["D"] if st0["D"] is not None else {"x": np.nan, "y": np.nan, "M": np.nan, "theta": np.nan, "phi": np.nan, "between": None}

    # --------------------------------------------------------
    # Final Anderson-only wall and throat/SD geometry
    # --------------------------------------------------------
    # The old compact streamfunction wall generator has been removed in this
    # version. From here on, all internal-cowl geometry is taken from the explicit
    # Anderson finite-difference branch above: AB + downstream C+/C- strips + the
    # phi_ref lower-cowl boundary point on each strip.
    x_cowl_fb = anderson_wall_x.copy()
    y_cowl_fb = anderson_wall_y.copy()

    if len(x_cowl_fb) < 2:
        raise RuntimeError(
            "Anderson branch generated fewer than two cowl/free-boundary points. "
            "Check AB orientation, body spacing, or phi_ref closure."
        )

    # Complete internal cowl for diagnostics/export: constant-slope cowl-lip section
    # from lip to B, followed by the Anderson free-boundary from B onward.
    x_cowl_wall = np.concatenate([[x_cowl_lip], x_cowl_fb])
    y_cowl_wall = np.concatenate([[y_cowl_lip], y_cowl_fb])

    # TX is the prescribed-body target station. SD is the first uniform strip found
    # downstream of TX. If the available cleanout length was insufficient, SD falls
    # back to the last accepted MOC point but is flagged clearly in the printout.
    TX_BODY_INDEX = int(BODY_COMPRESSION_END_INDEX)
    tx_matches = [i for i, st in enumerate(anderson_strips) if int(st.get("body_index", -1)) >= TX_BODY_INDEX]
    TX_STRIP_LIST_INDEX = int(tx_matches[0]) if tx_matches else len(anderson_strips) - 1
    tx_strip = anderson_strips[TX_STRIP_LIST_INDEX]

    if anderson_uniform_tx_strip_index is not None:
        sd_strip = anderson_strips[anderson_uniform_tx_strip_index]
        SD_STRIP_LIST_INDEX = int(anderson_uniform_tx_strip_index)
        SD_BODY_INDEX = int(anderson_uniform_tx_body_index)
        SD_FOUND_BY_UNIFORMITY = True
    else:
        sd_strip = anderson_strips[-1]
        SD_STRIP_LIST_INDEX = len(anderson_strips) - 1
        SD_BODY_INDEX = int(sd_strip.get("body_index", len(x_body_moc) - 1))
        SD_FOUND_BY_UNIFORMITY = False

    # Free-boundary cowl points at TX and SD from phi_ref.
    x_TX = float(x_body_moc[TX_BODY_INDEX])
    y_cbTX = float(y_body_moc[TX_BODY_INDEX])
    x_cowl_TX_moc = float(tx_strip["D"]["x"] if tx_strip.get("D") is not None else tx_strip["x"][-1])
    y_cowl_TX_moc = float(tx_strip["D"]["y"] if tx_strip.get("D") is not None else tx_strip["y"][-1])
    x_cowl_TX = x_cowl_TX_moc
    y_cowl_TX = y_cowl_TX_moc

    x_SD = float(x_body_moc[SD_BODY_INDEX])
    y_cbSD = float(y_body_moc[SD_BODY_INDEX])
    x_cowl_SD = float(sd_strip["D"]["x"] if sd_strip.get("D") is not None else sd_strip["x"][-1])
    y_cowl_SD = float(sd_strip["D"]["y"] if sd_strip.get("D") is not None else sd_strip["y"][-1])

    # Post-SD horizontal outlet extension.
    # Keep the MOC-derived SD point untouched, then extend the cowl horizontally to
    # the vertical outlet plane through the bodyside SD station.  This preserves the
    # outlet height and keeps the extension aligned with the intended theta_cbTX=0
    # uniform state.
    x_cowl_outlet = float(x_SD)
    y_cowl_outlet = float(y_cowl_SD)

    post_sd_extension_dx = x_cowl_outlet - x_cowl_SD
    post_sd_extension_dy = y_cowl_outlet - y_cowl_SD
    post_sd_extension_length = float(np.hypot(post_sd_extension_dx, post_sd_extension_dy))
    post_sd_extension_angle_deg = segment_angle_deg(x_cowl_SD, y_cowl_SD, x_cowl_outlet, y_cowl_outlet) if post_sd_extension_length > 1.0e-12 else np.nan
    POST_SD_EXTENSION_ACTIVE = bool(ADD_HORIZONTAL_COWL_OUTLET_EXTENSION and post_sd_extension_dx > 1.0e-10)

    if POST_SD_EXTENSION_ACTIVE:
        n_ext = max(2, int(N_COWL_OUTLET_EXTENSION_POINTS))
        x_cowl_outlet_extension = np.linspace(x_cowl_SD, x_cowl_outlet, n_ext)
        y_cowl_outlet_extension = np.full(n_ext, y_cowl_SD, dtype=float)
    else:
        x_cowl_outlet_extension = np.asarray([x_cowl_SD], dtype=float)
        y_cowl_outlet_extension = np.asarray([y_cowl_SD], dtype=float)

    # Effective local passage areas normal to the body tangent at TX and SD.
    normal_tx = np.array([np.sin(theta_cbTX), -np.cos(theta_cbTX)])
    h_TX_moc = np.dot(np.array([x_cowl_TX_moc - x_TX, y_cowl_TX_moc - y_cbTX]), normal_tx)
    A_TX_moc = abs(h_TX_moc) * w
    h_SD_moc = np.dot(np.array([x_cowl_SD - x_SD, y_cowl_SD - y_cbSD]), normal_tx)
    A_SD_moc = abs(h_SD_moc) * w

    wall_theta_tmp = np.degrees(np.arctan(dydx_polyline(x_cowl_wall, y_cowl_wall)))

    def local_polyline_tangent_angle_deg(xarr, yarr, idx, *, half_window=3):
        """Least-squares local tangent angle of a polyline near idx.

        This is used for TX/SD diagnostics.  A chord angle from TX to SD is not a
        meaningful Anderson criterion because the free cowl is allowed to curve
        during the wave-cleanout region.  At/after SD, the local tangent should
        approach the uniform-flow wall angle.
        """
        xarr = np.asarray(xarr, dtype=float)
        yarr = np.asarray(yarr, dtype=float)
        if len(xarr) < 2 or len(yarr) < 2:
            return np.nan
        idx = int(np.clip(idx, 0, len(xarr) - 1))
        i0 = max(0, idx - int(half_window))
        i1 = min(len(xarr), idx + int(half_window) + 1)
        if i1 - i0 < 2:
            i0 = max(0, idx - 1)
            i1 = min(len(xarr), idx + 2)
        xx = xarr[i0:i1]
        yy = yarr[i0:i1]
        good = np.isfinite(xx) & np.isfinite(yy)
        xx = xx[good]
        yy = yy[good]
        if len(xx) < 2 or np.nanmax(xx) - np.nanmin(xx) < 1.0e-12:
            return np.nan
        m, b = np.polyfit(xx, yy, 1)
        return float(np.degrees(np.arctan(m)))

    TX_WALL_INDEX = int(min(max(TX_STRIP_LIST_INDEX + 1, 0), len(anderson_wall_x) - 1))
    SD_WALL_INDEX = int(min(max(SD_STRIP_LIST_INDEX + 1, 0), len(anderson_wall_x) - 1))
    theta_cowl_TX_local_deg = local_polyline_tangent_angle_deg(anderson_wall_x, anderson_wall_y, TX_WALL_INDEX, half_window=3)
    theta_cowl_SD_local_deg = local_polyline_tangent_angle_deg(anderson_wall_x, anderson_wall_y, SD_WALL_INDEX, half_window=3)
    theta_cowl_TXSD_chord_deg = segment_angle_deg(x_cowl_TX_moc, y_cowl_TX_moc, x_cowl_SD, y_cowl_SD)

    # Final CAD/CFD cowl wall: MOC free-boundary through SD plus optional horizontal
    # outlet extension. Keep anderson_wall_x/y unchanged for MOC diagnostics.
    x_cowl_wall_moc_only = x_cowl_wall.copy()
    y_cowl_wall_moc_only = y_cowl_wall.copy()
    if POST_SD_EXTENSION_ACTIVE:
        x_cowl_wall = np.concatenate([x_cowl_wall, x_cowl_outlet_extension[1:]])
        y_cowl_wall = np.concatenate([y_cowl_wall, y_cowl_outlet_extension[1:]])

    # Outlet-plane area/height after the horizontal extension. With theta_cbTX=0,
    # this should match the SD height because y_cowl_outlet = y_cowl_SD.
    h_outlet_moc = np.dot(np.array([x_cowl_outlet - x_SD, y_cowl_outlet - y_cbSD]), normal_tx)
    A_outlet_moc = abs(h_outlet_moc) * w

    # Generated effective throat area used for the compression-split closure.
    # TX_body is only the end of the prescribed bodyside schedule; the actual
    # minimum area may occur later, typically at SD/outlet once the cowl has
    # cleaned out and becomes nearly parallel to the bodyside.
    _area_candidates = np.asarray([A_TX_moc, A_SD_moc, A_outlet_moc], dtype=float)
    A_throat_moc = float(np.nanmin(_area_candidates))
    if not np.isfinite(A_throat_moc) or A_throat_moc <= 0.0:
        raise RuntimeError(
            f"Invalid generated throat area A_throat={A_throat_moc!r} "
            f"from A_TX_body={A_TX_moc!r}, A_SD={A_SD_moc!r}, A_outlet={A_outlet_moc!r}."
        )
    external_compression_fraction_actual = float((A0 - A2) / max(A0 - A_throat_moc, 1.0e-300))
    internal_compression_fraction_actual = 1.0 - external_compression_fraction_actual


    # ============================================================
    # FULL-DOMAIN SUBSONIC DIFFUSER / OUTFLOW-NOZZLE GEOMETRY
    # ============================================================
    # These arrays are used by the Pointwise/Glyph connector export and the
    # blocking preview.  The aerodynamic sizing is repeated in the standalone
    # reporting block near the end, but the geometry must be available before the
    # Glyph export happens.
    #
    # NASA's full-diffuser simulations added a converging-diverging nozzle
    # downstream of the engine face.  The nozzle throat area was adjusted to set
    # the inlet back-pressure / flow rate; the paper does not prescribe one fixed
    # inviscid nozzle area ratio.  Therefore this script provides an isentropic
    # choked first guess plus OUTFLOW_NOZZLE_THROAT_AREA_SCALE for tuning.
    def _area_mach_ratio_local(M, gamma=1.4):
        """Isentropic area-Mach relation A/A*."""
        M = float(M)
        if M <= 0.0:
            return np.nan
        return (1.0 / M) * (
            (2.0 / (gamma + 1.0)) * (1.0 + 0.5 * (gamma - 1.0) * M**2)
        ) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))


    def _normal_shock_downstream_mach_local(M1, gamma=1.4):
        """Downstream Mach number behind a normal shock."""
        M1 = float(M1)
        if M1 <= 1.0:
            return np.nan
        return np.sqrt(
            (1.0 + 0.5 * (gamma - 1.0) * M1**2) /
            (gamma * M1**2 - 0.5 * (gamma - 1.0))
        )


    def _smoothstep01_local(t):
        t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
        return 3.0 * t**2 - 2.0 * t**3


    def _smooth_channel_walls(x_start, x_end, h_start, h_end, y_mid, n=120):
        """Return smooth top/bottom walls for a constant-centerline 2-D duct."""
        x = np.linspace(float(x_start), float(x_end), int(max(2, n)))
        t = (x - float(x_start)) / max(float(x_end) - float(x_start), 1.0e-12)
        s01 = _smoothstep01_local(t)
        h = float(h_start) + (float(h_end) - float(h_start)) * s01
        y_top = float(y_mid) + 0.5 * h
        y_bot = float(y_mid) - 0.5 * h
        return x, y_top, y_bot


    FULL_DOMAIN_GEOMETRY_AVAILABLE = False
    x_diff_smooth = None
    y_top_diff_smooth = None
    y_bot_diff_smooth = None
    x_engine_face_eq_conical = np.nan
    y_engine_face_top = np.nan
    y_engine_face_bottom = np.nan
    h_engine_face_constant_width = np.nan
    A_engine_face = np.nan
    y_SD_mid = 0.5 * (float(y_cbSD) + float(y_cowl_outlet))

    # Default nozzle variables for safe summary/plot handling.
    x_nozzle_constant_end = np.nan
    x_nozzle_throat = np.nan
    x_nozzle_exit = np.nan
    h_nozzle_throat = np.nan
    h_nozzle_exit = np.nan
    x_nozzle_const = None
    y_nozzle_const_top = None
    y_nozzle_const_bottom = None
    x_nozzle_conv = None
    y_nozzle_conv_top = None
    y_nozzle_conv_bottom = None
    x_nozzle_div = None
    y_nozzle_div_top = None
    y_nozzle_div_bottom = None

    if INCLUDE_SUBSONIC_DIFFUSER_IN_POINTWISE_EXPORT and ENABLE_SUBSONIC_DIFFUSER_DESIGN:
        M4_for_full_domain = float(M_cbTX_target)
        M5_for_full_domain = _normal_shock_downstream_mach_local(M4_for_full_domain, gamma)
        M_engine_face_target_for_full_domain = float(ENGINE_FACE_MACH_TARGET)

        if not np.isfinite(M5_for_full_domain) or M5_for_full_domain <= 0.0:
            raise RuntimeError("Full-domain diffuser export requires a valid post-normal-shock Mach number.")
        if M_engine_face_target_for_full_domain <= 0.0 or M_engine_face_target_for_full_domain >= 1.0:
            raise RuntimeError("ENGINE_FACE_MACH_TARGET must be subsonic for full-domain diffuser export.")

        h_SD_diffuser = abs(float(y_cbSD - y_cowl_outlet))
        A_SD_diffuser = w * h_SD_diffuser

        area_mach_5_for_full_domain = _area_mach_ratio_local(M5_for_full_domain, gamma)
        area_mach_engine_face_for_full_domain = _area_mach_ratio_local(M_engine_face_target_for_full_domain, gamma)
        A_engine_face = A_SD_diffuser * (area_mach_engine_face_for_full_domain / area_mach_5_for_full_domain)
        h_engine_face_constant_width = A_engine_face / w

        alpha_eq = np.deg2rad(float(SUBSONIC_DIFFUSER_EQ_CONICAL_ANGLE_DEG))
        D_eq_SD = np.sqrt(4.0 * A_SD_diffuser / np.pi)
        D_eq_engine_face = np.sqrt(4.0 * A_engine_face / np.pi)
        if alpha_eq <= 0.0:
            raise RuntimeError("SUBSONIC_DIFFUSER_EQ_CONICAL_ANGLE_DEG must be positive for full-domain export.")
        L_subsonic_diffuser_eq_conical = (0.5 * D_eq_engine_face - 0.5 * D_eq_SD) / np.tan(alpha_eq)
        if not np.isfinite(L_subsonic_diffuser_eq_conical) or L_subsonic_diffuser_eq_conical <= 0.0:
            raise RuntimeError("Computed non-positive subsonic diffuser length for full-domain export.")

        x_engine_face_eq_conical = float(x_SD + L_subsonic_diffuser_eq_conical)
        y_engine_face_top = y_SD_mid + 0.5 * h_engine_face_constant_width
        y_engine_face_bottom = y_SD_mid - 0.5 * h_engine_face_constant_width

        x_diff_smooth, y_top_diff_smooth, y_bot_diff_smooth = _smooth_channel_walls(
            x_SD,
            x_engine_face_eq_conical,
            h_SD_diffuser,
            h_engine_face_constant_width,
            y_SD_mid,
            n=200,
        )

        if INCLUDE_OUTFLOW_NOZZLE_IN_POINTWISE_EXPORT:
            # Isentropic choked-nozzle first guess from the engine-face Mach.
            # Since A_engine/A* = area_mach_engine_face, A* is the choked throat area.
            A_nozzle_throat_isentropic = A_engine_face / area_mach_engine_face_for_full_domain
            A_nozzle_throat = float(OUTFLOW_NOZZLE_THROAT_AREA_SCALE) * A_nozzle_throat_isentropic
            h_nozzle_throat = A_nozzle_throat / w
            h_nozzle_exit = h_nozzle_throat * float(OUTFLOW_NOZZLE_EXIT_TO_THROAT_HEIGHT_RATIO)

            L_nozzle_const = float(OUTFLOW_NOZZLE_CONSTANT_LENGTH_FACTOR) * h_engine_face_constant_width
            L_nozzle_conv = float(OUTFLOW_NOZZLE_CONVERGING_LENGTH_FACTOR) * h_engine_face_constant_width
            L_nozzle_div = float(OUTFLOW_NOZZLE_DIVERGING_LENGTH_FACTOR) * h_engine_face_constant_width

            x_nozzle_constant_end = x_engine_face_eq_conical + L_nozzle_const
            x_nozzle_throat = x_nozzle_constant_end + L_nozzle_conv
            x_nozzle_exit = x_nozzle_throat + L_nozzle_div

            x_nozzle_const = np.asarray([x_engine_face_eq_conical, x_nozzle_constant_end], dtype=float)
            y_nozzle_const_top = np.asarray([y_engine_face_top, y_engine_face_top], dtype=float)
            y_nozzle_const_bottom = np.asarray([y_engine_face_bottom, y_engine_face_bottom], dtype=float)

            x_nozzle_conv, y_nozzle_conv_top, y_nozzle_conv_bottom = _smooth_channel_walls(
                x_nozzle_constant_end,
                x_nozzle_throat,
                h_engine_face_constant_width,
                h_nozzle_throat,
                y_SD_mid,
                n=OUTFLOW_NOZZLE_N_SMOOTH,
            )
            x_nozzle_div, y_nozzle_div_top, y_nozzle_div_bottom = _smooth_channel_walls(
                x_nozzle_throat,
                x_nozzle_exit,
                h_nozzle_throat,
                h_nozzle_exit,
                y_SD_mid,
                n=OUTFLOW_NOZZLE_N_SMOOTH,
            )

        FULL_DOMAIN_GEOMETRY_AVAILABLE = True

        print("\n--- Full-domain diffuser/nozzle geometry for Pointwise export ---")
        print(f"full-domain diffuser export      = {INCLUDE_SUBSONIC_DIFFUSER_IN_POINTWISE_EXPORT}")
        print(f"outflow nozzle export            = {INCLUDE_OUTFLOW_NOZZLE_IN_POINTWISE_EXPORT}")
        print(f"engine-face x                    = {x_engine_face_eq_conical:.6f} m")
        print(f"engine-face height               = {h_engine_face_constant_width:.6f} m")
        print(f"engine-face area                 = {A_engine_face:.6f} m^2")
        if INCLUDE_OUTFLOW_NOZZLE_IN_POINTWISE_EXPORT:
            print(f"nozzle constant-section end x    = {x_nozzle_constant_end:.6f} m  [internal station, no blocking split]")
            print(f"nozzle throat x                  = {x_nozzle_throat:.6f} m  [internal station, no blocking split]")
            print(f"nozzle throat height             = {h_nozzle_throat:.6f} m")
            print(f"nozzle exit x                    = {x_nozzle_exit:.6f} m")
            print(f"nozzle exit height               = {h_nozzle_exit:.6f} m")


    # ============================================================
    # WALL y+ / FIRST-CELL-HEIGHT ESTIMATES
    # ============================================================
    def _rectangular_hydraulic_diameter(width, height):
        """Hydraulic diameter for a rectangular duct, D_h = 4A/P."""
        width = float(width)
        height = abs(float(height))
        if width <= 0.0 or height <= 0.0:
            return np.nan
        return 4.0 * width * height / (2.0 * (width + height))


    def _wall_yplus_case(name, model, U, T, rho, M, L_ref, wall_length=None, hydraulic_diameter=None):
        internal = str(model).lower().startswith("channel") or str(model).lower().startswith("internal")
        mu, Re, Cf, dy = wall_spacing_bundle(
            U=float(U),
            T=float(T),
            rho=float(rho),
            M=float(M),
            gamma=gamma,
            R=R,
            L_ref=float(L_ref),
            y_plus=float(YPLUS_TARGET),
            internal=internal,
        )
        return {
            "name": str(name),
            "model": "channel" if internal else "flat plate",
            "M_ref": float(M),
            "U_ref": float(U),
            "T_ref": float(T),
            "rho_ref": float(rho),
            "L_ref": float(L_ref),
            "wall_length": float(wall_length) if wall_length is not None else float(L_ref),
            "hydraulic_diameter": float(hydraulic_diameter) if hydraulic_diameter is not None else np.nan,
            "mu": float(mu),
            "Re": float(Re),
            "Cf": float(Cf),
            "dy_yplus": float(dy),
        }


    wall_yplus_estimates = []
    wall_yplus_recommended_dy = np.nan

    if ENABLE_WALL_YPLUS_ESTIMATE:
        # True wall lengths of the external ramps.  L1r and L2r are axial
        # x-extensions in the current geometry construction, not surface lengths.
        L_ramp1_wall = float(np.hypot(L1r, h1r))
        L_ramp2_wall = float(np.hypot(L2r, h2r))
        L_ramp12_cumulative_wall = L_ramp1_wall + L_ramp2_wall

        wall_yplus_estimates.append(_wall_yplus_case(
            "external ramp 1", "flat plate",
            U=best["u1"], T=best["T1"], rho=best["rho1"], M=best["M1"],
            L_ref=L_ramp1_wall, wall_length=L_ramp1_wall,
        ))

        wall_yplus_estimates.append(_wall_yplus_case(
            "external ramp 2 local", "flat plate",
            U=best["u2"], T=best["T2"], rho=best["rho2"], M=best["M2"],
            L_ref=L_ramp2_wall, wall_length=L_ramp2_wall,
        ))

        if YPLUS_REPORT_RAMP2_CUMULATIVE:
            wall_yplus_estimates.append(_wall_yplus_case(
                "external ramp 2 cumulative", "flat plate",
                U=best["u2"], T=best["T2"], rho=best["rho2"], M=best["M2"],
                L_ref=L_ramp12_cumulative_wall, wall_length=L_ramp12_cumulative_wall,
            ))

        # True wall arclengths for the generated internal geometry.
        # Bodyside: ramp-2 internal continuation -> shoulder -> TX -> selected SD.
        x_body_internal_wall = np.concatenate([
            np.asarray([x_internal_start, x_cbsh_start], dtype=float),
            np.asarray(x_shoulder[1:], dtype=float),
            np.asarray([x_TX, x_SD], dtype=float),
        ])
        y_body_internal_wall = np.concatenate([
            np.asarray([y_internal_start, y_cbsh_start], dtype=float),
            np.asarray(y_shoulder[1:], dtype=float),
            np.asarray([y_cbTX, y_cbSD], dtype=float),
        ])
        L_body_internal_wall = float(cumulative_arclength(x_body_internal_wall, y_body_internal_wall)[-1])

        # Cowl: cowl lip -> MOC/free-boundary wall -> optional outlet extension.
        L_cowl_internal_wall = float(cumulative_arclength(x_cowl_wall, y_cowl_wall)[-1])

        h_entry = abs(float(A2 / w))
        h_throat = abs(float(A_throat_moc / w))

        # Internal 2-D channel reference length.
        # This intentionally follows the older design.py convention:
        #   Lref_3_int = hthroat
        #   Lref_4     = hthroat
        # rather than using a 3-D rectangular-duct hydraulic diameter.
        L_ref_internal_entry = h_entry
        L_ref_internal_throat = h_throat

        # Internal-entry representative state: station 3, after the cowl shock.
        wall_yplus_estimates.append(_wall_yplus_case(
            "internal body, entry state", "channel",
            U=u3, T=T3, rho=rho3, M=M3,
            L_ref=L_ref_internal_entry, wall_length=L_body_internal_wall, hydraulic_diameter=np.nan,
        ))
        wall_yplus_estimates.append(_wall_yplus_case(
            "internal cowl, entry state", "channel",
            U=u3, T=T3, rho=rho3, M=M3,
            L_ref=L_ref_internal_entry, wall_length=L_cowl_internal_wall, hydraulic_diameter=np.nan,
        ))

        # Throat/TX representative state.  This assumes the post-cowl-shock total
        # pressure/temperature remain the reference values through the inviscid MOC
        # compression schedule.
        p_yplus_tx, T_yplus_tx, rho_yplus_tx, a_yplus_tx, u_yplus_tx = static_state_from_M_pt_Tt(
            M_cbTX_target, pt3, Tt3, gamma, R
        )
        wall_yplus_estimates.append(_wall_yplus_case(
            "internal body, throat state", "channel",
            U=u_yplus_tx, T=T_yplus_tx, rho=rho_yplus_tx, M=M_cbTX_target,
            L_ref=L_ref_internal_throat, wall_length=L_body_internal_wall, hydraulic_diameter=np.nan,
        ))
        wall_yplus_estimates.append(_wall_yplus_case(
            "internal cowl, throat state", "channel",
            U=u_yplus_tx, T=T_yplus_tx, rho=rho_yplus_tx, M=M_cbTX_target,
            L_ref=L_ref_internal_throat, wall_length=L_cowl_internal_wall, hydraulic_diameter=np.nan,
        ))

        dy_values = [row["dy_yplus"] for row in wall_yplus_estimates if np.isfinite(row.get("dy_yplus", np.nan))]
        if dy_values:
            wall_yplus_recommended_dy = float(np.nanmin(dy_values))

        print("\n--- Wall y+ / first-cell-height estimate ---")
        print(f"target y+                            = {YPLUS_TARGET:.3f}")
        print("section                         model          L_wall [m]     L_ref [m]      M_ref          Re           Cf       dy [m]")
        for row in wall_yplus_estimates:
            print(
                f"{row['name']:<31s} {row['model']:<12s} "
                f"{row['wall_length']:11.4f} {row['L_ref']:13.5g} "
                f"{row['M_ref']:10.4f} {row['Re']:12.4e} {row['Cf']:10.4e} {row['dy_yplus']:11.4e}"
            )
        if np.isfinite(wall_yplus_recommended_dy):
            print(f"recommended first-cell height       = {wall_yplus_recommended_dy:.4e} m  (minimum over listed estimates)")


    # ============================================================
    # INITIAL BLOCKING / DOMAIN CONNECTORS FOR POINTWISE SETUP
    # ============================================================
    # Coordinate convention: origin remains at the ramp-1 start, (x0, y0) = (0, 0).
    # The lower reference boundary for the first external-compression blocks is the
    # cowl-lip height, y = -h0.  These connectors are intentionally separate from
    # the physical-wall export so they can later become Pointwise connectors/Glyph
    # objects without polluting the wall geometry.

    def _interp_y_on_polyline_at_x(x_query, x_poly, y_poly, *, name="polyline"):
        """Interpolate y(x_query) on a mostly x-monotonic polyline.

        The cowl wall is generated as an ordered wall curve with increasing x for the
        present inlet geometry.  This helper sorts by x and collapses duplicate x
        values, which makes the vertical blocking intersection robust enough for
        plotting/export of meshing guide connectors.
        """
        x_poly = np.asarray(x_poly, dtype=float).ravel()
        y_poly = np.asarray(y_poly, dtype=float).ravel()
        ok = np.isfinite(x_poly) & np.isfinite(y_poly)
        x_poly = x_poly[ok]
        y_poly = y_poly[ok]
        if len(x_poly) < 2:
            raise RuntimeError(f"Cannot interpolate on {name}: fewer than two finite points.")

        order = np.argsort(x_poly)
        xs = x_poly[order]
        ys = y_poly[order]

        # Collapse duplicate/nearly duplicate x-locations by averaging y.
        x_unique = []
        y_unique = []
        i = 0
        tol_x = 1.0e-10
        while i < len(xs):
            j = i + 1
            while j < len(xs) and abs(xs[j] - xs[i]) <= tol_x:
                j += 1
            x_unique.append(float(np.mean(xs[i:j])))
            y_unique.append(float(np.mean(ys[i:j])))
            i = j

        x_unique = np.asarray(x_unique, dtype=float)
        y_unique = np.asarray(y_unique, dtype=float)
        xq = float(x_query)
        if xq < x_unique[0] - 1.0e-9 or xq > x_unique[-1] + 1.0e-9:
            raise RuntimeError(
                f"Requested x={xq:.6f} for {name} is outside available range "
                f"[{x_unique[0]:.6f}, {x_unique[-1]:.6f}]."
            )
        return float(np.interp(xq, x_unique, y_unique))


    # External blocking reference points.
    x_block_left = float(x0)
    y_block_top_left = float(y0)
    y_block_lower = float(-h0)

    # Undisturbed inlet block upstream of ramp 1.
    # This block starts 4 m upstream of the ramp-1 leading edge and spans from
    # y=0 down to the cowl-lip/reference height y=-h0.
    UPSTREAM_INLET_BLOCK_LENGTH = 4.0  # [m]
    x_block_upstream_left = float(x0 - UPSTREAM_INLET_BLOCK_LENGTH)
    y_block_upstream_top = float(y0)
    y_block_upstream_lower = float(-h0)

    x_block_ramp1_end = float(x_ramp2_start)
    y_block_ramp1_end = float(y_ramp2_start)

    x_block_ramp1_lower = float(x_ramp2_start)
    y_block_ramp1_lower = float(-h0)

    x_block_cowl_lip = float(x_cowl_lip)
    y_block_cowl_lip = float(y_cowl_lip)

    x_block_ramp2_end = float(x_ramp2_end)
    y_block_ramp2_end = float(y_ramp2_end)

    # Vertical split from the end of the shoulder-straight segment to the cowl wall.
    x_block_shoulder_straight_end = float(x1_sh)
    y_block_shoulder_straight_end = float(y1_sh)
    y_block_cowl_at_shoulder_straight_end = _interp_y_on_polyline_at_x(
        x_block_shoulder_straight_end,
        x_cowl_wall,
        y_cowl_wall,
        name="final cowl wall for shoulder-straight blocking split",
    )

    # Named blocking connectors.  Each entry is a pair of arrays so it can later be
    # reused directly by a Pointwise/Glyph export routine.
    blocking_connectors = {
        "BND_upstream_top_to_ramp1_start": (
            np.asarray([x_block_upstream_left, x_block_left], dtype=float),
            np.asarray([y_block_upstream_top, y_block_top_left], dtype=float),
        ),
        "BND_upstream_left_vertical": (
            np.asarray([x_block_upstream_left, x_block_upstream_left], dtype=float),
            np.asarray([y_block_upstream_top, y_block_upstream_lower], dtype=float),
        ),
        "BND_upstream_bottom_to_ramp1_lower": (
            np.asarray([x_block_upstream_left, x_block_left], dtype=float),
            np.asarray([y_block_upstream_lower, y_block_lower], dtype=float),
        ),
        "BND_left_ramp1_start_to_cowl_height": (
            np.asarray([x_block_left, x_block_left], dtype=float),
            np.asarray([y_block_top_left, y_block_lower], dtype=float),
        ),
        "BND_vertical_ramp1_end_to_cowl_height": (
            np.asarray([x_block_ramp1_end, x_block_ramp1_end], dtype=float),
            np.asarray([y_block_ramp1_end, y_block_lower], dtype=float),
        ),
        "BND_bottom_first_block": (
            np.asarray([x_block_left, x_block_ramp1_end], dtype=float),
            np.asarray([y_block_lower, y_block_lower], dtype=float),
        ),
        "BND_cowl_lip_to_ramp2_end": (
            np.asarray([x_block_cowl_lip, x_block_ramp2_end], dtype=float),
            np.asarray([y_block_cowl_lip, y_block_ramp2_end], dtype=float),
        ),
        "BND_bottom_ramp1_end_to_cowl_lip": (
            np.asarray([x_block_ramp1_lower, x_block_cowl_lip], dtype=float),
            np.asarray([y_block_lower, y_block_lower], dtype=float),
        ),
        "BND_vertical_shoulder_straight_end_to_cowl": (
            np.asarray([x_block_shoulder_straight_end, x_block_shoulder_straight_end], dtype=float),
            np.asarray([y_block_shoulder_straight_end, y_block_cowl_at_shoulder_straight_end], dtype=float),
        ),
        "BND_vertical_SD_body_to_cowl_extension": (
            np.asarray([x_SD, x_cowl_outlet], dtype=float),
            np.asarray([y_cbSD, y_cowl_outlet], dtype=float),
        ),
    }

    if FULL_DOMAIN_GEOMETRY_AVAILABLE:
        blocking_connectors.update({
            "BND_engine_face_plane": (
                np.asarray([x_engine_face_eq_conical, x_engine_face_eq_conical], dtype=float),
                np.asarray([y_engine_face_bottom, y_engine_face_top], dtype=float),
            ),
        })

        if INCLUDE_OUTFLOW_NOZZLE_IN_POINTWISE_EXPORT:
            # The complete outflow nozzle is intended as ONE downstream block.
            # Therefore only the nozzle-exit plane is exported as a blocking edge.
            # The internal constant-area end and throat remain embedded in the
            # nozzle-wall connector geometry and do not split the nozzle block.
            blocking_connectors.update({
                "BND_nozzle_exit_plane": (
                    np.asarray([x_nozzle_exit, x_nozzle_exit], dtype=float),
                    np.asarray([y_nozzle_div_bottom[-1], y_nozzle_div_top[-1]], dtype=float),
                ),
            })

    print("\n--- Initial blocking connectors ---")
    print("blocking coordinate origin       = ramp-1 start, (0, 0)")
    print(f"upstream inlet block length      = {UPSTREAM_INLET_BLOCK_LENGTH:.6f} m")
    print(f"upstream inlet left boundary x   = {x_block_upstream_left:.6f} m")
    print(f"lower external-block y-level     = {-h0:.6f} m")
    print(f"shoulder-straight split x        = {x_block_shoulder_straight_end:.6f} m")
    print(f"cowl intersection at split       = ({x_block_shoulder_straight_end:.6f}, {y_block_cowl_at_shoulder_straight_end:.6f}) m")
    print(f"SD outlet connector              = ({x_SD:.6f}, {y_cbSD:.6f}) -> ({x_cowl_outlet:.6f}, {y_cowl_outlet:.6f}) m")
    print(f"number of blocking connectors    = {len(blocking_connectors)}")
    if FULL_DOMAIN_GEOMETRY_AVAILABLE:
        print(f"engine-face connector            = x={x_engine_face_eq_conical:.6f} m")
    if FULL_DOMAIN_GEOMETRY_AVAILABLE and INCLUDE_OUTFLOW_NOZZLE_IN_POINTWISE_EXPORT:
        print(f"nozzle treated as one block       = True")
        print(f"nozzle constant end x             = {x_nozzle_constant_end:.6f} m   [internal station, no blocking split]")
        print(f"nozzle throat x                   = {x_nozzle_throat:.6f} m   [internal station, no blocking split]")
        print(f"nozzle outlet x                   = {x_nozzle_exit:.6f} m")


    # ============================================================
    # POINTWISE GLYPH CONNECTOR EXPORT
    # ============================================================
    # The dictionaries below are the meshing source of truth for the current reduced
    # supersonic-inlet geometry.  They implement the cleaned blocking topology:
    #   - internal ramp-2 continuation + straight shoulder are one Pointwise connector
    #   - shoulder turn + shoulder-to-TX + TX-to-SD are one Pointwise connector
    #   - cowl wall is split at the vertical shoulder-straight blocking line
    #     and grouped into left/right Pointwise connectors
    #
    # Geometry preservation policy:
    #   A Pointwise connector may contain multiple internal segments.  For exact
    #   preservation of the Python-generated sampled geometry, the Glyph writer below
    #   writes each consecutive point pair as a straight SegmentSpline segment inside
    #   ONE named Pointwise connector.  This avoids hundreds of separate connectors,
    #   but it does not smooth/refit the geometry.


    def _clean_xy_for_connector(x, y, *, tol=1.0e-12):
        """Return finite x/y arrays with consecutive duplicate points removed."""
        x = np.asarray(x, dtype=float).ravel()
        y = np.asarray(y, dtype=float).ravel()
        ok = np.isfinite(x) & np.isfinite(y)
        x = x[ok]
        y = y[ok]
        if len(x) < 2:
            raise RuntimeError("Connector segment has fewer than two finite points.")

        keep = [0]
        for i in range(1, len(x)):
            if np.hypot(x[i] - x[keep[-1]], y[i] - y[keep[-1]]) > tol:
                keep.append(i)
        x = x[keep]
        y = y[keep]
        if len(x) < 2:
            raise RuntimeError("Connector segment collapsed to fewer than two unique points.")
        return x, y


    def _concat_xy_segments(*segments, tol=1.0e-12):
        """Concatenate several x/y segments while removing duplicate junctions."""
        xs = []
        ys = []
        for x, y in segments:
            x, y = _clean_xy_for_connector(x, y, tol=tol)
            if xs and np.hypot(float(x[0]) - xs[-1], float(y[0]) - ys[-1]) <= tol:
                x = x[1:]
                y = y[1:]
            xs.extend([float(v) for v in x])
            ys.extend([float(v) for v in y])
        return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


    def _split_x_monotonic_polyline_at_x(x, y, x_split, *, name="polyline", tol=1.0e-12):
        """Split an ordered, mostly x-monotonic polyline at x=x_split.

        If x_split is not already a vertex, an interpolated point is inserted on the
        existing polyline segment.  This preserves the piecewise-linear geometry of
        the exported connector exactly.
        """
        x, y = _clean_xy_for_connector(x, y, tol=tol)
        xq = float(x_split)

        xmin = float(np.min(x))
        xmax = float(np.max(x))
        if xq < xmin - 1.0e-9 or xq > xmax + 1.0e-9:
            raise RuntimeError(
                f"Cannot split {name} at x={xq:.6f}; available x-range is "
                f"[{xmin:.6f}, {xmax:.6f}]."
            )

        # Exact/almost-exact vertex hit.
        close = np.where(np.abs(x - xq) <= 1.0e-10)[0]
        if len(close) > 0:
            idx = int(close[0])
            xs = float(x[idx])
            ys = float(y[idx])
            left_x = x[:idx + 1].copy()
            left_y = y[:idx + 1].copy()
            right_x = x[idx:].copy()
            right_y = y[idx:].copy()
            left_x[-1] = xs
            right_x[0] = xs
            left_y[-1] = ys
            right_y[0] = ys
            return left_x, left_y, right_x, right_y, xs, ys

        # Find the ordered segment crossing xq.  The wall is expected to be ordered
        # downstream, but this test accepts either local x direction.
        for i in range(len(x) - 1):
            x0i = float(x[i])
            x1i = float(x[i + 1])
            if (x0i - xq) * (x1i - xq) <= 0.0 and abs(x1i - x0i) > tol:
                t = (xq - x0i) / (x1i - x0i)
                if -1.0e-10 <= t <= 1.0 + 1.0e-10:
                    t = float(np.clip(t, 0.0, 1.0))
                    yq = float(y[i] + t * (y[i + 1] - y[i]))
                    left_x = np.concatenate([x[:i + 1], [xq]])
                    left_y = np.concatenate([y[:i + 1], [yq]])
                    right_x = np.concatenate([[xq], x[i + 1:]])
                    right_y = np.concatenate([[yq], y[i + 1:]])
                    return left_x, left_y, right_x, right_y, xq, yq

        raise RuntimeError(f"Could not locate segment for split of {name} at x={xq:.6f}.")


    def _polyline_arclength(x, y, *, tol=1.0e-12):
        """Return cumulative arclength for a cleaned connector polyline."""
        x, y = _clean_xy_for_connector(x, y, tol=tol)
        ds = np.hypot(np.diff(x), np.diff(y))
        return x, y, np.concatenate([[0.0], np.cumsum(ds)])


    def _arclength_at_x_on_polyline(x, y, x_query, *, name="polyline", tol=1.0e-12):
        """Return arclength station where an x-monotonic polyline crosses x_query."""
        x, y, s = _polyline_arclength(x, y, tol=tol)
        xq = float(x_query)
        xmin = float(np.min(x))
        xmax = float(np.max(x))
        if xq < xmin - 1.0e-9 or xq > xmax + 1.0e-9:
            raise RuntimeError(
                f"Cannot locate x={xq:.6f} on {name}; available x-range is "
                f"[{xmin:.6f}, {xmax:.6f}]."
            )

        close = np.where(np.abs(x - xq) <= 1.0e-10)[0]
        if len(close) > 0:
            return float(s[int(close[0])])

        for i in range(len(x) - 1):
            x0i = float(x[i])
            x1i = float(x[i + 1])
            if (x0i - xq) * (x1i - xq) <= 0.0 and abs(x1i - x0i) > tol:
                t = float(np.clip((xq - x0i) / (x1i - x0i), 0.0, 1.0))
                return float(s[i] + t * (s[i + 1] - s[i]))

        raise RuntimeError(f"Could not locate arclength station for x={xq:.6f} on {name}.")


    def _point_on_polyline_at_s(x, y, s_query, *, tol=1.0e-12):
        """Interpolate an x/y point at an arclength station on a cleaned polyline."""
        x, y, s = _polyline_arclength(x, y, tol=tol)
        sq = float(np.clip(s_query, 0.0, float(s[-1])))
        if sq <= 0.0:
            return float(x[0]), float(y[0])
        if sq >= float(s[-1]):
            return float(x[-1]), float(y[-1])

        i = int(np.searchsorted(s, sq, side="right") - 1)
        i = max(0, min(i, len(x) - 2))
        ds = float(s[i + 1] - s[i])
        t = 0.0 if ds <= tol else float((sq - s[i]) / ds)
        return float(x[i] + t * (x[i + 1] - x[i])), float(y[i] + t * (y[i + 1] - y[i]))


    def _polyline_interval_by_arclength(x, y, s0, s1, *, tol=1.0e-12):
        """Extract a connector sub-polyline between two arclength stations."""
        x, y, s = _polyline_arclength(x, y, tol=tol)
        st = float(np.clip(min(s0, s1), 0.0, float(s[-1])))
        en = float(np.clip(max(s0, s1), 0.0, float(s[-1])))
        if en - st <= tol:
            return None

        pts_x = []
        pts_y = []

        xst, yst = _point_on_polyline_at_s(x, y, st, tol=tol)
        pts_x.append(xst)
        pts_y.append(yst)

        internal = np.where((s > st + tol) & (s < en - tol))[0]
        for idx in internal:
            pts_x.append(float(x[idx]))
            pts_y.append(float(y[idx]))

        xen, yen = _point_on_polyline_at_s(x, y, en, tol=tol)
        pts_x.append(xen)
        pts_y.append(yen)

        return _clean_xy_for_connector(np.asarray(pts_x, dtype=float), np.asarray(pts_y, dtype=float), tol=tol)


    def _add_connector_if_nonzero(connector_dict, name, x, y, *, tol=1.0e-12):
        """Add a connector if it has at least two distinct points and nonzero length."""
        x, y = _clean_xy_for_connector(x, y, tol=tol)
        if np.sum(np.hypot(np.diff(x), np.diff(y))) <= tol:
            return False
        connector_dict[name] = (x, y)
        return True


    def _add_polyline_split_by_arclength(connector_dict, prefix, x, y, named_intervals, *, tol=1.0e-12):
        """Split one wall curve into named connector intervals.

        named_intervals is an ordered list of (name, s0, s1).  It is used here
        only for marker splitting, so the geometry points are copied/interpolated
        from the original wall polyline without changing the wall shape.
        """
        for suffix, s0, s1 in named_intervals:
            seg = _polyline_interval_by_arclength(x, y, s0, s1, tol=tol)
            if seg is None:
                continue
            _add_connector_if_nonzero(connector_dict, f"{prefix}{suffix}", seg[0], seg[1], tol=tol)


    # Final full cowl wall used for Pointwise grouping.  This includes the straight
    # cowl-lip section, the Anderson/MOC cowl wall, and the optional horizontal SD
    # extension.  It is then split at the shoulder-straight blocking line.
    _x_cowl_full_for_glyph = np.asarray(x_cowl_wall, dtype=float)
    _y_cowl_full_for_glyph = np.asarray(y_cowl_wall, dtype=float)
    (
        x_cowl_left_to_split,
        y_cowl_left_to_split,
        x_cowl_split_to_SD,
        y_cowl_split_to_SD,
        x_cowl_split_for_glyph,
        y_cowl_split_for_glyph,
    ) = _split_x_monotonic_polyline_at_x(
        _x_cowl_full_for_glyph,
        _y_cowl_full_for_glyph,
        x_block_shoulder_straight_end,
        name="final cowl wall for Pointwise connector split",
    )

    # Keep the blocking vertical exactly attached to the same split point used in the
    # grouped cowl connectors.  This avoids a tiny mismatch caused by two independent
    # interpolations.
    blocking_connectors["BND_vertical_shoulder_straight_end_to_cowl"] = (
        np.asarray([x_block_shoulder_straight_end, x_cowl_split_for_glyph], dtype=float),
        np.asarray([y_block_shoulder_straight_end, y_cowl_split_for_glyph], dtype=float),
    )
    y_block_cowl_at_shoulder_straight_end = float(y_cowl_split_for_glyph)

    # Grouped wall connectors following the blocking topology.  Each entry is a
    # single x/y point sequence, exported as ONE Pointwise connector.
    x_body_internal_to_shoulder_straight, y_body_internal_to_shoulder_straight = _concat_xy_segments(
        (np.asarray([x_internal_start, x_cbsh_start], dtype=float), np.asarray([y_internal_start, y_cbsh_start], dtype=float)),
        (np.asarray([x0_sh, x1_sh], dtype=float), np.asarray([y0_sh, y1_sh], dtype=float)),
    )

    x_body_shoulder_turn_to_SD, y_body_shoulder_turn_to_SD = _concat_xy_segments(
        (np.asarray(x_shoulder_turn, dtype=float), np.asarray(y_shoulder_turn, dtype=float)),
        (np.asarray([x_cbsh_end, x_TX], dtype=float), np.asarray([y_cbsh_end, y_cbTX], dtype=float)),
        (np.asarray([x_TX, x_SD], dtype=float), np.asarray([y_cbTX, y_cbSD], dtype=float)),
    )

    pointwise_wall_connectors = {}

    # Baseline walls that are not affected by bleed-marker splitting.
    pointwise_wall_connectors.update({
        "WALL_ramp_1": (
            np.asarray([x0, x_ramp2_start], dtype=float),
            np.asarray([y0, y_ramp2_start], dtype=float),
        ),
        "WALL_ramp_2_external": (
            np.asarray([x_ramp2_start, x_ramp2_end], dtype=float),
            np.asarray([y_ramp2_start, y_ramp2_end], dtype=float),
        ),
        "WALL_cowl_lip_to_shoulder_split": (
            x_cowl_left_to_split,
            y_cowl_left_to_split,
        ),
    })

    bleed_connector_summaries = []

    if ENABLE_POINTWISE_BLEED_CONNECTOR_SPLITS:
        # ------------------------------------------------------------
        # Bleed 1: bodyside bleed centered around cowl-shock/body hit
        # ------------------------------------------------------------
        # The upstream part lies on the last BLEED1_UPSTREAM_RAMP2_ARCLENGTH of
        # the internal ramp-2 continuation.  By default, the downstream part now
        # extends through the full short straight shock-cancellation shoulder
        # segment and ends exactly at the vertical shoulder-straight blocking split.
        s_body1_total = _polyline_arclength(
            x_body_internal_to_shoulder_straight,
            y_body_internal_to_shoulder_straight,
        )[2][-1]
        s_body1_hit = _arclength_at_x_on_polyline(
            x_body_internal_to_shoulder_straight,
            y_body_internal_to_shoulder_straight,
            x_cbsh_start,
            name="body internal/shock bleed connector",
        )
        s_bleed1_start = max(0.0, s_body1_hit - float(BLEED1_UPSTREAM_RAMP2_ARCLENGTH))
        if str(BLEED1_DOWNSTREAM_END_MODE).strip().lower() == "shoulder_straight_end":
            s_bleed1_end = float(s_body1_total)
        elif str(BLEED1_DOWNSTREAM_END_MODE).strip().lower() == "fixed_arclength":
            s_bleed1_end = min(float(s_body1_total), s_body1_hit + float(BLEED1_DOWNSTREAM_SHOULDER_ARCLENGTH))
        else:
            raise RuntimeError(
                "Unknown BLEED1_DOWNSTREAM_END_MODE="
                f"{BLEED1_DOWNSTREAM_END_MODE!r}; use 'shoulder_straight_end' or 'fixed_arclength'."
            )

        _add_polyline_split_by_arclength(
            pointwise_wall_connectors,
            "",
            x_body_internal_to_shoulder_straight,
            y_body_internal_to_shoulder_straight,
            [
                ("WALL_body_internal_before_bleed_1", 0.0, s_bleed1_start),
                ("BLEED_body_cowl_shock_intersection", s_bleed1_start, s_bleed1_end),
                ("WALL_body_internal_after_bleed_1_to_shoulder_split", s_bleed1_end, s_body1_total),
            ],
        )
        xb1a, yb1a = _point_on_polyline_at_s(x_body_internal_to_shoulder_straight, y_body_internal_to_shoulder_straight, s_bleed1_start)
        xb1b, yb1b = _point_on_polyline_at_s(x_body_internal_to_shoulder_straight, y_body_internal_to_shoulder_straight, s_bleed1_end)
        bleed_connector_summaries.append((
            "BLEED_body_cowl_shock_intersection",
            xb1a, yb1a, xb1b, yb1b,
            s_bleed1_end - s_bleed1_start,
        ))

        # ------------------------------------------------------------
        # Bleed 2: mid-internal-compression bleed, body and cowl side
        # ------------------------------------------------------------
        # Patch 2 is located between the shoulder/cowl-shock-interaction bleed
        # and the terminal/throat bleed.  Its midpoint is tied to the intended
        # bodyside compression schedule, not to an arbitrary x-location.
        # The requested compression fraction is converted into a location along
        # the shoulder-end -> TX compression interval.  The same x-reference is
        # then used to locate the midpoint on the cowl wall.  Each side is split
        # by arclength +/- BLEED_MID_ARCLENGTH_DX around its own midpoint.
        def _compression_fraction_shape_for_bleed2(t):
            """Compression-progress shape used for Patch-2 midpoint placement."""
            t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
            mode = str(BODY_COMPRESSION_PROFILE).strip().lower()
            if mode == "pressure_parabolic_late":
                return schedule_shape(t, "parabolic_late")
            if mode == "pressure_parabolic_early":
                return schedule_shape(t, "parabolic_early")
            if mode == "pressure_smoothstep":
                return schedule_shape(t, "smoothstep")
            if mode == "pressure_smootherstep":
                return schedule_shape(t, "smootherstep")
            if mode == "pressure_late_smooth_tx":
                return late_smoothstep01(
                    t,
                    exponent=PRESSURE_LATE_SMOOTH_EXPONENT,
                    bias=PRESSURE_LATE_SMOOTH_BIAS,
                )
            # For Mach-schedule modes, use the arclength parameter as the best
            # generic monotonic proxy for compression progress.
            if mode in {"mach_linear", "mach_smoothstep"}:
                return t if mode == "mach_linear" else schedule_shape(t, "smoothstep")
            return t

        def _t_for_compression_fraction_for_bleed2(frac):
            frac = float(np.clip(frac, 0.0, 1.0))
            tt = np.linspace(0.0, 1.0, 2001)
            ff = np.asarray(_compression_fraction_shape_for_bleed2(tt), dtype=float)
            # Make the interpolation robust even if a future shape has tiny
            # numerical non-monotonicities.
            ff = np.maximum.accumulate(ff)
            if ff[-1] <= ff[0] + 1.0e-14:
                return frac
            return float(np.interp(frac, ff, tt))

        t_bleed2_ref = _t_for_compression_fraction_for_bleed2(
            float(BLEED_MID_INTERNAL_COMPRESSION_FRACTION)
        )
        s_body_compression_shTX = cumulative_arclength(
            np.asarray([x_cbsh_end, x_TX], dtype=float),
            np.asarray([y_cbsh_end, y_cbTX], dtype=float),
        )
        # With the present straight shoulder-end -> TX segment this is equivalent
        # to arclength interpolation.  Keeping it explicit makes the intent clear.
        x_bleed2_ref = float(x_cbsh_end + t_bleed2_ref * (x_TX - x_cbsh_end))

        # ------------------------------------------------------------
        # Bleed 3: terminal/throat bleed, body and cowl side
        # ------------------------------------------------------------
        # Reduced/truncated domain:
        #   bleed ends at the throat outlet/SD plane and extends upstream by
        #   BLEED_THROAT_ARCLENGTH_DX (legacy behavior).
        # Full domain with subsonic diffuser:
        #   the throat outlet/SD plane is the midpoint; the bleed extends upstream
        #   and downstream by BLEED_THROAT_ARCLENGTH_DX, allowing the porous region
        #   to enter the initial subsonic diffuser.
        use_full_domain_throat_bleed = bool(FULL_DOMAIN_GEOMETRY_AVAILABLE)

        if use_full_domain_throat_bleed:
            x_body_wall_for_bleed_split, y_body_wall_for_bleed_split = _concat_xy_segments(
                (x_body_shoulder_turn_to_SD, y_body_shoulder_turn_to_SD),
                (np.asarray(x_diff_smooth, dtype=float), np.asarray(y_top_diff_smooth, dtype=float)),
            )
            x_cowl_wall_for_bleed_split, y_cowl_wall_for_bleed_split = _concat_xy_segments(
                (x_cowl_split_to_SD, y_cowl_split_to_SD),
                (np.asarray(x_diff_smooth, dtype=float), np.asarray(y_bot_diff_smooth, dtype=float)),
            )
            throat_after_wall_label = "engine_face"
        else:
            x_body_wall_for_bleed_split, y_body_wall_for_bleed_split = x_body_shoulder_turn_to_SD, y_body_shoulder_turn_to_SD
            x_cowl_wall_for_bleed_split, y_cowl_wall_for_bleed_split = x_cowl_split_to_SD, y_cowl_split_to_SD
            throat_after_wall_label = "SD"

        s_body_wall_total = _polyline_arclength(x_body_wall_for_bleed_split, y_body_wall_for_bleed_split)[2][-1]
        s_cowl_wall_total = _polyline_arclength(x_cowl_wall_for_bleed_split, y_cowl_wall_for_bleed_split)[2][-1]

        # Mid-compression bleed midpoint and interval on body/cowl walls.
        s_body_bleed2_mid = _arclength_at_x_on_polyline(
            x_body_wall_for_bleed_split,
            y_body_wall_for_bleed_split,
            x_bleed2_ref,
            name="body mid-internal-compression bleed connector",
        )
        s_cowl_bleed2_mid = _arclength_at_x_on_polyline(
            x_cowl_wall_for_bleed_split,
            y_cowl_wall_for_bleed_split,
            x_bleed2_ref,
            name="cowl mid-internal-compression bleed connector",
        )
        dx_bleed2 = max(0.0, float(BLEED_MID_ARCLENGTH_DX))
        s_body_bleed2_start = max(0.0, s_body_bleed2_mid - dx_bleed2)
        s_body_bleed2_end = min(s_body_wall_total, s_body_bleed2_mid + dx_bleed2)
        s_cowl_bleed2_start = max(0.0, s_cowl_bleed2_mid - dx_bleed2)
        s_cowl_bleed2_end = min(s_cowl_wall_total, s_cowl_bleed2_mid + dx_bleed2)

        # Throat/terminal-shock bleed interval on body/cowl walls.
        dx_throat_bleed = max(0.0, float(BLEED_THROAT_ARCLENGTH_DX))
        s_body_throat_mid = _arclength_at_x_on_polyline(
            x_body_wall_for_bleed_split,
            y_body_wall_for_bleed_split,
            float(x_SD),
            name="body throat/outlet-plane bleed midpoint",
        )
        s_cowl_throat_mid = _arclength_at_x_on_polyline(
            x_cowl_wall_for_bleed_split,
            y_cowl_wall_for_bleed_split,
            float(x_cowl_outlet),
            name="cowl throat/outlet-plane bleed midpoint",
        )

        if use_full_domain_throat_bleed:
            s_body_throat_start = max(0.0, s_body_throat_mid - dx_throat_bleed)
            s_body_throat_end = min(s_body_wall_total, s_body_throat_mid + dx_throat_bleed)
            s_cowl_throat_start = max(0.0, s_cowl_throat_mid - dx_throat_bleed)
            s_cowl_throat_end = min(s_cowl_wall_total, s_cowl_throat_mid + dx_throat_bleed)
        else:
            s_body_throat_start = max(0.0, s_body_throat_mid - dx_throat_bleed)
            s_body_throat_end = s_body_throat_mid
            s_cowl_throat_start = max(0.0, s_cowl_throat_mid - dx_throat_bleed)
            s_cowl_throat_end = s_cowl_throat_mid

        # Guard against Patch 2 overlapping Patch 3.  Overlap would make marker
        # naming ambiguous and would couple two separate bleed-plenum concepts.
        if ENABLE_POINTWISE_MID_COMPRESSION_BLEED:
            if s_body_bleed2_end > s_body_throat_start - 1.0e-9:
                raise RuntimeError(
                    "Mid-compression body bleed overlaps the throat body bleed. "
                    f"body_mid_end={s_body_bleed2_end:.6f}, throat_start={s_body_throat_start:.6f}. "
                    "Decrease BLEED_MID_ARCLENGTH_DX, move BLEED_MID_INTERNAL_COMPRESSION_FRACTION upstream, "
                    "or decrease BLEED_THROAT_ARCLENGTH_DX."
                )
            if s_cowl_bleed2_end > s_cowl_throat_start - 1.0e-9:
                raise RuntimeError(
                    "Mid-compression cowl bleed overlaps the throat cowl bleed. "
                    f"cowl_mid_end={s_cowl_bleed2_end:.6f}, throat_start={s_cowl_throat_start:.6f}. "
                    "Decrease BLEED_MID_ARCLENGTH_DX, move BLEED_MID_INTERNAL_COMPRESSION_FRACTION upstream, "
                    "or decrease BLEED_THROAT_ARCLENGTH_DX."
                )

        print("\n--- Mid-compression bleed connector extent ---")
        print(f"ENABLE_POINTWISE_MID_COMPRESSION_BLEED = {ENABLE_POINTWISE_MID_COMPRESSION_BLEED}")
        print(f"BLEED_MID_INTERNAL_COMPRESSION_FRACTION = {BLEED_MID_INTERNAL_COMPRESSION_FRACTION:.6f}")
        print(f"t_ref along shoulder-end->TX schedule     = {t_bleed2_ref:.6f}")
        print(f"x_bleed2_ref                              = {x_bleed2_ref:.6f} m")
        print(f"BLEED_MID_ARCLENGTH_DX                   = {BLEED_MID_ARCLENGTH_DX:.6f} m")

        print("\n--- Throat bleed connector extent ---")
        print(f"BLEED_THROAT_ARCLENGTH_DX                = {BLEED_THROAT_ARCLENGTH_DX:.6f} m")
        print(f"full-domain throat bleed midpoint mode   = {use_full_domain_throat_bleed}")
        print(f"throat/outlet-plane x                    = {float(x_SD):.6f} m")
        print(f"body throat bleed s_start/s_mid/s_end    = {s_body_throat_start:.6f}, {s_body_throat_mid:.6f}, {s_body_throat_end:.6f} m")
        print(f"cowl throat bleed s_start/s_mid/s_end    = {s_cowl_throat_start:.6f}, {s_cowl_throat_mid:.6f}, {s_cowl_throat_end:.6f} m")

        # IMPORTANT:
        # The terminal/throat bleed patch can straddle the SD / throat-outlet
        # blocking plane in the full-domain export.  Pointwise cannot use a
        # blocking edge that terminates in the middle of a connector without
        # creating an invalid/awkward topology.  Therefore the throat bleed is
        # intentionally split at its midpoint/outlet-plane arclength.  The two
        # pieces can still be assigned to the same SU2 bleed boundary later, but
        # they must be separate Pointwise connectors for blocking.
        body_intervals = []
        body_intervals.append(("WALL_body_shoulder_turn_to_mid_bleed", 0.0, s_body_bleed2_start if ENABLE_POINTWISE_MID_COMPRESSION_BLEED else s_body_throat_start))
        if ENABLE_POINTWISE_MID_COMPRESSION_BLEED:
            body_intervals.append(("BLEED_body_mid_internal_compression", s_body_bleed2_start, s_body_bleed2_end))
            body_intervals.append(("WALL_body_mid_bleed_to_throat_bleed", s_body_bleed2_end, s_body_throat_start))

        body_intervals.append(("BLEED_body_throat_upstream_of_SD", s_body_throat_start, s_body_throat_mid))
        body_intervals.append(("BLEED_body_throat_downstream_of_SD", s_body_throat_mid, s_body_throat_end))
        body_intervals.append((f"WALL_body_after_throat_bleed_to_{throat_after_wall_label}", s_body_throat_end, s_body_wall_total))

        _add_polyline_split_by_arclength(
            pointwise_wall_connectors,
            "",
            x_body_wall_for_bleed_split,
            y_body_wall_for_bleed_split,
            body_intervals,
        )

        if ENABLE_POINTWISE_MID_COMPRESSION_BLEED:
            xbma, ybma = _point_on_polyline_at_s(x_body_wall_for_bleed_split, y_body_wall_for_bleed_split, s_body_bleed2_start)
            xbmb, ybmb = _point_on_polyline_at_s(x_body_wall_for_bleed_split, y_body_wall_for_bleed_split, s_body_bleed2_end)
            bleed_connector_summaries.append((
                "BLEED_body_mid_internal_compression",
                xbma, ybma, xbmb, ybmb,
                s_body_bleed2_end - s_body_bleed2_start,
            ))

        xb2a, yb2a = _point_on_polyline_at_s(x_body_wall_for_bleed_split, y_body_wall_for_bleed_split, s_body_throat_start)
        xb2m, yb2m = _point_on_polyline_at_s(x_body_wall_for_bleed_split, y_body_wall_for_bleed_split, s_body_throat_mid)
        xb2b, yb2b = _point_on_polyline_at_s(x_body_wall_for_bleed_split, y_body_wall_for_bleed_split, s_body_throat_end)
        bleed_connector_summaries.append((
            "BLEED_body_throat_upstream_of_SD",
            xb2a, yb2a, xb2m, yb2m,
            s_body_throat_mid - s_body_throat_start,
        ))
        bleed_connector_summaries.append((
            "BLEED_body_throat_downstream_of_SD",
            xb2m, yb2m, xb2b, yb2b,
            s_body_throat_end - s_body_throat_mid,
        ))

        cowl_intervals = []
        cowl_intervals.append(("WALL_cowl_shoulder_split_to_mid_bleed", 0.0, s_cowl_bleed2_start if ENABLE_POINTWISE_MID_COMPRESSION_BLEED else s_cowl_throat_start))
        if ENABLE_POINTWISE_MID_COMPRESSION_BLEED:
            cowl_intervals.append(("BLEED_cowl_mid_internal_compression", s_cowl_bleed2_start, s_cowl_bleed2_end))
            cowl_intervals.append(("WALL_cowl_mid_bleed_to_throat_bleed", s_cowl_bleed2_end, s_cowl_throat_start))

        cowl_intervals.append(("BLEED_cowl_throat_upstream_of_SD", s_cowl_throat_start, s_cowl_throat_mid))
        cowl_intervals.append(("BLEED_cowl_throat_downstream_of_SD", s_cowl_throat_mid, s_cowl_throat_end))
        cowl_intervals.append((f"WALL_cowl_after_throat_bleed_to_{throat_after_wall_label}", s_cowl_throat_end, s_cowl_wall_total))

        _add_polyline_split_by_arclength(
            pointwise_wall_connectors,
            "",
            x_cowl_wall_for_bleed_split,
            y_cowl_wall_for_bleed_split,
            cowl_intervals,
        )

        if ENABLE_POINTWISE_MID_COMPRESSION_BLEED:
            xcma, ycma = _point_on_polyline_at_s(x_cowl_wall_for_bleed_split, y_cowl_wall_for_bleed_split, s_cowl_bleed2_start)
            xcmb, ycmb = _point_on_polyline_at_s(x_cowl_wall_for_bleed_split, y_cowl_wall_for_bleed_split, s_cowl_bleed2_end)
            bleed_connector_summaries.append((
                "BLEED_cowl_mid_internal_compression",
                xcma, ycma, xcmb, ycmb,
                s_cowl_bleed2_end - s_cowl_bleed2_start,
            ))

        xc2a, yc2a = _point_on_polyline_at_s(x_cowl_wall_for_bleed_split, y_cowl_wall_for_bleed_split, s_cowl_throat_start)
        xc2m, yc2m = _point_on_polyline_at_s(x_cowl_wall_for_bleed_split, y_cowl_wall_for_bleed_split, s_cowl_throat_mid)
        xc2b, yc2b = _point_on_polyline_at_s(x_cowl_wall_for_bleed_split, y_cowl_wall_for_bleed_split, s_cowl_throat_end)
        bleed_connector_summaries.append((
            "BLEED_cowl_throat_upstream_of_SD",
            xc2a, yc2a, xc2m, yc2m,
            s_cowl_throat_mid - s_cowl_throat_start,
        ))
        bleed_connector_summaries.append((
            "BLEED_cowl_throat_downstream_of_SD",
            xc2m, yc2m, xc2b, yc2b,
            s_cowl_throat_end - s_cowl_throat_mid,
        ))

    else:
        pointwise_wall_connectors.update({
            "WALL_body_internal_to_shoulder_straight": (
                x_body_internal_to_shoulder_straight,
                y_body_internal_to_shoulder_straight,
            ),
            "WALL_body_shoulder_turn_to_SD": (
                x_body_shoulder_turn_to_SD,
                y_body_shoulder_turn_to_SD,
            ),
            "WALL_cowl_shoulder_split_to_SD": (
                x_cowl_split_to_SD,
                y_cowl_split_to_SD,
            ),
        })

    if FULL_DOMAIN_GEOMETRY_AVAILABLE:
        # If bleed-connector splitting is active, the body/cowl wall polylines above
        # already include the subsonic diffuser to the engine face so that the
        # throat bleed can extend downstream of the SD/outlet plane.  In that case,
        # do not add duplicate standalone diffuser wall connectors here.
        if not ENABLE_POINTWISE_BLEED_CONNECTOR_SPLITS:
            pointwise_wall_connectors.update({
                "WALL_body_subsonic_diffuser_to_engine_face": (
                    np.asarray(x_diff_smooth, dtype=float),
                    np.asarray(y_top_diff_smooth, dtype=float),
                ),
                "WALL_cowl_subsonic_diffuser_to_engine_face": (
                    np.asarray(x_diff_smooth, dtype=float),
                    np.asarray(y_bot_diff_smooth, dtype=float),
                ),
            })

        if INCLUDE_OUTFLOW_NOZZLE_IN_POINTWISE_EXPORT:
            # One top-wall connector and one bottom-wall connector for the complete
            # outflow nozzle block: engine-face plane -> constant-area section ->
            # converging part -> throat -> diverging part -> supersonic outlet.
            x_nozzle_wall_top, y_nozzle_wall_top = _concat_xy_segments(
                (np.asarray(x_nozzle_const, dtype=float), np.asarray(y_nozzle_const_top, dtype=float)),
                (np.asarray(x_nozzle_conv, dtype=float), np.asarray(y_nozzle_conv_top, dtype=float)),
                (np.asarray(x_nozzle_div, dtype=float), np.asarray(y_nozzle_div_top, dtype=float)),
            )
            x_nozzle_wall_bottom, y_nozzle_wall_bottom = _concat_xy_segments(
                (np.asarray(x_nozzle_const, dtype=float), np.asarray(y_nozzle_const_bottom, dtype=float)),
                (np.asarray(x_nozzle_conv, dtype=float), np.asarray(y_nozzle_conv_bottom, dtype=float)),
                (np.asarray(x_nozzle_div, dtype=float), np.asarray(y_nozzle_div_bottom, dtype=float)),
            )
            pointwise_wall_connectors.update({
                "WALL_body_outflow_nozzle_single_block": (
                    x_nozzle_wall_top,
                    y_nozzle_wall_top,
                ),
                "WALL_cowl_outflow_nozzle_single_block": (
                    x_nozzle_wall_bottom,
                    y_nozzle_wall_bottom,
                ),
            })

    pointwise_connectors = {}
    pointwise_connectors.update(pointwise_wall_connectors)
    pointwise_connectors.update(blocking_connectors)


    def _point_to_tcl(x, y, z=0.0):
        return "{{{:.17g} {:.17g} {:.17g}}}".format(float(x), float(y), float(z))


    def _tcl_piecewise_linear_segments_from_xy(x, y, z=0.0):
        """Return Tcl list of 2-point segments preserving the exact polyline."""
        x, y = _clean_xy_for_connector(x, y)
        segs = []
        for i in range(len(x) - 1):
            p0 = _point_to_tcl(x[i], y[i], z)
            p1 = _point_to_tcl(x[i + 1], y[i + 1], z)
            segs.append(f"[list {p0} {p1}]")
        return " ".join(segs), int(len(x)), int(len(segs))


    def write_pointwise_glyph_connectors(filename, connectors, *, z=0.0):
        """Write a Pointwise Glyph script that creates one named connector per curve.

        The script intentionally creates connectors only.  Domains/blocks and mesh
        dimensions can be added after a geometry sanity check in Pointwise.

        Each connector is written as one Pointwise connector containing piecewise
        linear internal segments.  This keeps the Python-generated sampled geometry
        exact while avoiding hundreds of separate Pointwise connectors.
        """
        lines = []
        lines.append("# Pointwise Glyph script generated by inlet_free_boundary_v103")
        lines.append("# Creates one connector per logical wall/blocking curve.")
        lines.append("# Geometry mode: exact piecewise-linear connector segments.")
        lines.append("# Units: meters. Coordinate origin: ramp-1 start at (0, 0, 0).")
        lines.append("package require PWI_Glyph 2.18")
        lines.append("")
        lines.append("pw::Application reset")
        lines.append("set mode [pw::Application begin Create]")
        lines.append("")
        lines.append("proc makeConnector {name segPointLists} {")
        lines.append("    set con [pw::Connector create]")
        lines.append("    foreach pts $segPointLists {")
        lines.append("        set seg [pw::SegmentSpline create]")
        lines.append("        foreach p $pts {")
        lines.append("            $seg addPoint $p")
        lines.append("        }")
        lines.append("        $con addSegment $seg")
        lines.append("    }")
        lines.append("    $con setName $name")
        lines.append("    return $con")
        lines.append("}")
        lines.append("")

        total_internal_segments = 0
        for name, (x, y) in connectors.items():
            segs_tcl, npts, nsegs = _tcl_piecewise_linear_segments_from_xy(x, y, z=z)
            total_internal_segments += nsegs
            lines.append(f"# {name}: {npts} points, {nsegs} internal piecewise-linear segments")
            lines.append(f"set segs_{name} [list {segs_tcl}]")
            lines.append(f"set con_{name} [makeConnector \"{name}\" $segs_{name}]")
            lines.append("")

        lines.append("$mode end")
        lines.append("pw::Application markUndoLevel \"Create inlet reduced-geometry connectors\"")
        lines.append("")

        with open(filename, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        return int(total_internal_segments)


    if EXPORT_POINTWISE_GLYPH_CONNECTORS:
        _script_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
        _glyph_path = os.path.join(_script_dir, POINTWISE_GLYPH_FILENAME)
        _glyph_internal_segment_count = write_pointwise_glyph_connectors(_glyph_path, pointwise_connectors, z=0.0)
        print("\n--- Pointwise Glyph export ---")
        print(f"Glyph connector file written     = {_glyph_path}")
        print(f"wall connectors exported         = {len(pointwise_wall_connectors)}")
        print(f"blocking connectors exported     = {len(blocking_connectors)}")
        print(f"total connectors exported        = {len(pointwise_connectors)}")
        print(f"internal line segments exported  = {_glyph_internal_segment_count}")
        if ENABLE_POINTWISE_BLEED_CONNECTOR_SPLITS:
            print("bleed connector split active     = True")
            for _bn, _xa, _ya, _xb, _yb, _sl in bleed_connector_summaries:
                print(f"  {_bn:<35s}: ({_xa:.6f}, {_ya:.6f}) -> ({_xb:.6f}, {_yb:.6f}), L={_sl:.6f} m")
        else:
            print("bleed connector split active     = False")
        print(f"cowl split point for Glyph       = ({x_cowl_split_for_glyph:.6f}, {y_cowl_split_for_glyph:.6f}) m")

    # ============================================================
    # SUMMARY PRINTS
    # ============================================================
    print("\n===================================================")
    print("INTERNAL SUPERSONIC COMPRESSION GEOMETRY")
    print("===================================================")
    print(f"cowl shock p3/p2       = {cowl_shock_pressure_ratio_target:.4f}")
    print(f"theta_clin relative    = {np.degrees(theta_clin):.4f} deg")
    print(f"theta cowl global      = {np.degrees(theta_cwcl_global):.4f} deg")
    print(f"M after cowl shock M3  = {M3:.4f}")
    print(f"M body TX target       = {M_cbTX_target:.4f}")
    print(f"theta_cbTX             = {theta_cbTX_deg:.4f} deg")
    print(f"body compression profile = {BODY_COMPRESSION_PROFILE}")
    if BODY_COMPRESSION_PROFILE == "pressure_late_smooth_tx":
        print(f"late-smooth exponent    = {PRESSURE_LATE_SMOOTH_EXPONENT:.3f}")
        print(f"late-smooth bias        = {PRESSURE_LATE_SMOOTH_BIAS:.3f}")
    print(f"shoulder start         = ({x_cbsh_start:.4f}, {y_cbsh_start:.4f}) m")
    print(f"shoulder end           = ({x_cbsh_end:.4f}, {y_cbsh_end:.4f}) m")
    print(f"compression-end body   = ({x_TX:.4f}, {y_cbTX:.4f}) m")
    print(f"TX body                = ({x_TX:.4f}, {y_cbTX:.4f}) m")
    print(f"TX cowl streamline     = ({x_cowl_TX_moc:.4f}, {y_cowl_TX_moc:.4f}) m")
    print(f"SD found by uniformity = {SD_FOUND_BY_UNIFORMITY}")
    print(f"SD body                = ({x_SD:.4f}, {y_cbSD:.4f}) m")
    print(f"SD cowl                = ({x_cowl_SD:.4f}, {y_cowl_SD:.4f}) m")
    print(f"cowl outlet extension  = {POST_SD_EXTENSION_ACTIVE}")
    print(f"cowl outlet point      = ({x_cowl_outlet:.4f}, {y_cowl_outlet:.4f}) m")

    print("\n--- Anderson branch step 1: AB streamfunction integration ---")
    print("known upper bodyside phi       = 1.000000000")
    print(f"A body point                   = ({x_body_init:.6f}, {y_body_init:.6f}) m")
    print(f"B cowl seed                    = ({x_cowl_cl_end:.6f}, {y_cowl_cl_end:.6f}) m")
    print(f"AB integration source          = {psi_ref_source}")
    print(f"Delta phi A->B, 2-D planar     = {phi_AB_cumulative[-1]: .9e}")
    print(f"phi_ref lower cowl, 2-D planar = {phi_ref_lower_cowl: .9e}")
    print(f"Delta phi A->B, axisym ref     = {phi_AB_cumulative_axisym[-1]: .9e}")
    print(f"phi_ref lower cowl, axisym ref = {phi_ref_lower_cowl_axisym: .9e}")
    print("\n--- Anderson branch step 2: first downstream field-point strip ---")
    print(f"C body point                  = ({x_C:.6f}, {y_C:.6f}) m  [body index {ANDERSON_STEP2_BODY_INDEX}]")
    print(f"computed strip points         = {len(strip_x)}")
    print(f"phi on last strip point       = {strip_phi[-1]: .9e}")
    print(f"D crossing found              = {anderson_D_found}")
    if anderson_D_found:
        print(f"D first cowl/free-boundary pt = ({anderson_D['x']:.6f}, {anderson_D['y']:.6f}) m")
        print(f"D Mach, theta[deg]            = {anderson_D['M']:.6f}, {np.degrees(anderson_D['theta']):.6f}")
    else:
        print("D not found on this first strip; refine AB spacing or body step if needed.")
    print("\n--- Anderson branch step 3: full-field march ---")
    print(f"A body index                  = {ANDERSON_A_BODY_INDEX}")
    print(f"first marched body index      = {ANDERSON_FULL_START_BODY_INDEX}")
    print(f"computed downstream strips    = {len(anderson_strips)}")
    print(f"pre-start candidate strips    = {len(anderson_prestart_strips)}")
    print(f"Anderson cowl/free points     = {len(anderson_wall_x)}")
    print(f"skipped upstream wall points  = {anderson_skipped_upstream_wall_points}")
    print(f"skipped no-crossing pre-start = {anderson_skipped_no_crossing_before_first_valid}")
    if len(anderson_wall_x) > 0:
        print(f"last Anderson wall point      = ({anderson_wall_x[-1]:.6f}, {anderson_wall_y[-1]:.6f}) m")
    last_accepted_body_index = int(anderson_strips[-1]["body_index"]) if len(anderson_strips) else None
    last_accepted_body_M = float(M_body_moc[last_accepted_body_index]) if last_accepted_body_index is not None else np.nan
    reached_available_moc_end = bool(last_accepted_body_index is not None and last_accepted_body_index >= len(x_body_moc) - 1)
    reached_body_M_target = bool(np.isfinite(last_accepted_body_M) and abs(last_accepted_body_M - M_cbTX_target) <= 1.0e-6)
    print(f"body compression-end index    = {BODY_COMPRESSION_END_INDEX}")
    print(f"last accepted body index      = {last_accepted_body_index}")
    print(f"last accepted body Mach       = {last_accepted_body_M:.6f}")
    print(f"target TX body Mach           = {M_cbTX_target:.6f}")
    print(f"reached available MOC end?    = {reached_available_moc_end}")
    print(f"reached body Mach target?     = {reached_body_M_target}")
    print(f"uniform SD found?             = {SD_FOUND_BY_UNIFORMITY}")
    print(f"TX strip list index           = {TX_STRIP_LIST_INDEX}")
    print(f"TX body index                 = {TX_BODY_INDEX}")
    print(f"selected SD strip list index  = {SD_STRIP_LIST_INDEX}")
    print(f"selected SD body index        = {SD_BODY_INDEX}")
    print(f"uniformity tolerances         = |M-Mt| <= {TX_UNIFORM_M_TOL:.4f}, |theta-thetat| <= {TX_UNIFORM_THETA_TOL_DEG:.3f} deg")
    print(f"compression ds target         = {ds_body_compression:.6f} m")
    print(f"cleanout length available     = {L_body_cleanout_available:.6f} m")
    print(f"cleanout density factor       = {CLEANOUT_DENSITY_FACTOR:.3f}")
    print(f"cleanout body stations        = {N_BODY_MOC_UNIFORMIZE}")
    print(f"actual cleanout ds approx     = {L_body_cleanout_available / max(N_BODY_MOC_UNIFORMIZE, 1):.6f} m")
    print("plotting policy               = accepted blue strips up to SD; orange uses local parent links")
    print(f"AB samples / plotted orange   = {N_AB} / {max(0, N_AB-1)}")
    print("cross-family parent mapping   = current raw point j uses previous strip point j-1")
    print(f"potential blue strips total   = {N_BLUE_STRIPS_POTENTIAL}")
    print(f"potential blue strips to TX   = {N_BLUE_STRIPS_TO_TX}")
    print(f"AB samples tied to TX only    = {ANDERSON_MATCH_AB_SAMPLES_TO_COMPRESSION_STRIPS}")

    print("\n--- TX transition body-state diagnostic ---")
    print("This checks prescribed wall data values and gradients across the compression -> cleanout splice.")
    print("TX is the last compression body station; TX+1 is the first constant-M cleanout body station.")
    print(" idx   region        ds_prev [m]   M_body      dM/ds [1/m]      theta [deg]   dtheta/ds [deg/m]    mu [deg]    C+ [deg]    C- [deg]    seg_prev [deg]   seg_next [deg]")
    for ii in range(max(0, TX_BODY_INDEX - 4), min(len(s_body_moc), TX_BODY_INDEX + 5)):
        if ii < TX_BODY_INDEX:
            region = "comp"
        elif ii == TX_BODY_INDEX:
            region = "TX"
        else:
            region = "clean"
        ds_prev = np.nan if ii == 0 else s_body_moc[ii] - s_body_moc[ii - 1]
        seg_prev = np.nan if ii <= 0 or ii - 1 >= len(seg_angle_body_moc) else np.degrees(seg_angle_body_moc[ii - 1])
        seg_next = np.nan if ii >= len(seg_angle_body_moc) else np.degrees(seg_angle_body_moc[ii])
        print(
            f"{ii:4d}  {region:>6s}  "
            f"{ds_prev:12.6e}  "
            f"{M_body_moc[ii]:10.6f}  "
            f"{dM_ds_body_moc[ii]:14.6e}  "
            f"{np.degrees(theta_body_moc[ii]):12.6f}  "
            f"{np.degrees(dtheta_ds_body_moc[ii]):17.6e}  "
            f"{np.degrees(mu_body_moc[ii]):10.6f}  "
            f"{np.degrees(Cplus_body_angle_moc[ii]):10.6f}  "
            f"{np.degrees(Cminus_body_angle_moc[ii]):10.6f}  "
            f"{seg_prev:14.6f}  "
            f"{seg_next:14.6f}"
        )

    if TX_BODY_INDEX + 1 < len(s_body_moc):
        dM_value_jump = M_body_moc[TX_BODY_INDEX + 1] - M_body_moc[TX_BODY_INDEX]
        dtheta_value_jump_deg = np.degrees(theta_body_moc[TX_BODY_INDEX + 1] - theta_body_moc[TX_BODY_INDEX])
        dmu_value_jump_deg = np.degrees(mu_body_moc[TX_BODY_INDEX + 1] - mu_body_moc[TX_BODY_INDEX])
        dCp_value_jump_deg = np.degrees(Cplus_body_angle_moc[TX_BODY_INDEX + 1] - Cplus_body_angle_moc[TX_BODY_INDEX])
        dCm_value_jump_deg = np.degrees(Cminus_body_angle_moc[TX_BODY_INDEX + 1] - Cminus_body_angle_moc[TX_BODY_INDEX])
        dMds_jump = dM_ds_body_moc[TX_BODY_INDEX + 1] - dM_ds_body_moc[TX_BODY_INDEX]
        dthetads_jump_deg = np.degrees(dtheta_ds_body_moc[TX_BODY_INDEX + 1] - dtheta_ds_body_moc[TX_BODY_INDEX])
        print("\n--- TX transition value/gradient jumps ---")
        print_status_line("M value jump TX->TX+1", dM_value_jump, warn_limit=1.0e-4, fail_limit=1.0e-3)
        print_status_line("theta value jump TX->TX+1", dtheta_value_jump_deg, warn_limit=1.0e-3, fail_limit=1.0e-2, units="deg")
        print_status_line("mu value jump TX->TX+1", dmu_value_jump_deg, warn_limit=1.0e-3, fail_limit=1.0e-2, units="deg")
        print_status_line("C+ angle jump TX->TX+1", dCp_value_jump_deg, warn_limit=1.0e-3, fail_limit=1.0e-2, units="deg")
        print_status_line("C- angle jump TX->TX+1", dCm_value_jump_deg, warn_limit=1.0e-3, fail_limit=1.0e-2, units="deg")
        print_status_line("dM/ds jump TX->TX+1", dMds_jump, warn_limit=0.05, fail_limit=0.20, units="1/m")
        print_status_line("dtheta/ds jump TX->TX+1", dthetads_jump_deg, warn_limit=0.05, fail_limit=0.20, units="deg/m")

    # Confirm whether the cleanout was a continuous MOC march or a separate restart.
    first_cleanout_matches = [i for i, st in enumerate(anderson_strips) if int(st.get("body_index", -1)) >= TX_BODY_INDEX + 1]
    FIRST_CLEANOUT_STRIP_LIST_INDEX = int(first_cleanout_matches[0]) if first_cleanout_matches else None
    print("\n--- TX MOC-strip continuity diagnostic ---")
    print("cleanout restart used?         = False; the first cleanout strip uses the previous strip as its datum")
    print(f"TX strip list index           = {TX_STRIP_LIST_INDEX}")
    print(f"first cleanout strip index    = {FIRST_CLEANOUT_STRIP_LIST_INDEX}")
    if FIRST_CLEANOUT_STRIP_LIST_INDEX is not None:
        st_tx = anderson_strips[TX_STRIP_LIST_INDEX]
        st_cl = anderson_strips[FIRST_CLEANOUT_STRIP_LIST_INDEX]
        tx_body_idx = int(st_tx.get("body_index", -1))
        cl_body_idx = int(st_cl.get("body_index", -1))
        print(f"TX strip body index           = {tx_body_idx}")
        print(f"first cleanout body index     = {cl_body_idx}")
        if cl_body_idx == tx_body_idx + 1:
            print("body-index continuity          = OK; first cleanout body station follows TX directly")
        else:
            print("body-index continuity          = WARN; first cleanout body station does not directly follow TX")
        # Wall-node consistency: the first point on each accepted strip is the known-wall boundary node.
        for name, st in [("TX", st_tx), ("TX+1", st_cl)]:
            ib = int(st.get("body_index", -1))
            if 0 <= ib < len(M_body_moc):
                sm = np.asarray(st.get("M", []), dtype=float)
                sth = np.asarray(st.get("theta", []), dtype=float)
                sx = np.asarray(st.get("x", []), dtype=float)
                sy = np.asarray(st.get("y", []), dtype=float)
                M0_strip = float(sm[0]) if len(sm) else np.nan
                th0_strip = float(sth[0]) if len(sth) else np.nan
                x0_strip = float(sx[0]) if len(sx) else np.nan
                y0_strip = float(sy[0]) if len(sy) else np.nan
                print(
                    f"{name:>4s} wall node: ib={ib:4d}, "
                    f"M_strip0={M0_strip:.8f}, M_prescribed={M_body_moc[ib]:.8f}, dM={M0_strip-M_body_moc[ib]:+.3e}, "
                    f"theta_strip0={np.degrees(th0_strip):.8f} deg, theta_prescribed={np.degrees(theta_body_moc[ib]):.8f} deg, dtheta={np.degrees(th0_strip-theta_body_moc[ib]):+.3e} deg, "
                    f"dx={x0_strip-x_body_moc[ib]:+.3e} m, dy={y0_strip-y_body_moc[ib]:+.3e} m"
                )
        tx_diag = diagnose_strip_uniformity(st_tx, M_cbTX_target, theta_cbTX)
        cl_diag = diagnose_strip_uniformity(st_cl, M_cbTX_target, theta_cbTX)
        if tx_diag is not None:
            print(f"TX full-strip M range         = {tx_diag['M_min']:.6f} .. {tx_diag['M_max']:.6f}")
            print(f"TX full-strip theta range     = {tx_diag['theta_min_deg']:.6f} .. {tx_diag['theta_max_deg']:.6f} deg")
        if cl_diag is not None:
            print(f"TX+1 full-strip M range       = {cl_diag['M_min']:.6f} .. {cl_diag['M_max']:.6f}")
            print(f"TX+1 full-strip theta range   = {cl_diag['theta_min_deg']:.6f} .. {cl_diag['theta_max_deg']:.6f} deg")
    else:
        print("first cleanout strip           = unavailable; march did not pass TX+1")

    print("\n--- Anderson free-boundary effective throat area ---")
    print(f"MOC-inferred A_TX_body        = {A_TX_moc:.6f} m^2")
    print(f"MOC-inferred A_SD             = {A_SD_moc:.6f} m^2")
    print(f"MOC-inferred A_outlet         = {A_outlet_moc:.6f} m^2")
    print(f"A_throat = min(generated)     = {A_throat_moc:.6f} m^2")
    print(f"actual external split         = {external_compression_fraction_actual:.6f}")
    print(f"target external split         = {EXTERNAL_COMPRESSION_FRACTION_TARGET:.6f}")
    print_status_line("external split residual", external_compression_fraction_actual - EXTERNAL_COMPRESSION_FRACTION_TARGET, warn_limit=0.01, fail_limit=0.05)

    print("\n--- Selected SD strip / throat uniformity diagnostic ---")
    terminal_diag = diagnose_strip_uniformity(sd_strip, M_cbTX_target, theta_cbTX)
    if terminal_diag is None:
        print("selected SD strip diagnostic   = unavailable; not enough valid points")
    else:
        print(f"selected SD body index         = {terminal_diag['body_index']}")
        print(f"selected SD strip points       = {terminal_diag['n_points']}")
        print(f"M range across selected SD     = {terminal_diag['M_min']:.6f} .. {terminal_diag['M_max']:.6f}")
        print_status_line("selected SD Mach spread", terminal_diag['M_range'], warn_limit=0.02, fail_limit=0.05)
        print_status_line("selected SD max |M-Mt|", terminal_diag['M_max_abs_error'], warn_limit=TX_UNIFORM_M_TOL, fail_limit=2.0*TX_UNIFORM_M_TOL)
        print_status_line("selected SD mean Mach residual", terminal_diag['M_mean_residual_pct'], warn_limit=1.0, fail_limit=3.0, units="%")
        print(f"theta range selected SD        = {terminal_diag['theta_min_deg']:.6f} .. {terminal_diag['theta_max_deg']:.6f} deg")
        print_status_line("selected SD theta spread", terminal_diag['theta_range_deg'], warn_limit=0.25, fail_limit=1.0, units="deg")
        print_status_line("selected SD max |theta-thetat|", terminal_diag['theta_max_abs_error_deg'], warn_limit=TX_UNIFORM_THETA_TOL_DEG, fail_limit=2.0*TX_UNIFORM_THETA_TOL_DEG, units="deg")
        print_status_line("selected SD mean theta residual", terminal_diag['theta_mean_residual_deg'], warn_limit=0.25, fail_limit=1.0, units="deg")

    print("\n--- Last accepted strip diagnostic ---")
    last_diag = diagnose_terminal_throat_strip(anderson_strips, M_cbTX_target, theta_cbTX)
    if last_diag is None:
        print("last strip diagnostic          = unavailable; not enough valid points")
    else:
        print(f"last strip body index          = {last_diag['body_index']}")
        print(f"last strip M range             = {last_diag['M_min']:.6f} .. {last_diag['M_max']:.6f}")
        print(f"last strip theta range         = {last_diag['theta_min_deg']:.6f} .. {last_diag['theta_max_deg']:.6f} deg")

    print("\n--- Same-family characteristic crossing diagnostic ---")
    same_family_diag = diagnose_same_family_crossings(anderson_strips, tol=1.0e-8, neighbor_window=1)
    print(f"same-family strips checked    = {same_family_diag['same_family_strips']}")
    print(f"same-family segments checked  = {same_family_diag['same_family_segments']}")
    print(f"neighbor window checked       = {same_family_diag.get('neighbor_window', 'n/a')}")
    print_status_line("same-family pair crossings", same_family_diag['same_family_pair_crossings'], warn_limit=0.0, fail_limit=0.0)
    print_status_line("same-family self crossings", same_family_diag['same_family_self_crossings'], warn_limit=0.0, fail_limit=0.0)
    if same_family_diag['examples']:
        print("crossing examples              =", same_family_diag['examples'][:5])

    print("\n--- TX to SD MOC cleanout policy ---")
    print("SD cowl policy                 = continue Anderson free-boundary march until strip uniformity")
    print(f"TX->SD body angle              = {np.degrees(theta_cbTX):.6f} deg")
    print(f"TX->SD cowl chord angle        = {theta_cowl_TXSD_chord_deg:.6f} deg  [info only; free cowl may curve]")
    print(f"local cowl tangent at TX       = {theta_cowl_TX_local_deg:.6f} deg")
    print(f"local cowl tangent at SD       = {theta_cowl_SD_local_deg:.6f} deg")
    print_status_line("SD local cowl/body angle mismatch", theta_cowl_SD_local_deg-np.degrees(theta_cbTX), warn_limit=0.5, fail_limit=1.5, units="deg")

    print("\n--- Post-SD horizontal outlet extension ---")
    print("extension policy               = blunt horizontal cowl segment to vertical body-SD plane")
    print(f"extension active               = {POST_SD_EXTENSION_ACTIVE}")
    print(f"cowl outlet point              = ({x_cowl_outlet:.6f}, {y_cowl_outlet:.6f}) m")
    print(f"body outlet point              = ({x_SD:.6f}, {y_cbSD:.6f}) m")
    print(f"post-SD extension dx           = {post_sd_extension_dx:.6f} m")
    print(f"post-SD extension length       = {post_sd_extension_length:.6f} m")
    print(f"post-SD extension angle        = {post_sd_extension_angle_deg:.6f} deg")
    print_status_line("SD cowl tangent to horizontal kink", theta_cowl_SD_local_deg, warn_limit=0.1, fail_limit=0.5, units="deg")
    print_status_line("A_outlet vs A_SD residual", pct_residual(A_outlet_moc, A_SD_moc), warn_limit=0.05, fail_limit=0.5, units="%")


    # ============================================================
    # PLOT: Anderson-only full field
    # ============================================================
    def _unique_evenly_spaced_indices(n_available, n_wanted):
        if n_available <= 0 or n_wanted <= 0:
            return []
        vals = np.linspace(0, n_available - 1, min(n_available, n_wanted))
        idx = sorted(set(int(round(v)) for v in vals))
        return [i for i in idx if 0 <= i < n_available]

    plt.figure(figsize=(12, 5.2))
    ax = plt.gca()

    # Context / boundaries
    _moc_wall_label = 'prescribed wall' if PRESENTATION_MODE else 'internal ramp 2 continuation'
    ax.plot([x_internal_start, x_cbsh_start], [y_internal_start, y_cbsh_start],
            'k-', lw=2.0, alpha=1.0, label=_moc_wall_label)
    ax.plot(x_shoulder, y_shoulder, 'k-', lw=1.8, label='_nolegend_')
    ax.plot([x_cbsh_end, x_TX], [y_cbsh_end, y_cbTX], 'k-', lw=2.0, label='_nolegend_' if PRESENTATION_MODE else 'known upper bodyside')
    ax.plot([x_TX, x_SD], [y_cbTX, y_cbSD], 'k-', lw=1.6, label='_nolegend_')

    # Bodyside station markers only; intentionally omitted from legend.
    # Points shown: shoulder start, constant-slope shoulder end, shoulder end, TX, SD.
    _bodyside_marker_x = [x_cbsh_start, x1_sh, x_cbsh_end, x_TX, x_SD]
    _bodyside_marker_y = [y_cbsh_start, y1_sh, y_cbsh_end, y_cbTX, y_cbSD]
    if not PRESENTATION_MODE:
        ax.scatter(
            _bodyside_marker_x,
            _bodyside_marker_y,
            s=42,
            marker='o',
            facecolor='white',
            edgecolor='k',
            linewidth=1.2,
            zorder=9,
            label='_nolegend_',
        )

    ax.plot([x_cowl_lip, x_cowl_cl_end], [y_cowl_lip, y_cowl_cl_end],
            color='k', lw=2.0, ls='-', label='_nolegend_' if PRESENTATION_MODE else 'constant-slope cowl section')
    ax.plot(x_AB_line, y_AB_line, color='tab:blue', lw=2.0, label='initial characteristic AB')
    ax.plot([x_cowl_lip, x_cbsh_start], [y_cowl_lip, y_cbsh_start],
            'r--', lw=1.2, alpha=0.85, label='shock' if PRESENTATION_MODE else 'cowl shock')

    # Mark the internal ramp-2 start and the cowl lip with the standard open black-circle markers.
    if not PRESENTATION_MODE:
        ax.scatter(
            [x_internal_start, x_cowl_lip],
            [y_internal_start, y_cowl_lip],
            s=42,
            marker='o',
            facecolor='white',
            edgecolor='k',
            linewidth=1.2,
            zorder=9,
            label='_nolegend_',
        )

    # Characteristic-net plotting policy.
    #
    # v81 plot mode: keep the corrected v80 j-1 parent-link marching routine and
    # plot all accepted same-family strips up to TX, i.e. until the prescribed
    # bodyside Mach schedule reaches M_cbTX_target.
    ANDERSON_DEBUG_PLOT_FIRST_ACCEPTED_STRIP_ONLY = False
    ANDERSON_DEBUG_PLOT_FIRST_N_ACCEPTED_STRIPS = False
    ANDERSON_DEBUG_N_ACCEPTED_STRIPS_TO_PLOT = 50
    ANDERSON_DEBUG_PLOT_TO_TX = True
    #
    # Numerically the green wall is the interpolated phi_ref crossing.  For plotting,
    # however, it is useful to keep the next raw sampled point on the blue strip after
    # the phi_ref crossing.  Many published MOC sketches show this small overshoot:
    # the true geometry is still the green streamline, but the overshot raw node gives
    # the opposite-family orange characteristics a sampled lattice point to connect to.
    ANDERSON_PLOT_ALL_DOWNSTREAM_STRIPS = True
    ANDERSON_PLOT_BLUE_TO_BRACKETING_RAW_POINT = True
    ANDERSON_PLOT_PRESTART_CANDIDATES = False  # keep the accepted net clean by default
    ANDERSON_PLOT_ORANGE_BY_PARENT_LINKS = True
    ANDERSON_PLOT_ORANGE_BY_LOCAL_CELL_EDGES = False
    ANDERSON_PLOT_ORANGE_CLIP_TO_PHI_REF = True
    ANDERSON_PLOT_ORANGE_INTERIOR_ONLY = False
    ANDERSON_PLOT_ORANGE_SKIP_WALL_SEEDED_HOOKS = True
    ANDERSON_PLOT_ORANGE_BODY_BOUNDARY_LINKS = False
    ANDERSON_SHOW_INFO_BOX = False

    # Orange/cross-family plotting policy.
    #
    # v59: do NOT create orange curves by simply connecting equal array indices
    # across raw strips.  That can be visually tempting, but it is not generally a
    # physical characteristic once a strip has been truncated at the phi_ref wall:
    # the raw bracketing node beyond the wall is not always used as the parent node
    # for the next downstream strip.  Connecting those raw nodes index-by-index can
    # therefore create artificial kinks.
    #
    # Instead, every orange segment is drawn from the actual Q parent point used in
    # anderson_field_point_planar() to the raw computed P point.  That means the
    # orange family shown in the plot is exactly the cross-family characteristic
    # information used by the MOC solve.  The green wall is still the interpolated
    # phi_ref streamline.
    orange_js = list(range(1, max(1, len(x_AB_line) - 1)))

    if ANDERSON_DEBUG_PLOT_FIRST_ACCEPTED_STRIP_ONLY:
        if len(anderson_strips) == 0:
            raise RuntimeError("No accepted Anderson strips are available for first-strip debug plotting.")
        plotted_strips = [anderson_strips[0]]
    elif ANDERSON_DEBUG_PLOT_TO_TX:
        if len(anderson_strips) == 0:
            raise RuntimeError("No accepted Anderson strips are available for TX/SD march plotting.")
        # Plot the accepted net through SD, not through the full optional tail.
        plot_body_index = int(SD_BODY_INDEX)
        plotted_strips = [st for st in anderson_strips if int(st.get('body_index', -1)) <= plot_body_index]
        if len(plotted_strips) == 0:
            raise RuntimeError("No accepted Anderson strips remain after SD-index filtering.")
    elif ANDERSON_DEBUG_PLOT_FIRST_N_ACCEPTED_STRIPS:
        if len(anderson_strips) == 0:
            raise RuntimeError("No accepted Anderson strips are available for first-N strip debug plotting.")
        n_debug_strips = min(int(ANDERSON_DEBUG_N_ACCEPTED_STRIPS_TO_PLOT), len(anderson_strips))
        plotted_strips = list(anderson_strips[:n_debug_strips])
    elif ANDERSON_PLOT_ALL_DOWNSTREAM_STRIPS:
        plotted_strips = list(anderson_strips)
    else:
        blue_indices = _unique_evenly_spaced_indices(len(anderson_strips), len(orange_js))
        plotted_strips = [anderson_strips[i] for i in blue_indices]


    print("\n--- TX characteristic-net plot selection ---")
    print(f"accepted strips available = {len(anderson_strips)}")
    print(f"plotted strips            = {len(plotted_strips)}")
    if len(plotted_strips) > 0:
        print(f"last plotted body index   = {int(plotted_strips[-1].get('body_index', -1))}")
        print(f"last plotted body Mach    = {float(plotted_strips[-1].get('body_M', np.nan)):.6f}")
    print(f"target TX body index      = {TX_BODY_INDEX}")
    print(f"selected SD body index    = {SD_BODY_INDEX}")
    print(f"target body Mach          = {M_cbTX_target:.6f}")


    def _strip_plot_xy(st):
        """Return the strip coordinates used only for plotting the sampled lattice."""
        if ANDERSON_PLOT_BLUE_TO_BRACKETING_RAW_POINT and "raw_x" in st and len(st["raw_x"]) >= len(st["x"]):
            return np.asarray(st["raw_x"], dtype=float), np.asarray(st["raw_y"], dtype=float)
        return np.asarray(st["x"], dtype=float), np.asarray(st["y"], dtype=float)

    if ANDERSON_PLOT_PRESTART_CANDIDATES and len(anderson_prestart_strips) > 0:
        for n, st in enumerate(anderson_prestart_strips):
            bx, by = _strip_plot_xy(st)
            lbl = 'pre-start candidate strips' if n == 0 else None
            ax.plot(bx, by, color='tab:blue', lw=0.75, alpha=0.22, ls='--', label=lbl)

    for n, st in enumerate(plotted_strips):
        lbl = (None if PRESENTATION_MODE else 'Anderson downstream strips') if n == 0 else None
        bx, by = _strip_plot_xy(st)
        ax.plot(bx, by, color='tab:blue', lw=0.85, alpha=0.78, label=lbl)

    # Cross-family characteristics: draw the local MOC cell edges.
    #
    # v63 change: the orange family is no longer plotted as long-looking families that
    # appear to originate only from AB.  Instead, it is drawn as the actual local edge
    # between adjacent blue strips for every interior field point:
    #
    #     previous_strip[j]  --->  current_strip[j]
    #
    # This is the same Q -> P relation used by the solver for the interior MOC point.
    # The last point of each current strip is the interpolated phi_ref wall point, so
    # it is deliberately excluded here; otherwise the plot can create artificial
    # wall-seeded orange hooks.  The green wall remains the actual cowl/free boundary.

    def _ray_segment_intersection(P, d, A, B, eps=1.0e-12):
        """Return (t, u, X) for P + t*d = A + u*(B-A), or None."""
        P = np.asarray(P, dtype=float)
        d = np.asarray(d, dtype=float)
        A = np.asarray(A, dtype=float)
        B = np.asarray(B, dtype=float)
        s = B - A
        den = d[0] * s[1] - d[1] * s[0]
        if abs(den) < eps:
            return None
        AP = A - P
        t = (AP[0] * s[1] - AP[1] * s[0]) / den
        u = (AP[0] * d[1] - AP[1] * d[0]) / den
        if -1.0e-10 <= u <= 1.0 + 1.0e-10:
            X = P + t * d
            return float(t), float(u), X
        return None


    def _plot_body_boundary_cross_links(strips, color='tab:orange', alpha=0.82, lw=0.82, ls='-', label_first=False):
        """
        Plot the missing near-bodyside cross-family boundary segments.

        This version does NOT use an arbitrary visual extrapolation.  For each
        prescribed bodyside station, it constructs the opposite-family characteristic
        from the local wall state itself:

            dy/dx = tan(theta_wall - mu_wall)   or   tan(theta_wall + mu_wall)

        and intersects that line with the previous blue strip.  The branch whose
        slope is closest to the first available interior parent-link direction is
        selected; this keeps the plotted wall-link on the same family as the orange
        interior links.  If no interior link is available, the C- branch is used,
        which is the orange family for the current upper-wall/lower-free convention.

        This is still plotting only: it does not modify the computed field or the
        green phi_ref free boundary.  It simply displays the boundary characteristic
        that is implicit in Anderson's boundary-point construction.
        """
        if not strips:
            return

        did_label = False
        columns = [anderson_initial_strip] + list(strips)

        for k in range(1, len(columns)):
            prev = columns[k - 1]
            curr = columns[k]

            # Current prescribed wall/body point and local wall state.
            cx = np.asarray(curr.get('raw_x', curr['x']), dtype=float)
            cy = np.asarray(curr.get('raw_y', curr['y']), dtype=float)
            cM = np.asarray(curr.get('raw_M', curr.get('M', np.full_like(cx, np.nan))), dtype=float)
            cth = np.asarray(curr.get('raw_theta', curr.get('theta', np.full_like(cx, np.nan))), dtype=float)
            if len(cx) < 1 or len(cy) < 1 or not np.all(np.isfinite([cx[0], cy[0]])):
                continue
            if len(cM) < 1 or len(cth) < 1 or not np.all(np.isfinite([cM[0], cth[0]])) or cM[0] <= 1.0:
                continue

            C = np.array([cx[0], cy[0]], dtype=float)
            mu_wall = float(np.arcsin(np.clip(1.0 / cM[0], -1.0, 1.0)))
            theta_wall = float(cth[0])

            # Candidate characteristic slopes from the wall point.
            candidate_angles = [theta_wall - mu_wall, theta_wall + mu_wall]

            # Choose the candidate that matches the first actual interior orange link.
            # This prevents accidentally drawing the blue-family wall ray.
            target_angle = None
            rpx = np.asarray(curr.get('raw_parent_x', np.full_like(cx, np.nan)), dtype=float)
            rpy = np.asarray(curr.get('raw_parent_y', np.full_like(cy, np.nan)), dtype=float)
            if len(cx) > 1 and len(rpx) > 1 and np.all(np.isfinite([rpx[1], rpy[1], cx[1], cy[1]])):
                dx_ref = float(cx[1] - rpx[1])
                dy_ref = float(cy[1] - rpy[1])
                if abs(dx_ref) + abs(dy_ref) > 1.0e-12:
                    target_angle = float(np.arctan2(dy_ref, dx_ref))

            if target_angle is not None:
                def _angle_error(a, b):
                    return abs(np.arctan2(np.sin(a - b), np.cos(a - b)))
                char_angle = min(candidate_angles, key=lambda a: _angle_error(a, target_angle))
            else:
                char_angle = candidate_angles[0]

            # Intersect the selected wall characteristic with the previous blue strip.
            # Search both ray directions and keep the closest intersection on the
            # upstream/previous strip.  This makes the routine robust to sign convention.
            d_base = np.array([np.cos(char_angle), np.sin(char_angle)], dtype=float)
            px, py = _strip_plot_xy(prev)
            best = None

            for sgn in (+1.0, -1.0):
                d = sgn * d_base
                for m in range(0, min(len(px), len(py)) - 1):
                    if not np.all(np.isfinite([px[m], py[m], px[m+1], py[m+1]])):
                        continue
                    out = _ray_segment_intersection(C, d, (px[m], py[m]), (px[m+1], py[m+1]))
                    if out is None:
                        continue
                    t, u, X = out
                    if t < -1.0e-10:
                        # The opposite direction will represent the same line with t>0.
                        continue
                    dist = abs(t)
                    if dist < 1.0e-10:
                        continue
                    # Avoid far-away accidental intersections caused by strip overshoots.
                    if dist > 2.0:
                        continue
                    if best is None or dist < best[0]:
                        best = (dist, X)

            if best is None:
                continue

            X = best[1]
            if np.hypot(C[0] - X[0], C[1] - X[1]) < 1.0e-8:
                continue

            lbl = (None if PRESENTATION_MODE else 'cross-family characteristics') if (label_first and not did_label) else None
            ax.plot([X[0], C[0]], [X[1], C[1]], color=color, lw=lw, alpha=alpha, ls=ls, label=lbl, zorder=6.0)
            did_label = True

    def _plot_local_cross_family_cell_edges(strips, color='tab:orange', alpha=0.82, lw=0.82, ls='-', label_first=True):
        did_label = False
        columns = [anderson_initial_strip] + list(strips)

        for k in range(1, len(columns)):
            prev = columns[k - 1]
            curr = columns[k]

            px = np.asarray(prev['x'], dtype=float)
            py = np.asarray(prev['y'], dtype=float)
            pphi = np.asarray(prev.get('phi', np.full_like(px, np.nan)), dtype=float)

            cx = np.asarray(curr['x'], dtype=float)
            cy = np.asarray(curr['y'], dtype=float)
            cphi = np.asarray(curr.get('phi', np.full_like(cx, np.nan)), dtype=float)

            # Exclude the body point j=0 and exclude the current-strip wall point.
            # The body point is a boundary node, and the last current point is the
            # interpolated green wall closure rather than a sampled interior lattice node.
            n = min(len(px), len(cx) - 1)
            if n <= 1:
                continue

            for j in range(1, n):
                if not np.all(np.isfinite([px[j], py[j], cx[j], cy[j]])):
                    continue

                # Keep only true interior-to-interior links when phi is available.
                # This removes the same wall-hook artifact without deleting the upper
                # bodyside part of the net.
                if j < len(pphi) and j < len(cphi) and np.all(np.isfinite([pphi[j], cphi[j]])):
                    dom_sign = 1.0 if (phi_body_known - phi_ref_lower_cowl) >= 0.0 else -1.0
                    pside = float((pphi[j] - phi_ref_lower_cowl) * dom_sign)
                    cside = float((cphi[j] - phi_ref_lower_cowl) * dom_sign)
                    phi_tol = 1.0e-10 * max(1.0, abs(phi_ref_lower_cowl))
                    if pside <= phi_tol or cside <= phi_tol:
                        continue

                if np.hypot(cx[j] - px[j], cy[j] - py[j]) < 1.0e-8:
                    continue

                lbl = (None if PRESENTATION_MODE else 'cross-family characteristics') if (label_first and not did_label) else None
                ax.plot([px[j], cx[j]], [py[j], cy[j]], color=color, lw=lw, alpha=alpha, ls=ls, label=lbl)
                did_label = True


    def _plot_parent_link_segments(strips, color='tab:orange', alpha=0.82, lw=0.82, ls='-', label_first=True):
        """Legacy/debug parent-link plotter.  Disabled by default in v63."""
        did_label = False
        for st in strips:
            rx = np.asarray(st.get('raw_x', st['x']), dtype=float)
            ry = np.asarray(st.get('raw_y', st['y']), dtype=float)
            rphi = np.asarray(st.get('raw_phi', st.get('phi', np.full_like(rx, np.nan))), dtype=float)
            px = np.asarray(st.get('raw_parent_x', np.full_like(rx, np.nan)), dtype=float)
            py = np.asarray(st.get('raw_parent_y', np.full_like(ry, np.nan)), dtype=float)
            pphi = np.asarray(st.get('raw_parent_phi', np.full_like(rx, np.nan)), dtype=float)
            nseg = min(len(rx), len(ry), len(rphi), len(px), len(py), len(pphi))
            for j in range(1, nseg):
                if not np.all(np.isfinite([px[j], py[j], rx[j], ry[j]])):
                    continue
                x0_, y0_ = float(px[j]), float(py[j])
                x1_, y1_ = float(rx[j]), float(ry[j])
                if np.all(np.isfinite([pphi[j], rphi[j]])):
                    dom_sign = 1.0 if (phi_body_known - phi_ref_lower_cowl) >= 0.0 else -1.0
                    pside = float((pphi[j] - phi_ref_lower_cowl) * dom_sign)
                    rside = float((rphi[j] - phi_ref_lower_cowl) * dom_sign)
                    phi_tol = 1.0e-10 * max(1.0, abs(phi_ref_lower_cowl))
                    if (ANDERSON_PLOT_ORANGE_SKIP_WALL_SEEDED_HOOKS and pside <= phi_tol and rside < -phi_tol):
                        continue
                    if pside < -phi_tol and rside < -phi_tol:
                        continue
                    if ANDERSON_PLOT_ORANGE_CLIP_TO_PHI_REF and pside > phi_tol and rside < -phi_tol:
                        frac = float(np.clip((phi_ref_lower_cowl - pphi[j]) / (rphi[j] - pphi[j]), 0.0, 1.0))
                        x1_ = x0_ + frac * (x1_ - x0_)
                        y1_ = y0_ + frac * (y1_ - y0_)
                if np.hypot(x1_ - x0_, y1_ - y0_) < 1.0e-8:
                    continue
                lbl = (None if PRESENTATION_MODE else 'cross-family characteristics') if (label_first and not did_label) else None
                ax.plot([x0_, x1_], [y0_, y1_], color=color, lw=lw, alpha=alpha, ls=ls, label=lbl)
                did_label = True


    if ANDERSON_PLOT_ORANGE_BY_LOCAL_CELL_EDGES:
        # First add the incoming boundary-characteristic closures at the prescribed
        # bodyside stations, then add the ordinary interior cell edges.
        if ANDERSON_PLOT_ORANGE_BODY_BOUNDARY_LINKS:
            _plot_body_boundary_cross_links(plotted_strips, color='tab:orange', alpha=0.82, lw=0.82, ls='-', label_first=False)
        _plot_local_cross_family_cell_edges(plotted_strips, color='tab:orange', alpha=0.82, lw=0.82, ls='-', label_first=True)
    elif ANDERSON_PLOT_ORANGE_BY_PARENT_LINKS:
        _plot_parent_link_segments(plotted_strips, color='tab:orange', alpha=0.82, lw=0.82, ls='-', label_first=True)
    else:
        # Legacy index-column plot, retained only for debugging.
        all_mesh_columns = [anderson_initial_strip] + plotted_strips
        for n, j in enumerate(orange_js):
            xs = []
            ys = []
            for st in all_mesh_columns:
                px_, py_ = _strip_plot_xy(st)
                if j >= len(px_):
                    break
                xj = px_[j]
                yj = py_[j]
                if not np.isfinite(xj) or not np.isfinite(yj):
                    break
                xs.append(xj)
                ys.append(yj)
            if len(xs) >= 2:
                lbl = (None if PRESENTATION_MODE else 'cross-family characteristics') if n == 0 else None
                ax.plot(xs, ys, color='tab:orange', lw=0.82, alpha=0.82, ls='-', label=lbl)

    # Anderson wall / phi_ref free-boundary points.
    if ANDERSON_DEBUG_PLOT_FIRST_ACCEPTED_STRIP_ONLY:
        first_D = plotted_strips[0].get('D', None)
        if first_D is not None:
            ax.scatter([first_D['x']], [first_D['y']], s=58, color='tab:green',
                       marker='D', edgecolor='k', zorder=9, label='first phi_ref point D')
            ax.text(first_D['x'] + 0.04, first_D['y'] - 0.08, 'D', fontsize=11,
                    weight='bold', color='tab:green')
    elif ANDERSON_DEBUG_PLOT_FIRST_N_ACCEPTED_STRIPS or ANDERSON_DEBUG_PLOT_TO_TX:
        n_wall_debug = min(len(plotted_strips) + 1, len(anderson_wall_x))
        if ANDERSON_DEBUG_PLOT_TO_TX:
            wall_label = f'phi_ref cowl points to TX ({n_wall_debug-1})'
        else:
            wall_label = f'first {n_wall_debug-1} phi_ref cowl points'
        _wall_marker = None if PRESENTATION_MODE else 'D'
        _wall_ms = 0 if PRESENTATION_MODE else 4
        ax.plot(anderson_wall_x[:n_wall_debug], anderson_wall_y[:n_wall_debug],
                color='tab:green', lw=2.0, marker=_wall_marker, ms=_wall_ms,
                label='MOC-generated cowl interior wall' if PRESENTATION_MODE else wall_label)

        # Even in debug-plot-to-SD/TX mode, show the post-SD outlet extension.
        # Earlier v91 only showed this in the non-debug plotting branch, so the
        # final horizontal segment could be present in the exported wall arrays but
        # invisible in the diagnostic plot.
        if POST_SD_EXTENSION_ACTIVE:
            # Post-SD CAD/CFD outlet extension: show it as a plain black wall
            # segment.  Do NOT put an open-circle marker at the MOC-derived SD
            # cowl point; that point remains part of the green Anderson phi_ref
            # wall.  Only the final outlet-plane point gets the bodyside-style
            # open-circle marker.
            ax.plot(
                x_cowl_outlet_extension,
                y_cowl_outlet_extension,
                color='k',
                lw=1.6,
                ls='-',
                alpha=1.0,
                zorder=9.4,
                label='_nolegend_',
            )
            if not PRESENTATION_MODE:
                ax.scatter(
                    [x_cowl_outlet],
                    [y_cowl_outlet],
                    s=42,
                    marker='o',
                    facecolor='white',
                    edgecolor='k',
                    linewidth=1.2,
                    zorder=9.8,
                    label='_nolegend_',
                )
    else:
        _wall_marker = None if PRESENTATION_MODE else 'D'
        _wall_ms = 0 if PRESENTATION_MODE else 4
        ax.plot(anderson_wall_x, anderson_wall_y, color='tab:green', lw=2.4,
                marker=_wall_marker, ms=_wall_ms, label='MOC-generated cowl interior wall' if PRESENTATION_MODE else 'Anderson phi_ref cowl wall')
        if POST_SD_EXTENSION_ACTIVE:
            # Post-SD CAD/CFD outlet extension: show it as a plain black wall
            # segment.  Do NOT put an open-circle marker at the MOC-derived SD
            # cowl point; that point remains part of the green Anderson phi_ref
            # wall.  Only the final outlet-plane point gets the bodyside-style
            # open-circle marker.
            ax.plot(
                x_cowl_outlet_extension,
                y_cowl_outlet_extension,
                color='k',
                lw=1.6,
                ls='-',
                alpha=1.0,
                zorder=9.4,
                label='_nolegend_',
            )
            if not PRESENTATION_MODE:
                ax.scatter(
                    [x_cowl_outlet],
                    [y_cowl_outlet],
                    s=42,
                    marker='o',
                    facecolor='white',
                    edgecolor='k',
                    linewidth=1.2,
                    zorder=9.8,
                    label='_nolegend_',
                )

    # A and B markers: blue open-circle markers, matching the blue characteristic family.
    if not PRESENTATION_MODE:
        ax.scatter(
            [x_body_init, x_cowl_cl_end],
            [y_body_init, y_cowl_cl_end],
            s=42,
            marker='o',
            facecolor='white',
            edgecolor='tab:blue',
            linewidth=1.2,
            zorder=10,
            label='_nolegend_',
        )
        ax.text(x_body_init + 0.04, y_body_init + 0.05, 'A', fontsize=11, weight='bold', color='tab:blue')
        ax.text(x_cowl_cl_end + 0.04, y_cowl_cl_end - 0.10, 'B', fontsize=11, weight='bold', color='tab:blue')

    info_full = (
        f"solved strips = {len(anderson_strips)}\n"
        f"wall pts = {len(anderson_wall_x)}\n"
        f"skipped upstream pts = {anderson_skipped_upstream_wall_points}\n"
        f"pre-start candidate strips = {len(anderson_prestart_strips)}\n"
        f"accepted blue/orange seeds = {len(plotted_strips)}/{len(orange_js)}\n"
        f"potential blue strips = {N_BLUE_STRIPS_POTENTIAL}\n"
        f"AB samples = {N_AB}\n"
        f"blue strips use raw bracket = {ANDERSON_PLOT_BLUE_TO_BRACKETING_RAW_POINT}\n"
        f"orange uses local cell edges = {ANDERSON_PLOT_ORANGE_BY_LOCAL_CELL_EDGES}\n"
        f"orange uses parent links = {ANDERSON_PLOT_ORANGE_BY_PARENT_LINKS}\n"
        f"parent index shift = j-1\n"
        f"orange skip wall hooks = {ANDERSON_PLOT_ORANGE_SKIP_WALL_SEEDED_HOOKS}\n"
        f"orange body boundary links = {ANDERSON_PLOT_ORANGE_BODY_BOUNDARY_LINKS}\n"
        f"phi_ref = {phi_ref_lower_cowl:.4e}"
    )
    if ANDERSON_SHOW_INFO_BOX:
        ax.text(0.02, 0.04, info_full, transform=ax.transAxes, fontsize=9,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.82, edgecolor='0.7'))

    if ANDERSON_DEBUG_PLOT_FIRST_ACCEPTED_STRIP_ONLY or ANDERSON_DEBUG_PLOT_FIRST_N_ACCEPTED_STRIPS or ANDERSON_DEBUG_PLOT_TO_TX:
        xs_zoom = [x_body_init, x_cowl_cl_end]
        ys_zoom = [y_body_init, y_cowl_cl_end]
        for st_zoom in plotted_strips:
            zx, zy = _strip_plot_xy(st_zoom)
            xs_zoom.extend(list(np.asarray(zx, dtype=float)))
            ys_zoom.extend(list(np.asarray(zy, dtype=float)))
            D_zoom = st_zoom.get('D', None)
            if D_zoom is not None:
                xs_zoom.append(float(D_zoom['x']))
                ys_zoom.append(float(D_zoom['y']))
        if ANDERSON_DEBUG_PLOT_FIRST_N_ACCEPTED_STRIPS or ANDERSON_DEBUG_PLOT_TO_TX:
            n_wall_debug = min(len(plotted_strips) + 1, len(anderson_wall_x))
            xs_zoom.extend(list(np.asarray(anderson_wall_x[:n_wall_debug], dtype=float)))
            ys_zoom.extend(list(np.asarray(anderson_wall_y[:n_wall_debug], dtype=float)))
        xs_zoom = np.asarray(xs_zoom, dtype=float)
        ys_zoom = np.asarray(ys_zoom, dtype=float)
        good_zoom = np.isfinite(xs_zoom) & np.isfinite(ys_zoom)
        if np.any(good_zoom):
            xmin_z, xmax_z = np.nanmin(xs_zoom[good_zoom]), np.nanmax(xs_zoom[good_zoom])
            ymin_z, ymax_z = np.nanmin(ys_zoom[good_zoom]), np.nanmax(ys_zoom[good_zoom])
            ax.set_xlim(xmin_z - 0.15 * max(xmax_z - xmin_z, 1.0), xmax_z + 0.15 * max(xmax_z - xmin_z, 1.0))
            ax.set_ylim(ymin_z - 0.25 * max(ymax_z - ymin_z, 0.5), ymax_z + 0.25 * max(ymax_z - ymin_z, 0.5))

    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_title('Anderson debug: MOC net marched from TX to SD uniformity')
    ax.grid(True)
    ax.axis('equal')
    if SHOW_PLOT_LEGEND:
        ax.legend(loc='best')
    if PRESENTATION_MODE:
        ax.set_title('')
        ax.legend(loc='best', framealpha=0.95, fontsize=9)
    plt.tight_layout()
    if PRESENTATION_MODE and PRESENTATION_INCLUDE_MOC_NET_FIGURE:
        _presentation_save_figure(plt.gcf(), '04_internal_compression_MOC_net')
    plt.show()

    # ============================================================
    # MOC DIAGNOSTIC PLOTS
    # ============================================================
    def _arclength_from_xy(x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if len(x) == 0:
            return np.asarray([], dtype=float)
        ds = np.hypot(np.diff(x), np.diff(y))
        return np.concatenate([[0.0], np.cumsum(ds)])


    def _safe_static_pressure_from_M(M):
        return static_pressure_from_M_pt(np.asarray(M, dtype=float), pt3, gamma)


    def _collect_cowl_side_state_to_sd(include_outlet_extension=True):
        """Return cowl-side wall/state arrays from B through selected SD.

        The MOC cowl state is taken from each strip's phi_ref D point.  The optional
        horizontal outlet extension is appended with the selected SD state held
        constant.  That extension is a CAD/CFD convenience after the MOC solve, so
        holding the state constant is the intended diagnostic representation.
        """
        xs = [float(x_cowl_cl_end)]
        ys = [float(y_cowl_cl_end)]
        Ms = [float(M3)]
        ths = [float(theta_cwcl_global)]

        for st in anderson_strips:
            if int(st.get('body_index', -1)) > int(SD_BODY_INDEX):
                continue
            D = st.get('D', None)
            if D is None:
                continue
            xs.append(float(D['x']))
            ys.append(float(D['y']))
            Ms.append(float(D['M']))
            ths.append(float(D['theta']))

        if include_outlet_extension and POST_SD_EXTENSION_ACTIVE:
            # Append only the outlet endpoint; the straight segment between the SD
            # cowl point and outlet endpoint carries the selected-SD state.
            if len(xs) == 0 or abs(xs[-1] - x_cowl_outlet) > 1.0e-10 or abs(ys[-1] - y_cowl_outlet) > 1.0e-10:
                xs.append(float(x_cowl_outlet))
                ys.append(float(y_cowl_outlet))
                Ms.append(float(Ms[-1]))
                ths.append(float(ths[-1]))

        return (
            np.asarray(xs, dtype=float),
            np.asarray(ys, dtype=float),
            np.asarray(Ms, dtype=float),
            np.asarray(ths, dtype=float),
        )


    def _plot_moc_side_diagnostics():
        # Body side through SD plus the straight body outlet station, if present.
        body_end_idx = int(SD_BODY_INDEX)
        xb = np.asarray(x_body_moc[:body_end_idx + 1], dtype=float)
        yb = np.asarray(y_body_moc[:body_end_idx + 1], dtype=float)
        Mb = np.asarray(M_body_moc[:body_end_idx + 1], dtype=float)
        thb = np.asarray(theta_body_moc[:body_end_idx + 1], dtype=float)

        # If a cowl outlet extension exists, the body already terminates at x_SD; no
        # extra body point is needed.  Both walls share the vertical outlet plane.
        sb = _arclength_from_xy(xb, yb)

        xc, yc, Mc, thc = _collect_cowl_side_state_to_sd(include_outlet_extension=True)
        sc = _arclength_from_xy(xc, yc)

        pb = _safe_static_pressure_from_M(Mb)
        pc = _safe_static_pressure_from_M(Mc)

        # Tangent diagnostic for the final CAD/CFD cowl contour used downstream.
        xct = np.concatenate([np.asarray(anderson_wall_x, dtype=float), x_cowl_outlet_extension[1:] if POST_SD_EXTENSION_ACTIVE else np.asarray([], dtype=float)])
        yct = np.concatenate([np.asarray(anderson_wall_y, dtype=float), y_cowl_outlet_extension[1:] if POST_SD_EXTENSION_ACTIVE else np.asarray([], dtype=float)])
        sct = _arclength_from_xy(xct, yct)
        theta_tangent_cowl = np.degrees(np.arctan(dydx_polyline(xct, yct))) if len(xct) >= 2 else np.asarray([], dtype=float)

        # Useful additional diagnostic: local inviscid passage height/area sampled at
        # the cowl x-locations.  For this 2-D rectangular model, A = h*w.
        y_body_at_cowl_x = np.interp(xct, x_body_moc, y_body_moc, left=np.nan, right=np.nan)
        h_local = y_body_at_cowl_x - yct
        A_local = h_local * w

        # 1) Mach evolution along both sides.
        fig, ax = plt.subplots(figsize=(10.5, 4.2))
        ax.plot(sb, Mb, 'k-', lw=1.8, marker='o', ms=3.5, mfc='white', mec='k', label='bodyside')
        ax.plot(sc, Mc, color='tab:green', lw=1.8, marker='D', ms=3.5, label='cowl / phi_ref')
        ax.axhline(M_cbTX_target, color='0.45', lw=1.0, ls='--', label='target M')
        ax.set_xlabel('wall arclength from MOC start / cowl seed [m]')
        ax.set_ylabel('Mach number [-]')
        ax.set_title('MOC diagnostic: Mach evolution along body and cowl sides')
        ax.grid(True)
        if SHOW_MOC_DIAGNOSTIC_PLOT_LEGENDS:
            ax.legend(loc='best')
        plt.tight_layout()
        plt.show()

        # 2) Static pressure evolution along both sides.
        fig, ax = plt.subplots(figsize=(10.5, 4.2))
        ax.plot(sb, pb / 1000.0, 'k-', lw=1.8, marker='o', ms=3.5, mfc='white', mec='k', label='bodyside')
        ax.plot(sc, pc / 1000.0, color='tab:green', lw=1.8, marker='D', ms=3.5, label='cowl / phi_ref')
        ax.set_xlabel('wall arclength from MOC start / cowl seed [m]')
        ax.set_ylabel('static pressure [kPa]')
        ax.set_title('MOC diagnostic: static pressure evolution along body and cowl sides')
        ax.grid(True)
        if SHOW_MOC_DIAGNOSTIC_PLOT_LEGENDS:
            ax.legend(loc='best')
        plt.tight_layout()
        plt.show()

        # 3) Static-pressure gradient along both sides.
        # This is useful for judging adverse-pressure-gradient regions before CFD.
        # Units are kPa/m with respect to each wall's own arclength coordinate.
        dpds_b = np.gradient(pb, sb) if len(sb) >= 2 else np.asarray([], dtype=float)
        dpds_c = np.gradient(pc, sc) if len(sc) >= 2 else np.asarray([], dtype=float)

        fig, ax = plt.subplots(figsize=(10.5, 4.2))
        if len(dpds_b):
            ax.plot(sb, dpds_b / 1000.0, 'k-', lw=1.8, marker='o', ms=3.5, mfc='white', mec='k', label='bodyside')
        if len(dpds_c):
            ax.plot(sc, dpds_c / 1000.0, color='tab:green', lw=1.8, marker='D', ms=3.5, label='cowl / phi_ref')
        ax.axhline(0.0, color='0.45', lw=1.0, ls='--')
        ax.set_xlabel('wall arclength from MOC start / cowl seed [m]')
        ax.set_ylabel('static-pressure gradient dp/ds [kPa/m]')
        ax.set_title('MOC diagnostic: static-pressure gradient along body and cowl sides')
        ax.grid(True)
        if SHOW_MOC_DIAGNOSTIC_PLOT_LEGENDS:
            ax.legend(loc='best')
        plt.tight_layout()
        plt.show()

        # 4) Optional normalized pressure-gradient diagnostic.
        # d(ln p)/ds is less tied to absolute pressure level and can be helpful
        # when comparing operating points or profiles.
        dlnpds_b = np.gradient(np.log(np.maximum(pb, 1.0e-300)), sb) if len(sb) >= 2 else np.asarray([], dtype=float)
        dlnpds_c = np.gradient(np.log(np.maximum(pc, 1.0e-300)), sc) if len(sc) >= 2 else np.asarray([], dtype=float)

        fig, ax = plt.subplots(figsize=(10.5, 4.2))
        if len(dlnpds_b):
            ax.plot(sb, dlnpds_b, 'k-', lw=1.8, marker='o', ms=3.5, mfc='white', mec='k', label='bodyside')
        if len(dlnpds_c):
            ax.plot(sc, dlnpds_c, color='tab:green', lw=1.8, marker='D', ms=3.5, label='cowl / phi_ref')
        ax.axhline(0.0, color='0.45', lw=1.0, ls='--')
        ax.set_xlabel('wall arclength from MOC start / cowl seed [m]')
        ax.set_ylabel('normalized pressure gradient d(ln p)/ds [1/m]')
        ax.set_title('MOC diagnostic: normalized pressure gradient along body and cowl sides')
        ax.grid(True)
        if SHOW_MOC_DIAGNOSTIC_PLOT_LEGENDS:
            ax.legend(loc='best')
        plt.tight_layout()
        plt.show()

        # 5) Cowl wall tangent angle.
        fig, ax = plt.subplots(figsize=(10.5, 4.2))
        ax.plot(sct, theta_tangent_cowl, 'k-', lw=1.8, marker='o', ms=3.5, mfc='white', mec='k')
        ax.axhline(theta_cbTX_deg, color='0.45', lw=1.0, ls='--')
        ax.set_xlabel('cowl arclength from cowl seed B [m]')
        ax.set_ylabel('local cowl tangent angle [deg]')
        ax.set_title('MOC diagnostic: cowl-side wall tangent angle')
        ax.grid(True)
        plt.tight_layout()
        plt.show()

        # 6) Extra diagnostic: passage height and area along the generated cowl.
        fig, ax1 = plt.subplots(figsize=(10.5, 4.2))
        ax1.plot(sct, h_local, 'k-', lw=1.8, marker='o', ms=3.5, mfc='white', mec='k', label='height')
        ax1.set_xlabel('cowl arclength from cowl seed B [m]')
        ax1.set_ylabel('local passage height [m]')
        ax1.grid(True)
        ax2 = ax1.twinx()
        ax2.plot(sct, A_local, color='0.35', lw=1.4, ls='--', label='area')
        ax2.set_ylabel('local rectangular area h·w [m²]')
        ax1.set_title('MOC diagnostic: passage height / area sampled along cowl')
        if SHOW_MOC_DIAGNOSTIC_PLOT_LEGENDS:
            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')
        plt.tight_layout()
        plt.show()

        print("\n--- Additional MOC diagnostic plots ---")
        print(f"diagnostic body points plotted       = {len(xb):d}")
        print(f"diagnostic cowl state points plotted = {len(xc):d}")
        print(f"diagnostic cowl tangent points       = {len(xct):d}")
        if len(Mc):
            print(f"cowl-side M range in plotted data    = {np.nanmin(Mc):.6f} .. {np.nanmax(Mc):.6f}")
        if len(pc):
            print(f"cowl-side p range in plotted data    = {np.nanmin(pc):.3f} .. {np.nanmax(pc):.3f} Pa")
        if len(dpds_b):
            print(f"bodyside dp/ds range plotted         = {np.nanmin(dpds_b)/1000.0:.6f} .. {np.nanmax(dpds_b)/1000.0:.6f} kPa/m")
        if len(dpds_c):
            print(f"cowl-side dp/ds range plotted        = {np.nanmin(dpds_c)/1000.0:.6f} .. {np.nanmax(dpds_c)/1000.0:.6f} kPa/m")
        if len(dlnpds_b):
            print(f"bodyside dlnp/ds range plotted       = {np.nanmin(dlnpds_b):.6f} .. {np.nanmax(dlnpds_b):.6f} 1/m")
        if len(dlnpds_c):
            print(f"cowl-side dlnp/ds range plotted      = {np.nanmin(dlnpds_c):.6f} .. {np.nanmax(dlnpds_c):.6f} 1/m")
        if len(theta_tangent_cowl):
            print(f"cowl tangent range in plotted data   = {np.nanmin(theta_tangent_cowl):.6f} .. {np.nanmax(theta_tangent_cowl):.6f} deg")
        if len(A_local):
            print(f"passage area range in plotted data   = {np.nanmin(A_local):.6f} .. {np.nanmax(A_local):.6f} m^2")


    # ============================================================
    # PLOT: combined external + internal supersonic compression geometry
    # ============================================================
    if SHOW_COMBINED_SUPERSONIC_GEOMETRY_PLOT:
        fig, ax = plt.subplots(figsize=(12.5, 5.4))

        # External compression system geometry: all solid black surfaces.
        ax.plot([x0, x_ramp2_start], [y0, y_ramp2_start], 'k-', lw=2.0, label='external ramp 1')
        ax.plot([x_ramp2_start, x_ramp2_end], [y_ramp2_start, y_ramp2_end], 'k-', lw=2.0, label='external ramp 2')
        ax.plot([x_ramp2_end, x_cowl_lip], [y_ramp2_end, y_cowl_lip], 'k-', lw=1.8, alpha=0.85, label='external-to-internal cowl link')

        # All shocks in this overview are shown consistently as red dashed lines.
        ax.plot(x_shock1, y_shock1, 'r--', lw=1.3, alpha=0.9, label='external shock 1')
        ax.plot(x_shock2, y_shock2, 'r--', lw=1.3, alpha=0.9, label='external shock 2')
        ax.plot([x_cowl_lip, x_cbsh_start], [y_cowl_lip, y_cbsh_start], 'r--', lw=1.2, alpha=0.8, label='cowl shock')

        # Internal supersonic compression system geometry: all solid black surfaces.
        ax.plot([x_internal_start, x_cbsh_start], [y_internal_start, y_cbsh_start], 'k-', lw=2.0, alpha=1.0, label='internal ramp 2 continuation')
        ax.plot(x_shoulder, y_shoulder, 'k-', lw=1.9, label='internal shoulder')
        ax.plot([x_cbsh_end, x_TX], [y_cbsh_end, y_cbTX], 'k-', lw=2.0, label='internal bodyside compression')
        ax.plot([x_TX, x_SD], [y_cbTX, y_cbSD], 'k-', lw=1.7, label='TX to SD bodyside')
        ax.plot([x_cowl_lip, x_cowl_cl_end], [y_cowl_lip, y_cowl_cl_end], 'k-', lw=2.0, label='constant-slope cowl section')
        ax.plot(np.asarray(anderson_wall_x, dtype=float), np.asarray(anderson_wall_y, dtype=float), 'k-', lw=2.0, label='Anderson free boundary')

        if POST_SD_EXTENSION_ACTIVE:
            ax.plot(x_cowl_outlet_extension, y_cowl_outlet_extension, 'k-', lw=1.8, label='horizontal outlet extension')

        if SHOW_COMBINED_SUPERSONIC_GEOMETRY_MARKERS:
            marker_kwargs = dict(s=42, marker='o', facecolor='white', edgecolor='k', linewidth=1.2, zorder=9)

            # Bodyside markers, including the requested additional ramp and transition points.
            _surface_marker_x = [
                x0,                 # ramp 1 start / inlet leading edge
                x_ramp2_start,      # ramp 2 start
                x_ramp2_end,        # ramp 2 end / external-internal transition
                x_cbsh_start,
                x1_sh,
                x_cbsh_end,
                x_TX,
                x_SD,
                x_cowl_lip,
                x_cowl_cl_end,
                x_cowl_SD,
            ]
            _surface_marker_y = [
                y0,
                y_ramp2_start,
                y_ramp2_end,
                y_cbsh_start,
                y1_sh,
                y_cbsh_end,
                y_cbTX,
                y_cbSD,
                y_cowl_lip,
                y_cowl_cl_end,
                y_cowl_SD,
            ]
            ax.scatter(_surface_marker_x, _surface_marker_y, **marker_kwargs)
            if POST_SD_EXTENSION_ACTIVE:
                ax.scatter([x_cowl_outlet], [y_cowl_outlet], **marker_kwargs)

        ax.set_xlabel('x [m]')
        ax.set_ylabel('y [m]')
        ax.set_title('Combined external and internal supersonic compression geometry')
        ax.axis('equal')
        ax.grid(True)
        if SHOW_PLOT_LEGEND:
            ax.legend()
        fig.tight_layout()
        plt.show()

    if SHOW_MOC_DIAGNOSTIC_PLOTS:
        _plot_moc_side_diagnostics()


    # ============================================================
    # PLOT: initial blocked geometry for Pointwise meshing routine
    # ============================================================
    if SHOW_BLOCKING_GEOMETRY_PLOT:
        fig, ax = plt.subplots(figsize=(12.5, 5.4))

        # Physical walls only, no shocks/reference station clutter.
        # Plot the same wall connectors that are exported to Pointwise/Glyph so the
        # preview cannot accidentally stop at SD when full-domain export is enabled.
        # Bleed connectors are over-plotted with a distinct style so the exported
        # SU2 bleed-marker sections are visible in the Pointwise blocking preview.
        physical_wall_style = dict(color="k", lw=2.0, zorder=3)
        bleed_wall_style = dict(color="tab:red", lw=3.0, zorder=5)

        for _name, (_xw, _yw) in pointwise_wall_connectors.items():
            if str(_name).startswith("BLEED_"):
                continue
            ax.plot(_xw, _yw, **physical_wall_style)

        for _name, (_xw, _yw) in pointwise_wall_connectors.items():
            if not str(_name).startswith("BLEED_"):
                continue
            ax.plot(_xw, _yw, **bleed_wall_style)

        # Blocking/domain connectors requested for the first blocking pass.
        block_style = dict(color="tab:blue", lw=1.8, ls="--", zorder=4)
        for name, (xb, yb) in blocking_connectors.items():
            ax.plot(xb, yb, **block_style)

        # Highlight endpoints and the newly-created cowl-wall intersection.
        marker_x = []
        marker_y = []
        for xb, yb in blocking_connectors.values():
            marker_x.extend([float(xb[0]), float(xb[-1])])
            marker_y.extend([float(yb[0]), float(yb[-1])])
        ax.scatter(marker_x, marker_y, s=34, marker="o", facecolor="white", edgecolor="tab:blue", linewidth=1.1, zorder=6)

        if SHOW_BLOCKING_GEOMETRY_LABELS:
            label_data = {
                "origin / ramp 1 start": (x0, y0),
                "ramp 1 end": (x_ramp2_start, y_ramp2_start),
                "cowl lip": (x_cowl_lip, y_cowl_lip),
                "ramp 2 end": (x_ramp2_end, y_ramp2_end),
                "shoulder straight end": (x1_sh, y1_sh),
                "cowl split point": (x_block_shoulder_straight_end, y_block_cowl_at_shoulder_straight_end),
                "SD body": (x_SD, y_cbSD),
                "SD cowl outlet": (x_cowl_outlet, y_cowl_outlet),
            }
            if FULL_DOMAIN_GEOMETRY_AVAILABLE:
                label_data.update({
                    "engine face top": (x_engine_face_eq_conical, y_engine_face_top),
                    "engine face bottom": (x_engine_face_eq_conical, y_engine_face_bottom),
                })
            if FULL_DOMAIN_GEOMETRY_AVAILABLE and INCLUDE_OUTFLOW_NOZZLE_IN_POINTWISE_EXPORT:
                label_data.update({
                    "nozzle throat top": (x_nozzle_throat, y_nozzle_conv_top[-1]),
                    "nozzle throat bottom": (x_nozzle_throat, y_nozzle_conv_bottom[-1]),
                    "nozzle outlet top": (x_nozzle_exit, y_nozzle_div_top[-1]),
                    "nozzle outlet bottom": (x_nozzle_exit, y_nozzle_div_bottom[-1]),
                })
            for txt, (xp, yp) in label_data.items():
                ax.annotate(
                    txt,
                    xy=(xp, yp),
                    xytext=(5, 5),
                    textcoords="offset points",
                    fontsize=8,
                    color="tab:blue",
                )

        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title("Initial blocked geometry for Pointwise meshing routine")
        ax.axis("equal")
        ax.grid(True)
        fig.tight_layout()
        plt.show()

    # ============================================================
    # STANDALONE SUBSONIC DIFFUSER SIZING ROUTINE
    # ============================================================
    # This section is deliberately placed at the very end of the script and does NOT
    # feed back into the reduced-domain Pointwise/Glyph geometry. It is only a
    # first-order sizing calculation for the future full-inlet geometry.
    #
    # Nomenclature used here:
    #   0 : freestream / inlet capture flow
    #   1 : flow after external shock 1 (ramp 1)
    #   2 : flow after external shock 2 (ramp 2)
    #   3 : flow after the cowl shock (start of internal MOC compression)
    #   4 : flow after internal MOC compression / immediately upstream of the
    #       terminal normal shock near TX
    #   5 : flow immediately downstream of the terminal normal shock
    #
    # The future engine-face / station-2 state is reported separately as the result
    # of the subsonic diffuser sizing. It is intentionally not mixed into the 0-5
    # indexing above.
    #
    # Assumptions for this first pass:
    #   1) The terminal shock is located near station TX.
    #   2) The Mach number immediately upstream of the terminal shock is taken as
    #      the inviscid/MOC design target M_cbTX_target.
    #   3) The terminal shock is modeled as a normal shock.
    #   4) The subsonic diffuser downstream of the shock is modeled as quasi-1D,
    #      isentropic diffusion from M5 to ENGINE_FACE_MACH_TARGET.
    #   5) The diffuser length is estimated from an equivalent conical half-angle,
    #      using equivalent circular diameters based on A_SD and A_engine_face.
    #   6) The 2-D sketch uses a smooth wall contour whose total length is set by
    #      the equivalent-conical estimate, so the plot looks like a smooth diffuser
    #      contour instead of a straight wedge.

    if ENABLE_SUBSONIC_DIFFUSER_DESIGN:

        def _normal_shock_downstream_mach(M1, gamma=1.4):
            """Downstream Mach number behind a normal shock."""
            M1 = float(M1)
            if M1 <= 1.0:
                return np.nan
            return np.sqrt(
                (1.0 + 0.5 * (gamma - 1.0) * M1**2) /
                (gamma * M1**2 - 0.5 * (gamma - 1.0))
            )

        def _normal_shock_static_ratios(M1, gamma=1.4):
            """Return p5/p4, rho5/rho4, T5/T4 across a normal shock."""
            M1 = float(M1)
            if M1 <= 1.0:
                return np.nan, np.nan, np.nan
            p5_p4 = 1.0 + (2.0 * gamma / (gamma + 1.0)) * (M1**2 - 1.0)
            rho5_rho4 = ((gamma + 1.0) * M1**2) / (2.0 + (gamma - 1.0) * M1**2)
            T5_T4 = p5_p4 / rho5_rho4
            return p5_p4, rho5_rho4, T5_T4

        def _area_mach_ratio(M, gamma=1.4):
            """Isentropic area-Mach relation A/A*."""
            M = float(M)
            if M <= 0.0:
                return np.nan
            return (1.0 / M) * (
                (2.0 / (gamma + 1.0)) * (1.0 + 0.5 * (gamma - 1.0) * M**2)
            ) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))

        def _state_from_M_pt_Tt(M, pt, Tt, gamma=1.4, R=287.05):
            """Static state from Mach number, total pressure, and total temperature."""
            M = float(M)
            fac = 1.0 + 0.5 * (gamma - 1.0) * M**2
            T = Tt / fac
            p = pt / (fac ** (gamma / (gamma - 1.0)))
            rho = p / (R * T)
            a = np.sqrt(gamma * R * T)
            u = M * a
            return p, T, rho, a, u

        def _smoothstep01(t):
            t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
            return 3.0 * t**2 - 2.0 * t**3

        # ----------------------------
        # 1) Station 4: pre-terminal-shock state
        # ----------------------------
        if SUBSONIC_DIFFUSER_PRE_SHOCK_MACH_SOURCE == "M_cbTX_target":
            M4 = float(M_cbTX_target)
        else:
            raise ValueError(
                "Unsupported SUBSONIC_DIFFUSER_PRE_SHOCK_MACH_SOURCE = "
                f"{SUBSONIC_DIFFUSER_PRE_SHOCK_MACH_SOURCE!r}"
            )

        if M4 <= 1.0:
            raise RuntimeError(
                "Subsonic diffuser sizing requires a supersonic station-4 Mach number. "
                f"Got M4 = {M4:.6f}."
            )

        # Downstream of the cowl shock, the MOC region is treated as homentropic
        # with pt3 and Tt3 up to the terminal shock.
        p4, T4, rho4, a4, u4 = _state_from_M_pt_Tt(M4, pt3, Tt3, gamma, R)
        pt4 = total_pressure(p4, M4, gamma)

        # ----------------------------
        # 2) Station 5: normal-shock jump near TX
        # ----------------------------
        M5 = _normal_shock_downstream_mach(M4, gamma)
        p5_p4, rho5_rho4, T5_T4 = _normal_shock_static_ratios(M4, gamma)

        p5 = p4 * p5_p4
        T5 = T4 * T5_T4
        rho5 = rho4 * rho5_rho4
        a5 = np.sqrt(gamma * R * T5)
        u5 = M5 * a5
        pt5 = total_pressure(p5, M5, gamma)
        Tt5 = T5 * (1.0 + 0.5 * (gamma - 1.0) * M5**2)

        # ----------------------------
        # 3) SD area and engine-face area
        # ----------------------------
        # Use the actual reduced-domain outlet plane as the future diffuser inlet.
        h_SD_diffuser = abs(float(y_cbSD - y_cowl_outlet))
        A_SD_diffuser = w * h_SD_diffuser

        M_engine_face_target = float(ENGINE_FACE_MACH_TARGET)
        if M_engine_face_target <= 0.0 or M_engine_face_target >= 1.0:
            raise RuntimeError(
                "ENGINE_FACE_MACH_TARGET should be subsonic for this diffuser sizing routine. "
                f"Got {M_engine_face_target:.6f}."
            )

        if M_engine_face_target >= M5:
            print(
                "\n[WARNING] ENGINE_FACE_MACH_TARGET is greater than or equal to the post-terminal-shock Mach.\n"
                "          The quasi-1D section would not be a diffuser in Mach-number sense."
            )

        area_mach_5 = _area_mach_ratio(M5, gamma)
        area_mach_engine_face = _area_mach_ratio(M_engine_face_target, gamma)
        A_engine_face = A_SD_diffuser * (area_mach_engine_face / area_mach_5)
        h_engine_face_constant_width = A_engine_face / w

        # Engine-face static state after isentropic subsonic diffusion. Total
        # pressure is the post-terminal-shock total pressure; total temperature is
        # unchanged across the normal shock and through the adiabatic diffuser.
        p_engine_face, T_engine_face, rho_engine_face, a_engine_face, u_engine_face = _state_from_M_pt_Tt(
            M_engine_face_target, pt5, Tt5, gamma, R
        )

        # ----------------------------
        # 4) Equivalent conical length
        # ----------------------------
        alpha_eq = np.deg2rad(float(SUBSONIC_DIFFUSER_EQ_CONICAL_ANGLE_DEG))
        D_eq_SD = np.sqrt(4.0 * A_SD_diffuser / np.pi)
        D_eq_engine_face = np.sqrt(4.0 * A_engine_face / np.pi)
        r_eq_SD = 0.5 * D_eq_SD
        r_eq_engine_face = 0.5 * D_eq_engine_face
        if alpha_eq <= 0.0:
            L_subsonic_diffuser_eq_conical = np.nan
        else:
            L_subsonic_diffuser_eq_conical = (r_eq_engine_face - r_eq_SD) / np.tan(alpha_eq)

        # 2-D constant-width reference length if the same equivalent half-angle is
        # interpreted as symmetric top/bottom wall divergence in a rectangular duct.
        if alpha_eq <= 0.0:
            L_subsonic_diffuser_2D_constant_width = np.nan
        else:
            L_subsonic_diffuser_2D_constant_width = (
                h_engine_face_constant_width - h_SD_diffuser
            ) / (2.0 * np.tan(alpha_eq))

        # Place the engine-face axis/midline at the SD midpoint to minimize turning.
        y_SD_mid = 0.5 * (y_cbSD + y_cowl_outlet)
        y_engine_face_top = y_SD_mid + 0.5 * h_engine_face_constant_width
        y_engine_face_bottom = y_SD_mid - 0.5 * h_engine_face_constant_width
        x_engine_face_eq_conical = x_SD + L_subsonic_diffuser_eq_conical
        x_engine_face_2D = x_SD + L_subsonic_diffuser_2D_constant_width

        # Smooth 2-D wall sketch based on the equivalent-conical diffuser length.
        x_diff_smooth = None
        y_top_diff_smooth = None
        y_bot_diff_smooth = None
        if np.isfinite(L_subsonic_diffuser_eq_conical) and L_subsonic_diffuser_eq_conical > 0.0:
            n_sd = 400
            x_diff_smooth = np.linspace(x_SD, x_engine_face_eq_conical, n_sd)
            t_diff = (x_diff_smooth - x_SD) / max(x_engine_face_eq_conical - x_SD, 1.0e-12)
            s_diff = _smoothstep01(t_diff)
            y_top_diff_smooth = y_cbSD + (y_engine_face_top - y_cbSD) * s_diff
            y_bot_diff_smooth = y_cowl_outlet + (y_engine_face_bottom - y_cowl_outlet) * s_diff

        print("\n===================================================")
        print("STANDALONE SUBSONIC DIFFUSER SIZING")
        print("===================================================")
        print("This section is not included in the Pointwise/Glyph reduced-domain export.")
        print(f"station-4 Mach source                = {SUBSONIC_DIFFUSER_PRE_SHOCK_MACH_SOURCE}")
        print(f"M4 (upstream of terminal shock)      = {M4:.6f}")
        print(f"M5 (downstream of terminal shock)    = {M5:.6f}")
        print(f"target engine-face Mach              = {M_engine_face_target:.6f}")
        print(f"equivalent conical half-angle        = {SUBSONIC_DIFFUSER_EQ_CONICAL_ANGLE_DEG:.6f} deg")

        print("\n--- Station 3: state after cowl shock / MOC reference ---")
        print(f"M3                                   = {M3:.6f}")
        print(f"p3                                   = {p3:.3f} Pa")
        print(f"T3                                   = {T3:.3f} K")
        print(f"rho3                                 = {rho3:.6f} kg/m^3")
        print(f"pt3                                  = {pt3:.3f} Pa")
        print(f"Tt3                                  = {Tt3:.3f} K")

        print("\n--- Station 4: immediately upstream of terminal shock near TX ---")
        print(f"M4                                   = {M4:.6f}")
        print(f"p4                                   = {p4:.3f} Pa")
        print(f"T4                                   = {T4:.3f} K")
        print(f"rho4                                 = {rho4:.6f} kg/m^3")
        print(f"u4                                   = {u4:.3f} m/s")
        print(f"pt4                                  = {pt4:.3f} Pa")

        print("\n--- Terminal normal-shock jump (4 -> 5) ---")
        print(f"p5/p4                                = {p5_p4:.6f}")
        print(f"rho5/rho4                            = {rho5_rho4:.6f}")
        print(f"T5/T4                                = {T5_T4:.6f}")
        print(f"pt5/pt4                              = {pt5 / pt4:.6f}")

        print("\n--- Station 5: immediately downstream of terminal shock / diffuser entry ---")
        print(f"M5                                   = {M5:.6f}")
        print(f"p5                                   = {p5:.3f} Pa")
        print(f"T5                                   = {T5:.3f} K")
        print(f"rho5                                 = {rho5:.6f} kg/m^3")
        print(f"u5                                   = {u5:.3f} m/s")
        print(f"pt5                                  = {pt5:.3f} Pa")

        print("\n--- Diffuser area sizing ---")
        print(f"SD body point                        = ({x_SD:.6f}, {y_cbSD:.6f}) m")
        print(f"SD / outlet cowl point               = ({x_cowl_outlet:.6f}, {y_cowl_outlet:.6f}) m")
        print(f"h_SD                                 = {h_SD_diffuser:.6f} m")
        print(f"A_SD                                 = {A_SD_diffuser:.6f} m^2")
        print(f"A/A* at station 5                    = {area_mach_5:.6f}")
        print(f"A/A* at engine-face Mach             = {area_mach_engine_face:.6f}")
        print(f"A_engine_face / A_SD                 = {A_engine_face / A_SD_diffuser:.6f}")
        print(f"A_engine_face                        = {A_engine_face:.6f} m^2")
        print(f"constant-width h_engine_face         = {h_engine_face_constant_width:.6f} m")

        print("\n--- Equivalent conical diffuser length ---")
        print(f"D_eq_SD                              = {D_eq_SD:.6f} m")
        print(f"D_eq_engine_face                     = {D_eq_engine_face:.6f} m")
        print(f"L_SD_to_engine_face, equivalent cone = {L_subsonic_diffuser_eq_conical:.6f} m")
        print(f"L_SD_to_engine_face, 2-D const-width = {L_subsonic_diffuser_2D_constant_width:.6f} m")
        print(f"engine-face centerline y             = {y_SD_mid:.6f} m")

        print("\n--- Engine-face state after isentropic subsonic diffusion ---")
        print(f"M_engine_face                        = {M_engine_face_target:.6f}")
        print(f"p_engine_face                        = {p_engine_face:.3f} Pa")
        print(f"T_engine_face                        = {T_engine_face:.3f} K")
        print(f"rho_engine_face                      = {rho_engine_face:.6f} kg/m^3")
        print(f"u_engine_face                        = {u_engine_face:.3f} m/s")
        print(f"pt_engine_face                       = {pt5:.3f} Pa")

        if SHOW_SUBSONIC_DIFFUSER_DESIGN_PLOT:
            fig, ax = plt.subplots(figsize=(10.5, 4.2))

            # Existing reduced-domain outlet plane at station SD.
            ax.plot([x_SD, x_SD], [y_cowl_outlet, y_cbSD], "k-", lw=2.0, label="station SD / diffuser inlet")

            if x_diff_smooth is not None:
                ax.plot(x_diff_smooth, y_top_diff_smooth, "k-", lw=2.0, label="smooth upper diffuser wall")
                ax.plot(x_diff_smooth, y_bot_diff_smooth, "k-", lw=2.0, label="smooth lower diffuser wall")
                ax.plot(
                    [x_engine_face_eq_conical, x_engine_face_eq_conical],
                    [y_engine_face_bottom, y_engine_face_top],
                    color="tab:blue",
                    lw=1.8,
                    label="engine-face plane / station 2",
                )

                # Midline / axis.
                ax.plot([x_SD, x_engine_face_eq_conical], [y_SD_mid, y_SD_mid], color="0.5", ls=":", lw=1.1)
                ax.scatter([x_SD, x_engine_face_eq_conical], [y_SD_mid, y_SD_mid], s=30, facecolor="white", edgecolor="k", zorder=5)
                ax.annotate("SD midpoint / diffuser axis", xy=(x_SD, y_SD_mid), xytext=(5, 5),
                            textcoords="offset points", fontsize=8)
                ax.annotate("engine face / station 2", xy=(x_engine_face_eq_conical, y_SD_mid), xytext=(5, 5),
                            textcoords="offset points", fontsize=8, color="tab:blue")

            ax.set_xlabel("x [m]")
            ax.set_ylabel("y [m]")
            ax.set_title("Standalone subsonic diffuser sizing reference (smooth contour, not exported to Pointwise)")
            ax.axis("equal")
            ax.grid(True)
            if SHOW_PLOT_LEGEND:
                ax.legend()
            fig.tight_layout()
            plt.show()

        # ============================================================
        # PLOT: complete inlet geometry from start to engine face
        # ============================================================
        if SHOW_COMPLETE_INLET_GEOMETRY_PLOT:
            fig, ax = plt.subplots(figsize=(13.0, 5.2))
            wall_style = dict(color="k", lw=2.0, zorder=3)
            shock_style = dict(color="r", lw=1.3, ls="--", alpha=0.9, zorder=2)

            # External and internal shock lines, matching the reduced supersonic overview.
            ax.plot(x_shock1, y_shock1, **shock_style)
            ax.plot(x_shock2, y_shock2, **shock_style)
            ax.plot([x_cowl_lip, x_cbsh_start], [y_cowl_lip, y_cbsh_start], color="r", lw=1.2, ls="--", alpha=0.8, zorder=2)

            # Upper / bodyside wall from inlet start to SD.
            ax.plot([x0, x_ramp2_start], [y0, y_ramp2_start], **wall_style)
            ax.plot([x_ramp2_start, x_ramp2_end], [y_ramp2_start, y_ramp2_end], **wall_style)
            ax.plot([x_internal_start, x_cbsh_start], [y_internal_start, y_cbsh_start], **wall_style)
            ax.plot([x0_sh, x1_sh], [y0_sh, y1_sh], **wall_style)
            ax.plot(x_shoulder_turn, y_shoulder_turn, **wall_style)
            ax.plot([x_cbsh_end, x_TX], [y_cbsh_end, y_cbTX], **wall_style)
            ax.plot([x_TX, x_SD], [y_cbTX, y_cbSD], **wall_style)

            # Lower / cowl wall from cowl lip to SD.
            ax.plot([x_cowl_lip, x_cowl_cl_end], [y_cowl_lip, y_cowl_cl_end], **wall_style)
            ax.plot(anderson_wall_x, anderson_wall_y, **wall_style)
            if POST_SD_EXTENSION_ACTIVE:
                ax.plot(x_cowl_outlet_extension, y_cowl_outlet_extension, **wall_style)

            # Subsonic diffuser extension to engine face.
            if x_diff_smooth is not None:
                ax.plot(x_diff_smooth, y_top_diff_smooth, **wall_style)
                ax.plot(x_diff_smooth, y_bot_diff_smooth, **wall_style)
                ax.plot([x_engine_face_eq_conical, x_engine_face_eq_conical],
                        [y_engine_face_bottom, y_engine_face_top],
                        color="k", lw=2.0, zorder=3)

            # Vertical terminal normal shock marker in the constant-height TX->SD region.
            if SHOW_COMPLETE_INLET_TERMINAL_SHOCK:
                x_terminal_shock = x_TX + COMPLETE_INLET_TERMINAL_SHOCK_X_FRACTION * (x_SD - x_TX)
                if POST_SD_EXTENSION_ACTIVE:
                    y_cowl_terminal_shock = float(np.interp(x_terminal_shock, x_cowl_outlet_extension, y_cowl_outlet_extension))
                else:
                    y_cowl_terminal_shock = float(np.interp(x_terminal_shock, anderson_wall_x, anderson_wall_y))
                ax.plot([x_terminal_shock, x_terminal_shock],
                        [y_cowl_terminal_shock, y_cbTX],
                        color="r", lw=1.3, ls="--", alpha=0.9, zorder=2)

            # Important geometry markers.
            marker_points = [
                (x0, y0),
                (x_ramp2_start, y_ramp2_start),
                (x_ramp2_end, y_ramp2_end),
                (x_cowl_lip, y_cowl_lip),
                (x_cowl_cl_end, y_cowl_cl_end),
                (x_cbsh_start, y_cbsh_start),
                (x1_sh, y1_sh),
                (x_TX, y_cbTX),
                (x_SD, y_cbSD),
                (x_cowl_outlet, y_cowl_outlet),
            ]
            if x_diff_smooth is not None:
                marker_points.extend([
                    (x_engine_face_eq_conical, y_engine_face_top),
                    (x_engine_face_eq_conical, y_engine_face_bottom),
                ])

            mx = [pt[0] for pt in marker_points]
            my = [pt[1] for pt in marker_points]
            ax.scatter(mx, my, s=34, marker="o", facecolor="white", edgecolor="k", linewidth=1.1, zorder=6)

            ax.set_xlabel("x [m]")
            ax.set_ylabel("y [m]")
            ax.set_title("Complete inlet geometry from ramp 1 start to engine face")
            ax.axis("equal")
            ax.grid(True)
            fig.tight_layout()
            plt.show()

        # ============================================================
        # PRESENTATION-MODE CURATED FIGURE PACKAGE
        # ============================================================
        if PRESENTATION_MODE:
            _REAL_PRINT("\n============================================================")
            _REAL_PRINT("PRESENTATION-MODE FIGURE EXPORT")
            _REAL_PRINT("============================================================")
            _REAL_PRINT(f"output directory                  = {os.path.abspath(PRESENTATION_OUTPUT_DIR)}")

            _wall = dict(color="k", lw=2.25, zorder=3)
            _shock = dict(color="tab:red", lw=1.65, ls="--", alpha=0.95, zorder=2)
            _station = dict(color="0.35", lw=1.0, ls=":", alpha=0.85, zorder=1)
            _marker = dict(s=38, marker="o", facecolor="white", edgecolor="k", linewidth=1.1, zorder=8)

            def _label_station(ax, x, y, label, dx=4, dy=6):
                if PRESENTATION_LABEL_STATIONS:
                    ax.annotate(label, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                                fontsize=9, color="0.15", zorder=10)

            def _draw_supersonic_walls(ax):
                ax.plot([x0, x_ramp2_start], [y0, y_ramp2_start], **_wall)
                ax.plot([x_ramp2_start, x_ramp2_end], [y_ramp2_start, y_ramp2_end], **_wall)
                ax.plot([x_internal_start, x_cbsh_start], [y_internal_start, y_cbsh_start], **_wall)
                ax.plot(x_shoulder, y_shoulder, **_wall)
                ax.plot([x_cbsh_end, x_TX], [y_cbsh_end, y_cbTX], **_wall)
                ax.plot([x_TX, x_SD], [y_cbTX, y_cbSD], **_wall)
                ax.plot([x_cowl_lip, x_cowl_cl_end], [y_cowl_lip, y_cowl_cl_end], **_wall)
                ax.plot(anderson_wall_x, anderson_wall_y, **_wall)
                if POST_SD_EXTENSION_ACTIVE:
                    ax.plot(x_cowl_outlet_extension, y_cowl_outlet_extension, **_wall)

            def _draw_external_and_cowl_shocks(ax):
                ax.plot(x_shock1, y_shock1, **_shock)
                ax.plot(x_shock2, y_shock2, **_shock)
                ax.plot([x_cowl_lip, x_cbsh_start], [y_cowl_lip, y_cbsh_start], **_shock)

            def _terminal_shock_xy():
                xns = x_TX + COMPLETE_INLET_TERMINAL_SHOCK_X_FRACTION * (x_SD - x_TX)
                if POST_SD_EXTENSION_ACTIVE:
                    yns_bottom = float(np.interp(xns, x_cowl_outlet_extension, y_cowl_outlet_extension))
                else:
                    yns_bottom = float(np.interp(xns, anderson_wall_x, anderson_wall_y))
                yns_top = float(np.interp(xns, [x_TX, x_SD], [y_cbTX, y_cbSD]))
                return xns, yns_bottom, yns_top

            # 01 -- Complete inlet overview: walls and shock lines only.
            fig, ax = plt.subplots(figsize=(13.2, 5.0))
            _draw_supersonic_walls(ax)
            _draw_external_and_cowl_shocks(ax)
            if x_diff_smooth is not None:
                ax.plot(x_diff_smooth, y_top_diff_smooth, **_wall)
                ax.plot(x_diff_smooth, y_bot_diff_smooth, **_wall)
                ax.plot([x_engine_face_eq_conical, x_engine_face_eq_conical],
                        [y_engine_face_bottom, y_engine_face_top], **_wall)
            if SHOW_COMPLETE_INLET_TERMINAL_SHOCK:
                xns, yns_bot, yns_top = _terminal_shock_xy()
                ax.plot([xns, xns], [yns_bot, yns_top], **_shock)
            _presentation_style_axes(ax, None)
            ax.plot([], [], color='k', lw=2.25, label='wall')
            ax.plot([], [], color='tab:red', lw=1.65, ls='--', label='shock')
            ax.legend(loc='best', framealpha=0.95, fontsize=9)
            fig.tight_layout()
            _presentation_finish_figure(fig, "01_complete_inlet_overview")

            # 02 -- External two-ramp system and shock-on-lip geometry.
            fig, ax = plt.subplots(figsize=(10.8, 4.6))
            ax.plot([x0, x_ramp2_start], [y0, y_ramp2_start], **_wall)
            ax.plot([x_ramp2_start, x_ramp2_end], [y_ramp2_start, y_ramp2_end], **_wall)
            ax.plot([x_ramp2_end, x_cowl_lip], [y_ramp2_end, y_cowl_lip], color='k', lw=1.4, ls='--', alpha=0.95, zorder=2.6)
            ax.plot(x_shock1, y_shock1, **_shock)
            ax.plot(x_shock2, y_shock2, **_shock)
            _presentation_style_axes(ax, None)
            ax.plot([], [], color='k', lw=2.25, label='wall')
            ax.plot([], [], color='tab:red', lw=1.65, ls='--', label='shock')
            ax.legend(loc='best', framealpha=0.95, fontsize=9)
            fig.tight_layout()
            _presentation_finish_figure(fig, "02_external_compression_shock_on_lip")

            # 03 -- Clean internal-compression geometry without annotations.
            fig, ax = plt.subplots(figsize=(11.2, 4.6))
            ax.plot([x_internal_start, x_cbsh_start], [y_internal_start, y_cbsh_start], **_wall)
            ax.plot(x_shoulder, y_shoulder, **_wall)
            ax.plot([x_cbsh_end, x_TX], [y_cbsh_end, y_cbTX], **_wall)
            ax.plot([x_TX, x_SD], [y_cbTX, y_cbSD], **_wall)
            ax.plot([x_cowl_lip, x_cowl_cl_end], [y_cowl_lip, y_cowl_cl_end], **_wall)
            ax.plot(anderson_wall_x, anderson_wall_y, **_wall)
            if POST_SD_EXTENSION_ACTIVE:
                ax.plot(x_cowl_outlet_extension, y_cowl_outlet_extension, **_wall)
            ax.plot([x_cowl_lip, x_cbsh_start], [y_cowl_lip, y_cbsh_start], **_shock)
            _presentation_style_axes(ax, None)
            ax.plot([], [], color='k', lw=2.25, label='wall')
            ax.plot([], [], color='tab:red', lw=1.65, ls='--', label='shock')
            ax.legend(loc='best', framealpha=0.95, fontsize=9)
            fig.tight_layout()
            _presentation_finish_figure(fig, "03_internal_compression_geometry")

            # 05 -- Subsonic diffuser presentation view starting at station SD.
            fig, ax = plt.subplots(figsize=(10.8, 4.5))
            if x_diff_smooth is not None:
                ax.plot(x_diff_smooth, y_top_diff_smooth, **_wall)
                ax.plot(x_diff_smooth, y_bot_diff_smooth, **_wall)
                ax.plot([x_engine_face_eq_conical, x_engine_face_eq_conical],
                        [y_engine_face_bottom, y_engine_face_top], **_wall)

                # Illustrative terminal normal shock shortly after diffuser entry.
                xns_diff = x_SD + 0.08 * (x_engine_face_eq_conical - x_SD)
                yns_top_diff = float(np.interp(xns_diff, x_diff_smooth, y_top_diff_smooth))
                yns_bot_diff = float(np.interp(xns_diff, x_diff_smooth, y_bot_diff_smooth))
                ax.plot([xns_diff, xns_diff], [yns_bot_diff, yns_top_diff], **_shock)
            ax.set_xlim(left=x_SD)
            _presentation_style_axes(ax, None)
            ax.plot([], [], color='k', lw=2.25, label='wall')
            ax.plot([], [], color='tab:red', lw=1.65, ls='--', label='shock')
            ax.legend(loc='best', framealpha=0.95, fontsize=9)
            fig.tight_layout()
            _presentation_finish_figure(fig, "05_terminal_shock_and_subsonic_diffuser")

            # 06 -- Reduced-domain block structure: original supersonic CFD domain through SD.
            if PRESENTATION_INCLUDE_CFD_SETUP_FIGURE:
                _reduced_domain_block_names = {
                    "BND_upstream_top_to_ramp1_start",
                    "BND_upstream_left_vertical",
                    "BND_upstream_bottom_to_ramp1_lower",
                    "BND_left_ramp1_start_to_cowl_height",
                    "BND_vertical_ramp1_end_to_cowl_height",
                    "BND_bottom_first_block",
                    "BND_cowl_lip_to_ramp2_end",
                    "BND_bottom_ramp1_end_to_cowl_lip",
                    "BND_vertical_shoulder_straight_end_to_cowl",
                    "BND_vertical_SD_body_to_cowl_extension",
                }

                def _draw_reduced_domain_blocks(ax):
                    """Draw the block connectors used in the CFD domain truncated at SD."""
                    for _name, (_xb, _yb) in blocking_connectors.items():
                        if _name in _reduced_domain_block_names:
                            ax.plot(_xb, _yb, color="tab:blue", lw=1.4, ls="--", alpha=0.9, zorder=2)

                def _clip_polyline_at_sd(_x, _y):
                    """Return only the portion of an exported wall connector at x <= x_SD."""
                    _x = np.asarray(_x, dtype=float)
                    _y = np.asarray(_y, dtype=float)
                    if len(_x) < 2 or len(_y) < 2:
                        return None

                    _xc = []
                    _yc = []
                    _tol = 1.0e-10
                    for _i in range(len(_x) - 1):
                        _x0, _y0 = float(_x[_i]), float(_y[_i])
                        _x1, _y1 = float(_x[_i + 1]), float(_y[_i + 1])
                        _inside0 = _x0 <= x_SD + _tol
                        _inside1 = _x1 <= x_SD + _tol

                        if _inside0:
                            if not _xc or abs(_xc[-1] - _x0) > _tol or abs(_yc[-1] - _y0) > _tol:
                                _xc.append(_x0)
                                _yc.append(_y0)

                        if _inside0 != _inside1 and abs(_x1 - _x0) > _tol:
                            _f = float(np.clip((x_SD - _x0) / (_x1 - _x0), 0.0, 1.0))
                            _xc.append(float(x_SD))
                            _yc.append(float(_y0 + _f * (_y1 - _y0)))

                        if _inside1:
                            if not _xc or abs(_xc[-1] - _x1) > _tol or abs(_yc[-1] - _y1) > _tol:
                                _xc.append(_x1)
                                _yc.append(_y1)

                    if len(_xc) < 2:
                        return None
                    return np.asarray(_xc, dtype=float), np.asarray(_yc, dtype=float)

                fig, ax = plt.subplots(figsize=(13.2, 5.0))
                _draw_supersonic_walls(ax)
                _draw_reduced_domain_blocks(ax)
                _presentation_style_axes(ax, "Pointwise export geometry: reduced supersonic domain through SD")
                ax.plot([], [], color="k", lw=2.0, label="wall")
                ax.plot([], [], color="tab:blue", lw=1.4, ls="--", label="block connector")
                ax.legend(loc="best", framealpha=0.95, fontsize=9)
                fig.tight_layout()
                _presentation_finish_figure(fig, "06_CFD_blocks_reduced_domain_to_SD")

                # 07 -- Reduced-domain blocking with the bleed sections indicated.
                # Any throat-bleed connector that extends into the full diffuser domain
                # is clipped at SD so this remains a true truncated-domain figure.
                fig, ax = plt.subplots(figsize=(13.2, 5.0))
                _draw_supersonic_walls(ax)
                _draw_reduced_domain_blocks(ax)
                for _name, (_xw, _yw) in pointwise_wall_connectors.items():
                    if not str(_name).startswith("BLEED_"):
                        continue
                    _clipped = _clip_polyline_at_sd(_xw, _yw)
                    if _clipped is not None:
                        ax.plot(_clipped[0], _clipped[1], color="tab:red", lw=3.2, zorder=5)
                _presentation_style_axes(ax, "Pointwise export geometry: reduced domain with bleed-marker regions")
                ax.plot([], [], color="k", lw=2.0, label="wall")
                ax.plot([], [], color="tab:red", lw=3.2, label="bleed marker")
                ax.plot([], [], color="tab:blue", lw=1.4, ls="--", label="block connector")
                ax.legend(loc="best", framealpha=0.95, fontsize=9)
                fig.tight_layout()
                _presentation_finish_figure(fig, "07_CFD_blocks_reduced_domain_with_bleed_markers")

                # 08 -- Full-domain blocking before assigning the bleed wall sections.
                fig, ax = plt.subplots(figsize=(13.2, 5.0))
                for _name, (_xw, _yw) in pointwise_wall_connectors.items():
                    ax.plot(_xw, _yw, color="k", lw=2.0, zorder=3)
                for _name, (_xb, _yb) in blocking_connectors.items():
                    ax.plot(_xb, _yb, color="tab:blue", lw=1.4, ls="--", alpha=0.9, zorder=2)
                _presentation_style_axes(ax, "Pointwise export geometry: blocks before bleed-marker assignment")
                ax.plot([], [], color="k", lw=2.0, label="wall")
                ax.plot([], [], color="tab:blue", lw=1.4, ls="--", label="block connector")
                ax.legend(loc="best", framealpha=0.95, fontsize=9)
                fig.tight_layout()
                _presentation_finish_figure(fig, "08_CFD_blocks_without_bleed_markers")

                # 09 -- Full-domain blocking with the final bleed-marker assignments.
                fig, ax = plt.subplots(figsize=(13.2, 5.0))
                for _name, (_xw, _yw) in pointwise_wall_connectors.items():
                    if str(_name).startswith("BLEED_"):
                        continue
                    ax.plot(_xw, _yw, color="k", lw=2.0, zorder=3)
                for _name, (_xw, _yw) in pointwise_wall_connectors.items():
                    if str(_name).startswith("BLEED_"):
                        ax.plot(_xw, _yw, color="tab:red", lw=3.2, zorder=5)
                for _name, (_xb, _yb) in blocking_connectors.items():
                    ax.plot(_xb, _yb, color="tab:blue", lw=1.4, ls="--", alpha=0.9, zorder=2)
                _presentation_style_axes(ax, "Pointwise export geometry: blocks and bleed-marker regions")
                ax.plot([], [], color="k", lw=2.0, label="wall")
                ax.plot([], [], color="tab:red", lw=3.2, label="bleed marker")
                ax.plot([], [], color="tab:blue", lw=1.4, ls="--", label="block connector")
                ax.legend(loc="best", framealpha=0.95, fontsize=9)
                fig.tight_layout()
                _presentation_finish_figure(fig, "09_CFD_blocks_and_bleed_markers")



    # Return all local variables so the split-search driver can inspect the
    # generated geometry without relying on fragile globals.
    return dict(locals())


def _format_exception_location(exc):
    """Return the most useful traceback location for a candidate failure."""
    tb = traceback.extract_tb(exc.__traceback__)
    if not tb:
        return "unknown location"
    # Prefer a frame from this file, but fall back to the last traceback frame.
    here = os.path.basename(__file__)
    chosen = None
    for frame in tb:
        if os.path.basename(frame.filename) == here:
            chosen = frame
    if chosen is None:
        chosen = tb[-1]
    return f"{os.path.basename(chosen.filename)}:{chosen.lineno} in {chosen.name}"


def _classify_split_search_exception(exc):
    """Map common candidate failures to compact diagnostic categories."""
    msg = str(exc).lower()
    if "external compression" in msg or "best external" in msg or "no valid external" in msg:
        return "external-compression"
    if "cowl shock" in msg or "shock and bodyside" in msg or "shock intersection" in msg:
        return "cowl-shock/shoulder"
    if "initial characteristic ab" in msg or "l_cwcl" in msg or "streamfunction" in msg:
        return "initial-AB/L_cwcl"
    if "sd" in msg and ("uniform" in msg or "found" in msg):
        return "SD-uniformity"
    if "throat" in msg or "area" in msg or "a_throat" in msg:
        return "area/throat"
    if "nonphysical" in msg or "invalid" in msg:
        return "invalid-geometry/state"
    return type(exc).__name__


def _short_exception_message(exc, n=None):
    if n is None:
        n = int(globals().get("SPLIT_SEARCH_FAILURE_MESSAGE_CHARS", 130))
    msg = str(exc).strip().replace("\n", " | ")
    if not msg:
        msg = repr(exc)
    if len(msg) > n:
        msg = msg[:max(0, n-3)] + "..."
    return msg


def _evaluate_split_candidate(M2_candidate, phase="candidate"):
    """Evaluate one M2_target candidate and always return a diagnostic record."""
    record = {
        "phase": phase,
        "M2_target": float(M2_candidate),
        "ok": False,
        "split": np.nan,
        "residual": np.nan,
        "A_throat": np.nan,
        "A2": np.nan,
        "p10_ratio": np.nan,
        "status": "not-run",
        "error_type": "",
        "error_category": "",
        "error_message": "",
        "error_location": "",
        "result": None,
    }
    try:
        result = run_full_inlet_design(float(M2_candidate), make_outputs=False, terminal_verbose=False)
        A_TX_body = float(result.get("A_TX_moc", np.nan))
        A_SD = float(result.get("A_SD_moc", np.nan))
        A_outlet = float(result.get("A_outlet_moc", np.nan))
        A_throat = float(result.get("A_throat_moc", np.nan))
        if not np.isfinite(A_throat):
            A_throat = float(np.nanmin([A_TX_body, A_SD, A_outlet]))
        A2_val = float(result.get("A2", np.nan))
        if not np.isfinite(A_throat) or A_throat <= 0.0:
            raise RuntimeError(f"Invalid generated throat area A_throat={A_throat!r} from A_TX={A_TX_body!r}, A_SD={A_SD!r}, A_outlet={A_outlet!r}.")
        if not np.isfinite(A2_val) or A2_val <= 0.0:
            raise RuntimeError(f"Invalid external-end area A2={A2_val!r}.")
        denom = A0 - A_throat
        if abs(denom) <= 1.0e-12:
            raise RuntimeError(f"Degenerate split denominator A0-A_throat={denom!r}.")
        split = (A0 - A2_val) / denom
        residual = split - EXTERNAL_COMPRESSION_FRACTION_TARGET

        best = result.get("best", {})
        record.update({
            "ok": True,
            "split": float(split),
            "residual": float(residual),
            "A_throat": float(A_throat),
            "A2": float(A2_val),
            "p10_ratio": float(best.get("p10_ratio", np.nan)) if isinstance(best, dict) else np.nan,
            "status": "OK",
            "result": result,
        })
    except Exception as exc:
        record.update({
            "ok": False,
            "status": type(exc).__name__,
            "error_type": type(exc).__name__,
            "error_category": _classify_split_search_exception(exc),
            "error_message": _short_exception_message(exc),
            "error_location": _format_exception_location(exc),
        })
    finally:
        # Candidate evaluations can create figures before failing; close them so
        # a fine scan does not accumulate hundreds of hidden matplotlib figures.
        plt.close("all")
        plt.show = _ORIGINAL_PLT_SHOW
    return record


def _print_split_candidate_record(rec):
    phase = str(rec.get("phase", "candidate"))
    M2v = float(rec.get("M2_target", np.nan))
    if rec.get("ok", False):
        _REAL_PRINT(
            f"  {phase:<9s} {M2v:10.5f} "
            f"{rec['split']:12.6f} {rec['residual']:+11.4e} "
            f"{rec['A_throat']:14.6f}   OK"
        )
    else:
        msg = ""
        if globals().get("SPLIT_SEARCH_PRINT_FAILURE_MESSAGES", True):
            msg = f" | {rec.get('error_category','')}: {rec.get('error_message','')}"
        if globals().get("SPLIT_SEARCH_PRINT_TRACE_LOCATION", True):
            msg += f" @ {rec.get('error_location','')}"
        _REAL_PRINT(
            f"  {phase:<9s} {M2v:10.5f} "
            f"{'failed':>12s} {'-':>11s} {'-':>14s}   {rec.get('status','ERR')}{msg}"
        )


def _print_failure_summary(records):
    failed = [r for r in records if not r.get("ok", False)]
    if not failed:
        return
    groups = {}
    for r in failed:
        key = r.get("error_category") or r.get("status") or "unknown"
        groups.setdefault(key, []).append(r)
    _REAL_PRINT("\n--- Split-search failure summary ---")
    for key, vals in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        mvals = [v["M2_target"] for v in vals]
        example = vals[0]
        _REAL_PRINT(
            f"{key:<26s}: {len(vals):4d} candidates, "
            f"M2 range {min(mvals):.5f}..{max(mvals):.5f}"
        )
        _REAL_PRINT(f"    example: {example.get('error_message','')}")
        _REAL_PRINT(f"    location: {example.get('error_location','')}")



def _safe_float_from_result(result, key, default=np.nan):
    try:
        val = result.get(key, default)
        if isinstance(val, (list, tuple, np.ndarray)):
            return default
        return float(val)
    except Exception:
        return default


def _print_compact_design_summary(result, *, selected_record=None):
    """Print a compact final summary without the long debug diagnostics."""
    if not isinstance(result, dict):
        _REAL_PRINT("\n[compact summary unavailable: final design did not return a result dictionary]")
        return

    def g(key, default=np.nan):
        return _safe_float_from_result(result, key, default)

    def gd(key, default=None):
        val = result.get(key, default)
        return val

    best = result.get("best", {}) if isinstance(result.get("best", {}), dict) else {}
    subd = result.get("subsonic_diffuser", {}) if isinstance(result.get("subsonic_diffuser", {}), dict) else {}

    A2_val = g("A2")
    A_throat = g("A_throat_moc")
    A_TX_body = g("A_TX_moc")
    A_SD = g("A_SD_moc")
    A_outlet = g("A_outlet_moc")
    split_actual = g("external_compression_fraction_actual")
    if not np.isfinite(split_actual) and np.isfinite(A2_val) and np.isfinite(A_throat):
        split_actual = (A0 - A2_val) / max(A0 - A_throat, 1.0e-300)
    split_target = float(EXTERNAL_COMPRESSION_FRACTION_TARGET)
    split_residual = split_actual - split_target if np.isfinite(split_actual) else np.nan

    M2_target_selected = float(selected_record.get("M2_target", gd("M2_target", np.nan))) if selected_record else g("M2_target")
    M2_actual = float(best.get("M2", np.nan)) if best else g("M2")

    _REAL_PRINT("\n" + "="*72)
    _REAL_PRINT("COMPACT INLET DESIGN SUMMARY")
    _REAL_PRINT("="*72)
    _REAL_PRINT(f"script version                     = {SCRIPT_VERSION}")
    _REAL_PRINT(f"output mode                        = {OUTPUT_MODE}")

    _REAL_PRINT("\n--- Design parameters / constraints ---")
    _REAL_PRINT(f"freestream Mach M0                 = {M0:.4f}")
    _REAL_PRINT(f"selected M2 target                 = {M2_target_selected:.4f}")
    if np.isfinite(M2_actual):
        _REAL_PRINT(f"actual M2 after external shocks     = {M2_actual:.4f}")
    _REAL_PRINT(f"external design mode               = {EXTERNAL_COMPRESSION_DESIGN_MODE}")
    _REAL_PRINT(f"target dynamic pressure q          = {q_target:.3f} Pa")
    _REAL_PRINT(f"capture area A0                    = {A0:.4f} m^2")
    _REAL_PRINT(f"capture height h0                  = {h0:.4f} m")
    _REAL_PRINT(f"constant width w                   = {w:.4f} m")
    _REAL_PRINT(f"target external split              = {split_target:.6f}")
    _REAL_PRINT(f"actual external split              = {split_actual:.6f}")
    _REAL_PRINT(f"split residual                     = {split_residual:+.6e}")
    _REAL_PRINT(f"target internal split              = {1.0 - split_target:.6f}")
    if np.isfinite(split_actual):
        _REAL_PRINT(f"actual internal split              = {1.0 - split_actual:.6f}")
    _REAL_PRINT(f"cowl shock p3/p2 target            = {g('cowl_shock_pressure_ratio_target'):.4f}")
    _REAL_PRINT(f"body TX Mach target                = {g('M_cbTX_target'):.4f}")
    _REAL_PRINT(f"body TX angle target               = {np.degrees(g('theta_cbTX')):.4f} deg")
    _REAL_PRINT(f"body compression profile           = {gd('BODY_COMPRESSION_PROFILE', 'n/a')}")

    _REAL_PRINT("\n--- Stations / flow properties ---")
    station_rows = [
        ("0 inflow", M0, p0, T0, rho0, u0, pt0),
        ("1 after external shock 1", best.get("M1", np.nan), best.get("p1", np.nan), best.get("T1", np.nan), best.get("rho1", np.nan), best.get("u1", np.nan), best.get("pt1", np.nan)),
        ("2 after external shock 2", best.get("M2", np.nan), best.get("p2", np.nan), best.get("T2", np.nan), best.get("rho2", np.nan), best.get("u2", np.nan), best.get("pt2", np.nan)),
        ("3 after cowl shock", g("M3"), g("p3"), g("T3"), g("rho3"), g("u3"), g("pt3")),
    ]
    if subd:
        station_rows.extend([
            ("4 pre terminal shock", subd.get("M4", np.nan), subd.get("p4", np.nan), subd.get("T4", np.nan), subd.get("rho4", np.nan), subd.get("u4", np.nan), subd.get("pt4", np.nan)),
            ("5 post terminal shock", subd.get("M5", np.nan), subd.get("p5", np.nan), subd.get("T5", np.nan), subd.get("rho5", np.nan), subd.get("u5", np.nan), subd.get("pt5", np.nan)),
            ("engine face", subd.get("M_engine_face", np.nan), subd.get("p_engine_face", np.nan), subd.get("T_engine_face", np.nan), subd.get("rho_engine_face", np.nan), subd.get("u_engine_face", np.nan), subd.get("pt_engine_face", np.nan)),
        ])
    for name, Mv, pv, Tv, rhov, uv, ptv in station_rows:
        try:
            _REAL_PRINT(f"{name:<30s}: M={float(Mv):.4f}, p={float(pv):.1f} Pa, T={float(Tv):.2f} K, rho={float(rhov):.5g} kg/m^3, u={float(uv):.2f} m/s, pt={float(ptv):.1f} Pa")
        except Exception:
            pass

    _REAL_PRINT("\n--- Overall ratios ---")
    pt2_pt0 = float(best.get("pt2_pt0", np.nan)) if best else np.nan
    pt3_pt2 = g("pt3") / float(best.get("pt2", np.nan)) if best and np.isfinite(g("pt3")) else np.nan
    _REAL_PRINT(f"external pt2/pt0                   = {pt2_pt0:.6f}")
    if np.isfinite(pt3_pt2):
        _REAL_PRINT(f"cowl-shock/MOC pt3/pt2             = {pt3_pt2:.6f}")
    if subd:
        pt4 = float(subd.get("pt4", np.nan)); pt5 = float(subd.get("pt5", np.nan)); pte = float(subd.get("pt_engine_face", np.nan))
        if np.isfinite(pt4):
            _REAL_PRINT(f"pre-shock total recovery pt4/pt0   = {pt4/pt0:.6f}")
        if np.isfinite(pt4) and np.isfinite(pt5):
            _REAL_PRINT(f"terminal shock pt5/pt4             = {pt5/pt4:.6f}")
        if np.isfinite(pte):
            _REAL_PRINT(f"overall total pressure recovery    = {pte/pt0:.6f}")
    if np.isfinite(A_SD):
        _REAL_PRINT(f"A_SD / A0                          = {A_SD/A0:.6f}")
    if subd and np.isfinite(A_SD):
        Aef = float(subd.get("A_engine_face", np.nan))
        if np.isfinite(Aef):
            _REAL_PRINT(f"A_engine_face / A_SD               = {Aef/A_SD:.6f}")
            _REAL_PRINT(f"A_engine_face / A0                 = {Aef/A0:.6f}")

    _REAL_PRINT("\n--- External compression geometry ---")
    _REAL_PRINT(f"p10 ratio                          = {best.get('p10_ratio', np.nan):.6f}")
    _REAL_PRINT(f"p21 ratio                          = {best.get('p21_ratio', np.nan):.6f}")
    _REAL_PRINT(f"beta1                              = {np.degrees(best.get('beta1', np.nan)):.4f} deg")
    _REAL_PRINT(f"theta1                             = {np.degrees(best.get('theta1', np.nan)):.4f} deg")
    _REAL_PRINT(f"beta2                              = {np.degrees(best.get('beta2', np.nan)):.4f} deg")
    _REAL_PRINT(f"theta2 total                       = {np.degrees(best.get('theta2', np.nan)):.4f} deg")
    _REAL_PRINT(f"L1 ramp                            = {best.get('L1r', np.nan):.4f} m")
    _REAL_PRINT(f"L2 ramp                            = {best.get('L2r', np.nan):.4f} m")
    _REAL_PRINT(f"cowl lip x                         = {g('x_cowl_lip'):.4f} m")
    _REAL_PRINT(f"cowl lip y                         = {g('y_cowl_lip'):.4f} m")

    _REAL_PRINT("\n--- Internal / MOC geometry ---")
    _REAL_PRINT(f"theta cowl straight global         = {np.degrees(g('theta_cwcl_global')):.4f} deg")
    _REAL_PRINT(f"L_cwcl selected                    = {g('L_cwcl'):.4f} m")
    _REAL_PRINT(f"shoulder dx                        = {g('dx_cbsh'):.4f} m")
    _REAL_PRINT(f"shoulder start x                   = {g('x_cbsh_start'):.4f} m")
    _REAL_PRINT(f"shoulder start y                   = {g('y_cbsh_start'):.4f} m")
    _REAL_PRINT(f"shoulder end x                     = {g('x_cbsh_end'):.4f} m")
    _REAL_PRINT(f"shoulder end y                     = {g('y_cbsh_end'):.4f} m")
    _REAL_PRINT(f"L_shTX                             = {g('L_shTX'):.4f} m")
    _REAL_PRINT(f"TX body x                          = {g('x_TX'):.4f} m")
    _REAL_PRINT(f"TX body y                          = {g('y_cbTX'):.4f} m")
    _REAL_PRINT(f"SD body x                          = {g('x_SD'):.4f} m")
    _REAL_PRINT(f"SD body y                          = {g('y_cbSD'):.4f} m")
    _REAL_PRINT(f"SD cowl/outlet x                   = {g('x_cowl_outlet'):.4f} m")
    _REAL_PRINT(f"SD cowl/outlet y                   = {g('y_cowl_outlet'):.4f} m")

    _REAL_PRINT("\n--- Areas / lengths ---")
    _REAL_PRINT(f"A0                                 = {A0:.4f} m^2")
    _REAL_PRINT(f"A2                                 = {A2_val:.4f} m^2")
    _REAL_PRINT(f"A_TX_body MOC inferred             = {A_TX_body:.4f} m^2")
    _REAL_PRINT(f"A_SD MOC inferred                  = {A_SD:.4f} m^2")
    _REAL_PRINT(f"A_outlet MOC inferred              = {A_outlet:.4f} m^2")
    _REAL_PRINT(f"A_throat min generated             = {A_throat:.4f} m^2")
    if subd:
        for label, key, unit in [
            ("A_engine_face", "A_engine_face", "m^2"),
            ("h_engine_face const-width", "h_engine_face_const_width", "m"),
            ("SD -> engine face eq cone", "L_SD_to_engine_face_eq_conical", "m"),
            ("SD -> engine face 2D ref", "L_SD_to_engine_face_2d", "m"),
        ]:
            val = float(subd.get(key, np.nan))
            if np.isfinite(val):
                _REAL_PRINT(f"{label:<35s}= {val:.4f} {unit}")
    total_len = np.nan
    if subd:
        total_len = float(subd.get("x_engine_face_eq_conical", np.nan))
    if np.isfinite(total_len):
        _REAL_PRINT(f"total inlet length to engine face  = {total_len:.4f} m")
    else:
        _REAL_PRINT(f"total reduced-domain length to SD   = {g('x_SD'):.4f} m")

    yplus_rows = result.get("wall_yplus_estimates", [])
    if isinstance(yplus_rows, list) and yplus_rows:
        _REAL_PRINT("\n--- Wall y+ / first-cell-height estimates ---")
        _REAL_PRINT(f"target y+                           = {float(result.get('YPLUS_TARGET', YPLUS_TARGET)):.3f}")
        _REAL_PRINT("section                         model          L_wall [m]     L_ref [m]      M_ref          Re           Cf       dy [m]")
        for row in yplus_rows:
            if not isinstance(row, dict):
                continue
            try:
                _REAL_PRINT(
                    f"{row.get('name',''):<31s} {row.get('model',''):<12s} "
                    f"{float(row.get('wall_length', np.nan)):11.4f} "
                    f"{float(row.get('L_ref', np.nan)):13.5g} "
                    f"{float(row.get('M_ref', np.nan)):10.4f} "
                    f"{float(row.get('Re', np.nan)):12.4e} "
                    f"{float(row.get('Cf', np.nan)):10.4e} "
                    f"{float(row.get('dy_yplus', np.nan)):11.4e}"
                )
            except Exception:
                pass
        rec_dy = _safe_float_from_result(result, "wall_yplus_recommended_dy")
        if np.isfinite(rec_dy):
            _REAL_PRINT(f"recommended first-cell height      = {rec_dy:.4e} m  (minimum listed dy)")

    _REAL_PRINT("\n--- Generated outputs ---")
    if globals().get("EXPORT_POINTWISE_GLYPH_CONNECTORS", False):
        _REAL_PRINT(f"Pointwise Glyph file               = {POINTWISE_GLYPH_FILENAME}")
    if globals().get("PRESENTATION_MODE", False):
        _REAL_PRINT(f"presentation figure directory      = {os.path.abspath(PRESENTATION_OUTPUT_DIR)}")
    else:
        _REAL_PRINT("presentation figure mode           = INLET_PRESENTATION_MODE=1 python sophisticated_inlet_geometry.py")
    _REAL_PRINT("verbose diagnostics                = INLET_OUTPUT_MODE=verbose python sophisticated_inlet_geometry.py")

def select_design_by_compression_split():
    """Search M2_target until the generated geometry is closest to target split."""
    if EXTERNAL_COMPRESSION_DESIGN_MODE.lower() != "target_split":
        final_result = run_full_inlet_design(M2_target, make_outputs=True, terminal_verbose=VERBOSE_OUTPUT)
        if COMPACT_OUTPUT:
            _print_compact_design_summary(final_result, selected_record={"M2_target": M2_target})
        return final_result

    high = float(M2_TARGET_SEARCH_HIGH)
    low = float(M2_TARGET_SEARCH_LOW)
    if high <= low:
        raise ValueError("M2_TARGET_SEARCH_HIGH must be greater than M2_TARGET_SEARCH_LOW.")

    _REAL_PRINT("\n============================================================")
    _REAL_PRINT("COMPRESSION-SPLIT TARGET SEARCH")
    _REAL_PRINT("============================================================")
    _REAL_PRINT(f"target external split = {EXTERNAL_COMPRESSION_FRACTION_TARGET:.6f}")
    _REAL_PRINT(f"M2 target search range = {high:.4f} -> {low:.4f}")
    _REAL_PRINT("\n  phase       M2_target   actual split   residual      A_throat [m^2]   status")

    records = []
    valid = []
    bracket = None
    previous_valid = None

    nscan = max(2, int(M2_TARGET_COARSE_SAMPLES))
    for M2_try in np.linspace(high, low, nscan):
        rec = _evaluate_split_candidate(float(M2_try), phase="coarse")
        records.append(rec)
        _print_split_candidate_record(rec)

        if not (rec.get("ok", False) and np.isfinite(rec.get("residual", np.nan))):
            continue

        valid.append(rec)

        if abs(rec["residual"]) <= EXTERNAL_COMPRESSION_FRACTION_TOL:
            bracket = (rec, rec)
            if globals().get("M2_TARGET_STOP_COARSE_ON_BRACKET", True):
                _REAL_PRINT("  coarse scan stopped: target tolerance reached.")
                break

        if previous_valid is not None:
            if previous_valid["residual"] * rec["residual"] <= 0.0:
                bracket = (previous_valid, rec)
                if globals().get("M2_TARGET_STOP_COARSE_ON_BRACKET", True):
                    _REAL_PRINT("  coarse scan stopped: target split bracketed; switching to bisection.")
                    break

        previous_valid = rec

    if globals().get("SPLIT_SEARCH_PRINT_FAILURE_SUMMARY", True):
        _print_failure_summary(records)

    if not valid:
        raise RuntimeError("Compression-split search found no valid design candidates. See failure summary above.")

    # If early stopping is disabled, or if failures prevented direct bracket
    # detection during the scan, try to find a sign-changing bracket in all
    # valid points ordered by decreasing M2_target.
    if bracket is None:
        valid_sorted = sorted(valid, key=lambda r: r["M2_target"], reverse=True)
        for a, b in zip(valid_sorted[:-1], valid_sorted[1:]):
            if a["residual"] == 0.0:
                bracket = (a, a)
                break
            if a["residual"] * b["residual"] <= 0.0:
                bracket = (a, b)
                break

    all_records = list(records)
    if bracket is not None and bracket[0] is not bracket[1]:
        a, b = bracket
        Ma, Mb = a["M2_target"], b["M2_target"]
        ra, rb = a["residual"], b["residual"]
        for _it in range(int(M2_TARGET_BISECTION_ITERS)):
            mid_M = 0.5 * (Ma + Mb)
            mid = _evaluate_split_candidate(mid_M, phase="bisect")
            all_records.append(mid)
            _print_split_candidate_record(mid)
            if not mid.get("ok", False):
                # Keep the existing bracket but report the failure; bisection can
                # continue only through valid points, so shrink conservatively by
                # trying the side with the smaller absolute residual next time.
                continue
            rm = mid["residual"]
            if abs(rm) <= EXTERNAL_COMPRESSION_FRACTION_TOL:
                valid.append(mid)
                break
            if ra * rm <= 0.0:
                Mb, rb = mid_M, rm
            else:
                Ma, ra = mid_M, rm
            valid.append(mid)

    if globals().get("SPLIT_SEARCH_PRINT_FAILURE_SUMMARY", True):
        new_failures = [r for r in all_records if not r.get("ok", False)]
        if len(new_failures) > len([r for r in records if not r.get("ok", False)]):
            _print_failure_summary(all_records)

    best_rec = min(valid, key=lambda r: abs(r["residual"]))
    _REAL_PRINT("\nSelected compression-split design point:")
    _REAL_PRINT(f"  M2_target selected = {best_rec['M2_target']:.6f}")
    _REAL_PRINT(f"  actual external split = {best_rec['split']:.6f}")
    _REAL_PRINT(f"  target external split = {EXTERNAL_COMPRESSION_FRACTION_TARGET:.6f}")
    _REAL_PRINT(f"  residual = {best_rec['residual']:+.6e}")
    if abs(best_rec["residual"]) > EXTERNAL_COMPRESSION_FRACTION_TOL:
        _REAL_PRINT("  note: target tolerance was not fully met; using closest valid candidate.")

    # Final run: keep plots/export enabled, but print long legacy diagnostics only
    # in verbose mode. Compact mode prints a curated summary below.
    final_result = run_full_inlet_design(
        best_rec["M2_target"],
        make_outputs=True,
        terminal_verbose=VERBOSE_OUTPUT,
    )
    if COMPACT_OUTPUT:
        _print_compact_design_summary(final_result, selected_record=best_rec)
    return final_result



# ============================================================
# AUTOMATIC GEOMETRY JSON EXPORT
# ============================================================
# The design routine returns dict(locals()), so export from the actual
# numerical contours rather than reconstructing coordinates from plots.
#
# Disable with INLET_EXPORT_GEOMETRY=0. Output filename can be overridden with:
#   INLET_GEOMETRY_JSON=scramjet_geometry.json
#
def _export_geometry_json_from_design_result(design):
    """Export physical contours and geometry metadata as JSON."""
    import json
    from pathlib import Path

    enabled = os.environ.get("INLET_EXPORT_GEOMETRY", "1").strip().lower()
    if enabled in {"0", "false", "no", "off"}:
        _REAL_PRINT("Geometry JSON export disabled by INLET_EXPORT_GEOMETRY.")
        return

    def arr(key):
        value = design.get(key)
        if value is None:
            return None
        a = np.asarray(value, dtype=float)
        if a.ndim != 1 or len(a) < 2 or not np.isfinite(a).all():
            return None
        return a

    def xy_from_keys(xkey, ykey):
        x, y = arr(xkey), arr(ykey)
        if x is None or y is None or len(x) != len(y):
            return None
        return np.column_stack((x, y))

    def line_points(*points):
        p = np.asarray(points, dtype=float)
        return p if p.ndim == 2 and p.shape[1] == 2 else None

    # Keep only the body-side contour (external ramps + internal body wall)
    # and the cowl. Nozzle and diffuser contours are intentionally excluded.
    walls = {}

    p0 = (design.get("x0", 0.0), design.get("y0", 0.0))
    p1 = (design.get("x_ramp2_start"), design.get("y_ramp2_start"))
    p2 = (design.get("x_ramp2_end"), design.get("y_ramp2_end"))
    if not all(v is not None and np.isfinite(float(v)) for p in (p0, p1, p2) for v in p):
        raise RuntimeError("Could not extract the two external ramp corner points.")

    ramp1 = line_points(p0, p1)
    ramp2 = line_points(p1, p2)
    body = xy_from_keys("x_body_internal_wall", "y_body_internal_wall")
    if body is None:
        body = xy_from_keys("x_body_moc", "y_body_moc")
    if body is None:
        body = xy_from_keys("x_body_full_contour", "y_body_full_contour")
    if body is None:
        raise RuntimeError("Could not extract body internal wall contour.")

    # Concatenate the external ramps and internal body into one ordered contour.
    body_contour = np.vstack((ramp1, ramp2[1:], body[1:]))
    walls["body_contour"] = body_contour

    cowl = xy_from_keys("x_cowl_wall", "y_cowl_wall")
    if cowl is None:
        cowl = xy_from_keys("x_cowl_wall_moc_only", "y_cowl_wall_moc_only")
    if cowl is None:
        raise RuntimeError("Could not extract cowl wall contour.")
    walls["cowl_contour"] = cowl

    walls = {
        name: np.asarray(points, dtype=float)
        for name, points in walls.items()
        if points is not None and np.asarray(points).ndim == 2
        and np.asarray(points).shape[1] == 2 and len(points) >= 2
        and np.isfinite(np.asarray(points, dtype=float)).all()
    }

    # Use the module-level trajectory state for freestream quantities. Do not
    # read p0/h/T0 from the design-result locals: run_full_inlet_design() has
    # its own local variables with those names (p0 is reused for a geometry
    # point tuple, which caused the original TypeError).
    _fs = globals().get("state")
    if not isinstance(_fs, dict):
        _fs = trajectory_state(float(M0), q_target=float(q_target))
    fs_T = float(_fs["T"])
    fs_p = float(_fs["p"])
    fs_rho = float(_fs["rho"])
    fs_a = float(_fs["a"])
    fs_h = float(_fs["h"])
    fs_q = float(_fs.get("q", q_target))
    try:
        from helpers import sutherland_viscosity as _sutherland_viscosity
        mu = float(_sutherland_viscosity(fs_T))
    except Exception as exc:
        raise RuntimeError("Could not calculate freestream viscosity using helpers.sutherland_viscosity") from exc
    U_inf = float(M0 * fs_a)
    L_ref = float(globals().get("DACTI_REFERENCE_LENGTH", 2.0))
    Re_inf = float(fs_rho * U_inf * L_ref / mu) if mu > 0 else None

    # The selected contours are centered together. Build two *filled polygons*
    # from them: a lower solid under the external ramps/body, and an upper solid
    # above the cowl. Polygon vertices are closed by polygon_to_3d_mesh.
    all_xy_before_shift = np.vstack(list(walls.values()))
    x_center = 0.5 * (float(np.min(all_xy_before_shift[:, 0])) + float(np.max(all_xy_before_shift[:, 0])))
    y_center = 0.5 * (float(np.min(all_xy_before_shift[:, 1])) + float(np.max(all_xy_before_shift[:, 1])))
    translation = np.asarray([-x_center, -y_center], dtype=float)
    walls = {name: np.asarray(points, dtype=float) + translation for name, points in walls.items()}

    body_contour = walls["body_contour"]
    cowl_contour = walls["cowl_contour"]
    all_xy = np.vstack((body_contour, cowl_contour))
    bounds = {
        "xmin": float(np.min(all_xy[:, 0])), "xmax": float(np.max(all_xy[:, 0])),
        "ymin": float(np.min(all_xy[:, 1])), "ymax": float(np.max(all_xy[:, 1])),
    }
    xmin, xmax, ymin, ymax = bounds["xmin"], bounds["xmax"], bounds["ymin"], bounds["ymax"]

    # Filled lower polygon: domain bottom + external ramp/body contour.
    # The downstream vertical closure joins the body contour endpoint to the
    # bottom of the box; the upstream closure joins the ramp start to the box.
    lower_poly = np.vstack((
        np.array([[xmin, ymax], [xmax, ymax], [xmax, body_contour[-1, 1]]]),
        body_contour[::-1],
        np.array([[xmin, body_contour[0, 1]]]),
    ))

    # Filled lower polygon: follow the cowl, then close against the domain's
    # bottom edges. The straight segment from the cowl's beginning to the
    # left boundary is the requested imaginary horizontal wall.
    cowl_start = cowl_contour[0]
    upper_poly = np.vstack((
        cowl_contour,
        np.array([[xmin, cowl_start[1]], [xmax, cowl_start[1]], [xmax, ymin], [xmin, ymin]]),
    ))

    def _clean_polygon(points):
        clean = []
        for point in np.asarray(points, dtype=float):
            if not clean or np.linalg.norm(point - clean[-1]) > 1.0e-12:
                clean.append(point)
        # Do not repeat the first vertex; polygon_to_3d_mesh closes the polygon.
        if len(clean) > 1 and np.linalg.norm(clean[0] - clean[-1]) <= 1.0e-12:
            clean.pop()
        if len(clean) < 3:
            raise RuntimeError("Generated filled geometry polygon has fewer than three vertices.")
        return np.asarray(clean, dtype=float)

    lower_poly = _clean_polygon(lower_poly)
    upper_poly = _clean_polygon(upper_poly)

    # Export each bleed-marked wall connector as its own filled polygon.  The
    # connector polyline is the lower boundary; close it with a horizontal cap
    # at the physical domain's maximum y, adding the requested final vertices
    # (x_last, ymax) and (x_first, ymax).  Use the same coordinate translation
    # as the main solids so all exported geometries share one frame.
    bleed_polygons = {}
    bleed_connectors = design.get("pointwise_wall_connectors", {})
    if isinstance(bleed_connectors, dict):
        for connector_name, connector in bleed_connectors.items():
            if not str(connector_name).upper().startswith("BLEED_"):
                continue
            if not isinstance(connector, (tuple, list)) or len(connector) != 2:
                continue
            bx = np.asarray(connector[0], dtype=float)
            by = np.asarray(connector[1], dtype=float)
            if (bx.ndim != 1 or by.ndim != 1 or len(bx) != len(by)
                    or len(bx) < 2 or not np.isfinite(bx).all()
                    or not np.isfinite(by).all()):
                continue
            section = np.column_stack((bx, by)) + translation
            # Keep a separate polygon per named bleed marker; reject degenerate
            # sections rather than silently exporting malformed geometry.
            cap_y = ymax
            section_polygon = np.vstack((
                section,
                np.array([[section[-1, 0], cap_y], [section[0, 0], cap_y]], dtype=float),
            ))
            try:
                bleed_polygons[str(connector_name)] = _clean_polygon(section_polygon)
            except RuntimeError as exc:
                raise RuntimeError(f"Could not form polygon for bleed connector {connector_name!r}.") from exc

    geometry = {
        "format_version": 1,
        "coordinate_system": "2D Cartesian, metres",
        "bounds": bounds,
        "wall_groups": {
            "body_solid": lower_poly.tolist(),
            "cowl_solid": upper_poly.tolist(),
            "bleed_regions": {name: points.tolist() for name, points in bleed_polygons.items()},
        },
        "freestream": {
            "Ma": float(M0), "vel_angle": 0.0, "L": L_ref,
            "rho": fs_rho, "p": fs_p, "Re": Re_inf, "T": fs_T,
            "U": U_inf, "mu": mu, "q": fs_q, "h": fs_h,
        },
        "metadata": {
            "script_version": str(globals().get("SCRIPT_VERSION", "unknown")),
            "selected_M2_target": (float(design["M2_target"]) if np.isscalar(design.get("M2_target")) and np.isfinite(design.get("M2_target")) else None),
            "note": "Two filled polygon solids: external ramps/body and cowl; nozzle and diffuser omitted.",
            "coordinate_translation_applied_m": translation.tolist(),
            "centering": "selected-contour bounding-box centre translated to (0, 0)",
        },
    }

    json_path = Path(os.environ.get("INLET_GEOMETRY_JSON", "scramjet_geometry.json"))
    json_path.write_text(json.dumps(geometry, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _REAL_PRINT(f"geometry JSON export             = {json_path.resolve()}")
    _REAL_PRINT(f"physical contour groups          = {len(walls)}")
    _REAL_PRINT(f"bleed-region polygons            = {len(bleed_polygons)}")
    _REAL_PRINT(f"geometry bounds [m]              = {bounds}")


if __name__ == "__main__":
    _FINAL_DESIGN = select_design_by_compression_split()
    _export_geometry_json_from_design_result(_FINAL_DESIGN)
