import numpy as np

# ============================================================
# ISA atmosphere
# ============================================================
def isa_atmosphere(h):
    g0 = 9.80665
    R = 287.05
    gamma = 1.4

    if h < 0.0:
        h = 0.0

    if h <= 11000.0:
        T0 = 288.15
        p0 = 101325.0
        L = -0.0065
        T = T0 + L * h
        p = p0 * (T / T0) ** (-g0 / (L * R))
    elif h <= 20000.0:
        T11 = 216.65
        p11 = 22632.06
        T = T11
        p = p11 * np.exp(-g0 * (h - 11000.0) / (R * T))
    else:
        T20 = 216.65
        p20 = 5474.889
        L = 0.001
        T = T20 + L * (h - 20000.0)
        p = p20 * (T / T20) ** (-g0 / (L * R))

    rho = p / (R * T)
    a = np.sqrt(gamma * R * T)
    return T, p, rho, a


def sutherland_viscosity(T):
    """
    Dynamic viscosity of air from Sutherland's law.

    Parameters
    ----------
    T : float
        Static temperature [K]

    Returns
    -------
    mu : float
        Dynamic viscosity [Pa*s]
    """
    if T <= 0.0:
        return np.nan

    mu_ref = 1.716e-5   # Pa*s
    T_ref = 273.15      # K
    S = 110.4           # K

    return mu_ref * (T / T_ref) ** 1.5 * (T_ref + S) / (T + S)


def dynamic_pressure(M, h, gamma=1.4):
    T, p, rho, a = isa_atmosphere(h)
    V = M * a
    return 0.5 * rho * V**2


def find_mach_for_q_at_fixed_altitude(q_target, h, gamma=1.4):
    if q_target < 0.0:
        return np.nan

    T, p, rho, a = isa_atmosphere(h)

    if rho <= 0 or a <= 0:
        return np.nan

    return np.sqrt(2.0 * q_target / (rho * a**2))


def find_altitude_for_constant_q(M, q_target, h_low=0.0, h_high=40000.0, gamma=1.4):
    def f(h):
        return dynamic_pressure(M, h, gamma) - q_target

    f_low = f(h_low)
    f_high = f(h_high)

    if f_low == 0.0:
        return h_low
    if f_high == 0.0:
        return h_high
    if f_low * f_high > 0.0:
        return np.nan

    a = h_low
    b = h_high
    for _ in range(100):
        c = 0.5 * (a + b)
        fc = f(c)
        if abs(fc) < 1e-3:
            return c
        if f_low * fc < 0.0:
            b = c
            f_high = fc
        else:
            a = c
            f_low = fc
    return 0.5 * (a + b)


def trajectory_state(M, q_target=50000.0, h0=4000.0, gamma=1.4):
    M_transition = find_mach_for_q_at_fixed_altitude(q_target=q_target, h=h0, gamma=gamma)

    if not np.isfinite(M_transition):
        raise ValueError("Could not determine transition Mach for constant-q flight.")

    if M <= M_transition:
        h = h0
    else:
        h = find_altitude_for_constant_q(M=M, q_target=q_target, gamma=gamma)
        if not np.isfinite(h):
            raise ValueError(f"Could not determine altitude for Mach {M:.3f} at constant q.")

    T, p, rho, a = isa_atmosphere(h)
    q = 0.5 * rho * (M * a) ** 2

    return {
        "M": M,
        "h": h,
        "T": T,
        "p": p,
        "rho": rho,
        "a": a,
        "q": q,
        "M_transition": M_transition,
    }



# ============================================================
# Gas-dynamic helper functions
# ============================================================
def theta_beta_mach_residual(beta, M, theta, gamma=1.4):
    sb = np.sin(beta)
    cb = np.cos(beta)
    tan_theta_rhs = 2.0 * cb / sb * (M**2 * sb**2 - 1.0) / (
        M**2 * (gamma + np.cos(2.0 * beta)) + 2.0
    )
    return np.tan(theta) - tan_theta_rhs


def theta_from_beta(M, beta, gamma=1.4):
    sb = np.sin(beta)
    cb = np.cos(beta)
    tan_theta = 2.0 * cb / sb * (M**2 * sb**2 - 1.0) / (
        M**2 * (gamma + np.cos(2.0 * beta)) + 2.0
    )
    return np.arctan(tan_theta)


def beta_from_pressure_ratio(M, p2_p1, gamma=1.4):
    arg = (1.0 / M) * np.sqrt(1.0 + ((gamma + 1.0) / (2.0 * gamma)) * (p2_p1 - 1.0))
    if arg < -1.0 or arg > 1.0:
        return np.nan
    return np.arcsin(arg)


def theta_max_numeric(M, gamma=1.4, npts=3000):
    beta_min = np.arcsin(1.0 / M) + 1e-6
    beta_max = 0.5 * np.pi - 1e-6
    beta_grid = np.linspace(beta_min, beta_max, npts)
    theta_grid = theta_from_beta(M, beta_grid, gamma)
    idx = np.argmax(theta_grid)
    return theta_grid[idx], beta_grid[idx]


def solve_beta_for_theta_weak(M, theta, gamma=1.4, npts=4000):
    theta_max, _ = theta_max_numeric(M, gamma, npts=max(1500, npts // 2))
    if theta > theta_max:
        return np.nan

    beta_min = np.arcsin(1.0 / M) + 1e-6
    beta_max = 0.5 * np.pi - 1e-6
    beta_grid = np.linspace(beta_min, beta_max, npts)
    res = theta_beta_mach_residual(beta_grid, M, theta, gamma)

    idxs = np.where(np.sign(res[:-1]) != np.sign(res[1:]))[0]
    if len(idxs) == 0:
        return np.nan

    i = idxs[0]
    a = beta_grid[i]
    b = beta_grid[i + 1]
    fa = res[i]

    for _ in range(70):
        c = 0.5 * (a + b)
        fc = theta_beta_mach_residual(c, M, theta, gamma)
        if abs(fc) < 1e-13:
            return c
        if np.sign(fa) != np.sign(fc):
            b = c
        else:
            a = c
            fa = fc

    return 0.5 * (a + b)


def normal_mach_after_shock(Mn1, gamma=1.4):
    return np.sqrt(
        (1.0 + 0.5 * (gamma - 1.0) * Mn1**2) /
        (gamma * Mn1**2 - 0.5 * (gamma - 1.0))
    )


def oblique_shock_downstream_mach(M1, beta, theta, gamma=1.4):
    Mn1 = M1 * np.sin(beta)
    Mn2 = normal_mach_after_shock(Mn1, gamma)
    denom = np.sin(beta - theta)
    if abs(denom) < 1e-12:
        return np.nan
    return Mn2 / denom


def pressure_ratio_oblique(M1, beta, gamma=1.4):
    Mn1 = M1 * np.sin(beta)
    return 1.0 + (2.0 * gamma / (gamma + 1.0)) * (Mn1**2 - 1.0)


def density_ratio_oblique(M1, beta, gamma=1.4):
    Mn1 = M1 * np.sin(beta)
    return ((gamma + 1.0) * Mn1**2) / (2.0 + (gamma - 1.0) * Mn1**2)


def temperature_ratio_from_pr_rhoratio(p2_p1, rho2_rho1):
    return p2_p1 / rho2_rho1


def total_pressure(p, M, gamma=1.4):
    return p * (1.0 + 0.5 * (gamma - 1.0) * M**2) ** (gamma / (gamma - 1.0))


def kantrowitz_limit(M, gamma=1.4):
    term1 = np.sqrt(((gamma + 1.0) * M**2) / ((gamma - 1.0) * M**2 + 2.0))
    term2 = (((gamma + 1.0) * M**2) / (2.0 * gamma * M**2 - (gamma - 1.0))) ** (
        1.0 / (gamma - 1.0)
    )
    return term1 * term2


def isentropic_limit(M, gamma=1.4):
    """
    Isentropic contraction limit:
    same form as the isentropic area-Mach relation A/A*
    """
    if np.any(np.asarray(M) <= 0.0):
        return np.nan

    return (1.0 / M) * (
        (2.0 / (gamma + 1.0)) * (1.0 + 0.5 * (gamma - 1.0) * M**2)
    ) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))


def area_mach_ratio(M, gamma=1.4):
    """
    Isentropic area-Mach relation:
    A/A* = (1/M) * [ 2/(gamma+1) * (1 + (gamma-1)/2 * M^2) ]^((gamma+1)/(2(gamma-1)))
    """
    if M <= 0.0:
        return np.nan

    return (1.0 / M) * (
        (2.0 / (gamma + 1.0)) * (1.0 + 0.5 * (gamma - 1.0) * M**2)
    ) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))


def mil_spec_pressure_recovery(M, eta_i=1.0):
    M = np.asarray(M)
    rec = np.empty_like(M, dtype=float)

    sub = M <= 1.0
    sup = M > 1.0

    rec[sub] = eta_i
    rec[sup] = eta_i * (1.0 - 0.075 * (M[sup] - 1.0) ** 1.35)

    return rec



# ============================================================
# Cowl closure geometry for pure horizontal translation
# ============================================================
def compute_cowl_closure_height(Llip, hthroat, theta2):
    y1 = hthroat + Llip * np.tan(theta2)
    return y1 * np.cos(theta2)


def compute_lip_position_for_target_hcc(hcc_target, hthroat, theta2):
    tan_theta2 = np.tan(theta2)
    cos_theta2 = np.cos(theta2)

    if abs(tan_theta2) < 1e-12 or abs(cos_theta2) < 1e-12:
        return np.nan

    return (hcc_target / cos_theta2 - hthroat) / tan_theta2



# ============================================================
# Wall normal grid spacing to fulfill y+ < 1
# ============================================================
def reynolds_number(rho, U, L, mu):
    if rho <= 0.0 or U <= 0.0 or L <= 0.0 or mu <= 0.0:
        return np.nan
    return rho * U * L / mu


def cf_turbulent_flat_plate(Re):
    """
    Simple turbulent flat-plate skin-friction estimate.
    """
    if not np.isfinite(Re) or Re <= 0.0:
        return np.nan
    return 0.0576 / Re**(1.0 / 5.0)


def cf_turbulent_pipe_koo(Re):
    """
    Fanning friction coefficient for smooth turbulent internal flow
    using the Blasius correlation.

    Parameters
    ----------
    Re : float
        Reynolds number based on the chosen internal-flow reference length

    Returns
    -------
    Cf : float
        Fanning friction coefficient [-]
    """
    if not np.isfinite(Re) or Re <= 0.0:
        return np.nan

    return 0.0014 + 0.125 / Re**0.32


def wall_spacing_from_yplus(y_plus, rho, U, mu, Cf):
    """
    Estimate first-cell wall-normal spacing for a target y+.

    Parameters
    ----------
    y_plus : float
        Target wall coordinate [-]
    rho : float
        Density [kg/m^3]
    U : float
        Flow velocity [m/s]
    mu : float
        Dynamic viscosity [Pa*s]
    Cf : float
        Skin-friction coefficient [-]

    Returns
    -------
    dy : float
        First-cell height [m]
    """
    if y_plus <= 0.0 or rho <= 0.0 or U <= 0.0 or mu <= 0.0 or Cf <= 0.0:
        return np.nan

    u_tau = U * np.sqrt(0.5 * Cf)
    return y_plus * mu / (rho * u_tau)


def wall_spacing_bundle(U, T, rho, M, gamma, R, L_ref, y_plus=1.0, internal=False):
    mu = sutherland_viscosity(T)
    Re = reynolds_number(rho, U, L_ref, mu)

    if internal:
        Cf = cf_turbulent_pipe_koo(Re)
    else:
        Cf = cf_turbulent_flat_plate(Re)

    dy = wall_spacing_from_yplus(y_plus, rho, U, mu, Cf)
    return mu, Re, Cf, dy


def boundary_layer_thickness(rho, U, x, mu, flow_type="turbulent"):
    """
    Estimate boundary layer thickness (delta_99) at position x.

    Parameters
    ----------
    rho : float
        Local density [kg/m^3]
    U : float
        Local edge velocity [m/s]
    x : float
        Distance from leading edge [m]
    mu : float
        Dynamic viscosity [Pa*s]
    flow_type : str
        "laminar" or "turbulent"

    Returns
    -------
    delta : float
        Boundary layer thickness [m]
    """

    # basic validation
    if rho <= 0.0 or U <= 0.0 or x <= 0.0 or mu <= 0.0:
        return np.nan

    Re_x = reynolds_number(rho, U, x, mu)

    if np.isnan(Re_x) or Re_x <= 0.0:
        return np.nan

    if flow_type == "laminar":
        # delta_99 ≈ 5x / sqrt(Re_x)
        return 5.0 * x / np.sqrt(Re_x)

    elif flow_type == "turbulent":
        # delta_99 ≈ 0.16 x Re_x^(-1/7)
        return 0.16 * x * Re_x ** (-1.0 / 7.0)

    else:
        raise ValueError("flow_type must be 'laminar' or 'turbulent'")
