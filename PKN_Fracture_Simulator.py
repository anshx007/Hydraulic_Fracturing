"""
PKN hydraulic fracture simulator: Carter leak-off, spurt loss, variable rate,
Newtonian fluid, no proppant, no tubing friction.

Anshuman Sundarsingh
Skoltech

REFERENCES
 [1] Perkins, T.K., Kern, L.R. (1961). Widths of Hydraulic Fractures. JPT 13(9), 937-949.
 [2] Nordgren, R.P. (1972). Propagation of a Vertical Hydraulic Fracture. SPEJ 12(4), 306-314.
 [3] Howard, G.C., Fast, C.R. (1957). Optimum Fluid Characteristics for Fracture
     Extension. Drilling and Production Practice, API, 261-270 (Carter leak-off).
 [4] Economides, M.J., Nolte, K.G. (2000). Reservoir Stimulation, 3rd ed., Wiley.
 [5] Valko, P., Economides, M.J. (1995). Hydraulic Fracture Mechanics. Wiley.
 [6] Kemp, L.F. (1990). Study of Nordgren's Equation of Hydraulic Fracturing.
     SPE Production Engineering 5(3), 311-314 (front condition).

GOVERNING EQUATIONS (one wing, 0 <= x <= L(t); injected rate per wing q0 = Q/2)
 (E1) Plane-strain modulus     E' = E / (1 - v^2)                        [4]
 (E2) Elasticity (PKN)         w(x,t) = 2 h p_net / E'                   [1],[2]
      w = maximum width of the elliptical cross-section
 (E3) Cross-section area       A = (pi/4) h w                            [2]
 (E4) Laminar flow, ellipse    q = -(pi h w^3 / (64 mu)) dp/dx
                                 = -(pi E' / (512 mu)) d(w^4)/dx         [2]
 (E5) Continuity               dq/dx + dA/dt + q_L = 0                   [2]
 (E6) Carter leak-off          q_L = 2 h C_L / sqrt(t - tau(x))          [3]
      (two faces); tau(x) = time when the front first reached x
 (E7) Spurt loss               V_spurt = 2 h S_p L                       [4]
      S_p = volume per unit area of ONE face [m3/m2]
 (E8) Front condition          dL/dt * (A + 2 h S_p) = q  near the tip   [6]
 (E9) Bottom-hole pressure     p_w = sigma_min + p_net(0,t)

NUMERICAL METHOD
 Finite volumes on a moving grid xi = x/L(t) in [0,1], fully implicit in time,
 solved by Newton iteration. Unknowns per time step: N widths and L.
"""
import csv
import numpy as np
import matplotlib.pyplot as plt

#BLOCK 1: INPUT DATA (edit here)
INPUT = dict(
    height=30.0,        # zone (fracture) height h, m
    E=30e9,             # Young's modulus, Pa
    nu=0.25,            # Poisson's ratio
    sigma_min=40e6,     # minimum in-situ stress, Pa
    mu=0.1,             # Newtonian viscosity, Pa*s
    CL=5e-5,            # Carter leak-off coefficient, m/s^0.5
    Sp=5e-4,            # spurt loss coefficient, m (m3/m2)
    # Pumping schedule: (stage duration [min], TOTAL rate for both wings [m3/min])
    # A zero rate means shut-in. The first stage must have a positive rate.
    schedule=[(5, 2.0), (10, 3.2), (15, 4.5), (10, 0.0)],
)
N_CELLS = 40            # grid cells along one wing
STEPS_PER_STAGE = 80    # time steps in each stage

GAUSS_X, GAUSS_W = np.polynomial.legendre.leggauss(8)
GAUSS_X, GAUSS_W = 0.5 * (GAUSS_X + 1), 0.5 * GAUSS_W   # mapped to [0,1]


#BLOCK 2: INPUT CHECKS AND TIME GRID
def check_input(d):
    assert d["height"] > 0 and d["E"] > 0 and d["mu"] > 0, "h, E, mu must be > 0"
    assert 0 <= d["nu"] < 0.5, "Poisson's ratio must be in [0, 0.5)"
    assert d["CL"] >= 0 and d["Sp"] >= 0, "leak-off and spurt must be >= 0"
    assert d["schedule"][0][1] > 0, "first stage must have a positive rate"
    assert all(t > 0 and q >= 0 for t, q in d["schedule"]), "bad schedule"


def time_grid(schedule, n):
    """Return a list of (t_end [s], total rate [m3/s]). Steps never cross a
    rate change. Steps are refined at the start of each stage."""
    steps, t0 = [], 0.0
    for k, (dur, rate) in enumerate(schedule):
        T = dur * 60.0
        s = np.linspace(0, 1, n + 1)[1:] ** (2.5 if k == 0 else 1.5)
        steps += [(t0 + T * f, rate / 60.0) for f in s]
        t0 += T
    return steps


# BLOCK 3: FRONT VELOCITY, eq. (E8) 
def front_velocity(w_last, s, Ep, mu, h, Sp):
    """Integrating (E4)+(E8) from the tip (w=0) to distance s behind it:
       v = pi E' / (128 mu h s) * Integral_0^w [ z^3 / (pi z/4 + 2 Sp) ] dz
    For Sp=0 this gives v = E' w^3 / (96 mu h s). Leak-off is neglected only
    inside this last half-cell."""
    z = GAUSS_X * w_last
    integral = w_last * np.sum(GAUSS_W * z**3 / (np.pi * z / 4 + 2 * Sp + 1e-30))
    return np.pi * Ep * integral / (128 * mu * h * s)


#BLOCK 4: LEAK-OFF, eq. (E6)
def leakoff_per_cell(L, t_new, t_old, L_hist, t_hist, h, CL, n):
    """Volume leaked in each cell during one step (exact time integral of E6):
       dV = 4 h C_L * Integral_cell [sqrt(t_new-tau) - sqrt(t_old-tau)] dx"""
    edges = np.linspace(0, L, n + 1)
    dx = L / n
    x = edges[:-1, None] + dx * GAUSS_X[None, :]
    # tau(x): interpolate the front history; points beyond the old front are new
    tau = np.interp(x, L_hist + [max(L, L_hist[-1] * (1 + 1e-12))], t_hist + [t_new])
    f = np.sqrt(np.maximum(t_new - tau, 0)) - np.sqrt(np.maximum(t_old - tau, 0))
    return 4 * h * CL * dx * (f @ GAUSS_W)


#BLOCK 5: DISCRETE MASS BALANCE, eq. (E5)
def residual(u, w_old, L_old, dt, t_new, q0, L_hist, t_hist, p):
    """u = [w_1..w_N, L]. Returns N mass-balance errors and 1 front error."""
    h, Ep, mu, CL, Sp, n = p
    w, L = u[:-1], u[-1]
    dxi = 1.0 / n
    dx = L * dxi
    A = np.pi / 4 * h * w                                    # (E3)
    v = (L - L_old) / dt
    flux = np.empty(n + 1)                                   # relative to moving faces
    flux[0] = q0                                             # wellbore boundary
    w4 = np.abs(w) ** 3 * w
    q_int = -np.pi * Ep / (512 * mu) * np.diff(w4) / dx      # (E4)
    xi_face = np.arange(1, n) * dxi
    flux[1:n] = q_int - xi_face * v * A[1:]                  # upwind grid motion
    flux[n] = 2 * h * Sp * v                                 # spurt at new area (E7)
    leak = leakoff_per_cell(L, t_new, t_new - dt, L_hist, t_hist, h, CL, n)
    r_mass = (A * L - np.pi / 4 * h * w_old * L_old) * dxi - dt * (flux[:-1] - flux[1:]) + leak
    r_front = L - L_old - dt * front_velocity(max(w[-1], 0), dx / 2, Ep, mu, h, Sp)
    scale = np.pi / 4 * h * max(w_old.max(), 1e-6) * L_old * dxi
    return np.append(r_mass / scale, r_front / (L_old * dxi))


#BLOCK 6: NEWTON SOLVER
def newton(fun, u0, tol=1e-8, itmax=50):
    u = u0.copy()
    r = fun(u)
    for _ in range(itmax):
        if np.linalg.norm(r, np.inf) < tol:
            return u
        J = np.empty((u.size, u.size))
        for j in range(u.size):
            du = 1e-7 * max(abs(u[j]), 1e-6)
            up = u.copy()
            up[j] += du
            J[:, j] = (fun(up) - r) / du
        step = np.linalg.solve(J, -r)
        lam = 1.0
        while lam > 1e-4:                       # damping (backtracking)
            trial = u + lam * step
            trial[:-1] = np.maximum(trial[:-1], 1e-10)
            rt = fun(trial)
            if np.linalg.norm(rt) < np.linalg.norm(r):
                break
            lam /= 2
        else:
            break
        u, r = trial, rt
    if np.linalg.norm(r, np.inf) < 1e-5:
        return u
    raise RuntimeError("Newton did not converge")


#BLOCK 7: TIME MARCHING
def simulate(d, n=N_CELLS, steps=STEPS_PER_STAGE, verbose=True):
    check_input(d)
    h, mu, CL, Sp = d["height"], d["mu"], d["CL"], d["Sp"]
    Ep = d["E"] / (1 - d["nu"] ** 2)                         # (E1)
    p = (h, Ep, mu, CL, Sp, n)
    grid = time_grid(d["schedule"], steps)

    # Start-up: a very small fracture from Nordgren's early-time solution [2],[4]
    t, Q = 1e-3, grid[0][1]
    L = 0.39 * (Ep * Q**3 / (mu * h**4)) ** 0.2 * t**0.8
    w0 = 2.18 * (mu * Q**2 / (Ep * h)) ** 0.2 * t**0.2
    xi = (np.arange(n) + 0.5) / n
    w = w0 * (1 - xi) ** (1 / 3)
    L_hist, t_hist = [0.0, L], [0.0, t]
    V_start = np.pi / 4 * h * w.mean() * L
    V_inj, V_leak, V_spurt = V_start, 0.0, 0.0
    out = []

    for t_new, Q in grid:
        if t_new <= t:
            continue
        dt = t_new - t
        fun = lambda u: residual(u, w, L, dt, t_new, Q / 2, L_hist, t_hist, p)
        try:
            u = newton(fun, np.append(w, L * (1 + 0.5 * dt / t_new)))
        except (RuntimeError, np.linalg.LinAlgError):
            if verbose:
                print(f"Stopped at t = {t/60:.2f} min (fracture closing / no convergence)")
            break
        w_new, L_new = u[:-1], u[-1]
        V_leak += leakoff_per_cell(L_new, t_new, t, L_hist, t_hist, h, CL, n).sum()
        V_spurt += 2 * h * Sp * (L_new - L)                  # (E7)
        V_inj += Q / 2 * dt
        w, L, t = w_new, L_new, t_new
        L_hist.append(L)
        t_hist.append(t)

        w_well = w[0] + (w[0] - w[1]) / 2                    # extrapolate to x=0
        p_net = Ep * w_well / (2 * h)                        # (E2)
        V_frac = np.pi / 4 * h * w.mean() * L
        out.append(dict(
            time_min=t / 60, rate_m3_min=Q * 60, half_length_m=L,
            width_mm=w_well * 1000, net_pressure_MPa=p_net / 1e6,
            bhp_MPa=(d["sigma_min"] + p_net) / 1e6,          # (E9)
            efficiency=V_frac / V_inj,                       # fluid efficiency [4]
            balance_error=(V_inj - V_frac - V_leak - V_spurt) / V_inj))
    return {k: np.array([r[k] for r in out]) for k in out[0]}


#BLOCK 8: OUTPUT (table, CSV, plots)
def save_csv(res, name="pkn_results.csv"):
    with open(name, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(res.keys())
        wr.writerows(zip(*res.values()))


def plot(res, name="pkn_results.png"):
    panels = [("rate_m3_min", "Total rate, m3/min"),
              ("net_pressure_MPa", "Net pressure at wellbore, MPa"),
              ("width_mm", "Max width at wellbore, mm"),
              ("half_length_m", "Fracture half-length, m"),
              ("bhp_MPa", "Bottom-hole pressure, MPa"),
              ("efficiency", "Fluid efficiency")]
    fig, axes = plt.subplots(3, 2, figsize=(11, 10), sharex=True)
    for ax, (key, title) in zip(axes.flat, panels):
        ax.plot(res["time_min"], res[key])
        ax.set_title(title)
        ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("Time, min")
    fig.tight_layout()
    fig.savefig(name, dpi=130)


if __name__ == "__main__":
    res = simulate(INPUT)
    save_csv(res)
    plot(res)
    print(f"Final time          {res['time_min'][-1]:8.2f} min")
    print(f"Half-length         {res['half_length_m'][-1]:8.1f} m")
    print(f"Wellbore width      {res['width_mm'][-1]:8.2f} mm")
    print(f"Net pressure        {res['net_pressure_MPa'][-1]:8.2f} MPa")
    print(f"Fluid efficiency    {res['efficiency'][-1]:8.3f}")
    print(f"Max balance error   {np.abs(res['balance_error']).max():8.1e}")
    plt.show()
