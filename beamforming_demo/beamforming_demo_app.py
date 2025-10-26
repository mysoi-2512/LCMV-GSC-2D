
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from GSCBeamforming import GSCBeamforming
from GSCBeamforming2D import GSCBeamforming2D
from LCMVBeamforming import lcmv_beamforming
from UniformArray2D import UniformArray2D
from Draw_Antarray_Structure import draw_antarray_structure

st.set_page_config(page_title="Beamforming Demos: LCMV, GSC 1D, GSC 2D", layout="wide")

st.title("📡 Beamforming Demos: LCMV, GSC (1D ULA), GSC 2D")
st.caption("Left: parameters. Right: figures. No sidebar.")

tabs = st.tabs(["LCMV (ULA)", "GSC (ULA)", "GSC 2D (UPA)", "Helpers / Plots"])

# =============================== LCMV TAB ===============================
with tabs[0]:
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.subheader("Params")
        M = st.number_input("M (antennas)", min_value=2, value=8, step=1)
        N = st.number_input("N (snapshots)", min_value=10, value=200, step=10)
        theta = st.text_input("theta (all DoAs) [deg]", value="30, 0, -30")
        theta0 = st.number_input("theta0 (desired) [deg]", value=30.0, step=1.0)
        g = st.number_input("Gain g", value=1.0, step=0.1, format="%.3f")
        sv = st.text_input("Signal variances sv", value="1, 1, 1")
        nv = st.number_input("Noise variance nv", value=0.1, step=0.05, format="%.3f")
        seed = st.number_input("Random seed", value=42, step=1)
        run = st.button("Run LCMV", use_container_width=True)
    with right:
        if run:
            np.random.seed(int(seed))
            try:
                theta_arr = np.array([float(x.strip()) for x in theta.split(",") if x.strip()])
                sv_arr = np.array([float(x.strip()) for x in sv.split(",") if x.strip()])
                wopt, ag, th, yy, Umat, Mx, e1, e2 = lcmv_beamforming(
                    int(M), int(N), theta_arr, float(theta0), float(g), sv_arr, float(nv),
                    save_figs=False, show_figs=False
                )
                st.success(f"e1 = {e1:.4f}, e2 = {e2:.4f}")
                # Beam pattern
                fig1, ax1 = plt.subplots()
                ax1.plot(th, np.abs(ag) ** 2)
                ax1.set_xlabel("Angle [deg]"); ax1.set_ylabel("Beam pattern"); ax1.grid(True)
                ax1.set_title(f"LCMV Beam Pattern (M={M})")
                st.pyplot(fig1)
                # Signals
                fig2, ax2 = plt.subplots()
                idx = int(np.argmin(np.abs(theta_arr - float(theta0))))
                ax2.plot(np.abs(yy), label="Beamformer output")
                ax2.plot(np.abs(Umat[:, idx]), "--", label="Desired signal")
                ax2.plot(np.abs(Mx), ":", label="Beamformer input")
                ax2.set_xlabel("Time samples"); ax2.set_ylabel("Amplitude"); ax2.grid(True)
                ax2.legend(); ax2.set_title("LCMV Outputs")
                st.pyplot(fig2)
                with st.expander("wopt (complex weights)"):
                    st.write(wopt)
            except Exception as e:
                st.error(f"Error: {e}")

# =============================== GSC 1D TAB ===============================
with tabs[1]:
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.subheader("Params")
        M = st.number_input("M (antennas)", min_value=2, value=16, step=1, key="M_gsc")
        N = st.number_input("N (snapshots)", min_value=10, value=200, step=10, key="N_gsc")
        theta = st.text_input("theta (all DoAs) [deg]", value="30, 0, -10", key="theta_gsc")
        theta0 = st.text_input("theta0 (desired DoAs) [deg] – only first used", value="30, -10", key="theta0_gsc")
        g = st.text_input("g (constraint gains, len=theta)", value="1, 0, 1", key="g_gsc")
        sv = st.text_input("sv (signal variances, len=theta)", value="1, 1, 1", key="sv_gsc")
        nv = st.number_input("Noise variance nv", value=0.1, step=0.05, format="%.3f", key="nv_gsc")
        seed = st.number_input("Random seed", value=42, step=1, key="seed_gsc")
        run = st.button("Run GSC (ULA)", use_container_width=True)
    with right:
        if run:
            np.random.seed(int(seed))
            try:
                theta_arr = np.array([float(x.strip()) for x in theta.split(",") if x.strip()])
                theta0_arr = np.array([float(x.strip()) for x in theta0.split(",") if x.strip()])
                g_arr = np.array([float(x.strip()) for x in g.split(",") if x.strip()])
                sv_arr = np.array([float(x.strip()) for x in sv.split(",") if x.strip()])
                e1, e2, wopt = GSCBeamforming(
                    int(M), int(N), theta_arr, theta0_arr, g_arr, sv_arr, float(nv), 0
                )
                st.success(f"e1 = {e1:.4f}, e2 = {e2:.4f}")
                # Beam pattern
                r = 0.1
                th = np.arange(-90 + r, 90 + r, r)
                delta = 0.5
                i = np.arange(int(M))
                ag = []
                for thk in th:
                    aa = np.exp(-1j * i * 2 * np.pi * delta * np.sin(np.deg2rad(thk)))
                    ag.append(np.conj(wopt).T @ aa)
                ag = np.array(ag)
                fig1, ax1 = plt.subplots()
                ax1.plot(th, (np.abs(ag) ** 2))
                ax1.set_xlabel("Angle [deg]"); ax1.set_ylabel("Beam pattern"); ax1.grid(True)
                ax1.set_title(f"GSC Beam Pattern (M={M})")
                st.pyplot(fig1)
                with st.expander("wopt (complex weights)"):
                    st.write(wopt)
            except Exception as e:
                st.error(f"Error: {e}")

# =============================== GSC 2D TAB ===============================
with tabs[2]:
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.subheader("Params")
        M = st.number_input("M (antennas = E^2)", min_value=4, value=25, step=1, key="M_gsc2d")
        N = st.number_input("N (snapshots)", min_value=10, value=200, step=10, key="N_gsc2d")
        phi = st.text_input("phi (all azimuths) [deg]", value="0, 90, -30", key="phi_gsc2d")
        phi0 = st.text_input("phi0 (desired azimuths) [deg]", value="0, 90", key="phi0_gsc2d")
        theta = st.text_input("theta (all elevations) [deg]", value="45, 45, 10", key="theta_gsc2d")
        theta0 = st.text_input("theta0 (desired elevations) [deg]", value="45, 45", key="theta0_gsc2d")
        g = st.text_input("g (constraint gains)", value="1, 1, 0", key="g_gsc2d")
        sv = st.text_input("sv (signal variances)", value="1, 1, 1", key="sv_gsc2d")
        nv = st.number_input("Noise variance nv", value=0.5, step=0.1, format="%.3f", key="nv_gsc2d")
        seed = st.number_input("Random seed", value=42, step=1, key="seed_gsc2d")

        st.markdown("**Visualization**")
        view_mode = st.selectbox(
            "Mode", 
            ["3D Surface", "Contour / Heatmap", "Azimuth Cut (fixed elevation)", "Elevation Cut (fixed azimuth)", "Max-hold vs Az / El"],
            index=0
        )
        r = st.number_input("Azimuth resolution r [deg]", min_value=0.2, value=1.0, step=0.2, format="%.1f")
        s = st.number_input("Elevation resolution s [deg]", min_value=0.2, value=1.0, step=0.2, format="%.1f")
        az_cut_deg = st.number_input("Azimuth cut @ elevation θ [deg]", min_value=0.0, max_value=90.0, value=45.0, step=0.5, format="%.1f")
        el_cut_deg = st.number_input("Elevation cut @ azimuth φ [deg]", min_value=-180.0, max_value=180.0, value=0.0, step=1.0, format="%.1f")

        run = st.button("Run GSC 2D (UPA)", use_container_width=True)

    with right:
        if run:
            np.random.seed(int(seed))
            try:
                phi_arr   = np.array([float(x.strip()) for x in phi.split(",") if x.strip()])
                phi0_arr  = np.array([float(x.strip()) for x in phi0.split(",") if x.strip()])
                theta_arr = np.array([float(x.strip()) for x in theta.split(",") if x.strip()])
                theta0_arr= np.array([float(x.strip()) for x in theta0.split(",") if x.strip()])
                g_arr     = np.array([float(x.strip()) for x in g.split(",") if x.strip()])
                sv_arr    = np.array([float(x.strip()) for x in sv.split(",") if x.strip()])
                maxbeam, mhbw, Mhbw, e1, e2, wopt = GSCBeamforming2D(
                    int(M), int(N), phi_arr, phi0_arr, theta_arr, theta0_arr, g_arr, sv_arr, float(nv), 0
                )
                st.success(f"maxbeam={maxbeam}, min 3dB BW={mhdw if (mhdw:=mhbw)==mhdw else mhbw:.3f}°, max 3dB BW={Mhbw:.3f}°, e1={e1:.4f}, e2={e2:.4f}")

                # Build grid with chosen resolution
                ph_grid = np.arange(-180 + r, 180 + r, r)
                th_grid = np.arange(0 + s, 90 + s, s)

                # Build array geometry (UPA E x E, z=0)
                delta = 0.5
                E = int(np.sqrt(int(M)))
                xs = np.arange(E) * delta
                ys = np.arange(E) * delta
                X, Y = np.meshgrid(xs, ys, indexing='xy')
                x = X.ravel(); y = Y.ravel(); z = np.zeros_like(x)
                aar = np.vstack([x, y, z])  # (3,M)

                # Compute BT
                BT = np.zeros((th_grid.size, ph_grid.size), dtype=float)
                for k, phdeg in enumerate(ph_grid):
                    phrad = np.deg2rad(phdeg)
                    cos_ph, sin_ph = np.cos(phrad), np.sin(phrad)
                    for h, thdeg in enumerate(th_grid):
                        thrad = np.deg2rad(thdeg)
                        omega = np.array([
                            -2 * np.pi * cos_ph * np.sin(thrad),
                            -2 * np.pi * sin_ph * np.sin(thrad),
                            -2 * np.pi * np.cos(thrad)
                        ], dtype=float)
                        aa = np.exp(1j * (aar.T @ omega))
                        val = np.conj(wopt).T @ aa
                        BT[h, k] = np.abs(val) ** 2

                PH, TH = np.meshgrid(ph_grid, th_grid, indexing='xy')

                if view_mode == "3D Surface":
                    from mpl_toolkits.mplot3d import Axes3D  # noqa
                    fig = plt.figure()
                    ax = fig.add_subplot(111, projection='3d')
                    ax.plot_surface(PH, TH, BT, linewidth=0, antialiased=True)
                    ax.set_xlabel("Azimuth φ [deg]"); ax.set_ylabel("Elevation θ [deg]"); ax.set_zlabel("Beam pattern")
                    ax.set_title("GSC 2D — 3D Surface")
                    st.pyplot(fig)

                elif view_mode == "Contour / Heatmap":
                    fig = plt.figure()
                    ax = plt.gca()
                    extent = [ph_grid.min(), ph_grid.max(), th_grid.min(), th_grid.max()]
                    im = ax.imshow(BT, origin="lower", aspect="auto", extent=extent)
                    cs = ax.contour(PH, TH, BT, linewidths=1)
                    ax.set_xlabel("Azimuth φ [deg]"); ax.set_ylabel("Elevation θ [deg]")
                    ax.set_title("GSC 2D — Heatmap + Contour")
                    plt.colorbar(im, ax=ax, shrink=0.9)
                    st.pyplot(fig)

                elif view_mode == "Azimuth Cut (fixed elevation)":
                    h_idx = int(np.argmin(np.abs(th_grid - az_cut_deg)))
                    fig = plt.figure()
                    ax = plt.gca()
                    ax.plot(ph_grid, BT[h_idx, :])
                    ax.set_xlabel("Azimuth φ [deg]"); ax.set_ylabel("Beam pattern")
                    ax.set_title(f"GSC 2D — Azimuth Cut @ θ={th_grid[h_idx]:.1f}°")
                    ax.grid(True)
                    st.pyplot(fig)

                elif view_mode == "Elevation Cut (fixed azimuth)":
                    k_idx = int(np.argmin(np.abs(ph_grid - el_cut_deg)))
                    fig = plt.figure()
                    ax = plt.gca()
                    ax.plot(th_grid, BT[:, k_idx])
                    ax.set_xlabel("Elevation θ [deg]"); ax.set_ylabel("Beam pattern")
                    ax.set_title(f"GSC 2D — Elevation Cut @ φ={ph_grid[k_idx]:.1f}°")
                    ax.grid(True)
                    st.pyplot(fig)

                elif view_mode == "Max-hold vs Az / El":
                    fig1 = plt.figure()
                    ax1 = plt.gca()
                    ax1.plot(ph_grid, BT.max(axis=0))
                    ax1.set_xlabel("Azimuth φ [deg]"); ax1.set_ylabel("Max across θ")
                    ax1.set_title("Max-hold over Elevation")
                    ax1.grid(True)
                    st.pyplot(fig1)

                    fig2 = plt.figure()
                    ax2 = plt.gca()
                    ax2.plot(th_grid, BT.max(axis=1))
                    ax2.set_xlabel("Elevation θ [deg]"); ax2.set_ylabel("Max across φ")
                    ax2.set_title("Max-hold over Azimuth")
                    ax2.grid(True)
                    st.pyplot(fig2)

                with st.expander("wopt (complex weights)"):
                    st.write(wopt)

            except Exception as e:
                st.error(f"Error: {e}")

# =============================== HELPERS TAB ===============================
with tabs[3]:
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.subheader("UniformArray2D (UPA E×E)")
        M_h = st.number_input("M (E^2)", min_value=4, value=16, step=1, key="M_helper")
        delta = st.number_input("delta (λ spacing)", min_value=0.1, value=0.5, step=0.1, format="%.2f", key="delta_helper")
        run_upa = st.button("Build & Plot UPA", use_container_width=True)

        st.subheader("Draw_Antarray_Structure (custom x,y)")
        M_d = st.number_input("M", min_value=2, value=16, step=1, key="M_draw")
        xs = st.text_input("x coords (comma-separated)", value="0,0.5,1.0,1.5, 0,0.5,1.0,1.5, 0,0.5,1.0,1.5, 0,0.5,1.0,1.5")
        ys = st.text_input("y coords (comma-separated)", value="0,0,0,0, 0.5,0.5,0.5,0.5, 1.0,1.0,1.0,1.0, 1.5,1.5,1.5,1.5")
        run_draw = st.button("Draw Structure", use_container_width=True)

    with right:
        if run_upa:
            try:
                aar = UniformArray2D(int(M_h), float(delta))
                fig, ax = plt.subplots()
                ax.plot(aar[0, :], aar[1, :], "o")
                ax.set_aspect("equal"); ax.grid(True)
                ax.set_xlabel("x"); ax.set_ylabel("y")
                ax.set_title(f"Uniform 2D Array: M={M_h}, delta={delta}")
                st.pyplot(fig)
            except Exception as e:
                st.error(f"Error: {e}")

        if run_draw:
            try:
                x_arr = np.array([float(v.strip()) for v in xs.split(",") if v.strip()])
                y_arr = np.array([float(v.strip()) for v in ys.split(",") if v.strip()])
                if x_arr.size != M_d or y_arr.size != M_d:
                    st.error("Length of x and y must equal M.")
                else:
                    fig, ax = plt.subplots()
                    ax.scatter(x_arr, y_arr)
                    ax.set_aspect("equal"); ax.grid(True)
                    ax.invert_yaxis()
                    ax.set_xlabel("x"); ax.set_ylabel("y")
                    ax.set_title(f"Structure of {int(M_d)}-element antenna array")
                    st.pyplot(fig)
            except Exception as e:
                st.error(f"Error: {e}")
