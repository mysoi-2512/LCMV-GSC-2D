"""
Run LCMV Beamforming simulation: .\.venv\Scripts\Activate.ps1; python LCMVBeamforming.py
"""
import numpy as np
import matplotlib.pyplot as plt


def lcmv_beamforming(M, N, theta, theta0, g, sv, nv, save_figs=True, show_figs=False):
    """
    LCMV Beamforming using ULA
    M: number of antenna elements
    N: number of snapshots
    theta: list or array of all DoAs [deg.]
    theta0: desired DoA [deg.]
    g: beamforming gain
    sv: list or array of signal variances (same length as theta)
    nv: white noise variance

    Returns: (wopt, ag, th, yy, U, Mx, e1, e2)
    """
    import time
    t0 = time.time()
    theta = np.asarray(theta)
    sv = np.asarray(sv)
    d = theta.size

    delta = 0.5  # inter-element spacing over wavelength

    U = []
    Utotal = np.zeros((N, M), dtype=np.complex128)
    Mx = np.zeros((N,), dtype=np.complex128)
    Rs = np.zeros((M, M), dtype=np.complex128)

    nv1 = nv if nv != 0 else 1e-5
    noise = np.sqrt(nv1) * np.random.randn(N)
    Rn = nv1 * np.eye(M, dtype=np.complex128)

    # Find steering vectors and correlation matrices
    for jj in range(d):
        a = [1+0j]
        for i in range(1, M):
            a.append(np.exp(-1j * i * 2 * np.pi * delta * np.sin(np.deg2rad(theta[jj]))))
        a = np.array(a, dtype=np.complex128)

        u = np.sqrt(sv[jj]) * np.random.randn(N)
        U.append(u)
        Mx += (u + noise)

        # uu is outer product: (N x 1) * (1 x M) => N x M
        uu = np.outer(u + noise, a)
        Utotal += uu

        Rs += np.outer(a, np.conj(a)) * sv[jj]

    # Total correlation matrix
    R = Rs + Rn

    # Steering vector for theta0
    a0 = [1+0j]
    for i in range(1, M):
        a0.append(np.exp(-1j * i * 2 * np.pi * delta * np.sin(np.deg2rad(theta0))))
    a0 = np.array(a0, dtype=np.complex128)

    # Optimum weight vector
    # Use pseudo-inverse to match MATLAB pinv
    R_pinv = np.linalg.pinv(R)
    wopt = (g * R_pinv @ a0) / (np.conj(a0).T @ R_pinv @ a0)

    # Plot beam-pattern
    r = 0.1
    th = np.arange(-90 + r, 90 + 1e-9, r)  # to match MATLAB grid
    ag = []
    for th_k in th:
        aa = [1+0j]
        for i in range(1, M):
            aa.append(np.exp(-1j * i * 2 * np.pi * delta * np.sin(np.deg2rad(th_k))))
        aa = np.array(aa, dtype=np.complex128)
        ag.append(np.conj(wopt).T @ aa)
    ag = np.array(ag)

    plt.figure()
    plt.plot(th, np.abs(ag) ** 2, 'b', linewidth=1.5)
    plt.xlabel('Angle [degree]')
    plt.ylabel('Beam pattern')
    plt.title(f'Beam pattern of LCMV Beamformer. Number of antennas: {M}. Signal variance: {sv}. Noise variance: {nv}')
    plt.grid()
    if save_figs:
        plt.savefig('beam_pattern.png', dpi=200)
    if show_figs:
        plt.show()
    else:
        plt.close()

    # Beamformer output
    y = np.conj(wopt).T @ Utotal.T
    yy = y

    # Find index of theta equal to theta0 (exact match)
    k = None
    try:
        k = list(theta).index(theta0)
    except ValueError:
        # pick closest
        k = int(np.argmin(np.abs(theta - theta0)))

    Umat = np.column_stack(U)
    e1 = np.sqrt(np.sum((np.abs(Mx) - np.abs(Umat[:, k])) ** 2) / N)
    e2 = np.sqrt(np.sum((np.abs(yy) - np.abs(Umat[:, k])) ** 2) / N)

    plt.figure()
    plt.plot(np.abs(yy), 'b', linewidth=1.5)
    plt.plot(np.abs(Umat[:, k]), 'g--', linewidth=2)
    plt.plot(np.abs(Mx), 'r.-', linewidth=1)
    plt.xlabel('Time samples')
    plt.ylabel('Amplitude')
    plt.title(f'LCMV Beamformer output. Number of antennas: {M}. Signal variance: {sv}. Noise variance: {nv}')
    plt.legend(['Beamformer output', 'Desired signal', 'Beamformer input'])
    plt.grid()
    if save_figs:
        plt.savefig('beamformer_output.png', dpi=200)
    if show_figs:
        plt.show()
    else:
        plt.close()

    t_elapsed = time.time() - t0
    print(f"Done. Time elapsed: {t_elapsed:.3f} s. Saved figures: beam_pattern.png, beamformer_output.png")

    return wopt, ag, th, yy, Umat, Mx, e1, e2


if __name__ == '__main__':
    # Example run that matches MATLAB example
    M = 8
    N = 200
    theta = [30, 0, -30]
    theta0 = 45
    g = 1
    sv = [1, 1, 1]
    nv = 0.1
    lcmv_beamforming(M, N, theta, theta0, g, sv, nv, save_figs=True, show_figs=False)
