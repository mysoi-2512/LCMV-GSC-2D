import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import pinv

# ---- Helpers ---------------------------------------------------------------

def UniformArray2D(M, delta):
    """
    Trả về aar dạng (3, M): [x;y;z] cho ULA 2D E x E (E = sqrt(M)),
    khoảng cách giữa các phần tử theo bước sóng = delta, z=0.
    Phần tử đầu tiên tại gốc (0,0,0).
    """
    E = int(np.sqrt(M))
    if E * E != M:
        raise ValueError("M phải là số chính phương (E^2).")
    xs = np.arange(E) * delta
    ys = np.arange(E) * delta
    X, Y = np.meshgrid(xs, ys, indexing='xy')   # (E,E)
    x = X.ravel()
    y = Y.ravel()
    z = np.zeros_like(x)
    aar = np.vstack([x, y, z])  # (3, M)
    return aar

def _null_space(A, rtol=1e-12):
    """
    Null-space của ma trận A (theo SVD).
    Trả về ma trận (n x k) với các cột là cơ sở của Null(A).
    """
    U, S, Vh = np.linalg.svd(A, full_matrices=True)
    tol = rtol * (S.max() if S.size else 1.0)
    num_null = np.sum(S <= tol)
    if num_null == 0:
        return np.zeros((A.shape[1], 0), dtype=A.dtype)
    return Vh[-num_null:, :].conj().T

def _draw_antarray_structure(M, aar):
    """Vẽ nhanh vị trí anten từ aar (3,M)."""
    x, y = aar[0, :], aar[1, :]
    plt.figure()
    plt.grid(True)
    ax = plt.gca()
    ax.invert_yaxis()      # tương đương 'axis ij'
    ax.set_aspect('equal')
    plt.scatter(x, y, s=40)
    plt.title(f'Structure of {M}-element antenna array')
    plt.xlabel('Wavelength-normalized location (x-direction)')
    plt.ylabel('Wavelength-normalized location (y-direction)')
    plt.show()

# ---- Main ------------------------------------------------------------------

def GSCBeamforming2D(M, N, phi, phi0, theta, theta0, g, sv, nv, view):
    """
    GSC Beamforming 2D cho mảng tùy ý (ở đây là UPA E x E).
    
    Tham số:
      M: số phần tử anten (E^2)
      N: số snapshot
      phi: 1D array azimuth (deg) cho tất cả nguồn (desired + interferers)
      phi0: 1D array azimuth mong muốn (deg), dùng phần tử đầu
      theta: 1D array elevation (deg) cho tất cả nguồn
      theta0: 1D array elevation mong muốn (deg), không dùng trực tiếp trong code gốc
      g: 1D array hệ số ràng buộc (cùng chiều dài với phi/theta)
      sv: 1D array phương sai tín hiệu (cùng chiều dài với phi/theta)
      nv: phương sai nhiễu trắng
      view: 1 để vẽ, 0 để không vẽ

    Trả về:
      maxbeam = [maxa, maxe] (deg): vị trí peak lớn nhất (azimuth, elevation)
      mhbw: 3 dB beamwidth nhỏ nhất (deg, khoảng cách Euclid trên mặt phẳng (phi,theta))
      Mhbw: 3 dB beamwidth lớn nhất (deg)
      e1: RMSE giữa desired input và beamformer input (biên độ)
      e2: RMSE giữa desired input và beamformer output (biên độ)
      wopt: vector trọng số tối ưu (M,)
    """
    # Chuẩn hóa kiểu
    phi   = np.asarray(phi, dtype=float)
    phi0  = np.asarray(phi0, dtype=float)
    theta = np.asarray(theta, dtype=float)
    theta0 = np.asarray(theta0, dtype=float)
    g     = np.asarray(g, dtype=float)
    sv    = np.asarray(sv, dtype=float)

    d = len(phi)
    if not (len(theta) == d == len(g) == len(sv)):
        raise ValueError("phi, theta, g, sv phải cùng độ dài.")

    # Mảng đều 2D
    delta = 0.5
    aar = UniformArray2D(M, delta)  # (3, M), cột 0 = [0,0,0]

    # Khởi tạo
    C = np.zeros((M, 0), dtype=complex)      # Constraint matrix
    Ucols = []                                # (N,) cho mỗi nguồn
    Utotal = np.zeros((N, M), dtype=complex)
    Mx = np.zeros(N, dtype=float)
    Rs = np.zeros((M, M), dtype=complex)
    nv1 = 1e-5 if nv == 0 else nv
    noise = np.sqrt(nv1) * np.random.randn(N)     # nhiễu thực tại phần tử tham chiếu
    Rn = nv1 * np.eye(M, dtype=complex)

    # Tín hiệu & ma trận tương quan
    # omega = [-2π cos(phi) sin(theta); -2π sin(phi) sin(theta); -2π cos(theta)]
    for jj in range(d):
        ph = np.deg2rad(phi[jj])
        th = np.deg2rad(theta[jj])
        omega = np.array([
            -2 * np.pi * np.cos(ph) * np.sin(th),
            -2 * np.pi * np.sin(ph) * np.sin(th),
            -2 * np.pi * np.cos(th)
        ], dtype=float)  # (3,)

        # Steering vector a(omega) cho toàn bộ M phần tử
        # a_i = exp(j * aar[:, i]^T * omega)
        a = np.exp(1j * (aar.T @ omega))  # (M,)
        # Ép a[0] = 1 (vì aar[:,0] = 0 → tự nhiên là 1)
        # Ghép vào C
        C = np.hstack([C, a.reshape(-1, 1)])

        # Snapshots tại phần tử tham chiếu (thực)
        u = np.sqrt(sv[jj]) * np.random.randn(N)
        Ucols.append(u)

        # Hỗn hợp input + noise tại phần tử tham chiếu
        Mx += (u + noise)

        # Đóng góp tại toàn mảng
        Utotal += np.outer(u + noise, a)

        # Cộng dồn ma trận tương quan tín hiệu
        Rs += np.outer(a, a.conj()) * sv[jj]

    # Ma trận tương quan tổng
    R = Rs + Rn

    # Null-space của C^H
    Ca = _null_space(C.conj().T)  # (M x k)

    # Thành phần trọng số cố định thỏa ràng buộc: wq = C (C^H C)^+ g
    wq = (C @ pinv(C.conj().T @ C) @ g.reshape(-1, 1)).flatten()

    # Thành phần điều chỉnh (trong Null(C^H)):
    if Ca.shape[1] > 0:
        A = Ca.conj().T @ R @ Ca
        b = Ca.conj().T @ R @ wq
        wao = (pinv(A) @ b).flatten()
        wopt = wq - Ca @ wao
    else:
        wopt = wq

    # ---- Beam pattern quét 2D ------------------------------------------------
    r = 0.5   # độ phân giải azimuth (deg)
    s = 0.5   # độ phân giải elevation (deg)

    ph_grid = np.arange(-180 + r, 180 + r, r)  # như MATLAB: -180+r : r : 180
    th_grid = np.arange(0 + s, 90 + s, s)      # 0+s : s : 90
    BT = np.zeros((th_grid.size, ph_grid.size), dtype=float)  # (Nelev x Naz)

    # Tính |w^H a(omega)|^2 trên lưới (phi,theta)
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
            aa = np.exp(1j * (aar.T @ omega))  # (M,)
            val = wopt.conj().T @ aa
            BT[h, k] = np.abs(val) ** 2

    # ---- Peak và 3 dB beamwidth ----------------------------------------------
    MM = BT.max()
    idx_peak = np.argwhere(BT == MM)[0]  # lấy đỉnh đầu tiên
    hmax, kmax = idx_peak[0], idx_peak[1]
    maxa = ph_grid[kmax]
    maxe = th_grid[hmax]
    maxbeam = [float(maxa), float(maxe)]

    # 3 dB level (half power)
    half_val = MM / 2.0
    # Ngưỡng +/- epsilon quanh half_val giống 'find(BT>Mh-0.005 & BT<Mh+0.005)'
    eps = 0.005
    hbw_points = np.argwhere((BT > half_val - eps) & (BT < half_val + eps))
    ha = ph_grid[hbw_points[:, 1]]
    he = th_grid[hbw_points[:, 0]]

    # Khoảng cách Euclid trong (phi,theta) (đơn vị deg)
    if ha.size > 0:
        dists = np.linalg.norm(np.stack([ha - maxa, he - maxe], axis=1), axis=1)
        mhbw = float(np.min(dists))
        Mhbw = float(np.max(dists))
    else:
        mhbw = float('nan')
        Mhbw = float('nan')

    # ---- RMSE (dựa vào nguồn mong muốn đầu tiên) ------------------------------
    U = np.column_stack(Ucols)        # (N x d)
    # tìm k gần nhất với phi0[0]
    k_des = int(np.argmin(np.abs(phi - phi0[0])))
    y = (wopt.conj().T @ Utotal.T).flatten()  # (N,)
    e1 = float(np.sqrt(np.mean((np.abs(Mx) - np.abs(U[:, k_des])) ** 2)))
    e2 = float(np.sqrt(np.mean((np.abs(y)  - np.abs(U[:, k_des])) ** 2)))

    # ---- Vẽ -------------------------------------------------------------------
    if view == 1:
        _draw_antarray_structure(M, aar)

        # Mesh (surface)
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
        PH, TH = np.meshgrid(ph_grid, th_grid, indexing='xy')
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.plot_surface(PH, TH, BT, linewidth=0, antialiased=True)
        ax.set_xlabel('Azimuth angle [degree]')
        ax.set_ylabel('Elevation angle [degree]')
        ax.set_zlabel('Beam pattern')
        ax.set_title(
            f'Beam pattern of 2D-GSC Beamformer. Number of antennas: {M}. '
            f'Signal variance: {sv}. Noise variance: {nv}'
        )

        # Contour + điểm 3 dB và peak
        plt.figure()
        CS = plt.contour(PH, TH, BT)
        if ha.size > 0:
            plt.scatter(ha, he, s=10, marker='o')
        plt.scatter([maxa], [maxe], s=30, marker='x')
        plt.xlabel('Azimuth angle [degree]')
        plt.ylabel('Elevation angle [degree]')
        plt.title(
            f'Contour of beam pattern for 2D-GSC Beamformer. Number of antennas: {M}. '
            f'Signal variance: {sv}. Noise variance: {nv}'
        )
        plt.grid(True)

        # Tín hiệu vào/ra
        plt.figure()
        plt.plot(np.abs(y), label='Beamformer output')
        plt.plot(np.abs(U[:, k_des]), linestyle='--', label='Desired signal')
        plt.plot(np.abs(Mx), linestyle=':', label='Beamformer input')
        plt.xlabel('Time samples')
        plt.ylabel('Amplitude')
        plt.title(
            f'2D-GSC Beamformer output. Number of antennas: {M}. '
            f'Signal variance: {sv}. Noise variance: {nv}'
        )
        plt.legend()
        plt.grid(True)
        plt.show()

    return maxbeam, mhbw, Mhbw, e1, e2, wopt
