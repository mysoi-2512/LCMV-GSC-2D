import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import pinv

def _steering_vector(M, delta, theta_deg):
    """ULA steering vector a(theta) với phần tử i = 0..M-1."""
    i = np.arange(M)
    return np.exp(-1j * i * 2 * np.pi * delta * np.sin(np.deg2rad(theta_deg)))

def _null_space(A, rtol=1e-12):
    """
    Null-space (cơ sở trực giao) của ma trận A theo SVD.
    Trả về ma trận có các cột là véctơ cơ sở của Null(A).
    """
    # SVD: A = U S Vh
    U, S, Vh = np.linalg.svd(A, full_matrices=True)
    tol = rtol * S.max() if S.size > 0 else rtol
    num_null = np.sum(S <= tol)
    if num_null == 0:
        # Trả về ma trận (n x 0) nếu null-space rỗng
        return np.zeros((A.shape[1], 0), dtype=A.dtype)
    return Vh[-num_null:, :].conj().T  # (n x k)

def GSCBeamforming(M, N, theta, theta0, g, sv, nv, view):
    """
    GSC Beamforming using ULA (dịch từ MATLAB).
    
    Tham số:
      M:  số phần tử anten
      N:  số snapshot (mẫu thời gian)
      theta: 1D array các DoA (deg) gồm cả desired và interferers (d phần tử)
      theta0: 1D array DoA mong muốn (deg), dùng phần tử đầu tiên
      g: 1D array vector hệ số ràng buộc (cùng chiều dài với theta)
      sv: 1D array phương sai tín hiệu (cho từng mục trong theta)
      nv: phương sai nhiễu trắng
      view: 1 (vẽ) hoặc 0 (không vẽ)
    
    Trả về:
      e1: RMSE giữa |input desired| và |tín hiệu vào BF|
      e2: RMSE giữa |input desired| và |tín hiệu ra BF|
      wopt: vector trọng số tối ưu (M,)
    """
    # Ép kiểu numpy array
    theta = np.asarray(theta, dtype=float)
    theta0 = np.asarray(theta0, dtype=float)
    g = np.asarray(g, dtype=float)
    sv = np.asarray(sv, dtype=float)

    d = len(theta)
    delta = 0.5  # khoảng cách phần tử theo bước sóng

    # Khởi tạo
    C = np.zeros((M, 0), dtype=complex)     # Constraint matrix (M x d)
    Ucols = []                               # list các cột u (N,)
    Utotal = np.zeros((N, M), dtype=complex) # NxM
    Mx = np.zeros(N, dtype=float)            # hỗn hợp input + noise (biên độ thực)
    Rs = np.zeros((M, M), dtype=complex)     # ma trận tương quan tín hiệu
    nv1 = 1e-5 if nv == 0 else nv
    noise = np.sqrt(nv1) * np.random.randn(N)  # nhiễu thực
    Rn = nv1 * np.eye(M, dtype=complex)        # ma trận tương quan nhiễu

    # Tính steering vectors & các ma trận
    for jj in range(d):
        a = _steering_vector(M, delta, theta[jj])  # (M,)
        C = np.hstack([C, a.reshape(-1, 1)])       # ghép cột

        # N snapshot của jj-th signal tại phần tử tham chiếu (thực, như MATLAB)
        u = np.sqrt(sv[jj]) * np.random.randn(N)
        Ucols.append(u)

        # Hỗn hợp vào (tổng theo từng tín hiệu + noise tại phần tử tham chiếu)
        Mx += (u + noise)

        # Ảnh hưởng tại tất cả phần tử: outer(Nx1, 1xM) => NxM
        Utotal += np.outer(u + noise, a)

        # Cộng dồn ma trận tương quan tín hiệu
        Rs += np.outer(a, a.conj()) * sv[jj]

    # Ma trận tương quan tổng
    R = Rs + Rn

    # Không gian trực giao của C^H
    Ca = _null_space(C.conj().T)  # (M x (M - rank))

    # Thành phần trọng số cố định thỏa ràng buộc: wq = C (C^H C)^+ g
    wq = C @ pinv(C.conj().T @ C) @ g.reshape(-1, 1)   # (M x 1)
    wq = wq.flatten()

    # Thành phần điều chỉnh nằm trong Null(C^H):
    # wao = (Ca^H R Ca)^+ Ca^H R wq
    if Ca.shape[1] > 0:
        A = Ca.conj().T @ R @ Ca
        b = Ca.conj().T @ R @ wq
        wao = pinv(A) @ b                          # ((M-r) x 1)
        wao = wao.flatten()
        wopt = wq - Ca @ wao                       # (M,)
    else:
        # Không có không gian tự do (ràng buộc full-rank đến M) => chỉ còn wq
        wopt = wq

    # Beam-pattern
    r = 0.1  # độ phân giải góc (deg)
    th = np.arange(-90 + r, 90 + r, r)  # giống cách MATLAB tạo
    ag = np.empty_like(th, dtype=complex)
    for k, thk in enumerate(th):
        aa = _steering_vector(M, delta, thk)
        ag[k] = wopt.conj().T @ aa

    # Tín hiệu ra BF (1 x N) => (N,)
    y = (wopt.conj().T @ Utotal.T).flatten()

    # Xác định chỉ số kk tương ứng theta0(1) trong theta (robust với sai số số học)
    idx = np.argmin(np.abs(theta - theta0[0]))
    # U là ma trận (N x d) ghép từ Ucols
    U = np.column_stack(Ucols)  # (N x d)

    # RMSE
    e1 = np.sqrt(np.mean((np.abs(Mx) - np.abs(U[:, idx])) ** 2))
    e2 = np.sqrt(np.mean((np.abs(y) - np.abs(U[:, idx])) ** 2))

    # Vẽ nếu cần
    if view == 1:
        # Beam pattern (Cartesian)
        plt.figure()
        x_plot = np.arange(-(90 - r), 90 + r, r)  # khớp trục x như MATLAB
        plt.plot(x_plot, (np.abs(ag) ** 2))
        plt.xlabel('Angle [degree]')
        plt.ylabel('Beam pattern')
        plt.title(
            f'Beam pattern of GSC Beamformer. Number of antennas: {M}. '
            f'Signal variance: {sv}. Noise variance: {nv}'
        )
        plt.grid(True)

        # Beam pattern (Polar)
        plt.figure()
        ax = plt.subplot(111, projection='polar')
        ax.plot(np.deg2rad(x_plot), (np.abs(ag) ** 2))
        ax.set_title(
            f'Beam pattern of GSC Beamformer. Number of antennas: {M}. '
            f'Signal variance: {sv}. Noise variance: {nv}'
        )

        # Tín hiệu vào/ra
        plt.figure()
        plt.plot(np.abs(y), linestyle=':', label='Beamformer output')
        plt.plot(np.abs(U[:, idx]), linestyle='--', label='Desired signal')
        plt.plot(np.abs(Mx), linestyle='-', marker='.', label='Beamformer input')
        plt.xlabel('Time samples')
        plt.ylabel('Amplitude')
        plt.title(
            f'GSC Beamformer output. Number of antennas: {M}. '
            f'Signal variance: {sv}. Noise variance: {nv}'
        )
        plt.legend()
        plt.grid(True)
        plt.show()

    return e1, e2, wopt
