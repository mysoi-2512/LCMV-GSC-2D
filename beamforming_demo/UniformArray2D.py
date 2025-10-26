import numpy as np
import matplotlib.pyplot as plt

def UniformArray2D(M, delta):
    """
    Tạo mảng đều 2D với M = E*E phần tử (E nguyên), khoảng cách giữa các phần tử = delta.
    Trả về aar dạng (3, M): [x; y; z], với z = 0.
    Đồng thời vẽ scatter các phần tử trên mặt phẳng (x, y).
    """
    E = int(np.sqrt(M))
    if E * E != M:
        raise ValueError("M phải là số chính phương (M = E*E).")

    # x hàng ngang: [0, delta, 2*delta, ..., (E-1)*delta] lặp lại E lần
    x_line = np.arange(E) * delta
    ax = np.tile(x_line, E)

    # y theo cột: [0..0, delta..delta, 2*delta..2*delta, ...]
    ay = np.repeat(np.arange(E) * delta, E)

    az = np.zeros(M)
    aar = np.vstack([ax, ay, az])  # (3, M)

    # Vẽ
    plt.figure()
    plt.plot(aar[0, :], aar[1, :], 'o')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.axis('equal')
    plt.grid(True)
    plt.title(f'Uniform 2D Array: E={E}, delta={delta}')
    plt.show()

    return aar
