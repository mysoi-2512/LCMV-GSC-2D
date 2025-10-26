import matplotlib.pyplot as plt

def draw_antarray_structure(M, x, y):
    """
    Draw the structure of an M-element antenna array.
    
    Parameters:
    M : int
        Number of antenna elements
    x, y : list or numpy array
        Coordinates of each element
    """
    plt.figure()
    plt.grid(True)
    plt.gca().invert_yaxis()   # tương đương với 'axis ij' trong MATLAB
    plt.axis('equal')

    plt.scatter(x, y, c='blue', s=50, marker='o')

    plt.title(f'Structure of {M}-element antenna array')
    plt.xlabel('Wavelength-normalized location (x-direction)')
    plt.ylabel('Wavelength-normalized location (y-direction)')
    plt.show()
