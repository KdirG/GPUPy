"""Core linear algebra operations for GPUPy."""

from .utils import choose_backend, to_cpu_array


def matrix_multiply(A, B, use_gpu=False):
    """
    Multiply two 2D matrices A and B on CPU or GPU.

    Args:
        A: First matrix (m x k).
        B: Second matrix (k x n).
        use_gpu (bool): Whether to perform multiplication on GPU if available.

    Returns:
        numpy.ndarray: Product matrix (m x n).
    """
    xp = choose_backend(use_gpu)
    A_arr = xp.asarray(A)
    B_arr = xp.asarray(B)

    if A_arr.ndim != 2 or B_arr.ndim != 2:
        raise ValueError("Both inputs must be 2D matrices.")
    if A_arr.shape[1] != B_arr.shape[0]:
        raise ValueError(
            "Matrix dimensions are incompatible: "
            "The number of columns of A must be equal to the number of rows of B."
        )

    result = xp.dot(A_arr, B_arr)
    return to_cpu_array(result)
