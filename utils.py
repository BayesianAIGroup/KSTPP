from typing import Tuple
import numpy as np
from numpy.polynomial.legendre import leggauss
import torch

# /home/odin/Zhe/KronckerSTPP/utils.py
"""
    Compute Gauss-Legendre nodes and weights for n points on interval [a, b],
    and return them as torch tensors on CPU.

    Parameters
    - n: number of points (n >= 1)
    - weights: needs weights or not
    - a, b: interval endpoints (a < b)
    
    Returns
    - nodes: shape (n,) torch.Tensor of abscissas in [a, b]
    - weights: shape (n,) torch.Tensor of quadrature weights for interval [a, b]
"""


def get_gauss_legendre_torch(n: int, a: float = None, b: float = None, weights = True):
    if not isinstance(n, int) or n < 1:
        raise ValueError("n must be an integer >= 1")
    if a is not None and b is not None:
        if not (a < b):
            raise ValueError("Require a < b")


    x, w = leggauss(n)
    if a is not None and b is not None:
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        x = x * half + mid
        w = w * half

    nodes = torch.as_tensor(x, dtype=torch.float32) 
    if weights:
        weights = torch.as_tensor(w, dtype=torch.float32)
        return nodes, weights
    else:
        return nodes



'''
get shifted Gauss-Legendre quadrature nodes and weights as torch tensors on GPU 
in internvals [a, b], a and b (N,) torch tensors on GPU
nodes: (Q,) torch tensor of quadrature nodes on [-1, 1]
weights: (Q,) torch tensor of quadrature weights on [-1, 1]
returns: (N, Q) torch tensors of shifted nodes and weights
'''
def gauss_legendre_shifted(nodes: torch.Tensor, weights: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    mid = 0.5 * (a + b)  # shape (N,)
    half = 0.5 * (b - a)  # shape (N,)
    nodes_shifted = nodes.view(1, -1) * half.view(-1, 1) + mid.view(-1, 1)  # shape (N, Q)
    weights_shifted = weights.view(1, -1) * half.view(-1, 1)  # shape (N, Q)
    return nodes_shifted, weights_shifted
    

'''
get quad nodes and weights for integral over [0, infty)
using the transformation t = x / (1 + x), x = t / (1 - t)
returns: nodes (Q, ), weights (Q, ) torch tensors 
'''
def get_quad_infty(n: int) -> Tuple[torch.Tensor, torch.Tensor]:
    u, w = leggauss(n)  # nodes & weights for [-1, 1]
    t = 0.5 * (u + 1)   # map to [0,1]
    w = 0.5 * w /(1-t)**2       # adjust weights for [0,1]
    t = t / (1 - t)  # map to [0,\infty)
    nodes = torch.as_tensor(t, dtype=torch.float32)
    weights = torch.as_tensor(w, dtype=torch.float32)
    return nodes, weights

def lower_tri_vec(A: torch.Tensor, include_diag: bool = True) -> torch.Tensor:
    """
    A: (..., n, n) tensor
    returns: (..., k) with k = n(n+1)/2 (or n(n-1)/2 if exclude diag)
    """
    n = A.size(-1)
    off = 0 if include_diag else -1
    r, c = torch.tril_indices(n, n, offset=off, device=A.device)
    return A[..., r, c]


import torch

def vec_to_lower_tri(vec: torch.Tensor, N: int) -> torch.Tensor:
    """
    vec: shape (..., K) with K = N*(N-1)//2
    returns: (..., N-1, N-1) lower-triangular (diag included)
    """
    n = N - 1
    assert vec.shape[-1] == n*(n+1)//2, "Wrong vector length for (N-1)x(N-1) tril."

    r, c = torch.tril_indices(n, n, offset=0, device=vec.device)
    out = torch.zeros(vec.shape[:-1] + (n, n), dtype=vec.dtype, device=vec.device)
    out[..., r, c] = vec
    return out


def get_orderd_difference(numbers: torch.Tensor) -> torch.Tensor:
    """
    Given a 1D tensor of numbers, return a 2D tensor of pairwise differences
    where the (i, j)-th entry is numbers[j] - numbers[i].

    Parameters
    - numbers: shape (N,) torch.Tensor

    Returns
    - N(N-1)/2, numbers[1]-numbers[0], ..., numbers[N-1]-numbers[N-2]: shape(N(N-1)/2,  ) torch.Tensor
    """
    N = numbers.shape[0]
    diffs = numbers.view(N,1) - numbers.view(1, N)
    return diffs[torch.tril(torch.ones(N, N), diagonal=-1).bool()]  # extract lower triangular part without diagonal
    



#Quick example (uncomment to run)
if __name__ == "__main__":
    nodes, weights = gauss_legendre(16, a=0.0, b=2.0)
    print("nodes:", nodes)
    print("weights:", weights)
    # compute integral of x^2 over [1, 5] using Gauss-Legendre quadrature
    n = 8
    nodes, weights = gauss_legendre(n, a=1.0, b=5.0)
    approx = (weights * nodes.pow(2)).sum().item()
    exact = (5.0**3 - 1.0**3) / 3.0
    print("approximation:", approx)
    print("exact:", exact)
    print("absolute error:", abs(approx - exact))