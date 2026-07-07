import torch
import numpy as np

class KernelGaussian:
    def __init__(self, jitter, adaptive=False):
        self.jitter = jitter
        self.adaptive = adaptive
        
    def matrix(self, X, ls):
        K = self.cross(X, X, ls)
        if self.adaptive:
            for jitter in [1e-4, 1e-3, 1e-2, 1e-1]:
                Ijit = jitter * torch.eye(X.shape[0], dtype=K.dtype).to(K.device)
                K = K + Ijit
                try:
                    torch.linalg.cholesky(K)
                    return K
                except RuntimeError:
                    print(f"Increase Jitter, current: {jitter}")
        else:
            Ijit = self.jitter*torch.eye(X.shape[0], dtype=K.dtype).to(K.device)
            K = K + Ijit
        return K
        
    #X1: (N1, D), X2: (N2, D); ls: (D,) lengthscales    
    def cross(self, X1, X2, ls):
        # dist = torch.cdist(X1/ls, X2/ls, p=2.0)
        # K = torch.exp(-0.5*dist**2)
        # return K
        X1 = X1/ls
        X2 = X2/ls
        norm1 = torch.reshape(torch.sum(torch.square(X1), dim=1), [-1,1])
        norm2 = torch.reshape(torch.sum(torch.square(X2), dim=1), [1,-1])
        K = norm1 - 2.0*torch.matmul(X1,X2.T) + norm2
        K = torch.exp(-0.5*K)
        return K

    def cross_grad(self, X1, X2, ls):
        X1 = X1 / ls
        X2 = X2 / ls

        outer = (X1.unsqueeze(1) - X2.unsqueeze(0)) / ls
        norm1 = torch.reshape(torch.sum(torch.square(X1), dim=1), [-1, 1])
        norm2 = torch.reshape(torch.sum(torch.square(X2), dim=1), [1, -1])
        K = norm1 - 2.0 * torch.matmul(X1, X2.T) + norm2
        K = torch.exp(-0.5 * K)
        return -outer.squeeze(-1) * K
    
# class KernelARD:
#     def __init__(self, jitter):
#         self.jitter = jitter
        
#     def matrix(self, X, ls):
#         K = self.cross(X, X, ls)
#         Ijit = self.jitter*torch.eye(X.shape[0]).to(K.device)
#         K = K + Ijit
#         return K
        
        
#     def cross(self, X1, X2, ls):
#         ls_sqrt = torch.sqrt(ls)
#         X1 = X1/ls_sqrt
#         X2 = X2/ls_sqrt
#         norm1 = torch.reshape(torch.sum(torch.square(X1), dim=1), [-1,1])
#         norm2 = torch.reshape(torch.sum(torch.square(X2), dim=1), [1,-1])
#         K = norm1-2.0*torch.matmul(X1,X2.T) + norm2
#         #K = amp*torch.exp(-1.0*K)
#         K = torch.exp(-1.0*K)
#         return K


class KernelMatern52:
    def __init__(self, jitter, adaptive=False):
        self.jitter = jitter
        self.adaptive = adaptive
    def matrix(self, X, ls):
        K = self.cross(X, X, ls)
        if self.adaptive:
            for jitter in [1e-4, 1e-3, 1e-2, 1e-1]:
                Ijit = jitter * torch.eye(X.shape[0], dtype=K.dtype).to(K.device)
                K = K + Ijit
                try:
                    torch.linalg.cholesky(K)
                    return K
                except RuntimeError:
                    print(f"Increase Jitter, current: {jitter}")
        else:
            Ijit = self.jitter * torch.eye(X.shape[0], dtype=K.dtype).to(K.device)
            K = K + Ijit
        return K
        
        
    def cross(self, X1, X2, ls):
        ls_sqrt = torch.sqrt(ls)
        X1 = X1/ls_sqrt
        X2 = X2/ls_sqrt
        D = torch.cdist(X1, X2, p=2.0)
        K = (1 + np.sqrt(5.0)*D + 5.0/3.0*D**2)*torch.exp(-np.sqrt(5.0)*D)
        return K

    def cross_grad(self, X1, X2, ls):
        X1.requires_grad_(True)
        def grad_helper(X1_):
            return self.cross(X1_, X2, ls).sum(dim=0)

        tmp = torch.autograd.functional.jacobian(func=grad_helper, inputs=X1).squeeze(-1).T
        return tmp

