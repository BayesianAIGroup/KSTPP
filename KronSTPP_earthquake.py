import numpy as np
import torch
import random
import torch.nn as nn
from utils import *
from kernels import *
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.nn.functional import softplus
import pickle
import logging
import time
from torchvision.ops import MLP

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)            # For single-GPU
    torch.cuda.manual_seed_all(seed)        # For multi-GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)



#\lambda(t, x, y) = \sigma(h(x,y) + \sum_{n=1}^N I(t>=t_n) f(t-t_n, x-x_n, y - y_n))
class KronSTPP(nn.Module):
    # Initialize KronSTPP model
    # Parameters: Nquad_spatial: number of spatial quadrature points
    #             Nquad_temporal: number of temporal quadrature points
    #             time_horizon: the time horizon of the point process
    #             x_min, x_max, y_min, y_max: spatial domain boundaries 
    def __init__(self, time_horizon:float, x_min: float, x_max: float, y_min: float, y_max: float, sf_beta: float=1.0,
                 jitter = 1e-4, Nquad_spatial: int = 12, Nquad_temporal: int=8, nu: float=1e-6, lam: float=1e0,
                 seed=42):
        super().__init__()
        logging.basicConfig(filename=f'./logs/earthquake_{seed}.log', level=logging.INFO)
        self.seed = seed
        self.lam = lam
        self.nu = nu
        self.nu_inv = 1.0 / nu
        self.Nquad_spatial = Nquad_spatial
        self.Nquad_temporal = Nquad_temporal
        self.time_horizon = time_horizon #[0, T]
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.sf_beta = sf_beta # for softplus transformation; the larger, the more like ReLU
        nodes, weights = get_gauss_legendre_torch(Nquad_temporal)
        self.register_buffer('nodes_standard', nodes)
        self.register_buffer('weights_standard', weights)
        self.softplus = lambda x: softplus(x, beta=self.sf_beta)
        
        #for event time prediction
        self.Nt_pred = 32
        #use conditional means, i predict time conditional on t_next <= T
        #in other words, we compute E[t_next | t_next <= T] (the integration is on [tn, T])
        #otherwise, we just compute E[t_next] using quadrature on [0, infty) [tn, \infty]
        self.use_condtional = False #True seems to work much worse
        if self.use_condtional:
            n,w = get_gauss_legendre_torch(self.Nt_pred)   #on [-1, 1], need to transform later
        else:
            n,w = get_quad_infty(self.Nt_pred)
        self.register_buffer('nodes_time_pred', n)
        self.register_buffer('weights_time_pred', w)

        self.time_pred_nn = MLP(in_channels=self.Nt_pred * Nquad_temporal, hidden_channels=[self.Nt_pred * 2, 1],
                                dropout=0.0, activation_layer=torch.nn.ReLU)
        #inititial H and F values 
        self.H = nn.Parameter(torch.randn(self.Nquad_spatial, self.Nquad_spatial))
        gamma_1, w_x = get_gauss_legendre_torch(self.Nquad_spatial, self.x_min, self.x_max)
        gamma_2, w_y = get_gauss_legendre_torch(self.Nquad_spatial, self.y_min, self.y_max)
        #grid points for base rate h(x,y), and quad weights
        self.register_buffer('gamma_1', gamma_1)
        self.register_buffer('gamma_2', gamma_2)
        self.register_buffer('w_x', w_x)
        self.register_buffer('w_y', w_y)
        
        #size of F grid
        self.Nt = 32
        self.Nx = 32
        self.Ny = 32
        self.F = nn.Parameter(torch.randn(self.Nt, self.Nx, self.Ny)*0.1)
        #grid points for influence kernel f(delta_t, delta_x, delta_y)
        self.register_buffer('z0', torch.linspace(0, self.time_horizon, self.Nt))
        self.register_buffer('z1', torch.linspace(self.x_min - self.x_max, self.x_max - self.x_min, self.Nx))
        self.register_buffer('z2', torch.linspace(self.y_min - self.y_max, self.y_max - self.y_min, self.Ny))
        
        #kernel parameters (to be optimized) for base rate func h(x, y)
        self.register_buffer('jitter', torch.as_tensor(jitter, dtype=self.z0.dtype))
        self.kernel_h = KernelGaussian(1e-3)
        self.log_ls_h_unit = nn.Parameter( torch.tensor([np.log(0.2),  np.log(0.2)], dtype=self.z0.dtype) )  
        #kernel parameters (to be optimized) for influence kernel f(delta_t, delta_x, delta_y)
        self.kernel_f = KernelGaussian(1e-4)
        self.log_ls_f_unit = nn.Parameter(torch.tensor([np.log(0.2), np.log(0.2), np.log(0.2)], dtype=self.z0.dtype))
        #rescale kernel lengthscales according to the domain size
        self.delta_x_range = self.x_max - self.x_min
        self.delta_y_range = self.y_max - self.y_min
        self.register_buffer('log_ls_rescale_h', torch.tensor([np.log(self.delta_x_range), np.log(self.delta_y_range)], dtype=self.z0.dtype))
        self.register_buffer('log_ls_rescale_f', torch.tensor([np.log(self.time_horizon), np.log(2*self.delta_x_range), np.log(2*self.delta_y_range)], dtype=self.z0.dtype))

        with torch.no_grad():
            self.log_ls_h_unit.add_(1e-2 * torch.randn_like(self.log_ls_h_unit))
            self.log_ls_f_unit.add_(1e-2 * torch.randn_like(self.log_ls_f_unit))

    
    #true-ls = (b - a)*ls    
    @property
    def log_ls_h(self):
        #return self.log_ls_h_unit
        return self.log_ls_h_unit + self.log_ls_rescale_h
    
    @property
    def log_ls_f(self):
        #return self.log_ls_f_unit
        return self.log_ls_f_unit + self.log_ls_rescale_f


    def set_up_loader(self, event_seqs_processed: list, shuffle = True, batch_size: int = 64):
        loader = DataLoader(event_seqs_processed, batch_size=batch_size, collate_fn=lambda x:x, shuffle=shuffle)
        return loader
    
    
    #compute the log likelihood of a batch of event sequences given the current model
    #K_h: covariance matrix along each dim for base rate h(x, y)
    #K_f: covariance matrix along each dim for influence kernel f(delta_t, delta_x, delta_y)
    #returns: (N_seq,) log likelihood value for each sequence in the batch
    #note: lambda(t, x, y) = h(x, y) + \sum_{t_n< t} f(t-t_n, x-x_n, y-y_n)
    def log_likelihood(self, K_h, K_f, event_seq_batch):
        ll_batch = []
        k = 0
        for each_seq in event_seq_batch:
            seq = each_seq['seq'] #(N, 3)
            #print('seq %d start, size = %d'%(k, seq.shape[0]))
            
            qn_diff = each_seq['quad_node_event_diff']
            delta_t = qn_diff['t'].permute(0, 2, 1) #(N+1, Qt, N) --> (N+1, N, Qt)
            delta_x = qn_diff['x'].permute(1, 0) #(Q, N) --> (N, Q)
            delta_y = qn_diff['y'].permute(1, 0) #(Q, N) --> (N, Q)
            w_t = each_seq['w_t'] #(N+1, Qt)
            #int term: \int_{0}^T \lambda(t,x, y) dt dx dy = \sum_{n=0}^N \int_{t_n}^{t_{n+1}}\int_{a1}^{b1} \int_{a2}^{b2} \sigma(h(x,y) + \sum_{k=1}^N I(t>t_k) f(t-t_k, x-x_k, y - y_k)) dt dx dy
            f_vals = self.compute_f_grids(K_f, delta_t, delta_x, delta_y) #(N+1, N, Qt, Q, Q)
            f_vals = f_vals*(delta_t>0)[..., None, None] #filter out by I(t > t_k)
            lam_vals = self.softplus(f_vals.sum(1) + self.H) #(N+1, Qt, Q, Q)
            #int_term = torch.einsum('ni,j,k,nijk->n', w_t, self.w_x, self.w_y, lam_vals) #(N+1,) #could be too costly
            weighted = w_t[..., None, None]*self.w_x[None, None, ..., None]*self.w_y[None, None, None, ...]*lam_vals #(N+1, Qt, Q, Q)
            int_term = weighted.sum(dim=(1,2,3)) #(N+1, )

            #\sum_{n=1}^N log(\lam(t_n, x_n, y_n))
            event_self_diff = each_seq['event_self_diff']
            delta_t = event_self_diff['t'] #(N, N) pair-wise different between time points in the seq
            delta_x = event_self_diff['x'] #(N, N)
            delta_y = event_self_diff['y'] #(N, N)
            h_vals = self.compute_h(K_h, seq[:,1], seq[:, 2]) #(N,)
            f_vals = self.compute_f(K_f, delta_t, delta_x, delta_y) #(N, N)
            f_vals = torch.tril(f_vals, diagonal=-1) #remove diagonal and upper triagonal
            lam_vals = self.softplus(f_vals.sum(1) + h_vals) #(N, )
            ll = -int_term.sum() + torch.log(lam_vals).sum()
            ll_batch.append(ll)
            #print('seq %d done'%k)
            k += 1
            
        ll_batch = torch.stack(ll_batch)
        return ll_batch

    '''
    predict the next event time given the event sequence
    '''
    def predict_next_event(self, K_h, K_f, event_seq_batch):
        next_event_preds = []
        ground_truths = []
        for each_seq in event_seq_batch:
            seq = each_seq['seq'] #(N, 3)
            #compute expected event time for next event
            
            if self.use_condtional:
                delta_t_pred = each_seq['quad_node_t_pred_diff'].permute(0, 2, 1) #(Q_pred+1, Qt, N-1) -> (Q_pred+1, N-1, Qt)
                qn_diff = each_seq['quad_node_event_diff']
                delta_x = qn_diff['x'][:, 0:-1].permute(1, 0) #(Q, N-1) --> (N-1, Q)
                delta_y = qn_diff['y'][:, 0:-1].permute(1, 0) #(Q, N-1) --> (N-1, Q)
                w_t_pred = each_seq['w_t_pred'] #(Q_pred+1, Qt)
                f_vals = self.compute_f_grids(K_f, delta_t_pred, delta_x, delta_y) #(Q_pred+1, N-1,  Qt, Q, Q)
                lam_vals_ = self.softplus(f_vals.sum(1) + self.H) #(Q_pred+1, Q_t, Q, Q)
                weighted_ = w_t_pred[..., None, None]*self.w_x[None, None, ..., None]*self.w_y[None, None, None, ...]*lam_vals_ #(Q_pred+1, Q_t, Q, Q)
                Lam_vals = weighted_.sum(dim=(1,2,3)) #(Q_pred+1, )                
                survival_prob = torch.exp(-Lam_vals) #(Q_pred+1,)
                w = each_seq['quad_time_pred_w'] #(Q_pred,)
                Delta_max = each_seq['Delta_max']  
                expected_time = torch.sum( w * survival_prob[0:-1] - Delta_max * survival_prob[-1]) / (1.0 - survival_prob[-1] + 1e-15)  #(,)
                next_event_preds.append( seq[-2, 0] + expected_time ) #predict the last event
                
            else:
                delta_t_pred = each_seq['quad_node_t_pred_diff'].permute(2, 0, 3, 1) #(Q_pred, Qt, N-1, N-1) -> (N-1, Q_pred, N-1, Qt)
                qn_diff = each_seq['quad_node_event_diff']
                delta_x = qn_diff['x'][:, 0:-1].permute(1, 0) #(Q, N-1) --> (N-1, Q)
                delta_y = qn_diff['y'][:, 0:-1].permute(1, 0) #(Q, N-1) --> (N-1, Q)
                w_t_pred = each_seq['w_t_pred'] #(Q_pred, Qt)
                mask = torch.tril( torch.ones( (seq.shape[0]-1, seq.shape[0]-1), device=seq.device, dtype=seq.dtype) ) #(N-1, N-1) mask to filter out t_k > t_n when computing Lam(tau)
                f_vals = self.compute_f_grids(K_f, delta_t_pred, delta_x, delta_y) #(N-1, Q_pred, N-1,  Qt, Q, Q)
                f_vals = f_vals * mask[:, None, :, None, None, None]  #(N-1, Q_pred, N-1,  Qt, Q, Q)
                lam_vals_ = self.softplus(f_vals.sum(2) + self.H) #(N-1, Q_pred, Q_t, Q, Q)
                weighted_ = w_t_pred[..., None, None]*self.w_x[..., None]*self.w_y*lam_vals_ #(N-1, Q_pred, Q_t, Q, Q)
                Lam_vals = weighted_.sum(dim=(2,3,4)) #(N-1, Q_pred)                
                survival_prob = torch.exp(-Lam_vals) #(N-1, Q_pred)
                expected_time = torch.sum(self.weights_time_pred * survival_prob, 1)  #(N-1,)
                next_event_preds.append( seq[0:-1, 0] + expected_time ) #predict t2, ..., tN given t1,..., tN-1
                ground_truths.append( seq[1:, 0] )
        next_event_preds = torch.concat(next_event_preds)
        ground_truths = torch.concat(ground_truths)
        return next_event_preds, ground_truths

    def predict_next_event_st(self, K_h, K_f, event_seq_batch):
        next_event_preds = []
        ground_truths = []
        for each_seq in event_seq_batch:
            seq = each_seq['seq']  # (N, 3)
            # compute expected event time for next event

            # predict t
            delta_t_pred = each_seq['quad_node_t_pred_diff'].permute(2, 0, 3,
                                                                     1)  # (Q_pred, Qt, N-1, N-1) -> (N-1, Q_pred, N-1, Qt)
            qn_diff = each_seq['quad_node_event_diff']
            delta_x = qn_diff['x'][:, 0:-1].permute(1, 0)  # (Q, N-1) --> (N-1, Q)
            delta_y = qn_diff['y'][:, 0:-1].permute(1, 0)  # (Q, N-1) --> (N-1, Q)
            w_t_pred = each_seq['w_t_pred']  # (Q_pred, Qt)
            mask = torch.tril(torch.ones((seq.shape[0] - 1, seq.shape[0] - 1), device=seq.device,
                                         dtype=torch.float16))  # (N-1, N-1) mask to filter out t_k > t_n when computing Lam(tau)
            f_vals = self.compute_f_grids_eff(K_f, delta_t_pred, delta_x, delta_y)  # (N-1, Q_pred, N-1,  Qt, Q, Q)
            f_vals = (f_vals * mask[:, None, :, None, None, None]).sum(2).to(
                torch.float32)  # (N-1, Q_pred, N-1,  Qt, Q, Q)
            torch.cuda.empty_cache()
            lam_vals_ = self.softplus(f_vals + self.H)  # (N-1, Q_pred, Q_t, Q, Q)
            weighted_ = w_t_pred[..., None, None] * self.w_x[
                ..., None] * self.w_y * lam_vals_  # (N-1, Q_pred, Q_t, Q, Q)
            Lam_vals = weighted_.sum(dim=(3, 4))  # (N-1, Q_pred)
            survival_prob = torch.exp(-Lam_vals)  # (N-1, Q_pred)
            #expected_time = torch.sum(self.weights_time_pred * survival_prob, 1)  # (N-1,)
            N = survival_prob.shape[0]
            expected_time = torch.nn.functional.softplus(self.time_pred_nn(survival_prob.view(N, -1))).squeeze(-1)
            #next_event_preds.append(seq[0:-1, 0] + expected_time)  # predict t2, ..., tN given t1,..., tN-1
            #ground_truths.append( seq[1:, 0] )

            # predict s
            pred_seq = torch.cat([seq[0, 0].reshape(-1), seq[0:-1, 0] + expected_time], dim=0)
            delta_t = pred_seq[:, None] - seq[None, :, 0]# (N, N)
            #delta_t = seq[:, None, 0] - seq[None, :, 0]  # (N, N)
            delta_x = qn_diff['x'][:, :].permute(1, 0)  # (Q, N) --> (N, Q)
            delta_y = qn_diff['y'][:, :].permute(1, 0)  # (Q, N) --> (N, Q)
            # compute f values
            A0 = self.kernel_f.cross(delta_t.contiguous().view(-1, 1), self.z0.view(-1, 1),
                                     self.log_ls_f[0].exp())  # shape (size(delta_t), self.Nt)
            A1 = self.kernel_f.cross(delta_x.contiguous().view(-1, 1), self.z1.view(-1, 1),
                                     self.log_ls_f[1].exp())  # shape (N*Q, self.Nx)
            A2 = self.kernel_f.cross(delta_y.contiguous().view(-1, 1), self.z2.view(-1, 1),
                                     self.log_ls_f[2].exp())  # shape (N*Q, self.Ny)
            A0 = torch.linalg.solve(K_f[0], A0.T).T.reshape(delta_t.shape + (-1,))  # shape (n, N, self.Nt)
            A1 = torch.linalg.solve(K_f[1], A1.T).T.reshape(delta_x.shape + (-1,))  # shape (N, Q, self.Nx)
            A2 = torch.linalg.solve(K_f[2], A2.T).T.reshape(delta_y.shape + (-1,))  # shape (N, Q, self.Ny)
            C1 = torch.einsum('nkc,abc->nkab', A2, self.F)  # (N, Qy, Nt, Nx)
            C2 = torch.einsum('njb,nkab->njka', A1, C1)  # (N, Qx, Qy, Nt)
            f_vals = torch.einsum('ona,njka->onjk', A0, C2)  # (n, N, Qx, Qy)
            mask = torch.tril(torch.ones((seq.shape[0], seq.shape[0]), device=seq.device, dtype=seq.dtype), diagonal=-1) # N, N
            f_vals = f_vals * mask[:, :, None, None]
            lam_vals_ = self.softplus(f_vals.sum(1) + self.H)  # N, m, q
            normalizing_constant = torch.sum(self.w_x[:, None] * self.w_y * lam_vals_, dim=(1, 2))

            lam_vals_x = lam_vals_ * self.gamma_1[:, None]
            lam_vals_y = lam_vals_ * self.gamma_2[None, :]
            weighted_x = self.w_x[:, None] * self.w_y * lam_vals_x
            weighted_y = self.w_x[:, None] * self.w_y * lam_vals_y
            pred_x = torch.sum(weighted_x, dim=(1, 2)) / normalizing_constant
            pred_y = torch.sum(weighted_y, dim=(1, 2)) / normalizing_constant
            pred_seq_ = torch.stack([pred_seq, pred_x, pred_y], dim=1)
            next_event_preds.append(pred_seq_[1:, :].detach().cpu())  # predict t2, ..., tN given t1,..., tN-1
            ground_truths.append(seq[1:, :].detach().cpu())

        next_event_preds = torch.concat(next_event_preds, dim=0)
        ground_truths = torch.concat(ground_truths, dim=0)
        return next_event_preds, ground_truths

    def compute_f_grids_eff(self, K_f, delta_t: torch.Tensor, delta_x: torch.Tensor, delta_y: torch.Tensor):
        A0 = self.kernel_f.cross(delta_t.contiguous().view(-1, 1), self.z0.view(-1, 1),
                                 self.log_ls_f[0].exp())  # shape (size(delta_t), self.Nt)
        A1 = self.kernel_f.cross(delta_x.contiguous().view(-1, 1), self.z1.view(-1, 1),
                                 self.log_ls_f[1].exp())  # shape (N*Q, self.Nx)
        A2 = self.kernel_f.cross(delta_y.contiguous().view(-1, 1), self.z2.view(-1, 1),
                                 self.log_ls_f[2].exp())  # shape (N*Q, self.Ny)
        A0 = torch.linalg.solve(K_f[0], A0.T).T.reshape(delta_t.shape + (-1,)).to(torch.float16)  # shape (..., N, Qt, self.Nt)
        A1 = torch.linalg.solve(K_f[1], A1.T).T.reshape(delta_x.shape + (-1,)).to(torch.float16)  # shape (N, Q, self.Nx)
        A2 = torch.linalg.solve(K_f[2], A2.T).T.reshape(delta_y.shape + (-1,)).to(torch.float16)  # shape (N, Q, self.Ny)
        # 1) Contract F with A2 over c  ->  (n, k, a, b); A2: (N, Q, Ny) F: (Nt, Nx, Ny)
        C1 = torch.einsum('nkc,abc->nkab', A2, self.F.to(torch.float16))  # (N, Qy, Nt, Nx)
        # 2) Contract result with A1 over b, A1: (N, Qx, Nx) (N, Qy, Nt, Nx)
        C2 = torch.einsum('njb,nkab->njka', A1, C1)  # (N, Qx, Qy, Nt)
        # 3) Contract with A0 over a  ->  (..., n, i, j, k) #A0: (..., N, Qt, Nt), (N, Qx, Qy, Nt)
        f_vals = torch.einsum('...nia,njka->...nijk', A0, C2)  # (...N, Qt, Qx, Qy)
        #f_vals = (A0.unsqueeze(-2).unsqueeze(-2) * C2.unsqueeze(1)).sum(dim=-1)
        return f_vals

    def predict_t(self, each_seq):
        torch.cuda.empty_cache()
        K_h = [self.kernel_h.matrix(self.gamma_1.view(-1, 1), self.log_ls_h[0].exp()),
               self.kernel_h.matrix(self.gamma_2.view(-1, 1), self.log_ls_h[1].exp())]
        K_f = [self.kernel_f.matrix(self.z0.view(-1, 1), self.log_ls_f[0].exp()),
               self.kernel_f.matrix(self.z1.view(-1, 1), self.log_ls_f[1].exp()),
               self.kernel_f.matrix(self.z2.view(-1, 1), self.log_ls_f[2].exp())]
        seq = each_seq['seq']  # (N, 3)
        # compute expected event time for next event

        # predict t
        delta_t_pred = each_seq['quad_node_t_pred_diff'].permute(2, 0, 3,
                                                                 1)  # (Q_pred, Qt, N-1, N-1) -> (N-1, Q_pred, N-1, Qt) ---> M, Q_pred, Qt, M = (N-1)**2 / 2
        #qn_diff = each_seq['quad_node_event_diff']
        #delta_x = qn_diff['x'][:, 0:-1].permute(1, 0)  # (Q, N-1) --> (N-1, Q)
        #delta_y = qn_diff['y'][:, 0:-1].permute(1, 0)  # (Q, N-1) --> (N-1, Q)
        delta_x = seq[:, 1].reshape(-1, 1) - self.gamma_1.reshape(1, -1)
        delta_y = seq[:, 2].reshape(-1, 1) - self.gamma_2.reshape(1, -1)
        delta_x = delta_x[0:-1, :]
        delta_y = delta_y[0:-1, :]
        w_t_pred = each_seq['w_t_pred']  # (Q_pred, Qt)
        f_vals = self.compute_f_grids_eff(K_f, delta_t_pred, delta_x, delta_y)  # (N-1, Q_pred, N-1,  Qt, Q, Q) 300 * 64 * 300 * 8 * 16 * 16
        #if delta_t_pred.shape[0] < 300:
        mask = torch.tril(torch.ones((seq.shape[0] - 1, seq.shape[0] - 1), device=f_vals.device,
                                        dtype=torch.float16))  # (N-1, N-1) mask to filter out t_k > t_n when computing Lam(tau)
        f_vals = (f_vals * mask[:, None, :, None, None, None]).sum(2).to(torch.float32)  # (N-1, Q_pred, N-1,  Qt, Q, Q)
        torch.cuda.empty_cache()
        #H = self.compute_h_grid_large(K_h, self.gamma_1_pred, self.gamma_2_pred)
        H = self.H
        lam_vals_ = self.softplus(f_vals + H.to(f_vals.device)).cuda()  # (N-1, Q_pred, Q_t, Q, Q)
        weighted_ = w_t_pred[..., None, None] * self.w_x[
            ..., None] * self.w_y * lam_vals_  # (N-1, Q_pred, Q_t, Q, Q)
        Lam_vals = weighted_.sum(dim=(3, 4))  # (N-1, Q_pred)
        survival_prob = torch.exp(-Lam_vals)  # (N-1, Q_pred)
        #expected_time = torch.sum(self.weights_time_pred * survival_prob, 1)  # (N-1,)
        gt = seq[1:, 0] - seq[:-1, 0]
        #rmse_t = ((expected_time - gt) ** 2).mean().sqrt()
        return survival_prob, gt
    #compute the joint log probability of the model parameters and the data in the batch (stochastic estimate)
    #N_total: total number of sequences in the training data
    #batch_events: processed batch event data
    def neg_log_joint_prob(self, N_total, batch_events):
        K_h = [self.kernel_h.matrix(self.gamma_1.view(-1,1), self.log_ls_h[0].exp()),
               self.kernel_h.matrix(self.gamma_2.view(-1,1), self.log_ls_h[1].exp())]
        K_f = [self.kernel_f.matrix(self.z0.view(-1,1), self.log_ls_f[0].exp()),
               self.kernel_f.matrix(self.z1.view(-1,1), self.log_ls_f[1].exp()),
               self.kernel_f.matrix(self.z2.view(-1,1), self.log_ls_f[2].exp())]
        A1 = torch.linalg.solve(K_h[0], self.H)
        A2 = torch.linalg.solve(K_h[1], self.H.T)
        log_prior_H = -0.5*self.Nquad_spatial*(torch.logdet(K_h[0]) + torch.logdet(K_h[1])) - 0.5*torch.sum(A1*A2.T)  # log prior for H
        D = self.Nt*self.Nx*self.Ny
        r = [D/self.Nt, D/self.Nx, D/self.Ny]
        K_f_inv= [torch.linalg.inv(K_f[0]), torch.linalg.inv(K_f[1]), torch.linalg.inv(K_f[2])]
        T = torch.einsum('abc,kc->abk', self.F, K_f_inv[2])     # (a,b,k)   contract over c
        T = torch.einsum('abk,jb->ajk', T, K_f_inv[1])     # (a,j,k)   contract over b
        A_f = torch.einsum('ajk,ia->ijk', T, K_f_inv[0])   # (i,j,k)   contract over a
        log_prior_F = -0.5*sum([r[i]*torch.logdet(K_f[i]) for i in range(3)]) - 0.5*torch.sum(self.F*A_f)  # log prior for F
        
        log_lik = self.log_likelihood(K_h, K_f, batch_events).sum() 
        log_prior = log_prior_H + log_prior_F
        log_joint = log_prior + (N_total/len(batch_events))*log_lik
        return -log_joint
    
    #compute f values on grids
    #delta_t: (..., N, Qt), delta_x: (N, Q), delta_y: (N, Q)
    #returns: (..., N, Qt, Q, Q) f values
    def compute_f_grids(self, K_f, delta_t: torch.Tensor, delta_x: torch.Tensor, delta_y: torch.Tensor):
        #delta_t, delta_x, delta_y: (N,) event differences
        A0 = self.kernel_f.cross(delta_t.contiguous().view(-1,1), self.z0.view(-1,1), self.log_ls_f[0].exp())  # shape (size(delta_t), self.Nt)
        A1 = self.kernel_f.cross(delta_x.contiguous().view(-1,1), self.z1.view(-1,1), self.log_ls_f[1].exp())  # shape (N*Q, self.Nx)
        A2 = self.kernel_f.cross(delta_y.contiguous().view(-1,1), self.z2.view(-1,1), self.log_ls_f[2].exp())  # shape (N*Q, self.Ny)
        A0 = torch.linalg.solve(K_f[0], A0.T).T.reshape( delta_t.shape + (-1,) )  # shape (..., N, Qt, self.Nt)
        #A0 = self.safe_solve(K_f[0], A0.T).T.reshape( delta_t.shape + (-1,) )
        A1 = torch.linalg.solve(K_f[1], A1.T).T.reshape( delta_x.shape + (-1,) )  # shape (N, Q, self.Nx)
        #A1 = self.safe_solve(K_f[1], A1.T).T.reshape( delta_x.shape + (-1,) )
        A2 = torch.linalg.solve(K_f[2], A2.T).T.reshape( delta_y.shape + (-1,) )  # shape (N, Q, self.Ny)
        #A2 = self.safe_solve(K_f[2], A2.T).T.reshape( delta_y.shape + (-1,) )  # shape (N, Q, self.Ny)
        #f_vals = torch.einsum('...nia,njb,nkc,abc->...nijk', A0, A1, A2, self.F)  # shape (...N, Qt, Q, Q) --- cost too much memory, need to step by steps
        # 1) Contract F with A2 over c  ->  (n, k, a, b); A2: (N, Q, Ny) F: (Nt, Nx, Ny)
        C1 = torch.einsum('nkc,abc->nkab', A2, self.F) #(N, Qy, Nt, Nx)
        # 2) Contract result with A1 over b, A1: (N, Qx, Nx) (N, Qy, Nt, Nx)
        C2 = torch.einsum('njb,nkab->njka', A1, C1) # (N, Qx, Qy, Nt)
        # 3) Contract with A0 over a  ->  (..., n, i, j, k) #A0: (..., N, Qt, Nt), (N, Qx, Qy, Nt)
        f_vals = torch.einsum('...nia,njka->...nijk', A0, C2) #(...N, Qt, Qx, Qy)
        return f_vals
    
    #compute f values on scatterd points, inputs can be any shape, but expected to be of the same shape (at least broadcastable)
    #e.g., delta_t: (N,N), delta_x: (N, N), delta_y: (N,N)
    #returns: the same shape as the input    
    def compute_f(self, K_f, delta_t: torch.Tensor, delta_x: torch.Tensor, delta_y: torch.Tensor):
        #delta_t, delta_x, delta_y: (N,) event differences
        A0 = self.kernel_f.cross(delta_t.contiguous().view(-1,1), self.z0.view(-1,1), self.log_ls_f[0].exp())  # shape (size(delta_t), self.Nt)
        A1 = self.kernel_f.cross(delta_x.contiguous().view(-1,1), self.z1.view(-1,1), self.log_ls_f[1].exp())  # shape (size(delta_x), self.Nx)
        A2 = self.kernel_f.cross(delta_y.contiguous().view(-1,1), self.z2.view(-1,1), self.log_ls_f[2].exp())  # shape (size(delta_y), self.Ny)
        A0 = torch.linalg.solve(K_f[0], A0.T).T.reshape( delta_t.shape + (-1,) )  # shape (..., self.Nt)
        #A0 = self.safe_solve(K_f[0], A0.T).T.reshape( delta_t.shape + (-1,) )  # shape (..., self.Nt)
        A1 = torch.linalg.solve(K_f[1], A1.T).T.reshape( delta_x.shape + (-1,) )  # shape (..., self.Nx)
        #A1 = self.safe_solve(K_f[1], A1.T).T.reshape( delta_x.shape + (-1,) )  # shape (..., self.Nx)
        A2 = torch.linalg.solve(K_f[2], A2.T).T.reshape( delta_y.shape + (-1,) )  # shape (..., self.Ny)
        #A2 = self.safe_solve(K_f[2], A2.T).T.reshape( delta_y.shape + (-1,) )  # shape (..., self.Ny)
        
        #f_vals = torch.einsum('...i,...j,...k,ijk->...', A0, A1, A2, self.F)  # shape (...) -- too costly
        # A0: (..., I), A1: (..., J), A2: (..., K), F: (I, J, K)
        G = torch.einsum('ijk,...k->...ij', self.F, A2)   # (..., I, J)
        H = torch.einsum('...ij,...j->...i', G, A1)       # (..., I)
        f_vals = torch.einsum('...i,...i->...', H, A0)    # (...,)  final

        
        return f_vals
    
    #compute h values on scatter points
    #x, y: (N,) event locations
    def compute_h(self, K_h, x: torch.Tensor, y: torch.Tensor):
        A1 = self.kernel_h.cross(x.contiguous().view(-1,1), self.gamma_1.view(-1,1), self.log_ls_h[0].exp())  # shape (N, Nquad_spatial)
        A2 = self.kernel_h.cross(y.contiguous().view(-1,1), self.gamma_2.view(-1,1), self.log_ls_h[1].exp())  # shape (N, Nquad_spatial)
        A1 = torch.linalg.solve(K_h[0], A1.T).T  # shape (N, Nquad_spatial)
        A2 = torch.linalg.solve(K_h[1], A2.T).T  # shape (N, Nquad_spatial)
        #A1 = self.safe_solve(K_h[0], A1.T).T  # shape (N, Nquad_spatial)
        #A2 = self.safe_solve(K_h[1], A2.T).T  # shape (N, Nquad_spatial)
        #h_vals = torch.einsum('ni,nj,ij->n', A1, A2, self.H)  # shape (N,) #memory costly
        # A1: (N, I), A2: (N, J), H: (I, J)
        V = A2 @ self.H.T          # (N, I)  ← compute H @ A2_n for each n
        h_vals = (A1 * V).sum(-1)  # (N,)    ← dot(A1_n, v_n)

        return h_vals
    
    #each test seq: compute average ll per event
    #then compute average of per-event ll in the test/val dataset
    def get_average_ll(self, loader:DataLoader, need_time_pred: bool=False):
        total_ll = 0.0
        total_events = 0
        total_seq = 0
        if need_time_pred:
            next_event_preds_all = []
            next_events_gt_all = [] 
        K_h = [self.kernel_h.matrix(self.gamma_1.view(-1,1), self.log_ls_h[0].exp()),
               self.kernel_h.matrix(self.gamma_2.view(-1,1), self.log_ls_h[1].exp())]
        K_f = [self.kernel_f.matrix(self.z0.view(-1,1), self.log_ls_f[0].exp()),
               self.kernel_f.matrix(self.z1.view(-1,1), self.log_ls_f[1].exp()),
               self.kernel_f.matrix(self.z2.view(-1,1), self.log_ls_f[2].exp())]
        for batch_events in loader:
            log_lik = self.log_likelihood(K_h, K_f, batch_events)  # shape (batch_size,)
            seq_sizes = torch.tensor([each_seq['seq'].shape[0] for each_seq in batch_events], device=log_lik.device, dtype=log_lik.dtype)
            #total_ll += (log_lik/seq_sizes).sum() #sum of average ll per event 
            #total_seq += len(batch_events)
            total_ll += log_lik.sum()
            #total_events += sum(seq_sizes)
            total_events += seq_sizes.sum()
            if need_time_pred:
                next_preds, next_gt = self.predict_next_event_st(K_h, K_f, batch_events)
                next_event_preds_all.append(next_preds)
                next_events_gt_all.append(next_gt)

        #average_ll = total_ll/total_seq
        average_ll = total_ll / total_events
        if need_time_pred:
            next_event_preds_all = torch.concat(next_event_preds_all, dim=0)
            next_events_gt_all = torch.concat(next_events_gt_all, dim=0)
            rmse_t = torch.sqrt( ((next_event_preds_all[:, 0] - next_events_gt_all[:, 0])**2).mean() ).item()
            distance = torch.sqrt(((next_event_preds_all[:, 1] - next_events_gt_all[:, 1]) ** 2) +
                        ((next_event_preds_all[:, 2] - next_events_gt_all[:, 2]) ** 2)).mean().item()
            return average_ll, rmse_t, distance
        return average_ll

    def weight_loss(self, event_seq_batch):
        rmse_total = 0.0
        for each_seq in event_seq_batch:
            with torch.no_grad():
                survival_prob, gt = self.predict_t(each_seq)

            N = survival_prob.shape[0]
            expected_time = torch.nn.functional.softplus(self.time_pred_nn(survival_prob.reshape(N, -1))).squeeze(-1)
            rmse_t = ((expected_time - gt) ** 2).mean().sqrt()
            rmse_total += rmse_t
        return rmse_total

    def run(self, train_seq: list, val_seq: list, test_seq: list, batch_size: int, num_epochs: int = 500, lr: float = 0.01):
        train_seq_processed = self.process_event_data(train_seq, needs_time_pred=True)
        val_seq_processed = self.process_event_data(val_seq, needs_time_pred=True)
        test_seq_processed = self.process_event_data(test_seq, needs_time_pred=True)
        N_total = len(train_seq)
        train_loader = self.set_up_loader(train_seq_processed, shuffle=True, batch_size=16)
        val_loader = self.set_up_loader(val_seq_processed, shuffle=True, batch_size=batch_size)
        test_loader = self.set_up_loader(test_seq_processed, shuffle=False, batch_size=batch_size)
        best_dist, best_t = 1e10, 1e10
        best_dist_val, best_t_val = 1e10, 1e10
        best_dist_test_val, best_t_test_val = 1e10, 1e10
        best_val_ll, best_test_ll = -1e10, -1e10
        optimizer = Adam(self.parameters(), lr=lr)
        w_optimizer = torch.optim.Adam(self.time_pred_nn.parameters(), lr=lr)
        for epoch in range(num_epochs):
            self.train()
            running_loss = 0.0
            num_batches = 0
            start_time = time.time()
            for batch_events in train_loader:
                optimizer.zero_grad()
                loss = self.neg_log_joint_prob(N_total, batch_events)
                loss.backward()
                optimizer.step()
                running_loss += loss.detach().item()
                num_batches  += 1

            for batch_events in train_loader:
                w_optimizer.zero_grad()
                rmse_t = self.weight_loss(batch_events)
                rmse_t.backward()
                w_optimizer.step()
            run_time = time.time() - start_time
            self.eval()
            with torch.no_grad():
                val_ll, val_rmse_t, val_distance = self.get_average_ll(val_loader, need_time_pred=True)
                test_ll, test_rmse_t, test_distance = self.get_average_ll(test_loader, need_time_pred=True)
            avg_train_loss = running_loss / max(1, num_batches)
            if test_rmse_t < best_t:
                best_t = test_rmse_t
                torch.save(self.state_dict(), f'./checkpoints/earthquake_t_{self.seed}.pth')
            if test_distance < best_dist:
                best_dist = test_distance
                torch.save(self.state_dict(), f'./checkpoints/earthquake_distance_{self.seed}.pth')
            if val_rmse_t < best_t_val:
                best_t_val = val_rmse_t
                best_t_test_val = test_rmse_t
            if val_distance < best_dist_val:
                best_dist_val = val_distance
                best_dist_test_val = test_distance
            if val_ll > best_val_ll:
                best_val_ll = val_ll
                best_test_ll = test_ll
                torch.save(self.state_dict(), f'./checkpoints/earthquake_ll_{self.seed}.pth')
            print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {avg_train_loss:.4f}, Test Avg LL: {test_ll:.4f}, Time: {run_time:.2f}s", flush=True)
            print(f"Test RMSE time: {test_rmse_t:.4f}")
            print(f"Test distance: {test_distance:.4f}")
            print(f"Best distance: {best_dist:.4f}, Best time: {best_t:.4f}")
            print(f"Wrt VAL: Best distance {best_dist_test_val:.4f}, Best time: {best_t_test_val:.4f}, "
                  f"Best LL: {best_test_ll:.4}")
            logging.info(
                f"Epoch {epoch + 1}/{num_epochs}, Train Loss: {avg_train_loss:.4f}, Test Avg LL: {test_ll:.4f}, Time: {run_time:.2f}s")
            logging.info(f"Test RMSE time: {test_rmse_t:.4f}")
            logging.info(f"Test distance: {test_distance:.4f}")
            logging.info(f"Best distance: {best_dist:.4f}, Best time: {best_t:.4f}")
            logging.info(f"Wrt VAL: Best distance {best_dist_test_val:.4f}, Best time: {best_t_test_val:.4f}, "
                  f"Best LL: {best_test_ll:.4}")
        
    
    #preprocess the event data for training, validation and testing
    #event sequences: list of sequences, each sequence is a tensor of shape (num_events, 3) with columns (t, x, y)    
    #pre-compute quad nodes and weights for integration term and log-lambda terms in LL computation
    def process_event_data(self, event_sequences, needs_time_pred: bool=False):
        # event_sequences: list of sequences, each sequence is a tensor of shape (num_events, 3) with columns (time, x, y)
        processed_events = []
        for seq in event_sequences:
            ts = seq[:, 0] #(N,)
            xs = seq[:, 1] #(N, )
            ys = seq[:, 2] #(N, )

            #construct (N+1, Qt, 1) quad nodes for time
            # prepend 0 and append self.time_horizon to the time vector (preserve device & dtype)
            ts_aug = torch.cat([
                torch.tensor([0.0], device=seq.device, dtype=seq.dtype),
                ts,
                torch.tensor([self.time_horizon], device=seq.device, dtype=seq.dtype)
            ])
            t_quad_n, t_quad_w = gauss_legendre_shifted(self.nodes_standard, self.weights_standard, ts_aug[0:-1], ts_aug[1:]) #(N+1, Qt)
            t_diff = t_quad_n.unsqueeze(-1) - ts #(N+1, Qt, N), each quad node - every event timestamp
            x_diff = self.gamma_1.view(-1, 1) - xs #(Q, N), each quad node - each event x
            y_diff = self.gamma_2.view(-1, 1) - ys #(Q, N), each quad node - each event y
            quad_node_event_diff = {'t': t_diff, 'x': x_diff, 'y': y_diff} #used to compute intgration term

            t_diff_event = ts.view(-1, 1) - ts #(N, N)
            x_diff_event = xs.view(-1, 1) - xs #(N, N)
            y_diff_event = ys.view(-1, 1) - ys #(N, N)
            event_self_diff = {'t': t_diff_event, 'x': x_diff_event, 'y': y_diff_event} #used to compute log-lam terms
            
            processed_events.append({'seq': seq, 'quad_node_event_diff': quad_node_event_diff, 'w_t': t_quad_w, 'event_self_diff': event_self_diff})

            if needs_time_pred:
                '''
                Lam(\tau) = \int_0^\tau \int_{x_min}^{x_max} \int_{y_min}^{y_max} \lambda(t_N + u, x, y) du dx dy
                \lambda_(t, x, y) = \sigma(h(x, y) + \sum_{n=1}^N f(t - t_n, x - x_n, y - y_n))
                E[t_N+1] = \int_0^\infty P(t_N+1 > t_N + \tau) d\tau = \int_0^\infty exp(-Lam(\tau)) d\tau
                '''
                ts = ts[0:-1]  #exclude the last event time for prediction
                if self.use_condtional:
                    '''
                    E[tau | tau <= Delta_max] = ( \int_0^{Delta_max} S(\tau) d \tau  - Deta_max * S(Delta_max) ) / (1 - S(Delta_max))
                    where Delta_max = T - t_{N}
                    
                    S(\tau) =  exp(-\int_0^\tau \lambda(u + t_N) du ) 
                
                    '''
                    Delta_max = (self.time_horizon - ts[-1]).unsqueeze(0)  #T - t_{N-1} (1,)
                    #outer level quad nodes and weights to integrate tau on [0, Delta_max]
                    nodes_time_pred, weights_time_pred = gauss_legendre_shifted(self.nodes_time_pred, self.weights_time_pred, torch.zeros_like(Delta_max), Delta_max) #(1, Q_pred)
                    
                    nodes_aug = torch.concat((nodes_time_pred, Delta_max.unsqueeze(-1)), -1).squeeze(0)  #( Q_pred+1,) #the last is to compute S(Delta_max)
                    nodes_time_pred = nodes_time_pred.squeeze(0) #(Q_pred,)
                    weights_time_pred = weights_time_pred.squeeze(0) #(Q_pred,)
                    
                    t_quad_n_pred, t_quad_w_pred = gauss_legendre_shifted(self.nodes_standard, self.weights_standard, torch.zeros_like(nodes_aug), nodes_aug)  # (Q_pred + 1, Qt)
                    t_diff = t_quad_n_pred.unsqueeze(-1) + ts[-1] - ts  # (Q_pred, Qt, N-1)
                    processed_events[-1]['quad_node_t_pred_diff'] = t_diff
                    processed_events[-1]['w_t_pred'] = t_quad_w_pred #(Q_pred+1, Qt) #inner integration to compute Lam(tau)
                    processed_events[-1]['quad_time_pred_w'] =  weights_time_pred #(Q_pred,) #used in outer integration, \int_0^tau exp(-Lam(tau)) dtau
                    processed_events[-1]['Delta_max'] = Delta_max.squeeze(0)  #() a number
                else:
                    t_quad_n_pred, t_quad_w_pred = gauss_legendre_shifted(self.nodes_standard, self.weights_standard, torch.zeros_like(self.nodes_time_pred), self.nodes_time_pred) #(Q_pred, Q_t)
                    t_diff = t_quad_n_pred[..., None, None] + ts[..., None] - ts  #(Q_pred, Q_t, N-1, N-1), each quad node + each-timestamp - each-timestamp
                    processed_events[-1]['quad_node_t_pred_diff'] = t_diff
                    processed_events[-1]['w_t_pred'] = t_quad_w_pred #(Q_pred, Q_t)
                    #processed_events[-1]['mask4t_pred'] = torch.tril( torch.ones( (ts.shape[0], ts.shape[0]), device=seq.device, dtype=seq.dtype) )  #(N-1, N-1) mask to filter out t_k > t_n when computing Lam(tau)
        return processed_events


def test_earthquake(device, dtype, seed):
    with open('./dataset/Earthquake/data_train.pkl', 'rb') as f:
        train_obj = pickle.load(f) 
        train_data =[torch.tensor(obj, dtype=dtype, device=device) for obj in train_obj]
    with open('./dataset/Earthquake/data_test.pkl', 'rb') as f:
        test_obj = pickle.load(f)
        test_data = [torch.tensor(obj, dtype=dtype, device=device) for obj in test_obj]
    with open('./dataset/Earthquake/data_val.pkl', 'rb') as f:
        val_obj = pickle.load(f)
        val_data = [torch.tensor(obj, dtype=dtype, device=device) for obj in val_obj]
    T = 30 #https://arxiv.org/pdf/2305.12403, page 11
    all = torch.cat(train_data + test_data + val_data, dim=0)
    x_min = all[:, 1].min().item()
    x_max = all[:, 1].max().item()
    y_min = all[:, 2].min().item()
    y_max = all[:, 2].max().item()

    model = KronSTPP(T, x_min, x_max, y_min, y_max, seed=seed).to(device)
    model.run(train_data, val_data, test_data, 64, 5000, 1e-2)

if __name__ == '__main__':
    torch.set_default_dtype(torch.float32)  # MPS-friendly (no float64)
    #device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    device = 'cuda'
    #device = 'cpu'
    test_earthquake(device, torch.float32, 0)
