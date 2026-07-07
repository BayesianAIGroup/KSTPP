from KronSTPP_citibike import test_citibike
from KronSTPP_earthquake import test_earthquake
from KronSTPP_covid import test_covid
import click
import torch
from joblib import Parallel, delayed
import random
import numpy as np
torch.set_default_dtype(torch.float32)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)            # For single-GPU
    torch.cuda.manual_seed_all(seed)        # For multi-GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

def get_config(idx):
    all_configs = []
    for data_type in ["earthquake", "covid", "citibike"]:
        for seed in range(5):
            all_configs.append((data_type, seed))

    return all_configs[idx]

def run(idx):
    data_type, seed = get_config(idx)
    set_seed(seed)
    device = "cuda"

    if data_type == 'earthquake':
        test_earthquake(device, torch.float32, seed)
    elif data_type == 'covid':
        test_covid(device, torch.float32, jitter_h=1e-3, jitter_f=1e-6, Nquad_spatial=16,
                 Nquad_temporal=8, seed=seed)
    elif data_type == 'citibike':
        test_citibike(device, torch.float32, jitter_h=1e-3, jitter_f=1e-6, Nquad_spatial=12,
                 Nquad_temporal=8, seed=seed)


@click.command()
@click.option("--index", type=int, required=True, help="Which grid index to run.")
def main(index):
    run(index)

if __name__ == "__main__":
    main()
