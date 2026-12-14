"""Restricted loading of project checkpoints with NumPy scalar loss metadata."""
import numpy as np
import torch

def load_checkpoint(path,**kwargs):
    allowed=[np._core.multiarray.scalar,np.dtype,np.dtypes.Float64DType,np.dtypes.Float32DType]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path,weights_only=True,**kwargs)
