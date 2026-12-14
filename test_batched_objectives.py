import unittest
import torch
from torch.func import vmap,grad_and_value
from control import Config
from learning import Learning
from models import make_model

class BatchedObjectives(unittest.TestCase):
    def test_all_objectives_match_serial_values_and_gradients(self):
        torch.set_num_threads(2);torch.manual_seed(938)
        device="cuda" if torch.cuda.is_available() else "cpu"
        model=make_model("wisdm").to(device)
        p={k:v.detach().repeat((2,)+(1,)*v.ndim).requires_grad_() for k,v in model.named_parameters()}
        x=torch.randn(2,4,3,60,device=device);y=torch.tensor([[0,1,4,5],[2,3,4,0]],device=device)
        masks=torch.tensor([[1.,1.,1.,0.],[1.,1.,0.,0.]],device=device)
        counts=torch.tensor([[4.,2.,0.,0.,2.,1.],[0.,1.,2.,3.,4.,0.]],device=device)
        centers=torch.rand(2,6,256,device=device)
        for name in ["ce","fedlc","fedlf","fedacg"]:
            obj=Learning.__new__(Learning);obj.model=model;obj.classes=6;obj.loss_name=name
            obj.cfg=Config(loss_name=name);obj.class_weights=torch.ones(6,device=device)
            fn=grad_and_value(obj.loss)
            gs,vs=vmap(fn,in_dims=(0,0,0,0,0,0))(p,x,y,masks,counts,centers)
            for j in range(2):
                g,v=fn({k:t[j] for k,t in p.items()},x[j],y[j],masks[j],counts[j],centers[j])
                torch.testing.assert_close(vs[j],v,atol=3e-5,rtol=3e-4)
                for k in g:
                    self.assertTrue(torch.isfinite(gs[k][j]).all())
                    torch.testing.assert_close(gs[k][j],g[k],atol=3e-5,rtol=5e-3)

if __name__=="__main__":unittest.main()
