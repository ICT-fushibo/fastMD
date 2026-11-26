"""Fixed modality preserves upstream rescaling and can capture its derivative."""
import importlib.util
import unittest
import torch

from fastmd.models.sevennet import _FixedModalInput


@unittest.skipUnless(importlib.util.find_spec('sevenn'), 'optional SevenNet unavailable')
class FixedModalCaptureTest(unittest.TestCase):
    def case(self, device, modal, shifted=True, scaled=True):
        from sevenn.nn.scale import ModalWiseRescale
        from sevenn import _keys as key
        shift=[[1.,2.,3.],[-2.,-4.,-6.]] if shifted else [1.,2.,3.]
        scale=[[.5,1.,2.],[3.,4.,5.]] if scaled else [.5,1.,2.]
        module=ModalWiseRescale(shift,scale,use_modal_wise_shift=shifted,use_modal_wise_scale=scaled).to(device)
        module._is_batch_data=False
        fixed=_FixedModalInput(modal).to(device)
        self.assertEqual(fixed.index.shape, (1,))
        atom=torch.tensor([0,2,1,0],device=device)
        x=torch.tensor([[.1],[.3],[-.2],[.4]],device=device,requires_grad=True)
        def evaluate(index):
            data={key.MODAL_TYPE:index,key.ATOM_TYPE:atom,key.SCALED_ATOMIC_ENERGY:x}
            y=module(data)[key.ATOMIC_ENERGY]
            return y,torch.autograd.grad(y.sum(),x)[0]
        return key,fixed,x,atom,evaluate

    def test_scalar_and_broadcast_energy_and_gradient_are_exact(self):
        for modal in (0,1):
            for shifted,scaled in ((True,True),(True,False),(False,True)):
                key,fixed,_,_,evaluate=self.case('cpu',modal,shifted,scaled)
                expected=evaluate(torch.tensor(modal))
                actual=evaluate(fixed({})[key.MODAL_TYPE])
                for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=0,atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_upstream_modal_scale_and_gradient_capture_replay(self):
        for modal in (0,1):
            key,fixed,x,atom,evaluate=self.case('cuda',modal)
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):evaluate(fixed({})[key.MODAL_TYPE])
            torch.cuda.current_stream().wait_stream(stream)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):actual=evaluate(fixed({})[key.MODAL_TYPE])
            with torch.no_grad():x.add_(.25);atom.copy_(torch.tensor([2,1,0,2],device='cuda'))
            graph.replay();torch.cuda.synchronize()
            expected=evaluate(torch.tensor(modal,device='cuda'))
            for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=0,atol=0)


if __name__=='__main__':unittest.main()
