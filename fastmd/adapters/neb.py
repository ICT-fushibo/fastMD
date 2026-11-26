"""Private adapter copies used only by the NEB entry point."""
from copy import deepcopy


class NEBPrivateCopy:
    """A copied model owns no registrations in the source adapter's patch registry.

    NEB keeps the source adapter alive through the normal entry-point ownership
    mechanism. Copying its module and patch records must not acquire or release
    the source's registrations. The copied tensors disappear with this object.
    """

    @classmethod
    def from_adapter(cls, adapter):
        import torch

        result = cls.__new__(cls)
        memo = {id(adapter): result}
        seen = set()

        def keep_code(value):
            # Like Python functions, ScriptFunctions are executable code rather
            # than model state. PyTorch refuses to pickle them. Sharing these
            # code objects is safe; modules, parameters and buffers still copy.
            if id(value) in seen:
                return
            seen.add(id(value))
            if isinstance(value, torch.jit.ScriptFunction):
                memo[id(value)] = value
            elif isinstance(value, dict):
                for item in value.values():
                    keep_code(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    keep_code(item)
            elif not isinstance(value, (torch.Tensor, type)) and hasattr(value, '__dict__'):
                keep_code(vars(value))

        keep_code(adapter.__dict__)
        result.__dict__.update(deepcopy(adapter.__dict__, memo))
        return result

    def close(self):
        # Never revert the source's registered patches through a private copy.
        pass
