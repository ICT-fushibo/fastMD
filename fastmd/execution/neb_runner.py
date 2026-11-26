"""NEB specialization of the existing transactional replica graph runner."""
from types import SimpleNamespace

import torch

from .neb import BandFIRE
from .replica_batch import ReplicaUnionGraphBuilder, ReplicaWholeStepRunner
from .whole_step_cuda_graph import WholeStepGraphRunner


class NEBGraphRunner(ReplicaWholeStepRunner):
    def __init__(self, *, eager=False, **kwargs):
        self.eager = eager
        super().__init__(**kwargs)

    @staticmethod
    def _union_shape(builder, integrator):
        if not isinstance(builder, ReplicaUnionGraphBuilder) or not isinstance(integrator, BandFIRE):
            raise TypeError('NEB needs a replica union builder and a BandFIRE')
        if (builder.replicas, builder.replica_atoms) != (integrator.replicas, integrator.n_atoms):
            raise ValueError('NEB builder and optimizer dimensions differ')
        return builder.replicas, builder.replica_atoms

    def _evaluate(self, positions, *, rebuild_candidates, stress=False):
        # Initial evaluation in the base runner otherwise uses its FP32 mirror.
        return super()._evaluate(self.integrator.positions, rebuild_candidates=rebuild_candidates, stress=stress)

    def _capture(self):
        if self.eager:
            self.graph = SimpleNamespace(replay=self._window_body)
        else:
            super()._capture()

    def _health(self):
        return (self.integrator.data['phase'] == 3).to(torch.float64).expand(self.replicas)

    def settle(self, *, record=False, flags=None):
        # Capacity failure must be recovered before a bad provisional state is
        # interpreted. An actual non-finite model result is returned as failed.
        packed = tuple(self._window_record.tolist()) if flags is None else flags
        WholeStepGraphRunner.settle(self, record=record, flags=packed[:4])
