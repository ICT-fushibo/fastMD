"""Memory growth must preserve dimensions that already fit the measured band."""
import unittest
from fastmd.interfaces.neb import grow_band_capacity
from fastmd.execution.whole_step_cuda_graph import FixedCapacityOverflow

class BandCapacityTest(unittest.TestCase):
    def test_triplet_overflow_does_not_double_pair_storage(self):
        u,t=grow_band_capacity(31744,598016,FixedCapacityOverflow(62000,598017),line=True,replicas=11)
        self.assertEqual(u,31744)
        self.assertGreater(t,598017)
        self.assertLess(t,598016*1.3)

    def test_pair_overflow_preserves_triplet_storage(self):
        u,t=grow_band_capacity(31744,598016,FixedCapacityOverflow(64000,500000),line=True,replicas=11)
        self.assertGreater(u,32000)
        self.assertLess(u,31744*1.1)
        self.assertEqual(t,598016)

    def test_unknown_overflow_is_explicit(self):
        with self.assertRaisesRegex(RuntimeError,'saturated dimension'):
            grow_band_capacity(1000,2000,FixedCapacityOverflow(10,20),line=True,replicas=3)

if __name__=='__main__':unittest.main()
