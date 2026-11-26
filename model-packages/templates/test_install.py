import importlib
import subprocess
import sys

def test_lazy_import_without_fastmd():
    code="""
import sys, importlib.abc
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,*args):
        if fullname=='fastmd' or fullname.startswith('fastmd.'):
            raise AssertionError('Original FastMD import: '+fullname)
sys.meta_path.insert(0,Block())
import @IMPORT@ as fm
assert fm.FAMILY=='@FAMILY@'
assert 'torch' not in sys.modules
assert fm.DEFAULT_MODEL
"""
    subprocess.run([sys.executable,'-I','-c',code],check=True)

def test_one_family_registry():
    registry=importlib.import_module('@IMPORT@._runtime.models')
    assert [r.name for r in registry.MODELS]==['@FAMILY@']

def test_public_exports():
    module=importlib.import_module('@IMPORT@')
    assert {'load','calc','md','relax','neb','NEBOptimizer','InferenceConfig'}<=set(module.__all__)

def test_legacy_restart_wire_format(tmp_path):
    # A legacy NPZ fixture with the original stable marker, not written by the
    # extracted implementation. It must load and remain readable by FastMD.
    import numpy as np
    protocol=importlib.import_module('@IMPORT@._runtime.execution.md_protocol')
    for ensemble in ('nve','nvt_nhc'):
        path=tmp_path/(ensemble+'.npz')
        np.savez(path,format=np.array('fastmd.distributed.md/1'),ids=np.array([0]),numbers=np.array([3]),
                 masses=np.array([6.94]),positions=np.array([[1.,2.,3.]]),momenta=np.zeros((1,3)),
                 forces=np.array([[.1,.2,.3]],dtype=np.float32),potential_energy=np.array(-2.),
                 reference_energy=np.array(0.),cell=np.eye(3)*5,pbc=np.ones(3,dtype=bool),step=np.array(17),
                 parameters=np.array('{"ensemble":"'+ensemble+'"}'),temperature_K=np.array(300.),
                 nhc_eta=np.array([.1,.2,.3]),nhc_p_eta=np.array([.4,.5,.6]),offsets=np.array('{}'),engine=np.array('native'))
        data=protocol.read_restart(path)
        assert data.step==17 and data.parameters['ensemble']==ensemble
        output=tmp_path/(ensemble+'-out.npz');protocol.write_restart(output,data)
        with np.load(path) as before,np.load(output) as after:
            assert str(after['format'])=='fastmd.distributed.md/1'
            for key in ('ids','numbers','masses','positions','momenta','forces','potential_energy','cell','pbc','step'):
                np.testing.assert_array_equal(after[key],before[key])
            if ensemble=='nvt_nhc':
                np.testing.assert_array_equal(after['nhc_eta'],before['nhc_eta'])
                np.testing.assert_array_equal(after['nhc_p_eta'],before['nhc_p_eta'])
