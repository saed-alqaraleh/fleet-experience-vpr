import sys,itertools,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from verify import segment
class ChainTest(unittest.TestCase):
    def test_exact_energy(self):
        rng=np.random.default_rng(42)
        for n in range(1,8):
            for _ in range(10):
                s=rng.integers(0,9,n)/4; tau=float(rng.integers(0,9))/4
                def energy(x):
                    x=np.asarray(x,dtype=bool)
                    return np.where(x,s,tau).sum()+.5*np.count_nonzero(x[1:]!=x[:-1])
                self.assertAlmostEqual(energy(segment(s,tau)),min(energy(x) for x in itertools.product([False,True],repeat=n)))
    def test_tie_rejects(self):
        self.assertFalse(segment([1,1,1],1).any())
if __name__=='__main__':unittest.main()
