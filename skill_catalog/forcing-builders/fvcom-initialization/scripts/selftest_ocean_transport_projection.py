import unittest

import numpy as np
from scipy import sparse

from ocean_transport_projection import constrained_current


class ClosedComponentTests(unittest.TestCase):
    def test_mobile_exchange_and_conflicting_fixed_face(self):
        ex=sparse.csr_matrix([[-1.,0.],[1.,-1.],[0.,1.]])
        u=np.array([1.,0.],dtype="f4")
        zeros=np.zeros(2,dtype="f4")
        blank=np.array([],dtype=int)
        args=(ex,sparse.csr_matrix(ex.shape),np.ones(2),np.ones(3),u,zeros,np.array([0.,.25,.75]),np.array([0]))
        x,_,report=constrained_current(*args,blank,blank,np.empty((0,2)))
        np.testing.assert_allclose(x,[1.,.75])
        self.assertFalse(report["compatibility"][0]["fixed_net_flux"])
        with self.assertRaisesRegex(ValueError,"crosses"):
            constrained_current(*args,np.array([0]),np.array([0]),np.array([[1.,0.]]))

    def test_two_compatible_offsets_and_wall_normal(self):
        # Node 0 is the prescribed perimeter. Only face 0 may transfer across it.
        # Nodes 1,2 and nodes 3,4 are separate adjustable water components.
        ex = sparse.csr_matrix([[-1.,0.,0.], [1.,-1.,0.], [0.,1.,0.],
                                [0.,0.,-1.], [0.,0.,1.]])
        ey = sparse.csr_matrix(ex.shape)
        u = np.array([2.,0.,0.],dtype="f4")
        v = np.array([0.,4.,0.],dtype="f4")
        target = np.array([0.,0.,0.,.5,1.5])
        new_u,new_v,report = constrained_current(
            ex,ey,np.ones(3),np.ones(5),u,v,target,np.array([0]),np.array([0]),
            np.array([1]),np.array([[0.,1.]]))
        np.testing.assert_array_equal(new_u,[2.,1.,.5])
        np.testing.assert_array_equal(new_v,[0.,0.,0.])
        self.assertEqual([r["uniform_storage_rate_offset_m_s"] for r in report["compatibility"]],[1.,-1.])
        self.assertEqual(report["projected"]["compatible_storage_error_m_s"]["max"],0.)
        self.assertEqual(report["projected"]["normal_solid_m_s"]["max"],0.)


if __name__=="__main__":
    unittest.main()
