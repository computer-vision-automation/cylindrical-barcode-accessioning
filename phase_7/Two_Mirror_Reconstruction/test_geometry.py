"""Independent forward construction of specular points for a visible cylinder."""
import unittest
import numpy as np
from reconstruct import trace,angle,arc,parts

class Geometry(unittest.TestCase):
    def test_forward_inverse(self):
        g=dict(mirror_face_angle_deg_nominal_each=33.445,camera_position_mm_assumed=[0,200],
               tube_centre_position_mm_assumed=[0,0],tube_radius_mm=6.5,
               left_mirror_centre_mm_assumed=[-26,-15],right_mirror_centre_mm_assumed=[26,-15])
        for side,sign,degrees in [('left',-1,270),('right',1,90)]:
            t=np.array([sign*np.cos(np.radians(33.445)),np.sin(np.radians(33.445))])
            n=np.array([-t[1],t[0]])
            m=np.array(g[side+'_mirror_centre_mm_assumed'])
            q=np.array([sign*6.5,0])
            reflected_q=q-2*n*np.dot(q-m,n)
            c=np.array([0,200])
            p=c+(reflected_q-c)*np.dot(m-c,n)/np.dot(reflected_q-c,n)
            u=299*(.5+sign*np.dot(p-m,t)/30)
            result=trace(u,299+1,g,side)
            np.testing.assert_allclose(result['surface_xy_mm'],q,atol=1e-10)
            self.assertAlmostEqual(result['angle_deg'],degrees)
            self.assertIsNone(trace(0,300,g,side)['angle_deg'])
    def test_wrap(self):
        self.assertEqual(parts(arc(350,10)),[[0,10],[350,360]])
        self.assertEqual(angle([0,1]),0)

if __name__=='__main__': unittest.main()
