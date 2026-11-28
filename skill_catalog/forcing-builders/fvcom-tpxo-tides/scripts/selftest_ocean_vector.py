"""Check vector astronomy against independent exact per-location synthesis, including quadrature."""

import numpy as np

from build_fvcom_tides import reconstruct_utide
from ocean_vector_tides import astronomical_signal


def test():
    clock=(np.datetime64("2025-09-04T00:00:00","s").astype("int64")+np.arange(26)*3600)
    lat=np.array([17.451,20.174,20.197,23.843])
    names=["M2","S2","K1","O1"]
    c=np.array([[.26+.42j,.12+.02j,.18+.33j,.5-.03j],[.01+.1j,.13j,-.016,.01+.14j],
                [.03+.05j,.02,.01+.5j,.3+.06j],[.05,.09+.05j,.04j,.02+.06j]])
    for coeff in (c,c*1j,c*2):
        sampled,error=astronomical_signal(coeff,names,lat,clock)
        exact=reconstruct_utide(coeff,names,clock.astype("datetime64[s]"),lat)
        assert error<1e-6 and np.max(abs(exact.T-sampled))<1e-6
    along,_=astronomical_signal(c,names,lat,clock);opposite,_=astronomical_signal(-c,names,lat,clock)
    assert np.array_equal(along,-opposite)


if __name__=="__main__":
    test();print("Depth-mean vector phase, scale and nodal astronomy checks passed.")
