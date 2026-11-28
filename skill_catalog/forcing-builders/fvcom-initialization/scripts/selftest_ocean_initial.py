"""Numerical qualification values from the pinned marine JACKET_MCDOUGALL_2D operator."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ocean_initial import dens3, fixed_profile_reference, gravity


def test():
    # Pinned source gives 1028.2845 at standard pressure and 1050.3639 at 500 bar.
    rho=(1.+dens3(np.full(2,35.5),np.full(2,3.),np.array([0.,500.])))*1000.
    np.testing.assert_allclose(rho,[1028.28451179,1050.36391654],rtol=0,atol=.002)
    assert dens3(35.,27.,0.)<dens3(35.,2.,0.)<dens3(35.,2.,500.)
    assert dens3(34.,15.,250.)<dens3(36.,15.,250.)
    try:dens3(-1.,12.,200.)
    except ValueError:pass
    else:raise AssertionError("Negative salinity accepted")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "cast.csv"
        path.write_text("depth,temp,salt\n10,25,35.1\n110,15,35.2\n")
        spec = (path, "depth", "temp", "salt")
        sigma = np.array([[-.1, -.2], [-.6, -.8]], dtype="f4")
        h = np.array([100., 200.], dtype="f4")
        lat = np.array([10., 45.], dtype="f4")
        (temp, salt, rho), details = fixed_profile_reference(spec, sigma, h, lat)
        np.testing.assert_allclose(temp, [[25., 22.], [20., 15.]])
        np.testing.assert_allclose(salt, [[35.1, 35.13], [35.15, 35.2]])
        np.testing.assert_array_equal(rho, dens3(salt, temp, (-sigma*h)*gravity(lat)*1.025*.01))
        assert details["deep_endpoint_holds"] == 1 and details["shallow_endpoint_holds"] == 0
        path.write_text("depth,temp,salt\n10,22,35.1\n10,19,35.2\n")
        try:
            fixed_profile_reference(spec, sigma, h, lat)
        except ValueError:
            pass
        else:
            raise AssertionError("Repeated physical depth accepted")


if __name__=="__main__":
    test();print("Marine density dependence on potential T, practical S and positive gauge pressure passed.")
