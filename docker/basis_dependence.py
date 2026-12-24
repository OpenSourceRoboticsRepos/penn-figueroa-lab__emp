"""Does the orientation update depend on the basis that null_space() happens to return?

elastic_ori_class writes each covariance in null_space(Mu_k) (Eq. 13 of the paper) but
the means in null_space(q_att). Any rotation of a null-space basis is as valid as another.
Here start, goal and directions are those of the demonstration, so the ideal update changes nothing.
"""
import contextlib
import io
import sys

import adaptation as ad
import numpy as np
from scipy.linalg import null_space

from src.se3_elastic import elastic_ori_class as module


def update(p_in, q_in, dt, basis):
    module.null_space = basis
    se3 = ad.se3_class.load("models/se3_model.pkl")
    out = ad.adapt(se3, p_in, q_in, dt, p_in[0], p_in[-1], ad.R.identity())
    module.null_space = null_space
    new_q = out[2]
    index = np.linspace(0, len(q_in) - 1, len(new_q)).round().astype(int)
    away = [ad.angle(q, q_in[i]) for q, i in zip(new_q, index)]
    norms = [np.linalg.norm(a) for a in se3.ori_ds.A_ori]
    return ad.ori_path(new_q), np.degrees(np.max(away)), max(norms)


def main():
    rng = np.random.RandomState(0)

    def turned(vector):
        return null_space(vector) @ np.linalg.qr(rng.randn(3, 3))[0]

    p_in, q_in, dt = ad.load_demo()
    print(f"demonstration: rotation along the path {ad.ori_path(q_in):.2f} rad")
    print("basis        path [rad]  largest distance to the demonstration [deg]  largest |A_ori|")
    for name, basis in [("as is", null_space)] + [(f"random {i}", turned) for i in range(10)]:
        with contextlib.redirect_stdout(io.StringIO()):
            row = update(p_in, q_in, dt, basis)
        print("{:10s} {:9.2f} {:20.1f} {:32.2f}".format(name, *row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
