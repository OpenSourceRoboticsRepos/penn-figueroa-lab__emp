# CLAUDE.md

Elastic Motion Policy (EMP, IROS 2025): adapts a dynamical-system motion policy learned from one
demonstration to a new start and goal pose. Python, CPU only, no training of networks.

## What is here

- `main.ipynb`: the example. It loads the demonstration (`robottasks_pos_ori`, task 1), loads the fitted
  policy `models/se3_model.pkl`, updates it to a new start and goal, and simulates it.
- `archive/`: older notebooks for position and orientation apart; they also fit the policy.
- `dependency.yaml`: six repositories with the real code (`sunan-sun/...`), placed under `src/`.
  - `src/se3_elastic`: Laplacian editing of the Gaussians (`elastic_pos_class.py`, `elastic_ori_class.py`).
  - `src/se3_lpvds`: the policy (`src/se3_class.py`); `src/lpvds` position (clustering in `src/damm`,
    P and A in `src/dsopt`), `src/quaternion_ds` orientation.
- `src/util`: copies that the notebook does not use (it imports `src/se3_lpvds/src/util`).

Upstream setup: `vcs import . < dependency.yaml`, then `pip install -r requirements.txt`
(the README has `-e`, which pip refuses). MOSEK needs a licence.

## Docker (replication files, not upstream)

- `Dockerfile`: Python 3.9 as in the saved notebook; dependencies at fixed commits (`docker/fetch_deps.sh`).
- `docker/free_solver.py`: sends all CVXPY problems to Clarabel when there is no MOSEK licence.
- `docker/run_notebook.py`: runs `main.ipynb` and compares it with its saved outputs, unchanged and with the
  quaternion signs of the demonstration aligned with the model.
- `docker/adaptation.py`: 50 new start and goal poses: convergence, stability conditions, shape, time.
- `docker/lasa_table1.py`: Table I of the paper (`--jobs 2` runs two processes).
- `docker/basis_dependence.py`: the orientation update with other, equally valid null-space bases.
- `docker/run_demo.sh`: a short version of the first three; prints `[demo] RESULT: PASS|FAIL`.

```bash
docker build -t emp .
docker run --rm emp
```

## Pitfalls

- The code tells a quaternion from its negative. The sign of the demonstration comes from `Rotation.mean()` and
  can be the opposite of the sign in the bundled model.
- If the orientation problem cannot be solved (for example no MOSEK licence), `quat_class.elasticUpdate` prints
  "Retrying orientation optimization", keeps the old matrices and returns `False`; the notebook goes on.
- `lpvds_class.sim` prints "Converged within max iteration" also when it stopped at the limit.
