import sys
import argparse
import math
import itertools
import numpy as np
import pandas as pd
import time

from estim_3d import (
    GoICP,
    GoICPScaled,
    TEASER,
    TEASER_NoShuf,
    TEASER_Scaled,
    CLIPPER,
    AlignCalc,
    AlignCalcNoAnchor,
    CliqueMatch,
)


def generate_points(n, md=10):
    pts = np.zeros((n, 3))
    pts[0] = np.random.uniform(-500, 500, 3)
    for i in range(1, n):
        pt = [0, 0, 0]
        while True:
            pt = np.random.uniform(-500, 500, 3)
            dist = np.apply_along_axis(lambda x: np.linalg.norm(x - pt), 1, pts[:i, :])
            if np.min(dist) > md:
                pts[i] = pt
                break
    return pts


def make_rotmat():
    v = np.random.normal(0, 1, 4)
    q = v / np.linalg.norm(v)
    q *= np.sign(q[0])
    q0, q1, q2, q3 = q

    R = [
        [2 * (q0**2 + q1**2) - 1, 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
        [2 * (q1 * q2 + q0 * q3), 2 * (q0**2 + q2**2) - 1, 2 * (q2 * q3 - q0 * q1)],
        [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 2 * (q0**2 + q3**2) - 1],
    ]
    R = np.array(R)
    return q, R


def rotmat_to_angles(rotmat):
    # https://learnopencv.com/rotation-matrix-to-euler-angles/
    sy = np.sqrt(rotmat[0, 0] * rotmat[0, 0] + rotmat[1, 0] * rotmat[1, 0])
    singular = sy < 1e-6

    if singular:
        roll = np.arctan2(-rotmat[1, 2], rotmat[1, 1])
        pitch = np.arctan2(-rotmat[2, 0], sy)
        yaw = 0
    else:
        roll = np.arctan2(rotmat[2, 1], rotmat[2, 2])
        pitch = np.arctan2(-rotmat[2, 0], sy)
        yaw = np.arctan2(rotmat[1, 0], rotmat[0, 0])

    return roll, pitch, yaw


def rigid_form(pts, rotmat, d):
    return np.matmul(pts, rotmat) + d


#####


def make_estims(d):
    result = dict()

    outlier_frac = (1 + d.num_extra) / (1 + d.num_K + d.num_extra)

    estim_objs = [
        GoICP(outlier_frac=outlier_frac),
        GoICPScaled(outlier_frac=outlier_frac),
        TEASER(noise_range=d.noise_add),
        TEASER_NoShuf(noise_range=d.noise_add),
        TEASER_Scaled(noise_range=d.noise_add),
        CLIPPER(delta=d.delta, epsilon=d.epsilon),
        AlignCalc(delta=d.delta, epsilon=d.epsilon),
        AlignCalcNoAnchor(delta=d.delta, epsilon=d.epsilon),
        CliqueMatch(delta=d.delta, epsilon=d.epsilon),
    ]

    for e in estim_objs:
        result[e.__estim_name__] = e
    return result


#####


def attempt(num_K, estims, num_extra=0, noise_range=1, delta=0.1, epsilon=0.1):
    k_pts = generate_points(num_K + num_extra)

    # randomly select R/T/S
    zoom = np.random.uniform(1 / 5.2, 5.2)
    qua, rotmat = make_rotmat()
    roll, pitch, yaw = rotmat_to_angles(rotmat)
    translation = np.random.uniform(-75, 75, 3)
    q_pts = rigid_form(k_pts[:num_K, :] * zoom, rotmat, translation)

    # add extra points
    if num_extra != 0:
        q_extra = generate_points(num_extra)
        q_pts = np.row_stack([q_pts, q_extra])

    # add noise
    q_pts = q_pts + noise_range * np.random.normal(0, 1, (len(q_pts), 3))
    k_pts = k_pts

    # mappings that require correspondence
    sol_teaser2 = estims["teaser-noshuf"](q_pts, k_pts, noise_range=noise_range)

    # shuffle the points
    np.random.shuffle(q_pts)
    np.random.shuffle(k_pts)

    # mappings that don't require correspondence
    sol_rts1 = estims["aligncalc"](q_pts, k_pts)
    sol_rts2 = estims["aligncalc-noanchor"](q_pts, k_pts)
    sol_clqm = estims["cliquematch"](q_pts, k_pts)
    sol_clipperp = estims["clipperp"](q_pts, k_pts, delta, epsilon)
    sol_teaser1 = estims["teaser"](q_pts, k_pts, noise_range=noise_range)
    sol_teaser3 = estims["teaser-scaled"](q_pts, k_pts, noise_range=noise_range, scale=zoom)
    sol_goicp1 = estims["goicp"](q_pts, k_pts)
    sol_goicp2 = estims["goicp-scaled"](q_pts, k_pts, scale=zoom)

    # add entries
    res = dict()
    res["num-points"] = num_K
    res["num-outliers"] = num_extra
    res["delta"] = delta
    res["epsilon"] = epsilon
    res["g-noise"] = noise_range
    res["zoom"] = zoom
    res["roll"] = roll
    res["pitch"] = pitch
    res["yaw"] = yaw
    res["dx"] = translation[0]
    res["dy"] = translation[1]
    res["dz"] = translation[2]

    res.update(sol_clipperp)
    res.update(sol_rts1)
    res.update(sol_rts2)
    res.update(sol_clqm)
    res.update(sol_teaser1)
    res.update(sol_teaser2)
    res.update(sol_teaser3)
    res.update(sol_goicp1)
    res.update(sol_goicp2)
    print(res, file=sys.stderr)
    return res


def main():
    parser = argparse.ArgumentParser(
        "rts-compare-csv", description="compare rts", add_help=True
    )
    parser.add_argument(
        "-n", "--simulations", default=5, type=int, help="number of simulations"
    )
    parser.add_argument(
        "-k", "--num-K", default=3, help="number of points that correspond", type=int
    )
    parser.add_argument(
        "-z",
        "--num-extra",
        default=0,
        help="additional points for randomness",
        type=int,
    )
    parser.add_argument(
        "-a", "--noise-add", default=0.01, help="add some gaussian noise", type=float
    )
    parser.add_argument(
        "--delta", default=0.1, help="delta tuning parameter", type=float
    )
    parser.add_argument(
        "--epsilon", default=0.1, help="epsilon tuning parameter", type=float
    )
    parser.add_argument(
        "-o", "--output-csv", default="./sample.csv", help="output csv file"
    )

    d = parser.parse_args()
    estims = make_estims(d)
    result = []
    i = 0
    while i < d.simulations:
        try:
            print(i, file=sys.stderr)
            r = attempt(d.num_K, estims, d.num_extra, d.noise_add, d.delta, d.epsilon)
            result.append(r)
        except Exception as e:
            print("attempt failure", i, e, file=sys.stderr)
        i += 1

    df = pd.DataFrame(result)
    cnames = list(sorted(df.columns))
    df = df[cnames]
    df.to_csv(d.output_csv, index=False, header=True)


if __name__ == "__main__":
    main()
