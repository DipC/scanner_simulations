"""Python port of Argon_ST_xyz.m.

Ray-traces each detector's chief ray through the lens center, off a mirror
steered by three linear motors, onto a target plane. Returns the X and Z
coordinates of the hit points on that plane.
"""
import numpy as np


def argon_st_xyz(d, xm, ym, zm, xe, ye, ze, magnification,
                 target_plane=(0.0, 5.0, 0.0),
                 n_target_plane=(0.0, -1.0, 0.0),
                 mirror_center=(0.0, 0.0, 0.3611),
                 lens_center=(0.0, 0.0, 0.0757),
                 th_rotation_deg=43.5):
    """Compute where each detector's line of sight hits the target plane.

    Parameters
    ----------
    d : float
        Normal distance of the center of rotation from the mirror center.
    xm, ym, zm : array_like, shape (3, N)
        Coordinates of the ends of the three motor shafts at N time steps.
    xe, ye, ze : array_like, shape (Ne,)
        Coordinates of the detector elements.
    magnification : float
        Scale factor applied to detector positions to form ray directions.
    target_plane, n_target_plane, mirror_center, lens_center, th_rotation_deg
        Geometry. Defaults match the original MATLAB file.

    Returns
    -------
    X, Z : ndarray, shape (Ne, N)
        Coordinates of the hit points on the target plane.
    """
    xm, ym, zm = (np.atleast_2d(np.asarray(a, dtype=float)) for a in (xm, ym, zm))
    xe, ye, ze = (np.atleast_1d(np.asarray(a, dtype=float)).ravel() for a in (xe, ye, ze))

    target_plane = np.asarray(target_plane, dtype=float)
    n_target = np.asarray(n_target_plane, dtype=float)
    mirror_center = np.asarray(mirror_center, dtype=float)
    lens_center = np.asarray(lens_center, dtype=float)
    th = np.deg2rad(th_rotation_deg)

    # Two in-plane vectors of the mirror from the motor shaft ends -> (N, 3)
    p21 = np.stack([xm[1] - xm[0], ym[1] - ym[0], zm[1] - zm[0]], axis=1)
    p31 = np.stack([xm[2] - xm[0], ym[2] - ym[0], zm[2] - zm[0]], axis=1)

    # Mirror normal (unrotated)
    cp = np.cross(p21, p31)

    # Rotate about the x-axis by the mirror mount angle
    cpr = np.empty_like(cp)
    cpr[:, 0] = cp[:, 0]
    cpr[:, 1] = cp[:, 1] * np.cos(th) - cp[:, 2] * np.sin(th)
    cpr[:, 2] = cp[:, 1] * np.sin(th) + cp[:, 2] * np.cos(th)

    # Unit mirror normals, (N, 3)
    n_mirror = cpr / np.linalg.norm(cpr, axis=1, keepdims=True)

    # Ray directions from each detector through the lens center, (Ne, 3)
    ray_dir = -magnification * np.stack([xe, ye, ze], axis=1)

    # Distance from lens center to mirror along each ray, (Ne, N)
    num = n_mirror @ (mirror_center - lens_center) + d          # (N,)
    den = ray_dir @ n_mirror.T                                  # (Ne, N)
    d_lens_mirror = num[None, :] / den
    mirror_hit = lens_center + d_lens_mirror[..., None] * ray_dir[:, None, :]  # (Ne, N, 3)

    # Reflected ray directions, (Ne, N, 3)
    reflected = ray_dir[:, None, :] - 2.0 * den[..., None] * n_mirror[None, :, :]

    # Distance from mirror to target plane, (Ne, N)
    d_mirror_target = ((target_plane - mirror_hit) @ n_target) / (reflected @ n_target)
    target_hit = mirror_hit + d_mirror_target[..., None] * reflected

    return target_hit[..., 0], target_hit[..., 2]
