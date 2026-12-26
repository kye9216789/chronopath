from . import Problem


def rest_to_rest(nodes, joints, **options):
    nodes = tuple(nodes)
    if len(nodes) < 3 or type(joints) is not int or joints < 1:
        raise ValueError("expected at least three nodes and a positive joint count")
    kinds = ("stop",) + ("free",) * (len(nodes) - 2) + ("stop",)
    rows = tuple(
        (stage, right)
        for stage in range(len(nodes) - 1)
        for right in ((False, True, True) if stage < len(nodes) - 2 else (False, True))
        for _ in range(joints)
    )
    return Problem(nodes, kinds, rows, **options)


def joint_parameters(q_s, q_ss, v_max, a_max, *, xp):
    if (
        q_s.shape != q_ss.shape
        or q_s.ndim < 2
        or q_s.shape[-2] < 3
        or not q_s.shape[-1]
        or v_max.shape != q_s.shape[-1:]
        or a_max.shape != v_max.shape
    ):
        raise ValueError(
            "expected matching (..., nodes, joints) derivatives and (joints,) limits"
        )
    zero = xp.zeros_like(q_s)
    squared_speed_limit = zero + v_max * xp.abs(v_max)
    acceleration = zero + a_max
    velocity_rows = xp.stack(
        (zero, q_s * q_s, -squared_speed_limit, squared_speed_limit), -1
    )
    acceleration_rows = xp.stack((q_s, q_ss, -acceleration, acceleration), -1)
    stages = xp.concatenate(
        (
            acceleration_rows[..., :-1, :, :],
            acceleration_rows[..., 1:, :, :],
            velocity_rows[..., 1:, :, :],
        ),
        -2,
    )
    stop_velocity_width = 4 * q_s.shape[-1]
    return stages.reshape((*q_s.shape[:-2], -1))[..., :-stop_velocity_width]
