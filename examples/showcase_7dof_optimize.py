import argparse
import json
from pathlib import Path
from time import perf_counter

import chronopath as cp
import chronopath.toppra as ta
import numpy as np
import torch
from chronopath import clock, resident, rnea
from chronopath.nurbs import DynamicNurbsPath
from chronopath.robot import Joint, Link, RobotModel
from chronopath.toppra.constraint import (
    JointAccelerationConstraint,
    JointVelocityConstraint,
)

LENGTHS = [0.12, 0.30, 0.105, 0.265, 0.09, 0.11, 0.085]
MASSES = [3.6, 3.1, 2.4, 2.0, 1.2, 0.8, 0.45]
AXES = np.eye(3)[[2, 1, 0, 1, 0, 1, 2]]
BASE = [0, 0, 0]
RADIUS = 0.045
CENTER = [0.79, 0, 0.03]
SPHERE = 0.135
SPEED = [2, 2, 2.2, 2.2, 2.6, 2.8, 3]
TORQUE = [75, 90, 45, 42, 16, 13, 7]
ACCEL = [18, 18, 24, 24, 35, 35, 40]
MU = 0.0001
NODES = tuple(np.linspace(0, 1, 65))
KNOTS = [0] * 4 + [0.25, 0.5, 0.75] + [1] * 4
WEIGHTS = [1, 1.1, 0.9, 1.2, 0.95, 1.05, 1]
CONTROLS = [
    [-0.85, -0.375, 0, 0.75, 0, -0.4, -0.2],
    [-1.05, -0.65, 0.35, 1.0, 0.3, -0.7, -0.45],
    [-0.3, -1.45, -0.25, 0.45, -0.3, 0.5, 0.2],
    [0, -1.2, 0.3, 1.35, 0.5, -0.9, 0],
    [0.35, -1.35, 0, 0.45, -0.4, 0.25, -0.3],
    [1.05, -0.75, -0.3, 1.15, 0.3, -0.7, 0.5],
    [0.85, -0.375, 0, 0.75, 0, -0.4, 0.2],
]


def arm():
    links = [Link("base", 0, np.zeros(3), np.zeros((3, 3)))]
    joints = []
    for i, (length, mass, axis) in enumerate(zip(LENGTHS, MASSES, AXES, strict=True)):
        transverse = mass * (3 * RADIUS**2 + length**2) / 12
        inertia = np.diag([mass * RADIUS**2 / 2, transverse, transverse])
        name = f"link{i}"
        offset = [LENGTHS[i - 1], 0, 0] if i else BASE
        joints.append(
            Joint(f"joint{i}", links[-1].name, name, "revolute", offset, axis=axis)
        )
        links.append(Link(name, mass, [length / 2, 0, 0], inertia))
    return RobotModel(tuple(links), tuple(joints))


def geometry(robot, q):
    points = []
    for joint in robot.joints:
        rotation, position = rnea.forward_kinematics(robot, q, joint.child)
        points.append(position)
    tip = position + rotation[..., 0] * LENGTHS[-1]
    starts = torch.stack(points, dim=-2)
    vectors = torch.stack(points[1:] + [tip], dim=-2) - starts
    offsets = q.new_tensor(CENTER) - starts
    t = (
        (offsets * vectors).sum(-1, keepdim=True)
        / vectors.square().sum(-1, keepdim=True)
    ).clamp(0, 1)
    clearance = (
        torch.linalg.vector_norm(offsets - t * vectors, dim=-1) - SPHERE - RADIUS
    )
    return torch.stack(points + [tip], dim=-2), clearance.amin()


def solve(robot, controls, grid):
    path = DynamicNurbsPath(
        grid.new_tensor(KNOTS), 3, controls, grid.new_tensor(WEIGHTS)
    )
    q, v, a = path.jets(grid, 2)
    effort = rnea.torque_coefficients(robot, q, v, a)
    speed = grid.new_tensor(SPEED) * 0.95
    torque = grid.new_tensor(TORQUE) * 0.95
    accel = grid.new_tensor(ACCEL) * 0.95
    linear = tuple(
        torch.cat(pair, -1)
        for pair in zip(effort, (v, a, torch.zeros_like(a)), strict=True)
    )
    bound = torch.cat((torque, accel))
    result = resident.retime(
        NODES,
        velocity=(v, -speed, speed),
        linear=(*linear, -bound, bound),
        backend=grid.device.type,
        mu=MU,
    )
    if not result.feasible.item():
        raise RuntimeError("retiming failed")
    _, clearance = geometry(robot, q)
    loss = result.duration + 100 * torch.relu(0.065 - clearance) ** 2
    return path, result, loss


@torch.no_grad()
def measure(robot, grid, path, result, step, loss):
    times = (
        torch.linspace(0, 1, 60, device=grid.device, dtype=grid.dtype) * result.duration
    )
    sample_clock = clock.evaluate(grid, result.profile, times)
    state = result.evaluate(path, grid, times)
    if not state.valid.all():
        raise RuntimeError("invalid time samples")
    n = grid.numel()
    x = result.profile[:n]
    u = result.profile[n:-1, None]
    fraction = torch.linspace(0, 1, 17, device=grid.device, dtype=grid.dtype)
    s = torch.lerp(grid[:-1, None], grid[1:, None], fraction)
    speed2 = torch.lerp(x[:-1, None], x[1:, None], fraction).flatten()[:, None]
    q, v, a = path.jets(s.flatten(), 2)
    qd = torch.cat([state.q_dot, v * speed2.sqrt()])
    qdd = torch.cat([state.q_ddot, a * speed2 + v * u.expand_as(s).flatten()[:, None]])
    positions = torch.cat([state.q, q])
    tau = rnea.rnea(robot, positions, qd, qdd)
    joints, clearance = geometry(robot, positions)
    speed = (qd.abs() / grid.new_tensor(SPEED)).amax()
    torque = (tau.abs() / grid.new_tensor(TORQUE)).amax()
    accel = (qdd.abs() / grid.new_tensor(ACCEL)).amax()
    print(
        step,
        result.duration.item(),
        clearance.item(),
        speed.item(),
        torque.item(),
        accel.item(),
        flush=True,
    )
    if not (
        positions.abs().amax() <= np.pi
        and clearance > 0
        and speed <= 1
        and torque <= 1
        and accel <= 1
    ):
        raise RuntimeError(f"invalid trajectory at step {step}")
    torch.testing.assert_close(
        state.q[[0, -1]], grid.new_tensor(CONTROLS)[[0, -1]], rtol=0, atol=0
    )
    if step % 2:
        return None
    arrays = {
        "t": times,
        "s": sample_clock.s,
        "sDot": sample_clock.w,
        "q": state.q,
        "qd": state.q_dot,
        "qdd": state.q_ddot,
        "tau": tau[:60],
        "jointPositions3d": joints[:60],
    }
    values = {key: value.tolist() for key, value in arrays.items()}
    samples = [{key: data[i] for key, data in values.items()} for i in range(60)]
    return {
        "step": step,
        "controlPoints": path.ctrlpts.tolist(),
        "totalTimeSec": result.duration.item(),
        "loss": loss.item(),
        "eePath3d": joints[:60, -1].tolist(),
        "samples": samples,
        "minClearanceM": clearance.item(),
        "maxVelRatio": speed.item(),
        "maxTorqueRatio": torque.item(),
        "maxAccelRatio": accel.item(),
    }


def optimize(device):
    robot = arm()
    initial = torch.tensor(CONTROLS, dtype=torch.float64, device=device)
    grid = initial.new_tensor(NODES)
    interior = initial[1:-1].clone().requires_grad_()
    optimizer = torch.optim.Adam([interior], lr=0.022)
    direct = torch.lerp(initial[0], initial[-1], grid[:, None])
    _, direct_clearance = geometry(robot, direct)
    if direct_clearance >= 0:
        raise RuntimeError("straight path should intersect the obstacle")
    frames = []
    elapsed = 0
    for step in range(51):
        optimizer.zero_grad()
        controls = torch.cat([initial[:1], interior, initial[-1:]])
        start = perf_counter()
        path, result, loss = solve(robot, controls, grid)
        elapsed += perf_counter() - start
        frame = measure(robot, grid, path, result, step, loss)
        if frame is not None:
            frames.append(frame)
        if step < 50:
            loss.backward()
            if not torch.isfinite(interior.grad).all():
                raise RuntimeError("nonfinite gradient")
            optimizer.step()
    if frames[-1]["totalTimeSec"] > 0.9 * frames[0]["totalTimeSec"]:
        raise RuntimeError("less than 10% travel-time reduction")
    meta = {
        "schemaVersion": "1.0",
        "robotName": "ChronoPath serial 7R",
        "dof": 7,
        "upAxis": "Z",
        "jointNames": [j.name for j in robot.joints],
        "qMin": [-np.pi] * 7,
        "qMax": [np.pi] * 7,
        "vMax": SPEED,
        "aMax": ACCEL,
        "tauMax": TORQUE,
        "qStart": CONTROLS[0],
        "qGoal": CONTROLS[-1],
        "computeSource": f"PyTorch {device} FP64 + ChronoPath resident.retime",
        "chronopathCommit": "72a8e4d69b5339e80d76fdd5c31958db814abb42",
        "solverWallMs": elapsed * 1000,
        "directClearanceM": direct_clearance.item(),
        "validationSamplesPerStage": 17,
    }
    return {
        "meta": meta,
        "robot": {
            "base": BASE,
            "axes": AXES.tolist(),
            "lengths": LENGTHS,
            "masses": MASSES,
            "linkRadius": RADIUS,
            "inertias": [link.inertia.tolist() for link in robot.links[1:]],
            "gravity": robot.gravity.tolist(),
        },
        "obstacles": [
            {
                "id": "sphere-1",
                "kind": "sphere",
                "center": CENTER,
                "radius": SPHERE,
                "label": "Keep out",
            }
        ],
        "knots": KNOTS,
        "weights": WEIGHTS,
        "degree": 3,
        "mu": MU,
        "nodes": NODES,
        "steps": frames,
    }


def certify():
    coeffs = [0, 1, 2, -4 / 3]
    path = ta.PolynomialPath(coeffs)
    limits = [JointVelocityConstraint([1.9]), JointAccelerationConstraint([30])]
    options = {"gridpoints": [0, 1], "v_start": 1, "v_end": 1, "mu": 0.001}
    initial = cp.retime(path, limits, certify="enclose", **options)
    report = initial.diagnostics.internode
    refined = cp.refine_grid(path, limits, scheme="interpolation", **options)
    if report.verdict != "violated" or refined.termination != "Proven":
        raise RuntimeError("expected a hidden violation followed by proof")
    s = report.witness
    return dict(
        coeffs=coeffs,
        knots=[0, 1],
        v_lim=[1.9],
        a_lim=[30],
        **options,
        initial=report.verdict.title(),
        x=initial.profile.x.tolist(),
        s_star=s,
        exact_witness=str(report.stages[0].exact_witness),
        overshoot=float(np.asarray(path(s, 1)).item()) - 1.9,
        refined_grid=refined.gridpoints.tolist(),
        refined_x=refined.profile.x.tolist(),
        final=refined.report.verdict.title(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out and args.out.name == "showcase_certify_demo.json":
        parser.error("trace output conflicts with the companion certificate")
    demo = certify()
    trace = optimize(args.device)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        for path, data in [
            (args.out, trace),
            (args.out.with_name("showcase_certify_demo.json"), demo),
        ]:
            path.write_text(
                json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"
            )


if __name__ == "__main__":
    main()
