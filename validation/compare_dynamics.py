"""Decimal Euler-Lagrange replay and optional Pinocchio oracle.

uv venv --python 3.12 /tmp/cp65-pin
uv pip install --python /tmp/cp65-pin/bin/python pin==4.1.0 dist/chronopath-*.whl
/tmp/cp65-pin/bin/python validation/compare_dynamics.py --pinocchio
/tmp/cp65-pin/bin/python validation/compare_dynamics.py --cuda
"""
from decimal import Decimal as D, getcontext
from functools import lru_cache
from subprocess import check_output

getcontext().prec = 72
H = D('1e-17')


@lru_cache(maxsize=4096)
def trig(x):
    # The fixture keeps |x| below 2. The next omitted term is below 1e-75.
    assert abs(x) < 2
    sin, cos = x, D(1)
    a, b = x, D(1)
    for i in range(2, 82, 2):
        a *= -x*x / (i*(i+1))
        b *= -x*x / (i*(i-1))
        sin += a
        cos += b
    return sin, cos


def lagrange(q, v, mass):
    # Translational energies from Cartesian COM velocities, plus spin.
    s, c = trig(q[0])
    t, d = trig(sum(q))
    w, z = v[0], sum(v)
    vx = -D('.8')*s*w-D('.3')*t*z
    vy = D('.8')*c*w+D('.3')*d*z
    k = (2*((D('.4')*s*w)**2+(D('.4')*c*w)**2)
         + mass*(vx*vx+vy*vy)+D('.11')*w*w+D('.036')*z*z)/2
    potential = D('9.81')*(2*D('.4')*s+mass*(D('.8')*s+D('.3')*t))
    return k-potential


def torque(q, v, a, mass=D('1.2')):
    def delta(fn):
        return (fn(H)-fn(-H))/(2*H)

    def component(i):
        def shift(x, h):
            return [x[j]+(h if j == i else 0) for j in range(2)]

        def momentum(t):
            pos = [x+t*y+t*t*z/2 for x,y,z in zip(q,v,a)]
            vel = [y+t*z for y,z in zip(v,a)]
            return delta(lambda h: lagrange(pos,shift(vel,h),mass))
        return delta(momentum)-delta(lambda h: lagrange(shift(q,h),v,mass))
    return [component(0),component(1)]


def run():
    lines = check_output(['target/debug/examples/replay'],text=True).splitlines()
    assert len(lines) == 1320
    groups = {}
    for line in lines:
        fields = line.split()
        n, i, j = map(int, [fields[0], *fields[2:4]])
        start = D(fields[1])
        s,x,u,p0,p1,r0,r1 = map(lambda z: D(float(z)),fields[4:])
        assert s == (D(i)+D(j)/32)/n and x >= 0
        q = [D('.2')+D('.7')*s-D('.2')*s*s, -D('.6')+D('.3')*s+D('.35')*s*s]
        tangent = [D('.7')-D('.4')*s,D('.3')+D('.7')*s]
        v = [t*x.sqrt() for t in tangent]
        a = [t*u+k*x for t,k in zip(tangent,[D('-.4'),D('.7')])]
        ref = torque(q,v,a)
        model = torque(q,v,a,D('1.212'))
        tracking = torque([q[0]+D('.001'),q[1]],v,a)
        group = groups.setdefault((n,start,i),[])
        assert len(group) == j
        group.append((ref,[p0,p1],[r0,r1],model,tracking))
    print('N joint projection replay interpolation mass angle peak node_peak excess (N m)')
    for n in [4,16]:
        for axis in [0,1]:
            maxima = [D(0)]*8
            for start in [D(0), D(".25")]:
                for stage in range(n):
                    rows = groups[n,start,stage]
                    assert len(rows)==33
                    lo,hi = rows[0][0][axis],rows[-1][0][axis]
                    for j,row in enumerate(rows):
                        ref,p,r,m,t = [v[axis] for v in row]
                        interp = lo+(hi-lo)*j/32
                        metrics = [abs(p-ref),abs(r-ref),abs(interp-ref),abs(m-ref),
                                   abs(t-ref),abs(ref),max(abs(lo),abs(hi)),
                                   max(D(0),abs(ref)-[22,4][axis])]
                        maxima = list(map(max,maxima,metrics))
            assert max(maxima[:2]) < D('1e-12')
            assert min(maxima[2:5]) > 0 and maxima[6] <= [22,4][axis]
            if (n,axis) == (4,1):
                assert D('.0023') < maxima[7] < D('.0025')
            else:
                assert maxima[7] == 0
            print(n,axis+1,*(format(x,'.6E') if x else '0' for x in maxima))


def mjcf_from_urdf(xml, pin):
    import xml.etree.ElementTree as ET

    import numpy as np

    def vector(node, key):
        return np.array(node.get(key).split(), dtype=float)

    def pose(origin):
        R = pin.rpy.rpyToMatrix(vector(origin, "rpy"))
        x, y, z, w = pin.Quaternion(R).coeffs()
        return {"pos": origin.get("xyz"), "quat": f"{w} {x} {y} {z}"}

    robot = ET.fromstring(xml)
    root = ET.Element("mujoco")
    bodies = {"base": ET.SubElement(root, "worldbody")}
    for joint in robot.findall("joint"):
        parent = bodies[joint.find("parent").get("link")]
        name = joint.find("child").get("link")
        body = ET.SubElement(parent, "body", name=name, **pose(joint.find("origin")))
        bodies[name] = body
        if joint.get("type") != "fixed":
            kind = "hinge" if joint.get("type") == "revolute" else "slide"
            ET.SubElement(
                body,
                "joint",
                name=joint.get("name"),
                type=kind,
                axis=joint.find("axis").get("xyz"),
            )
        link = robot.find(f"link[@name='{name}']/inertial")
        origin = link.find("origin")
        R = pin.rpy.rpyToMatrix(vector(origin, "rpy"))
        tensor = link.find("inertia")
        matrix = (
            R
            @ np.array(
                [
                    [float(tensor.get("i" + "".join(sorted((a, b))))) for b in "xyz"]
                    for a in "xyz"
                ]
            )
            @ R.T
        )
        moments = matrix[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
        ET.SubElement(
            body,
            "inertial",
            mass=link.find("mass").get("value"),
            pos=origin.get("xyz"),
            fullinertia=" ".join(map(str, moments)),
        )
    return ET.tostring(root)


def compare_pinocchio(cuda):
    import tempfile
    from pathlib import Path

    import numpy as np
    import pinocchio as pin
    from chronopath.dynamics import rnea, torque_coefficients
    from chronopath.robot import RobotModel, example_urdf

    rng = np.random.default_rng(65)
    print("Pinocchio", pin.__version__, "NumPy", np.__version__, "seed 65")
    for name in ("planar2", "spatial3", "serial7", "branched"):
        xml = example_urdf(name)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.urdf"
            path.write_text(xml)
            model = pin.buildModelFromUrdf(str(path))
            robot = RobotModel.from_urdf(path)
        mj = RobotModel.from_mjcf_string(mjcf_from_urdf(xml, pin))
        assert tuple(model.names)[1:] == robot.joint_names == mj.joint_names
        data = model.createData()
        q, v, h = rng.uniform(-1, 1, (3, 256, robot.dof))
        u, x = rng.uniform(-2, 2, (256, 1)), rng.uniform(0, 2, (256, 1))
        a, b, c = torque_coefficients(robot, q, v, h)
        tau = rnea(robot, q, v, h)
        predicted = a * u + b * x + c
        errors = {}

        def check(key, actual, reference, tol=1e-12):
            error = np.max(np.abs(actual - reference))
            assert error < tol, (name, key, error)
            errors[key] = float(error)

        check("mjcf", tau, rnea(mj, q, v, h), 1e-13)
        check(
            "identity", predicted, rnea(robot, q, v * np.sqrt(x), v * u + h * x), 1e-13
        )

        def inverse(velocity, acceleration):
            return np.stack(
                [
                    pin.rnea(model, data, *state).copy()
                    for state in zip(q, velocity, acceleration)
                ]
            )

        check("rnea", tau, inverse(v, h))
        check("affine", predicted, inverse(v * np.sqrt(x), v * u + h * x))
        matrices = np.stack([pin.crba(model, data, qi).copy() for qi in q])
        coriolis = np.stack(
            [
                pin.computeCoriolisMatrix(model, data, qi, vi).copy()
                for qi, vi in zip(q, v)
            ]
        )
        gravity = np.stack(
            [pin.computeGeneralizedGravity(model, data, qi).copy() for qi in q]
        )
        check("a", a, np.einsum("ijk,ik->ij", matrices, v))
        check(
            "b",
            b,
            np.einsum("ijk,ik->ij", matrices, h) + np.einsum("ijk,ik->ij", coriolis, v),
        )
        check("c", c, gravity)
        if name == "planar2":
            analytic = [
                torque(*[list(map(D, z)) for z in state]) for state in zip(q, v, h)
            ]
            check("lagrange", tau, np.array(analytic, dtype=float))
        print(name, errors)
        if name != "spatial3":
            replay(robot, model, pin, cuda)


def replay(robot, model, pin, cuda):
    from dataclasses import replace

    import numpy as np
    from chronopath.dynamics import torque_problem, torque_rows, verify_torques
    from chronopath.nurbs import DynamicNurbsPath
    from chronopath.trajectory import evaluate

    s = np.linspace(0, 1, 65)
    controls = np.outer([0.0, 0.17, 0.43, 0.6], np.linspace(0.7, 1.2, robot.dof))
    path = DynamicNurbsPath(
        np.repeat([0.0, 1.0], 4), 3, controls, np.array([1.0, 1.1, 0.9, 1.0])
    )
    rows = torque_rows(robot, *path.jets(s, 2), -30, 30)
    spec, p = torque_problem(s, rows, mu=1.0e-4)
    cpu = spec.solve(p).require()
    y = replace(spec, backend="cuda").solve(p).require() if cuda else cpu
    delta = np.max(abs(cpu - y))
    assert y.dtype == np.float64 and delta < 1e-11, delta
    traj = evaluate(path, s, y, np.linspace(0, y[-1], 4097))
    assert traj.valid.all()
    result = verify_torques(robot, *traj[:3], -30, 30)
    data = model.createData()
    tau = np.stack([pin.rnea(model, data, *state).copy() for state in zip(*traj[:3])])
    error = np.max(abs(tau - result.torques))
    peak = np.max(abs(tau)) / 30
    print(
        "cuda" if cuda else "cpu",
        "duration",
        y[-1],
        "profile delta",
        delta,
        "replay error",
        error,
        "peak ratio",
        peak,
    )
    assert result.feasible and peak < 1 and error < 1e-12


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Build the ChronoPath wheel and install it with pin in a Python 3.12 venv. Pass --pinocchio for CPU or --cuda for CPU and CUDA."
    )
    parser.add_argument("--pinocchio", action="store_true")
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    if args.pinocchio or args.cuda:
        compare_pinocchio(args.cuda)
    else:
        run()
