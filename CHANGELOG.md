# Changelog

## 0.2.0 — Unreleased

- CPython 3.12 wheels support Linux x86-64, Linux Arm64 and Apple Silicon.
  CPU retiming requires only NumPy. Linux x86-64 also supports CUDA and
  Apple Silicon supports Metal.
- Reuse constraint layouts with `pack_constraints`, choose endpoint speed
  ranges and differentiate smooth travel time with PyTorch or JAX.
- Set node-specific speed limits in sampled jerk problems. Samples do not
  certify motion between nodes. Continuous jerk verification requires a
  supported polynomial path on CPU.
- Retime ROS 2 waypoints without a ROS runtime. The optional compatibility
  package lets existing Python code keep using `import toppra`.
