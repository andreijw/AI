# rl-hardware

Drivers and fakes for a small robot's parts, written and tested before anything is wired: a GPIO interface
(`rl_hardware.gpio`) with a fake chip on a virtual clock (`rl_hardware.fake_gpio`), the `RangeFinder` interface and a
scripted stand-in, an HC-SR04 ultrasonic sensor simulated at its pins, its driver and a calibration of its log
(`rl_hardware.hcsr04_device`, `hcsr04`, `calibration`). Code written against the fake chip runs unchanged on a real
backend. Part of [andreijw/AI](https://github.com/andreijw/AI).

It requires `rl-navigation` (NumPy and its simulator, which the sonar's model uses), which is not on PyPI: install both
release wheels in one command, so pip never looks for it on an index (the repository's `docs/releasing.md`).

```bash
R=https://github.com/andreijw/AI/releases/download
pip install $R/rl-navigation-vX.Y.Z/rl_navigation-X.Y.Z-py3-none-any.whl \
            $R/rl-hardware-vX.Y.Z/rl_hardware-X.Y.Z-py3-none-any.whl
```

(`rl-hardware` has no release yet; use the newest tags once there is one, or install from a checkout with
`pip install -e ./packages/rl-navigation -e ./packages/rl-hardware`.) Changes: [CHANGELOG.md](CHANGELOG.md).
