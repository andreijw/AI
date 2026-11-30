"""Code for a robot's devices: a small GPIO interface, a fake backend on a virtual clock, and
devices simulated at their pins, so that drivers are written and tested before anything is wired.

The package imports nothing at load time. :mod:`~rl_navigation.hardware.gpio` and
:mod:`~rl_navigation.hardware.fake_gpio` use the standard library only and nothing of
``rl_navigation``; the simulated devices build on :mod:`rl_navigation.sim`, and nothing in ``sim``,
``estimation``, ``mapping``, ``slam`` or ``planning`` imports this package.
"""
