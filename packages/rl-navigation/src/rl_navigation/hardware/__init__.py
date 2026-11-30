"""Code for a robot's devices: a small GPIO interface and a fake backend on a virtual clock, devices
simulated at their pins, their drivers, and the interfaces their users depend on, so that drivers are
written and tested before anything is wired.

- :mod:`~rl_navigation.hardware.gpio` and :mod:`~rl_navigation.hardware.fake_gpio`: what a driver is
  written against, and the fake chip it is tested on.
- :mod:`~rl_navigation.hardware.range_finder` and :mod:`~rl_navigation.hardware.fake_range_finder`:
  the :class:`~rl_navigation.hardware.range_finder.RangeFinder` interface code that uses ranges
  depends on, and a scripted stand-in.
- :mod:`~rl_navigation.hardware.hcsr04_device` and :mod:`~rl_navigation.hardware.hcsr04`: an HC-SR04
  simulated at its pins, and its driver.

The package imports nothing at load time. The four interface and fake modules import the standard
library and each other only; the simulated devices and drivers build on
:mod:`rl_navigation.sim`, and nothing in ``sim``, ``estimation``, ``mapping``, ``slam`` or ``planning``
imports this package.
"""
