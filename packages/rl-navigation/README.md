# rl-navigation

Range-sensor robot navigation for a real robot's program: a NumPy simulator (`rl_navigation.sim`), pose
estimation with an EKF and a particle filter (`rl_navigation.estimation`), occupancy-grid mapping
(`rl_navigation.mapping`), SLAM by lidar scan matching or on circle landmarks (`rl_navigation.slam`), path planning and
frontier exploration (`rl_navigation.planning`), and the loops that drive or explore on the SLAM pose and map, or
localize with MCL on a saved map (`rl_navigation.autonomy`). These need NumPy only. Part of
[andreijw/AI](https://github.com/andreijw/AI).

```bash
pip install "rl-navigation @ git+https://github.com/andreijw/AI@rl-navigation-v0.3.2#subdirectory=packages/rl-navigation"
```

(The newest release's tag; `@develop` for unreleased work.) The `challenge` extra requires
`rl-core`, which is not on PyPI: name rl-core's release wheel in the same command (the repository's
`docs/releasing.md`).

Extras: `gym` (the Gymnasium environments `Navigation-v0` and `NavigationContinuous-v0`), `challenge` (the
navigation challenge on `rl-core`), `video` (a localization trial as an MP4; the MP4 writer, `rl_navigation.video`,
imports without it and needs it at the first frame). Changes: [CHANGELOG.md](CHANGELOG.md).
