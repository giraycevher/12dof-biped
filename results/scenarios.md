| script | args | result | sim time [s] | distance [m] | note |
| --- | --- | --- | --- | --- | --- |
| `main_walk.py` | `-` | WALKED | 14.00 | +0.722 | as expected |
| `main_walk.py` | `--push 5 --push-axis lat` | WALKED | 14.00 | +0.718 | as expected |
| `main_walk.py` | `--push 10 --push-axis lat` | WALKED | 14.00 | +0.683 |  |
| `main_walk.py` | `--push 15 --push-axis lat` | WALKED | 14.00 | +0.615 |  |
| `main_walk.py` | `--push 20 --push-axis lat` | FELL | 6.46 | +0.280 | as expected |
| `main_walk.py` | `--push 15 --push-axis lat --no-dcm` | FELL | 6.66 | +0.203 | as expected |
| `main_walk.py` | `--push 10 --push-axis fwd` | FELL | 6.37 | +0.562 |  |
| `main_wbc.py` | `-` | WALKED | 14.00 | +0.801 | as expected |
| `main_wbc.py` | `--stand` | WALKED | 14.00 | +0.001 | as expected |
| `main_wbc.py` | `--route turn` | WALKED | 14.00 | +0.286 | as expected |
| `main_wbc.py` | `--route spin` | WALKED | 14.00 | +0.001 | as expected |
| `main_wbc.py` | `--route square` | WALKED | 24.74 | +0.001 | as expected |
| `main_wbc.py` | `--route side` | WALKED | 14.00 | +0.001 | as expected |
| `main_wbc.py` | `--push 5 --push-axis lat` | WALKED | 14.00 | +0.801 | as expected |
| `main_wbc.py` | `--push 15 --push-axis lat` | FELL | 6.66 | +0.580 | as expected |
| `main_walk_terrain.py` | `--rough 0.6` | WALKED | 25.40 | +0.679 | as expected |
| `main_walk_terrain.py` | `--rough 1.0` | WALKED | 25.40 | +0.624 | as expected |
| `main_walk_terrain.py` | `--rough 1.0 --seed 7` | WALKED | 25.40 | +0.679 | as expected |
| `main_walk_terrain.py` | `--rough 1.0 --blind` | WALKED | 25.40 | +0.592 | as expected |
| `main_walk_terrain.py` | `--rough 1.5` | WALKED | 25.40 | +0.577 |  |
| `main_walk_terrain.py` | `--rough 2.0` | FELL | 17.34 | +0.642 | as expected |
