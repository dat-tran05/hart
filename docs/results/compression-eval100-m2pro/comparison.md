| Configuration | Pipeline storage | Median s/image | p95 s/image | Peak GiB | Mean CLIP | Paired ΔCLIP [95% CI] | FID | Worst category |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| dense | 4,341 MiB | 12.72 | 12.77 | 8.0 | 0.3243 | — | 178.4 | — |
| truncation | 4,341 MiB | 8.12 (-36%) | 8.20 | 8.2 | 0.3227 | -0.0016 [-0.0033, +0.0001] | 177.6 | vehicles -0.005 |
| smallest | 1,019 MiB | 8.13 (-36%) | 8.19 | 8.2 | 0.3124 | -0.0119 [-0.0178, -0.0063] | 183.3 | vehicles -0.034 |
| fast | 4,341 MiB | 6.71 (-47%) | 6.75 | 8.1 | 0.3223 | -0.0019 [-0.0039, +0.0000] | 174.9 | vehicles -0.006 |
| fast-small | 1,215 MiB | 6.74 (-47%) | 26.94 | 8.1 | 0.3200 | -0.0043 [-0.0089, +0.0002] | 179.9 | vehicles -0.018 |
