# 3D registration results

All errors are in normalised object units unless otherwise specified.
Lower is better for errors. ESS is effective sample size; higher is not automatically better.
All-point NN-RMSE includes known synthetic outliers; direct inlier RMSE excludes them.
Pose success = rotation error < 5 degrees AND translation error < 0.05 object units.

| Shape | Outliers | Overlap | Method | Direct inlier RMSE | NN-RMSE all | Rotation (deg) | Translation | Success |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| bun_zipper | 10% | 100% | ICP | 0.0404 ± 0.0040 | 0.0829 ± 0.0102 | 1.5300 ± 0.5910 | 0.0176 ± 0.0072 | 100% |
| bun_zipper | 10% | 100% | Soft-EM-ICP (simplified) | 0.0486 ± 0.0059 | 0.0838 ± 0.0101 | 2.2414 ± 1.3121 | 0.0304 ± 0.0093 | 100% |
| bun_zipper | 10% | 100% | PICP (original) | 0.0355 ± 0.0011 | 0.0845 ± 0.0109 | 0.9039 ± 0.4722 | 0.0064 ± 0.0036 | 100% |
| bun_zipper | 10% | 100% | PICP (slow annealing) | 0.0346 ± 0.0009 | 0.0843 ± 0.0108 | 0.4846 ± 0.2389 | 0.0025 ± 0.0011 | 100% |
