# 3D registration results

All errors are in normalised object units unless otherwise specified.
Lower is better for errors. ESS is effective sample size; higher is not automatically better.
All-point NN-RMSE includes known synthetic outliers; direct inlier RMSE excludes them.
Pose success = rotation error < 5 degrees AND translation error < 0.05 object units.

| Shape | Outliers | Overlap | Method | Direct inlier RMSE | NN-RMSE all | Rotation (deg) | Translation | Success |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| bun_zipper | 10% | 100% | ICP | 0.0239 ± 0.0039 | 0.0792 ± 0.0109 | 1.2227 ± 0.3869 | 0.0139 ± 0.0050 | 100% |
| bun_zipper | 10% | 100% | Soft-EM-ICP (simplified) | 0.0376 ± 0.0076 | 0.0806 ± 0.0108 | 2.1015 ± 1.1710 | 0.0300 ± 0.0090 | 100% |
| bun_zipper | 10% | 100% | PICP (original) | 0.0174 ± 0.0005 | 0.0803 ± 0.0114 | 0.2297 ± 0.1306 | 0.0023 ± 0.0011 | 100% |
| bun_zipper | 10% | 100% | PICP (slow annealing) | 0.0172 ± 0.0004 | 0.0803 ± 0.0114 | 0.1960 ± 0.0955 | 0.0010 ± 0.0004 | 100% |
