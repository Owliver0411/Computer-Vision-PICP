# 3D registration results

All errors are in normalised object units unless otherwise specified.
Lower is better for errors. ESS is effective sample size; higher is not automatically better.
All-point NN-RMSE includes known synthetic outliers; direct inlier RMSE excludes them.
Pose success = rotation error < 5 degrees AND translation error < 0.05 object units.

| Shape | Outliers | Overlap | Method | Direct inlier RMSE | NN-RMSE all | Rotation (deg) | Translation | Success |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| bun_zipper | 10% | 100% | ICP | 0.0148 ± 0.0066 | 0.0775 ± 0.0114 | 1.0380 ± 0.6071 | 0.0127 ± 0.0052 | 100% |
| bun_zipper | 10% | 100% | Soft-EM-ICP (simplified) | 0.0329 ± 0.0086 | 0.0792 ± 0.0112 | 2.0591 ± 1.0243 | 0.0299 ± 0.0087 | 100% |
| bun_zipper | 10% | 100% | PICP (original) | 0.0000 ± 0.0000 | 0.0785 ± 0.0118 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 100% |
| bun_zipper | 10% | 100% | PICP (slow annealing) | 0.0005 ± 0.0002 | 0.0785 ± 0.0118 | 0.0678 ± 0.0320 | 0.0003 ± 0.0001 | 100% |
