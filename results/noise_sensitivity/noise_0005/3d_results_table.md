# 3D registration results

All errors are in normalised object units unless otherwise specified.
Lower is better for errors. ESS is effective sample size; higher is not automatically better.
All-point NN-RMSE includes known synthetic outliers; direct inlier RMSE excludes them.
Pose success = rotation error < 5 degrees AND translation error < 0.05 object units.

| Shape | Outliers | Overlap | Method | Direct inlier RMSE | NN-RMSE all | Rotation (deg) | Translation | Success |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| bun_zipper | 10% | 100% | ICP | 0.0173 ± 0.0047 | 0.0780 ± 0.0112 | 1.0593 ± 0.4271 | 0.0127 ± 0.0048 | 100% |
| bun_zipper | 10% | 100% | Soft-EM-ICP (simplified) | 0.0342 ± 0.0083 | 0.0796 ± 0.0111 | 2.0670 ± 1.0980 | 0.0299 ± 0.0089 | 100% |
| bun_zipper | 10% | 100% | PICP (original) | 0.0087 ± 0.0002 | 0.0790 ± 0.0117 | 0.0954 ± 0.0857 | 0.0009 ± 0.0006 | 100% |
| bun_zipper | 10% | 100% | PICP (slow annealing) | 0.0086 ± 0.0002 | 0.0790 ± 0.0117 | 0.1042 ± 0.0450 | 0.0006 ± 0.0002 | 100% |
