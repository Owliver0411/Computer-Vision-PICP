# 3D registration results

All errors are in normalised object units unless otherwise specified.
Lower is better for errors. ESS is effective sample size; higher is not automatically better.
All-point NN-RMSE includes known synthetic outliers; direct inlier RMSE excludes them.
Pose success = rotation error < 5 degrees AND translation error < 0.05 object units.

| Shape | Outliers | Overlap | Method | Direct inlier RMSE | NN-RMSE all | Rotation (deg) | Translation | Success |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| bun_zipper | 10% | 100% | ICP | 0.0952 ± 0.0034 | 0.0970 ± 0.0081 | 4.3099 ± 2.0190 | 0.0328 ± 0.0120 | 60% |
| bun_zipper | 10% | 100% | Soft-EM-ICP (simplified) | 0.0942 ± 0.0032 | 0.0972 ± 0.0081 | 2.9455 ± 1.8681 | 0.0330 ± 0.0100 | 80% |
| bun_zipper | 10% | 100% | PICP (original) | 0.0926 ± 0.0075 | 0.1005 ± 0.0087 | 4.6724 ± 3.6561 | 0.0199 ± 0.0061 | 80% |
| bun_zipper | 10% | 100% | PICP (slow annealing) | 0.0880 ± 0.0020 | 0.0988 ± 0.0090 | 2.6108 ± 1.2008 | 0.0143 ± 0.0066 | 100% |
