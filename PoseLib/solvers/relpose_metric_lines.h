#pragma once

#include "PoseLib/camera_pose.h"
#include "PoseLib/types.h"

#include <Eigen/Dense>
#include <vector>

namespace poselib {

// Relative pose with metric translation from 3D lines of view 1 (depth * ray in camera 1, the line depths of view 1 set
// the unit of t) matched to 2D lines of view 2 (n2, the normal of the plane through camera 2 and the image line, i.e.
// the homogeneous image line in normalized coordinates), and 2D-2D points (no depths). A 3D line of view 1 maps to the
// image line of view 2:  n2^T (R (X + mu V) + t) = 0 for all mu, i.e. n2^T R V = 0 and n2^T (R X + t) = 0 (2
// constraints), a point match gives the epipolar constraint x2^T [t]_x R x1 = 0 (1, independent of |t|). 6 unknowns
// (R, t), minimal problems: 3 lines (P3L), 5 points + 1 line (5P1L); the mixed 2 lines + 2 points problem (16
// solutions) is not implemented. The solutions are those with the sampled line endpoints in front of both cameras.

// 3 lines (absolute pose from 3 3D-2D line matches, p3ll). Up to 8 solutions.
int relpose_metric_p3l(const std::vector<Line3D> &L1, const std::vector<Eigen::Vector3d> &n2,
                       std::vector<CameraPose> *output);

// 5 points + 1 line: R and the direction of t from the 5 point solver, |t| from the line, n2^T (R X + lambda t) = 0
// (least squares over the two endpoints, lambda > 0). Up to 10 solutions.
int relpose_metric_5p1l(const std::vector<Eigen::Vector3d> &x1, const std::vector<Eigen::Vector3d> &x2,
                        const Line3D &L1, const Eigen::Vector3d &n2, std::vector<CameraPose> *output);

} // namespace poselib
