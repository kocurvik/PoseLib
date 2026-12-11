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
// (R, t), minimal problems: 3 lines, 2 lines + 2 points, 5 points + 1 line. The solutions are those with the sampled
// line endpoints (and points) in front of both cameras.

// 3 lines (absolute pose from 3 3D-2D line matches, p3ll). Up to 8 solutions.
int relpose_metric_p3l(const std::vector<Line3D> &L1, const std::vector<Eigen::Vector3d> &n2,
                       std::vector<CameraPose> *output);

// 2 lines + 2 points. The two direction constraints n2_k^T R V_k = 0 leave a one parameter family of rotations: R V_a
// = u(phi) in the plane orthogonal to n2_a, then the rotation psi about u(phi) solves n2_b^T R V_b = 0 (two branches).
// For each R the translation is linear: n2_k^T t = -n2_k^T R X_k (lines), (R x1_i x x2_i)^T t = 0 (points), 4
// equations for 3 unknowns, consistent iff det [n2_a^T, n2_a^T R X_a; n2_b^T, n2_b^T R X_b; c_1^T, 0; c_2^T, 0] = 0.
// The roots in phi are bracketed on a grid of `steps` angles in [0, 2 pi) per branch and refined by bisection (roots
// closer than 2 pi / steps can be missed), then verified. Lines closer than 10 deg to parallel are not sampled.
int relpose_metric_2l2p(const Line3D &La, const Line3D &Lb, const Eigen::Vector3d &na, const Eigen::Vector3d &nb,
                        const std::vector<Eigen::Vector3d> &x1, const std::vector<Eigen::Vector3d> &x2,
                        std::vector<CameraPose> *output, int steps = 360);

// 5 points + 1 line: R and the direction of t from the 5 point solver, |t| from the line, n2^T (R X + lambda t) = 0
// (least squares over the two endpoints, lambda > 0). Up to 10 solutions.
int relpose_metric_5p1l(const std::vector<Eigen::Vector3d> &x1, const std::vector<Eigen::Vector3d> &x2,
                        const Line3D &L1, const Eigen::Vector3d &n2, std::vector<CameraPose> *output);

} // namespace poselib
