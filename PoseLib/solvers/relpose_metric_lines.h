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
// With the line depths of view 2 as well (unknown scale), 7 unknowns (R, t, scale): a 3D-3D line match gives 4
// constraints, 1 line + 3 points (relpose_metric_1l3p) is minimal, 2 lines see relpose_monodepth_2l.

// 3 lines (absolute pose from 3 3D-2D line matches, p3ll). Up to 8 solutions.
int relpose_metric_p3l(const std::vector<Line3D> &L1, const std::vector<Eigen::Vector3d> &n2,
                       std::vector<CameraPose> *output);

// 1 line with depth in both views (L1 in view 1, L2 in view 2 with an unknown scale) + 3 points, minimal, R, t and
// the scale (scale * L2 = R L1 + t). The directions give R up to the angle theta about the line direction of view 2 (and
// the sign of the line direction); the three epipolar constraints c_i^T t = 0, c_i = R x1_i x x2_i, have a solution iff
// det [c_1; c_2; c_3] = 0, a polynomial of degree 6 in tan(theta / 2) for each sign (real roots by Sturm sequences); t =
// lambda (null vector of the c_i), lambda and the scale from the position of the line (2 linear equations). Up to 12
// solutions with the scale > 0, the points and the endpoints of L1 in front of both cameras.
int relpose_metric_1l3p(const Line3D &L1, const Line3D &L2, const std::vector<Eigen::Vector3d> &x1,
                        const std::vector<Eigen::Vector3d> &x2, std::vector<MonoDepthTwoViewGeometry> *output);

// 5 points + 1 line with depth in both views (L1 in view 1, L2 in view 2 with an unknown scale): R and the direction of
// t from the 5 point solver, |t| from the endpoints of L1 on the plane of L2, n2^T (R X + lambda t) = 0, and the scale
// from the endpoints of L2 on the plane of L1, n1^T R^T (scale Y - t) = 0 (each summed over the two endpoints,
// lambda > 0, scale > 0). Up to 10 solutions.
int relpose_metric_5p1l(const std::vector<Eigen::Vector3d> &x1, const std::vector<Eigen::Vector3d> &x2,
                        const Line3D &L1, const Line3D &L2, std::vector<MonoDepthTwoViewGeometry> *output);

} // namespace poselib
