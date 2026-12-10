#pragma once

#include "PoseLib/camera_pose.h"
#include "PoseLib/types.h"

#include <Eigen/Dense>
#include <vector>

namespace poselib {

// Relative pose with monocular depths from 3D lines (infinite lines through the two points of a Line3D, depth * ray in
// the camera frames, the endpoints do NOT have to correspond) and 3D points, the model is scale * X2 = R * X1 + t as in
// relpose_monodepth_3pt without the shifts. A 3D-3D line match gives 4 of the 7 constraints (2 direction, 2 position),
// a 3D-3D point match 3. The line depths have to be in the frame of the point depths (same scale in each view).

// 1 line + 1 point with depth (Y1, Y2 the 3D points), minimal. The perpendiculars from the point to the line match:
// their length ratio gives the scale, the line direction and the perpendicular give the rotation. Two solutions (the
// sign of the line direction), none if the point is (close to) on the line.
int relpose_monodepth_1l1p(const Line3D &L1, const Line3D &L2, const Eigen::Vector3d &Y1, const Eigen::Vector3d &Y2,
                           std::vector<MonoDepthTwoViewGeometry> *output);

// 2 lines with depth, overdetermined (8 constraints): the closest points of the two lines (the common perpendicular)
// match, the scale is the ratio of the distances of the lines, the rotation aligns the common perpendicular and the
// directions (least squares, Kabsch), two solutions (the signs of the directions). No solution if the lines are close
// to parallel (min_angle, radians) or close to intersecting (distance below min_rel_distance * mean depth of the
// closest points), then the scale is not observable.
int relpose_monodepth_2l(const Line3D &La1, const Line3D &Lb1, const Line3D &La2, const Line3D &Lb2,
                         std::vector<MonoDepthTwoViewGeometry> *output, double min_angle = 10.0 * M_PI / 180.0,
                         double min_rel_distance = 0.05);

// 2 points with depth + the direction of 1 line (only the direction, the line depths may have any scale), minimal: the
// two points fix the scale and everything except the rotation about the axis through them, the angle aligns R d1 with
// +-d2 (least squares, both signs). Up to 2 solutions.
int relpose_monodepth_2p1l(const Eigen::Vector3d &Ya1, const Eigen::Vector3d &Yb1, const Eigen::Vector3d &Ya2,
                           const Eigen::Vector3d &Yb2, const Line3D &L1, const Line3D &L2,
                           std::vector<MonoDepthTwoViewGeometry> *output);

} // namespace poselib
