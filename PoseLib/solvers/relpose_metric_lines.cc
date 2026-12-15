#include "relpose_metric_lines.h"

#include "PoseLib/misc/essential.h"
#include "PoseLib/solvers/p3ll.h"
#include "PoseLib/solvers/relpose_5pt.h"
#include "PoseLib/solvers/relpose_upright_3pt.h"

#include <cmath>

namespace poselib {

namespace {
// both endpoints of the 3D line of view 1 in front of camera 2 (they are in front of camera 1 by construction)
bool line_in_front(const CameraPose &pose, const Line3D &L) {
    const Eigen::Matrix3d R = pose.R();
    return (R * L.X1 + pose.t)(2) > 0 && (R * L.X2 + pose.t)(2) > 0;
}

// Given R and the direction of t (pose.t, any length, the points in front of both cameras), |t| and the scale from one
// line with depth in both views: the endpoints of L1 on the plane of L2, n2^T (R X + lambda t) = 0, and the endpoints
// of L2 on the plane of L1, n1^T R^T (scale Y - t) = 0, each summed over the two endpoints. False unless lambda > 0,
// scale > 0 and L1 in front of camera 2.
bool line_translation_and_scale(const CameraPose &pose, const Line3D &L1, const Line3D &L2,
                                MonoDepthTwoViewGeometry *g) {
    // normals of the planes through the camera centers and the image lines
    const Eigen::Vector3d n1 = L1.X1.cross(L1.X2);
    const Eigen::Vector3d n2 = L2.X1.cross(L2.X2);
    const Eigen::Matrix3d R = pose.R();
    const double a = n2.dot(pose.t);
    if (std::abs(a) < 1e-12 * n2.norm() * pose.t.norm())
        return false;
    const double lambda = -0.5 * n2.dot(R * (L1.X1 + L1.X2)) / a;
    if (lambda <= 0)
        return false;
    const Eigen::Vector3d t = lambda * pose.t;
    const Eigen::Vector3d Rn1 = R * n1; // n1^T R^T v = (R n1)^T v
    const double b = Rn1.dot(L2.X1 + L2.X2);
    if (std::abs(b) < 1e-12 * n1.norm() * (L2.X1.norm() + L2.X2.norm()))
        return false;
    const double scale = 2.0 * Rn1.dot(t) / b;
    if (scale <= 0)
        return false;
    g->pose = CameraPose(R, t);
    g->scale = scale;
    return line_in_front(g->pose, L1);
}
} // namespace

int relpose_metric_p3l(const std::vector<Line3D> &L1, const std::vector<Eigen::Vector3d> &n2,
                       std::vector<CameraPose> *output) {
    output->clear();
    std::vector<Eigen::Vector3d> X(3), V(3);
    for (int k = 0; k < 3; ++k) {
        X[k] = L1[k].X1;
        V[k] = (L1[k].X2 - L1[k].X1).normalized();
    }
    std::vector<CameraPose> poses;
    p3ll(n2, X, V, &poses);
    for (const CameraPose &p : poses)
        if (line_in_front(p, L1[0]) && line_in_front(p, L1[1]) && line_in_front(p, L1[2]))
            output->push_back(p);
    return static_cast<int>(output->size());
}

int relpose_metric_1l3p(const Line3D &L1, const Line3D &L2, const std::vector<Eigen::Vector3d> &x1,
                        const std::vector<Eigen::Vector3d> &x2, std::vector<MonoDepthTwoViewGeometry> *output) {
    output->clear();
    // R and the direction of t: the upright 3 point solver with the line directions as the common direction, both
    // signs of the direction of view 2; |t| and the scale as in 5P1L
    const Eigen::Vector3d d1 = (L1.X2 - L1.X1).normalized();
    const Eigen::Vector3d d2 = (L2.X2 - L2.X1).normalized();
    const std::vector<Eigen::Vector3d> x1n = {x1[0].normalized(), x1[1].normalized(), x1[2].normalized()};
    const std::vector<Eigen::Vector3d> x2n = {x2[0].normalized(), x2[1].normalized(), x2[2].normalized()};
    for (double sign : {1.0, -1.0}) {
        CameraPoseVector poses;
        relpose_upright_3pt(x1n, x2n, d1, Eigen::Vector3d(sign * d2), &poses);
        for (const CameraPose &p : poses) {
            if (!check_cheirality(p, x1n, x2n))
                continue;
            MonoDepthTwoViewGeometry g;
            if (line_translation_and_scale(p, L1, L2, &g))
                output->push_back(g);
        }
    }
    return static_cast<int>(output->size());
}

int relpose_metric_5p1l(const std::vector<Eigen::Vector3d> &x1, const std::vector<Eigen::Vector3d> &x2,
                        const Line3D &L1, const Line3D &L2, std::vector<MonoDepthTwoViewGeometry> *output) {
    output->clear();
    std::vector<CameraPose> poses;
    relpose_5pt(x1, x2, &poses);
    for (const CameraPose &p : poses) {
        MonoDepthTwoViewGeometry g;
        if (line_translation_and_scale(p, L1, L2, &g))
            output->push_back(g);
    }
    return static_cast<int>(output->size());
}

} // namespace poselib
