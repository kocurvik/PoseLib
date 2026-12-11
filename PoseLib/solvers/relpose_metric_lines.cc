#include "relpose_metric_lines.h"

#include "PoseLib/solvers/p3ll.h"
#include "PoseLib/solvers/relpose_5pt.h"

#include <cmath>

namespace poselib {

namespace {
// both endpoints of the 3D line of view 1 in front of camera 2 (they are in front of camera 1 by construction)
bool line_in_front(const CameraPose &pose, const Line3D &L) {
    const Eigen::Matrix3d R = pose.R();
    return (R * L.X1 + pose.t)(2) > 0 && (R * L.X2 + pose.t)(2) > 0;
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

int relpose_metric_5p1l(const std::vector<Eigen::Vector3d> &x1, const std::vector<Eigen::Vector3d> &x2,
                        const Line3D &L1, const Eigen::Vector3d &n2, std::vector<CameraPose> *output) {
    output->clear();
    std::vector<CameraPose> poses;
    relpose_5pt(x1, x2, &poses);
    for (CameraPose &p : poses) {
        const Eigen::Matrix3d R = p.R();
        const double a = n2.dot(p.t);
        if (std::abs(a) < 1e-12 * n2.norm() * p.t.norm())
            continue;
        const double lambda = -0.5 * (n2.dot(R * L1.X1) + n2.dot(R * L1.X2)) / a;
        if (lambda <= 0)
            continue;
        p.t *= lambda;
        if (line_in_front(p, L1))
            output->push_back(p);
    }
    return static_cast<int>(output->size());
}

} // namespace poselib
