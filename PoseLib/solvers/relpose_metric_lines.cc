#include "relpose_metric_lines.h"

#include "PoseLib/misc/essential.h"
#include "PoseLib/misc/sturm.h"
#include "PoseLib/solvers/p3ll.h"
#include "PoseLib/solvers/relpose_5pt.h"

#include <algorithm>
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

int relpose_metric_1l3p(const Line3D &L1, const Line3D &L2, const std::vector<Eigen::Vector3d> &x1,
                        const std::vector<Eigen::Vector3d> &x2, std::vector<MonoDepthTwoViewGeometry> *output) {
    output->clear();
    // frames with the line directions along e3: Q1 V1 = e3, Q2 V2 = e3, then R' = Q2 R Q1^T = Rz(theta) S with S = I
    // or Rx(pi) (the sign of the direction); a fixed rotation about e3 keeps theta away from pi for typical poses
    auto align_z = [](const Eigen::Vector3d &v) {
        const Eigen::Vector3d u = v.unitOrthogonal(), w = v.cross(u);
        Eigen::Matrix3d Q;
        Q << u.transpose(), w.transpose(), v.transpose();
        return Q;
    };
    const Eigen::Matrix3d Q1 = align_z((L1.X2 - L1.X1).normalized());
    const Eigen::Matrix3d Q2 = Eigen::AngleAxisd(0.7, Eigen::Vector3d::UnitZ()).toRotationMatrix() *
                               align_z((L2.X2 - L2.X1).normalized());
    const Eigen::Vector3d X = Q1 * L1.X1, Y = Q2 * L2.X1;
    Eigen::Vector3d u[3], v[3];
    for (int i = 0; i < 3; ++i)
        v[i] = Q2 * x2[i].normalized();

    for (int sign = 0; sign < 2; ++sign) {
        const Eigen::Matrix3d S = sign == 0 ? Eigen::Matrix3d::Identity()
                                            : Eigen::Matrix3d(Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal());
        for (int i = 0; i < 3; ++i)
            u[i] = S * Q1 * x1[i].normalized();
        // (1 + x^2) Rz(theta) u = P0 + P1 x + P2 x^2 with x = tan(theta / 2), c_i = (Rz u_i) x v_i likewise
        Eigen::Vector3d c[3][3];
        for (int i = 0; i < 3; ++i) {
            const Eigen::Vector3d a(u[i](0), u[i](1), 0.0), b(-u[i](1), u[i](0), 0.0), d(0.0, 0.0, u[i](2));
            const Eigen::Vector3d P0 = a + d, P1 = 2.0 * b, P2 = d - a; // cos -> (1 - x^2), sin -> 2x, 1 -> (1 + x^2)
            c[i][0] = P0.cross(v[i]);
            c[i][1] = P1.cross(v[i]);
            c[i][2] = P2.cross(v[i]);
        }
        // det [c_0; c_1; c_2] = c_0 . (c_1 x c_2), degree 6
        Eigen::Vector3d w[5];
        for (int k = 0; k < 5; ++k)
            w[k].setZero();
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                w[i + j] += c[1][i].cross(c[2][j]);
        double p[7] = {0, 0, 0, 0, 0, 0, 0};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 5; ++j)
                p[i + j] += c[0][i].dot(w[j]);
        double p_max = 0.0;
        for (double coef : p)
            p_max = std::max(p_max, std::abs(coef));
        if (p_max == 0.0)
            continue;
        for (double &coef : p)
            coef /= p_max;
        double roots[6];
        const int n_roots = sturm::bisect_sturm<6>(p, roots, 1e-14);

        for (int r = 0; r < n_roots; ++r) {
            const double theta = 2.0 * std::atan(roots[r]);
            const Eigen::Matrix3d Rn = Eigen::AngleAxisd(theta, Eigen::Vector3d::UnitZ()).toRotationMatrix() * S;
            // t direction: the null vector of the c_i, the largest of the pairwise cross products
            Eigen::Vector3d ci[3];
            for (int i = 0; i < 3; ++i)
                ci[i] = (Rn * Q1 * x1[i].normalized()).cross(v[i]);
            Eigen::Vector3d tau = ci[0].cross(ci[1]);
            for (const Eigen::Vector3d &cand : {ci[0].cross(ci[2]), ci[1].cross(ci[2])})
                if (cand.squaredNorm() > tau.squaredNorm())
                    tau = cand;
            if (tau.squaredNorm() == 0.0)
                continue;
            tau.normalize();
            // the line: (Rn X + lambda tau - scale Y) has no xy component (parallel to e3 = V2)
            Eigen::Matrix2d A;
            A << tau(0), -Y(0), tau(1), -Y(1);
            if (std::abs(A.determinant()) < 1e-12 * A.norm() * A.norm())
                continue;
            const Eigen::Vector3d RX = Rn * X;
            const Eigen::Vector2d ls = A.inverse() * Eigen::Vector2d(-RX(0), -RX(1));
            if (ls(1) <= 0)
                continue;
            const Eigen::Matrix3d R = Q2.transpose() * Rn * Q1;
            const Eigen::Vector3d t = Q2.transpose() * (ls(0) * tau);
            MonoDepthTwoViewGeometry g;
            g.pose = CameraPose(R, t);
            g.scale = ls(1);
            if (!line_in_front(g.pose, L1) || !check_cheirality(g.pose, x1, x2))
                continue;
            output->push_back(g);
        }
    }
    return static_cast<int>(output->size());
}

int relpose_metric_5p1l(const std::vector<Eigen::Vector3d> &x1, const std::vector<Eigen::Vector3d> &x2,
                        const Line3D &L1, const Line3D &L2, std::vector<MonoDepthTwoViewGeometry> *output) {
    output->clear();
    // normals of the planes through the camera centers and the image lines
    const Eigen::Vector3d n1 = L1.X1.cross(L1.X2);
    const Eigen::Vector3d n2 = L2.X1.cross(L2.X2);
    std::vector<CameraPose> poses;
    relpose_5pt(x1, x2, &poses);
    for (CameraPose &p : poses) {
        const Eigen::Matrix3d R = p.R();
        // |t|: the endpoints of view 1 on the plane of view 2, n2^T (R X + lambda t) = 0, summed over both endpoints
        const double a = n2.dot(p.t);
        if (std::abs(a) < 1e-12 * n2.norm() * p.t.norm())
            continue;
        const double lambda = -0.5 * n2.dot(R * (L1.X1 + L1.X2)) / a;
        if (lambda <= 0)
            continue;
        p.t *= lambda;
        // scale: the endpoints of view 2 on the plane of view 1, n1^T R^T (scale Y - t) = 0, summed over both endpoints
        const Eigen::Vector3d Rn1 = R * n1; // n1^T R^T v = (R n1)^T v
        const double b = Rn1.dot(L2.X1 + L2.X2);
        if (std::abs(b) < 1e-12 * n1.norm() * (L2.X1.norm() + L2.X2.norm()))
            continue;
        const double scale = 2.0 * Rn1.dot(p.t) / b;
        if (scale <= 0)
            continue;
        if (!line_in_front(p, L1))
            continue;
        MonoDepthTwoViewGeometry g;
        g.pose = p;
        g.scale = scale;
        output->push_back(g);
    }
    return static_cast<int>(output->size());
}

} // namespace poselib
