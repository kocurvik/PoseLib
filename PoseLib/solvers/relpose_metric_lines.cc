#include "relpose_metric_lines.h"

#include "PoseLib/misc/essential.h"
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

int relpose_metric_2l2p(const Line3D &La, const Line3D &Lb, const Eigen::Vector3d &na, const Eigen::Vector3d &nb,
                        const std::vector<Eigen::Vector3d> &x1, const std::vector<Eigen::Vector3d> &x2,
                        std::vector<CameraPose> *output, int steps) {
    output->clear();
    const Eigen::Vector3d Va = (La.X2 - La.X1).normalized(), Vb = (Lb.X2 - Lb.X1).normalized();
    const Eigen::Vector3d &Xa = La.X1, &Xb = Lb.X1;
    const Eigen::Vector3d n_a = na.normalized(), n_b = nb.normalized();
    // orthonormal basis of the plane orthogonal to n_a, R Va = cos(phi) u1 + sin(phi) w1
    const Eigen::Vector3d u1 = n_a.unitOrthogonal(), w1 = n_a.cross(u1);

    // the rotation of branch 0 / 1 at phi, false if n_b^T R Vb = 0 has no solution there
    auto rotation = [&](double phi, int branch, Eigen::Matrix3d *R) {
        const Eigen::Vector3d u = std::cos(phi) * u1 + std::sin(phi) * w1;
        const Eigen::Matrix3d R_phi = Eigen::Quaterniond::FromTwoVectors(Va, u).toRotationMatrix();
        const Eigen::Vector3d w = R_phi * Vb;
        // n_b^T Rot(u, psi) w = A cos(psi) + B sin(psi) + C (Rodrigues)
        const double nu = n_b.dot(u), uw = u.dot(w);
        const double A = n_b.dot(w) - nu * uw, B = n_b.dot(u.cross(w)), C = nu * uw;
        const double rho = std::hypot(A, B);
        if (rho < 1e-12 || std::abs(C) > rho)
            return false;
        const double psi = std::atan2(B, A) + (branch == 0 ? 1.0 : -1.0) * std::acos(-C / rho);
        *R = Eigen::AngleAxisd(psi, u).toRotationMatrix() * R_phi;
        return true;
    };
    // the consistency determinant of the translation equations
    auto consistency = [&](const Eigen::Matrix3d &R) {
        Eigen::Matrix4d M;
        M.row(0) << n_a.transpose(), n_a.dot(R * Xa);
        M.row(1) << n_b.transpose(), n_b.dot(R * Xb);
        M.row(2) << (R * x1[0]).cross(x2[0]).transpose(), 0.0;
        M.row(3) << (R * x1[1]).cross(x2[1]).transpose(), 0.0;
        return M.determinant();
    };
    // the translation for R from the two points (direction) and line a (length), verified with line b
    auto add_solution = [&](const Eigen::Matrix3d &R) {
        const Eigen::Vector3d c0 = (R * x1[0]).cross(x2[0]), c1 = (R * x1[1]).cross(x2[1]);
        const Eigen::Vector3d tau = c0.cross(c1);
        const double denom = n_a.dot(tau);
        if (tau.norm() < 1e-12 * c0.norm() * c1.norm() || std::abs(denom) < 1e-12 * tau.norm())
            return;
        const Eigen::Vector3d t = -n_a.dot(R * Xa) / denom * tau;
        const double rb = n_b.dot(R * Xb + t);
        if (std::abs(rb) > 1e-6 * (std::abs(n_b.dot(R * Xb)) + std::abs(n_b.dot(t)) + 1e-12))
            return;
        CameraPose pose(R, t);
        if (!line_in_front(pose, La) || !line_in_front(pose, Lb) || !check_cheirality(pose, x1, x2))
            return;
        output->push_back(pose);
    };

    Eigen::Matrix3d R;
    for (int branch = 0; branch < 2; ++branch) {
        bool prev_ok = false;
        double prev_phi = 0.0, prev_f = 0.0;
        for (int i = 0; i <= steps; ++i) {
            const double phi = 2.0 * M_PI * i / steps;
            const bool ok = rotation(phi, branch, &R);
            const double f = ok ? consistency(R) : 0.0;
            if (ok && prev_ok && (f > 0) != (prev_f > 0)) {
                // bisection on [prev_phi, phi]
                double lo = prev_phi, hi = phi, f_lo = prev_f;
                bool valid = true;
                for (int it = 0; it < 40 && valid; ++it) {
                    const double mid = 0.5 * (lo + hi);
                    if (!rotation(mid, branch, &R)) {
                        valid = false;
                        break;
                    }
                    const double f_mid = consistency(R);
                    if ((f_mid > 0) == (f_lo > 0)) {
                        lo = mid;
                        f_lo = f_mid;
                    } else {
                        hi = mid;
                    }
                }
                if (valid && rotation(0.5 * (lo + hi), branch, &R))
                    add_solution(R);
            }
            prev_ok = ok;
            prev_phi = phi;
            prev_f = f;
        }
    }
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
