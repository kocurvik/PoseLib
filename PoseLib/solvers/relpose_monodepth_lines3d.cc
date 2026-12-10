#include "relpose_monodepth_lines3d.h"

#include <cmath>

namespace poselib {

namespace {

// Rotation from the orthonormal frame [a, b, a x b] to [c, d, c x d] (a perp. to b, c perp. to d, unit)
Eigen::Matrix3d frame_rotation(const Eigen::Vector3d &a, const Eigen::Vector3d &b, const Eigen::Vector3d &c,
                               const Eigen::Vector3d &d) {
    Eigen::Matrix3d F1, F2;
    F1 << a, b, a.cross(b);
    F2 << c, d, c.cross(d);
    return F2 * F1.transpose();
}

// Closest points of two lines (point p, unit direction u), false if close to parallel (sin of the angle below
// min_sin)
bool closest_points(const Eigen::Vector3d &pa, const Eigen::Vector3d &ua, const Eigen::Vector3d &pb,
                    const Eigen::Vector3d &ub, double min_sin, Eigen::Vector3d *ca, Eigen::Vector3d *cb) {
    const double b = ua.dot(ub);
    const double denom = 1.0 - b * b;
    if (denom < min_sin * min_sin)
        return false;
    const Eigen::Vector3d w0 = pa - pb;
    const double d = ua.dot(w0), e = ub.dot(w0);
    *ca = pa + (b * e - d) / denom * ua;
    *cb = pb + (e - b * d) / denom * ub;
    return true;
}

} // namespace

int relpose_monodepth_1l1p(const Line3D &L1, const Line3D &L2, const Eigen::Vector3d &Y1, const Eigen::Vector3d &Y2,
                           std::vector<MonoDepthTwoViewGeometry> *output) {
    output->clear();
    Eigen::Vector3d u1 = L1.X2 - L1.X1, u2 = L2.X2 - L2.X1;
    if (u1.norm() < 1e-12 || u2.norm() < 1e-12)
        return 0;
    u1.normalize();
    u2.normalize();
    // perpendiculars from the line to the point
    const Eigen::Vector3d w1 = Y1 - L1.X1, w2 = Y2 - L2.X1;
    const Eigen::Vector3d h1 = w1 - u1.dot(w1) * u1, h2 = w2 - u2.dot(w2) * u2;
    const double n1 = h1.norm(), n2 = h2.norm();
    if (n1 < 1e-9 * Y1.norm() || n2 < 1e-9 * Y2.norm())
        return 0;
    const double scale = n1 / n2;
    for (double sign : {1.0, -1.0}) {
        const Eigen::Matrix3d R = frame_rotation(u1, h1 / n1, sign * u2, h2 / n2);
        output->emplace_back(CameraPose(R, Eigen::Vector3d(scale * Y2 - R * Y1)), scale);
    }
    return output->size();
}

int relpose_monodepth_2l(const Line3D &La1, const Line3D &Lb1, const Line3D &La2, const Line3D &Lb2,
                         std::vector<MonoDepthTwoViewGeometry> *output, double min_angle, double min_rel_distance) {
    output->clear();
    Eigen::Vector3d ua1 = La1.X2 - La1.X1, ub1 = Lb1.X2 - Lb1.X1, ua2 = La2.X2 - La2.X1, ub2 = Lb2.X2 - Lb2.X1;
    if (ua1.norm() < 1e-12 || ub1.norm() < 1e-12 || ua2.norm() < 1e-12 || ub2.norm() < 1e-12)
        return 0;
    ua1.normalize();
    ub1.normalize();
    ua2.normalize();
    ub2.normalize();
    const double min_sin = std::sin(min_angle);
    Eigen::Vector3d ca1, cb1, ca2, cb2;
    if (!closest_points(La1.X1, ua1, Lb1.X1, ub1, min_sin, &ca1, &cb1) ||
        !closest_points(La2.X1, ua2, Lb2.X1, ub2, min_sin, &ca2, &cb2))
        return 0;
    const Eigen::Vector3d e1 = cb1 - ca1, e2 = cb2 - ca2;
    const double dist1 = e1.norm(), dist2 = e2.norm();
    if (dist1 < min_rel_distance * 0.5 * std::abs(ca1(2) + cb1(2)) ||
        dist2 < min_rel_distance * 0.5 * std::abs(ca2(2) + cb2(2)) || dist1 < 1e-12 || dist2 < 1e-12)
        return 0;
    const double scale = dist1 / dist2;
    const Eigen::Vector3d m1 = 0.5 * (ca1 + cb1), m2 = 0.5 * (ca2 + cb2);
    // the angle between the lines (up to the sign of the directions) is the same in both views
    const double sign_b = (ua1.dot(ub1) * ua2.dot(ub2) < 0) ? -1.0 : 1.0;
    for (double sign_a : {1.0, -1.0}) {
        const Eigen::Matrix3d H = (e2 / dist2) * (e1 / dist1).transpose() + sign_a * ua2 * ua1.transpose() +
                                  sign_a * sign_b * ub2 * ub1.transpose();
        Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
        const Eigen::Matrix3d U = svd.matrixU(), V = svd.matrixV();
        const Eigen::Vector3d d(1, 1, (U * V.transpose()).determinant() < 0 ? -1 : 1);
        const Eigen::Matrix3d R = U * d.asDiagonal() * V.transpose();
        output->emplace_back(CameraPose(R, Eigen::Vector3d(scale * m2 - R * m1)), scale);
    }
    return output->size();
}

int relpose_monodepth_2p1l(const Eigen::Vector3d &Ya1, const Eigen::Vector3d &Yb1, const Eigen::Vector3d &Ya2,
                           const Eigen::Vector3d &Yb2, const Line3D &L1, const Line3D &L2,
                           std::vector<MonoDepthTwoViewGeometry> *output) {
    output->clear();
    Eigen::Vector3d e1 = Yb1 - Ya1, e2 = Yb2 - Ya2, d1 = L1.X2 - L1.X1, d2 = L2.X2 - L2.X1;
    const double dist1 = e1.norm(), dist2 = e2.norm();
    if (dist1 < 1e-12 || dist2 < 1e-12 || d1.norm() < 1e-12 || d2.norm() < 1e-12)
        return 0;
    e1 /= dist1;
    e2 /= dist2;
    d1.normalize();
    d2.normalize();
    const double scale = dist1 / dist2;
    const Eigen::Matrix3d R0 = Eigen::Quaterniond::FromTwoVectors(e1, e2).toRotationMatrix();
    // R = Rot(e2, phi) * R0, d2^T R d1 = C + A cos(phi) + B sin(phi)
    const Eigen::Vector3d v = R0 * d1;
    const Eigen::Vector3d v_par = e2.dot(v) * e2;
    const double A = d2.dot(v - v_par), B = d2.dot(e2.cross(v));
    if (std::hypot(A, B) < 1e-6)
        return 0; // the line is parallel to the axis through the points
    const Eigen::Vector3d m1 = 0.5 * (Ya1 + Yb1), m2 = 0.5 * (Ya2 + Yb2);
    for (double sign : {1.0, -1.0}) {
        const double phi = std::atan2(sign * B, sign * A);
        const Eigen::Matrix3d R = Eigen::AngleAxisd(phi, e2).toRotationMatrix() * R0;
        output->emplace_back(CameraPose(R, Eigen::Vector3d(scale * m2 - R * m1)), scale);
    }
    return output->size();
}

} // namespace poselib
