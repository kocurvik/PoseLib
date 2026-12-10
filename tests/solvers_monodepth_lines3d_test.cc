#include "optim_test_utils.h"
#include "test.h"

#include <PoseLib/robust.h>
#include <PoseLib/solvers/relpose_monodepth_lines3d.h>

using namespace poselib;

namespace test::monodepth_lines3d {

struct Scene {
    std::vector<Point2D> x1, x2;
    std::vector<double> d1, d2;
    std::vector<Line3D> L1, L2;
    CameraPose pose;
    double scale;
};

// Two cameras looking at the origin, the depths of view 2 are divided by the scale, so scale * X2 = R * X1 + t. The
// lines are the same 3D lines in both views but with different (random) endpoints along them.
Scene setup_scene(int N, size_t case_index) {
    test_rng::Rng rng = test_rng::make_rng("monodepth_lines3d_scene", case_index);
    auto camera = [&]() {
        Eigen::Vector3d cc = 2.0 * test_rng::symmetric_vec3(rng).normalized();
        Eigen::Vector3d r3 = (test_rng::symmetric_vec3(rng, 0.1) - cc).normalized();
        Eigen::Vector3d r2 = r3.cross(Eigen::Vector3d::UnitX()).normalized();
        Eigen::Matrix3d R;
        R.row(0) = r2.cross(r3);
        R.row(1) = r2;
        R.row(2) = r3;
        return CameraPose(R, -R * cc);
    };
    const CameraPose p1 = camera(), p2 = camera();
    Scene s;
    s.scale = 0.5 + 2.0 * (test_rng::symmetric_vec3(rng)(0) + 1.0);
    const Eigen::Matrix3d R = p2.R() * p1.R().transpose();
    s.pose = CameraPose(R, p2.t - R * p1.t);
    for (int i = 0; i < N;) {
        const Eigen::Vector3d X = test_rng::symmetric_vec3(rng), Y = test_rng::symmetric_vec3(rng);
        const Eigen::Vector3d D = test_rng::symmetric_vec3(rng).normalized();
        const Eigen::Vector3d A1 = Y - 0.3 * D, B1 = Y + 0.4 * D, A2 = Y - 0.5 * D, B2 = Y + 0.2 * D;
        const Eigen::Vector3d Z1 = p1.apply(X), Z2 = p2.apply(X);
        const Eigen::Vector3d a1 = p1.apply(A1), b1 = p1.apply(B1), a2 = p2.apply(A2), b2 = p2.apply(B2);
        if (std::min({Z1(2), Z2(2), a1(2), b1(2), a2(2), b2(2)}) <= 0.1)
            continue;
        s.x1.push_back(Z1.hnormalized());
        s.x2.push_back(Z2.hnormalized());
        s.d1.push_back(Z1(2));
        s.d2.push_back(Z2(2) / s.scale);
        s.L1.emplace_back(a1, b1);
        s.L2.emplace_back(a2 / s.scale, b2 / s.scale);
        ++i;
    }
    return s;
}

bool close_to(const MonoDepthTwoViewGeometry &g, const Scene &s, double tol) {
    return (g.pose.R() - s.pose.R()).norm() < tol && (g.pose.t - s.pose.t).norm() < tol &&
           std::abs(g.scale - s.scale) < tol;
}

bool any_close(const std::vector<MonoDepthTwoViewGeometry> &models, const Scene &s, double tol) {
    bool found = false;
    for (const MonoDepthTwoViewGeometry &g : models)
        found |= close_to(g, s, tol);
    return found;
}

Eigen::Vector3d point3d(const Scene &s, size_t k, bool first) {
    return first ? Eigen::Vector3d(s.d1[k] * s.x1[k].homogeneous()) : Eigen::Vector3d(s.d2[k] * s.x2[k].homogeneous());
}

bool test_1l1p_solver() {
    for (size_t case_index = 0; case_index < 200; ++case_index) {
        const Scene s = setup_scene(2, case_index);
        std::vector<MonoDepthTwoViewGeometry> models;
        REQUIRE(relpose_monodepth_1l1p(s.L1[0], s.L2[0], point3d(s, 1, true), point3d(s, 1, false), &models) == 2);
        REQUIRE(any_close(models, s, 1e-8));
        // both solutions map the point to the point and the line to the line
        for (const MonoDepthTwoViewGeometry &g : models) {
            const Eigen::Matrix3d R = g.pose.R();
            REQUIRE((g.scale * point3d(s, 1, false) - R * point3d(s, 1, true) - g.pose.t).norm() < 1e-8);
            const Eigen::Vector3d u2 = (s.L2[0].X2 - s.L2[0].X1).normalized();
            for (const Eigen::Vector3d &X : {s.L1[0].X1, s.L1[0].X2}) {
                const Eigen::Vector3d w = (R * X + g.pose.t) / g.scale - s.L2[0].X1;
                REQUIRE((w - u2.dot(w) * u2).norm() < 1e-8);
            }
        }
    }
    return true;
}

bool test_2l_solver() {
    int solved = 0;
    for (size_t case_index = 0; case_index < 200; ++case_index) {
        const Scene s = setup_scene(2, case_index);
        std::vector<MonoDepthTwoViewGeometry> models;
        if (relpose_monodepth_2l(s.L1[0], s.L1[1], s.L2[0], s.L2[1], &models) == 0)
            continue; // close to parallel or intersecting lines
        REQUIRE(models.size() == 2);
        REQUIRE(any_close(models, s, 1e-8));
        ++solved;
    }
    REQUIRE(solved > 150);
    return true;
}

bool test_2l_intersecting() {
    // two lines through a common point: the scale is not observable
    const Eigen::Vector3d C(0.1, 0.2, 3.0);
    const Line3D a(C, C + Eigen::Vector3d(1, 0, 0.2)), b(C - Eigen::Vector3d(0, 1, 0.1), C);
    std::vector<MonoDepthTwoViewGeometry> models;
    REQUIRE(relpose_monodepth_2l(a, b, a, b, &models) == 0);
    return true;
}

bool test_2p1l_solver() {
    for (size_t case_index = 0; case_index < 200; ++case_index) {
        const Scene s = setup_scene(3, case_index);
        std::vector<MonoDepthTwoViewGeometry> models;
        // only the line direction is used: any scale of the line depths
        const Line3D L1(2.0 * s.L1[2].X1, 2.0 * s.L1[2].X2), L2(0.3 * s.L2[2].X1, 0.3 * s.L2[2].X2);
        relpose_monodepth_2p1l(point3d(s, 0, true), point3d(s, 1, true), point3d(s, 0, false), point3d(s, 1, false),
                               L1, L2, &models);
        REQUIRE(models.size() == 2);
        REQUIRE(any_close(models, s, 1e-8));
    }
    return true;
}

bool test_line3d_estimators() {
    for (int solver : {1, 2, 3}) {
        for (int line_residual : {5, 7}) {
            for (size_t case_index = 0; case_index < 10; ++case_index) {
                const Scene s = setup_scene(60, case_index);
                MonoDepthRelativePoseOptions opt;
                opt.line_solver = solver;
                opt.line_refine = true;
                opt.line_residual = line_residual;
                opt.ransac.min_iterations = 50;
                opt.ransac.max_iterations = 50;
                opt.max_errors = {0.01, 0.001};
                const Camera camera("SIMPLE_PINHOLE", {1.0, 0.0, 0.0}, -1, -1);
                std::vector<Line2D> l1, l2;
                std::vector<Eigen::Vector2d> depths1, depths2;
                for (size_t k = 0; k < s.L1.size(); ++k) {
                    l1.emplace_back(s.L1[k].X1.hnormalized(), s.L1[k].X2.hnormalized());
                    l2.emplace_back(s.L2[k].X1.hnormalized(), s.L2[k].X2.hnormalized());
                    depths1.emplace_back(s.L1[k].X1(2), s.L1[k].X2(2));
                    depths2.emplace_back(s.L2[k].X1(2), s.L2[k].X2(2));
                }
                MonoDepthTwoViewGeometry geometry;
                std::vector<char> inliers;
                const RansacStats stats = estimate_monodepth_relative_pose_lines(
                    s.x1, s.x2, s.d1, s.d2, l1, l2, depths1, depths2, camera, camera, opt, &geometry, &inliers);
                REQUIRE(stats.num_inliers == 60);
                REQUIRE(close_to(geometry, s, 1e-5));
            }
        }
    }
    return true;
}

// A separate line reprojection threshold: equal to the point reprojection threshold it gives the same result as the
// default, other values still recover the pose from exact data
bool test_line_reproj_threshold() {
    for (size_t case_index = 0; case_index < 5; ++case_index) {
        const Scene s = setup_scene(60, case_index);
        const Camera camera("SIMPLE_PINHOLE", {1.0, 0.0, 0.0}, -1, -1);
        std::vector<Line2D> l1, l2;
        std::vector<Eigen::Vector2d> depths1, depths2;
        for (size_t k = 0; k < s.L1.size(); ++k) {
            l1.emplace_back(s.L1[k].X1.hnormalized(), s.L1[k].X2.hnormalized());
            l2.emplace_back(s.L2[k].X1.hnormalized(), s.L2[k].X2.hnormalized());
            depths1.emplace_back(s.L1[k].X1(2), s.L1[k].X2(2));
            depths2.emplace_back(s.L2[k].X1(2), s.L2[k].X2(2));
        }
        auto run = [&](double max_line_reproj_error, MonoDepthTwoViewGeometry *geometry) {
            MonoDepthRelativePoseOptions opt;
            opt.line_refine = true;
            opt.line_residual = 4;
            opt.ransac.min_iterations = 50;
            opt.ransac.max_iterations = 50;
            opt.max_errors = {0.01, 0.001};
            opt.max_line_reproj_error = max_line_reproj_error;
            std::vector<char> inliers;
            return estimate_monodepth_relative_pose_lines(s.x1, s.x2, s.d1, s.d2, l1, l2, depths1, depths2, camera,
                                                          camera, opt, geometry, &inliers);
        };
        MonoDepthTwoViewGeometry g_default, g_same, g_loose, g_strict;
        run(0.0, &g_default);
        run(0.01, &g_same);
        REQUIRE((g_default.pose.q - g_same.pose.q).norm() == 0.0);
        REQUIRE((g_default.pose.t - g_same.pose.t).norm() == 0.0);
        REQUIRE(g_default.scale == g_same.scale);
        REQUIRE(run(0.08, &g_loose).num_inliers == 60);
        REQUIRE(close_to(g_loose, s, 1e-5));
        REQUIRE(run(0.002, &g_strict).num_inliers == 60);
        REQUIRE(close_to(g_strict, s, 1e-5));
    }
    return true;
}

} // namespace test::monodepth_lines3d

using namespace test::monodepth_lines3d;

std::vector<Test> register_solvers_monodepth_lines3d_test() {
    return {TEST(test_1l1p_solver), TEST(test_2l_solver), TEST(test_2l_intersecting), TEST(test_2p1l_solver),
            TEST(test_line3d_estimators), TEST(test_line_reproj_threshold)};
}
