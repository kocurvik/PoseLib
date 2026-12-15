#include "test.h"
#include "test_rng.h"

#include <PoseLib/robust.h>
#include <PoseLib/solvers/relpose_metric_lines.h>

using namespace poselib;

namespace test::metric_lines {

struct Scene {
    std::vector<Eigen::Vector3d> x1, x2; // unit rays
    std::vector<Line3D> L1, L2;          // 3D segments in the camera frames, L2 divided by the scale
    std::vector<Eigen::Vector3d> n2;     // normals of the image lines of view 2
    CameraPose pose;
    double scale;
};

// Two cameras looking at the origin; the lines of view 2 are other segments of the same 3D lines, with the depths
// divided by the scale (scale * Y = R X + t).
Scene setup_scene(int num_pts, int num_lines, size_t case_index) {
    test_rng::Rng rng = test_rng::make_rng("metric_lines_scene", case_index);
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
    while (static_cast<int>(s.x1.size()) < num_pts) {
        const Eigen::Vector3d X = test_rng::symmetric_vec3(rng);
        const Eigen::Vector3d Z1 = p1.apply(X), Z2 = p2.apply(X);
        if (std::min(Z1(2), Z2(2)) <= 0.1)
            continue;
        s.x1.push_back(Z1.normalized());
        s.x2.push_back(Z2.normalized());
    }
    while (static_cast<int>(s.L1.size()) < num_lines) {
        const Eigen::Vector3d Y = test_rng::symmetric_vec3(rng), D = test_rng::symmetric_vec3(rng).normalized();
        const Eigen::Vector3d a1 = p1.apply(Y - 0.3 * D), b1 = p1.apply(Y + 0.4 * D);
        const Eigen::Vector3d a2 = p2.apply(Y - 0.5 * D), b2 = p2.apply(Y + 0.2 * D);
        if (std::min({a1(2), b1(2), a2(2), b2(2)}) <= 0.1)
            continue;
        s.L1.emplace_back(a1, b1);
        s.L2.emplace_back(a2 / s.scale, b2 / s.scale);
        s.n2.push_back(a2.cross(b2).normalized());
    }
    return s;
}

bool close_to(const CameraPose &p, const Scene &s, double tol) {
    return (p.R() - s.pose.R()).norm() < tol && (p.t - s.pose.t).norm() < tol;
}

bool any_close(const std::vector<CameraPose> &poses, const Scene &s, double tol) {
    for (const CameraPose &p : poses)
        if (close_to(p, s, tol))
            return true;
    return false;
}

bool test_p3l_solver() {
    for (size_t case_index = 0; case_index < 200; ++case_index) {
        const Scene s = setup_scene(0, 3, case_index);
        std::vector<CameraPose> poses;
        relpose_metric_p3l(s.L1, s.n2, &poses);
        REQUIRE(any_close(poses, s, 1e-6));
    }
    return true;
}

bool test_5p1l_solver() {
    int solved = 0;
    for (size_t case_index = 0; case_index < 200; ++case_index) {
        const Scene s = setup_scene(5, 1, case_index);
        std::vector<MonoDepthTwoViewGeometry> models;
        relpose_metric_5p1l(s.x1, s.x2, s.L1[0], s.L2[0], &models);
        REQUIRE(models.size() <= 10);
        // 1e-4: the 5 point solver is accurate to ~1e-5 in a few configurations
        bool found = false;
        double best = 1e9;
        for (const MonoDepthTwoViewGeometry &g : models) {
            const double err = (g.pose.R() - s.pose.R()).norm() + (g.pose.t - s.pose.t).norm() +
                               std::abs(g.scale - s.scale) / s.scale;
            best = std::min(best, err);
            if (close_to(g.pose, s, 1e-4) && std::abs(g.scale - s.scale) < 1e-4 * s.scale)
                found = true;
        }
        if (found) {
            ++solved;
            continue;
        }
        std::cout << "5P1L case " << case_index << ": " << models.size() << " solutions, closest " << best << "\n";
    }
    std::cout << "5P1L: " << solved << " / 200\n";
    REQUIRE(solved == 200);
    return true;
}

bool test_1l3p_solver() {
    int solved = 0, max_sols = 0;
    for (size_t case_index = 0; case_index < 200; ++case_index) {
        const Scene s = setup_scene(3, 1, case_index);
        std::vector<MonoDepthTwoViewGeometry> models;
        relpose_metric_1l3p(s.L1[0], s.L2[0], s.x1, s.x2, &models);
        REQUIRE(models.size() <= 12);
        max_sols = std::max(max_sols, static_cast<int>(models.size()));
        for (const MonoDepthTwoViewGeometry &g : models) {
            if (close_to(g.pose, s, 1e-6) && std::abs(g.scale - s.scale) < 1e-6) {
                ++solved;
                break;
            }
        }
    }
    std::cout << "1L3P: " << solved << " / 200, max solutions " << max_sols << "\n";
    REQUIRE(solved == 200);
    return true;
}

// the estimator recovers the pose, t in the unit of the line depths of view 1 and the scale of view 2, from exact data
bool test_metric_line_estimator() {
    for (int solver : {0, 2, 3, 4}) {
        for (int line_residual : {1, 5}) {
            for (size_t case_index = 0; case_index < 10; ++case_index) {
                const Scene s = setup_scene(60, 30, case_index);
                std::vector<Point2D> x1, x2;
                for (size_t k = 0; k < s.x1.size(); ++k) {
                    x1.push_back(s.x1[k].hnormalized());
                    x2.push_back(s.x2[k].hnormalized());
                }
                std::vector<Line2D> l1, l2;
                std::vector<Eigen::Vector2d> depths1, depths2;
                for (size_t k = 0; k < s.L1.size(); ++k) {
                    l1.emplace_back(s.L1[k].X1.hnormalized(), s.L1[k].X2.hnormalized());
                    l2.emplace_back(s.L2[k].X1.hnormalized(), s.L2[k].X2.hnormalized());
                    depths1.emplace_back(s.L1[k].X1(2), s.L1[k].X2(2));
                    depths2.emplace_back(s.L2[k].X1(2), s.L2[k].X2(2));
                }
                MonoDepthRelativePoseOptions opt;
                opt.metric_line_solver = solver;
                opt.line_refine = true;
                opt.line_residual = line_residual;
                opt.ransac.min_iterations = 50;
                opt.ransac.max_iterations = 50;
                opt.max_errors = {0.01, 0.001};
                const Camera camera("SIMPLE_PINHOLE", {1.0, 0.0, 0.0}, -1, -1);
                MonoDepthTwoViewGeometry geometry;
                std::vector<char> inliers;
                const RansacStats stats = estimate_metric_relative_pose_lines(x1, x2, l1, l2, depths1, depths2, camera,
                                                                              camera, opt, &geometry, &inliers);
                REQUIRE(stats.num_inliers == 60);
                REQUIRE(close_to(geometry.pose, s, 1e-5));
                REQUIRE(std::abs(geometry.scale - s.scale) < 1e-5);
            }
        }
    }
    return true;
}

} // namespace test::metric_lines

using namespace test::metric_lines;

std::vector<Test> register_solvers_metric_lines_test() {
    return {TEST(test_p3l_solver), TEST(test_5p1l_solver), TEST(test_1l3p_solver), TEST(test_metric_line_estimator)};
}
