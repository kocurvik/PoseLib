#include "optim_test_utils.h"
#include "test.h"

#include <PoseLib/robust/optim/hybrid.h>
#include <PoseLib/robust/optim/jacobian_accumulator.h>
#include <PoseLib/robust/optim/monodepth_relpose.h>
#include <PoseLib/robust/optim/relative.h>
#include <PoseLib/robust/optim/twoview_lines.h>

using namespace poselib;

namespace test::twoview_lines {

// Two cameras looking at the origin, points and line segments with depth in both, and a perturbed relative pose (so
// that the residuals are not zero)
void setup_scene(int N, CameraPose &pose, std::vector<Point2D> &x1, std::vector<Point2D> &x2, std::vector<double> &d1,
                 std::vector<double> &d2, std::vector<TwoViewLine> &lines, size_t case_index = 0) {
    test_rng::Rng rng = test_rng::make_rng("twoview_lines_scene", case_index);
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
    CameraPose p1 = camera(), p2 = camera();
    std::vector<Line3D> L1, L2;
    for (int i = 0; i < N;) {
        Eigen::Vector3d X = test_rng::symmetric_vec3(rng), Y = test_rng::symmetric_vec3(rng);
        Eigen::Vector3d Z1 = p1.apply(X), Z2 = p2.apply(X), W1 = p1.apply(Y), W2 = p2.apply(Y);
        if (Z1(2) <= 0.1 || Z2(2) <= 0.1 || W1(2) <= 0.1 || W2(2) <= 0.1)
            continue;
        x1.push_back(Z1.hnormalized());
        x2.push_back(Z2.hnormalized());
        d1.push_back(Z1(2));
        d2.push_back(Z2(2));
        L1.emplace_back(Z1, W1);
        L2.emplace_back(Z2, W2);
        ++i;
    }
    lines = make_twoview_lines(L1, L2);
    Eigen::Matrix3d R = p2.R() * p1.R().transpose();
    Eigen::Vector3d t = p2.t - R * p1.t;
    pose = CameraPose(R, t);
    pose.q = quat_step_post(pose.q, Eigen::Vector3d(0.01, -0.02, 0.015));
    pose.t += Eigen::Vector3d(0.01, 0.02, -0.01);
}

template <typename Refiner, typename Model> bool check_refiner(Refiner &refiner, const Model &model) {
    double jac_err = verify_jacobian<Refiner, Model>(refiner, model, 1e-6);
    REQUIRE_SMALL(jac_err, 1e-6)
    // compute_residual and compute_jacobian are compatible
    TestAccumulator acc;
    acc.reset_residual();
    double r1 = refiner.compute_residual(acc, model);
    acc.reset_jacobian();
    refiner.compute_jacobian(acc, model);
    double r2 = 0.0;
    for (size_t i = 0; i < acc.rs.size(); ++i)
        r2 += acc.weights[i] * acc.rs[i].squaredNorm();
    REQUIRE_SMALL(std::abs(r1 - r2), 1e-10);
    return true;
}

bool test_twoview_line_relpose_jacobian() {
    CameraPose pose;
    std::vector<Point2D> x1, x2;
    std::vector<double> d1, d2;
    std::vector<TwoViewLine> lines;
    setup_scene(10, pose, x1, x2, d1, d2, lines);
    for (int line_residual = 0; line_residual < 4; ++line_residual) {
        PinholeRelativePoseRefiner<UniformWeightVector, TestAccumulator> pts_refiner(x1, x2);
        TwoViewLineRefiner<CameraPose, 5, TestAccumulator> line_refiner(lines, line_residual, 0.7, 3.0, &pts_refiner);
        // the step of the point refiner uses the tangent basis set in its compute_jacobian
        TestAccumulator dummy;
        pts_refiner.compute_jacobian(dummy, pose);
        if (!check_refiner(line_refiner, pose))
            return false;
        HybridRefiner<CameraPose, TestAccumulator> refiner;
        refiner.register_refiner(&pts_refiner);
        refiner.register_refiner(&line_refiner);
        if (!check_refiner(refiner, pose))
            return false;
    }
    return true;
}

template <int NumParams> bool check_monodepth(bool refine_shift) {
    CameraPose pose;
    std::vector<Point2D> x1, x2;
    std::vector<double> d1, d2;
    std::vector<TwoViewLine> lines;
    setup_scene(10, pose, x1, x2, d1, d2, lines, 1);
    MonoDepthTwoViewGeometry geometry(pose, 1.1);
    if (refine_shift) {
        geometry.shift1 = 0.05;
        geometry.shift2 = -0.03;
    }
    // 4, 5: line reprojection, 6, 7: + line depth (scale 0.8), 8: direction + plane + reprojection
    for (int line_residual = 0; line_residual < 9; ++line_residual) {
        MonoDepthRelPoseRefiner<UniformWeightVector, TestAccumulator> pts_refiner(x1, x2, d1, d2, 0.5, 1.0,
                                                                                  refine_shift);
        TwoViewLineRefiner<MonoDepthTwoViewGeometry, NumParams, TestAccumulator> line_refiner(lines, line_residual, 0.7,
                                                                                              3.0, &pts_refiner, 0.8);
        if (!check_refiner(line_refiner, geometry))
            return false;
        HybridRefiner<MonoDepthTwoViewGeometry, TestAccumulator> refiner;
        refiner.register_refiner(&pts_refiner);
        refiner.register_refiner(&line_refiner);
        if (!check_refiner(refiner, geometry))
            return false;
    }
    return true;
}

// At the true relative pose (scale 1, no shifts) the line reprojection residuals vanish and all lines are inliers
bool test_twoview_line_reprojection_zero() {
    CameraPose pose;
    std::vector<Point2D> x1, x2;
    std::vector<double> d1, d2;
    std::vector<TwoViewLine> lines;
    setup_scene(10, pose, x1, x2, d1, d2, lines, 2);
    pose.q = quat_step_post(pose.q, Eigen::Vector3d(-0.01, 0.02, -0.015));
    pose.t -= Eigen::Vector3d(0.01, 0.02, -0.01);
    MonoDepthTwoViewGeometry geometry(pose, 1.0);
    std::vector<char> inliers;
    const double score = compute_twoview_line_reprojection_msac_score(geometry, lines, 1.0, 1e-12, &inliers);
    REQUIRE_SMALL(score, 1e-14);
    for (char inl : inliers)
        REQUIRE(inl);
    // a wrong scale is penalized
    MonoDepthTwoViewGeometry wrong(pose, 1.3);
    REQUIRE(compute_twoview_line_reprojection_msac_score(wrong, lines, 1.0, 1.0) > 1e-6);
    return true;
}

// The same for the line depth residual; a line depth error in one view that keeps the line in its viewing plane (so
// the forward reprojection terms stay zero) is penalized
bool test_twoview_line_depth_zero() {
    CameraPose pose;
    std::vector<Point2D> x1, x2;
    std::vector<double> d1, d2;
    std::vector<TwoViewLine> lines;
    setup_scene(10, pose, x1, x2, d1, d2, lines, 2);
    pose.q = quat_step_post(pose.q, Eigen::Vector3d(-0.01, 0.02, -0.015));
    pose.t -= Eigen::Vector3d(0.01, 0.02, -0.01);
    MonoDepthTwoViewGeometry geometry(pose, 1.0);
    std::vector<char> inliers;
    REQUIRE_SMALL(compute_twoview_line_depth_msac_score(geometry, lines, 1.0, 1e-12, &inliers), 1e-14);
    for (char inl : inliers)
        REQUIRE(inl);
    REQUIRE_SMALL(compute_twoview_line_msac_score(geometry, lines, 7, 1.0, 1.0, 1e-12), 1e-14);
    std::vector<TwoViewLine> deeper = lines;
    for (TwoViewLine &l : deeper)
        l.za2 *= 1.2; // one endpoint deeper along its ray: the line stays in the viewing plane of view 2
    double forward_reproj = 0.0, forward_depth = 0.0;
    for (const TwoViewLine &l : deeper) {
        for (const LineEndpointTerm &term : line_endpoint_terms(geometry, l))
            if (term.forward)
                forward_reproj += std::abs(line_point_distance(term.n, term.Z));
        for (const LineDepthTerm &term : line_depth_terms(geometry, l))
            if (term.end.forward)
                forward_depth += std::abs(term.r);
    }
    REQUIRE_SMALL(forward_reproj, 1e-10);
    REQUIRE(forward_depth > 1e-3);
    return true;
}

bool test_twoview_line_monodepth_jacobian() { return check_monodepth<7>(false); }
bool test_twoview_line_monodepth_shift_jacobian() { return check_monodepth<9>(true); }

// The residuals left in the MSAC score without the reprojection (score_reproj) or the direction (score_dir) terms
bool test_twoview_line_score_residual() {
    for (int r = 0; r < 9; ++r)
        REQUIRE(score_line_residual(r, true, true) == r);
    REQUIRE(score_line_residual(5, false) == 1);
    REQUIRE(score_line_residual(7, false) == 1);
    REQUIRE(score_line_residual(4, false) == -1);
    REQUIRE(score_line_residual(0, true, false) == -1);
    REQUIRE(score_line_residual(1, true, false) == 1);
    REQUIRE(score_line_residual(2, true, false) == 1);
    REQUIRE(score_line_residual(3, true, false) == 3);
    REQUIRE(score_line_residual(5, true, false) == 5);
    REQUIRE(score_line_residual(8, true, false) == 5);
    REQUIRE(score_line_residual(8, false, true) == 2);
    REQUIRE(score_line_residual(8, false, false) == 1);
    return true;
}

} // namespace test::twoview_lines

using namespace test::twoview_lines;
std::vector<Test> register_optim_twoview_lines_test() {
    return {TEST(test_twoview_line_relpose_jacobian),
            TEST(test_twoview_line_monodepth_jacobian),
            TEST(test_twoview_line_monodepth_shift_jacobian),
            TEST(test_twoview_line_reprojection_zero),
            TEST(test_twoview_line_depth_zero),
            TEST(test_twoview_line_score_residual)};
}
