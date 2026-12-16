#include "relative_pose_lines.h"

#include "PoseLib/misc/essential.h"
#include "PoseLib/robust/bundle.h"
#include "PoseLib/robust/utils.h"
#include "PoseLib/solvers/relpose_2l2p.h"
#include "PoseLib/solvers/relpose_5pt.h"
#include "PoseLib/solvers/relpose_metric_lines.h"
#include "PoseLib/solvers/relpose_monodepth_lines3d.h"
#include "PoseLib/solvers/relpose_monodepth_segments.h"
#include "PoseLib/solvers/relpose_upright_3pt.h"
#include "PoseLib/solvers/relpose_upright_3pt_qep.h"

#include <algorithm>

namespace poselib {

namespace {
template <typename T> std::vector<T> select_points(const std::vector<T> &x, const std::vector<char> &inliers) {
    std::vector<T> out;
    for (size_t k = 0; k < x.size(); ++k)
        if (inliers[k])
            out.push_back(x[k]);
    return out;
}
} // namespace

void RelativePoseLineEstimator::generate_models(std::vector<CameraPose> *models) {
    models->clear();
    draw_sample(sample_sz, x1.size(), &sample, rng);
    for (size_t k = 0; k < sample_sz; ++k) {
        x1s[k] = x1[sample[k]].homogeneous().normalized();
        x2s[k] = x2[sample[k]].homogeneous().normalized();
    }
    if (opt.twoview_solver == 2)
        relpose_5pt(x1s, x2s, models);
    else if (opt.twoview_solver == 1)
        generate_models_2l2p(models);
    else
        generate_models_1l3p(models);

    if (opt.line_check_angle > 0)
        direction_check(models);
}

void RelativePoseLineEstimator::direction_check(std::vector<CameraPose> *models) {
    const double min_cos = std::cos(opt.line_check_angle * M_PI / 180.0);
    std::vector<size_t> idx(opt.line_check_num);
    for (size_t &i : idx)
        i = random_int(rng) % L1.size();

    size_t num_valid = 0;
    for (size_t m = 0; m < models->size(); ++m) {
        const Eigen::Matrix3d R = (*models)[m].R();
        bool valid = true;
        for (size_t i : idx) {
            if (std::abs((R * lines[i].d1).dot(lines[i].d2)) < min_cos) {
                valid = false;
                break;
            }
        }
        if (valid)
            (*models)[num_valid++] = (*models)[m];
    }
    models->resize(num_valid);
}

void RelativePoseLineEstimator::generate_models_2l2p(std::vector<CameraPose> *models) {
    // cos(10 deg), nearly parallel lines do not determine the rotation
    constexpr double max_cos = 0.98480775301;
    draw_sample(2, L1.size(), &line_sample, rng);
    std::vector<Eigen::Vector3d> d1(2), d2(2);
    for (int k = 0; k < 2; ++k) {
        d1[k] = lines[line_sample[k]].d1;
        d2[k] = lines[line_sample[k]].d2;
    }
    if (std::abs(d1[0].dot(d1[1])) > max_cos || std::abs(d2[0].dot(d2[1])) > max_cos)
        return;
    relpose_2l2p(x1s, x2s, d1, d2, models);
}

void RelativePoseLineEstimator::generate_models_1l3p(std::vector<CameraPose> *models) {
    const size_t line_idx = random_int(rng) % L1.size();
    const Eigen::Vector3d &d1 = lines[line_idx].d1;
    const Eigen::Vector3d &d2 = lines[line_idx].d2;

    CameraPoseVector poses;
    for (int sign : {1, -1}) {
        if (opt.upright_solver == 1) {
            const Eigen::Matrix3d Rc1 =
                Eigen::Quaterniond::FromTwoVectors(d1, Eigen::Vector3d::UnitY()).toRotationMatrix();
            const Eigen::Matrix3d Rc2 =
                Eigen::Quaterniond::FromTwoVectors(sign * d2, Eigen::Vector3d::UnitY()).toRotationMatrix();
            std::vector<Eigen::Vector3d> x1u(3), x2u(3);
            for (int i = 0; i < 3; ++i) {
                x1u[i] = Rc1 * x1s[i];
                x2u[i] = Rc2 * x2s[i];
            }
            relpose_upright_3pt_qep(x1u, x2u, &poses);
            for (CameraPose &p : poses)
                p = CameraPose(Eigen::Matrix3d(Rc2.transpose() * p.R() * Rc1), Eigen::Vector3d(Rc2.transpose() * p.t));
        } else {
            relpose_upright_3pt(x1s, x2s, d1, Eigen::Vector3d(sign * d2), &poses);
        }
        for (const CameraPose &p : poses)
            if (check_cheirality(p, x1s, x2s))
                models->push_back(p);
    }
}

double RelativePoseLineEstimator::score_model(const CameraPose &pose, size_t *inlier_count) const {
    const double sq_threshold = opt.max_error * opt.max_error;
    double score = compute_sampson_msac_score(pose, x1, x2, sq_threshold, inlier_count);
    const int score_residual = score_line_residual(opt.line_residual, opt.line_score_reproj, opt.line_score_dir);
    if (opt.line_refine && opt.line_score && score_residual >= 0)
        score += opt.line_weight *
                 compute_twoview_line_msac_score(pose.R(), lines, score_residual, line_scale, sq_threshold);
    return score;
}

void RelativePoseLineEstimator::refine_model(CameraPose *pose) const {
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.loss_scale = opt.max_error;
    bundle_opt.max_iterations = 25;

    // Find approximate inliers and bundle over these with a truncated loss
    std::vector<char> inliers;
    int num_inl = get_inliers(*pose, x1, x2, 5 * (opt.max_error * opt.max_error), &inliers);
    if (num_inl <= 5)
        return;
    if (!opt.line_refine) {
        refine_relpose(select_points(x1, inliers), select_points(x2, inliers), pose, bundle_opt);
        return;
    }
    std::vector<char> line_inliers;
    compute_twoview_line_msac_score(pose->R(), lines, opt.line_residual, line_scale,
                                    5 * (opt.max_error * opt.max_error), &line_inliers);
    refine_relpose_lines(select_points(x1, inliers), select_points(x2, inliers), select_points(lines, line_inliers),
                         opt.line_residual, pose, bundle_opt, opt.line_weight, line_scale);
}

void MonoDepthRelativePoseLineEstimator::generate_models(std::vector<MonoDepthTwoViewGeometry> *models) {
    models->clear();
    const int solver = opt.line_solver;
    const size_t num_lines = L1.size(), num_pts = x1.size();
    const bool enough = (solver == 1 && num_lines >= 1 && num_pts >= 1) || (solver == 2 && num_lines >= 2) ||
                        (solver == 3 && num_lines >= 1 && num_pts >= 2);
    if (!enough) {
        point_estimator.generate_models(models);
        return;
    }
    auto point3d = [&](size_t k, bool first) {
        return Eigen::Vector3d((first ? d1[k] : d2[k]) * (first ? x1[k] : x2[k]).homogeneous());
    };
    for (int attempt = 0; attempt < 10 && models->empty(); ++attempt) {
        if (solver == 1) {
            const size_t l = random_int(rng) % num_lines, p = random_int(rng) % num_pts;
            const Eigen::Vector3d Y1 = point3d(p, true), Y2 = point3d(p, false);
            // the point at least 1 % of its distance from the line (in both views)
            auto far_enough = [](const Line3D &L, const Eigen::Vector3d &Y) {
                const Eigen::Vector3d u = (L.X2 - L.X1).normalized(), w = Y - L.X1;
                return (w - u.dot(w) * u).norm() > 0.01 * Y.norm();
            };
            if (!far_enough(L1[l], Y1) || !far_enough(L2[l], Y2))
                continue;
            relpose_monodepth_1l1p(L1[l], L2[l], Y1, Y2, models);
        } else if (solver == 2) {
            const size_t a = random_int(rng) % num_lines;
            size_t b = random_int(rng) % (num_lines - 1);
            b += (b >= a);
            relpose_monodepth_2l(L1[a], L1[b], L2[a], L2[b], models);
        } else {
            const size_t l = random_int(rng) % num_lines, a = random_int(rng) % num_pts;
            size_t b = random_int(rng) % (num_pts - 1);
            b += (b >= a);
            relpose_monodepth_2p1l(point3d(a, true), point3d(b, true), point3d(a, false), point3d(b, false), L1[l],
                                   L2[l], models);
            return;
        }
    }
}

double MonoDepthRelativePoseLineEstimator::score_model(const MonoDepthTwoViewGeometry &model,
                                                       size_t *inlier_count) const {
    double score = point_estimator.score_model(model, inlier_count);
    if (opt.line_refine && opt.line_score)
        score += opt.line_weight *
                 compute_twoview_line_msac_score(
                     model, lines, score_line_residual(opt.line_residual, opt.line_score_reproj, opt.line_score_dir),
                     line_scale, reproj_scale, opt.max_errors[1] * opt.max_errors[1]);
    return score;
}

void MonoDepthRelativePoseLineEstimator::refine_model(MonoDepthTwoViewGeometry *model) const {
    if (!opt.line_refine) {
        point_estimator.refine_model(model);
        return;
    }
    // As RelativePoseMonoDepthEstimator::refine_model: all points (and lines) with a truncated loss
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.max_iterations = 25;
    bundle_opt.loss_scale = opt.max_errors[1];
    refine_monodepth_relpose_lines(x1, x2, d1, d2, lines, opt.line_residual, model, scale_reproj, opt.weight_sampson,
                                   bundle_opt, opt.estimate_shift, opt.line_weight, line_scale, reproj_scale);
}

double MetricLineRelativePoseEstimator::initial_scale(const CameraPose &pose) const {
    const Eigen::Matrix3d Rt = pose.R().transpose();
    const Eigen::Vector3d Rt_t = Rt * pose.t;
    std::vector<double> scales;
    scales.reserve(2 * L2.size());
    for (size_t k = 0; k < L2.size(); ++k) {
        const double b = lines[k].n1.dot(Rt_t);
        for (const Eigen::Vector3d &Y : {L2[k].X1, L2[k].X2}) {
            const double a = lines[k].n1.dot(Rt * Y);
            if (std::abs(a) > 1e-12 * Y.norm() && b / a > 0)
                scales.push_back(b / a);
        }
    }
    if (scales.empty())
        return 1.0;
    std::nth_element(scales.begin(), scales.begin() + scales.size() / 2, scales.end());
    return scales[scales.size() / 2];
}

void MetricLineRelativePoseEstimator::generate_models(std::vector<MonoDepthTwoViewGeometry> *models) {
    models->clear();
    const size_t num_lines = L1.size(), num_pts = x1.size();
    const int solver = opt.metric_line_solver;
    if (solver == 3 && num_lines >= 2) {
        // 2L: R, t and the scale from two 3D-3D lines (none for close to parallel or intersecting lines)
        draw_sample(2, num_lines, &line_sample, rng);
        relpose_monodepth_2l(L1[line_sample[0]], L1[line_sample[1]], L2[line_sample[0]], L2[line_sample[1]], models);
        return;
    }
    if (solver == 4 && num_lines >= 1 && num_pts >= 3) {
        // 1L3P: R, t and the scale from one 3D-3D line and three points
        const size_t l = random_int(rng) % num_lines;
        draw_sample(3, num_pts, &point_sample, rng);
        for (size_t k = 0; k < 3; ++k) {
            x1s3[k] = x1[point_sample[k]].homogeneous().normalized();
            x2s3[k] = x2[point_sample[k]].homogeneous().normalized();
        }
        relpose_metric_1l3p(L1[l], L2[l], x1s3, x2s3, models);
        return;
    }
    std::vector<CameraPose> poses;
    if (solver == 0 && num_lines >= 3) {
        // P3L
        draw_sample(3, num_lines, &line_sample, rng);
        const std::vector<Line3D> Ls = {L1[line_sample[0]], L1[line_sample[1]], L1[line_sample[2]]};
        const std::vector<Eigen::Vector3d> ns = {lines[line_sample[0]].n2, lines[line_sample[1]].n2,
                                                 lines[line_sample[2]].n2};
        relpose_metric_p3l(Ls, ns, &poses);
    } else {
        // 5P1L (also the fallback with too few lines), 5pt without lines
        if (num_pts < 5)
            return;
        draw_sample(5, num_pts, &point_sample, rng);
        for (size_t k = 0; k < 5; ++k) {
            x1s[k] = x1[point_sample[k]].homogeneous().normalized();
            x2s[k] = x2[point_sample[k]].homogeneous().normalized();
        }
        if (num_lines == 0) {
            relpose_5pt(x1s, x2s, &poses);
        } else {
            // 5P1L: R, t and the scale from the five points and one 3D-3D line
            const size_t l = random_int(rng) % num_lines;
            relpose_metric_5p1l(x1s, x2s, L1[l], L2[l], models);
            return;
        }
    }
    for (const CameraPose &p : poses) {
        MonoDepthTwoViewGeometry g;
        g.pose = p;
        g.scale = initial_scale(p);
        models->push_back(g);
    }
}

double MetricLineRelativePoseEstimator::score_model(const MonoDepthTwoViewGeometry &model, size_t *inlier_count) const {
    const double sq_threshold = opt.max_errors[1] * opt.max_errors[1];
    double score = compute_sampson_msac_score(model.pose, x1, x2, sq_threshold, inlier_count);
    if (opt.line_refine && opt.line_score)
        score += opt.line_weight *
                 compute_twoview_line_msac_score(
                     model, lines, score_line_residual(opt.line_residual, opt.line_score_reproj, opt.line_score_dir),
                     line_scale, reproj_scale, sq_threshold);
    return score;
}

void MetricLineRelativePoseEstimator::refine_model(MonoDepthTwoViewGeometry *model) const {
    BundleOptions bundle_opt;
    bundle_opt.loss_type = BundleOptions::LossType::TRUNCATED;
    bundle_opt.loss_scale = opt.max_errors[1];
    bundle_opt.max_iterations = 25;
    if (!opt.line_refine) {
        // points only (as RelativePoseLineEstimator), the length of t is kept
        std::vector<char> inliers;
        const int num_inl = get_inliers(model->pose, x1, x2, 5 * (opt.max_errors[1] * opt.max_errors[1]), &inliers);
        if (num_inl <= 5)
            return;
        const double t_norm = model->pose.t.norm();
        refine_relpose(select_points(x1, inliers), select_points(x2, inliers), &model->pose, bundle_opt);
        if (model->pose.t.norm() > 0)
            model->pose.t *= t_norm / model->pose.t.norm();
        return;
    }
    // all points and lines with a truncated loss, as MonoDepthRelativePoseLineEstimator::refine_model
    refine_monodepth_relpose_lines(x1, x2, ones, ones, lines, opt.line_residual, model, 0.0, 1.0, bundle_opt, false,
                                   opt.line_weight, line_scale, reproj_scale);
}

void MonoDepthRelativePoseSegmentEstimator::generate_models(std::vector<MonoDepthTwoViewGeometry> *models) {
    models->clear();
    if (opt.segment_solver == 1) {
        if (S1.size() < 2)
            return;
        draw_sample(2, S1.size(), &segment_sample, rng);
        relpose_monodepth_2s(S1[segment_sample[0]], S1[segment_sample[1]], S2[segment_sample[0]], S2[segment_sample[1]],
                             models);
        return;
    }
    if (S1.empty() || x1.empty())
        return;
    const size_t segment = random_int(rng) % S1.size();
    const size_t point = random_int(rng) % x1.size();
    relpose_monodepth_1s1p(S1[segment], S2[segment], x1[point].homogeneous(), x2[point].homogeneous(), models);
}

} // namespace poselib
