#pragma once

#include "PoseLib/camera_pose.h"
#include "PoseLib/robust/estimators/relative_pose.h"
#include "PoseLib/robust/optim/twoview_lines.h"
#include "PoseLib/robust/sampling.h"
#include "PoseLib/types.h"

#include <vector>

namespace poselib {

// Two view relative pose from points and lines with depth (3D line directions in both views).
// Minimal solver (opt.twoview_solver):
//   0 - 1L3P, the upright relative pose problem with 1 line + 3 points (opt.upright_solver: 0 - Ding et al.
//       CVPR 2023, 1 - quadratic eigenvalue problem), both signs of d2 are tried
//   1 - 2L2P, rotation from 2 line directions + translation from 2 points (relpose_2l2p), pairs of lines with
//       an angle below 10 deg in view 1 are skipped
//   2 - 5pt (points only, lines are used only by the direction check and opt.line_refine)
// Direction check (opt.line_check_angle > 0, degrees): each hypothesis is tested against opt.line_check_num random
// line tracks before scoring and dropped unless R d1 is within opt.line_check_angle of +-d2 for all of them.
// Scoring and refinement use the points only (Sampson) unless opt.line_refine is set: then the MSAC score and the
// local optimization also use the lines (opt.line_residual, scaled by line_scale = max_error / sin(max_line_angle),
// weighted by opt.line_weight, see TwoViewLineRefiner). The lines are not counted in the sample size since their
// inlier ratio is not measured, i.e. sample_sz = number of sampled points and num_data = number of points.
//   x1, x2 - points in normalized image coordinates
//   L1, L2 - 3D line segments in the camera frames (depth * ray), arbitrary scale per view
class RelativePoseLineEstimator {
  public:
    RelativePoseLineEstimator(const RelativePoseOptions &opt, const std::vector<Point2D> &x1,
                              const std::vector<Point2D> &x2, const std::vector<Line3D> &L1,
                              const std::vector<Line3D> &L2)
        : sample_sz(opt.twoview_solver == 1 ? 2 : (opt.twoview_solver == 2 ? 5 : 3)), num_data(x1.size()), opt(opt),
          x1(x1), x2(x2), L1(L1), L2(L2), lines(make_twoview_lines(L1, L2)),
          line_scale(opt.max_error / std::sin(opt.max_line_angle * M_PI / 180.0)) {
        rng = opt.ransac.seed;
        x1s.resize(sample_sz);
        x2s.resize(sample_sz);
        sample.resize(sample_sz);
        line_sample.resize(2);
    }

    void generate_models(std::vector<CameraPose> *models);
    double score_model(const CameraPose &pose, size_t *inlier_count) const;
    void refine_model(CameraPose *pose) const;

    const size_t sample_sz; // number of sampled points
    const size_t num_data;

  private:
    void generate_models_1l3p(std::vector<CameraPose> *models);
    void generate_models_2l2p(std::vector<CameraPose> *models);
    void direction_check(std::vector<CameraPose> *models);

    const RelativePoseOptions &opt;
    const std::vector<Point2D> &x1, &x2;
    const std::vector<Line3D> &L1, &L2;
    const std::vector<TwoViewLine> lines;
    const double line_scale;

    RNG_t rng;
    std::vector<Eigen::Vector3d> x1s, x2s;
    std::vector<size_t> sample, line_sample;
};

// RePoseD (calibrated relative pose with monocular depths, RelativePoseMonoDepthEstimator) with lines with depth in
// the MSAC score and the local optimization (opt.line_refine, as in RelativePoseLineEstimator; the line residuals are
// in the units of the Sampson error). The minimal samples are those of RelativePoseMonoDepthEstimator.
// opt.line_residual 4, 5 add the line reprojection residual (see TwoViewLine), scaled as the point reprojection errors
// (sqrt(scale_reproj)) or, with opt.max_line_reproj_error, so that this threshold maps to the Sampson threshold
// (line_reproj_scale), 6, 7 also the line depth residual; they need line depths in the frame of the point depths.
// opt.line_solver selects the minimal samples: 0 - those of RelativePoseMonoDepthEstimator (3 points with depth),
// 1 - 1 line + 1 point with depth (relpose_monodepth_1l1p), 2 - 2 lines (relpose_monodepth_2l), 3 - 2 points with depth
// + 1 line direction (relpose_monodepth_2p1l). Without enough lines (or points) the samples of
// RelativePoseMonoDepthEstimator are used. For 1 and 2 up to 10 samples are drawn until a non-degenerate one is found
// (1L1P: the point at least 1 % of its distance from the line, 2L: see relpose_monodepth_2l). sample_sz is that of the
// points (fixed iteration counts are assumed).
//   x1, x2 - points in normalized image coordinates, d1, d2 - their depths
//   L1, L2 - 3D line segments in the camera frames (depth * ray), arbitrary scale per view
// Scale of the line reprojection (and depth) residuals to the units of the Sampson error: max_errors[1] / the line
// reprojection threshold (opt.max_line_reproj_error, or max_errors[0] if not set, which is sqrt(scale_reproj)).
inline double line_reproj_scale(const MonoDepthRelativePoseOptions &opt) {
    const double threshold = opt.max_line_reproj_error > 0.0 ? opt.max_line_reproj_error : opt.max_errors[0];
    return threshold > 0.0 ? opt.max_errors[1] / threshold : 0.0;
}

class MonoDepthRelativePoseLineEstimator {
  public:
    MonoDepthRelativePoseLineEstimator(const MonoDepthRelativePoseOptions &opt, const std::vector<Point2D> &x1,
                                       const std::vector<Point2D> &x2, const std::vector<double> &d1,
                                       const std::vector<double> &d2, const std::vector<Line3D> &L1,
                                       const std::vector<Line3D> &L2)
        : point_estimator(opt, x1, x2, d1, d2), sample_sz(point_estimator.sample_sz), num_data(x1.size()), opt(opt),
          x1(x1), x2(x2), d1(d1), d2(d2), L1(L1), L2(L2), lines(make_twoview_lines(L1, L2)),
          line_scale(opt.max_errors[1] / std::sin(opt.max_line_angle * M_PI / 180.0)),
          scale_reproj(opt.max_errors[0] > 0.0
                           ? (opt.max_errors[1] * opt.max_errors[1]) / (opt.max_errors[0] * opt.max_errors[0])
                           : 0.0),
          reproj_scale(line_reproj_scale(opt)) {
        rng = opt.ransac.seed;
    }

    void generate_models(std::vector<MonoDepthTwoViewGeometry> *models);
    double score_model(const MonoDepthTwoViewGeometry &model, size_t *inlier_count) const;
    void refine_model(MonoDepthTwoViewGeometry *model) const;

  private:
    RelativePoseMonoDepthEstimator point_estimator;

  public:
    const size_t sample_sz;
    const size_t num_data;

  private:
    const MonoDepthRelativePoseOptions &opt;
    const std::vector<Point2D> &x1, &x2;
    const std::vector<double> &d1, &d2;
    const std::vector<Line3D> &L1, &L2;
    const std::vector<TwoViewLine> lines;
    const double line_scale;
    const double scale_reproj;
    const double reproj_scale; // sqrt(scale_reproj), for the line reprojection residual
    RNG_t rng;
};

// Relative pose from points without depths and lines with depth in which the line depths of view 1 set the unit of the
// translation (MonoDepthTwoViewGeometry: t in that unit, scale = the scale of the line depths of view 2 relative to
// those of view 1, no shifts), so that the line depths of each view may have an arbitrary (unknown) scale. Minimal
// samples (opt.metric_line_solver, relpose_metric_lines.h): 0 - P3L (3 lines), 1 - 2L2P (2 lines + 2 points, pairs of
// lines within 10 deg of parallel in view 1 are skipped), 2 - 5P1L (5 points + 1 line); with too few lines 5P1L, without
// lines 5pt (unit t). The scale of each hypothesis is the median over the line endpoints of view 2 of the scale that
// maps the endpoint to the plane of the line in view 1, n1^T R^T (scale Y - t) = 0 (1 if none is positive).
// Score: Sampson error of the points, with opt.line_refine also the lines (opt.line_residual, as
// MonoDepthRelativePoseLineEstimator: the reprojection residual of line_residual 4, 5 maps the endpoints of view 1 with
// R X + t and those of view 2 with R^T (scale Y - t)). LO / refinement: MonoDepthRelPoseRefiner with the Sampson error
// only (scale_reproj = 0) and the line refiner. sample_sz is the number of sampled points (1 for P3L, for the iteration
// count only).
//   x1, x2 - points in normalized image coordinates
//   L1, L2 - 3D line segments in the camera frames (depth * ray), arbitrary scale per view
class MetricLineRelativePoseEstimator {
  public:
    MetricLineRelativePoseEstimator(const MonoDepthRelativePoseOptions &opt, const std::vector<Point2D> &x1,
                                    const std::vector<Point2D> &x2, const std::vector<Line3D> &L1,
                                    const std::vector<Line3D> &L2)
        : sample_sz(opt.metric_line_solver == 2 ? 5 : (opt.metric_line_solver == 1 ? 2 : 1)), num_data(x1.size()),
          opt(opt), x1(x1), x2(x2), L1(L1), L2(L2), lines(make_twoview_lines(L1, L2)), ones(x1.size(), 1.0),
          line_scale(opt.max_errors[1] / std::sin(opt.max_line_angle * M_PI / 180.0)),
          reproj_scale(line_reproj_scale(opt)) {
        rng = opt.ransac.seed;
        // samples of the selected solver (points, lines) and of the 5P1L / 5pt fallback (5 points)
        const int solver = opt.metric_line_solver;
        point_sample.resize(solver == 2 ? 5 : (solver == 1 ? 2 : 0));
        line_sample.resize(solver == 0 ? 3 : (solver == 1 ? 2 : 1));
        fallback_sample.resize(5);
        x1s.resize(5); // rays of the 5 point fallback / 5P1L sample, the first two those of 2L2P
        x2s.resize(5);
    }

    void generate_models(std::vector<MonoDepthTwoViewGeometry> *models);
    double score_model(const MonoDepthTwoViewGeometry &model, size_t *inlier_count) const;
    void refine_model(MonoDepthTwoViewGeometry *model) const;
    // the scale of the line depths of view 2 for the pose (see above)
    double initial_scale(const CameraPose &pose) const;

    const size_t sample_sz;
    const size_t num_data;

  private:
    const MonoDepthRelativePoseOptions &opt;
    const std::vector<Point2D> &x1, &x2;
    const std::vector<Line3D> &L1, &L2;
    const std::vector<TwoViewLine> lines;
    const std::vector<double> ones; // dummy point depths of the refiner (unused with scale_reproj = 0)
    const double line_scale;
    const double reproj_scale;
    RNG_t rng;
    std::vector<size_t> point_sample, line_sample, fallback_sample;
    std::vector<Eigen::Vector3d> x1s, x2s;
};

// RePoseD with the minimal samples from matched segments with depth (opt.segment_solver), the score and the refinement
// are those of RelativePoseMonoDepthEstimator (points only). A segment is two 3D-3D point matches.
//   0 - 1S1P: 1 segment + 1 point without its depth (relpose_monodepth_1s1p)
//   1 - 2S: 2 segments (relpose_monodepth_2s)
//   x1, x2 - points in normalized image coordinates, d1, d2 - their depths
//   S1, S2 - matched 3D segments in the camera frames (depth * ray), S1[k].X1 matches S2[k].X1 and S1[k].X2 S2[k].X2
class MonoDepthRelativePoseSegmentEstimator {
  public:
    MonoDepthRelativePoseSegmentEstimator(const MonoDepthRelativePoseOptions &opt, const std::vector<Point2D> &x1,
                                          const std::vector<Point2D> &x2, const std::vector<double> &d1,
                                          const std::vector<double> &d2, const std::vector<Line3D> &S1,
                                          const std::vector<Line3D> &S2)
        : point_estimator(opt, x1, x2, d1, d2), sample_sz(2), num_data(x1.size()), opt(opt), x1(x1), x2(x2), S1(S1),
          S2(S2) {
        rng = opt.ransac.seed;
        segment_sample.resize(2);
    }

    void generate_models(std::vector<MonoDepthTwoViewGeometry> *models);
    double score_model(const MonoDepthTwoViewGeometry &model, size_t *inlier_count) const {
        return point_estimator.score_model(model, inlier_count);
    }
    void refine_model(MonoDepthTwoViewGeometry *model) const { point_estimator.refine_model(model); }

  private:
    RelativePoseMonoDepthEstimator point_estimator;

  public:
    const size_t sample_sz;
    const size_t num_data;

  private:
    const MonoDepthRelativePoseOptions &opt;
    const std::vector<Point2D> &x1, &x2;
    const std::vector<Line3D> &S1, &S2;

    RNG_t rng;
    std::vector<size_t> segment_sample;
};

} // namespace poselib
