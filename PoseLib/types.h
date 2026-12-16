// Copyright (c) 2021, Viktor Larsson
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//     * Redistributions of source code must retain the above copyright
//       notice, this list of conditions and the following disclaimer.
//
//     * Redistributions in binary form must reproduce the above copyright
//       notice, this list of conditions and the following disclaimer in the
//       documentation and/or other materials provided with the distribution.
//
//     * Neither the name of the copyright holder nor the
//       names of its contributors may be used to endorse or promote products
//       derived from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL COPYRIGHT HOLDERS OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
// ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#pragma once

#include "alignment.h"

#include <Eigen/Dense>
#include <limits>
#include <vector>

namespace poselib {

struct RansacOptions {
    size_t max_iterations = 100000;
    size_t min_iterations = 1000;
    double dyn_num_trials_mult = 3.0;
    double success_prob = 0.9999;
    unsigned long seed = 0;
    // If we should use PROSAC sampling. Assumes data is sorted
    bool progressive_sampling = false;
    size_t max_prosac_iterations = 100000;
    // Whether to treat the input 'best_model' as an initial model and score it before running the main RANSAC loop
    bool score_initial_model = false;
};

struct RansacStats {
    size_t refinements = 0;
    size_t iterations = 0;
    size_t num_inliers = 0;
    double inlier_ratio = 0;
    double model_score = std::numeric_limits<double>::max();
};

struct BundleOptions {
    size_t max_iterations = 100;
    enum LossType {
        TRIVIAL,
        TRUNCATED,
        HUBER,
        CAUCHY,
        // This is truncated loss for the hybrid optimizer introduced as extension to Ding. et al. ICCV 2025
        TRUNCATED_CAUCHY,
        // This is the TR-IRLS scheme from Le and Zach, 3DV 2021
        TRUNCATED_LE_ZACH
    } loss_type = LossType::CAUCHY;
    double loss_scale = 1.0;
    double gradient_tol = 1e-12;
    double step_tol = 1e-8;
    double relative_cost_tol = 1e-10;
    double initial_lambda = 1e-3;
    double min_lambda = 1e-10;
    double max_lambda = 1e10;
    bool verbose = false;

    enum LambdaUpdateType {
        NIELSEN,
        FIXED_FACTOR,
    } lambda_update = LambdaUpdateType::NIELSEN;
    double lambda_factor = 10.0; // for FIXED_FACTOR

    enum DampingType {
        LEVENBERG,
        MARQUARDT,
    } damping = DampingType::LEVENBERG;

    bool refine_focal_length = false;
    bool refine_extra_params = false;
    bool refine_principal_point = false;
};

struct BundleStats {
    size_t iterations = 0;
    double initial_cost;
    double cost;
    double lambda;
    double nu = 2.0; // Nielsen step size multiplier
    size_t invalid_steps;
    double step_norm;
    double grad_norm;
};

// Options for robust estimators
struct AbsolutePoseOptions {
    RansacOptions ransac;
    BundleOptions bundle;

    double max_error = 12.0;
    // For problems with multiple types of residuals, we can have different max errors for each type
    // If not set, max_error is used for all residuals
    std::vector<double> max_errors = {};

    // Only applicable for pure PnP problems (central, 2D-3D points only)
    bool estimate_focal_length = false;
    bool estimate_extra_params = false;

    // Minimum (effective) field-of-view to accept when estimating focal length
    // in degrees. Effective means based on the image points supplied
    // and not on the actual image size.
    // Setting to 0 (or negative) disables checking.
    double min_fov = 5.0; // circa 500mm lens 35mm-equivalent
};

// Lines with depth (3D-3D line matches) in two view relative pose (estimate_relative_pose_lines,
// estimate_monodepth_relative_pose_lines), see TwoViewLine in robust/optim/twoview_lines.h
struct TwoViewLineOptions {
    // Lines also in the MSAC score, the local optimization and the final refinement (otherwise points only)
    bool line_refine = false;
    // With line_refine: false keeps the lines out of the MSAC score (points only, Sampson), so that they are used only
    // in the local optimization and the final refinement
    bool line_score = true;
    // With line_refine and line_score: false leaves the line reprojection (and depth) terms out of the MSAC score, so
    // that plane + reprojection scores with the plane terms only (the reprojection is used in LO and refinement)
    bool line_score_reproj = true;
    // With line_refine and line_score: false leaves the direction term out of the MSAC score (it is used in LO and
    // refinement), e.g. direction + plane scores with the plane terms only
    bool line_score_dir = true;
    // Line threshold (deg), mapped to the point (Sampson) threshold: line residuals are scaled by
    // max_error / sin(max_line_angle)
    double max_line_angle = 2.0;
    // Weight of the line score and residuals
    double line_weight = 1.0;
    // 0 - direction (R d1) x d2, 1 - plane (n2^T R d1, n1^T R^T d2), 2 - both,
    // 3 - plane with separately robustified components, 4-8 with the line reprojection (and depth), see
    // robust/optim/twoview_lines.h (8 - direction + plane + reprojection)
    int line_residual = 0;
};

struct RelativePoseOptions : TwoViewLineOptions {
    RansacOptions ransac;
    BundleOptions bundle;

    // Inlier threshold
    double max_error = 1.0;

    // TODO: refactor estimate_relative_pose to similarly to estimate_absolute_pose have a single entry point
    // bool estimate_focal_length = false;
    // bool estimate_extra_params = false;
    // bool shared_intrinsics = false;
    bool tangent_sampson = false;

    // Whether we should use real focal length checking: https://arxiv.org/abs/2311.16304
    // Assumes that principal points of both cameras are at origin.
    bool real_focal_check = false;

    // Minimal solver of estimate_relative_pose_lines: 0 - 1L3P (1 line direction + 3 points, upright solver),
    // 1 - 2L2P (rotation from 2 line directions, translation from 2 points), 2 - 5pt
    int twoview_solver = 0;
    // Upright solver of 1L3P: 0 - Ding et al. CVPR 2023 (relpose_upright_3pt), 1 - QEP (relpose_upright_3pt_qep)
    int upright_solver = 0;
    // Direction check (deg, 0 off): hypotheses are dropped before scoring unless R d1 is within line_check_angle of
    // +-d2 for line_check_num random line tracks
    double line_check_angle = 0.0;
    size_t line_check_num = 1;
};

struct HybridPoseOptions {
    RansacOptions ransac;
    BundleOptions bundle;

    // Inlier thresholds for 2D-3D and 2D-2D correspondences (in this order)
    std::array<double, 2> max_errors = {12.0, 1.0};
};

struct MonoDepthRelativePoseOptions : TwoViewLineOptions {
    RansacOptions ransac;
    BundleOptions bundle;

    // Inlier thresholds for reprojection error and epipolar error (in this order)
    // Used for hybrid scoring in MonoDepth estimators
    std::array<double, 2> max_errors = {12.0, 1.0};

    // Whether to estimate the shifts in the calibrated relative pose with monodepth.
    bool estimate_shift = false;
    // The weight of the Sampson error compared to the reprojection error used by the monodepth estimators, which use
    // hybrid errors for LO.
    float weight_sampson = 1.0;
    // Minimal solver of estimate_monodepth_relative_pose_segments: 0 - 1S1P (relpose_monodepth_1s1p), 1 - 2S
    // (relpose_monodepth_2s)
    int segment_solver = 0;
    // Minimal solver of estimate_monodepth_relative_pose_lines (MonoDepthRelativePoseLineEstimator): 0 - RePoseD (3
    // points with depth), 1 - 1L1P (relpose_monodepth_1l1p), 2 - 2L (relpose_monodepth_2l), 3 - 2P1L
    // (relpose_monodepth_2p1l). 1 and 2 need the line depths in the frame of the point depths.
    int line_solver = 0;
    // Inlier threshold of the line reprojection (and line depth) residuals of estimate_monodepth_relative_pose_lines
    // (line_residual 4-7), in the units of max_errors; 0 - the point reprojection threshold max_errors[0].
    double max_line_reproj_error = 0.0;
    // Minimal solver of estimate_metric_relative_pose_lines (MetricLineRelativePoseEstimator, no point depths, the
    // line depths of view 1 set the unit of t): 0 - P3L (3 lines), 2 - 5P1L (5 points + 1 line), 3 - 2L (2 lines with
    // depth in both views), 4 - 1L3P (1 such line + 3 points), see relpose_metric_lines.h (1 is not used)
    int metric_line_solver = 0;
};

// Three view relative pose (estimate_threeview_relative_pose), see ThreeViewEstimator
struct ThreeViewOptions : TwoViewLineOptions {
    RansacOptions ransac;
    BundleOptions bundle;

    // Inlier thresholds for reprojection error and Sampson error (in this order). The reprojection threshold only
    // sets the relative weight of the reprojection errors in the refinement.
    std::array<double, 2> max_errors = {12.0, 1.0};

    // Minimal solver: 0 - 5pt + P3P, 1 - RePoseD (3 points with depths, P3P to views 2 and 3), 2 - 2-SIFT (2 oriented
    // features, every feature is assumed to have the same scale in all views)
    int threeview_solver = 0;
    // Residuals of the LO and the final refinement, 0 switches a term off. The lines are switched by line_refine.
    double weight_sampson = 1.0;
    double weight_reproj = 0.0;
};

struct HomographyOptions {
    RansacOptions ransac;
    BundleOptions bundle;

    double max_error = 1.0;
};

typedef Eigen::Vector2d Point2D;
typedef Eigen::Vector3d Point3D;

// Used to store pairwise matches for generalized pose estimation
struct PairwiseMatches {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    size_t cam_id1, cam_id2;
    std::vector<Point2D> x1, x2;
};

struct Line2D {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Line2D() {}
    Line2D(const Eigen::Vector2d &e1, const Eigen::Vector2d &e2) : x1(e1), x2(e2) {}
    Eigen::Vector2d x1, x2;
};
struct Line3D {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Line3D() {}
    Line3D(const Eigen::Vector3d &e1, const Eigen::Vector3d &e2) : X1(e1), X2(e2) {}
    Eigen::Vector3d X1, X2;
};

// Oriented features matched in three views for the 2-SIFT solver: a point and a line through it per view, e.g. the
// orientation of a SIFT feature or a matched line with a point on it
struct ThreeViewFeatures {
    std::vector<Point2D> x[3];
    std::vector<Line2D> l[3];
};

// Options for hybrid RANSAC with multiple data types and minimal solvers.
// Extends RansacOptions with per-type thresholds.
struct HybridRansacOptions {
    size_t max_iterations = 100000;
    size_t min_iterations = 1000;
    double dyn_num_trials_mult = 3.0;
    double success_prob = 0.9999;
    unsigned long seed = 0;

    // Per-data-type error thresholds (unsquared, in pixels)
    // e.g., {max_reproj_error, max_line_error} for points and lines
    std::vector<double> max_errors;

    // Per-data-type weights for MSAC scoring (optional)
    // If empty, all types are weighted equally
    std::vector<double> data_type_weights;
};

// Statistics returned by hybrid RANSAC
struct HybridRansacStats {
    size_t iterations = 0;
    size_t refinements = 0;
    size_t num_inliers = 0;
    double inlier_ratio = 0.0;
    double model_score = std::numeric_limits<double>::max();

    // Per-data-type statistics
    std::vector<size_t> num_inliers_per_type;
    std::vector<double> inlier_ratios;

    // Per-solver statistics
    std::vector<size_t> num_iterations_per_solver;
    int best_solver_type = -1;
};

} // namespace poselib
