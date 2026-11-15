#pragma once
#include <Eigen/Core>
#include <sophus/se3.hpp>
#include <chrono>
#include <stdexcept>

namespace kiss_icp::pipeline {
struct WeakConfig {
    bool enabled = false;
    double omega_translation = 0.5;
    double omega_open_translation = -1.; // -1 preserves legacy shared-weight behavior
    double omega_rotation = 0.5;
    double class_confidence_min = 0.5;
    double dir_exist_min = 0.5;
    double dir_bin_confidence_min = 0.0;
    // World gauge is the first scan's LiDAR frame, not assumed to be level.
    Eigen::Vector3d up_world = Eigen::Vector3d::Zero();
};
struct WeakPrediction {
    int class_id = 2;
    double class_confidence = 0.;
    double dir_exist = 0.;
    double dir_bin_confidence = 0.;
    Eigen::Vector3d axis_lidar = Eigen::Vector3d::Zero();
};
struct WeakDiagnostics {
    Eigen::Matrix<double,6,1> raw = Eigen::Matrix<double,6,1>::Zero();
    Eigen::Matrix<double,6,1> corrected = Eigen::Matrix<double,6,1>::Zero();
    Eigen::Matrix3d translation_projector = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d rotation_projector = Eigen::Matrix3d::Zero();
    Eigen::Vector3d up_tangent = Eigen::Vector3d::Zero();
    Eigen::Vector3d axis_tangent = Eigen::Vector3d::Zero();
    Sophus::SE3d predicted_pose, icp_pose, new_pose;
    bool applied = false;
    double correction_us = 0.;
};
inline Sophus::SE3d CorrectWeak(const Sophus::SE3d &pred, const Sophus::SE3d &icp,
                              const WeakConfig &cfg, const WeakPrediction &p,
                              WeakDiagnostics &diag) {
    const auto start=std::chrono::steady_clock::now();
    diag=WeakDiagnostics{};
    diag.predicted_pose=pred;diag.icp_pose=icp;
    diag.raw=(pred.inverse()*icp).log();diag.corrected=diag.raw;
    if(cfg.up_world.allFinite() && cfg.up_world.norm()>1e-12)
        diag.up_tangent=pred.rotationMatrix().transpose()*cfg.up_world.normalized();
    if(cfg.omega_translation<0 || cfg.omega_translation>1 || cfg.omega_rotation<0 || cfg.omega_rotation>1 ||
       (cfg.omega_open_translation!=-1. && (cfg.omega_open_translation<0 || cfg.omega_open_translation>1)))
        throw std::invalid_argument("omega must be within [0,1]");
    const double omega_t=(p.class_id==1 && cfg.omega_open_translation>=0)?cfg.omega_open_translation:cfg.omega_translation;
    bool eligible=cfg.enabled && p.class_confidence>=cfg.class_confidence_min;
    if(eligible && p.class_id==0 && p.dir_exist>=cfg.dir_exist_min && p.dir_bin_confidence>=cfg.dir_bin_confidence_min) {
        if(!p.axis_lidar.allFinite() || p.axis_lidar.norm()<1e-12) throw std::invalid_argument("invalid tunnel axis");
        // Both T_pred and T_ICP map current LiDAR coordinates to world.
        // xi=Log(T_pred^-1*T_ICP) is a right increment in the predicted current
        // LiDAR basis. d_world=R_pred*d_lidar; R_pred^T*d_world=d_lidar.
        // Translation of the frame origin must NOT enter this vector transform.
        diag.axis_tangent=p.axis_lidar.normalized();
        diag.translation_projector=diag.axis_tangent*diag.axis_tangent.transpose();
    } else if(eligible && p.class_id==1) {
        if(diag.up_tangent.norm()<.99) throw std::invalid_argument("Open-like requires measured world up");
        diag.rotation_projector=diag.up_tangent*diag.up_tangent.transpose();
        diag.translation_projector=Eigen::Matrix3d::Identity()-diag.rotation_projector;
    }
    diag.applied=(omega_t>0 && diag.translation_projector.squaredNorm()>0) ||
                 (cfg.omega_rotation>0 && diag.rotation_projector.squaredNorm()>0);
    // Preserve the original returned matrix exactly for disabled/nondegenerate/zero weight.
    Sophus::SE3d result=icp;
    if(diag.applied) {
        diag.corrected.head<3>()-=omega_t*diag.translation_projector*diag.raw.head<3>();
        diag.corrected.tail<3>()-=cfg.omega_rotation*diag.rotation_projector*diag.raw.tail<3>();
        result=pred*Sophus::SE3d::exp(diag.corrected);
    }
    diag.new_pose=result;
    diag.correction_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
    return result;
}
}
