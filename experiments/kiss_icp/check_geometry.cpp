#include "WeakCorrection.hpp"
#include <Eigen/Geometry>
#include <cassert>
#include <iostream>
using namespace kiss_icp::pipeline;
int main(){
    using V6=Eigen::Matrix<double,6,1>;V6 xi;xi<<.3,-.2,.1,.07,-.09,.11;
    Sophus::SE3d pred(Sophus::SO3d::exp(Eigen::Vector3d(.8,-.3,.5)),Eigen::Vector3d(40,-20,8));
    auto icp=pred*Sophus::SE3d::exp(xi);WeakConfig cfg;cfg.enabled=true;cfg.up_world=Eigen::Vector3d(.2,-.4,.9).normalized();
    WeakPrediction p;p.class_id=1;p.class_confidence=.9;p.dir_exist=.9;p.dir_bin_confidence=.4;WeakDiagnostics d;
    CorrectWeak(pred,icp,cfg,p,d);Eigen::Vector3d u=pred.rotationMatrix().transpose()*cfg.up_world;
    assert(std::abs(u.dot(d.corrected.head<3>())-u.dot(xi.head<3>()))<1e-12);
    assert(((Eigen::Matrix3d::Identity()-u*u.transpose())*d.corrected.head<3>()-.5*(Eigen::Matrix3d::Identity()-u*u.transpose())*xi.head<3>()).norm()<1e-12);
    assert(((Eigen::Matrix3d::Identity()-u*u.transpose())*(d.corrected.tail<3>()-xi.tail<3>())).norm()<1e-12);
    assert(std::abs(u.dot(d.corrected.tail<3>())-.5*u.dot(xi.tail<3>()))<1e-12);
    assert((d.translation_projector*d.translation_projector-d.translation_projector).norm()<1e-12);
    auto worldChange=Sophus::SE3d(Sophus::SO3d::exp(Eigen::Vector3d(-.4,.7,.2)),Eigen::Vector3d(-300,40,9));
    auto cfg2=cfg;cfg2.up_world=worldChange.rotationMatrix()*cfg.up_world;WeakDiagnostics d2;
    CorrectWeak(worldChange*pred,worldChange*icp,cfg2,p,d2);assert((d2.corrected-d.corrected).norm()<1e-12);
    p.class_id=0;p.axis_lidar=Eigen::Vector3d(.6,.8,0);CorrectWeak(pred,icp,cfg,p,d);
    assert((d.corrected.tail<3>()-xi.tail<3>()).norm()<1e-12);
    assert((d.corrected.head<3>()-(xi.head<3>()-.5*p.axis_lidar*p.axis_lidar.dot(xi.head<3>()))).norm()<1e-12);
    p.axis_lidar=-p.axis_lidar;CorrectWeak(pred,icp,cfg,p,d2);assert((d.corrected-d2.corrected).norm()<1e-12);
    cfg.omega_translation=.2;cfg.omega_rotation=.9;CorrectWeak(pred,icp,cfg,p,d);assert((d.corrected.tail<3>()-xi.tail<3>()).norm()<1e-12);
    p.class_id=1;CorrectWeak(pred,icp,cfg,p,d);
    assert(((Eigen::Matrix3d::Identity()-u*u.transpose())*d.corrected.head<3>()-.8*(Eigen::Matrix3d::Identity()-u*u.transpose())*xi.head<3>()).norm()<1e-12);
    assert(std::abs(u.dot(d.corrected.tail<3>())-.1*u.dot(xi.tail<3>()))<1e-12);
    p.class_id=2;auto out=CorrectWeak(pred,icp,cfg,p,d);assert((out.matrix().array()==icp.matrix().array()).all()&&!d.applied);
    p.class_id=1;cfg.enabled=false;out=CorrectWeak(pred,icp,cfg,p,d);assert((out.matrix().array()==icp.matrix().array()).all()&&!d.applied);
    cfg.enabled=true;cfg.omega_translation=0;cfg.omega_rotation=0;out=CorrectWeak(pred,icp,cfg,p,d);assert((out.matrix().array()==icp.matrix().array()).all()&&!d.applied);
    cfg.omega_translation=.5;cfg.omega_rotation=.5;p.class_confidence=.1;out=CorrectWeak(pred,icp,cfg,p,d);assert((out.matrix().array()==icp.matrix().array()).all()&&!d.applied);
    p.class_confidence=.9;cfg.up_world.setZero();bool threw=false;try{CorrectWeak(pred,icp,cfg,p,d);}catch(const std::invalid_argument&){threw=true;}assert(threw);
    std::cout<<"PASS: tilted gravity, Open xy/yaw, Tunnel axis/sign, SE3 right tangent, world gauge invariance, independent weights, nondeg/disabled/zero bitwise pass-through, confidence, missing gravity\n";
}
