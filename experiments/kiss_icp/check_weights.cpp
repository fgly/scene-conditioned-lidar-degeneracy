// Independent class weights: varying Open must leave Tunnel at 0.5 and yaw unchanged.
#include "WeakCorrection.hpp"
#include <Eigen/Geometry>
#include <cassert>
#include <iostream>
using namespace kiss_icp::pipeline;
int main(){
    using V6=Eigen::Matrix<double,6,1>;V6 xi;xi<<.3,-.2,.1,.07,-.09,.11;
    Sophus::SE3d pred(Sophus::SO3d::exp(Eigen::Vector3d(.8,-.3,.5)),Eigen::Vector3d(40,-20,8));
    auto icp=pred*Sophus::SE3d::exp(xi);WeakConfig c;c.enabled=true;c.up_world=Eigen::Vector3d(.2,-.4,.9).normalized();
    c.omega_translation=.5;c.omega_open_translation=.1;c.omega_rotation=0.;c.dir_exist_min=0;
    WeakPrediction p;p.class_confidence=.9;p.class_id=1;p.axis_lidar=Eigen::Vector3d(.6,.8,0);WeakDiagnostics d;
    CorrectWeak(pred,icp,c,p,d);Eigen::Vector3d u=pred.rotationMatrix().transpose()*c.up_world;
    Eigen::Matrix3d h=Eigen::Matrix3d::Identity()-u*u.transpose();
    assert((d.corrected.head<3>()-(xi.head<3>()-.1*h*xi.head<3>())).norm()<1e-12);
    assert((d.corrected.tail<3>()-xi.tail<3>()).norm()<1e-12);
    p.class_id=0;CorrectWeak(pred,icp,c,p,d);auto axis=p.axis_lidar.normalized();
    assert((d.corrected.head<3>()-(xi.head<3>()-.5*axis*axis.dot(xi.head<3>()))).norm()<1e-12);
    p.class_id=1;c.omega_open_translation=0.;auto zero=CorrectWeak(pred,icp,c,p,d);
    assert((zero.matrix().array()==icp.matrix().array()).all()&&!d.applied);
    c.omega_open_translation=.5;p.class_id=2;auto nondeg=CorrectWeak(pred,icp,c,p,d);
    assert((nondeg.matrix().array()==icp.matrix().array()).all()&&!d.applied);
    std::cout<<"PASS: Open0.1/Tunnel0.5, tilted gravity, no rotation suppression, Open0 and Nondeg exact ICP\n";
}
