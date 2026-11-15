// Synthetic integration check of map insertion and subsequent prediction state.
#include <kiss_icp/pipeline/KissICP.hpp>
#include <kiss_icp/core/Preprocessing.hpp>
#include <tbb/global_control.h>
#include <cassert>
#include <iostream>
#include <random>
int main(){
    tbb::global_control threads(tbb::global_control::max_allowed_parallelism,1);
    kiss_icp::pipeline::KISSConfig c;c.min_range=.1;c.voxel_size=.3;c.deskew=true;
    c.weak.enabled=true;c.weak.up_world=Eigen::Vector3d(.3,-.4,.8).normalized();
    kiss_icp::pipeline::KissICP odom(c);kiss_icp::VoxelHashMap expected(c.voxel_size,c.max_range,c.max_points_per_voxel);
    std::mt19937 gen(42);std::uniform_real_distribution<double> sample(-8,8);
    std::vector<Eigen::Vector3d> world;for(int i=0;i<2500;i++)world.emplace_back(sample(gen),sample(gen),sample(gen));
    int nonzero=0;
    for(int k=0;k<8;k++){
        Sophus::SE3d truth(Sophus::SO3d::exp(Eigen::Vector3d(.01*k,-.02*k,.03*k)),Eigen::Vector3d(.12*k,.03*k,.01*k));
        std::vector<Eigen::Vector3d> cloud;std::vector<double> timestamps;
        for(size_t j=0;j<world.size();j++){cloud.push_back(truth.inverse()*world[j]);timestamps.push_back(double(j)/(world.size()-1));}
        odom.weak_prediction.class_id=k%3;odom.weak_prediction.class_confidence=.9;odom.weak_prediction.dir_exist=.9;odom.weak_prediction.dir_bin_confidence=.7;odom.weak_prediction.axis_lidar=Eigen::Vector3d(.6,.8,0);
        const auto [deskewed,source]=odom.RegisterFrame(cloud,timestamps);
        const auto [keys,down]=odom.Voxelize(kiss_icp::Preprocess(deskewed,c.max_range,c.min_range));
        auto pose=odom.poses().back();expected.Update(down,pose);
        auto actual_points=odom.LocalMap(),expected_points=expected.Pointcloud();assert(actual_points.size()==expected_points.size());
        for(size_t j=0;j<actual_points.size();j++)assert((actual_points[j].array()==expected_points[j].array()).all());
        const auto &d=odom.weak_diagnostics;
        assert((pose.matrix().array()==d.new_pose.matrix().array()).all());
        if((d.corrected-d.raw).norm()>1e-10)nonzero++;
        if(k>=1){auto poses=odom.poses();auto prediction=poses[k-1].inverse()*poses[k];assert((prediction.matrix()-odom.GetPredictionModel().matrix()).norm()<1e-12);}
    }
    assert(nonzero>0);
    std::cout<<"PASS: 8 synthetic frames; map equals independent insertion with corrected poses at every frame; motion predictor uses corrected pose history; nonzero corrected frames="<<nonzero<<"\n";
}
