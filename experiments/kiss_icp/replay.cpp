// Direct native pipeline replay of the historical packed PointCloud2 cache.
#include <kiss_icp/pipeline/KissICP.hpp>
#include <tbb/global_control.h>
#include <Eigen/Geometry>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
using Pose=Sophus::SE3d;
using Vec6=Eigen::Matrix<double,6,1>;
using Record=std::map<std::string,std::string>;
std::vector<Record> readcsv(const std::string &path) {
    std::ifstream f(path); if(!f)throw std::runtime_error("cannot open "+path);
    std::string line,s;std::getline(f,line);std::stringstream hs(line);std::vector<std::string> h;
    while(std::getline(hs,s,',')){if(!s.empty()&&s.back()=='\r')s.pop_back();h.push_back(s);}
    std::vector<Record> rows;
    while(std::getline(f,line)){std::stringstream ss(line);Record row;size_t j=0;while(std::getline(ss,s,',')){if(!s.empty()&&s.back()=='\r')s.pop_back();row[h.at(j++)]=s;}rows.push_back(row);}
    return rows;
}
double value(const Record &r,const std::string &k){return std::stod(r.at(k));}
void matrix(std::ofstream &f,const Pose &p){auto m=p.matrix();for(int i=0;i<4;i++)for(int j=0;j<4;j++)f<<','<<m(i,j);}
int main(int argc,char**argv) try {
    // Legacy arguments, optionally followed by min_range max_range max_points initial_threshold min_motion deskew.
    if(argc!=14 && argc!=20)throw std::runtime_error("expected 13 or 19 arguments");
    tbb::global_control control(tbb::global_control::max_allowed_parallelism,1);
    const auto frames=readcsv(argv[2]),preds=readcsv(argv[3]);
    int start=std::stoi(argv[4]),count=std::stoi(argv[5]);bool enabled=std::stoi(argv[7])!=0;
    Eigen::Vector3d up(std::stod(argv[8]),std::stod(argv[9]),std::stod(argv[10]));up.normalize();
    kiss_icp::pipeline::KISSConfig config;config.deskew=true;config.voxel_size=std::stod(argv[6]);
    if(argc==20) {
        config.min_range=std::stod(argv[14]);config.max_range=std::stod(argv[15]);
        config.max_points_per_voxel=std::stoi(argv[16]);config.initial_threshold=std::stod(argv[17]);
        config.min_motion_th=std::stod(argv[18]);int deskew=std::stoi(argv[19]);
        if(deskew!=0 && deskew!=1)throw std::invalid_argument("deskew must be 0 or 1");
        config.deskew=deskew!=0;
    }
    for(double x:{config.min_range,config.max_range,config.voxel_size,config.initial_threshold,config.min_motion_th,std::stod(argv[12]),std::stod(argv[13])})
        if(!std::isfinite(x))throw std::invalid_argument("nonfinite parameter");
    if(config.min_range<0 || config.max_range<=config.min_range || config.voxel_size<=0 || config.max_points_per_voxel<1 || config.initial_threshold<=0 || config.min_motion_th<0)
        throw std::invalid_argument("invalid KISS parameter bounds");
    if(start<0 || count<1 || start+count>int(frames.size()) || start+count>int(preds.size()))throw std::invalid_argument("invalid frame interval");
#ifdef WITH_WEAK
    config.weak.enabled=enabled;config.weak.up_world=up;
    config.weak.omega_translation=.5;config.weak.omega_open_translation=std::stod(argv[12]);config.weak.omega_rotation=std::stod(argv[13]);
    config.weak.dir_exist_min=0.; // selected PointNeXt trains class/bin only; auxiliary head is not a validity gate
#else
    if(enabled)throw std::runtime_error("original binary cannot enable correction");
#endif
    kiss_icp::pipeline::KissICP odom(config);
    std::cout<<"config min_range="<<config.min_range<<" max_range="<<config.max_range<<" voxel="<<config.voxel_size<<" max_points="<<config.max_points_per_voxel<<" initial_threshold="<<config.initial_threshold<<" min_motion="<<config.min_motion_th<<" deskew="<<config.deskew<<" open_omega="<<argv[12]<<" tunnel_omega=0.5 rotation_omega="<<argv[13]<<'\n';
    std::ifstream src(argv[1],std::ios::binary);if(!src)throw std::runtime_error("cannot open cache");
    const std::string out=argv[11];std::ofstream tum(out+".tum"),diag(out+"_diagnostics.csv"),poses(out+"_poses.csv");
    if(!tum||!diag||!poses)throw std::runtime_error("cannot create outputs");
    for(auto *f:{&tum,&diag,&poses})*f<<std::setprecision(17);
    diag<<"frame,timestamp,class_id,class_confidence,eligible,applied,weak_dofs,registration_ms,correction_us";
    for(auto prefix:{"xi_raw","xi_new"})for(auto ax:{"tx","ty","tz","rx","ry","rz"})diag<<','<<prefix<<'_'<<ax;
    for(auto prefix:{"motion_icp","motion_new"})for(auto ax:{"tx","ty","tz","yaw_log_gravity"})diag<<','<<prefix<<'_'<<ax;
    diag<<",xi_raw_yaw_gravity,xi_new_yaw_gravity";
    for(auto prefix:{"up_tangent","axis_tangent"})for(auto ax:{"x","y","z"})diag<<','<<prefix<<'_'<<ax;
    for(auto prefix:{"Pt","Pr"})for(int i=0;i<3;i++)for(int j=0;j<3;j++)diag<<','<<prefix<<i<<j;
    diag<<'\n';poses<<"frame";for(auto p:{"pred","icp","new"})for(int i=0;i<4;i++)for(int j=0;j<4;j++)poses<<','<<p<<i<<j;poses<<'\n';
    Pose previous,last2;double total_ms=0.;int applied_count=0;
    for(int k=0;k<count;++k) {
        int index=start+k;const auto &row=frames.at(index),&p=preds.at(index);
        size_t n=std::stoul(row.at("kept_points"));std::vector<char> packed(n*24);src.seekg(std::stoll(row.at("offset_bytes")));src.read(packed.data(),packed.size());
        if(!src)throw std::runtime_error("truncated scan");
        std::vector<Eigen::Vector3d> cloud;cloud.reserve(n);std::vector<double> ts;ts.reserve(n);
        for(size_t j=0;j<n;++j){float xyz[3];double t;std::memcpy(xyz,packed.data()+j*24,12);std::memcpy(&t,packed.data()+j*24+16,8);cloud.emplace_back(xyz[0],xyz[1],xyz[2]);ts.push_back(t);}
        if(ts.empty())throw std::runtime_error("empty scan");
        auto [low,high]=std::minmax_element(ts.begin(),ts.end());double lo=*low,hi=*high;
        if(!std::isfinite(lo)||!std::isfinite(hi)||hi<=lo)throw std::runtime_error("invalid point-time span");
        for(auto &t:ts)t=(t-lo)/(hi-lo);
        double stamp=value(row,"time_min")+(value(row,"time_max")-value(row,"time_min"))*.5;
        Pose pred=previous*odom.GetPredictionModel();
        if(k>=2 && (odom.GetPredictionModel().matrix()-(last2.inverse()*previous).matrix()).cwiseAbs().maxCoeff()>1e-12)throw std::runtime_error("prediction does not use corrected state");
#ifdef WITH_WEAK
        odom.weak_prediction.class_id=int(value(p,"class_id"));odom.weak_prediction.class_confidence=value(p,"class_confidence");
        odom.weak_prediction.dir_exist=value(p,"dir_exist_prob");odom.weak_prediction.dir_bin_confidence=value(p,"dir_bin_prob");
        odom.weak_prediction.axis_lidar=Eigen::Vector3d(value(p,"axis_lidar_x"),value(p,"axis_lidar_y"),value(p,"axis_lidar_z"));
#endif
        auto tick=std::chrono::steady_clock::now();odom.RegisterFrame(cloud,ts);
        double elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-tick).count();total_ms+=elapsed;
        Pose result=odom.poses().back(),icp=result;Vec6 raw=(pred.inverse()*result).log(),corrected=raw;
        Eigen::Vector3d u=pred.rotationMatrix().transpose()*up,axis=Eigen::Vector3d::Zero();
        Eigen::Matrix3d Pt=Eigen::Matrix3d::Zero(),Pr=Pt;bool applied=false;double micros=0.;
#ifdef WITH_WEAK
        const auto &d=odom.weak_diagnostics;icp=d.icp_pose;raw=d.raw;corrected=d.corrected;axis=d.axis_tangent;Pt=d.translation_projector;Pr=d.rotation_projector;applied=d.applied;micros=d.correction_us;
        if((d.new_pose.matrix()-result.matrix()).cwiseAbs().maxCoeff()>0.)throw std::runtime_error("state mismatch");
#endif
        if(!result.matrix().allFinite())throw std::runtime_error("nonfinite pose");
        if(applied)applied_count++;
        auto q=result.unit_quaternion();auto t=result.translation();tum<<stamp<<' '<<t.x()<<' '<<t.y()<<' '<<t.z()<<' '<<q.x()<<' '<<q.y()<<' '<<q.z()<<' '<<q.w()<<'\n';
        std::string dofs=applied?(int(value(p,"class_id"))==0?"tunnel_axis_translation":"horizontal_translation"):"none";
        diag<<index<<','<<stamp<<','<<p.at("class_id")<<','<<p.at("class_confidence")<<','<<p.at("eligible")<<','<<applied<<','<<dofs<<','<<elapsed<<','<<micros;
        for(auto v:{raw,corrected})for(int j=0;j<6;j++)diag<<','<<v[j];
        Eigen::Vector3d up_previous=previous.rotationMatrix().transpose()*up;
        for(auto pose:{icp,result}){Pose delta=previous.inverse()*pose;for(int j=0;j<3;j++)diag<<','<<delta.translation()[j];diag<<','<<up_previous.dot(delta.so3().log());}
        diag<<','<<u.dot(raw.tail<3>())<<','<<u.dot(corrected.tail<3>());
        for(auto v:{u,axis})for(int j=0;j<3;j++)diag<<','<<v[j];
        for(auto m:{Pt,Pr})for(int i=0;i<3;i++)for(int j=0;j<3;j++)diag<<','<<m(i,j);
        diag<<'\n';poses<<index;matrix(poses,pred);matrix(poses,icp);matrix(poses,result);poses<<'\n';
        if(k%100==99 || k+1==count){tum.flush();diag.flush();poses.flush();std::cout<<"progress="<<k+1<<"/"<<count<<" applied="<<applied_count<<"\n"<<std::flush;}
        last2=previous;previous=result;
    }
    std::cout<<"frames="<<count<<" applied="<<applied_count<<" registration_total_ms="<<total_ms<<" prediction_state_check=passed\n";
    return 0;
} catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
