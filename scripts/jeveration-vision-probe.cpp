// Isolated native vision encoder qualification for the pinned Qwen3.5-4B export.
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace fs=std::filesystem;
constexpr size_t patches=1024, patch_dim=1536, features=256, hidden=2560;
void require(bool condition,const char* error){if(!condition)throw std::runtime_error(error);}
std::vector<float> read(const fs::path& path){
    std::vector<float> v(patches*patch_dim);
    std::ifstream f(path,std::ios::binary);
    require(bool(f.read(reinterpret_cast<char*>(v.data()),v.size()*sizeof(float))),"Missing or truncated pixels");
    require(f.peek()==std::char_traits<char>::eof(),"Trailing pixels");
    require(std::all_of(v.begin(),v.end(),[](float x){return std::isfinite(x)&&x>=-1&&x<=1;}),"Invalid normalized pixels");
    return v;
}
int main(int argc,char** argv){
    try{
        require(argc==5,"Usage: vision-probe MODEL first-patches second-patches NEW_OUTPUT_DIR");
        auto first=read(argv[2]),second=read(argv[3]);
        fs::path out=argv[4];require(fs::create_directory(out),"New output directory required");
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING,"jev-vision");
        Ort::SessionOptions opts;opts.SetIntraOpNumThreads(2);opts.DisableMemPattern();
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        OrtCUDAProviderOptions cuda{};cuda.device_id=0;cuda.gpu_mem_limit=4ULL*1024*1024*1024;
        cuda.arena_extend_strategy=1;cuda.cudnn_conv_algo_search=OrtCudnnConvAlgoSearchHeuristic;cuda.do_copy_in_default_stream=1;
        opts.AppendExecutionProvider_CUDA(cuda);
        opts.EnableProfiling((out/"vision-profile").c_str());
        auto start=std::chrono::steady_clock::now();
        Ort::Session session(env,fs::path(argv[1]).c_str(),opts);
        auto loaded=std::chrono::steady_clock::now();
        auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        std::array<std::vector<float>,3> results;
        const int64_t pd[]={patches,patch_dim}, gd[]={1,3};
        std::array<int64_t,3> grid{1,32,32};
        const char* names[]={"pixel_values","image_grid_thw"};const char* output="image_features";
        for(size_t i=0;i<3;i++){
            auto& pixels=i==1?second:first;
            std::array<Ort::Value,2> in{Ort::Value::CreateTensor<float>(mem,pixels.data(),pixels.size(),pd,2),
                Ort::Value::CreateTensor<int64_t>(mem,grid.data(),grid.size(),gd,2)};
            auto before=std::chrono::steady_clock::now();
            auto r=session.Run(Ort::RunOptions{nullptr},names,in.data(),2,&output,1);
            auto info=r[0].GetTensorTypeAndShapeInfo();
            require(info.GetElementType()==ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT&&info.GetShape()==std::vector<int64_t>{features,hidden},"Unexpected vision output");
            auto* ptr=r[0].GetTensorData<float>();results[i].assign(ptr,ptr+features*hidden);
            require(std::all_of(results[i].begin(),results[i].end(),[](float x){return std::isfinite(x);}),"Nonfinite features");
            std::cout<<"VISION_RUN "<<i<<" ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-before).count()<<std::endl;
        }
        require(results[0]==results[2],"Repeat not exact");
        float delta=0;double mean=0;
        for(size_t i=0;i<results[0].size();i++){auto d=std::abs(results[0][i]-results[1][i]);delta=std::max(delta,d);mean+=d;}
        require(delta>1e-3,"Vision features do not respond to images");
        for(int i=0;i<2;i++){
            std::ofstream f(out/("image_"+std::to_string(i)+".bin"),std::ios::binary);
            f.write(reinterpret_cast<const char*>(results[i].data()),results[i].size()*sizeof(float));
            require(bool(f),"Feature write failed");
        }
        Ort::AllocatorWithDefaultOptions a;auto profile=session.EndProfilingAllocated(a);
        std::cout<<"VISION_OK load_ms="<<std::chrono::duration<double,std::milli>(loaded-start).count()
            <<" max_delta="<<delta<<" mean_delta="<<mean/results[0].size()<<" repeat_exact=1 profile="<<profile.get()<<std::endl;
    }catch(const std::exception& e){std::cerr<<"VISION_FAILURE "<<e.what()<<std::endl;return 1;}
}
