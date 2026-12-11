// Native graph-ABI qualification only. Synthetic visual embeddings, not image editing.
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <fstream>
#include <stdexcept>
#include <vector>
namespace fs=std::filesystem;
#ifndef JEV_GRID
#define JEV_GRID 16
#endif
#ifndef JEV_AFTER
#define JEV_AFTER 16
#endif
constexpr int64_t H=2560, N=128, head=4, rows=JEV_GRID, cols=JEV_GRID, after=JEV_AFTER;
static_assert(rows>=2&&rows<=16&&after>=1&&after<=128);
constexpr int64_t image_tokens=rows*cols, length=head+image_tokens+after+N;
void require(bool ok,const char* reason){if(!ok)throw std::runtime_error(reason);}
// Single unpadded image prefix, following official prompts.build_prefix/decide.
std::vector<int64_t> positions(bool spatial){
    std::vector<int64_t> pos(3*length);
    for(int axis=0;axis<3;axis++)for(int64_t i=0;i<length;i++){
        int64_t value=i;
        if(spatial&&i>=head){
            if(i<head+image_tokens){
                const int64_t cell=i-head;
                value=head+(axis==0?0:axis==1?cell/cols:cell%cols);
            }else value=head+std::max(rows,cols)+i-head-image_tokens;
        }
        pos[axis*length+i]=value;
    }
    return pos;
}
void test_positions(){
    auto p=positions(true);
    require(p.size()==3*length,"wrong position shape");
    auto at=[&](int axis,int64_t i){return p[axis*length+i];};
    require(at(0,head)==head&&at(1,head)==head&&at(2,head)==head,"first image cell");
    require(at(0,head+cols+1)==head&&at(1,head+cols+1)==head+1&&at(2,head+cols+1)==head+1,"row/column positions");
    require(at(0,head+cols-1)==head&&at(1,head+cols-1)==head&&at(2,head+cols-1)==head+cols-1,"axis distinction");
    for(int axis=0;axis<3;axis++){
        require(at(axis,head+image_tokens)==head+rows,"text resumes at compressed position");
        require(at(axis,length-N)==head+rows+after,"decision continuation");
        require(at(axis,length-1)==head+rows+after+N-1,"decision end");
    }
}
int main(int argc,char** argv){
    try{
        test_positions();
        if(argc==1){std::cout<<"Position contract passed\n";return 0;}
        require(argc==3||argc==5,"Usage: prefix-probe MODEL_DIR NEW_PROFILE_DIR [VISION_A VISION_B]");
        fs::path model=argv[1],out=argv[2];require(fs::create_directory(out),"New profile directory required");
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING,"jev-prefix-abi");
        auto memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        std::array<std::vector<float>,3> hidden;
        for(auto& h:hidden){
            h.resize(length*H);
            for(size_t i=0;i<h.size();i++)h[i]=float(.1*std::sin(i*.001));
        }
        // Change only the synthetic vision cells in one lane.
        for(int64_t i=head*H;i<(head+image_tokens)*H;i++)hidden[1][i]+=float(.1*std::cos(i*.002));
        // Optional real encoder features replace only the visual span.
        // Text and decision states remain synthetic in this ABI probe.
        if(argc==5){
            for(size_t lane=0;lane<hidden.size();lane++){
                std::ifstream f(argv[lane==1?4:3],std::ios::binary);
                auto* dst=hidden[lane].data()+head*H;
                require(bool(f.read(reinterpret_cast<char*>(dst),image_tokens*H*sizeof(float))),"Missing/truncated vision features");
                require(f.peek()==std::char_traits<char>::eof(),"Trailing vision features");
                require(std::all_of(dst,dst+image_tokens*H,[](float x){return std::isfinite(x);}),"Nonfinite vision features");
            }
        }
        auto spatial=positions(true),flat=positions(false);
        auto start=std::chrono::steady_clock::now();
        for(int chunk=0;chunk<8;chunk++){
            Ort::SessionOptions opts;
            opts.SetIntraOpNumThreads(2);opts.DisableMemPattern();
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            OrtCUDAProviderOptions cuda{};cuda.device_id=0;cuda.gpu_mem_limit=4ULL*1024*1024*1024;
            cuda.arena_extend_strategy=1;cuda.cudnn_conv_algo_search=OrtCudnnConvAlgoSearchHeuristic;cuda.do_copy_in_default_stream=1;
            opts.AppendExecutionProvider_CUDA(cuda);
            auto prefix=(out/("chunk_"+std::to_string(chunk))).string();
            opts.EnableProfiling(prefix.c_str());
            auto path=model/"backbone_int8"/("chunk_"+std::to_string(chunk)+".onnx");
            Ort::Session session(env,path.c_str(),opts);
            const int64_t hs[]={1,length,H},ps[]={3,1,length};
            const char* names[]={"hidden_in","position_ids"};const char* output=chunk==7?"hidden":"hidden_out";
            for(size_t lane=0;lane<hidden.size();lane++){
                auto& pos=lane==2?flat:spatial;
                std::array<Ort::Value,2> inputs{
                    Ort::Value::CreateTensor<float>(memory,hidden[lane].data(),hidden[lane].size(),hs,3),
                    Ort::Value::CreateTensor<int64_t>(memory,pos.data(),pos.size(),ps,3)};
                auto r=session.Run(Ort::RunOptions{nullptr},names,inputs.data(),2,&output,1);
                auto info=r[0].GetTensorTypeAndShapeInfo();
                require(info.GetElementType()==ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,"wrong dtype");
                require(info.GetShape()==std::vector<int64_t>{1,chunk==7?N:length,H},"unexpected output shape");
                auto* data=r[0].GetTensorData<float>();
                hidden[lane].assign(data,data+info.GetElementCount());
                require(std::all_of(hidden[lane].begin(),hidden[lane].end(),[](float v){return std::isfinite(v);}),"nonfinite output");
            }
            Ort::AllocatorWithDefaultOptions a;auto profile=session.EndProfilingAllocated(a);
            std::cout<<"CHUNK "<<chunk<<" lanes=3 profile="<<profile.get()<<std::endl;
        }
        auto delta=[&](size_t lane){float d=0;for(size_t i=0;i<hidden[0].size();i++)d=std::max(d,std::abs(hidden[0][i]-hidden[lane][i]));return d;};
        for(size_t lane=0;lane<hidden.size();lane++){
            std::ofstream f(out/("lane_"+std::to_string(lane)+".bin"),std::ios::binary);
            f.write(reinterpret_cast<const char*>(hidden[lane].data()),hidden[lane].size()*sizeof(float));
            require(bool(f),"output write failed");
        }
        auto vision_delta=delta(1),rope_delta=delta(2);
        require(vision_delta>1e-3f&&rope_delta>1e-3f,"missing input or position sensitivity");
        std::cout<<"PREFIX_ABI_OK sequence="<<length<<" vision_tokens="<<image_tokens<<" vision_delta="<<vision_delta
            <<" rope_delta="<<rope_delta<<" ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<std::endl;
    }catch(const std::exception& e){std::cerr<<"PREFIX_FAILURE "<<e.what()<<std::endl;return 1;}
}
