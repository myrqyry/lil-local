// Standalone native qualification only; never loaded into OBS.
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace fs=std::filesystem;
constexpr int64_t N=128,H=2560,K=8192,D=64,C=77;
using Clock=std::chrono::steady_clock;
double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
template<class T> std::vector<T> read(std::istream& f,size_t n){
 std::vector<T> v(n);if(!f.read(reinterpret_cast<char*>(v.data()),n*sizeof(T)))throw std::runtime_error("Truncated input");return v;
}
template<class T> Ort::Value tensor(std::vector<T>& v,std::initializer_list<int64_t> dims){
 auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
 return Ort::Value::CreateTensor<T>(mem,v.data(),v.size(),dims.begin(),dims.size());
}
template<class... T> std::vector<Ort::Value> inputs(T&&... values){
 std::vector<Ort::Value> r;r.reserve(sizeof...(T));(r.emplace_back(std::forward<T>(values)),...);return r;
}
struct Engine{
 Ort::Env env{ORT_LOGGING_LEVEL_WARNING,"jeveration-native"};
 fs::path model,work,experimental_backbone;
 std::vector<float> run(const std::string& graph,std::initializer_list<const char*> names,std::vector<Ort::Value> in,const char* output,size_t count){
  auto start=Clock::now();
  Ort::SessionOptions opts;
  opts.SetIntraOpNumThreads(2);
  opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  opts.DisableMemPattern();
  OrtCUDAProviderOptions cuda{};
  cuda.device_id=0;cuda.gpu_mem_limit=4ULL*1024*1024*1024;
  cuda.arena_extend_strategy=1;cuda.cudnn_conv_algo_search=OrtCudnnConvAlgoSearchHeuristic;cuda.do_copy_in_default_stream=1;
  opts.AppendExecutionProvider_CUDA(cuda);
  const auto prefix=(work/(fs::path(graph).stem().string()+"-profile")).string();
  opts.EnableProfiling(prefix.c_str());
  const auto& root=(!experimental_backbone.empty()&&graph.rfind("backbone_int8/",0)==0)?experimental_backbone:model;
  Ort::Session session(env,(root/graph).c_str(),opts);
  auto loaded=Clock::now();
  auto out=session.Run(Ort::RunOptions{nullptr},names.begin(),in.data(),in.size(),&output,1);
  auto finished=Clock::now();
  if(out[0].GetTensorTypeAndShapeInfo().GetElementCount()!=count)throw std::runtime_error("Unexpected tensor count: "+graph);
  const auto* ptr=out[0].GetTensorData<float>();
  std::vector<float> result(ptr,ptr+count);
  if(!std::all_of(result.begin(),result.end(),[](float x){return std::isfinite(x);}))throw std::runtime_error("Nonfinite graph output: "+graph);
  Ort::AllocatorWithDefaultOptions allocator;
  auto profile=session.EndProfilingAllocated(allocator);
  std::cout<<"GRAPH "<<graph<<" load_ms="<<ms(start,loaded)<<" run_ms="<<ms(loaded,finished)<<" profile="<<profile.get()<<std::endl;
  return result;
 }
};
int main(int argc,char** argv){
 if(argc!=4&&argc!=5&&argc!=6){std::cerr<<"usage: native-smoke MODEL_DIR INPUT_BIN OUTPUT_DIR [EXPERIMENTAL_BACKBONE_DIR [VISION_FEATURES_BIN]]\n";return 2;}
 try{
  const fs::path work=argv[3];if(!fs::is_directory(work)||fs::exists(work/"rgb.bin")||fs::exists(work/"codes.bin")||fs::exists(work/"logits.bin"))throw std::runtime_error("Output directory must exist without result files");
  std::ifstream file(argv[2],std::ios::binary);
  const auto L=read<uint32_t>(file,1)[0];if(L<1||L>512)throw std::runtime_error("Invalid token length");
  auto ids=read<int64_t>(file,L);auto state=read<float>(file,N*D);auto t=read<float>(file,1);auto noise=read<float>(file,N*K);auto clip=read<int64_t>(file,C);
  if(file.peek()!=std::char_traits<char>::eof())throw std::runtime_error("Unexpected trailing input");
  if(!std::all_of(noise.begin(),noise.end(),[](float x){return std::isfinite(x);}))throw std::runtime_error("Nonfinite noise");
  const bool conditional=argc==6;
  if(!conditional&&L>=4&&ids[0]==248045&&ids[1]==846&&ids[2]==198&&ids[3]==248053)
   throw std::runtime_error("Source prompt requires vision features and an extended backbone");

  constexpr int64_t V=256,head=4,grid=16;
  std::vector<float> vision;
  if(conditional){
   const std::vector<int64_t> prefix{248045,846,198,248053,248054};
   const std::vector<int64_t> suffix{248046,198,248045,74455,198,248068,271,248069,271};
   if(L<15||L+V+N>512||!std::equal(prefix.begin(),prefix.end(),ids.begin())||!std::equal(suffix.rbegin(),suffix.rend(),ids.rbegin()))
    throw std::runtime_error("Invalid image-conditioned template or length");
   std::ifstream vf(argv[5],std::ios::binary);vision=read<float>(vf,V*H);
   if(vf.peek()!=std::char_traits<char>::eof()||!std::all_of(vision.begin(),vision.end(),[](float x){return std::isfinite(x);}))
    throw std::runtime_error("Invalid vision feature buffer");
  }
  Engine e{{ORT_LOGGING_LEVEL_WARNING,"jeveration-native"},argv[1],work,argc>=5?fs::path(argv[4]):fs::path{}};
  std::cout<<"ORT "<<Ort::GetVersionString()<<std::endl;
  auto start=Clock::now();
  auto tail=e.run("decision_embed_fp16.onnx",{"state","t"},inputs(tensor(state,{1,N,D}),tensor(t,{1})),"tail",N*H);
  auto hidden=e.run("embed_tokens_q4f16.onnx",{"input_ids"},inputs(tensor(ids,{1,L})),"inputs_embeds",L*H);
  if(conditional)hidden.insert(hidden.begin()+head*H,vision.begin(),vision.end());
  hidden.insert(hidden.end(),tail.begin(),tail.end());
  const int64_t length=L+N+(conditional?V:0);std::vector<int64_t> pos(3*length);
  for(int axis=0;axis<3;axis++)for(int64_t i=0;i<length;i++){
   int64_t value=i;
   if(conditional&&i>=head){
    if(i<head+V){auto cell=i-head;value=head+(axis==0?0:axis==1?cell/grid:cell%grid);}
    else value=head+grid+(i-head-V);
   }
   pos[axis*length+i]=value;
  }
  for(int i=0;i<8;i++){
   hidden=e.run("backbone_int8/chunk_"+std::to_string(i)+".onnx",{"hidden_in","position_ids"},inputs(tensor(hidden,{1,length,H}),tensor(pos,{3,1,length})),i==7?"hidden":"hidden_out",(i==7?N:length)*H);
  }
  auto logits=e.run("head_fp16.onnx",{"hidden","state","t"},inputs(tensor(hidden,{1,N,H}),tensor(state,{1,N,D}),tensor(t,{1})),"logits",N*K);
  std::vector<int64_t> codes(N);
  for(int64_t i=0;i<N;i++){
   double best=-std::numeric_limits<double>::infinity();
   for(int64_t k=0;k<K;k++){double v=double(logits[i*K+k])+double(noise[i*K+k]);if(v>best){best=v;codes[i]=k;}}
  }
  // Stop at codes: the existing plain decoder does not implement source conditioning.
  if(conditional){
   std::ofstream l(work/"logits.bin",std::ios::binary),c(work/"codes.bin",std::ios::binary);
   l.write(reinterpret_cast<const char*>(logits.data()),logits.size()*sizeof(float));
   c.write(reinterpret_cast<const char*>(codes.data()),codes.size()*sizeof(int64_t));
   if(!l||!c)throw std::runtime_error("Write failed");
   std::cout<<"CONDITIONAL_CODES_OK sequence="<<length<<" total_ms="<<ms(start,Clock::now())<<std::endl;
   return 0;
  }
  auto guidance=e.run("clip_text_fp16.onnx",{"clip_ids"},inputs(tensor(clip,{1,C})),"text_guidance",C*768);
  constexpr size_t hw=512*512;
  auto image=e.run("decoder_fp16.onnx",{"codes","text_guidance"},inputs(tensor(codes,{1,N}),tensor(guidance,{1,C,768})),"image",3*hw);
  std::vector<uint8_t> rgb(image.size());
  for(size_t c=0;c<3;c++)for(size_t i=0;i<hw;i++)rgb[3*i+c]=uint8_t(std::round(double(std::clamp(image[c*hw+i],0.f,1.f))*255.));
  if(*std::max_element(rgb.begin(),rgb.end())-*std::min_element(rgb.begin(),rgb.end())<16)throw std::runtime_error("Degenerate image");
  std::ofstream r(work/"rgb.bin",std::ios::binary),c(work/"codes.bin",std::ios::binary);
  r.write(reinterpret_cast<const char*>(rgb.data()),rgb.size());c.write(reinterpret_cast<const char*>(codes.data()),codes.size()*sizeof(int64_t));
  if(!r||!c)throw std::runtime_error("Write failed");
  std::cout<<"NATIVE_IMAGE_OK total_ms="<<ms(start,Clock::now())<<std::endl;
  return 0;
 }catch(const std::exception& e){std::cerr<<"NATIVE_FAILURE "<<e.what()<<std::endl;return 1;}
}
