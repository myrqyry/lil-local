// Dense graph ABI qualification: real vision and prompt, surrogate query
// features until the official learned dense parameters have been verified.
#define main jeveration_image_probe_main
#include "jeveration-native-smoke.cpp"
#undef main
constexpr int64_t rows=18,cols=24,queries=rows*cols,patches=queries*4,head=4;
std::vector<int64_t> dense_positions(int64_t text){
 const auto prefix=text+queries,length=prefix+queries;
 if(text<15||length>1024)throw std::runtime_error("Unsupported dense sequence");
 std::vector<int64_t> positions(3*length);
 for(int axis=0;axis<3;axis++)for(int64_t i=0;i<length;i++){
  int64_t v=i;
  if(i>=head&&i<head+queries){auto cell=i-head;v=head+(axis==0?0:axis==1?cell/cols:cell%cols);}
  else if(i>=head+queries&&i<prefix)v=head+cols+i-head-queries;
  else if(i>=prefix){auto cell=i-prefix;v=axis==0?cols+text:head+(axis==1?cell/cols:cell%cols);}
  positions[axis*length+i]=v;
 }
 return positions;
}
template<class T>std::vector<T> read_exact(const fs::path& p,size_t count){
 std::ifstream f(p,std::ios::binary);auto v=read<T>(f,count);
 if(f.peek()!=-1)throw std::runtime_error("Unexpected trailing data");return v;
}
#ifndef JEV_DENSE_ABI_LIBRARY
int main(int argc,char**argv){
 try{
  auto p=dense_positions(28);const auto l=28+2*queries;
  if(p[4]!=4||p[l+4+25]!=5||p[2*l+4+25]!=5||p[l-queries]!=52||p[l+l-queries+25]!=5||p[2*l+l-queries+25]!=5)
   throw std::runtime_error("Dense position contract");
  if(argc==1){std::cout<<"DENSE_POSITION_CONTRACT_OK"<<std::endl;return 0;}
  if(argc!=7)throw std::runtime_error("Usage: dense-probe BASE_MODEL DENSE_BACKBONE VISION_ROOT PATCHES IDS NEW_OUTPUT_DIR");
  fs::path work=argv[6];if(!fs::create_directory(work))throw std::runtime_error("New output directory required");
  auto pixels=read_exact<float>(argv[4],patches*1536);
  if(!std::all_of(pixels.begin(),pixels.end(),[](float v){return std::isfinite(v)&&v>=-1&&v<=1;}))throw std::runtime_error("Invalid pixels");
  const auto count=fs::file_size(argv[5]);
  if(count%8||count/8<15||count/8>160)throw std::runtime_error("Invalid text size");
  int64_t text=count/8;auto ids=read_exact<int64_t>(argv[5],text);
  if(ids[0]!=248045||ids[3]!=248053||ids[4]!=248054)throw std::runtime_error("Unexpected source template");
  auto length=text+2*queries;auto pos=dense_positions(text);
  Engine e{{ORT_LOGGING_LEVEL_WARNING,"jev-dense-abi"},argv[1],work,argv[2]};
  std::vector<int64_t> grid{1,36,48};
  auto start=Clock::now();
  auto vision=e.run((fs::absolute(argv[3])/"vision_encoder_q4.onnx").string(),{"pixel_values","image_grid_thw"},inputs(tensor(pixels,{patches,1536}),tensor(grid,{1,3})),"image_features",queries*H);
  auto hidden=e.run("embed_tokens_q4f16.onnx",{"input_ids"},inputs(tensor(ids,{1,text})),"inputs_embeds",text*H);
  hidden.insert(hidden.begin()+head*H,vision.begin(),vision.end());
  // Intentionally NOT the trained dense_q_vis projection and dense_queries.
  // This proves the actual long-sequence graph ABI, not dense prediction.
  hidden.insert(hidden.end(),vision.begin(),vision.end());
  for(int i=0;i<8;i++)hidden=e.run("backbone_int8/chunk_"+std::to_string(i)+".onnx",{"hidden_in","position_ids"},inputs(tensor(hidden,{1,length,H}),tensor(pos,{3,1,length})),i==7?"hidden":"hidden_out",(i==7?queries:length)*H);
  std::ofstream f(work/"queries.bin",std::ios::binary);
  f.write(reinterpret_cast<const char*>(hidden.data()),hidden.size()*sizeof(float));if(!f)throw std::runtime_error("Write failed");
  std::cout<<"DENSE_ABI_OK sequence="<<length<<" query_count="<<queries<<" ms="<<ms(start,Clock::now())<<std::endl;
 }catch(const std::exception& e){std::cerr<<"DENSE_ABI_FAILURE "<<e.what()<<std::endl;return 1;}
}
#endif
