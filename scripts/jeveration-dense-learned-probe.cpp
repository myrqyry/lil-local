// Native qualification of learned dense-query and task-head ONNX exports.
// Unlike the earlier ABI probe, never substitutes vision for learned queries.
#define JEV_DENSE_ABI_LIBRARY
#include "jeveration-dense-backbone-probe.cpp"
#undef JEV_DENSE_ABI_LIBRARY
void save_floats(const fs::path& path,const std::vector<float>& data){
 std::ofstream f(path,std::ios::binary);
 f.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(float));
 if(!f)throw std::runtime_error("Write failed: "+path.string());
}
int main(int argc,char** argv){
 try{
  // The explicit manifest-verified caller must supply the exported graphs.
  // Component parity mode exercises actual ORT CUDA without the large backbone.
  if(argc==4&&std::string(argv[1])=="--components"){
   const auto root=fs::absolute(argv[2]);fs::path work=argv[3];
   if(!fs::create_directory(work))throw std::runtime_error("New output directory required");
   auto x=read_exact<float>(root/"reference-input.bin",queries*H);
   Engine e{{ORT_LOGGING_LEVEL_WARNING,"dense-head-components"},root,work,{}};
   for(const auto& task:std::vector<std::pair<std::string,int>>{{"queries",0},{"seg",13},{"depth",1},{"normal",3}}){
    auto count=task.second?queries*256*task.second:queries*H;
    auto out=e.run(task.first+".onnx",{task.second?"hidden":"vision"},inputs(tensor(x,{1,queries,H})),task.second?"windows":"queries",count);
    save_floats(work/(task.first+".bin"),out);
   }
   std::cout<<"DENSE_COMPONENTS_OK"<<std::endl;return 0;
  }
  if(argc!=9)throw std::runtime_error("Usage: learned-probe MODEL BACKBONE VISION HEADS PATCHES IDS TASK NEW_OUTPUT_DIR");
  std::string task=argv[7];int channels=task=="seg"?13:task=="depth"?1:task=="normal"?3:0;
  if(!channels)throw std::runtime_error("Unsupported dense task");
  fs::path work=argv[8];if(!fs::create_directory(work))throw std::runtime_error("New output directory required");
  auto pixels=read_exact<float>(argv[5],patches*1536);
  if(!std::all_of(pixels.begin(),pixels.end(),[](float v){return std::isfinite(v)&&v>=-1&&v<=1;}))throw std::runtime_error("Invalid pixels");
  auto n=fs::file_size(argv[6]);
  if(n%8||n/8<15||n/8>160)throw std::runtime_error("Invalid text size");
  int64_t text=n/8;auto ids=read_exact<int64_t>(argv[6],text);
  const std::vector<int64_t> prefix{248045,846,198,248053,248054};
  const std::vector<int64_t> suffix{248046,198,248045,74455,198,248068,271,248069,271};
  if(!std::equal(prefix.begin(),prefix.end(),ids.begin())||!std::equal(suffix.rbegin(),suffix.rend(),ids.rbegin()))
   throw std::runtime_error("Unexpected source template");
  auto length=text+2*queries;auto pos=dense_positions(text);
  Engine e{{ORT_LOGGING_LEVEL_WARNING,"jev-dense-learned"},argv[1],work,argv[2]};
  const fs::path heads=fs::absolute(argv[4]);
  std::vector<int64_t> grid{1,36,48};auto start=Clock::now();
  auto vision=e.run((fs::absolute(argv[3])/"vision_encoder_q4.onnx").string(),{"pixel_values","image_grid_thw"},inputs(tensor(pixels,{patches,1536}),tensor(grid,{1,3})),"image_features",queries*H);
  auto q=e.run((heads/"queries.onnx").string(),{"vision"},inputs(tensor(vision,{1,queries,H})),"queries",queries*H);
  save_floats(work/"vision.bin",vision);save_floats(work/"learned-queries.bin",q);
  auto hidden=e.run("embed_tokens_q4f16.onnx",{"input_ids"},inputs(tensor(ids,{1,text})),"inputs_embeds",text*H);
  hidden.insert(hidden.begin()+head*H,vision.begin(),vision.end());
  hidden.insert(hidden.end(),q.begin(),q.end());
  for(int i=0;i<8;i++)hidden=e.run("backbone_int8/chunk_"+std::to_string(i)+".onnx",{"hidden_in","position_ids"},inputs(tensor(hidden,{1,length,H}),tensor(pos,{3,1,length})),i==7?"hidden":"hidden_out",(i==7?queries:length)*H);
  save_floats(work/"hidden.bin",hidden);
  auto windows=e.run((heads/(task+".onnx")).string(),{"hidden"},inputs(tensor(hidden,{1,queries,H})),"windows",queries*256*channels);
  save_floats(work/"windows.bin",windows);
  std::cout<<"DENSE_LEARNED_OK task="<<task<<" sequence="<<length<<" ms="<<ms(start,Clock::now())<<std::endl;
 }catch(const std::exception& e){std::cerr<<"DENSE_LEARNED_FAILURE "<<e.what()<<std::endl;return 1;}
}
