// Standalone qualification of the real source decoder and existing CLIP graph.
#define main jeveration_t2i_probe_main
#include "jeveration-native-smoke.cpp"
#undef main
int main(int argc,char** argv){
 try{
  if(argc!=8)throw std::runtime_error("usage: probe MODEL_DIR SOURCE_DECODER_ONNX CLIP_IDS CODES SOURCE_RGB TASK NEW_OUTPUT_DIR");
  fs::path work=argv[7];if(!fs::create_directory(work))throw std::runtime_error("Output directory must be new");
  std::ifstream cf(argv[3],std::ios::binary),kf(argv[4],std::ios::binary),sf(argv[5],std::ios::binary);
  auto clip=read<int64_t>(cf,C),codes=read<int64_t>(kf,N);auto rgb=read<uint8_t>(sf,512*512*3);
  if(cf.peek()!=-1||kf.peek()!=-1||sf.peek()!=-1)throw std::runtime_error("Trailing input");
  if(!std::all_of(codes.begin(),codes.end(),[](auto x){return x>=0&&x<K;}))throw std::runtime_error("Invalid code");
  std::vector<int64_t> task{std::stoll(argv[6])};
  if(task[0]<1||task[0]>4)throw std::runtime_error("Invalid task");
  constexpr size_t hw=512*512;
  std::vector<float> source(3*hw);
  for(size_t i=0;i<hw;i++)for(size_t c=0;c<3;c++)source[c*hw+i]=float(rgb[i*3+c])/255.f;
  Engine e{{ORT_LOGGING_LEVEL_WARNING,"source-decoder"},argv[1],work,{}};
  auto guidance=e.run("clip_text_fp16.onnx",{"clip_ids"},inputs(tensor(clip,{1,C})),"text_guidance",C*768);
  std::ofstream g(work/"guidance.bin",std::ios::binary);g.write(reinterpret_cast<const char*>(guidance.data()),guidance.size()*sizeof(float));g.close();if(!g)throw std::runtime_error("Guidance write failed");
  // A dash means prepare genuine guidance only, before the decoder export.
  if(std::string(argv[2])=="-")return 0;
  auto image=e.run(fs::absolute(argv[2]).string(),{"codes","text_guidance","source","task"},inputs(tensor(codes,{1,N}),tensor(guidance,{1,C,768}),tensor(source,{1,3,512,512}),tensor(task,{1})),"image",3*hw);
  std::ofstream f(work/"image.bin",std::ios::binary);f.write(reinterpret_cast<const char*>(image.data()),image.size()*sizeof(float));f.close();if(!f)throw std::runtime_error("Image write failed");
  std::cout<<"SOURCE_DECODE_OK"<<std::endl;
 }catch(const std::exception& e){std::cerr<<"SOURCE_DECODE_FAILURE "<<e.what()<<std::endl;return 1;}
}
