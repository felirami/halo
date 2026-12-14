// Small C ABI over the official b13004 inference library. No model code is replaced.
#include "llama.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
struct Reader { llama_model *m{}; llama_context *c{}; llama_adapter_lora *a{}; llama_batch batch{}; int vocab{}, residual{}; bool hidden{}; };
static std::string last_error;
extern "C" const char *errstr(){return last_error.c_str();}
extern "C" Reader* open_reader(const char* model,const char* lora,int hidden,int* dims){
    try {
        llama_log_set([](ggml_log_level level,const char *s,void*){if(level==GGML_LOG_LEVEL_ERROR || level==GGML_LOG_LEVEL_WARN) std::fputs(s,stderr);},nullptr);
        // Python's executable directory differs from the pinned CUDA image's library directory.
        ggml_backend_load_all_from_path("/app"); llama_backend_init();
        auto *r=new Reader(); r->hidden=hidden;
        auto mp=llama_model_default_params(); mp.n_gpu_layers=999; mp.lazy_mode=LLAMA_LAZY_MODE_OFF;
        r->m=llama_model_load_from_file(model,mp); if(!r->m) throw std::runtime_error("model load failed");
        auto cp=llama_context_default_params(); cp.n_ctx=4096; cp.n_batch=1024; cp.n_ubatch=1024;
        cp.n_seq_max=1; cp.n_threads=4; cp.n_threads_batch=4; cp.pooling_type=LLAMA_POOLING_TYPE_NONE;
        r->c=llama_init_from_model(r->m,cp); if(!r->c) throw std::runtime_error("context load failed");
        r->a=llama_adapter_lora_init(r->m,lora); float scale=1;
        if(!r->a || llama_set_adapters_lora(r->c,&r->a,1,&scale)!=0) throw std::runtime_error("adapter not active");
        if(hidden) llama_set_embeddings_nextn(r->c,true,false);
        r->batch=llama_batch_init(1024,0,1); r->vocab=llama_vocab_n_tokens(llama_model_get_vocab(r->m));
        r->residual=llama_model_n_embd_out(r->m); dims[0]=r->vocab; dims[1]=r->residual; dims[2]=llama_model_n_embd(r->m);
        return r;
    } catch(const std::exception& e){last_error=e.what();return nullptr;}
}
extern "C" int tokens(Reader* r,const char* text,int len,int* out,int cap){
    return llama_tokenize(llama_model_get_vocab(r->m),text,len,out,cap,true,true);
}
extern "C" int bare_tokens(Reader* r,const char* text,int len,int* out,int cap){
    return llama_tokenize(llama_model_get_vocab(r->m),text,len,out,cap,false,true);
}
extern "C" int forward(Reader* r,const int *tok,int n,const int *positions,int k,float *logits,float *resids){
    try {
        if(n<1||n>1024||k<1||k>n) throw std::runtime_error("invalid batch");
        llama_memory_clear(llama_get_memory(r->c),true);
        auto &b=r->batch; b.n_tokens=n;
        for(int i=0;i<n;i++){b.token[i]=tok[i]; b.pos[i]=i; b.n_seq_id[i]=1; b.seq_id[i][0]=0; b.logits[i]=0;}
        for(int j=0;j<k;j++){if(positions[j]<0||positions[j]>=n||(j && positions[j-1]>=positions[j])) throw std::runtime_error("invalid positions"); b.logits[positions[j]]=1;}
        if(llama_decode(r->c,b)!=0) throw std::runtime_error("llama_decode failed");
        llama_synchronize(r->c);
        for(int j=0;j<k;j++){
            auto l=llama_get_logits_ith(r->c,positions[j]); if(!l) throw std::runtime_error("missing logits");
            std::memcpy(logits+(size_t)j*r->vocab,l,sizeof(float)*r->vocab);
            if(r->hidden){auto x=llama_get_embeddings_nextn_ith(r->c,positions[j]); if(!x) throw std::runtime_error("missing pre-head residual");
                std::memcpy(resids+(size_t)j*r->residual,x,sizeof(float)*r->residual);}
        }
        return 0;
    } catch(const std::exception& e){last_error=e.what();return 1;}
}
extern "C" void close_reader(Reader* r){llama_batch_free(r->batch);llama_free(r->c);llama_adapter_lora_free(r->a);llama_model_free(r->m);delete r;}
