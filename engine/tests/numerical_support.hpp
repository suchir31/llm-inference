#pragma once
// Diagnostic support only; no serving code or scheduler dependency.
#include "llama.h"
#include "ggml-backend.h"
#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace diagnostic {
using json = nlohmann::json;
using Tokens = std::vector<llama_token>;
using Scores = std::vector<float>;
inline void check(bool b, const char *s) { if (!b) throw std::runtime_error(s); }
inline std::string chat(const std::string &s) {
    return "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face"
           "<|im_end|>\n<|im_start|>user\n" + s + "<|im_end|>\n<|im_start|>assistant\n";
}
inline std::vector<int> top(const Scores &a, int k = 5) {
    check(a.size() >= size_t(k), "short logits");
    std::vector<int> ids(a.size()); std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin()+k, ids.end(), [&](int i,int j) {
        return a[i] == a[j] ? i < j : a[i] > a[j];
    });
    ids.resize(k); return ids;
}
inline json metrics(const Scores &a, const Scores &b) {
    check(!a.empty() && a.size() == b.size(), "logit size");
    double max = 0, sum = 0, aa = 0, bb = 0, ab = 0;
    for (size_t i=0;i<a.size();++i) {
        check(std::isfinite(a[i]) && std::isfinite(b[i]), "nonfinite logits");
        double d=std::abs(double(a[i])-b[i]); max=std::max(max,d);sum+=d;
        aa+=double(a[i])*a[i];bb+=double(b[i])*b[i];ab+=double(a[i])*b[i];
    }
    auto at=top(a), bt=top(b); int common=0;
    for(int i:at) common+=std::find(bt.begin(),bt.end(),i)!=bt.end();
    return {{"max_abs",max},{"mean_abs",sum/a.size()}, {"cosine",ab/std::sqrt(aa*bb)},
            {"top5_overlap",common/5.0},{"next_token_equal",at[0]==bt[0]},
            {"reference_margin",double(a[at[0]])-a[at[1]]},
            {"candidate_margin",double(b[bt[0]])-b[bt[1]]},{"strict_pass",max<1e-3}};
}
struct Tensor { std::string name, op; std::vector<int64_t> shape; Scores values; };
struct Trace {
    bool active=false;
    std::vector<Tensor> tensors;
    static bool callback(ggml_tensor *t, bool ask, void *data) {
        auto &self=*static_cast<Trace*>(data);
        if(ask) return self.active && (t->type==GGML_TYPE_F32 || t->type==GGML_TYPE_F16)
            && ggml_nelements(t) <= 500000 && t->name[0];
        Tensor out{t->name,ggml_op_name(t->op),{t->ne[0],t->ne[1],t->ne[2],t->ne[3]}, {}};
        std::vector<unsigned char> bytes(ggml_nbytes(t));
        ggml_backend_tensor_get(t,bytes.data(),0,bytes.size());
        for(int64_t w=0;w<t->ne[3];++w) for(int64_t z=0;z<t->ne[2];++z)
        for(int64_t y=0;y<t->ne[1];++y) for(int64_t x=0;x<t->ne[0];++x) {
            auto offset=w*t->nb[3]+z*t->nb[2]+y*t->nb[1]+x*t->nb[0];
            float value;
            if(t->type==GGML_TYPE_F32) std::memcpy(&value,bytes.data()+offset,4);
            else {ggml_fp16_t h;std::memcpy(&h,bytes.data()+offset,2);value=ggml_fp16_to_fp32(h);}
            out.values.push_back(value);
        }
        self.tensors.push_back(std::move(out));return true;
    }
    void save(const std::string &path) const {
        std::ofstream stream(path);check(bool(stream),"trace output");
        for(const auto &t:tensors) stream<<json{{"name",t.name},{"op",t.op},{"shape",t.shape},{"values",t.values}}.dump()<<'\n';
    }
};
struct Input { int seq; llama_token token; int pos; bool logits; };
class Direct {
public:
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model{nullptr,llama_model_free};
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx{nullptr,llama_free};
    const llama_vocab *vocab;
    std::map<int,Scores> scores;
    Direct(const std::string &path,int gpu=0,int ubatch=128,int flash=-1,bool f32=false,
           int context=512,Trace *trace=nullptr,int n_batch=128,int n_seq=12) {
        llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=gpu;
        model.reset(llama_model_load_from_file(path.c_str(),mp));check(bool(model),"model");
        vocab=llama_model_get_vocab(model.get());
        auto cp=llama_context_default_params();cp.n_ctx=n_seq*context;cp.n_seq_max=n_seq;
        cp.n_batch=n_batch;cp.n_ubatch=ubatch;cp.n_threads=cp.n_threads_batch=4;cp.kv_unified=true;
        cp.flash_attn_type=static_cast<llama_flash_attn_type>(flash);
        if(f32) cp.type_k=cp.type_v=GGML_TYPE_F32;
        if(trace) {cp.cb_eval=Trace::callback;cp.cb_eval_user_data=trace;}
        ctx.reset(llama_init_from_model(model.get(),cp));check(bool(ctx),"context");
    }
    Tokens tokenize(const std::string &text) {
        int n=-llama_tokenize(vocab,text.data(),int(text.size()),nullptr,0,true,true);
        check(n>0,"token count");Tokens result(n);
        n=llama_tokenize(vocab,text.data(),int(text.size()),result.data(),n,true,true);
        check(n>0,"tokenize");result.resize(n);return result;
    }
    void clear(bool data=true) {llama_memory_clear(llama_get_memory(ctx.get()),data);scores.clear();}
    void remove(int id,int start=-1) {
        check(llama_memory_seq_rm(llama_get_memory(ctx.get()),id,start,-1),"remove");scores.erase(id);
    }
    void copy(int src,int dst,int end) {llama_memory_seq_cp(llama_get_memory(ctx.get()),src,dst,0,end);}
    void evaluate(const std::vector<Input> &in) {
        auto b=llama_batch_init(int(in.size()),0,1);b.n_tokens=int(in.size());
        for(size_t i=0;i<in.size();++i) {
            b.token[i]=in[i].token;b.pos[i]=in[i].pos;b.n_seq_id[i]=1;
            b.seq_id[i][0]=in[i].seq;b.logits[i]=in[i].logits;
        }
        int code=llama_decode(ctx.get(),b);llama_batch_free(b);check(code==0,"decode");
        for(size_t i=0;i<in.size();++i) if(in[i].logits) {
            auto *p=llama_get_logits_ith(ctx.get(),int(i));check(p,"output index");
            scores[in[i].seq]=Scores(p,p+llama_vocab_n_tokens(vocab));
        }
    }
    Scores feed(const Tokens &tokens,int begin,int end,int chunk=1,int id=0) {
        for(int pos=begin;pos<end;) {
            int n=std::min(chunk,end-pos);std::vector<Input> in;
            for(int i=0;i<n;++i) in.push_back({id,tokens.at(pos+i),pos+i,pos+i+1==end});
            evaluate(in);pos+=n;
        }
        return scores.at(id);
    }
};
} // namespace diagnostic
