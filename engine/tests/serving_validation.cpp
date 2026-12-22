// Held-out, matched-history adapter/upstream and serving trajectory validation.
// Usage: serving_validation MODEL FIXTURES GPU [F32_CONTROL=0] [CHUNK=32]
// CHUNK != 32 (P3, 2026-12-22): every scenario that used chunk 32 uses CHUNK; both contexts
// use n_batch = n_ubatch = max(128, 2*CHUNK) so mixed_batch fits; adds chunk32_vs_chunkN.
// RETAINED (routing plan, 2026-12-22): adapter and harness mirror keep RETAINED whole prompts;
// Direct uses n_seq_max = 8+RETAINED and n_ctx = (8+RETAINED)*2048 like the adapter. Default 4.
// Production mode (Check 1, 2026-12-22): ... CHUNK BATCH WHOLE, e.g. 128 136 1: n_batch = n_ubatch =
// adapter budget = BATCH; WHOLE=1 applies the scheduler's whole-chunk rule to the mixed_batch
// neighbour and adds prefill/decode with 3 and 7 active decoders (decode tokens first, as the
// scheduler orders them).
#include "numerical_support.hpp"
#include "cluster/backend.hpp"
#include <iostream>
#include <random>
using namespace diagnostic;

class Pair {
    struct Saved {int id; Tokens tokens;std::string ns;uint64_t age;};
    std::vector<Saved> saved;
    uint64_t age=0;
public:
    Direct direct;
    std::unique_ptr<cluster::Backend> adapter;
    int integration_rows=0,integration_failures=0,evictions=0;
    double worst_integration=0;
    int retained;
    Pair(const std::string &model,int gpu,bool control,int batch=128,int retained_=4):
        direct(model,gpu,batch,control?0:-1,control,2048,nullptr,batch,8+retained_),retained(retained_) {
        if(!control) {adapter=cluster::make_llama(model,8,2048,batch,gpu,true,retained);adapter->capture_scores(true);}
    }
    int begin(int id,const Tokens &tokens,const std::string &ns) {
        direct.remove(id);
        Saved *best=nullptr;size_t hit=0;
        for(auto &s:saved) if(s.ns==ns) {
            size_t n=0;
            while(n<s.tokens.size() && n+1<tokens.size() && s.tokens[n]==tokens[n]) ++n;
            if(n>hit) {hit=n;best=&s;}
        }
        if(best) {direct.copy(best->id,id,int(hit));best->age=++age;}
        if(adapter) check(adapter->begin(id,tokens,ns)==hit,"adapter prefix length mismatch");
        std::cout<<json{{"type","operation"},{"op","begin"},{"seq",id},{"namespace",ns},
                         {"tokens",tokens},{"reused",hit}}<<'\n';
        return int(hit);
    }
    void evaluate(const std::vector<Input> &in) {
        direct.evaluate(in);
        if(!adapter) return;
        std::vector<cluster::Input> batch;
        for(auto &i:in) batch.push_back({i.seq,i.token,i.pos,i.logits});
        adapter->evaluate(batch);
        for(size_t index=0;index<in.size();++index) if(in[index].logits) {
            auto m=metrics(direct.scores.at(in[index].seq),adapter->scores(in[index].seq));
            ++integration_rows;integration_failures+=!m["strict_pass"].get<bool>();
            worst_integration=std::max(worst_integration,m["max_abs"].get<double>());
            std::cout<<json{{"type","integration"},{"seq",in[index].seq},{"position",in[index].pos},
                {"batch_tokens",in.size()},{"output_index",index},{"metrics",m}}<<'\n';
        }
    }
    void retain(int id,const Tokens &tokens,const std::string &ns) {
        if(adapter) adapter->retain(id,tokens,ns);
        for(auto &s:saved) if(s.ns==ns && s.tokens==tokens) {s.age=++age;return;}
        int cache_id=8+int(saved.size());
        if(int(saved.size())==retained) {
            auto it=std::min_element(saved.begin(),saved.end(),[](auto &a,auto &b){return a.age<b.age;});
            cache_id=it->id;direct.remove(cache_id);saved.erase(it);++evictions;
        }
        direct.copy(id,cache_id,int(tokens.size()));saved.push_back({cache_id,tokens,ns,++age});
        std::cout<<json{{"type","operation"},{"op","retain"},{"seq",id},{"saved_seq",cache_id},{"namespace",ns}}<<'\n';
    }
    void release(int id) {direct.remove(id);if(adapter) adapter->release(id);}
};
struct Result {Tokens generated;std::vector<Scores> logits;int reused=0;bool eos=false;};

static int g_chunk=32,g_batch=128,g_retained=4;static bool g_whole=false;
static Result generate(Pair &p,const Tokens &tokens,const std::string &ns,int chunk,int limit,bool parallel=false,int id=0,bool churn=false) {
    Result result;int pos=p.begin(id,tokens,ns);result.reused=pos;
    auto other=tokens;std::reverse(other.begin(),other.end());
    int neighbor=id==0?1:0,other_pos=0;
    if(parallel) other_pos=p.begin(neighbor,other,ns+"/neighbor");
    while(pos<int(tokens.size()) || parallel && other_pos<int(other.size())) {
        std::vector<Input> batch;
        for(int i=0;i<chunk && pos<int(tokens.size());++i,++pos)
            batch.push_back({id,tokens[pos],pos,pos+1==int(tokens.size())});
        // Whole-chunk rule (production mode only): the neighbour's chunk joins only if it fits.
        int want=std::min(chunk,int(other.size())-other_pos);
        if(parallel && (!g_whole || int(batch.size())+want<=g_batch))
            for(int i=0;i<chunk && other_pos<int(other.size());++i,++other_pos)
                batch.push_back({neighbor,other[other_pos],other_pos,other_pos+1==int(other.size())});
        p.evaluate(batch);
    }
    p.retain(id,tokens,ns);
    if(parallel) p.retain(neighbor,other,ns+"/neighbor");
    for(int step=0;step<limit;++step) {
        auto scores=p.direct.scores.at(id);auto token=top(scores,1)[0];
        result.logits.push_back(std::move(scores));result.generated.push_back(token);
        if(churn && step==0) {
            for(int k=0;k<5;++k) {
                Tokens pressure(tokens.begin(),tokens.begin()+std::min(size_t(96),tokens.size()));
                pressure.push_back(100+k);
                generate(p,pressure,ns+"/pressure"+std::to_string(k),g_chunk,1,false,5);
            }
        }
        if(llama_vocab_is_eog(p.direct.vocab,token)) {result.eos=true;break;}
        if(step+1==limit) break;
        std::vector<Input> batch{{id,token,int(tokens.size())+step,true}};
        if(parallel) batch.push_back({neighbor,top(p.direct.scores.at(neighbor),1)[0],int(other.size())+step,true});
        p.evaluate(batch);
    }
    p.release(id);if(parallel) p.release(neighbor);
    return result;
}

// Target (seq 0) prefills in chunks of `chunk` while `d` other sequences (seq 1..d) decode one
// token per step; then all decode together. Batch order = decoders first, then the target's
// chunk, matching Scheduler::tick. Batch size <= d + chunk <= g_batch.
static Result with_decoders(Pair &p,const Tokens &tokens,const std::string &ns,int chunk,int limit,int d) {
    check(d+chunk<=g_batch,"decoders + chunk exceed batch");
    struct Dec {int id,pos;llama_token next;};std::vector<Dec> decs;
    for(int k=1;k<=d;++k) {
        Tokens prompt(tokens.rbegin(),tokens.rbegin()+std::min<size_t>(12,tokens.size()));
        prompt.push_back(200+k);
        int pos=p.begin(k,prompt,ns+"/decoder"+std::to_string(k));
        std::vector<Input> b;
        for(;pos<int(prompt.size());++pos) b.push_back({k,prompt[pos],pos,pos+1==int(prompt.size())});
        p.evaluate(b);
        decs.push_back({k,int(prompt.size()),top(p.direct.scores.at(k),1)[0]});
    }
    auto step_decoders=[&](std::vector<Input> &b){for(auto &x:decs) b.push_back({x.id,x.next,x.pos,true});};
    auto advance=[&]{for(auto &x:decs){++x.pos;x.next=top(p.direct.scores.at(x.id),1)[0];}};
    Result result;int pos=p.begin(0,tokens,ns);result.reused=pos;
    while(pos<int(tokens.size())) {
        std::vector<Input> b;step_decoders(b);
        for(int i=0;i<chunk && pos<int(tokens.size());++i,++pos) b.push_back({0,tokens[pos],pos,pos+1==int(tokens.size())});
        p.evaluate(b);advance();
    }
    p.retain(0,tokens,ns);
    for(int step=0;step<limit;++step) {
        auto scores=p.direct.scores.at(0);auto token=top(scores,1)[0];
        result.logits.push_back(std::move(scores));result.generated.push_back(token);
        if(llama_vocab_is_eog(p.direct.vocab,token)) {result.eos=true;break;}
        if(step+1==limit) break;
        std::vector<Input> b;step_decoders(b);b.push_back({0,token,int(tokens.size())+step,true});
        p.evaluate(b);advance();
    }
    p.release(0);for(auto &x:decs) p.release(x.id);
    return result;
}
int main(int argc,char **argv) {
 try {
    check(argc>=4 && argc<=9,"usage: serving_validation MODEL FIXTURES GPU [F32_CONTROL] [CHUNK] [BATCH] [WHOLE] [RETAINED]");
    bool control=argc>=5 && std::stoi(argv[4])!=0;
    const int C=argc>=6?std::stoi(argv[5]):32;check(C>=1 && C<=1024,"chunk range");g_chunk=C;
    const int batch=argc>=7?std::stoi(argv[6]):std::max(128,2*C);check(batch>=C,"batch >= chunk");g_batch=batch;
    g_whole=argc>=8 && std::stoi(argv[7])!=0;
    if(g_whole) check(batch>=C+8,"whole chunks require batch >= chunk + slots(8)");
    g_retained=argc>=9?std::stoi(argv[8]):4;check(g_retained>=1 && g_retained<=16,"retained range");
    std::ifstream f(argv[2]);check(bool(f),"fixture file");json input;f>>input;
    Pair pair(argv[1],std::stoi(argv[3]),control,batch,g_retained);
    if(C!=32 || g_retained!=4) std::cout<<json{{"type","config"},{"chunk",C},{"n_batch",batch},{"n_ubatch",batch},{"adapter_budget",batch},{"whole_chunks",g_whole},{"retained",g_retained}}<<'\n';
    int comparisons=0,failures=0,token_failures=0;
    Tokens previous_conversation;
    auto compare=[&](const std::string &fixture,const std::string &name,const Result &ref,const Result &candidate) {
        int first=-1;bool equal_history=true;double worst=0;
        for(size_t i=0;i<std::min(ref.logits.size(),candidate.logits.size());++i) {
            auto m=metrics(ref.logits[i],candidate.logits[i]);
            if(equal_history) worst=std::max(worst,m["max_abs"].get<double>());
            std::cout<<json{{"type","generation_step"},{"fixture",fixture},{"scenario",name},{"step",i},
                {"equal_input_history",equal_history},{"metrics",m}}<<'\n';
            if(ref.generated[i]!=candidate.generated[i] && first<0) first=int(i);
            equal_history=equal_history && ref.generated[i]==candidate.generated[i];
        }
        bool exact=ref.generated==candidate.generated;
        if(!exact && first<0) first=int(std::min(ref.generated.size(),candidate.generated.size()));
        bool pass=worst<1e-3 && exact;
        ++comparisons;failures+=!pass;token_failures+=!exact;
        std::cout<<json{{"type","comparison"},{"fixture",fixture},{"scenario",name},{"max_abs_equal_history",worst},
            {"multi_token_exact",exact},{"first_divergent_position",first},{"reference_tokens",ref.generated},
            {"candidate_tokens",candidate.generated},{"reference_eos",ref.eos},{"candidate_eos",candidate.eos},
            {"reused",candidate.reused},{"strict_pass",pass}}<<std::endl;
    };
    int index=0;
    for(const auto &fixture:input.at("fixtures")) {
        std::string name=fixture.at("name");Tokens tokens;
        if(fixture.at("kind")=="synthetic") {
            std::mt19937 rng(fixture.at("seed").get<unsigned>());
            for(int i=0;i<fixture.at("prompt_tokens").get<int>();++i) tokens.push_back(100+rng()%40000);
        } else tokens=pair.direct.tokenize(chat(fixture.at("text")));
        int limit=fixture.at("generation_tokens");check(tokens.size()+limit<=2048,"held-out context exceeds limit");
        std::cout<<json{{"type","fixture"},{"name",name},{"tokens",tokens},{"generation_limit",limit},
            {"generation_semantics","greedy; stop at EOG or requested bound; EOG included in diagnostic trajectory"}}<<'\n';
        std::string ns="heldout/"+name;
        auto baseline=generate(pair,tokens,ns,C,limit);
        auto hit=generate(pair,tokens,ns,C,limit);
        check(hit.reused==int(tokens.size())-1,"full prefix not exercised");
        compare(name,"full_prefix_hit",baseline,hit);
        auto miss=generate(pair,tokens,ns+"/tenant2",C,limit);
        check(miss.reused==0,"tenant cache isolation");
        compare(name,"cross_tenant_miss",baseline,miss);
        compare(name,"fixed_chunk16",baseline,generate(pair,tokens,ns+"/chunk16",16,limit));
        if(C!=32) {
            // Direct chunk comparison: reference = accepted chunk 32, candidate = chunk C.
            auto ref32=generate(pair,tokens,ns+"/chunk32",32,limit);
            compare(name,"chunk32_vs_chunk"+std::to_string(C),ref32,baseline);
        }
        if(g_whole) {
            auto ref32=generate(pair,tokens,ns+"/chunk32d",32,limit);
            for(int d:{3,7}) {
                auto with=with_decoders(pair,tokens,ns+"/dec"+std::to_string(d),C,limit,d);
                compare(name,"chunk128_with_"+std::to_string(d)+"_decoders",baseline,with);
                compare(name,"chunk32_vs_chunk128_with_"+std::to_string(d)+"_decoders",ref32,with);
            }
        }
        compare(name,"mixed_batch",baseline,generate(pair,tokens,ns+"/batch",C,limit,true));
        compare(name,"eviction_during_decode",baseline,generate(pair,tokens,ns+"/pressure",C,limit,false,0,true));
        // Cancel a different token stream midway; release and reuse the same ID.
        auto reversed=tokens;std::reverse(reversed.begin(),reversed.end());
        int id=index++%4;int pos=pair.begin(id,reversed,ns+"/cancel");
        int end=std::min(int(reversed.size()/2),pos+64);
        // CHUNK != 32: cancel after at least one full chunk (bounded by prompt length - 1).
        // CHUNK == 32 keeps the P0.2 formula so the default run stays byte-identical.
        if(C!=32) end=std::max(end,std::min(pos+C,int(reversed.size())-1));
        while(pos<end) {
            std::vector<Input> batch;
            for(int j=0;j<C && pos<end;++j,++pos) batch.push_back({id,reversed[pos],pos,pos+1==end});
            pair.evaluate(batch);
        }
        pair.release(id);
        compare(name,"cancel_id_reuse",baseline,generate(pair,tokens,ns+"/reuse",C,limit,false,id));
        // Four distinct intervening retained namespaces evict the original saved prompt.
        auto evicted=generate(pair,tokens,ns,C,limit);
        check(evicted.reused==0,"expected cache eviction did not occur");
        compare(name,"after_eviction",baseline,evicted);
        // A conversation namespace deliberately carries prefix history between fixtures.
        if(name.rfind("conversation_",0)==0) {
            if(!previous_conversation.empty()) generate(pair,previous_conversation,"heldout/conversations",C,1);
            auto shared=generate(pair,tokens,"heldout/conversations",C,limit);
            if(!previous_conversation.empty()) check(shared.reused>0,"partial conversation hit not exercised");
            compare(name,"shared_conversation",baseline,shared);
            previous_conversation=tokens;
        }
    }
    std::cout<<json{{"type","summary"},{"comparisons",comparisons},{"failures",failures+pair.integration_failures},
        {"serving_strict_failures",failures},{"multi_token_failures",token_failures},
        {"integration_comparisons",pair.integration_rows},{"integration_failures",pair.integration_failures},
        {"integration_max_abs",pair.worst_integration},{"evictions",pair.evictions},
        {"high_precision_control",control}}<<'\n';
    return failures || pair.integration_failures?1:0;
 } catch(const std::exception &e) {std::cerr<<e.what()<<'\n';return 2;}
}
