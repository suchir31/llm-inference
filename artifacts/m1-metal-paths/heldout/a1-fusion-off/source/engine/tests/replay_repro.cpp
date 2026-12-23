// Upstream-only isolation of the 189-token microbatch-1 replay discrepancy.
// Usage: replay_repro MODEL GPU FLASH KV_F32 [TRACE_PREFIX|-] [PREFIX_LENGTH]
#include "numerical_support.hpp"
#include <iostream>
using namespace diagnostic;
int main(int argc,char **argv) {
 try {
    check(argc>=5 && argc<=7,"usage: replay_repro MODEL GPU FLASH KV_F32 [TRACE_PREFIX|-] [PREFIX_LENGTH]");
    bool tracing=argc>=6 && std::string(argv[5])!="-";
    Trace trace;
    Direct d(argv[1],std::stoi(argv[2]),1,std::stoi(argv[3]),std::stoi(argv[4])!=0,512,tracing?&trace:nullptr);
    std::string text;
    for(int i=0;i<12;++i) text+="Request "+std::to_string(i)+": memory, queues, scheduling and cancellation. ";
    auto tokens=d.tokenize(chat(text));int n=int(tokens.size());check(n==189,"fixture changed");
    if(argc==7) {n=std::stoi(argv[6]);check(n>=4 && n<=189,"invalid shortened fixture");tokens.resize(n);}
    d.feed(tokens,0,n-1);trace.active=tracing;
    auto cold=d.feed(tokens,n-1,n);trace.active=false;
    if(tracing) trace.save(std::string(argv[5])+"-cold.jsonl");
    std::cout<<json{{"type","fixture"},{"tokens",tokens}}<<'\n';
    int failures=0,rows=0;
    auto run=[&](std::string name,int prefix,bool erase_saved,int order,int id,int saved,int history,bool do_truncate,bool clear_data) {
        d.clear(clear_data);
        if(history) {d.feed(tokens,0,history,1,4);d.remove(4);}
        d.feed(tokens,0,n,1,id);d.copy(id,saved,n);d.remove(id);
        // Match the original full-copy replay before the partial-copy history.
        d.copy(saved,id,n-1);d.feed(tokens,n-1,n,1,id);d.remove(id);
        d.copy(saved,id,prefix);
        if(erase_saved && order==1) d.remove(saved);
        auto before=d.feed(tokens,prefix,n,1,id);
        if(erase_saved && order==0) d.remove(saved);
        if(do_truncate) d.remove(id,n-1);
        if(erase_saved && order==2) d.remove(saved);
        trace.tensors.clear();trace.active=tracing && name=="original";
        auto after=do_truncate?d.feed(tokens,n-1,n,1,id):before;
        trace.active=false;
        if(tracing && name=="original") trace.save(std::string(argv[5])+"-replay.jsonl");
        auto m=metrics(cold,after);auto own=metrics(before,after);
        ++rows;failures+=!m["strict_pass"].get<bool>();
        std::cout<<json{{"type","comparison"},{"name",name},{"prefix",prefix},{"remove_saved",erase_saved},
          {"order",order},{"seq",id},{"saved_seq",saved},{"history_tokens",history},{"truncate",do_truncate},
          {"clear_data",clear_data},{"cold_comparison",m},{"before_vs_replay",own}}<<std::endl;
    };
    run("original",n/2,true,0,0,8,0,true,true);
    if(argc==7) {
        std::cout<<json{{"type","summary"},{"comparisons",rows},{"failures",failures},{"prompt_tokens",n}}<<'\n';
        return failures?1:0;
    }
    for(int prefix:{0,1,16,64,93,95,128,188}) run("prefix_"+std::to_string(prefix),prefix,true,0,0,8,0,true,true);
    run("keep_saved",94,false,0,0,8,0,true,true);
    run("remove_before_suffix",94,true,1,0,8,0,true,true);
    run("remove_after_truncate",94,true,2,0,8,0,true,true);
    run("different_ids",94,true,0,3,10,0,true,true);
    run("history_64",94,true,0,0,8,64,true,true);
    run("history_188",94,true,0,0,8,188,true,true);
    run("no_truncate",94,true,0,0,8,0,false,true);
    run("metadata_clear",94,true,0,0,8,0,true,false);
    std::cout<<json{{"type","summary"},{"comparisons",rows},{"failures",failures}}<<'\n';
    return failures?1:0;
 } catch(const std::exception &e) {std::cerr<<e.what()<<'\n';return 2;}
}
