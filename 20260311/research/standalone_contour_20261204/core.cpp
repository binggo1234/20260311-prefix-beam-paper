// Project implementation of established typed contour / beam-search mechanisms.
// Algorithm references: PackingSolver0.1.1397 rectangle search; TreeSearchSolver.
// No upstream headers, source implementations, libraries or binaries are used.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using Integer=std::int64_t;
using Clock=std::chrono::steady_clock;
struct Kind { Integer w,h; int copies; bool fixed; double profit; };
struct Band { Integer lo,hi,left,right,limit; };
struct Piece { int type; Integer x,y; bool rotated; };
struct State {
    std::shared_ptr<State> parent;
    std::vector<int> used;
    std::vector<Band> bands;
    Piece piece{-1,0,0,false};
    Integer area=0,floor=0;
    double profit=0,guide=0;
    int count=0;
    std::uint64_t hash=0,serial=0;
};
using Ptr=std::shared_ptr<State>;
bool better_result(const Ptr& a,const Ptr& b) {
    return a->profit>b->profit || (a->profit==b->profit && a->count>b->count);
}
struct Priority {
    bool operator()(const Ptr& a,const Ptr& b) const {
        if (a->guide!=b->guide) return a->guide<b->guide;
        return a->serial<b->serial;
    }
};
struct Answer {
    Ptr best;
    bool interrupted=false;
    std::uint64_t nodes=0,children=0,rejected=0;
};

class Search {
    std::vector<Kind> kinds;
    std::vector<std::vector<int>> before,before0,before90;
    std::vector<std::uint64_t> keys;
    Integer width,height,min_height;
    int total=0;
    std::uint64_t next_serial=0;
    Clock::time_point end;
    Answer answer;
    using Queue=std::set<Ptr,Priority>;
    using History=std::unordered_map<std::uint64_t,std::vector<Ptr>>;

    bool expired() const {return Clock::now()>=end;}
    Ptr empty() {
        auto p=std::make_shared<State>();p->used.assign(kinds.size(),0);
        p->bands.push_back({0,height,0,0,0});p->serial=next_serial++;
        return p;
    }
    bool available(const std::vector<int>& predecessors,const Ptr& p) const {
        for(int type:predecessors) if(p->used[type]!=kinds[type].copies) return false;
        return true;
    }
    Ptr extend(const Ptr& parent,int type,bool rotated,Integer x,Integer y,Integer w,Integer h) {
        auto p=std::make_shared<State>();p->parent=parent;p->used=parent->used;
        ++p->used[type];p->hash=parent->hash+keys[type];p->serial=next_serial++;
        p->piece={type,x,y,rotated};p->count=parent->count+1;
        p->area=parent->area+w*h;p->profit=parent->profit+kinds[type].profit;
        p->floor=std::max(parent->floor,x);
        bool inserted=false;std::size_t index=0;
        for(const auto& band:parent->bands) {
            if(band.hi<=y || band.lo>=y+h) {p->bands.push_back(band);continue;}
            if(band.lo<y) {auto lower=band;lower.hi=y;p->bands.push_back(lower);}
            if(!inserted) {
                index=p->bands.size();p->bands.push_back({y,y+h,x,x+w,x+w});inserted=true;
            }
            if(band.hi>y+h) {auto upper=band;upper.lo=y+h;p->bands.push_back(upper);}
        }
        if(!inserted) throw std::logic_error("uncovered height interval");
        if(y<min_height)
            for(std::size_t j=0;j<index;++j) p->bands[j].limit=std::max(p->bands[j].limit,x+w);
        if(height-y-h<min_height)
            for(std::size_t j=index+1;j<p->bands.size();++j) p->bands[j].limit=std::max(p->bands[j].limit,x+w);
        Integer swept=p->floor*height;
        for(const auto& band:p->bands)
            if(band.right>p->floor) swept+=(band.right-p->floor)*(band.hi-band.lo);
        p->guide=static_cast<double>(swept)/p->profit/static_cast<double>(p->area)*p->count;
        return p;
    }
    std::vector<Ptr> generate(const Ptr& p) {
        std::vector<Ptr> children;
        for(std::size_t type=0;type<kinds.size();++type) {
            if(expired()) {answer.interrupted=true;break;}
            const auto& item=kinds[type];
            if(p->used[type]>=item.copies || !available(before[type],p)) continue;
            bool allowed[2]={available(before0[type],p),!item.fixed && available(before90[type],p)};
            for(std::size_t pos=0;pos<p->bands.size();++pos) {
                Integer y=p->bands[pos].lo;
                for(int rotation=0;rotation<2;++rotation) {
                    if(!allowed[rotation]) continue;
                    Integer w=rotation?item.h:item.w,h=rotation?item.w:item.h;
                    if(h>height-y) continue;
                    Integer x=0;
                    for(const auto& band:p->bands)
                        if(band.lo<y+h && y<band.hi) x=std::max(x,band.right);
                    if(w>width-x) continue;
                    if(pos>0 && x+w<=p->bands[pos-1].left) continue;
                    children.push_back(extend(p,type,rotation!=0,x,y,w,h));
                }
            }
        }
        return children;
    }
    static bool covers_better(const Ptr& a,const Ptr& b) {
        std::size_t i=0,j=0;
        while(i<a->bands.size() && j<b->bands.size()) {
            Integer edge=(i+1==a->bands.size())?a->bands[i].right:a->bands[i].limit;
            if(edge>b->bands[j].limit) return false;
            auto ah=a->bands[i].hi,bh=b->bands[j].hi;
            if(ah<=bh) ++i;
            if(bh<=ah) ++j;
        }
        return true;
    }
    void remove(History& history,const Ptr& p) {
        auto it=history.find(p->hash);
        if(it==history.end()) return;
        auto& bucket=it->second;
        bucket.erase(std::remove(bucket.begin(),bucket.end(),p),bucket.end());
        if(bucket.empty()) history.erase(it);
    }
    bool admit(Queue& queue,History& history,const Ptr& p) {
        auto& bucket=history[p->hash];
        for(const auto& old:bucket)
            if(old->used==p->used && covers_better(old,p)) {++answer.rejected;return false;}
        for(std::size_t pos=0;pos<bucket.size();) {
            if(bucket[pos]->used==p->used && covers_better(p,bucket[pos])) {
                queue.erase(bucket[pos]);bucket[pos]=bucket.back();bucket.pop_back();
            } else ++pos;
        }
        bucket.push_back(p);queue.insert(p);return true;
    }

public:
    Search(const std::vector<Kind>& original,Integer w,Integer h,bool transpose,Clock::time_point cutoff):
        kinds(original),width(transpose?h:w),height(transpose?w:h),end(cutoff) {
        if(transpose) for(auto& item:kinds) std::swap(item.w,item.h);
        min_height=height;
        for(const auto& item:kinds) {
            total+=item.copies;min_height=std::min(min_height,item.h);
            if(!item.fixed) min_height=std::min(min_height,item.w);
        }
        before.resize(kinds.size());before0.resize(kinds.size());before90.resize(kinds.size());keys.resize(kinds.size());
        std::uint64_t random=0x6a09e667f3bcc909ULL;
        for(std::size_t i=0;i<kinds.size();++i) {
            random+=0x9e3779b97f4a7c15ULL;std::uint64_t z=random;
            z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;
            keys[i]=z^(z>>31);
            for(std::size_t j=0;j<kinds.size();++j) {
                if((j&255)==0 && expired()) {answer.interrupted=true;break;}
                if(i==j || kinds[j].profit<kinds[i].profit
                    || (kinds[i].profit==kinds[j].profit && i<j)) continue;
                bool same=kinds[i].w==kinds[j].w && kinds[i].h==kinds[j].h;
                bool swapped=kinds[i].w==kinds[j].h && kinds[i].h==kinds[j].w;
                if((same && kinds[i].fixed==kinds[j].fixed)
                    || (swapped && !kinds[i].fixed && !kinds[j].fixed)) before[i].push_back(j);
                if(!kinds[i].fixed && kinds[j].fixed) {
                    if(same) before0[i].push_back(j);
                    if(swapped) before90[i].push_back(j);
                }
            }
            if(answer.interrupted) break;
        }
    }
    Answer run() {
        answer.best=empty();
        for(int width_limit:{1,128}) {
            auto root=empty();std::vector<Ptr> frontier{root};bool pruned=false;
            while(!frontier.empty()) {
                Queue next;History history;
                for(const auto& p:frontier) {
                    if(answer.best->count==total) break;
                    if(expired()) {answer.interrupted=true;break;}
                    auto children=generate(p);++answer.nodes;answer.children+=children.size();
                    for(const auto& child:children) {
                        if(better_result(child,answer.best)) answer.best=child;
                        if(child->count==total || answer.best->count==total) continue;
                        if(next.size()>=static_cast<std::size_t>(width_limit)) pruned=true;
                        if(next.size()<static_cast<std::size_t>(width_limit) || Priority{}(child,*next.rbegin())) {
                            if(admit(next,history,child) && next.size()>static_cast<std::size_t>(width_limit)) {
                                auto worst=*next.rbegin();remove(history,worst);next.erase(worst);
                            }
                        }
                    }
                    if(answer.interrupted) break;
                }
                if(answer.interrupted || answer.best->count==total) break;
                frontier.assign(next.begin(),next.end());
            }
            if(answer.interrupted || answer.best->count==total || !pruned) break;
        }
        return answer;
    }
};

int main()
{
    try {
        auto started=Clock::now();std::string magic;Integer w,h;int count;double seconds;
        if(!(std::cin>>magic>>w>>h>>count>>seconds) || magic!="IC1" || w<=0 || h<=0
            || w>1000000000 || h>1000000000 || count<=0 || count>100000
            || !std::isfinite(seconds) || seconds<=0 || seconds>86400)
            throw std::invalid_argument("invalid standalone header");
        std::vector<Kind> types;int total=0;
        for(int i=0;i<count;++i) {
            Kind item;int fixed;
            if(!(std::cin>>item.w>>item.h>>item.copies>>fixed>>item.profit)
                || item.w<=0 || item.h<=0 || item.w>1000000000 || item.h>1000000000
                || item.copies<=0 || item.copies>100000 || (fixed!=0 && fixed!=1)
                || !std::isfinite(item.profit) || item.profit<=0 || item.profit>1e100)
                throw std::invalid_argument("invalid standalone type");
            item.fixed=fixed!=0;total+=item.copies;
            if(total>100000) throw std::invalid_argument("standalone demand too large");
            if(!((item.w<=w && item.h<=h) || (!item.fixed && item.h<=w && item.w<=h)))
                throw std::invalid_argument("type cannot fit");
            types.push_back(item);
        }
        auto end=started+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
        auto task=[&](bool transpose) {return Search(types,w,h,transpose,end).run();};
        auto future=std::async(std::launch::async,task,true);
        Answer x=task(false),y=future.get();
        bool choose_y=better_result(y.best,x.best);const auto& best=choose_y?y:x;
        std::vector<Piece> pieces;
        for(auto p=best.best;p && p->piece.type>=0;p=p->parent) pieces.push_back(p->piece);
        std::reverse(pieces.begin(),pieces.end());
        std::cout<<"OK "<<pieces.size()<<' '<<std::setprecision(17)<<best.best->profit
            <<' '<<(choose_y?'Y':'X')<<' '<<(x.interrupted||y.interrupted)
            <<' '<<x.nodes+y.nodes<<' '<<x.children+y.children<<' '<<x.rejected+y.rejected<<'\n';
        for(auto p:pieces) std::cout<<p.type<<' '<<(choose_y?p.y:p.x)<<' '<<(choose_y?p.x:p.y)<<' '<<p.rotated<<'\n';
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
