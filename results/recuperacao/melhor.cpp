
#include <bits/stdc++.h>
using namespace std;
typedef long long ll;
static double T0;static double now(){return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();}
int n,N,K;ll Q;vector<ll> q,E,L,Sv;vector<int> dm;
#define D(a,b) dm[(a)*N+(b)]
static vector<int>cm;
#define C(a,b) cm[(a)*N+(b)]
mt19937_64 rng;static int rnd(int k){return rng()%k;}static double rr(){return (rng()>>11)*(1.0/9007199254740992.0);}
double wC=1,wT=1;
struct Seg{ll D,W,E,L,dist,load;int f,l;bool z;};
static inline Seg node(int i){return {Sv[i],0,E[i],L[i],0,q[i],i,i,false};}
static inline Seg cat(const Seg&a,const Seg&b){if(a.z)return b;if(b.z)return a;ll t=D(a.l,b.f);ll de=a.D-a.W+t;ll wt=max(b.E-de-a.L,0LL);ll tw=max(a.E+de-b.L,0LL);
 return {a.D+b.D+t+wt,a.W+b.W+tw,max(b.E-de,a.E)-wt,min(b.L-de,a.L)+tw,a.dist+b.dist+C(a.l,b.f),a.load+b.load,a.f,b.l,false};}
static const Seg Z={0,0,0,0,0,0,0,0,true};
static inline double cost(const Seg&s){return s.dist+wT*s.W+wC*max(0LL,s.load-Q);}
typedef vector<vector<int>> Sol;
struct Route{vector<int>v;vector<Seg>pre,suf;double c=0;Seg all;ll ver=0;vector<Seg>fw[11],bw[11];
 inline Seg mid(Seg x,int i,int j){while(i<j){int k=__lg(j-i);x=cat(x,fw[k][i]);i+=1<<k;}return x;}
 inline Seg rmid(Seg x,int i,int j){while(i<j){int k=__lg(j-i);j-=1<<k;x=cat(x,bw[k][j]);}return x;}
double ang=0;
 void upd(ll stamp){int m=v.size();pre.resize(m+1);suf.resize(m+1);pre[0]=node(0);for(int i=0;i<m;i++)pre[i+1]=cat(pre[i],node(v[i]));
  suf[m]=node(0);for(int i=m-1;i>=0;i--)suf[i]=cat(node(v[i]),suf[i+1]);all=cat(pre[m],node(0));fw[0].resize(m);for(int i=0;i<m;i++)fw[0][i]=node(v[i]);bw[0]=fw[0];
  for(int k=1;k<11&&(1<<k)<=m;k++){int h=1<<(k-1),c=m-(1<<k)+1;fw[k].resize(c);bw[k].resize(c);for(int i=0;i<c;i++)fw[k][i]=cat(fw[k-1][i],fw[k-1][i+h]),bw[k][i]=cat(bw[k-1][i+h],bw[k-1][i]);}c=m?cost(all):0;ver=stamp;}};
vector<vector<int>> nb;
struct LS{
 vector<Route>R;vector<int>rt,ps;ll stamp=1;vector<int>as,ap;vector<ll>chg;
 void load(const Sol&s,const vector<int>*ss=0,const vector<int>*pp=0){R.assign(K,Route());chg.assign(N,0);if(ss)as=*ss,ap=*pp;else as.assign(N,-1),ap=as;ss0=ss!=0;rt.assign(N,-1);ps.assign(N,-1);stamp++;for(int r=0;r<(int)s.size()&&r<K;r++)R[r].v=s[r];for(int r=0;r<K;r++)fix(r);}
 void fix(int r){R[r].upd(++stamp);auto&w=R[r].v;int m=w.size();bool any=false;for(int i=0;i<m;i++){int u=w[i];rt[u]=r,ps[u]=i;int p=i?w[i-1]:0,s=i+1<m?w[i+1]:0;if(ap[u]!=p||as[u]!=s)ap[u]=p,as[u]=s,chg[u]=stamp,any=true;}if(!any&&ss0)R[r].ver=0;}
 bool ss0=false;
 Sol out(){Sol s;for(auto&r:R)if(r.v.size())s.push_back(r.v);return s;}
 // intra-route: avalia sequência completa
 vector<int>tmp;
 double evalv(const vector<int>&v){Seg s=node(0);for(int x:v)s=cat(s,node(x));return v.empty()?0:cost(cat(s,node(0)));}
 // substitui v[i..i+a) de ra e v[j..j+b) de rb
 bool tryExch(int ra,int i,int a,bool reva,int rb,int j,int b,bool revb){
  Route&A=R[ra],&B=R[rb];
  if(ra!=rb){
   Seg x=A.pre[i];if(revb){for(int k=b-1;k>=0;k--)x=cat(x,node(B.v[j+k]));}else for(int k=0;k<b;k++)x=cat(x,node(B.v[j+k]));x=cat(x,A.suf[i+a]);
   Seg y=B.pre[j];if(reva){for(int k=a-1;k>=0;k--)y=cat(y,node(A.v[i+k]));}else for(int k=0;k<a;k++)y=cat(y,node(A.v[i+k]));y=cat(y,B.suf[j+b]);
   double cx=((int)A.v.size()-a+b)?cost(x):0,cy=((int)B.v.size()-b+a)?cost(y):0;
   if(cx+cy<A.c+B.c-1e-6){
    vector<int>sa(A.v.begin()+i,A.v.begin()+i+a),sb(B.v.begin()+j,B.v.begin()+j+b);if(reva)reverse(sa.begin(),sa.end());if(revb)reverse(sb.begin(),sb.end());
    A.v.erase(A.v.begin()+i,A.v.begin()+i+a);A.v.insert(A.v.begin()+i,sb.begin(),sb.end());
    B.v.erase(B.v.begin()+j,B.v.begin()+j+b);B.v.insert(B.v.begin()+j,sa.begin(),sa.end());fix(ra);fix(rb);return true;}
   return false;
  }
  // mesma rota, blocos disjuntos
  if(i>j){swap(i,j);swap(a,b);swap(reva,revb);}
  if(i+a>j)return false;
  {auto&w=A.v;int m=w.size();auto at=[&](int k){return k<0||k>=m?0:w[k];};
   int bf=revb?w[j+b-1]:(b?w[j]:0),bl=revb?w[j]:(b?w[j+b-1]:0),af=reva?w[i+a-1]:w[i],al=reva?w[i]:w[i+a-1];
   ll old=0,nw=0;int p=at(i-1),s=at(j+b);old=C(p,w[i])+C(w[j+b-1<i+a?i+a-1:i+a-1],at(i+a))+C(w[j-1],at(j))+(b?C(w[j+b-1],s):0);
   if(!b)old=C(p,w[i])+C(w[i+a-1],at(i+a))+(j>i+a?C(w[j-1],at(j)):0);
   else if(j==i+a)old=C(p,w[i])+C(w[i+a-1],w[j])+C(w[j+b-1],s);
   if(!b&&j==i+a)return false;
   if(j==i+a)nw=C(p,bf)+C(bl,af)+C(al,s);
   else if(!b)nw=C(p,at(i+a))+C(w[j-1],af)+C(al,at(j));
   else nw=C(p,bf)+C(bl,w[i+a])+C(w[j-1],af)+C(al,s);
   if(nw-old>=A.c-A.all.dist-1e-6)return false;}
  Seg x=A.pre[i];
  if(revb){for(int k=b-1;k>=0;k--)x=cat(x,node(A.v[j+k]));}else for(int k=0;k<b;k++)x=cat(x,node(A.v[j+k]));
  x=A.mid(x,i+a,j);
  if(reva){for(int k=a-1;k>=0;k--)x=cat(x,node(A.v[i+k]));}else for(int k=0;k<a;k++)x=cat(x,node(A.v[i+k]));
  x=cat(x,A.suf[j+b]);
  if(cost(x)<A.c-1e-6){
   tmp.assign(A.v.begin(),A.v.begin()+i);
   auto app=[&](int s,int len,bool rv){for(int k=0;k<len;k++)tmp.push_back(A.v[rv?s+len-1-k:s+k]);};
   app(j,b,revb);app(i+a,j-i-a,false);app(i,a,reva);app(j+b,A.v.size()-j-b,false);A.v=tmp;fix(ra);return true;}
  return false;
 }
 bool star2(int ra,int i,int rb,int j){ // A[0,i)+B[j..], B[0,j)+A[i..]
  Route&A=R[ra],&B=R[rb];Seg x=cat(A.pre[i],B.suf[j]),y=cat(B.pre[j],A.suf[i]);
  double cx=(i+(int)B.v.size()-j)?cost(x):0,cy=(j+(int)A.v.size()-i)?cost(y):0;
  if(cx+cy<A.c+B.c-1e-6){vector<int>a(A.v.begin(),A.v.begin()+i),b(B.v.begin(),B.v.begin()+j);a.insert(a.end(),B.v.begin()+j,B.v.end());b.insert(b.end(),A.v.begin()+i,A.v.end());A.v=a;B.v=b;fix(ra);fix(rb);return true;}
  return false;}
 bool rev(int r,int i,int j){Route&A=R[r];int m=A.v.size(),p=i?A.v[i-1]:0,s=j+1<m?A.v[j+1]:0;
  if(C(p,A.v[j])+C(A.v[i],s)-C(p,A.v[i])-C(A.v[j],s)>=A.c-A.all.dist-1e-6)return false;
  Seg x=cat(A.rmid(A.pre[i],i,j+1),A.suf[j+1]);
  if(cost(x)<A.c-1e-6){reverse(A.v.begin()+i,A.v.begin()+j+1);fix(r);return true;}return false;}
 bool pairMoves(int u,int v){
  int ra=rt[u],rb=rt[v],i=ps[u],j=ps[v];int la=R[ra].v.size(),lb=R[rb].v.size();
  // mover bloco de u para depois/antes de v
  for(int a=1;a<=3&&i+a<=la;a++){
   if(ra==rb&&j>=i&&j<i+a)continue;
   for(int p=j+1;p>=j;p--){ if(ra==rb&&p>i&&p<i+a)continue;
    for(int rv=0;rv<(a>1?2:1);rv++) if(tryExch(ra,i,a,rv,rb,p,0,false))return true;}
  }
  // trocas
  for(int a=1;a<=3&&i+a<=la;a++)for(int b=1;b<=a&&j+b<=lb;b++){
   if(tryExch(ra,i,a,false,rb,j,b,false))return true;
   if(j+1+b<=lb&&tryExch(ra,i,a,false,rb,j+1,b,false))return true;}
  if(ra!=rb){ if(star2(ra,i+1,rb,j))return true; if(star2(ra,i,rb,j+1))return true;}
  else if(i+1<j){ if(rev(ra,i+1,j))return true;}
  return false;
 }
 // SWAP*
 struct B3{double c[3];int p[3];};
 B3 best3(int u,int rb){B3 b;for(int k=0;k<3;k++)b.c[k]=1e18,b.p[k]=-9;Route&B=R[rb];Seg nu=node(u);
  for(int p=0;p<=(int)B.v.size();p++){double c=cost(cat(cat(B.pre[p],nu),B.suf[p]))-B.c;
   for(int k=0;k<3;k++)if(c<b.c[k]){for(int m=2;m>k;m--)b.c[m]=b.c[m-1],b.p[m]=b.p[m-1];b.c[k]=c;b.p[k]=p;break;}}return b;}
 double without(int r,int i,int u,const B3&b,int&pos){ // troca v[i] por u
  Route&A=R[r];Seg nu=node(u);double best=cost(cat(cat(A.pre[i],nu),A.suf[i+1]));pos=i;
  for(int k=0;k<3;k++){int p=b.p[k];if(p<0||p==i||p==i+1)continue;Seg x;
   if(p<i){x=cat(A.mid(cat(A.pre[p],nu),p,i),A.suf[i+1]);}
   else{x=cat(cat(A.mid(A.pre[i],i+1,p),nu),A.suf[p]);}
   double c=cost(x);if(c<best)best=c,pos=p;}
  return best;}
 bool swapStar(int ra,int rb){
  Route&A=R[ra],&B=R[rb];if(A.v.empty()||B.v.empty())return false;
  vector<B3>va,vb;for(int u:A.v)va.push_back(best3(u,rb));for(int v:B.v)vb.push_back(best3(v,ra));
  double best=-1e-6;int bi=-1,bj=0,bpa=0,bpb=0;vector<double>ga,gb;for(int i=0;i<(int)A.v.size();i++)ga.push_back(cost(cat(A.pre[i],A.suf[i+1]))-A.c);for(int j=0;j<(int)B.v.size();j++)gb.push_back(cost(cat(B.pre[j],B.suf[j+1]))-B.c);
  for(int i=0;i<(int)A.v.size();i++)for(int j=0;j<(int)B.v.size();j++){
   int u=A.v[i],v=B.v[j];ll dl=q[v]-q[u];
   double lp=wC*(max(0LL,A.all.load+dl-Q)+max(0LL,B.all.load-dl-Q));
   if(ga[i]+gb[j]+min(va[i].c[0],1e17)+min(vb[j].c[0],1e17)>0)continue;if(lp-A.c-B.c>0)continue;
   int pa,pb;double ca=without(ra,i,v,vb[j],pa);double cb=without(rb,j,u,va[i],pb);
   double d=ca+cb-A.c-B.c;if(d<best)best=d,bi=i,bj=j,bpa=pa,bpb=pb;}
  if(bi<0)return false;
  int u=A.v[bi],v=B.v[bj];
  auto ap=[&](vector<int>&w,int rem,int p,int x){ if(p==rem){w[rem]=x;return;} w.insert(w.begin()+p,x);w.erase(w.begin()+(p<=rem?rem+1:rem));};
  ap(A.v,bi,bpa,v);ap(B.v,bj,bpb,u);fix(ra);fix(rb);return true;}
 void run(){
  vector<int>ord(n);iota(ord.begin(),ord.end(),1);shuffle(ord.begin(),ord.end(),rng);
  vector<ll>last(N,0);map<pair<int,int>,ll>sw;
  for(int loop=0;loop<30;loop++){
   bool any=false;
   for(int u:ord){ll lt=last[u];last[u]=stamp;
    for(int v:nb[u]){
     if(max(chg[u],chg[v])<=lt)continue;
     if(pairMoves(u,v))any=true;
    }
    if(loop&&chg[u]>lt){ // rota vazia
     int e=-1;for(int r=0;r<K;r++)if(R[r].v.empty()){e=r;break;}
     if(e>=0){if(tryExch(rt[u],ps[u],1,0,e,0,0,0))any=true;else if(star2(rt[u],ps[u],e,0))any=true;}}
   }
   if(!any){
    vector<double>cx(K),cy(K),ex(K),ey(K);
    for(int r=0;r<K;r++){double mnx=1e9,mny=1e9,mxx=-1e9,mxy=-1e9;for(int u:R[r].v){mnx=min(mnx,X[u]);mxx=max(mxx,X[u]);mny=min(mny,Y[u]);mxy=max(mxy,Y[u]);}cx[r]=mnx;ex[r]=mxx;cy[r]=mny;ey[r]=mxy;}
    for(int a=0;a<K;a++)for(int b=a+1;b<K;b++){
     if(cx[a]>ex[b]||cx[b]>ex[a]||cy[a]>ey[b]||cy[b]>ey[a])continue;
     ll&t=sw[{a,b}];if(max(R[a].ver,R[b].ver)<=t)continue;t=stamp;
     if(swapStar(a,b))any=true;}
    if(!any)break;
   }
  }
 }
 static vector<double>X,Y;
};
vector<double>LS::X,LS::Y;
struct Ind{Sol s;ll dist=0,ex=0,tw=0;double pc=0;vector<int>succ,pred;double fit=0;bool feas()const{return !ex&&!tw;}};
Ind mk(const Sol&s){Ind I;I.s=s;I.succ.assign(N,0);I.pred.assign(N,0);
 for(auto&r:s){Seg x=node(0);int p=0;for(int u:r){x=cat(x,node(u));I.pred[u]=p;if(p)I.succ[p]=u;p=u;}x=cat(x,node(0));I.dist+=x.dist;I.tw+=x.W;I.ex+=max(0LL,x.load-Q);}
 I.pc=I.dist+wT*I.tw+wC*I.ex;return I;}
double bp(const Ind&a,const Ind&b){int d=0;for(int u=1;u<N;u++){d+=(a.succ[u]!=b.succ[u]&&a.succ[u]!=b.pred[u]);d+=(a.pred[u]==0&&b.pred[u]!=0&&b.succ[u]!=0);}return double(d)/n;}
static void fitness(vector<Ind>&P,const vector<double>&div){int m=P.size();vector<int>a(m),b(m);iota(a.begin(),a.end(),0);b=a;
 sort(a.begin(),a.end(),[&](int x,int y){return P[x].pc<P[y].pc;});sort(b.begin(),b.end(),[&](int x,int y){return div[x]>div[y];});
 double w=1-min(4,m)/(double)m;for(int i=0;i<m;i++)P[a[i]].fit=(double)i/m;for(int i=0;i<m;i++)P[b[i]].fit+=w*i/m;}
void insertAll(LS&ls,vector<int>&U){
 static double blink=getenv("BLINK")?atof(getenv("BLINK")):0.02;
 shuffle(U.begin(),U.end(),rng);
 if(blink>0){int o=rnd(8);if(o<4)stable_sort(U.begin(),U.end(),[&](int a,int b){return o==0?q[a]>q[b]:o==1?D(0,a)>D(0,b):o==2?L[a]-E[a]<L[b]-E[b]:E[a]<E[b];});}
 for(int u:U){double bc=1e18;int br=0,bpos=0;Seg nu=node(u);bool em=false;
  for(int r=0;r<K;r++){Route&A=ls.R[r];if(A.v.empty()){if(em)continue;em=true;}
   for(int p=0;p<=(int)A.v.size();p++){double c=cost(cat(cat(A.pre[p],nu),A.suf[p]))-A.c;if(c<bc&&(blink<=0||rr()>blink))bc=c,br=r,bpos=p;}}
  ls.R[br].v.insert(ls.R[br].v.begin()+bpos,u);ls.fix(br);}
}
Sol srex(LS&ls,const Ind&A,const Ind&B){
 int na=A.s.size(),nbx=B.s.size();
 // rotas de A removidas: vizinhas entre si
 int k=1+rnd(max(1,na/2+1));k=min(k,na);
 vector<char>gone(na,0);int seed=1+rnd(n);vector<int>ra(N,-1);for(int r=0;r<na;r++)for(int u:A.s[r])ra[u]=r;
 int c=0;gone[ra[seed]]=1;c=1;for(int v:nb[seed]){if(c>=k)break;if(!gone[ra[v]])gone[ra[v]]=1,c++;}
 vector<char>freeC(N,0),used(N,0);for(int r=0;r<na;r++)if(gone[r])for(int u:A.s[r])freeC[u]=1;
 Sol child;for(int r=0;r<na;r++)if(!gone[r]){child.push_back(A.s[r]);for(int u:A.s[r])used[u]=1;}
 vector<pair<double,int>>sc;for(int r=0;r<nbx;r++){int f=0;for(int u:B.s[r])f+=freeC[u];sc.push_back({(double)f/B.s[r].size()+1e-3*rr(),r});}
 sort(sc.rbegin(),sc.rend());
 for(auto&p:sc){if((int)child.size()>=K||(int)child.size()>=na)break;vector<int>w;for(int u:B.s[p.second])if(!used[u])w.push_back(u),used[u]=1;if(w.size())child.push_back(w);}
 vector<int>U;for(int u=1;u<N;u++)if(!used[u])U.push_back(u);
 ls.load(child);insertAll(ls,U);return ls.out();
}
Sol perturb(LS&ls,const Sol&s,int m){
 ls.load(s);int seed=1+rnd(n);vector<int>U={seed};static int STR=getenv("STR")?1:0;
 if(m>=n){U.resize(n);iota(U.begin(),U.end(),1);}else if(STR){U.clear();vector<char>hit(K,0);vector<int>c={seed};c.insert(c.end(),nb[seed].begin(),nb[seed].end());
  for(int v:c){if((int)U.size()>=m)break;int r=ls.rt[v];if(r<0||hit[r])continue;hit[r]=1;int len=ls.R[r].v.size(),l=1+rnd(min(len,10)),i=ls.ps[v];
   int lo=max(0,i-l+1),hi=min(i,len-l),st=lo+rnd(hi-lo+1);for(int k=st;k<st+l;k++)U.push_back(ls.R[r].v[k]);}}
 else for(int v:nb[seed]){if((int)U.size()>=m)break;U.push_back(v);}
 for(int u:U){int r=ls.rt[u];auto&w=ls.R[r].v;w.erase(find(w.begin(),w.end(),u));ls.fix(r);}
 insertAll(ls,U);return ls.out();}
int main(int argc,char**argv){
 T0=now();double TL=atof(argv[2]);rng.seed(strtoull(argv[3],0,10)*7919+1);string init;for(int i=4;i+1<argc;i++)if(string(argv[i])=="--init")init=argv[i+1];
 ifstream f(argv[1]);string line,sec;vector<double>X,Y;
 while(getline(f,line)){
  if(line.find("DIMENSION")!=string::npos){N=stoi(line.substr(line.find(':')+1));X.assign(N,0);Y=X;q.assign(N,0);E=L=Sv=q;continue;}
  if(line.find("CAPACITY")!=string::npos){Q=stoll(line.substr(line.find(':')+1));continue;}
  if(line.find("SECTION")!=string::npos){sec=line.substr(0,line.find("SECTION")+7);continue;}
  istringstream is(line);int id;if(!(is>>id))continue;id--;if(id<0||id>=N)continue;
  if(sec=="NODE_COORD_SECTION")is>>X[id]>>Y[id];else if(sec=="DEMAND_SECTION")is>>q[id];else if(sec=="SERVICE_TIME_SECTION")is>>Sv[id];else if(sec=="TIME_WINDOW_SECTION")is>>E[id]>>L[id];}
 n=N-1;dm.resize(N*N);for(int i=0;i<N;i++)for(int j=0;j<N;j++)D(i,j)=(int)(hypot(X[i]-X[j],Y[i]-Y[j])+0.5);
 LS::X=X;LS::Y=Y;cm=dm;
 Sol start;{ifstream s(init);while(getline(s,line)){auto p=line.find(':');if(line.rfind("Route",0)!=0)continue;istringstream is(line.substr(p+1));vector<int>r;int x;while(is>>x)r.push_back(x);if(r.size())start.push_back(r);}}
 K=start.size();
 nb.assign(N,{});const int G=min(getenv("G")?atoi(getenv("G")):20,n-1);
 for(int i=1;i<N;i++){vector<pair<double,int>>c;for(int j=1;j<N;j++)if(i!=j){
   auto pr=[&](int a,int b){double w=max(0.0,(double)E[b]-Sv[a]-D(a,b)-L[a]),t=max(0.0,(double)E[a]+Sv[a]+D(a,b)-L[b]);return D(a,b)+0.2*w+1.0*t;};
   c.push_back({min(pr(i,j),pr(j,i)),j});}
  sort(c.begin(),c.end());for(int k=0;k<G;k++)nb[i].push_back(c[k].second);}
 double md=0,mq=0;for(int i=1;i<N;i++){mq+=q[i];for(int v:nb[i])md+=D(i,v);}md/=n*G;mq/=n;
 double uC=md/max(1.0,mq);wC=2*uC;wT=1;
 LS ls;
 Ind best=mk(start);int zero=getenv("ZERO")?1:0;Ind olds=best;if(zero){best.dist=LLONG_MAX/4;}vector<Ind>Fz,In;
 auto ev=[](const char*k,double d){const char*s=getenv(k);return s?atof(s):d;};
 int MU=ev("MU",20),LAM=ev("LAM",30);double pmut=ev("0.1",0.1);int pruin=ev("30",30);
 auto better=[&](const Ind&a){return a.feas()&&a.dist<best.dist;};
 auto survive=[&](vector<Ind>&P){
  while((int)P.size()>MU){
   int m=P.size();vector<double>div(m);vector<char>clone(m,0);
   vector<vector<double>>dd(m,vector<double>(m,0));for(int i=0;i<m;i++)for(int j=i+1;j<m;j++)dd[i][j]=dd[j][i]=bp(P[i],P[j]);
   for(int i=0;i<m;i++){vector<double>v;for(int j=0;j<m;j++)if(i!=j)v.push_back(dd[i][j]);sort(v.begin(),v.end());int c=min<int>(5,v.size());div[i]=accumulate(v.begin(),v.begin()+c,0.0)/c;clone[i]=v[0]<1e-9;}
   fitness(P,div);int w=-1;double wf=-1;for(int i=0;i<m;i++){double f=P[i].fit+(clone[i]?10:0);if(f>wf)wf=f,w=i;}
   P.erase(P.begin()+w);}
 };
 int cntC=0,cntT=0,cnt=0;
 auto add=[&](Ind I){vector<Ind>&P=I.feas()?Fz:In;P.push_back(I);if((int)P.size()>MU+LAM)survive(P);};
 auto educate=[&](const Sol&s,const Ind*par){
  if(par)ls.load(s,&par->succ,&par->pred);else ls.load(s);ls.run();Ind I=mk(ls.out());
  cnt++;cntC+=I.ex==0;cntT+=I.tw==0;
  bool imp=better(I);if(imp)best=I;add(I);
  if(!I.feas()&&rnd(2)){double a=wC,b=wT;wC*=10;wT*=10;ls.load(I.s);ls.run();Ind J=mk(ls.out());wC=a;wT=b;if(J.feas()){J.pc=J.dist;if(better(J))best=J,imp=true;add(J);}}
  return imp;
 };
 ll it=0,lastImp=0;

 string mode=getenv("MODE")?getenv("MODE"):"hgs";
 if(mode!="hgs"){
  wC=8*uC;wT=8;
  auto ev2=[](const char*k,double d){const char*s=getenv(k);return s?atof(s):d;};
  double lam=ev2("LAMBDA",0.1),temp=ev2("TEMP",0.0005);int npen=ev2("NPEN",2),mmax=ev2("MARCS",8);
  ls.load(start);ls.run();
  Ind cur=mk(ls.out());if(!cur.feas())cur=best;if(cur.dist<best.dist)best=cur;
  ll itn=0,lastImp=0;int fc=0,tot=0;
  auto touch=[&](int u){if(u&&ls.rt[u]>=0){ls.chg[u]=++ls.stamp;}};
  auto refix=[&](const vector<pair<int,int>>&arcs){for(auto&a:arcs){for(int u:{a.first,a.second})if(u){ls.fix(ls.rt[u]);touch(u);}}};
  auto chk=[&](){Ind I=mk(ls.out());return I;};
  if(mode=="gls"){
   vector<int>pn(N*N,0);ls.load(cur.s,&cur.succ,&cur.pred);
   fill(ls.chg.begin(),ls.chg.end(),1);for(int r=0;r<K;r++)ls.R[r].ver=1;
   int lm=max(1,(int)lround(lam*cur.dist/(double)(n+K)));
   while(now()-T0<TL*0.96-0.2){
    itn++;ls.run();
    // custo verdadeiro
    ll td=0,ex=0,tw=0;for(auto&R_:ls.R){if(R_.v.empty())continue;int p=0;for(int u:R_.v)td+=D(p,u),p=u;td+=D(p,0);tw+=R_.all.W;ex+=max(0LL,R_.all.load-Q);}
    tot++;if(!ex&&!tw){fc++;if(td<best.dist){auto save=cm;cm=dm;best=mk(ls.out());cm=save;lastImp=itn;}}
    if(tot==100){if(fc<30)wC*=1.3,wT*=1.3;else if(fc>70)wC*=0.8,wT*=0.8;wT=min(max(wT,1.0),500.0);wC=min(max(wC,uC),500*uC);tot=fc=0;}
    if(itn%(ll)ev2("RESET",3000)==0){fill(pn.begin(),pn.end(),0);cm=dm;ls.load(best.s,&best.succ,&best.pred);fill(ls.chg.begin(),ls.chg.end(),1);for(int r=0;r<K;r++)ls.fix(r),ls.R[r].ver=ls.stamp;continue;}
    vector<pair<double,pair<int,int>>>ut;for(auto&R_:ls.R){if(R_.v.empty())continue;int p=0;for(int i=0;i<=(int)R_.v.size();i++){int u=i<(int)R_.v.size()?R_.v[i]:0;ut.push_back({D(p,u)*(0.7+0.6*rr())/(1.0+pn[p*N+u]),{p,u}});p=u;}}
    int k=min<int>(npen,ut.size());partial_sort(ut.begin(),ut.begin()+k,ut.end(),[](auto&a,auto&b){return a.first>b.first;});
    vector<pair<int,int>>arcs;for(int i=0;i<k;i++){auto a=ut[i].second;pn[a.first*N+a.second]++;pn[a.second*N+a.first]++;C(a.first,a.second)+=lm;C(a.second,a.first)+=lm;arcs.push_back(a);}
    fill(ls.chg.begin(),ls.chg.end(),0);for(auto&R_:ls.R)R_.ver=0;refix(arcs);
   }
  }else{
   int M=max(1LL,(ll)(cur.dist/(n+K)*ev2("BIG",3.0)));
   while(now()-T0<TL*0.96-0.2){
    itn++;
    ls.load(cur.s,&cur.succ,&cur.pred);
    int seed=1+rnd(n),m=2+rnd(mmax-1);vector<pair<int,int>>arcs;
    vector<int>near={seed};for(int v:nb[seed])near.push_back(v);
    for(int tries=0;tries<m*3&&(int)arcs.size()<m;tries++){int u=near[rnd(min<int>(near.size(),2+m*2))];if(C(0,0)<0)break;int v=rnd(2)?cur.succ[u]:cur.pred[u];
     if(C(u,v)!=D(u,v))continue;int add=M/2+rnd(M);C(u,v)+=add;C(v,u)=C(u,v);arcs.push_back({u,v});}
    fill(ls.chg.begin(),ls.chg.end(),0);for(auto&R_:ls.R)R_.ver=0;refix(arcs);ls.run();
    for(auto&a:arcs)C(a.first,a.second)=D(a.first,a.second),C(a.second,a.first)=D(a.second,a.first);
    for(int r=0;r<K;r++){ll v=ls.R[r].ver;ls.fix(r);ls.R[r].ver=v;}
    for(auto&a:arcs){touch(a.first);touch(a.second);}
    ls.run();
    Ind I=chk();
    if(I.feas()){
     if(I.dist<best.dist)best=I,lastImp=itn;
     if(I.dist<cur.dist-temp*best.dist/sqrt((double)n)*log(rr()+1e-12))cur=I;
    }
    if(itn%(ll)ev2("RESET",2000)==0)cur=best;
   }
  }
  int k=1;for(auto&r:best.s){printf("Route #%d:",k++);for(int u:r)printf(" %d",u);printf("\n");}
  printf("Cost %lld\n",best.dist);fprintf(stderr,"it=%lld dist=%lld last=%lld\n",itn,best.dist,lastImp);return 0;
 }
 if(!zero)add(best);
 int scratch=getenv("SCRATCH")?1:0;
 for(int i=0;i<MU*2&&now()-T0<TL*0.25;i++){Sol s=i==0&&!zero?start:perturb(ls,start,scratch||zero?n:5+rnd(max(2,min(n/3,60))));educate(s,i&&!scratch?&best:0);}
 while(now()-T0<TL*0.96-0.2){
  it++;
  // fitness
  for(auto*P:{&Fz,&In}){if(P->size()<2||it%10)continue;int m=P->size();vector<double>div(m);for(int i=0;i<m;i++){vector<double>v;for(int j=0;j<m;j++)if(i!=j)v.push_back(bp((*P)[i],(*P)[j]));int c=min<int>(5,v.size());partial_sort(v.begin(),v.begin()+c,v.end());div[i]=accumulate(v.begin(),v.begin()+c,0.0)/c;}fitness(*P,div);}
  auto pick=[&]()->Ind&{int m=Fz.size()+In.size();auto get=[&]()->Ind&{int i=rnd(m);return i<(int)Fz.size()?Fz[i]:In[i-Fz.size()];};Ind&a=get();Ind&b=get();return a.fit<b.fit?a:b;};
  Ind A=pick(),B=pick();
  Sol child;const Ind*par=&A;
  double r=rr();
  if(r<pmut)par=r<pmut/2&&!best.s.empty()&&best.dist<LLONG_MAX/8?&best:&A,child=perturb(ls,par->s,5+rnd(pruin));
  else child=srex(ls,A,B);
  Ind parc=*par;if(educate(child,&parc))lastImp=it;
  if(cnt>=50){double fc=(double)cntC/cnt,ft=(double)cntT/cnt;auto ad=[&](double&w,double f,double u){if(f<0.35)w*=1.25;else if(f>0.55)w*=0.83;w=min(max(w,u*0.05),u*500);};ad(wC,fc,uC);ad(wT,ft,1);cnt=cntC=cntT=0;
   for(auto&I:In)I.pc=I.dist+wT*I.tw+wC*I.ex;}
 }
 if(best.dist>=LLONG_MAX/8){best=olds;fprintf(stderr,"SEMVIAVEL ");}
 int k=1;for(auto&r:best.s){printf("Route #%d:",k++);for(int u:r)printf(" %d",u);printf("\n");}
 if(best.dist>=LLONG_MAX/8)best=olds;
 printf("Cost %lld\n",best.dist);fflush(stdout);fprintf(stderr,"it=%lld dist=%lld last=%lld\n",it,best.dist,lastImp);
}
