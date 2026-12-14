// OpenCL C 1.2. All heights, phases, coefficients and reductions use FP64.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF
#define WG 128
#define PI_ 3.14159265358979323846264338327950288
#define MASK_ 0x1fffffffu
#define KADD(s,c,x) do { double4 v_=(x)-(c); double4 t_=(s)+v_; (c)=(t_-(s))-v_; (s)=t_; } while(0)

inline void reduce4(double4 s, __local double4 *a, __global double4 *out) {
    uint i=get_local_id(0);
    a[i]=s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint j=WG/2; j>0; j>>=1) {
        if(i<j) a[i]+=a[i+j];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(i==0) out[get_group_id(0)]=a[0];
}

// Odd primes 3..113 occupy distinct bits. For p>=127 the upper 3 bits
// are a slot counter. 127^6 > 506605282325, so five large slots suffice.
// Only one work item touches a given pair (prime, multiple).
inline void mark(ulong lo, uint len, uint ix, uint lane, uint stride, uint span,
                 __global const uint *primes, __global uint *flags,
                 __global uint *slots) {
    uint p=primes[ix];
    ulong base=max((ulong)p*p,((lo-1)/p+1)*p);
    ulong first=base-lo+(ulong)lane*p;
    ulong end=min((ulong)len,first+(ulong)span*p);
    for (ulong j=first;j<end;j+=(ulong)stride*p) {
        uint off=(uint)j;
        if(ix<29) atomic_add(flags+off,1u<<ix);
        else {
            uint rank=atomic_add(flags+off,1u<<29)>>29;
            if(rank<5) slots[rank*len+off]=ix;
        }
    }
}

__kernel void sieve_dense(ulong lo,uint len,__global const uint *primes,
                          __global const uint *jobs,__global uint *flags,__global uint *slots) {
    uint code=jobs[get_group_id(0)];
    mark(lo,len,code&65535u,(code>>16)*4096u+get_local_id(0),WG,4096u,primes,flags,slots);
}

__kernel void sieve_sparse(ulong lo,uint len,__global const uint *primes,
                           uint start,uint count,__global uint *flags,__global uint *slots) {
    uint j=get_global_id(0),ix=start+j/8;
    if(ix<count) mark(lo,len,ix,j%8,8,len,primes,flags,slots);
}

inline uint cls(ulong p) {
    uint m=(uint)p&3u, n=(uint)(p%5);
    int a=m==1?1:(m==3?-1:0);
    int b=n==1||n==4?1:(n==0?0:-1);
    return 3*(a+1)+b+1;
}
// The four columns are A*A, A*B, C*C and B*B.
// For h multiplicative, update (h, h*Lambda) without dividing by h(p^e).
inline void factor(uint cat,uint e,double lp,__global const double4 *tbl,
                   double4 *f,double4 *g) {
    uint k=2*(cat*40+e);
    double4 val=tbl[k],prior=tbl[k+1];
    *g=(*g)*val+(*f)*prior*lp;
    *f*=val;
}

inline void odd_factor(uint ix,__global const uint *primes,__global const uint *cats,
                       __global const double2 *meta,__global const double4 *tbl,
                       ulong *rem,double4 *f,double4 *g) {
    uint p=primes[ix];
    double2 m=meta[ix];
    // The first division is exact by the sieve. All quotients are < 2^39.
    // Test subsequent divisions using the original integer, not a tolerance.
    ulong r=convert_ulong_rte(convert_double(*rem)*m.x);
    uint e=1;
    while(r>=p) {
        ulong q=convert_ulong_rte(convert_double(r)*m.x);
        if(q*p!=r) break;
        r=q; ++e;
    }
    *rem=r;
    factor(cats[ix],e,m.y,tbl,f,g);
}

#define SWAP_IF(a,b) do {uint low_=min(a,b);b=max(a,b);a=low_;} while(0)
__kernel void terms(ulong lo,uint len,ulong last4,
                    __global const uint *flags,__global const uint *slots,
                    __global const uint *primes,__global const uint *cats,
                    __global const double2 *meta,__global const double4 *tbl,
                    __global double4 *out,__global uint *fault) {
    __local double4 shared[WG];
    double4 sum=0.0,err=0.0;
    for(uint i=get_global_id(0);i<len;i+=get_global_size(0)) {
        ulong n=lo+i, rem=n;
        uint word=flags[i], bits=word&MASK_, count=word>>29;
        double4 f=1.0, g=0.0;
        if(!(n&1ul)) {
            uint e=63u-(uint)clz(n&(-n));
            rem>>=e;
            factor(3u,e,0.693147180559945309417232121458,tbl,&f,&g);
        }
        while(bits) {
            uint ix=31u-clz(bits&(-bits));
            bits&=bits-1u;
            odd_factor(ix,primes,cats,meta,tbl,&rem,&f,&g);
        }
        if(count>5) { atomic_or(fault,1u); continue; }
        if(count) {
            // Fixed sorting network removes dependence on atomic insertion order.
            uint a=slots[i], b=count>1?slots[len+i]:~0u, c=count>2?slots[2*len+i]:~0u;
            uint d=count>3?slots[3*len+i]:~0u, h=count>4?slots[4*len+i]:~0u;
            SWAP_IF(a,b);SWAP_IF(d,h);SWAP_IF(c,h);SWAP_IF(c,d);SWAP_IF(b,h);
            SWAP_IF(a,d);SWAP_IF(a,c);SWAP_IF(b,d);SWAP_IF(b,c);
            odd_factor(a,primes,cats,meta,tbl,&rem,&f,&g);
            if(count>1) odd_factor(b,primes,cats,meta,tbl,&rem,&f,&g);
            if(count>2) odd_factor(c,primes,cats,meta,tbl,&rem,&f,&g);
            if(count>3) odd_factor(d,primes,cats,meta,tbl,&rem,&f,&g);
            if(count>4) odd_factor(h,primes,cats,meta,tbl,&rem,&f,&g);
        }
        if(rem>1) factor(cls(rem),1,log((double)rem),tbl,&f,&g);
        double r=f.x+2.0*f.y+f.w,m=g.x+2.0*g.y+g.w;
        double x=(double)n, t=sqrt(x), scale=1.0/sqrt(t);
        double4 piece=0.0;
        if(r!=0.0 || m!=0.0) {
            double osc=cos(PI_*.25-(4.0*PI_/sqrt(20.0))*t)*scale;
            piece.xy=(double2)(m,r*(.5*log(x/20.0)))*osc;
        }
        if(n<=last4 && (f.z!=0.0 || g.z!=0.0)) {
            double osc=cos(PI_*.25-2.0*PI_*t)*scale;
            piece.zw=(double2)(g.z,f.z*(.5*log(x/4.0)))*(16.0*osc);
        }
        KADD(sum,err,piece);
    }
    reduce4(sum,shared,out);
}

__kernel void finish_terms(uint n,__global const double4 *in,__global double4 *out) {
    __local double4 shared[WG];
    double4 s=0.0,c=0.0;
    for(uint i=get_global_id(0);i<n;i+=get_global_size(0)) KADD(s,c,in[i]);
    reduce4(s,shared,out);
}

// For each critical-line ordinate compute L(s,chi_-4) and L(s,chi_5).
// Sum the two character series together to reuse the expensive phases.
inline int chi4(uint n) { return (n&1u)?((n&2u)?-1:1):0; }
inline int chi5(uint n) {
    uint r=n%5;
    return r==0?0:((r==1||r==4)?1:-1);
}
inline double2 product(double2 z,double2 w) {
    return (double2)(z.x*w.x-z.y*w.y,z.x*w.y+z.y*w.x);
}
inline double2 cis_(double a) {
    double c;
    double s=sincos(a,&c);
    return (double2)(c,s);
}

// q^(-s) zeta(s,x) tail, x=K+a/q. Absorb the character in the caller.
// Recurring in (s)_j / x^j avoids large intermediate powers.
inline double2 tail(double t,uint q,uint a,uint K,__global const double *bern) {
    double x=(double)K+(double)a/q;
    double2 total=(double2)(.5,0.0)+(double2)(-.5,-t)*(x/(.25+t*t));
    double2 z=(double2)(.5,t)/x;
    for (uint j=0;j<14;j++) {
        total+=bern[j]*z;
        if(j!=13) {
            z=product(z,(double2)(1.5+2*j,t)/x);
            z=product(z,(double2)(2.5+2*j,t)/x);
        }
    }
    double v=(double)(q*K+a);
    return product(total,cis_(-t*log(v)))/sqrt(v);
}

__kernel void logs_and_roots(uint n,__global double2 *tab) {
    uint k=get_global_id(0)+1;
    if(k<=n) tab[k]=(double2)(log((double)k),1.0/sqrt((double)k));
}

__kernel void moments(__global const double *times,uint first,double multiple,
                      __global const double2 *tab,__global const double *bern,
                      __global double *out) {
    __local double4 work[WG];
    uint r=get_group_id(0),j=get_local_id(0);
    double t=times[first+r];
    uint K=max((uint)16,convert_uint_rtp(multiple*t/(2*PI_)));
    double4 sum=0.0,err=0.0;
    for(uint k=j+1;k<5*K;k+=WG) {
        double2 w=tab[k];
        double2 term=cis_(-t*w.x)*w.y;
        double4 v=(double4)(term*(k<4*K?chi4(k):0),term*chi5(k));
        KADD(sum,err,v);
    }
    if (j<6) {
        uint q=j<2?4:5;
        uint a=j<2?1+2*j:j-1;
        double2 u=tail(t,q,a,K,bern);
        if(q==4) sum.xy+=u*chi4(a);
        else sum.zw+=u*chi5(a);
    }
    work[j]=sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint step=WG/2;step>0;step>>=1) {
        if(j<step) work[j]+=work[j+step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(!j) {
        double4 s=work[0];
        out[r]=dot(s.xy,s.xy)*dot(s.zw,s.zw);
    }
}

