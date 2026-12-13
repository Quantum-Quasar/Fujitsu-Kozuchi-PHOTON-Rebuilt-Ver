#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main() {
    auto reg=ggml_backend_cuda_reg();
    const int n=ggml_backend_reg_dev_count(reg);
    if (n<1 || n>2) return 11;
    auto fn=(ggml_backend_split_buffer_type_t)ggml_backend_reg_get_proc_address(reg,"ggml_backend_split_buffer_type");
    if (!fn) return 12;
    ggml_backend_t gpu=ggml_backend_cuda_init(0);
    constexpr int k=128,m=128,batch=2;
    auto * c=ggml_init({ggml_tensor_overhead()*8+ggml_graph_overhead(),nullptr,true});
    auto * w=ggml_new_tensor_2d(c,GGML_TYPE_F32,k,m);
    auto * x=ggml_new_tensor_2d(c,GGML_TYPE_F32,k,batch);
    auto * y=ggml_mul_mat(c,w,x);
    auto * g=ggml_new_graph(c);ggml_build_forward_expand(g,y);
    auto split=fn(0,nullptr);
    auto * wb=ggml_backend_buft_alloc_buffer(split,ggml_nbytes(w));
    if (!wb || ggml_backend_tensor_alloc(wb,w,ggml_backend_buffer_get_base(wb))!=GGML_STATUS_SUCCESS) return 13;
    auto * db=ggml_backend_alloc_buffer(gpu,ggml_nbytes(x)+ggml_nbytes(y));
    if (!db || ggml_backend_tensor_alloc(db,x,ggml_backend_buffer_get_base(db))!=GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_alloc(db,y,static_cast<char*>(ggml_backend_buffer_get_base(db))+ggml_nbytes(x))!=GGML_STATUS_SUCCESS) return 14;
    std::vector<float> a(k*m),b(k*batch),c0(m*batch),readback(k*m);
    for (size_t i=0;i<a.size();++i) a[i]=float(int(i%41)-20)/64;
    for (size_t i=0;i<b.size();++i) b[i]=float(int(i%19)-9)/32;
    ggml_backend_tensor_set(w,a.data(),0,ggml_nbytes(w));
    ggml_backend_tensor_get(w,readback.data(),0,ggml_nbytes(w));
    if (a!=readback) return 15;
    ggml_backend_tensor_set(x,b.data(),0,ggml_nbytes(x));
    if (ggml_backend_graph_compute(gpu,g)!=GGML_STATUS_SUCCESS) return 16;
    ggml_backend_tensor_get(y,c0.data(),0,ggml_nbytes(y));
    float error=0;
    for (int j=0;j<batch;++j) for(int i=0;i<m;++i) {
        float want=0;
        for(int l=0;l<k;++l) want+=a[i*k+l]*b[j*k+l];
        error=std::max(error,std::abs(want-c0[j*m+i]));
    }
    std::printf("devices=%d buffer=%s max_abs=%g readback=exact\n",n,ggml_backend_buft_name(split),error);
    ggml_backend_buffer_free(db);ggml_backend_buffer_free(wb);ggml_free(c);ggml_backend_free(gpu);
    return error<1e-4 ? 0 : 17;
}
