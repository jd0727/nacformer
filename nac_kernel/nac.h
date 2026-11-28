#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <math.h> 
#include <stdio.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <iostream>   
#include <string>  
#include <cmath>


#define NBANK 32

#define DIV_FLOOR(val,base) (val/base)
#define DIV_CEIL(val,base) ((val+base-1)/base)

#define SPLIT2(idx,idx0,idx1,size0,size1) \
const int idx1 = idx %size1;\
const int idx0 = idx /size1;
#define MERGE2(idx0,idx1,size0,size1) idx0*size1+idx1

#define SPLIT3(idx,idx0,idx1,idx2,size0,size1,size2) \
int tmp=idx;\
const int idx2 = tmp % size2;tmp/=size2;\
const int idx1 = tmp % size1;tmp/=size1;\
const int idx0 = tmp;

#define MERGE3(idx0,idx1,idx2,size0,size1,size2) (idx0*size1+idx1)*size2+idx2

#define SPLIT4(idx,idx0,idx1,idx2,idx3,size0,size1,size2,size3) \
int tmp=idx;\
const int idx3 = tmp % size3;tmp/=size3;\
const int idx2 = tmp % size2;tmp/=size2;\
const int idx1 = tmp % size1;tmp/=size1;\
const int idx0 = tmp;

#define MERGE4(idx0,idx1,idx2,idx3,size0,size1,size2,size3) ((idx0*size1+idx1)*size2+idx2)*size3+idx3

#define SPLIT5(idx,idx0,idx1,idx2,idx3,idx4,size0,size1,size2,size3,size4) \
int tmp=idx;\
const int idx4 = tmp % size4;tmp/=size4;\
const int idx3 = tmp % size3;tmp/=size3;\
const int idx2 = tmp % size2;tmp/=size2;\
const int idx1 = tmp % size1;tmp/=size1;\
const int idx0 = tmp;

#define MERGE5(idx0,idx1,idx2,idx3,idx4,size0,size1,size2,size3,size4) (((idx0*size1+idx1)*size2+idx2)*size3+idx3)*size4+idx4

#define SPLIT6(idx,idx0,idx1,idx2,idx3,idx4,idx5,size0,size1,size2,size3,size4,size5) \
int tmp=idx;\
const int idx5 = tmp % size5;tmp/=size5;\
const int idx4 = tmp % size4;tmp/=size4;\
const int idx3 = tmp % size3;tmp/=size3;\
const int idx2 = tmp % size2;tmp/=size2;\
const int idx1 = tmp % size1;tmp/=size1;\
const int idx0 = tmp;


#define HANDLE_ERROR( call ){const cudaError_t err=call;if (err != cudaSuccess) {\
printf("%s in %s at line %d\n", cudaGetErrorString(err), __FILE__, __LINE__);exit(EXIT_FAILURE);} } 

#define HANDLE_NULL( a ) {if (a == NULL) {\
printf( "Host memory failed in %s at line %d\n", __FILE__, __LINE__ ); exit( EXIT_FAILURE );}}


#define MAX_NTHD_PER_BLOCK  256
inline int GET_BLOCKS(const int N)
{
	return (N + MAX_NTHD_PER_BLOCK - 1) / MAX_NTHD_PER_BLOCK;
}


#define NBLK_NTHD_ALIGN(nunit,ntpu,nblk,ntpb,nupb,nker) \
int nker=ntpu*nunit;int nblk=1;int ntpb=nker;int nupb=nunit;\
if (nunit * ntpu > MAX_NTHD_PER_BLOCK) {nupb=DIV_FLOOR(MAX_NTHD_PER_BLOCK, ntpu);\
nblk = DIV_CEIL(nunit,nupb);ntpb =nupb * ntpu;}


#define FETCH_PARA_QK(query,key,batch,num_head,height_kv,width_kv,height_q,width_q,chan_qk)\
const int batch = key.size(0);\
const int num_head = key.size(1);\
const int height_kv = key.size(3);\
const int width_kv = key.size(4);\
const int height_q = query.size(3);\
const int width_q = query.size(4);\
const int chan_qk = key.size(2);

#define FETCH_PARA_AV(attnmap,value,batch,num_head,height_kv,width_kv,height_q,width_q,chan_v)\
const int batch = attnmap.size(0);\
const int num_head = attnmap.size(1);\
const int height_kv = value.size(3);\
const int width_kv = value.size(4);\
const int height_q = attnmap.size(2);\
const int width_q = attnmap.size(3);\
const int chan_v = value.size(2);

//#define KER(w_kv,h_kv,valid,w_q,h_q,wk,hk,width_kv,height_kv,ksize_w,ksize_h,stride_w,stride_h)\
//int w_kv = w_q * stride_w + wk - ksize_w / 2;\
//int h_kv = h_q * stride_h + hk - ksize_h / 2;\
//bool valid=(w_kv >= 0 && w_kv < width_kv && h_kv >= 0 && h_kv < height_kv);

#define FLOAT_PTR1(v1,v1P)\
float* v1P = v1.data_ptr<float>();

#define FLOAT_PTR2(v1,v2,v1P,v2P)\
FLOAT_PTR1(v1,v1P)\
float* v2P = v2.data_ptr<float>();

#define FLOAT_PTR3(v1,v2,v3,v1P,v2P,v3P)\
FLOAT_PTR2(v1,v2,v1P,v2P)\
float* v3P = v3.data_ptr<float>();

#define FLOAT_PTR4(v1,v2,v3,v4,v1P,v2P,v3P,v4P)\
FLOAT_PTR3(v1,v2,v3,v1P,v2P,v3P)\
float* v4P = v4.data_ptr<float>();

#define FLOAT_PTR5(v1,v2,v3,v4,v5,v1P,v2P,v3P,v4P,v5P)\
FLOAT_PTR4(v1,v2,v3,v4,v1P,v2P,v3P,v4P)\
float* v5P = v5.data_ptr<float>();

#define FLOAT_PTR6(v1,v2,v3,v4,v5,v6,v1P,v2P,v3P,v4P,v5P,v6P)\
FLOAT_PTR5(v1,v2,v3,v4,v5,v1P,v2P,v3P,v4P,v5P)\
float* v6P = v6.data_ptr<float>();

#define FLOAT_PTR7(v1,v2,v3,v4,v5,v6,v7,v1P,v2P,v3P,v4P,v5P,v6P,v7P)\
FLOAT_PTR6(v1,v2,v3,v4,v5,v6,v1P,v2P,v3P,v4P,v5P,v6P)\
float* v7P = v7.data_ptr<float>();

#define FLOAT_PTR8(v1,v2,v3,v4,v5,v6,v7,v8,v1P,v2P,v3P,v4P,v5P,v6P,v7P,v8P)\
FLOAT_PTR7(v1,v2,v3,v4,v5,v6,v7,v1P,v2P,v3P,v4P,v5P,v6P,v7P)\
float* v8P = v8.data_ptr<float>();

#define FLOAT_PTR9(v1,v2,v3,v4,v5,v6,v7,v8,v9,v1P,v2P,v3P,v4P,v5P,v6P,v7P,v8P,v9P)\
FLOAT_PTR8(v1,v2,v3,v4,v5,v6,v7,v8,v1P,v2P,v3P,v4P,v5P,v6P,v7P,v8P)\
float* v9P = v9.data_ptr<float>();


#define TENSOR1 std::tuple<at::Tensor>
#define TENSOR2 std::tuple<at::Tensor, at::Tensor>
#define TENSOR3 std::tuple<at::Tensor, at::Tensor, at::Tensor>
#define TENSOR4 std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
#define TENSOR5 std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
#define TENSOR6 std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
#define TENSOR7 std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
#define TENSOR8 std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>


#define PAD_REFLECT(w,h,width,height,valid,pval)\
w = w < width ? (w >= 0 ? w : (-w) % width) : (width * 2 - w - 2)%width;\
h = h < height ? (h >= 0 ? h : (-h) % height) : (height * 2 - h - 2)%height;\
const bool valid=true;\
const float pval = 0.0;

#define PAD_ZERO(w,h,width,height,valid,pval)\
const bool valid=w >= 0 && w < width && h >= 0 && h < height;\
const float pval = 0.0;

#define PAD_INF(w,h,width,height,valid,pval)\
const bool valid=w >= 0 && w < width && h >= 0 && h < height;\
const float pval = -100.0;


#define PAD PAD_ZERO
//#define PAD PAD_REFLECT
//#define PAD PAD_INF


#pragma region qk_forward
TENSOR1 qk_forward(
	const at::Tensor& query,
	const at::Tensor& key,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h
);
void qk_forward_cpu(
	const float* queryP,
	const float* keyP,
	const int batch,
	const int num_head,
	const int width_q,
	const int height_q,
	const int width_kv,
	const int height_kv,
	const int chan_qk,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h,
	float* dotmapP
);

void qk_forward_gpu(
	const int device_index,
	const float* queryP,
	const float* keyP,
	const int batch,
	const int num_head,
	const int width_q,
	const int height_q,
	const int width_kv,
	const int height_kv,
	const int chan_qk,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h,
	float* dotmapP
);

#pragma endregion

#pragma region qk_backward
TENSOR2 qk_backward(
	const at::Tensor& query,
	const at::Tensor& key,
	const at::Tensor& dotmap_grad,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h
);
void qk_backward_cpu(
	const float* queryP,
	const float* keyP,
	const float* dotmap_gradP,
	const int batch,
	const int num_head,
	const int width_q,
	const int height_q,
	const int width_kv,
	const int height_kv,
	const int chan_qk,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h,
	float* query_gradP,
	float* key_gradP
);
void qk_backward_gpu(
	const int device_index,
	const float* queryP,
	const float* keyP,
	const float* dotmap_gradP,
	const int batch,
	const int num_head,
	const int width_q,
	const int height_q,
	const int width_kv,
	const int height_kv,
	const int chan_qk,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h,
	float* query_gradP,
	float* key_gradP
);
#pragma endregion

#pragma region qkb_forward
TENSOR1 qkb_forward(
	const at::Tensor& query,
	const at::Tensor& key,
	const at::Tensor& bias,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h
);


void qkb_forward_cpu(
	const float* queryP,
	const float* keyP,
	const float* biasP,
	const int batch,
	const int num_head,
	const int width_q,
	const int height_q,
	const int width_kv,
	const int height_kv,
	const int chan_qk,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h,
	float* dotmapP
);

void qkb_forward_gpu(
	const int device_index,
	const float* queryP,
	const float* keyP,
	const float* biasP,
	const int batch,
	const int num_head,
	const int width_q,
	const int height_q,
	const int width_kv,
	const int height_kv,
	const int chan_qk,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h,
	float* dotmapP
);
#pragma endregion

#pragma region qkb_backward
TENSOR3 qkb_backward(
	const at::Tensor& query,
	const at::Tensor& key,
	const at::Tensor& bias,
	const at::Tensor& dotmap_grad,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h
);
#pragma endregion

#pragma region av_forward

TENSOR1 av_forward(
	const at::Tensor& attnmap,
	const at::Tensor& value,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h
);
void av_forward_cpu(
	const float* attnmapP,
	const float* valueP,
	const int batch,
	const int num_head,
	const int width_q,
	const int height_q,
	const int width_kv,
	const int height_kv,
	const int chan_v,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h,
	float* outputP
);
void av_forward_gpu(
	const int device_index,
	const float* attnmapP,
	const float* valueP,
	const int batch,
	const int num_head,
	const int width_q,
	const int height_q,
	const int width_kv,
	const int height_kv,
	const int chan_v,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h,
	float* outputP
);
#pragma endregion

#pragma region av_backward

TENSOR2 av_backward(
	const at::Tensor& attnmap,
	const at::Tensor& value,
	const at::Tensor& output_grad,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h
);



void av_backward_cpu(
	const float* attnmapP,
	const float* valueP,
	const float* output_gradP,
	const int batch,
	const int num_head,
	const int width_q,
	const int height_q,
	const int width_kv,
	const int height_kv,
	const int chan_v,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h,
	float* attnmap_gradP,
	float* value_gradP
);



void av_backward_gpu(
	const int device_index,
	const float* attnmapP,
	const float* valueP,
	const float* output_gradP,
	const int batch,
	const int num_head,
	const int width_q,
	const int height_q,
	const int width_kv,
	const int height_kv,
	const int chan_v,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h,
	float* attnmap_gradP,
	float* value_gradP
);

#pragma endregion

#pragma region agtv_forward

TENSOR1 agtv_forward(
	const at::Tensor& attnmap,
	const at::Tensor& gamma,
	const at::Tensor& theta,
	const at::Tensor& value,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h
);
void agtv_forward_cpu(
	const float* attnmapP,
	const float* gammaP,
	const float* thetaP,
	const float* valueP,
	const int batch,
	const int num_head,
	const int width_q,
	const int height_q,
	const int width_kv,
	const int height_kv,
	const int chan_v,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h,
	float* outputP
);

void agtv_forward_gpu(
	const int device_index,
	const float* attnmapP,
	const float* gammaP,
	const float* thetaP,
	const float* valueP,
	const int batch,
	const int num_head,
	const int width_q,
	const int height_q,
	const int width_kv,
	const int height_kv,
	const int chan_v,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h,
	float* outputP
);
#pragma endregion

#pragma region agtv_backward

TENSOR4 agtv_backward(
	const at::Tensor& attnmap,
	const at::Tensor& gamma,
	const at::Tensor& theta,
	const at::Tensor& value,
	const at::Tensor& output_grad,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h
);



void agtv_backward_cpu(
	const float* attnmapP,
	const float* gammaP,
	const float* thetaP,
	const float* valueP,
	const float* output_gradP,
	const int batch,
	const int num_head,
	const int width_q,
	const int height_q,
	const int width_kv,
	const int height_kv,
	const int chan_v,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h,
	float* attnmap_gradP,
	float* gamma_gradP,
	float* theta_gradP,
	float* value_gradP
);


void agtv_backward_gpu(
	const int device_index,
	const float* attnmapP,
	const float* gammaP,
	const float* thetaP,
	const float* valueP,
	const float* output_gradP,
	const int batch,
	const int num_head,
	const int width_q,
	const int height_q,
	const int width_kv,
	const int height_kv,
	const int chan_v,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h,
	float* attnmap_gradP,
	float* gamma_gradP,
	float* theta_gradP,
	float* value_gradP
);
#pragma endregion

#pragma region qk_av_forward
TENSOR2 qk_av_forward(
	const at::Tensor& query,
	const at::Tensor& key,
	const at::Tensor& value,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h
);
#pragma endregion

#pragma region qk_av_backward
TENSOR3 qk_av_backward(
	const at::Tensor& query,
	const at::Tensor& key,
	const at::Tensor& attnmap,
	const at::Tensor& value,
	const at::Tensor& output_grad,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h
);
#pragma endregion

#pragma region qk_agtv_forward
TENSOR2 qk_agtv_forward(
	const at::Tensor& query,
	const at::Tensor& key,
	const at::Tensor& gamma,
	const at::Tensor& theta,
	const at::Tensor& value,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h
);
#pragma endregion

#pragma region qk_agtv_backward
TENSOR5 qk_agtv_backward(
	const at::Tensor& query,
	const at::Tensor& key,
	const at::Tensor& attnmap,
	const at::Tensor& gamma,
	const at::Tensor& theta,
	const at::Tensor& value,
	const at::Tensor& output_grad,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h
);
#pragma endregion

#pragma region qkb_av_forward

TENSOR2 qkb_av_forward(
	const at::Tensor& query,
	const at::Tensor& key,
	const at::Tensor& bias,
	const at::Tensor& value,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h
);
#pragma endregion

#pragma region qkb_av_backward

TENSOR4 qkb_av_backward(
	const at::Tensor& query,
	const at::Tensor& key,
	const at::Tensor& bias,
	const at::Tensor& attnmap,
	const at::Tensor& value,
	const at::Tensor& output_grad,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h
);

#pragma endregion

#pragma region qkb_agtv_forward

TENSOR2 qkb_agtv_forward(
	const at::Tensor& query,
	const at::Tensor& key,
	const at::Tensor& bias,
	const at::Tensor& gamma,
	const at::Tensor& theta,
	const at::Tensor& value,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h
);


#pragma endregion

#pragma region qkb_agtv_backward

TENSOR6 qkb_agtv_backward(
	const at::Tensor& query,
	const at::Tensor& key,
	const at::Tensor& bias,
	const at::Tensor& attnmap,
	const at::Tensor& gamma,
	const at::Tensor& theta,
	const at::Tensor& value,
	const at::Tensor& output_grad,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h
);

#pragma endregion

#pragma region append
void av_forward_naive_gpu(
	const int device_index,
	const float* attnmapP,
	const float* valueP,
	const int batch,
	const int num_head,
	const int width_q,
	const int height_q,
	const int width_kv,
	const int height_kv,
	const int chan_v,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h,
	float* outputP
);



void agtv_forward_naive_gpu(
	const int device_index,
	const float* attnmapP,
	const float* gammaP,
	const float* thetaP,
	const float* valueP,
	const int batch,
	const int num_head,
	const int width_q,
	const int height_q,
	const int width_kv,
	const int height_kv,
	const int chan_v,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h,
	float* outputP
);




#pragma endregion




