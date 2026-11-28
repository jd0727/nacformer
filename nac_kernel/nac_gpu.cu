#pragma once
#include "nac.h"

#define MAXCH 8

#pragma region qk_forward
__global__ void qk_forward_ker(
	const float* queryP,
	const float* keyP,
	const float normer,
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
) {
	const int num_offset = ksize_w * ksize_h;
	const int  iker = blockIdx.x * blockDim.x + threadIdx.x;
	SPLIT5(iker, b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset);

	if (b < batch) {
		SPLIT2(iof, hk, wk, ksize_h, ksize_w);
		int w_kv = w_q * stride_w + wk - ksize_w / 2;
		int h_kv = h_q * stride_h + hk - ksize_h / 2;
		float dot;
		PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
		if (valid) {
			dot = 0.0;
			for (int c_qk = 0; c_qk < chan_qk; c_qk++) {
				float q = queryP[MERGE5(b, ihd, c_qk, h_q, w_q, batch, num_head, chan_qk, height_q, width_q)];
				float k = keyP[MERGE5(b, ihd, c_qk, h_kv, w_kv, batch, num_head, chan_qk, height_kv, width_kv)];
				dot += q * k;
			}
			dot *= normer;
		}
		else {
			dot = pval;
		}
		dotmapP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)] = dot;
	}
}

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
)
{
	HANDLE_ERROR(cudaSetDevice(device_index));
	cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_index);
	const int num_offset = ksize_w * ksize_h;
	const float normer = pow(chan_qk, -0.5);
	int nblk_pb_dot = DIV_CEIL(batch * num_head * height_q * width_q * num_offset, MAX_NTHD_PER_BLOCK);
	qk_forward_ker << <nblk_pb_dot, MAX_NTHD_PER_BLOCK, 0, stream >> > (
		queryP, keyP, normer,
		batch, num_head, width_q, height_q, width_kv, height_kv, chan_qk, ksize_w, ksize_h, stride_w, stride_h,
		dotmapP);

	HANDLE_ERROR(cudaStreamSynchronize(stream));
	HANDLE_ERROR(cudaGetLastError());
}


#pragma endregion

#pragma region qkb_forward


__global__ void qkb_forward_ker(
	const float* queryP,
	const float* keyP,
	const float* biasP,
	const float normer,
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
) {
	const int num_offset = ksize_w * ksize_h;
	const int  iker = blockIdx.x * blockDim.x + threadIdx.x;
	SPLIT5(iker, b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset);

	if (b < batch) {
		SPLIT2(iof, hk, wk, ksize_h, ksize_w);
		int w_kv = w_q * stride_w + wk - ksize_w / 2;
		int h_kv = h_q * stride_h + hk - ksize_h / 2;
		float dot;
		PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
		if (valid) {
			dot = 0;
			for (int c_qk = 0; c_qk < chan_qk; c_qk++) {
				float q = queryP[MERGE5(b, ihd, c_qk, h_q, w_q, batch, num_head, chan_qk, height_q, width_q)];
				float k = keyP[MERGE5(b, ihd, c_qk, h_kv, w_kv, batch, num_head, chan_qk, height_kv, width_kv)];
				dot += q * k;
			}
			dot *= normer;
		}
		else {
			dot = pval;
		}
		dot = dot + biasP[MERGE2(ihd, iof, num_head, num_offset)];
		dotmapP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)] = dot;
	}
}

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
)
{
	HANDLE_ERROR(cudaSetDevice(device_index));
	cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_index);
	const int num_offset = ksize_w * ksize_h;
	const float normer = pow(chan_qk, -0.5);
	int nblk_pb_dot = DIV_CEIL(batch * num_head * height_q * width_q * num_offset, MAX_NTHD_PER_BLOCK);
	qkb_forward_ker << <nblk_pb_dot, MAX_NTHD_PER_BLOCK, 0, stream >> > (
		queryP, keyP, biasP, normer,
		batch, num_head, width_q, height_q, width_kv, height_kv, chan_qk, ksize_w, ksize_h, stride_w, stride_h,
		dotmapP);

	HANDLE_ERROR(cudaStreamSynchronize(stream));
	HANDLE_ERROR(cudaGetLastError());
}

#pragma endregion

#pragma region qk_backward

__global__ void qk_backward_qgrad_ker(
	const float* keyP,
	const float* dotmap_gradP,
	const float normer,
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
	float* query_gradP
) {
	const int n_qk = DIV_CEIL(chan_qk, MAXCH);
	const int  iker = blockIdx.x * blockDim.x + threadIdx.x;
	SPLIT5(iker, b, ihd, ip_qk, h_q, w_q, batch, num_head, n_qk, height_q, width_q);
	const int num_offset = ksize_w * ksize_h;
	const int  c_qk_0 = ip_qk * MAXCH;
	float query_grad_bufP[MAXCH] = { 0 };

	if (b < batch) {
		for (int hk = 0; hk < ksize_h; hk++) {
			for (int wk = 0; wk < ksize_w; wk++) {
				int iof = MERGE2(hk, wk, ksize_h, ksize_w);
				int w_kv = w_q * stride_w + wk - ksize_w / 2;
				int h_kv = h_q * stride_h + hk - ksize_h / 2;
				PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
				if (valid) {
					float d_g = dotmap_gradP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)];
					for (int c_qk_r = 0, c_qk = c_qk_0; c_qk_r < MAXCH && c_qk < chan_qk; c_qk_r++, c_qk++) {
						float k = keyP[MERGE5(b, ihd, c_qk, h_kv, w_kv, batch, num_head, chan_qk, height_kv, width_kv)];
						query_grad_bufP[c_qk_r] += d_g * k;
					}
				}
			}
		}
		for (int c_qk_r = 0, c_qk = c_qk_0; c_qk_r < MAXCH && c_qk < chan_qk; c_qk_r++, c_qk++) {
			query_gradP[MERGE5(b, ihd, c_qk, h_q, w_q, batch, num_head, chan_qk, height_q, width_q)] = query_grad_bufP[c_qk_r] * normer;
		}
	}
}



__global__ void qk_backward_kgrad_ker(
	const float* queryP,
	const float* dotmap_gradP,
	const float normer,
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
	float* key_gradP
) {
	const int n_qk = DIV_CEIL(chan_qk, MAXCH);
	const int  iker = blockIdx.x * blockDim.x + threadIdx.x;
	SPLIT5(iker, b, ihd, ip_qk, h_q, w_q, batch, num_head, n_qk, height_q, width_q);
	const int num_offset = ksize_w * ksize_h;
	const int  c_qk_0 = ip_qk * MAXCH;
	float query_bufP[MAXCH] = { 0 };

	if (b < batch) {
		for (int c_qk_r = 0, c_qk = c_qk_0; c_qk_r < MAXCH && c_qk < chan_qk; c_qk_r++, c_qk++) {
			query_bufP[c_qk_r] = queryP[MERGE5(b, ihd, c_qk, h_q, w_q, batch, num_head, chan_qk, height_q, width_q)];
		}
		for (int hk = 0; hk < ksize_h; hk++) {
			for (int wk = 0; wk < ksize_w; wk++) {
				int iof = MERGE2(hk, wk, ksize_h, ksize_w);
				int w_kv = w_q * stride_w + wk - ksize_w / 2;
				int h_kv = h_q * stride_h + hk - ksize_h / 2;
				PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
				if (valid) {
					float d_g = dotmap_gradP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)];
					for (int c_qk_r = 0, c_qk = c_qk_0; c_qk_r < MAXCH && c_qk < chan_qk; c_qk_r++, c_qk++) {
						float q = query_bufP[c_qk_r];
						int ik_g = MERGE5(b, ihd, c_qk, h_kv, w_kv, batch, num_head, chan_qk, height_kv, width_kv);
						atomicAdd(key_gradP + ik_g, d_g * q * normer);
					}
				}
			}
		}
	}
}



__global__ void qk_backward_naive_qgrad_ker(
	const float* keyP,
	const float* dotmap_gradP,
	const float normer,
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
	float* query_gradP
) {
	const int  iker = blockIdx.x * blockDim.x + threadIdx.x;
	SPLIT5(iker, b, ihd, c_qk, h_q, w_q, batch, num_head, chan_qk, height_q, width_q);
	const int num_offset = ksize_w * ksize_h;

	if (b < batch) {
		float q_g = 0;
		for (int hk = 0; hk < ksize_h; hk++) {
			for (int wk = 0; wk < ksize_w; wk++) {
				int iof = MERGE2(hk, wk, ksize_h, ksize_w);
				int w_kv = w_q * stride_w + wk - ksize_w / 2;
				int h_kv = h_q * stride_h + hk - ksize_h / 2;
				PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
				if (valid) {
					float d_g = dotmap_gradP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)];
					float k = keyP[MERGE5(b, ihd, c_qk, h_kv, w_kv, batch, num_head, chan_qk, height_kv, width_kv)];
					q_g += d_g * k;
				}
			}
		}
		query_gradP[MERGE5(b, ihd, c_qk, h_q, w_q, batch, num_head, chan_qk, height_q, width_q)] = q_g * normer;
	}
}



__global__ void qk_backward_naive_kgrad_ker(
	const float* queryP,
	const float* dotmap_gradP,
	const float normer,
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
	float* key_gradP
) {
	const int  iker = blockIdx.x * blockDim.x + threadIdx.x;
	SPLIT5(iker, b, ihd, c_qk, h_q, w_q, batch, num_head, chan_qk, height_q, width_q);
	const int num_offset = ksize_w * ksize_h;

	if (b < batch) {
		float q = queryP[MERGE5(b, ihd, c_qk, h_q, w_q, batch, num_head, chan_qk, height_q, width_q)];
		for (int hk = 0; hk < ksize_h; hk++) {
			for (int wk = 0; wk < ksize_w; wk++) {
				int iof = MERGE2(hk, wk, ksize_h, ksize_w);
				int w_kv = w_q * stride_w + wk - ksize_w / 2;
				int h_kv = h_q * stride_h + hk - ksize_h / 2;
				PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
				if (valid) {
					float d_g = dotmap_gradP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)];
					int ik_g = MERGE5(b, ihd, c_qk, h_kv, w_kv, batch, num_head, chan_qk, height_kv, width_kv);
					atomicAdd(key_gradP + ik_g, d_g * q * normer);
				}
			}
		}
	}
}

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
)
{
	HANDLE_ERROR(cudaSetDevice(device_index));
	cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_index);
	const float normer = pow(chan_qk, -0.5);
	const int n_qk = DIV_CEIL(chan_qk, MAXCH);
	//query 梯度
	int nblk_pb_qg = DIV_CEIL(batch * num_head * n_qk * height_q * width_q, MAX_NTHD_PER_BLOCK);
	qk_backward_qgrad_ker << <nblk_pb_qg, MAX_NTHD_PER_BLOCK, 0, stream >> > (
		keyP, dotmap_gradP, normer,
		batch, num_head, width_q, height_q, width_kv, height_kv, chan_qk, ksize_w, ksize_h, stride_w, stride_h,
		query_gradP);

	// key梯度
	int nblk_pb_kg = DIV_CEIL(batch * num_head * n_qk * height_q * width_q, MAX_NTHD_PER_BLOCK);
	qk_backward_kgrad_ker << <nblk_pb_kg, MAX_NTHD_PER_BLOCK, 0, stream >> > (
		queryP, dotmap_gradP, normer,
		batch, num_head, width_q, height_q, width_kv, height_kv, chan_qk, ksize_w, ksize_h, stride_w, stride_h,
		key_gradP);

	HANDLE_ERROR(cudaStreamSynchronize(stream));
	HANDLE_ERROR(cudaGetLastError());

}
#pragma endregion

#pragma region av_forward

__global__ void av_forward_ker(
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
)
{
	const int np_v = DIV_CEIL(chan_v, MAXCH);
	const int num_offset = ksize_w * ksize_h;
	const int  iker = blockIdx.x * blockDim.x + threadIdx.x;
	SPLIT5(iker, b, ihd, ip_v, h_q, w_q, batch, num_head, np_v, height_q, width_q);
	const int  c_v_0 = ip_v * MAXCH;

	float output_bufP[MAXCH] = { 0 };
	if (b < batch) {
		for (int hk = 0; hk < ksize_h; hk++) {
			for (int wk = 0; wk < ksize_w; wk++) {
				int iof = hk * ksize_w + wk;
				int w_kv = w_q * stride_w + wk - ksize_w / 2;
				int h_kv = h_q * stride_h + hk - ksize_h / 2;
				PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
				if (valid) {
					float a = attnmapP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)];
					for (int c_v_r = 0, c_v = c_v_0; c_v_r < MAXCH && c_v < chan_v; c_v_r++, c_v++) {
						float v = valueP[MERGE5(b, ihd, c_v, h_kv, w_kv, batch, num_head, chan_v, height_kv, width_kv)];
						output_bufP[c_v_r] += v * a;
					}
				}
			}
		}
		for (int c_v_r = 0, c_v = c_v_0; c_v_r < MAXCH && c_v < chan_v; c_v_r++, c_v++) {
			outputP[MERGE5(b, ihd, c_v, h_q, w_q, batch, num_head, chan_v, height_q, width_q)] = output_bufP[c_v_r];
		}
	}
}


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
)
{
	HANDLE_ERROR(cudaSetDevice(device_index));
	cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_index);

	const int np_v = DIV_CEIL(chan_v, MAXCH);
	int nblk_pb_ga = DIV_CEIL(batch * num_head * np_v * height_q * width_q, MAX_NTHD_PER_BLOCK);

	av_forward_ker << <nblk_pb_ga, MAX_NTHD_PER_BLOCK, 0, stream >> > (
		attnmapP, valueP,
		batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
		outputP);
	HANDLE_ERROR(cudaStreamSynchronize(stream));
	HANDLE_ERROR(cudaGetLastError());
}

__global__ void av_forward_naive_ker(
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
)
{
	const int num_offset = ksize_w * ksize_h;
	const int  iker = blockIdx.x * blockDim.x + threadIdx.x;
	SPLIT5(iker, b, ihd, c_v, h_q, w_q, batch, num_head, chan_v, height_q, width_q);

	if (b < batch) {
		float o = 0;
		for (int hk = 0; hk < ksize_h; hk++) {
			for (int wk = 0; wk < ksize_w; wk++) {
				int iof = hk * ksize_w + wk;
				int w_kv = w_q * stride_w + wk - ksize_w / 2;
				int h_kv = h_q * stride_h + hk - ksize_h / 2;
				PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
				if (valid) {
					float a = attnmapP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)];
					float v = valueP[MERGE5(b, ihd, c_v, h_kv, w_kv, batch, num_head, chan_v, height_kv, width_kv)];
					o += v * a;
				}
			}
		}
		outputP[MERGE5(b, ihd, c_v, h_q, w_q, batch, num_head, chan_v, height_q, width_q)] = o;
	}
}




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
)
{
	HANDLE_ERROR(cudaSetDevice(device_index));
	cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_index);
	int nblk_pb_ga = DIV_CEIL(batch * num_head * chan_v * height_q * width_q, MAX_NTHD_PER_BLOCK);
	av_forward_naive_ker << <nblk_pb_ga, MAX_NTHD_PER_BLOCK, 0, stream >> > (
		attnmapP, valueP,
		batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
		outputP);

	HANDLE_ERROR(cudaStreamSynchronize(stream));
	HANDLE_ERROR(cudaGetLastError());
}

#pragma endregion

#pragma region av_backward




__global__ void av_backward_vgrad_ker(
	const float* attnmapP,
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
	float* value_gradP
) {
	const int np_v = DIV_CEIL(chan_v, MAXCH);
	const int num_offset = ksize_w * ksize_h;
	const int  iker = blockIdx.x * blockDim.x + threadIdx.x;
	SPLIT5(iker, b, ihd, ip_v, h_q, w_q, batch, num_head, np_v, height_q, width_q);
	const int  c_v_0 = ip_v * MAXCH;
	float output_grad_bufP[MAXCH] = { 0 };

	if (b < batch) {
		for (int c_v_r = 0, c_v = c_v_0; c_v_r < MAXCH && c_v < chan_v; c_v_r++, c_v++) {
			output_grad_bufP[c_v_r] = output_gradP[MERGE5(b, ihd, c_v, h_q, w_q, batch, num_head, chan_v, height_q, width_q)];
		}
		for (int iof = 0; iof < num_offset; iof++) {
			SPLIT2(iof, hk, wk, ksize_h, ksize_w);
			int w_kv = w_q * stride_w + wk - ksize_w / 2;
			int h_kv = h_q * stride_h + hk - ksize_h / 2;
			PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
			if (valid) {
				float a = attnmapP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)];
				for (int c_v_r = 0, c_v = c_v_0; c_v_r < MAXCH && c_v < chan_v; c_v_r++, c_v++) {
					float o_g = output_grad_bufP[c_v_r];
					int iv_g = MERGE5(b, ihd, c_v, h_kv, w_kv, batch, num_head, chan_v, height_kv, width_kv);
					atomicAdd(value_gradP + iv_g, o_g * a);
				}

			}
		}
	}
}




__global__ void av_backward_naive_vgrad_ker(
	const float* attnmapP,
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
	float* value_gradP
) {
	const int num_offset = ksize_w * ksize_h;
	const int  iker = blockIdx.x * blockDim.x + threadIdx.x;
	SPLIT5(iker, b, ihd, c_v, h_q, w_q, batch, num_head, chan_v, height_q, width_q);

	if (b < batch) {
		float o_g = output_gradP[MERGE5(b, ihd, c_v, h_q, w_q, batch, num_head, chan_v, height_q, width_q)];
		for (int iof = 0; iof < num_offset; iof++) {

			SPLIT2(iof, hk, wk, ksize_h, ksize_w);
			int w_kv = w_q * stride_w + wk - ksize_w / 2;
			int h_kv = h_q * stride_h + hk - ksize_h / 2;

			PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
			if (valid) {
				float a = attnmapP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)];
				int iv_g = MERGE5(b, ihd, c_v, h_kv, w_kv, batch, num_head, chan_v, height_kv, width_kv);
				atomicAdd(value_gradP + iv_g, o_g * a);
			}
		}
	}
}


__global__ void av_backward_agrad_ker(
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
	float* attnmap_gradP
) {
	const int num_offset = ksize_w * ksize_h;
	const int  iker = blockIdx.x * blockDim.x + threadIdx.x;
	SPLIT5(iker, b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset);
	if (b < batch) {
		SPLIT2(iof, hk, wk, ksize_h, ksize_w);
		int w_kv = w_q * stride_w + wk - ksize_w / 2;
		int h_kv = h_q * stride_h + hk - ksize_h / 2;

		float a_g = 0;
		PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
		if (valid) {
			for (int c_v = 0; c_v < chan_v; c_v++) {
				float o_g = output_gradP[MERGE5(b, ihd, c_v, h_q, w_q, batch, num_head, chan_v, height_q, width_q)];
				float v = valueP[MERGE5(b, ihd, c_v, h_kv, w_kv, batch, num_head, chan_v, height_kv, width_kv)];
				a_g += o_g * v;
			}
		}
		attnmap_gradP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)] = a_g;
	}
}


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
)
{
	const int num_offset = ksize_w * ksize_h;
	HANDLE_ERROR(cudaSetDevice(device_index));
	cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_index);

	//value 梯度
	const int np_v = DIV_CEIL(chan_v, MAXCH);
	int nblk_pb_vg = DIV_CEIL(batch * num_head * np_v * height_q * width_q, MAX_NTHD_PER_BLOCK);
	av_backward_vgrad_ker << <nblk_pb_vg, MAX_NTHD_PER_BLOCK, 0, stream >> > (
		attnmapP, output_gradP,
		batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
		value_gradP);

	//dotmap 梯度
	int nblk_pb_dg = DIV_CEIL(batch * num_head * height_q * width_q * num_offset, MAX_NTHD_PER_BLOCK);
	av_backward_agrad_ker << <nblk_pb_dg, MAX_NTHD_PER_BLOCK, 0, stream >> > (
		valueP, output_gradP,
		batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
		attnmap_gradP);

	HANDLE_ERROR(cudaStreamSynchronize(stream));
	HANDLE_ERROR(cudaGetLastError());

}

#pragma endregion

#pragma region agtv_forward



__global__ void agtv_forward_ker(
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
)
{
	const int np_v = DIV_CEIL(chan_v, MAXCH);
	const int num_offset = ksize_w * ksize_h;
	const int  iker = blockIdx.x * blockDim.x + threadIdx.x;
	SPLIT5(iker, b, ihd, ip_v, h_q, w_q, batch, num_head, np_v, height_q, width_q);
	const int  c_v_0 = ip_v * MAXCH;

	float output_bufP[MAXCH] = { 0 };
	if (b < batch) {
		for (int hk = 0; hk < ksize_h; hk++) {
			for (int wk = 0; wk < ksize_w; wk++) {
				int iof = hk * ksize_w + wk;
				int w_kv = w_q * stride_w + wk - ksize_w / 2;
				int h_kv = h_q * stride_h + hk - ksize_h / 2;
				PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
				if (valid) {
					float a = attnmapP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)];
					for (int c_v_r = 0, c_v = c_v_0; c_v_r < MAXCH && c_v < chan_v; c_v_r++, c_v++) {
						float t = thetaP[MERGE4(b, ihd, c_v, iof, batch, num_head, chan_v, num_offset)];
						float g = gammaP[MERGE4(b, ihd, c_v, iof, batch, num_head, chan_v, num_offset)];
						float v = valueP[MERGE5(b, ihd, c_v, h_kv, w_kv, batch, num_head, chan_v, height_kv, width_kv)];
						output_bufP[c_v_r] += v * (a * g + t);
					}
				}
			}
		}
		for (int c_v_r = 0, c_v = c_v_0; c_v_r < MAXCH && c_v < chan_v; c_v_r++, c_v++) {
			outputP[MERGE5(b, ihd, c_v, h_q, w_q, batch, num_head, chan_v, height_q, width_q)] = output_bufP[c_v_r];
		}
	}
}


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
)
{
	HANDLE_ERROR(cudaSetDevice(device_index));
	cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_index);

	const int np_v = DIV_CEIL(chan_v, MAXCH);
	int nblk_pb_ga = DIV_CEIL(batch * num_head * np_v * height_q * width_q, MAX_NTHD_PER_BLOCK);

	agtv_forward_ker << <nblk_pb_ga, MAX_NTHD_PER_BLOCK, 0, stream >> > (
		attnmapP, gammaP, thetaP, valueP,
		batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
		outputP);
	HANDLE_ERROR(cudaStreamSynchronize(stream));
	HANDLE_ERROR(cudaGetLastError());
}



__global__ void agtv_forward_naive_ker(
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
)
{
	const int num_offset = ksize_w * ksize_h;
	const int  iker = blockIdx.x * blockDim.x + threadIdx.x;
	SPLIT5(iker, b, ihd, c_v, h_q, w_q, batch, num_head, chan_v, height_q, width_q);

	if (b < batch) {
		float o = 0;
		for (int hk = 0; hk < ksize_h; hk++) {
			for (int wk = 0; wk < ksize_w; wk++) {
				int iof = hk * ksize_w + wk;
				int w_kv = w_q * stride_w + wk - ksize_w / 2;
				int h_kv = h_q * stride_h + hk - ksize_h / 2;
				PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
				if (valid) {
					float a = attnmapP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)];
					float t = thetaP[MERGE4(b, ihd, c_v, iof, batch, num_head, chan_v, num_offset)];
					float g = gammaP[MERGE4(b, ihd, c_v, iof, batch, num_head, chan_v, num_offset)];
					float v = valueP[MERGE5(b, ihd, c_v, h_kv, w_kv, batch, num_head, chan_v, height_kv, width_kv)];
					o += v * (a * g + t);
				}
			}
		}
		outputP[MERGE5(b, ihd, c_v, h_q, w_q, batch, num_head, chan_v, height_q, width_q)] = o;
	}
}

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
)
{
	HANDLE_ERROR(cudaSetDevice(device_index));
	cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_index);
	int nblk_pb_ga = DIV_CEIL(batch * num_head * chan_v * height_q * width_q, MAX_NTHD_PER_BLOCK);
	agtv_forward_naive_ker << <nblk_pb_ga, MAX_NTHD_PER_BLOCK, 0, stream >> > (
		attnmapP, gammaP, thetaP, valueP,
		batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
		outputP);
	HANDLE_ERROR(cudaStreamSynchronize(stream));
	HANDLE_ERROR(cudaGetLastError());
}

#pragma endregion

#pragma region agtv_backward



__global__ void agtv_backward_vgrad_ker(
	const float* attnmapP,
	const float* gammaP,
	const float* thetaP,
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
	float* value_gradP
) {
	const int np_v = DIV_CEIL(chan_v, MAXCH);
	const int num_offset = ksize_w * ksize_h;
	const int  iker = blockIdx.x * blockDim.x + threadIdx.x;
	SPLIT5(iker, b, ihd, ip_v, h_q, w_q, batch, num_head, np_v, height_q, width_q);
	const int  c_v_0 = ip_v * MAXCH;
	float output_grad_bufP[MAXCH] = { 0 };

	if (b < batch) {
		for (int c_v_r = 0, c_v = c_v_0; c_v_r < MAXCH && c_v < chan_v; c_v_r++, c_v++) {
			output_grad_bufP[c_v_r] = output_gradP[MERGE5(b, ihd, c_v, h_q, w_q, batch, num_head, chan_v, height_q, width_q)];
		}
		for (int hk = 0; hk < ksize_h; hk++) {
			for (int wk = 0; wk < ksize_w; wk++) {
				int iof = MERGE2(hk, wk, ksize_h, ksize_w);
				int w_kv = w_q * stride_w + wk - ksize_w / 2;
				int h_kv = h_q * stride_h + hk - ksize_h / 2;

				PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
				if (valid) {
					float a = attnmapP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)];
					for (int c_v_r = 0, c_v = c_v_0; c_v_r < MAXCH && c_v < chan_v; c_v_r++, c_v++) {
						float o_g = output_grad_bufP[c_v_r];
						float t = thetaP[MERGE4(b, ihd, c_v, iof, batch, num_head, chan_v, num_offset)];
						float g = gammaP[MERGE4(b, ihd, c_v, iof, batch, num_head, chan_v, num_offset)];
						int iv_g = MERGE5(b, ihd, c_v, h_kv, w_kv, batch, num_head, chan_v, height_kv, width_kv);
						atomicAdd(value_gradP + iv_g, o_g * (a * g + t));
					}
				}
			}
		}
	}
}




__global__ void agtv_backward_naive_vgrad_ker(
	const float* attnmapP,
	const float* gammaP,
	const float* thetaP,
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
	float* value_gradP
) {
	const int num_offset = ksize_w * ksize_h;
	const int  iker = blockIdx.x * blockDim.x + threadIdx.x;
	SPLIT5(iker, b, ihd, c_v, h_q, w_q, batch, num_head, chan_v, height_q, width_q);


	if (b < batch) {
		float o_g = output_gradP[MERGE5(b, ihd, c_v, h_q, w_q, batch, num_head, chan_v, height_q, width_q)];
		for (int hk = 0; hk < ksize_h; hk++) {
			for (int wk = 0; wk < ksize_w; wk++) {
				int iof = MERGE2(hk, wk, ksize_h, ksize_w);
				int w_kv = w_q * stride_w + wk - ksize_w / 2;
				int h_kv = h_q * stride_h + hk - ksize_h / 2;

				PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
				if (valid) {
					float a = attnmapP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)];
					float t = thetaP[MERGE4(b, ihd, c_v, iof, batch, num_head, chan_v, num_offset)];
					float g = gammaP[MERGE4(b, ihd, c_v, iof, batch, num_head, chan_v, num_offset)];
					int iv_g = MERGE5(b, ihd, c_v, h_kv, w_kv, batch, num_head, chan_v, height_kv, width_kv);
					atomicAdd(value_gradP + iv_g, o_g * (a * g + t));
				}
			}
		}
	}
}


__global__ void agtv_backward_gtgrad_ker(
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
	float* gamma_gradP,
	float* theta_gradP
) {
	const int num_offset = ksize_w * ksize_h;
	const int  iker = blockIdx.x * blockDim.x + threadIdx.x;
	SPLIT4(iker, b, ihd, c_v, iof, batch, num_head, chan_v, num_offset);
	if (b < batch) {
		SPLIT2(iof, hk, wk, ksize_h, ksize_w);
		float t_g = 0;
		float g_g = 0;
		for (int h_q = 0; h_q < height_q; h_q++) {
			for (int w_q = 0; w_q < width_q; w_q++) {
				int w_kv = w_q * stride_w + wk - ksize_w / 2;
				int h_kv = h_q * stride_h + hk - ksize_h / 2;
				PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
				if (valid) {
					float o_g = output_gradP[MERGE5(b, ihd, c_v, h_q, w_q, batch, num_head, chan_v, height_q, width_q)];
					float a = attnmapP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)];
					float v = valueP[MERGE5(b, ihd, c_v, h_kv, w_kv, batch, num_head, chan_v, height_kv, width_kv)];
					t_g += o_g * v;
					g_g += o_g * v * a;
				}
			}
		}
		theta_gradP[MERGE4(b, ihd, c_v, iof, batch, num_head, chan_v, num_offset)] = t_g;
		gamma_gradP[MERGE4(b, ihd, c_v, iof, batch, num_head, chan_v, num_offset)] = g_g;
	}
}


__global__ void agtv_backward_agrad_ker(
	const float* gammaP,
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
	float* attnmap_gradP
) {
	const int num_offset = ksize_w * ksize_h;
	const int  iker = blockIdx.x * blockDim.x + threadIdx.x;
	SPLIT5(iker, b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset);

	if (b < batch) {
		SPLIT2(iof, hk, wk, ksize_h, ksize_w);
		int w_kv = w_q * stride_w + wk - ksize_w / 2;
		int h_kv = h_q * stride_h + hk - ksize_h / 2;
		float a_g = 0;
		PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
		if (valid) {
			for (int c_v = 0; c_v < chan_v; c_v++) {
				float g = gammaP[MERGE4(b, ihd, c_v, iof, batch, num_head, chan_v, num_offset)];
				float o_g = output_gradP[MERGE5(b, ihd, c_v, h_q, w_q, batch, num_head, chan_v, height_q, width_q)];
				float v = valueP[MERGE5(b, ihd, c_v, h_kv, w_kv, batch, num_head, chan_v, height_kv, width_kv)];
				a_g += o_g * v * g;
			}
		}
		attnmap_gradP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)] = a_g;
	}
}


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
)
{
	const int np_v = DIV_CEIL(chan_v, MAXCH);
	const int num_offset = ksize_w * ksize_h;
	HANDLE_ERROR(cudaSetDevice(device_index));
	cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_index);

	//value 梯度
	int nblk_pb_vg = DIV_CEIL(batch * num_head * np_v * height_q * width_q, MAX_NTHD_PER_BLOCK);
	agtv_backward_vgrad_ker << <nblk_pb_vg, MAX_NTHD_PER_BLOCK, 0, stream >> > (
		attnmapP, gammaP, thetaP, output_gradP,
		batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
		value_gradP);

	//dotmap 梯度
	int nblk_pb_dg = DIV_CEIL(batch * num_head * height_q * width_q * num_offset, MAX_NTHD_PER_BLOCK);
	agtv_backward_agrad_ker << < nblk_pb_dg, MAX_NTHD_PER_BLOCK, 0, stream >> > (
		gammaP, valueP, output_gradP,
		batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
		attnmap_gradP);

	//offset梯度
	int nblk_pb_wg = DIV_CEIL(batch * num_head * chan_v * num_offset, MAX_NTHD_PER_BLOCK);
	agtv_backward_gtgrad_ker << <nblk_pb_wg, MAX_NTHD_PER_BLOCK, 0, stream >> > (
		attnmapP, valueP, output_gradP,
		batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
		gamma_gradP, theta_gradP);


	HANDLE_ERROR(cudaStreamSynchronize(stream));
	HANDLE_ERROR(cudaGetLastError());
}

#pragma endregion


