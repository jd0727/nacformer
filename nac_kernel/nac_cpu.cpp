#pragma once
#include "nac.h"
#include <omp.h>



#pragma region qk_forward


inline void qk_forward_part(
	const int iker,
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
	SPLIT5(iker, b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset);
	SPLIT2(iof, hk, wk, ksize_h, ksize_w);

	int w_kv = w_q * stride_w + wk - ksize_w / 2;
	int h_kv = h_q * stride_h + hk - ksize_h / 2;
	PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
	float dot;
	if (valid) {
		for (int c_qk = 0; c_qk < chan_qk; c_qk++) {
			float q = queryP[MERGE5(b, ihd, c_qk, h_q, w_q, batch, num_head, chan_qk, height_q, width_q)];
			float k = keyP[MERGE5(b, ihd, c_qk, h_kv, w_kv, batch, num_head, chan_qk, height_kv, width_kv)];
			dot += q * k;
		}
		dot *= normer;
	}
	else
	{
		dot = pval;
	}
	dotmapP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)] = dot;
}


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
)
{
	const int num_offset = ksize_w * ksize_h;
	const float normer = pow(chan_qk, -0.5);
#pragma omp parallel for
	for (int i_ker = 0; i_ker < batch * num_head * height_q * width_q * num_offset; i_ker++) {
		qk_forward_part(
			i_ker, queryP, keyP, normer,
			batch, num_head, width_q, height_q, width_kv, height_kv, chan_qk, ksize_w, ksize_h, stride_w, stride_h,
			dotmapP);
	}
}


#pragma endregion

#pragma region qkb_forward
inline void qkb_forward_part(
	const int iker,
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
	SPLIT5(iker, b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset);
	SPLIT2(iof, hk, wk, ksize_h, ksize_w);

	int w_kv = w_q * stride_w + wk - ksize_w / 2;
	int h_kv = h_q * stride_h + hk - ksize_h / 2;
	PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
	float dot;
	if (valid) {
		for (int c_qk = 0; c_qk < chan_qk; c_qk++) {
			float q = queryP[MERGE5(b, ihd, c_qk, h_q, w_q, batch, num_head, chan_qk, height_q, width_q)];
			float k = keyP[MERGE5(b, ihd, c_qk, h_kv, w_kv, batch, num_head, chan_qk, height_kv, width_kv)];
			dot += q * k;
		}
		dot *= normer;
	}
	else
	{
		dot = pval;
	}
	dot = dot + biasP[MERGE2(ihd, iof, num_head, num_offset)];
	dotmapP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)] = dot;
}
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
)
{
	const int num_offset = ksize_w * ksize_h;
	const float normer = pow(chan_qk, -0.5);
#pragma omp parallel for
	for (int i_ker = 0; i_ker < batch * num_head * height_q * width_q * num_offset; i_ker++) {
		qkb_forward_part(
			i_ker, queryP, keyP, biasP, normer,
			batch, num_head, width_q, height_q, width_kv, height_kv, chan_qk, ksize_w, ksize_h, stride_w, stride_h,
			dotmapP);
	}
}

#pragma endregion

#pragma region qk_backward

inline void qk_backward_part(
	const int iker,
	const float* queryP,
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
	float* query_gradP,
	float* key_gradP
) {

	const int num_offset = ksize_w * ksize_h;
	SPLIT5(iker, b, ihd, c_qk, h_q, w_q, batch, num_head, chan_qk, height_q, width_q);
	float q = queryP[MERGE5(b, ihd, c_qk, h_q, w_q, batch, num_head, chan_qk, height_q, width_q)];
	float q_g = 0;
	for (int hk = 0; hk < ksize_h; hk++) {
		for (int wk = 0; wk < ksize_w; wk++) {
			int iof = hk * ksize_w + wk;
			float d_g = dotmap_gradP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)] * normer;
			int w_kv = w_q * stride_w + wk - ksize_w / 2;
			int h_kv = h_q * stride_h + hk - ksize_h / 2;
			PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
			if (valid) {
				float k = keyP[MERGE5(b, ihd, c_qk, h_kv, w_kv, batch, num_head, chan_qk, height_kv, width_kv)];
				key_gradP[MERGE5(b, ihd, c_qk, h_kv, w_kv, batch, num_head, chan_qk, height_kv, width_kv)] += d_g * q;
				q_g += d_g * k;
			}
		}
	}
	query_gradP[MERGE5(b, ihd, c_qk, h_q, w_q, batch, num_head, chan_qk, height_q, width_q)] = q_g;
}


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
) {
	const int num_offset = ksize_w * ksize_h;
	const float normer = pow(chan_qk, -0.5);
#pragma omp parallel for
	for (int i_ker = 0; i_ker < batch * num_head * chan_qk * height_q * width_q; i_ker++) {
		qk_backward_part(i_ker, queryP, keyP, dotmap_gradP, normer,
			batch, num_head, width_q, height_q, width_kv, height_kv, chan_qk, ksize_w, ksize_h, stride_w, stride_h,
			query_gradP, key_gradP);

	}
}

#pragma endregion

#pragma region av_forward

void av_forward_part(
	const int iker,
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
) {
	const int num_offset = ksize_w * ksize_h;
	SPLIT5(iker, b, ihd, c_v, h_q, w_q, batch, num_head, chan_v, height_q, width_q);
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
) {
	const int num_offset = ksize_w * ksize_h;
#pragma omp parallel for
	for (int i_ker = 0; i_ker < batch * num_head * chan_v * height_q * width_q; i_ker++) {
		av_forward_part(
			i_ker, attnmapP, valueP,
			batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
			outputP);

	}
}
#pragma endregion

#pragma region av_backward

inline void av_backward_part(
	const int iker,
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
) {
	const int num_offset = ksize_w * ksize_h;
	SPLIT5(iker, b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset);
	SPLIT2(iof, hk, wk, ksize_h, ksize_w);
	float a = attnmapP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)];
	float a_g = 0;
	for (int c_v = 0; c_v < chan_v; c_v++) {
		float o_g = output_gradP[MERGE5(b, ihd, c_v, h_q, w_q, batch, num_head, chan_v, height_q, width_q)];
		int w_kv = w_q * stride_w + wk - ksize_w / 2;
		int h_kv = h_q * stride_h + hk - ksize_h / 2;
		PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
		if (valid) {
			float v = valueP[MERGE5(b, ihd, c_v, h_kv, w_kv, batch, num_head, chan_v, height_kv, width_kv)];
			value_gradP[MERGE5(b, ihd, c_v, h_kv, w_kv, batch, num_head, chan_v, height_kv, width_kv)] += a * o_g;
			a_g += v * o_g;
		}
	}
	attnmap_gradP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)] = a_g;

}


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
) {
	const int num_offset = ksize_w * ksize_h;
#pragma omp parallel for
	for (int i_ker = 0; i_ker < batch * num_head * height_q * width_q * num_offset; i_ker++) {
		av_backward_part(
			i_ker, attnmapP, valueP, output_gradP,
			batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
			attnmap_gradP, value_gradP);
	}
}

#pragma endregion

#pragma region agtv_forward

inline void agtv_forward_part(
	const int iker,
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
) {
	const int num_offset = ksize_w * ksize_h;
	SPLIT5(iker, b, ihd, c_v, h_q, w_q, batch, num_head, chan_v, height_q, width_q);
	float o = 0;
	for (int hk = 0; hk < ksize_h; hk++) {
		for (int wk = 0; wk < ksize_w; wk++) {
			int iof = hk * ksize_w + wk;
			int w_kv = w_q * stride_w + wk - ksize_w / 2;
			int h_kv = h_q * stride_h + hk - ksize_h / 2;
			PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
			if (valid) {
				float a = attnmapP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)];
				float g = gammaP[MERGE4(b, ihd, c_v, iof, batch, num_head, chan_v, num_offset)];
				float t = thetaP[MERGE4(b, ihd, c_v, iof, batch, num_head, chan_v, num_offset)];
				float v = valueP[MERGE5(b, ihd, c_v, h_kv, w_kv, batch, num_head, chan_v, height_kv, width_kv)];
				o += v * (a * g + t);
			}
		}
	}
	outputP[MERGE5(b, ihd, c_v, h_q, w_q, batch, num_head, chan_v, height_q, width_q)] = o;
}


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
)
{

	const int num_offset = ksize_w * ksize_h;
#pragma omp parallel for
	for (int i_ker = 0; i_ker < batch * num_head * chan_v * height_q * width_q; i_ker++) {
		agtv_forward_part(
			i_ker, attnmapP, gammaP, thetaP, valueP,
			batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
			outputP);

	}
}
#pragma endregion

#pragma region agtv_backward


inline void agtv_backward_part(
	const int iker,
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
) {
	const int num_offset = ksize_w * ksize_h;
	SPLIT5(iker, b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset);
	SPLIT2(iof, hk, wk, ksize_h, ksize_w);

	int w_kv = w_q * stride_w + wk - ksize_w / 2;
	int h_kv = h_q * stride_h + hk - ksize_h / 2;

	float a = attnmapP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)];
	float a_g = 0;
	PAD(w_kv, h_kv, width_kv, height_kv, valid, pval);
	if (valid) {
		for (int c_v = 0; c_v < chan_v; c_v++) {
			float o_g = output_gradP[MERGE5(b, ihd, c_v, h_q, w_q, batch, num_head, chan_v, height_q, width_q)];
			float g = gammaP[MERGE4(b, ihd, c_v, iof, batch, num_head, chan_v, num_offset)];
			float t = thetaP[MERGE4(b, ihd, c_v, iof, batch, num_head, chan_v, num_offset)];
			float v = valueP[MERGE5(b, ihd, c_v, h_kv, w_kv, batch, num_head, chan_v, height_kv, width_kv)];
			//
			value_gradP[MERGE5(b, ihd, c_v, h_kv, w_kv, batch, num_head, chan_v, height_kv, width_kv)] += (a * g + t) * o_g;
			theta_gradP[MERGE4(b, ihd, c_v, iof, batch, num_head, chan_v, num_offset)] += v * o_g;
			gamma_gradP[MERGE4(b, ihd, c_v, iof, batch, num_head, chan_v, num_offset)] += v * a * o_g;
			a_g += v * g * o_g;

		}
	}
	attnmap_gradP[MERGE5(b, ihd, h_q, w_q, iof, batch, num_head, height_q, width_q, num_offset)] = a_g;
}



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
) {
	const int num_offset = ksize_w * ksize_h;
#pragma omp parallel for
	for (int i_ker = 0; i_ker < batch * num_head * height_q * width_q * num_offset; i_ker++) {

		agtv_backward_part(
			i_ker, attnmapP, gammaP, thetaP, valueP, output_gradP,
			batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
			attnmap_gradP, gamma_gradP, theta_gradP, value_gradP);
	}
}

#pragma endregion
