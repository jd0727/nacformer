#pragma once
#include "nac.h"

#pragma region qk_forward

TENSOR1 qk_forward(
	const at::Tensor& query,
	const at::Tensor& key,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h
) {
	FETCH_PARA_QK(query, key, batch, num_head, height_kv, width_kv, height_q, width_q, chan_qk);
	const int num_offset = ksize_w * ksize_h;
	at::Tensor dotmap = at::empty({ batch,num_head,height_q,width_q,num_offset }, query.options());
	FLOAT_PTR3(query, key, dotmap, queryP, keyP, dotmapP);

	if (query.is_cpu()) {
		qk_forward_cpu(queryP, keyP,
			batch, num_head, width_q, height_q, width_kv, height_kv, chan_qk, ksize_w, ksize_h, stride_w, stride_h,
			dotmapP);
	}
	else
	{
		qk_forward_gpu(query.device().index(), queryP, keyP,
			batch, num_head, width_q, height_q, width_kv, height_kv, chan_qk, ksize_w, ksize_h, stride_w, stride_h,
			dotmapP);
	}
	return 	std::make_tuple(dotmap);
}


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
) {
	cudaSetDevice(query.device().index());
	FETCH_PARA_QK(query, key, batch, num_head, height_kv, width_kv, height_q, width_q, chan_qk);
	const int num_offset = ksize_w * ksize_h;
	at::Tensor query_grad = at::empty_like(query, query.options());
	at::Tensor key_grad = at::zeros_like(key, key.options());

	FLOAT_PTR5(query, key, query_grad, key_grad, dotmap_grad, queryP, keyP, query_gradP, key_gradP, dotmap_gradP);

	if (query.is_cpu()) {
		qk_backward_cpu(queryP, keyP, dotmap_gradP,
			batch, num_head, width_q, height_q, width_kv, height_kv, chan_qk, ksize_w, ksize_h, stride_w, stride_h,
			query_gradP, key_gradP);
	}
	else
	{
		qk_backward_gpu(query.device().index(), queryP, keyP, dotmap_gradP,
			batch, num_head, width_q, height_q, width_kv, height_kv, chan_qk, ksize_w, ksize_h, stride_w, stride_h,
			query_gradP, key_gradP);
	}

	return 	std::make_tuple(query_grad, key_grad);
}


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
) {

	FETCH_PARA_QK(query, key, batch, num_head, height_kv, width_kv, height_q, width_q, chan_qk);
	const int num_offset = ksize_w * ksize_h;
	at::Tensor dotmap = at::empty({ batch,num_head,height_q,width_q,num_offset }, query.options());
	FLOAT_PTR4(query, key, bias, dotmap, queryP, keyP, biasP, dotmapP);

	if (query.is_cpu()) {
		qkb_forward_cpu(queryP, keyP, biasP,
			batch, num_head, width_q, height_q, width_kv, height_kv, chan_qk, ksize_w, ksize_h, stride_w, stride_h,
			dotmapP);
	}
	else
	{
		qkb_forward_gpu(query.device().index(), queryP, keyP, biasP,
			batch, num_head, width_q, height_q, width_kv, height_kv, chan_qk, ksize_w, ksize_h, stride_w, stride_h,
			dotmapP);
	}
	return 	std::make_tuple(dotmap);
}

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
)
{
	TENSOR2 qg_kg = qk_backward(query, key, dotmap_grad, ksize_w, ksize_h, stride_w, stride_h);
	at::Tensor query_grad = std::get<0>(qg_kg);
	at::Tensor key_grad = std::get<1>(qg_kg);
	at::Tensor bias_grad = at::sum_to(at::sum(dotmap_grad, { 2,3 }, false), bias.sizes());
	return std::make_tuple(query_grad, key_grad, bias_grad);
}

#pragma endregion

#define THRES 64

#pragma region av_forward

TENSOR1 av_forward(
	const at::Tensor& attnmap,
	const at::Tensor& value,
	const int ksize_w,
	const int ksize_h,
	const int stride_w,
	const int stride_h
) {

	FETCH_PARA_AV(attnmap, value, batch, num_head, height_kv, width_kv, height_q, width_q, chan_v);
	const int num_offset = ksize_w * ksize_h;

	at::Tensor output = at::empty({ batch,num_head,chan_v,height_q,width_q }, attnmap.options());

	FLOAT_PTR3(attnmap, value, output, attnmapP, valueP, outputP);
	if (attnmap.is_cpu()) {
		av_forward_cpu(attnmapP, valueP,
			batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
			outputP);
	}
	else
	{
		if (height_q * width_q <= THRES) {
			av_forward_naive_gpu(attnmap.device().index(), attnmapP, valueP,
				batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
				outputP);
		}
		else {
			av_forward_gpu(attnmap.device().index(), attnmapP, valueP,
				batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
				outputP);
		
		}
	
	}
	return std::make_tuple(output);
}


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
) {
	FETCH_PARA_AV(attnmap, value, batch, num_head, height_kv, width_kv, height_q, width_q, chan_v);

	at::Tensor value_grad = at::zeros_like(value, value.options());
	at::Tensor attnmap_grad = at::empty_like(attnmap, attnmap.options());

	FLOAT_PTR5(attnmap, value, attnmap_grad, value_grad, output_grad, attnmapP, valueP, attnmap_gradP, value_gradP, output_gradP);
	if (attnmap.is_cpu()) {
		av_backward_cpu(attnmapP, valueP, output_gradP,
			batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
			attnmap_gradP, value_gradP);
	}
	else
	{
		av_backward_gpu(attnmap.device().index(), attnmapP, valueP, output_gradP,
			batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
			attnmap_gradP, value_gradP);
	}
	return std::make_tuple(attnmap_grad, value_grad);
}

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
) {

	FETCH_PARA_AV(attnmap, value, batch, num_head, height_kv, width_kv, height_q, width_q, chan_v);
	const int num_offset = ksize_w * ksize_h;

	at::Tensor output = at::empty({ batch,num_head,chan_v,height_q,width_q }, attnmap.options());

	FLOAT_PTR5(attnmap, gamma, theta, value, output, attnmapP, gammaP, thetaP, valueP, outputP);
	if (attnmap.is_cpu()) {
		agtv_forward_cpu(attnmapP, gammaP, thetaP, valueP,
			batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
			outputP);
	}
	else
	{
		if (height_q * width_q <= THRES) {
			agtv_forward_naive_gpu(attnmap.device().index(), attnmapP, gammaP, thetaP, valueP,
				batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
				outputP);
		}
		else
		{
			agtv_forward_gpu(attnmap.device().index(), attnmapP, gammaP, thetaP, valueP,
				batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
				outputP);
		}

	}
	return std::make_tuple(output);
}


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
)
{

	FETCH_PARA_AV(attnmap, value, batch, num_head, height_kv, width_kv, height_q, width_q, chan_v);
	const int num_offset = ksize_w * ksize_h;

	at::Tensor value_grad = at::zeros_like(value, value.options());
	at::Tensor gamma_grad = at::zeros_like(gamma, gamma.options());
	at::Tensor theta_grad = at::zeros_like(theta, theta.options());
	at::Tensor attnmap_grad = at::empty_like(attnmap, attnmap.options());

	FLOAT_PTR9(attnmap, gamma, theta, value, attnmap_grad, gamma_grad, theta_grad, value_grad, output_grad, \
		attnmapP, gammaP, thetaP, valueP, attnmap_gradP, gamma_gradP, theta_gradP, value_gradP, output_gradP);

	if (attnmap.is_cpu()) {
		agtv_backward_cpu(attnmapP, gammaP, thetaP, valueP, output_gradP,
			batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
			attnmap_gradP, gamma_gradP, theta_gradP, value_gradP);
	}
	else
	{
		agtv_backward_gpu(attnmap.device().index(), attnmapP, gammaP, thetaP, valueP, output_gradP,
			batch, num_head, width_q, height_q, width_kv, height_kv, chan_v, ksize_w, ksize_h, stride_w, stride_h,
			attnmap_gradP, gamma_gradP, theta_gradP, value_gradP);
	}
	return std::make_tuple(attnmap_grad, gamma_grad, theta_grad, value_grad);
}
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
)
{
	TENSOR1 d_ = qk_forward(query, key, ksize_w, ksize_h, stride_w, stride_h);
	at::Tensor dotmap = std::get<0>(d_);

	at::Tensor attnmap = at::_softmax(dotmap, 4, false);

	TENSOR1  o_ = av_forward(attnmap, value, ksize_w, ksize_h, stride_w, stride_h);
	at::Tensor output = std::get<0>(o_);

	return std::make_tuple(attnmap, output);
}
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
)
{
	TENSOR2 ag_vg = av_backward(attnmap, value, output_grad, ksize_w, ksize_h, stride_w, stride_h);
	at::Tensor attnmap_grad = std::get<0>(ag_vg);
	at::Tensor value_grad = std::get<1>(ag_vg);

	at::Tensor dotmap_grad = at::_softmax_backward_data(attnmap_grad, attnmap, 4, c10::ScalarType::Float);
	TENSOR2 qg_kg = qk_backward(query, key, dotmap_grad, ksize_w, ksize_h, stride_w, stride_h);
	at::Tensor query_grad = std::get<0>(qg_kg);
	at::Tensor key_grad = std::get<1>(qg_kg);
	return std::make_tuple(query_grad, key_grad, value_grad);
}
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
)
{
	TENSOR1 _d = qk_forward(query, key, ksize_w, ksize_h, stride_w, stride_h);
	at::Tensor dotmap = std::get<0>(_d);

	at::Tensor attnmap = at::_softmax(dotmap, 4, false);

	TENSOR1  o_ = agtv_forward(attnmap, gamma, theta, value, ksize_w, ksize_h, stride_w, stride_h);
	at::Tensor output = std::get<0>(o_);
	return std::make_tuple(attnmap, output);
}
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
)
{
	TENSOR4 ag_gg_tg_vg = agtv_backward(attnmap, gamma, theta, value, output_grad, ksize_w, ksize_h, stride_w, stride_h);
	at::Tensor attnmap_grad = std::get<0>(ag_gg_tg_vg);
	at::Tensor gamma_grad = std::get<1>(ag_gg_tg_vg);
	at::Tensor theta_grad = std::get<2>(ag_gg_tg_vg);
	at::Tensor value_grad = std::get<3>(ag_gg_tg_vg);

	at::Tensor dotmap_grad = at::_softmax_backward_data(attnmap_grad, attnmap, 4, c10::ScalarType::Float);

	TENSOR2 qg_kg = qk_backward(query, key, dotmap_grad, ksize_w, ksize_h, stride_w, stride_h);
	at::Tensor query_grad = std::get<0>(qg_kg);
	at::Tensor key_grad = std::get<1>(qg_kg);

	return std::make_tuple(query_grad, key_grad, gamma_grad, theta_grad, value_grad);
}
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
)
{
	TENSOR1 _d = qkb_forward(query, key, bias, ksize_w, ksize_h, stride_w, stride_h);
	at::Tensor dotmap = std::get<0>(_d);
	at::Tensor attnmap = at::_softmax(dotmap, 4, false);

	TENSOR1  o_ = av_forward(attnmap, value, ksize_w, ksize_h, stride_w, stride_h);
	at::Tensor output = std::get<0>(o_);

	return std::make_tuple(attnmap, output);
}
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
)
{
	TENSOR2 ag_vg = av_backward(attnmap, value, output_grad, ksize_w, ksize_h, stride_w, stride_h);
	at::Tensor attnmap_grad = std::get<0>(ag_vg);
	at::Tensor value_grad = std::get<1>(ag_vg);

	at::Tensor dotmap_grad = at::_softmax_backward_data(attnmap_grad, attnmap, 4, c10::ScalarType::Float);
	at::Tensor bias_grad = at::sum_to(at::sum(dotmap_grad, { 2,3 }, false), bias.sizes());
	TENSOR2 qg_kg = qk_backward(query, key, dotmap_grad, ksize_w, ksize_h, stride_w, stride_h);
	at::Tensor query_grad = std::get<0>(qg_kg);
	at::Tensor key_grad = std::get<1>(qg_kg);
	return std::make_tuple(query_grad, key_grad, bias_grad, value_grad);
}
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
)
{
	TENSOR1 _d = qkb_forward(query, key, bias, ksize_w, ksize_h, stride_w, stride_h);
	at::Tensor dotmap = std::get<0>(_d);

	at::Tensor attnmap = at::_softmax(dotmap, 4, false);

	TENSOR1  o_ = agtv_forward(attnmap, gamma, theta, value, ksize_w, ksize_h, stride_w, stride_h);
	at::Tensor output = std::get<0>(o_);
	return std::make_tuple(attnmap, output);
}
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
)
{
	TENSOR4 ag_gg_tg_vg = agtv_backward(attnmap, gamma, theta, value, output_grad, ksize_w, ksize_h, stride_w, stride_h);
	at::Tensor attnmap_grad = std::get<0>(ag_gg_tg_vg);
	at::Tensor gamma_grad = std::get<1>(ag_gg_tg_vg);
	at::Tensor theta_grad = std::get<2>(ag_gg_tg_vg);
	at::Tensor value_grad = std::get<3>(ag_gg_tg_vg);

	at::Tensor dotmap_grad = at::_softmax_backward_data(attnmap_grad, attnmap, 4, c10::ScalarType::Float);
	at::Tensor bias_grad = at::sum_to(at::sum(dotmap_grad, { 2,3 }, false), bias.sizes());

	TENSOR2 qg_kg = qk_backward(query, key, dotmap_grad, ksize_w, ksize_h, stride_w, stride_h);
	at::Tensor query_grad = std::get<0>(qg_kg);
	at::Tensor key_grad = std::get<1>(qg_kg);

	return std::make_tuple(query_grad, key_grad, bias_grad, gamma_grad, theta_grad, value_grad);
}
#pragma endregion


