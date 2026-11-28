#include "nac.h"
using namespace std;

using namespace std::chrono;






PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
	m.def("qk_forward", &qk_forward, "qk_forward");
	m.def("qk_backward", &qk_backward, "qk_backward");

	m.def("qkb_forward", &qkb_forward, "qkb_forward");
	m.def("qkb_backward", &qkb_backward, "qkb_backward");

	m.def("av_forward", &av_forward, "av_forward");
	m.def("av_backward", &av_backward, "av_backward");

	m.def("agtv_forward", &agtv_forward, "agtv_forward");
	m.def("agtv_backward", &agtv_backward, "agtv_backward");

	m.def("qk_av_forward", &qk_av_forward, "qk_av_forward");
	m.def("qk_av_backward", &qk_av_backward, "qk_av_backward");

	m.def("qk_agtv_forward", &qk_agtv_forward, "qk_agtv_forward");
	m.def("qk_agtv_backward", &qk_agtv_backward, "qk_agtv_backward");

	m.def("qkb_av_forward", &qkb_av_forward, "qkb_av_forward");
	m.def("qkb_av_backward", &qkb_av_backward, "qkb_av_backward");

	m.def("qkb_agtv_forward", &qkb_agtv_forward, "qkb_agtv_forward");
	m.def("qkb_agtv_backward", &qkb_agtv_backward, "qkb_agtv_backward");
}


void _print_tensor(const float* tensorP, const int ndim, const int* size,const int idim, const int offset)
{
	const int rdim = ndim - idim;

	if (rdim == 1) {
		for (int i = 0; i < size[idim]; i++) {
			printf("%8.4f  ", tensorP[offset+i]);
		}
	}
	else if (rdim == 2) {
		for (int i = 0; i < size[idim]; i++) {
			for (int j = 0; j <= idim; j++) {
				printf("  ");
			}
			_print_tensor(tensorP, ndim, size, idim + 1, offset + i * size[ndim - 1]);
			printf("\n");
		}
	}
	else{
		int stride = 1;
		for (int k = 1; k < rdim; k++) {
			stride = stride * size[ndim-k];
		}
		for (int i = 0; i < size[idim]; i++) {
			for (int j = 0; j <= idim; j++) {
				printf("  ");
			}
			printf("%d -> %d [\n", idim, i);
			_print_tensor(tensorP, ndim, size, idim + 1, offset + i * stride);
			for (int j = 0; j <= idim; j++) {
				printf("  ");
			}
			printf("]\n");
		}
	}
	
}

void print_tensor(const at::Tensor tensor, std::string name)
{
	at::Tensor tensor_cpu = tensor.to(at::DeviceType::CPU);
	float* tensorP = tensor_cpu.data_ptr<float>();
	const int ndim = tensor.ndimension();
	int* size = new int[ndim];
	for (int i = 0; i < ndim; i++) {
		size[i] = tensor.size(i);
	}
	printf("%s [\n", name);
	_print_tensor(tensorP, ndim, size,0,0);
	printf("]\n");
}



int main() {
	int batch = 1;
	int num_head = 1;
	int chan_qk = 3;
	int chan_v = 4;
	int height_kv = 5;
	int width_kv = 5;
	int height_q = 5;
	int width_q = 5;
	int stride_w = 1;
	int stride_h = 1;
	int ksize_w = 3;
	int ksize_h = 3;

	const int num_offset = ksize_w * ksize_h;

	at::DeviceType device = at::DeviceType::CUDA;
	at::TensorOptions options_float = at::device(device).dtype(c10::ScalarType::Float);

	at::Tensor query = at::rand({ batch,num_head,chan_qk,height_q ,width_q }, options_float);
	at::Tensor key = at::rand({ batch,num_head,chan_qk,height_kv ,width_kv }, options_float);
	at::Tensor value = at::rand({ batch,num_head,chan_v,height_kv ,width_kv }, options_float);
	at::Tensor bias = at::rand({ num_head,num_offset }, options_float);
	at::Tensor gamma = at::rand({ batch,num_head,chan_v,num_offset }, options_float);
	at::Tensor theta = at::rand({ batch,num_head,chan_v,num_offset }, options_float);
	at::Tensor attnmap = at::rand({ batch,num_head,height_q ,width_q ,num_offset }, options_float);

	//at::Tensor query_grad = at::rand_like(query, options_float);
	//at::Tensor keyy_grad = at::rand_like(key, options_float);
	//at::Tensor valuey_grad = at::rand_like(value, options_float);
	//at::Tensor biasy_grad = at::rand_like(bias, options_float);
	//at::Tensor gammay_grad = at::rand_like(gamma, options_float);
	//at::Tensor thetay_grad = at::rand_like(theta, options_float);

	at::Tensor output_grad = at::ones({ batch,num_head,chan_v,height_q ,width_q }, options_float);

	auto beg_t = system_clock::now();
	
	TENSOR1 outs = agtv_forward(attnmap, gamma, theta, value, ksize_w, ksize_h, stride_w, stride_h);
	//std::tuple<at::Tensor> outs = qkb_av_forward(query, key, bias, value, ksize_w, ksize_h, stride_w, stride_h);
	//TENSOR2 outs = qkb_agtv_forward(query, key, bias, gamma, theta, value, ksize_w, ksize_h, stride_w, stride_h);
	//at::Tensor attnmap = std::get<0>(outs);
	//at::Tensor output = std::get<1>(outs);
	//TENSOR1 outs = av_forward(attnmap,  value, ksize_w, ksize_h, stride_w, stride_h);
	//at::Tensor output = std::get<0>(outs);

	TENSOR4 grads= agtv_backward(attnmap, gamma, theta, value, output_grad, ksize_w, ksize_h, stride_w, stride_h);
	//std::tuple<at::Tensor> grads = qkb_av_backward(query, key, attnmap,  value, output_grad, ksize_w, ksize_h, stride_w, stride_h);
	//TENSOR6 grads = qkb_agtv_backward(query, key, bias, attnmap, gamma, theta, value, output_grad, ksize_w, ksize_h, stride_w, stride_h);
	//TENSOR2 grads= av_backward(attnmap, value, output_grad,ksize_w, ksize_h, stride_w, stride_h);
	//at::Tensor attnmap_grad = std::get<0>(grads);
	//at::Tensor value_grad = std::get<1>(grads);

	auto end_t = system_clock::now();
	duration<double> diff = end_t - beg_t;
	printf("performTest total time: %f\n", diff.count());

	//print_tensor(attnmap_grad, "Ag");
	//print_tensor(value_grad, "Vg");
	/*print_tensor(outs[0], "Attnmap");*/
	//print_tensor(output, "Out");
	//print_tensor(grads[0], "Qg");
	//print_tensor(grads[1], "Kg");
	//print_tensor(grads[2], "Bg");
	//print_tensor(grads[3], "Vg");

	//print_tensor(grads[3], "Wg");
	//print_tensor(grads[4], "Gg");
	//print_tensor(grads[5], "Tg");
	//print_tensor(grads[6], "Vg");
	return 0;
}
