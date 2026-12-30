#include"LayerClass.h"

extern double max_grad;

void clear(BasicLayer** pbl, const int bl_num)
{
	for (int i = 0; i < bl_num; i++)
		pbl[i]->clear();
}
void finish(BasicLayer** pbl, const int bl_num)
{
	for (int i = 0; i < bl_num; i++)
		pbl[i]->finish();
}
void Save(BasicLayer** pbl, const int bl_num)
{
	for (int i = 0; i < bl_num; i++)
		pbl[i]->Save();
}
void change(BasicLayer** pbl, const int bl_num, double lr)
{
	for (int i = 0; i < bl_num; i++)
		pbl[i]->change(lr);
}
void add_change(BasicLayer** pbl, const int bl_num, const int t_num, const int len)
{
	for (int i = 0; i < bl_num; i++)
		pbl[i]->add_change(t_num,len);
}
void SaveCsv(BasicLayer** pbl, const int bl_num, ofstream& file)
{
	for (int i = 0; i < bl_num; i++)
		pbl[i]->SaveCsv(file);
}
void ReadCsv(BasicLayer** pbl, const int bl_num, ifstream& file)
{
	for (int i = 0; i < bl_num; i++)
		pbl[i]->ReadCsv(file);
}

void RElU(Vector& y, Vector& x)
{
	if (y.len != x.len)
	{
		cout << "void_RElU_Error" << endl;
		return;
	}
	for (int i = 0; i < x.len; i++)
		y.vec[i] = 0 > x.vec[i] ? 0 : x.vec[i];
}
void RElUV2(Vector& y, Vector& x)
{
	if (y.len != x.len)
	{
		cout << "void_RElUV2_Error" << endl;
		return;
	}
	for (int i = 0; i < x.len; i++)
		y.vec[i] = 0 > x.vec[i] ? 0.01* x.vec[i] : x.vec[i];
}
void sigmoid(Vector& y, Vector& x)
{
	if (y.len != x.len)
	{
		cout << "void_sigmoid_Error" << endl;
		return;
	}
	for (int i = 0; i < x.len; i++)
		y.vec[i] = 1 / (1 + exp(-x.vec[i]));
}
void Tanh(Vector& y, Vector& x)
{
	if (y.len != x.len)
	{
		cout << "void_Tanh_Error" << endl;
		return;
	}
	for (int i = 0; i < x.len; i++)
		y.vec[i] = tanh(x.vec[i]);
}
void softmax(Vector& y, Vector& x)
{
	if (y.len != x.len)
	{
		cout << "void_softmax_Error" << endl;
		return;
	}
	double max_val = x.vec[0];
	for (int i = 1; i < x.len; i++) {
		if (x.vec[i] > max_val) max_val = x.vec[i];
	}
	double sum = 0;
	for (int i = 0; i < x.len; i++) {
		y.vec[i] = exp(x.vec[i] - max_val); // ��ȥ���ֵ��ֹ���
		sum += y.vec[i];
	}
	for (int i = 0; i < x.len; i++) {
		y.vec[i] /= (sum + 1e-8); // ���ϼ�С����ֹ����0
	}
}
void one_out(Vector& y_hat)
{
	double* tar = y_hat.vec;
	double* tmp = y_hat.vec;
	for (int i = 0; i < y_hat.len; i++, tmp++)
		if (*tmp > *tar)tar = tmp;
	y_hat.clear();
	*tar = 1;
}
void one_out(Vector& y_hat, int* y)
{
	int tar = 0;
	int tmp = 0;
	for (int i = 0; i < y_hat.len; i++, tmp++)
		if (y_hat.vec[tmp] > y_hat.vec[tar])tar = tmp;
	memset((void*)y, 0, y_hat.len * sizeof(int));
	y[tar] = 1;
}
void one_zero_out(Vector& y_hat, const double gate)
{
	for (int i = 0; i < y_hat.len; i++)
		if (y_hat.vec[i] >= gate)y_hat.vec[i] = 1;
		else y_hat.vec[i] = 0;
}
void Liner(Vector& y, Vector& x)
{
	if (y.len != x.len)
	{
		cout << "void_Liner_Error" << endl;
		return;
	}
	memcpy(y.vec, x.vec, sizeof(double) * x.len);
}
void LogRElU(Vector& y, Vector& x)
{
	if (y.len != x.len)
	{
		cout << "void_LogReLU_Error" << endl;
		return;
	}
	for (int i = 0; i < x.len; i++)
		y.vec[i] = x.vec[i] >= 0 ? x.vec[i] : -log(-x.vec[i] + 1);
}

double BinaryLoss(Vector& Y, Vector& Y_hat)
{
	double sum = 0;
	int tmp = 0;
	//for (int i = 0; i < Y.len; i++)
	//	sum += (-Y.vec[i] * log(Y_hat.vec[i]) - (1 - Y.vec[i]) * log(1 - Y_hat.vec[i]));
	for (int i = 0; i < Y.len; i++)
	{
		tmp = Y.vec[i];
		if (tmp == 1)
		{
			sum += (-log(Y_hat.vec[i]+1e-8));
		}
	}
	//else
	//{
	//	sum += (-log(1 - Y_hat.vec[i]));
	//}
	if (isnan(sum))
		sum = 1e5;
	return sum;
}
double BinaryLoss(int* Y, Vector& Y_hat)
{
	double sum = 0;
	//for (int i = 0; i < Y.len; i++)
	//	sum += (-Y.vec[i] * log(Y_hat.vec[i]) - (1 - Y.vec[i]) * log(1 - Y_hat.vec[i]));
	for (int i = 0; i < Y_hat.len; i++)
	{
		if (Y[i] == 1)
		{
			if (Y_hat.vec[i] != 0)
				sum += (-log(Y_hat.vec[i]+1e-8));
			else
				sum += 1e5;
		}
	}
	//else
	//{
	//	sum += (-log(1 - Y_hat.vec[i]));
	//}
	return sum;
}
double BinaryLoss(Vector* Y, Vector* Y_hat, int len)
{
	double sum = 0;
	int tmp = 0;
	for (int ii = 0; ii < len; ii++)
	{
		for (int i = 0; i < Y[ii].len; i++)

		{
			tmp = Y[ii].vec[i];
			if (tmp == 1)
			{
				sum += (-log(Y_hat[ii].vec[i]+1e-8));
			}
		}
		//else
		//{
		//	sum += (-log(1 - Y_hat[ii].vec[i]));
		//}
	}
	return sum / len;
}
double Loss(Vector& Y, Vector& Y_hat)
{
	double sum = 0;
	for (int i = 0; i < Y.len; i++)
		sum += pow(Y.vec[i] - Y_hat.vec[i], 2);
	return sum / Y.len;
}
double Loss(Vector* Y, Vector* Y_hat, int len)
{
	double sum = 0;
	double finsum = 0;
	for (int ii = 0; ii < len; ii++)
	{
		sum = 0;
		for (int i = 0; i < Y[ii].len; i++)
			sum += pow(Y[ii].vec[i] - Y_hat[ii].vec[i], 2);
		finsum += (sum / (Y[ii].len * 1.0));
	}
	return finsum / (len * 1.0);
}

void dropout(Vector& output, const double pro, const int t_num, RandomNum& ra)
{
	int total_count = output.len;
	int count = ceil(total_count * pro);
	for (; total_count > 0; total_count--)
	{
		//if (total_count > count)
		//{
		if (ra.RandomInAverage() < pro)
		{
			output.vec[total_count - 1] = 0;
			count--;
			if (count <= 0)
				return;
		}
		//}
		/*
		else if (total_count == count)
		{
			output.h[t_num].vec[total_count - 1] = 0;
			count--;
		}
		*/
	}
}

void HalfLRChangeOnLoss(double& LR, const double loss, const double min_loss, const double minepoch, const double min_lr)
{
	static double best_loss = 1e5;
	static int bes = 0;
	static double last_loss = 1e5;
	static int lrred = 0;
	if (loss < best_loss)
	{
		best_loss = loss;
		bes = 0;
	}
	else bes++;
	if (loss - last_loss > min_loss * 5)lrred = minepoch;
	else if (loss - last_loss > min_loss)lrred++;
	else lrred = 0;
	if ((lrred == minepoch||bes==3*minepoch) && LR > min_lr) {
		LR /= 2; lrred = 0; bes = 0; best_loss = loss;
		if (LR < min_lr)LR = min_lr;
	}
	last_loss = loss;

}
void HalfLRChangeOnRight(double& LR, const double right, const double min_right, const double minepoch, const double min_lr)
{
	static double best_rit = 0;
	static int bes = 0;
	static double last_rit = 0;
	static int lrred = 0;
	if (right > best_rit)
	{
		best_rit = right;
		bes = 0;
	}
	else if (best_rit - right > min_right)bes++;
	if (last_rit - right < min_right)lrred++;
	else lrred = 0;
	if (bes == 3 * minepoch)best_rit = right;
	if ((lrred == minepoch || bes == 3 * minepoch) && LR > min_lr) {
		LR /= 2; lrred = 0; bes = 0;
		if (LR < min_lr)LR = min_lr;
	}
	last_rit = right;

}
void FireLRChangeReopen(const double max_lr, const double max_lr_dec, const double max_lr_min, const double min_lr, const double t_m, const int t0, double& lr)
{
	static double m_lr = max_lr;
	static int t_cur_max = t0;
	static int t_cur = 0;

	if (t_cur >= t_cur_max)
	{
		t_cur = 0;
		t_cur_max *= t_m;
		m_lr -= max_lr_dec;
		if (m_lr < max_lr_min)
			m_lr = max_lr_min;
	}
	
	lr = min_lr + 0.5 * (m_lr - min_lr) * (1 + cos(3.1415926535898 * t_cur / (t_cur_max)));
	t_cur++;
}
void FireLRChange(const double max_lr, const double min_lr, const int t0, double& lr)
{
	static int t_cur_max = t0;
	static int t_cur = 0;

	
	t_cur %= t_cur_max;
	lr = min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(3.1415926535898 * t_cur / t_cur_max));
	t_cur++;
}

AfterTrainDecision EarlyEndOnLoss(const int epoch, const int start, const double loss, const int patience_count, const double patience_loss)
{
	static int count = 0;
	static double best_loss = 1e5;
	if (isnan(loss))
		return Nanloss;
	if (loss < best_loss)
	{
		best_loss = loss;
		count = 0;
		return SaveMode;
	}
	else if (loss - best_loss > patience_loss)
	{
		count++;
		if (count > patience_count && epoch > start)
			return EndTrain;
		return Ignore;
	}
	else
		count = 0;
	return Ignore;
}
AfterTrainDecision EarlyEndOnRight(const int epoch, const int start, const double rit, const int patience_count, const double patience_rit)
{
	static int count = 0;
	static double best_rit = 0;
	if (rit > best_rit)
	{
		best_rit = rit;
		count = 0;
		return SaveMode;
	}
	else if (best_rit - rit > patience_rit)
	{
		count++;
		if (count > patience_count && epoch > start)
			return EndTrain;
		return Ignore;
	}
	else
		count = 0;
	return Ignore;
}

void fit(Vector* X, Vector Y, Vector w, double& b, int epoch, double LR)
{
	double  db = 0, err = 0;
	Vector Y_hat, dw;
	Y_hat.len = Y.len;
	Y_hat.vec = new double[Y_hat.len];
	memset((void*)Y_hat.vec, 0, Y_hat.len * sizeof(double));
	dw.len = w.len;
	dw.vec = new double[dw.len];
	memset((void*)dw.vec, 0, dw.len * sizeof(double));
	for (int i = 0; i < epoch + 1; i++)
	{
		memset((void*)dw.vec, 0, dw.len * sizeof(double));
		db = 0;
		for (int j = 0; j < Y_hat.len; j++)
		{
			Y_hat.vec[j] = dot(w, X[j]) + b;
			err = Y_hat.vec[j] - Y.vec[j];
			for (int k = 0; k < dw.len; k++)
				dw.vec[k] -= err * X[j].vec[k];
			db -= err;
		}
		dw /= Y_hat.len;
		dw*= LR;
		//Plus(w, dw);
		w += dw;
		b += LR / Y_hat.len * db;
		if (i % 1000 == 0)
		{
			cout << "Epoch=" << i << "\tLoss=" << Loss(Y, Y_hat) << endl;
			for (int j = 0; j < w.len; j++)
			{
				cout << "w" << j + 1 << "=" << w.vec[j] << "\t";
			}
			cout << "b=" << b << endl << endl;
		}
	}
}

void forward(BasicLayer& input, BasicLayer& output, const int thread_num)
{
	output.forward(input.forward_h(thread_num), thread_num);
}
void forward(Vector& input, BasicLayer& output, const int thread_num)
{
	output.forward(input, thread_num);
}
void forward_div(BasicLayer& input, BasicLayer** output,const int output_num, ForwardMDWay w, double* weight ,const int thread_num)
{
	Vector tmp=input.forward_h(thread_num);
	switch (w)
	{
	case Weight:
		for (int i = 0; i < output_num; i++)
		{
			
			tmp *= weight[i];
			output[i]->forward(tmp, thread_num);
			tmp /= weight[i];
		}
		break;
	case Add:
		for (int i = 0; i < output_num; i++)
		{
			output[i]->forward(tmp, thread_num);
		}
		break;
	}
}
void forward_cut_div(BasicLayer& input, BasicLayer** output, const int output_num, const int in_num, int* weight, const int thread_num)
{
	Vector tmp = input.forward_h(thread_num);
	Vector ttmp;
	double* ptmp = tmp.vec;
	for (int i = 0; i < output_num; i++)
	{
		ttmp.Init(in_num * weight[i]);
		memcpy(ttmp.vec, ptmp, sizeof(double) * ttmp.len);
		ptmp += ttmp.len;
		output[i]->forward(ttmp, thread_num);
	}
}
void forward_mix(BasicLayer** input,const int input_num, BasicLayer& output, ForwardMDWay w, double* weight, const int thread_num)
{
	Vector tmp = input[0]->forward_h(thread_num);
	Vector tmp_total;
	switch (w)
	{
	case Weight:
		tmp_total.Init(tmp.len);
		tmp*= weight[0];
		tmp_total = tmp;
		for (int i = 1; i < input_num; i++)
		{
			memcpy(tmp.vec, input[i]->forward_h(thread_num).vec, sizeof(double) * tmp.len);
			tmp*= weight[i];
			tmp_total += tmp;
			
		}
		output.forward(tmp_total, thread_num);
		break;
	case Add:
		for (int i = 1; i < input_num; i++)
		{
			tmp += input[i]->forward_h(thread_num);
		}
		output.forward(tmp, thread_num);
		break;
	}
}
void forward_ass_mix(BasicLayer** input, const int input_num, const int in_num, int* weight, BasicLayer& output, const int thread_num)
{
	int channel = 0;
	for (int i = 0; i < input_num; i++)
	{
		channel += weight[i];
	}
	Vector tmpv(channel*in_num);
	double* ptmp = tmpv.vec;
	for (int i = 0; i < input_num; i++)
	{
		memcpy(ptmp, input[i]->forward_h(thread_num).vec, sizeof(double) * weight[i] * in_num);
		ptmp += weight[i] * in_num;
	}
	output.forward(tmpv, thread_num);
}

/*
void forward(BasicLayer& input, BasicLayer& output, CublasTools& cu, const int thread_num)
{
	output.forward(input.forward_h(thread_num),cu, thread_num);
}
void forward(Vector& input, BasicLayer& output, CublasTools& cu, const int thread_num)
{
	output.forward(input, cu, thread_num);
}
void forward_div(BasicLayer& input, BasicLayer** output, const int output_num, ForwardMDWay w, double* weight, CublasTools& cu, const int thread_num)
{
	Vector tmp = input.forward_h(thread_num);
	switch (w)
	{
	case Weight:
		for (int i = 0; i < output_num; i++)
		{

			tmp *= weight[i];
			output[i]->forward(tmp, cu, thread_num);
			tmp /= weight[i];
		}
		break;
	case Add:
		for (int i = 0; i < output_num; i++)
		{
			output[i]->forward(tmp, cu, thread_num);
		}
		break;
	}
}
void forward_mix(BasicLayer** input, const int input_num, BasicLayer& output, ForwardMDWay w, double* weight, CublasTools& cu, const int thread_num)
{
	Vector tmp = input[0]->forward_h(thread_num);
	Vector tmp_total;
	switch (w)
	{
	case Weight:
		tmp *= weight[0];
		tmp_total = tmp;
		for (int i = 1; i < input_num; i++)
		{
			memcpy(tmp.vec, input[i]->forward_h(thread_num).vec, sizeof(double) * tmp.len);
			tmp *= weight[i];
			tmp_total += tmp;

		}
		output.forward(tmp_total, cu, thread_num);
		break;
	case Add:
		for (int i = 1; i < input_num; i++)
		{
			tmp += input[i]->forward_h(thread_num);
		}
		output.forward(tmp, cu, thread_num);
		break;
	}
}
*/

void backward(BasicLayer& now, BasicLayer& next, Matrix& tmp, const double lamda, const int thread_num)
{
	//NoNan(next.back_x(thread_num));
	now.train(next.back_x(thread_num), tmp, lamda, thread_num);
}
void backward(BasicLayer& now, Vector& next, Matrix& tmp, const double lamda, const int thread_num)
{
	Vector tmpv = now.back_h(thread_num);
	tmpv -= next;
	/*
	for (int i = 0; i < tmpv.len; i++)
		clamp(tmpv.vec[i], -0.5, 0.5);
	*/
	//tmpv /= 30*30;
	now.train(tmpv, tmp, lamda, thread_num);
}
void backward_div(BasicLayer** now,const int now_num, BasicLayer& next, BackwardMDWay w, double* weight, Matrix& tmp, const double lamda, const int thread_num)
{
	//NoNan(next.back_x(thread_num));
	Vector t1 = next.back_x(thread_num);
	Vector total = now[0]->back_x(thread_num);
	Vector wei= now[0]->back_x(thread_num);
	int column = t1.len;
	switch (w)
	{
	case BasicOnWeight:
		for (int i = 0; i < now_num; i++)
		{
			t1*= weight[i];
			now[i]->train(t1, tmp, lamda, thread_num);
			t1 = next.back_x(thread_num);
		}
		break;
	case BasicOnOut:
		for (int i = 1; i < now_num; i++)
		{
			total += now[i]->forward_h(thread_num);
		}
		for (int i = 0; i < now_num; i++)
		{
			wei = now[i]->forward_h(thread_num);
			wei /= total;
			t1 *= wei;
			now[i]->train(t1, tmp, lamda, thread_num);
			t1 = next.back_x(thread_num);
		}
		break;
	case NoOps:
		for (int i = 0; i < now_num; i++)
		{
			now[i]->train(t1, tmp, lamda, thread_num);
		}
		break;
	}
}
void backward_mix(BasicLayer& now, BasicLayer** next,const int next_num, BackwardMDWay w, double* weight, Matrix& tmp, const double lamda, const int thread_num)
{
	Vector total(now.forward_h(thread_num).len);
	Vector tmpv(total.len);
	switch (w)
	{
	case BasicOnWeight:
		for (int i = 0; i < next_num; i++)
		{
			//NoNan(next[i]->back_x(thread_num));
			tmpv = next[i]->back_x(thread_num);
			tmpv *= weight[i];
			total += tmpv;
		}
		break;
	case BasicOnOut:
	case NoOps:
		for (int i = 0; i < next_num; i++)
		{
			Vector& grad = next[i]->back_x(thread_num);
			NoNan(grad);
			total += grad;
		}
		//total /= next_num;
		break;
	}
	now.train(total, tmp, lamda, thread_num);
}
void backward_ass_mix(BasicLayer& now, BasicLayer** next, const int next_num, const int in_num, int* weight, Matrix& tmp, const double lamda, const int thread_num)
{
	int channel=0;
	for (int i = 0; i < next_num; i++)
	{
		channel += weight[i];
	}
	Vector tmpv(channel * in_num);
	double* ptmp = tmpv.vec;
	for (int i = 0; i < next_num; i++)
	{
		//NoNan(next[i]->back_x(thread_num));
		memcpy(ptmp, next[i]->back_x(thread_num).vec, sizeof(double) * in_num * weight[i]);
		ptmp += in_num * weight[i];
	}
	now.train(tmpv, tmp, lamda, thread_num);
}
void backward_cut_div(BasicLayer** now, const int input_num, const int in_num, int* weight, BasicLayer& next, Matrix& tmp, const double lamda, const int thread_num)
{
	int channel = 0;
	for (int i = 0; i < input_num; i++)
	{
		channel += weight[i];
	}
	//NoNan(next.back_x(thread_num));
	Vector tmpv = next.back_x(thread_num);
	Vector tt;
	double* ptmp = tmpv.vec;
	for (int i = 0; i < input_num; i++)
	{
		tt.Init(weight[i] * in_num);
		memcpy(tt.vec, ptmp, sizeof(double) * tt.len);
		now[i]->train(tt, tmp, lamda, thread_num);
		ptmp += tt.len;
	}
}
void Adamdouble::Init()
{
	m=0;
	m_hat=0;
	v=0;
	v_hat=0;
	tmp=0;
}
void Adamdouble::change(double& g)
{
	t++;
	m *= beta1;
	tmp = g;
	tmp *= (1 - beta1);
	m += tmp;
	v *= beta2;
	tmp = g;
	tmp *= g;
	tmp *= (1 - beta2);
	v += tmp;
	m_hat = m;
	m_hat /= (1 - pow(beta1, t));
	v_hat = v;
	v_hat /= (1 - pow(beta2, t));
	v_hat=sqrt(v_hat);
	v_hat += epsilon;
	m_hat /= v_hat;
	NoNan(m_hat);
	g = m_hat;
}
void AdamVector::Init(int l)
{
	len = l;
	m.Init(l);
	m_hat.Init(l);
	v.Init(l);
	v_hat.Init(l);
	tmp.Init(l);
}
void AdamVector::change(Vector& g)
{
	t++;
	m *= beta1;
	tmp = g;
	tmp *= (1 - beta1);
	m += tmp;
	v *= beta2;
	tmp = g;
	tmp *= g;
	tmp *= (1 - beta2);
	v += tmp;
	m_hat = m;
	m_hat /= (1 - pow(beta1, t));
	v_hat = v;
	v_hat /= (1 - pow(beta2, t));
	sqrt(v_hat);
	v_hat += epsilon;
	m_hat /= v_hat;
	NoNan(m_hat);
	g = m_hat;
}

void AdamMatrix::Init(int r, int c)
{
	row = r;
	column = c;
	m.Init(r, c);
	m_hat.Init(r, c);
	v.Init(r, c);
	v_hat.Init(r, c);
	tmp.Init(r, c);
}
void AdamMatrix::change(Matrix& g)
{
	t++;
	m *= beta1;
	tmp = g;
	tmp *= (1 - beta1);
	m += tmp;
	v *= beta2;
	tmp = g;
	tmp *= g;
	tmp *= (1 - beta2);
	v += tmp;
	m_hat = m;
	m_hat /= (1 - pow(beta1, t));
	v_hat = v;
	v_hat /= (1 - pow(beta2, t));
	sqrt(v_hat);
	v_hat += epsilon;
	m_hat /= v_hat;
	NoNan(m_hat);
	g = m_hat;
}

LinerLayer::LinerLayer(const int in_n, const  int out_n, const int t_num, void(*new_active)(Vector&, Vector&),Bias bi, OptimizerChoose o, RandomNum& ra) :
	thread_num(t_num), in_num(in_n), out_num(out_n),
	b(out_n), b_final(out_n),
	w(out_n, in_n), w_final(out_n, in_n),wT(in_n,out_n),
	opt(o),optb(out_n),optw(out_n,in_n),
	db_total_sum(out_n),dw_total_sum(out_n,in_n),
	bias(bi)
{
	VectorInit(h, t_num, out_n);
	VectorInit(z, t_num, out_n);
	VectorInit(db, t_num, out_n);
	VectorInit(db_sum, t_num, out_n);
	VectorInit(x, t_num, in_n);
	MatrixInit(dw, t_num, out_n, in_n);
	MatrixInit(dw_sum, t_num, out_n, in_n);
	double range = 1;
	if (new_active == RElU||new_active==softmax|| new_active == RElUV2 || new_active == LogRElU)
		range = sqrt((double)2 / in_n);
	else if (new_active == sigmoid||new_active==Liner||new_active==Tanh)
		range = sqrt((double)2 / (in_n + out_n));
	w.ran(range,ra);
	active = new_active;
	T(w,wT);
}
void LinerLayer::Init(const int in_n, const  int out_n, const int t_num, void(*new_active)(Vector&, Vector&), Bias bi, OptimizerChoose o, RandomNum& ra)
	
{
	thread_num = t_num;
	in_num = in_n;
	out_num = out_n;
	b.Init(out_n); b_final.Init(out_n);
	w.Init(out_n, in_n); w_final.Init(out_n, in_n); wT.Init(in_n, out_n);
	opt = o; optb.Init(out_n); optw.Init(out_n, in_n);
	db_total_sum.Init(out_n); dw_total_sum.Init(out_n, in_n);
	bias = bi;
	VectorInit(h, t_num, out_n);
	VectorInit(z, t_num, out_n);
	VectorInit(db, t_num, out_n);
	VectorInit(db_sum, t_num, out_n);
	VectorInit(x, t_num, in_n);
	MatrixInit(dw, t_num, out_n, in_n);
	MatrixInit(dw_sum, t_num, out_n, in_n);
	double range = 1;
	if (new_active == RElU|| new_active == RElUV2 || new_active == LogRElU || new_active == softmax)
		range = sqrt((double)2 / in_n);
	else if (new_active == sigmoid || new_active == Liner||new_active==Tanh)
		range = sqrt((double)2 / (in_n + out_n));
	w.ran(range, ra);
	active = new_active;
	T(w, wT);
}
void LinerLayer::Save()
{
	if (bias == YesBias)b_final = b;
	w_final = w;
}
void LinerLayer::all_clear()
{
	for (int i = 0; i < thread_num; i++)
	{
		dw[i].clear();
		
		dw_sum[i].clear();
		
		if (bias == YesBias)
		{
			db[i].clear();
			db_sum[i].clear();
		}
	}

}
void LinerLayer::clear()
{
	for (int i = 0; i < thread_num; i++)
	{
		dw_sum[i].clear();
		if (bias == YesBias)
		{
			db_sum[i].clear();
		}
	}
}
void LinerLayer::finish()
{
	w.del();
	b.del();
	delete[]h; h = new Vector(out_num);
	delete[]z; z = new Vector(out_num);
	delete[]x; x = new Vector(in_num);
	delete[]db; delete[]dw; 
	delete[]db_sum;
	delete[]dw_sum;
	db = nullptr; dw = nullptr; db_sum = nullptr; dw_sum = nullptr;
	finishflag = true;
}
void LinerLayer::change(double lr)
{
	if (bias == YesBias)db_total_sum.clear();
	dw_total_sum.clear();
	for (int i = 0; i < thread_num; i++)
	{
		//dw_sum / (double)len;
		dw_total_sum += dw_sum[i];
		
		dw_sum[i].clear();
		
		if (bias == YesBias)
		{
			db_total_sum += db_sum[i];
			db_sum[i].clear();
			//Limit(db_total_sum);
		}
		
		//Limit(dw_total_sum);
	}
	ClipByNorm(dw_total_sum, max_grad);
	if (bias == YesBias) {
		ClipByNorm(db_total_sum, max_grad);
	}
	if (opt == Adam)
	{
		if (bias == YesBias)optb.change(db_total_sum);
		optw.change(dw_total_sum);
	}
	if (bias == YesBias)
	{
		db_total_sum *= lr;
		b -= db_total_sum;
	}
	dw_total_sum *= lr;
	
	w -= dw_total_sum;
	
	T(w, wT);
}
void LinerLayer::add_change(const int t_num, const int len)
{
	
	
	NoNan(dw[t_num]);
	dw[t_num] /= len;
	dw_sum[t_num] += dw[t_num];
	
	if (bias == YesBias)
	{
		NoNan(db[t_num]);
		db[t_num] /= len;
		db_sum[t_num] += db[t_num];
	}
}
Vector& LinerLayer::back_x(const int t_num)
{
	dot(db[t_num], wT, x[t_num]);
	return x[t_num];
}
Vector& LinerLayer::back_h(const int t_num)
{
	return h[t_num];
}
void LinerLayer::train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num)
{
	db[t_num] = next_x;
	if (active == RElU)
	{
		for (int i = 0; i < h[t_num].len; i++)
			db[t_num].vec[i] = h[t_num].vec[i] > 0 ? db[t_num].vec[i] : 0;
	}
	else if (active == RElUV2)
	{
		for (int i = 0; i < h[t_num].len; i++)
			db[t_num].vec[i] = h[t_num].vec[i] > 0 ? db[t_num].vec[i] : 0.01* db[t_num].vec[i];
	}
	else if (active == sigmoid)
	{
		Vector tmpv(h[t_num].len);
		for (int i = 0; i < tmpv.len; i++)
			tmpv.vec[i] = h[t_num].vec[i] * (1 - h[t_num].vec[i]);
		db[t_num] *= tmpv;
	}
	else if (active == Tanh)
	{
		Vector tmpv(h[t_num].len);
		for (int i = 0; i < tmpv.len; i++)
			tmpv.vec[i] =  (1 - h[t_num].vec[i] * h[t_num].vec[i]);
		db[t_num] *= tmpv;
	}
		else if (active == LogRElU)
		{
			for (int i = 0; i < h[t_num].len; i++)
				db[t_num].vec[i] = h[t_num].vec[i] > 0 ? db[t_num].vec[i] : db[t_num].vec[i] / (1.0 - z[t_num].vec[i]);
		}
	dot(db[t_num], x[t_num], dw[t_num]);
	if (lamda != 0)
	{
		tmp.clear();
		tmp.row = w.row;
		tmp.column = w.column;
		tmp = w;
		tmp*= lamda;
		dw[t_num] += tmp;
	}
}
Vector& LinerLayer::forward_h(const int t_num)
{
	return h[t_num];
}
void LinerLayer::forward(Vector& last_h, int t_num)
{
	Matrix* w_chose = &w;
	Vector* b_chose = &b;
	if (finishflag)
	{
		t_num = 0;
		w_chose = &w_final;
		b_chose = &b_final;
	}
	x[t_num] = last_h;
	dot(x[t_num], *w_chose, z[t_num]);
	if (bias == YesBias)z[t_num] += *b_chose;
	active(h[t_num], z[t_num]);
}
void LinerLayer::SaveCsv(ofstream& file)
{

	for (int i = 0; i < out_num; i++)
	{
		for (int ii = 0; ii < in_num; ii++)
		{
			file << w_final.mat[i* in_num +ii] << ",";
		}
	}
	file << "\n";
	if (bias == YesBias)
	{
		for (int i = 0; i < out_num; i++)
			file << b_final.vec[i] << ",";
		file << "\n";
	}
}
void LinerLayer::ReadCsv(ifstream& file)
{
	string read;
	getline(file, read);
	stringstream readline(read);

	for (int i = 0; i < out_num; i++)
	{
		for (int ii = 0; ii < in_num; ii++)
		{
			getline(readline, read, ',');
			w.mat[i* in_num+ii] = stod(read);
		}
	}
	if (bias == YesBias)
	{
		getline(file, read);
		readline.clear();
		readline.str(read);
		for (int i = 0; i < out_num; i++)
		{
			getline(readline, read, ',');
			b.vec[i] = stod(read);
		}
	}
}

DropoutLayer::DropoutLayer(int n, int t_num, double p) :num(n), thread_num(t_num), pro(p) {
	VectorInit(x, t_num, n); VectorInit(h, t_num, n); VectorInit(mask, t_num, n); count = ceil(n * p);
}
void DropoutLayer::train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num)
{
	x[t_num] = next_x;
	x[t_num] *= mask[t_num];
	if (pro < 1.0)
		x[t_num] /= (1.0 - pro);
	else
		x[t_num].clear();
}
void DropoutLayer::forward(Vector& last_h, int t_num)
{
	if (finishflag)
	{
		t_num = 0;
		x[t_num] = last_h;
		h[t_num] = last_h;
		mask[t_num] = 1;
		return;
	}

	x[t_num] = last_h;
	mask[t_num] = 1;
	int c = count;
	const double keep_scale = (pro < 1.0) ? (1.0 / (1.0 - pro)) : 0.0;
	for (int i = 0; i < num; i++)
	{
		if (c > 0 && ra.RandomInAverage() <= pro) // ��Ҫ����
		{
			h[t_num].vec[i] = 0;
			mask[t_num].vec[i] = 0;
			c--;
		}
		else // ����
		{
			h[t_num].vec[i] = x[t_num].vec[i] * keep_scale;
		}
	}
}

LearnableActiveLayer::LearnableActiveLayer(const int in_n, const int t_num) :in_num(in_n), thread_num(t_num)
{
	a = 0; da = new double[t_num]; da_sum = new double[t_num]; da_total_sum = 0; a_final = a; a_after_tanh = tanh(a); a_tmp = 1 - a_after_tanh;
	memset(da, 0, sizeof(double) * t_num); memset(da_sum, 0, sizeof(double) * t_num);
	VectorInit(h, t_num, in_n); VectorInit(x, t_num, in_n);
	VectorInit(after_tanh, t_num, in_n);
}
void LearnableActiveLayer::train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num)
{
	da[t_num] = 0;
	double tmpd = 0;
	for (int i = 0; i < in_num; i++)
	{
		tmpd= next_x.vec[i] * (x[t_num].vec[i] - after_tanh[t_num].vec[i]) * (1 - a_after_tanh * a_after_tanh);
		NoNan(tmpd);
		da[t_num] += tmpd;
		x[t_num].vec[i] = next_x.vec[i] * (a_after_tanh + a_tmp * (1 - after_tanh[t_num].vec[i] * after_tanh[t_num].vec[i]));

	}
}
void LearnableActiveLayer::forward(Vector& last_h, int t_num)
{
	if (finishflag)
		t_num = 0;
	x[t_num] = last_h;
	Tanh(after_tanh[t_num], x[t_num]);
	for (int i = 0; i < x[t_num].len; i++)
		h[t_num].vec[i] = a_after_tanh * x[t_num].vec[i] + a_tmp * after_tanh[t_num].vec[i];
}
void LearnableActiveLayer::finish()
{
	finishflag = true;
	a_after_tanh = tanh(a_final);
	a_tmp = 1-a_after_tanh;
	delete[]da; delete[]da_sum;
	delete[]h; h = new Vector(in_num);
	delete[]x; x = new Vector(in_num);
	delete[]after_tanh; after_tanh = new Vector(in_num);
}
void LearnableActiveLayer::change(double lr)
{
	da_total_sum = 0;
	for (int i = 0; i < thread_num; i++)
	{
		da_total_sum += da_sum[i];
		da_sum[i] = 0;
	}
	Limit(da_total_sum);
	opta.change(da_total_sum);
	da_total_sum *= lr;
	a -= da_total_sum;
	a_after_tanh = tanh(a);
	a_tmp = 1-a_after_tanh;
}
void LearnableActiveLayer::add_change(const int t_num, const int len)
{
	NoNan(da[t_num]);
	da[t_num] /= len;
	da_sum[t_num] += da[t_num];
	da[t_num] = 0;
}
void LearnableActiveLayer::ReadCsv(ifstream& file)
{
	string read;
	getline(file, read);
	stringstream readline(read);
	getline(readline, read, ',');
	a = stod(read);
	a_after_tanh = tanh(a);
	a_tmp = 1 - a_after_tanh;
}


Pool1DLayer::Pool1DLayer(const int in_n, const int out_n, const int t_num, const Pool_Way w) :
	thread_num(t_num), in_num(in_n), out_num(out_n)
{
	pool_n = in_n / out_n;
	VectorInit(h, t_num, out_n);
	VectorInit(h_back, t_num, out_n);
	VectorInit(x, t_num, in_n);
	way = w;
}
void Pool1DLayer::finish()
{
	//delete[]back_in;
	delete[]h; h = new Vector(out_num);
	delete[]x; x = new Vector(in_num);
	delete[]h_back;
	h_back = nullptr;
	//back_in = nullptr;
	finishflag = true;
}
void Pool1DLayer::train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num)
{
	if (pool_n == 1)
	{
		//memset(back_in[t_num].vec, 0, sizeof(double) * out_num);
		x[t_num] = next_x;
		return;
	}
	//memset(back_out[t_num].vec, 0, sizeof(double) * out_num);
	h_back[t_num] = next_x;
	int end = 0, start = 0;
	switch (way)
	{
	case Average:
		for (int i = 0; i < out_num; i++)
		{
			start = i * pool_n;
			end = (i + 1) * pool_n;
			for (int ii = start; ii < end && ii < in_num; ii++)
			{
				x[t_num].vec[ii] = h_back[t_num].vec[i] / pool_n;
			}
		}
		break;
	case Max:
		double* t = nullptr;
		double max = 0;
		for (int i = 0; i < out_num; i++)
		{
			start = i * pool_n;
			end = (i + 1) * pool_n;
			t = &x[t_num].vec[start];
			max = x[t_num].vec[start];
			x[t_num].vec[start] = 0;
			for (int ii = start + 1; ii < end && ii < in_num; ii++)
			{
				if (x[t_num].vec[ii] > max)
				{
					t = &x[t_num].vec[ii];
					max = x[t_num].vec[ii];
				}
				x[t_num].vec[ii] = 0;
			}
			*t = h_back[t_num].vec[i];
		}
	}
}
void Pool1DLayer::forward(Vector& last_h, int t_num)
{
	if (finishflag)
		t_num = 0;
	x[t_num] = last_h;
	double out = 0;
	int end = 0, start = 0;
	for (int i = 0; i < out_num; i++)
	{
		start = i * pool_n;
		end = (i + 1) * pool_n;
		switch (way)
		{
		case Average:
			out = 0;
			for (int ii = start; ii < end && ii < x[t_num].len; ii++)
			{
				out += x[t_num].vec[ii];
			}
			//cout << out << endl;
			h[t_num].vec[i] = out / pool_n;
			break;
		case Max:
			out = x[t_num].vec[start];
			for (int ii = start + 1; ii < end && ii < x[t_num].len; ii++)
			{
				if (x[t_num].vec[ii] > out)
					out = x[t_num].vec[ii];
			}
			h[t_num].vec[i] = out;
			break;
		}
	}
}

Pool2DLayer::Pool2DLayer(const int in_r, const int in_co, const int pool_nn, const int t_num, const Pool_Way w) :
	thread_num(t_num), in_row(in_r), in_column(in_co), pool_n(pool_nn)
{
	in_num = in_r * in_co;
	out_num = (in_r / pool_nn) * (in_co / pool_nn);
	out_row = in_r / pool_nn;
	out_column = in_co / pool_nn;
	VectorInit(h, t_num, out_num);
	VectorInit(h_back, t_num, out_num);
	VectorInit(x, t_num, in_num);
	way = w;
}
void Pool2DLayer::finish()
{
	delete[]h_back;
	h_back = nullptr;
	delete[]x; x = new Vector(in_row * in_column);
	delete[]h; h = new Vector(out_row * out_column);
	//back_in = nullptr;
	finishflag = true;
}
void Pool2DLayer::train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num)
{
	h_back[t_num] = next_x;
	switch (way)
	{
	case Average:
		for (int i = 0; i < out_row; i++)
		{
			for (int ii = 0; ii < out_column; ii++)
			{
				for (int iii = 0; iii < pool_n; iii++)
				{
					for (int iiii = 0; iiii < pool_n; iiii++)
					{
						const int row = i * pool_n + iii;
						const int column = ii * pool_n + iiii;
						x[t_num].vec[row * in_column + column] = h_back[t_num].vec[i * out_column + ii] / pool_n / pool_n;
					}
				}
			}
		}
		break;
	case Max:
		double* ret = nullptr;
		double max = 0;
		for (int i = 0; i < out_row; i++)
		{
			for (int ii = 0; ii < out_column; ii++)
			{
				max = x[t_num].vec[(i * pool_n) * in_column + ii * pool_n];
				ret = &x[t_num].vec[(i * pool_n) * in_column + ii * pool_n];
				for (int iii = 0; iii < pool_n; iii++)
				{
					for (int iiii = 0; iiii < pool_n; iiii++)
					{
						const int row = i * pool_n + iii;
						const int column = ii * pool_n + iiii;
						const int idx = row * in_column + column;
						if (x[t_num].vec[idx] > max)
						{
							max = x[t_num].vec[idx];
							ret = &x[t_num].vec[idx];
						}
						x[t_num].vec[idx] = 0;
					}
				}
				*ret = h_back[t_num].vec[i * out_column + ii];
			}
		}
	}
}
void Pool2DLayer::forward(Vector& last_h, int t_num)
{
	if (finishflag)
		t_num = 0;
	x[t_num] = last_h;
	double out = 0;
	for (int i = 0; i < out_row; i++)
	{
		for (int ii = 0; ii < out_column; ii++)
		{
			out = 0;
			if (way == Max)
				out = x[t_num].vec[(i * pool_n) * in_column + ii * pool_n];
			for (int iii = 0; iii < pool_n; iii++)
			{

				for (int iiii = 0; iiii < pool_n; iiii++)
				{
					const int row = i * pool_n + iii;
					const int column = ii * pool_n + iiii;
					const int idx = row * in_column + column;
					switch (way)
					{
					case Average:
						out += x[t_num].vec[idx]/pool_n/pool_n;
						break;
					case Max:
						if (x[t_num].vec[idx] > out)
						{
							out = x[t_num].vec[idx];
						}
						break;
					}
				}
			}
			h[t_num].vec[i * out_column + ii] = out;
		}
	}
}
Pool3DLayer::Pool3DLayer(const int in_r, const int in_co, const int in_chan, const int pool_nn, const int t_num, const Pool_Way w)
	:
	thread_num(t_num), in_row(in_r), in_column(in_co), pool_n(pool_nn), channel(in_chan)
{
	in_num = in_r * in_co * in_chan;
	out_num = (in_r / pool_nn) * (in_co / pool_nn) * in_chan;
	out_row = in_r / pool_nn;
	out_column = in_co / pool_nn;
	VectorInit(h, t_num, out_num);
	VectorInit(h_back, t_num, out_num);
	VectorInit(x, t_num, in_num);
	way = w;
}
void Pool3DLayer::finish()
{
	//delete[]back_in;
	delete[]h_back;
	h_back = nullptr;
	delete[]h; h = new Vector(out_row * out_column * channel);
	delete[]x; x = new Vector(in_row * in_column * channel);
	//back_in = nullptr;
	finishflag = true;
}
void Pool3DLayer::train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num)
{
	h_back[t_num] = next_x;
	for (int j = 0; j < channel; j++)
	{
		switch (way)
		{
		case Average:
			for (int i = 0; i < out_row; i++)
			{
				for (int ii = 0; ii < out_column; ii++)
				{
					for (int iii = 0; iii < pool_n; iii++)
					{
						for (int iiii = 0; iiii < pool_n; iiii++)
						{
							const int row = i * pool_n + iii;
							const int column = ii * pool_n + iiii;
							x[t_num].vec[row * in_column + column + j * in_row * in_column] = h_back[t_num].vec[i * out_column + ii + j * out_row * out_column] / pool_n / pool_n;
						}
					}
				}
			}
			break;
		case Max:
			double* ret = nullptr;
			double max = 0;
			for (int i = 0; i < out_row; i++)
			{
				for (int ii = 0; ii < out_column; ii++)
				{
					max = x[t_num].vec[(i * pool_n) * in_column + ii * pool_n + j * in_row * in_column];
					ret = &x[t_num].vec[(i * pool_n) * in_column + ii * pool_n + j * in_row * in_column];
					for (int iii = 0; iii < pool_n; iii++)
					{
						for (int iiii = 0; iiii < pool_n; iiii++)
						{
							const int row = i * pool_n + iii;
							const int column = ii * pool_n + iiii;
							const int idx = row * in_column + column + j * in_row * in_column;
							if (x[t_num].vec[idx] > max)
							{
								max = x[t_num].vec[idx];
								ret = &x[t_num].vec[idx];
							}
							x[t_num].vec[idx] = 0;
						}
					}
					*ret = h_back[t_num].vec[i * out_column + ii + j * out_row * out_column];
				}
			}
		}
	}
}
void Pool3DLayer::forward(Vector& last_h, int t_num)
{
	if (finishflag)
		t_num = 0;
	x[t_num] = last_h;
	double out = 0;
	for (int j = 0; j < channel; j++)
	{
		for (int i = 0; i < out_row; i++)
		{
			for (int ii = 0; ii < out_column; ii++)
			{
				out = 0;
				if (way == Max)
					out = x[t_num].vec[(i * pool_n) * in_column + ii * pool_n + j * in_row * in_column];
				for (int iii = 0; iii < pool_n; iii++)
				{

					for (int iiii = 0; iiii < pool_n; iiii++)
					{
						const int row = i * pool_n + iii;
						const int column = ii * pool_n + iiii;
						const int idx = row * in_column + column + j * in_row * in_column;
						switch (way)
						{
						case Average:
							out += x[t_num].vec[idx]/pool_n/pool_n;
							break;
						case Max:
							if (x[t_num].vec[idx] > out)
							{
								out = x[t_num].vec[idx];
							}
							break;
						}
					}
				}
				h[t_num].vec[i * out_column + ii + j * out_row * out_column] = out;
			}
		}
	}
}
LearnablePool3DLayer::LearnablePool3DLayer(const int in_r, const int in_co, const int in_chan, const int pool_nn, const int t_num, RandomNum& ra) :
	 pool_n(pool_nn), thread_num(t_num), channel(in_chan), in_row(in_r), in_column(in_co), out_row(in_r / pool_nn), out_column(in_co / pool_nn),
	max(in_r, in_co, in_chan, pool_nn, t_num, Max), average(in_r, in_co, in_chan, pool_nn, t_num, Average), weight(in_chan), weight_after_sigmoid(in_chan), dweight_total_sum(in_chan), weight_final(in_chan), optweight(in_chan) {
	in_num = in_co * in_r;
	out_num = out_row * out_column; VectorInit(h, t_num, out_num * in_chan); VectorInit(h_back, t_num, out_num * in_chan); VectorInit(x, t_num, in_co * in_chan * in_r); sigmoid(weight_after_sigmoid, weight);;
	VectorInit(dweight, t_num, in_chan); VectorInit(dweight_sum, t_num, in_chan);
}
void LearnablePool3DLayer::finish()
{
	finishflag = true;
	max.finish();
	average.finish();
	weight.clear(); dweight_total_sum.clear();
	delete[]h; h = new Vector(out_num * channel);
	delete[]h_back;
	delete[]x; x = new Vector(in_num * channel);
	delete[]dweight;
	delete[]dweight_sum;
	sigmoid(weight_after_sigmoid, weight_final);
}
void LearnablePool3DLayer::train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num)
{
	h_back[t_num] = next_x;
	dweight[t_num].clear();
	double tmpd = 0;
	for (int ii = 0; ii < channel; ii++)
	{
		for (int i = 0; i < out_num; i++)
		{
			tmpd= (average.forward_h(t_num).vec[i + ii * out_num] - max.forward_h(t_num).vec[i + ii * out_num]) * h_back[t_num].vec[i + ii * out_num] * weight_after_sigmoid.vec[ii] * (1 - weight_after_sigmoid.vec[ii]) ;
			NoNan(tmpd);
			dweight[t_num].vec[ii] += tmpd;

		}
	}
	for (int i = 0; i < out_num * channel; i++)
	{
		h_back[t_num].vec[i] *= weight_after_sigmoid.vec[i / out_num];
	}
	average.train(h_back[t_num], tmp, lamda, t_num);
	h_back[t_num] = next_x;
	for (int i = 0; i < out_num * channel; i++)
	{
		h_back[t_num].vec[i] *= (1 - weight_after_sigmoid.vec[i / out_num]);
	}
	max.train(h_back[t_num], tmp, lamda, t_num);
	x[t_num] = average.back_x(t_num);
	x[t_num] += max.back_x(t_num);
}
void LearnablePool3DLayer::forward(Vector& last_h, int t_num)
{
	if (finishflag)
		t_num = 0;
	max.forward(last_h, t_num);
	average.forward(last_h, t_num);
	for (int ii = 0; ii < channel; ii++)
	{
		for (int i = 0; i < out_num; i++)
		{
			h[t_num].vec[i + ii * out_num] = weight_after_sigmoid.vec[ii] * average.forward_h(t_num).vec[i + ii * out_num] + (1 - weight_after_sigmoid.vec[ii]) * max.forward_h(t_num).vec[i + ii * out_num];
		}
	}
}
void LearnablePool3DLayer::change(double lr)
{
	dweight_total_sum.clear();
	for (int i = 0; i < thread_num; i++)
	{
		
		dweight_total_sum += dweight_sum[i]; dweight_sum[i].clear();
	}
	ClipByNorm(dweight_total_sum, max_grad);
	optweight.change(dweight_total_sum);
	dweight_total_sum *= lr;
	weight -= dweight_total_sum;
	
	sigmoid( weight_after_sigmoid,weight);
}
void LearnablePool3DLayer::add_change(const int t_num, const int len)
{
	NoNan(dweight[t_num]);
	dweight[t_num] /= len;
	
	
	dweight_sum[t_num] += dweight[t_num]; dweight[t_num].clear();
}
void LearnablePool3DLayer::Save()
{
	weight_final = weight; max.Save(); average.Save();
}
void LearnablePool3DLayer::SaveCsv(ofstream& file)
{
	for (int i = 0; i < channel; i++)
	{
		file << weight_final.vec[i] << ",";
	}
	file << "\n";
	max.SaveCsv(file); average.SaveCsv(file);
}
void LearnablePool3DLayer::ReadCsv(ifstream& file)
{
	string line; getline(file, line); stringstream ss(line);
	for (int i = 0; i < channel; i++)
	{
		string num; getline(ss, num, ','); weight.vec[i] = stod(num);
	}
	sigmoid(weight_after_sigmoid, weight);
	max.ReadCsv(file); average.ReadCsv(file);
}
CNN1DLayer::CNN1DLayer(int Core_n, int in_n, int st, void (*new_active)(Vector&, Vector&), Bias bi, const int t_num, OptimizerChoose o ,RandomNum& ra) :
	Core_nn(Core_n), thread_num(t_num), Core(Core_n), Core_T(Core_n), Core_final(Core_n), step(st), active(new_active),opt(o),optCore(Core_n),dCore_total_sum(Core_n),
	bias(bi)
{
	t = ENABLE;
	in_num = in_n;
	out_num = (in_n - Core_n) / st + 1;
	if(bi==YesBias)
	{
		VectorInit(db, t_num, out_num);
		VectorInit(db_sum, t_num, out_num);
		b.Init(out_num);
		b_final.Init(out_num);
		db_total_sum.Init(out_num);
		optb.Init(out_num);
	}
	else
	{
		VectorInit(db, t_num, 1);
		VectorInit(db_sum, t_num, 1);
		b.Init(1);
		b_final.Init(1);
		db_total_sum.Init(1);
		optb.Init(1);
	}
	
	VectorInit(x, t_num, in_n);
	VectorInit(z, t_num, out_num);
	VectorInit(h, t_num, out_num);
	VectorInit(h_back, t_num, in_n + Core_n - 1);
	VectorInit(dCore, t_num, Core_n);
	VectorInit(dCore_sum, t_num, Core_n);
	double range = 0;
	if (new_active == RElU||new_active==softmax|| new_active == RElUV2 || new_active == LogRElU)
		range = sqrt((double)2 / Core_n);
	else if (new_active == sigmoid||new_active==Liner||new_active==Tanh)
		range = sqrt((double)2 / (Core_n+Core_n ));
	Core.ran(range,ra);
}

LearnableScalingLayer::LearnableScalingLayer( const int in_chan, const int in_n, const int t_num,const double start) :
	thread_num(t_num), channel(in_chan), in_num(in_n),weight(in_chan),
	weight_after_tanh(in_chan), dweight_total_sum(in_chan), weight_final(in_chan), optweight(in_chan) {
	VectorInit(h, t_num, in_num * in_chan);  VectorInit(x, t_num, in_num * in_chan);
	for (int i = 0; i < in_chan; i++)
		weight.vec[i] = start;
	Tanh(weight_after_tanh, weight); weight_after_tanh *= 2;
	VectorInit(dweight, t_num, in_chan); VectorInit(dweight_sum, t_num, in_chan);
}
void LearnableScalingLayer::finish()
{
	finishflag = true;
	weight.clear(); dweight_total_sum.clear();
	delete[]h; h = new Vector(in_num * channel);
	delete[]x; x = new Vector(in_num * channel);
	delete[]dweight;
	delete[]dweight_sum;
	Tanh(weight_after_tanh, weight_final); weight_after_tanh *= 2;
}
void LearnableScalingLayer::train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num)
{
	dweight[t_num].clear();
	double tmpd = 0;
	for (int ii = 0; ii < channel; ii++)
	{
		for (int i = 0; i < in_num; i++)
		{
			tmpd= next_x.vec[i + ii * in_num] * x[t_num].vec[i + ii * in_num] * (2 * (1 - weight_after_tanh.vec[ii] * weight_after_tanh.vec[ii] / 4));
			NoNan(tmpd);
			dweight[t_num].vec[ii] += tmpd;
		}
	}
	x[t_num] = next_x;
	for (int i = 0; i < channel; i++)
	{
		for (int ii = 0; ii < in_num; ii++)
			x[t_num].vec[i * in_num + ii] *= weight_after_tanh.vec[i];
	}
}
void LearnableScalingLayer::forward(Vector& last_h, int t_num)
{
	if (finishflag)
		t_num = 0;
	x[t_num] = last_h;
	for (int ii = 0; ii < channel; ii++)
	{
		for (int i = 0; i < in_num; i++)
		{
			h[t_num].vec[i + ii * in_num] = x[t_num].vec[i + ii * in_num] * weight_after_tanh.vec[ii];
		}
	}
}
void LearnableScalingLayer::change(double lr)
{
	dweight_total_sum.clear();
	for (int i = 0; i < thread_num; i++)
	{

		dweight_total_sum += dweight_sum[i]; dweight_sum[i].clear();
	}
	ClipByNorm(dweight_total_sum, max_grad);
	optweight.change(dweight_total_sum);
	dweight_total_sum *= lr;
	weight -= dweight_total_sum;

	Tanh(weight_after_tanh, weight);  weight_after_tanh *= 2;
}
void LearnableScalingLayer::add_change(const int t_num, const int len)
{
	NoNan(dweight[t_num]);
	dweight[t_num] /= len;
	

	dweight_sum[t_num] += dweight[t_num]; dweight[t_num].clear();
}
void LearnableScalingLayer::Save()
{
	weight_final = weight;
}
void LearnableScalingLayer::SaveCsv(ofstream& file)
{
	for (int i = 0; i < channel; i++)
	{
		file << weight_final.vec[i] << ",";
	}
	file << "\n";
}
void LearnableScalingLayer::ReadCsv(ifstream& file)
{
	string line; getline(file, line); stringstream ss(line);
	for (int i = 0; i < channel; i++)
	{
		string num; getline(ss, num, ','); weight.vec[i] = stod(num);
	}
	Tanh(weight_after_tanh, weight);  weight_after_tanh *= 2;
}


void CNN1DLayer::set_Core(double* set)
{
	Core.clear();
	Core_final.clear();
	memcpy(Core.vec, set, Core_nn * sizeof(double));
	memcpy(Core_final.vec, set, Core_nn * sizeof(double));
	for (int i = 0; i < Core_nn; i++)
	{
		Core_T.vec[Core_nn - 1 - i] = Core.vec[i];
	}
}
void CNN1DLayer::finish()
{
	Core_T.del();
	Core.del();
	delete[]dCore; delete[]h_back; delete[]dCore_sum;
	dCore = nullptr; h_back = nullptr; dCore_sum = nullptr;

	delete[]db; delete[]db_sum;
	db = nullptr; db_sum = nullptr;
	b.del(); db_total_sum.del();

	delete[]x; x = new Vector(in_num);
	delete[]z; z = new Vector(out_num);
	delete[]h; h = new Vector(out_num);
	finishflag = true;
}
void CNN1DLayer::add_change(const int t_num, const int len)
{
	if (t == DISABLE)
		return;
	dCore[t_num] /= (double)len;
	NoNan(dCore[t_num]);
	dCore_sum[t_num] += dCore[t_num];
	if (bias != CNNNoBias)
	{
		db[t_num] /= (double)len;
		NoNan(db[t_num]);
		db_sum[t_num] += db[t_num];
	}

	
}
void CNN1DLayer::change(double lr)
{
	if (t == DISABLE)
		return;
	dCore_total_sum.clear();
	db_total_sum.clear();
	for (int i = 0; i < thread_num; i++)
	{
		NoNan(dCore_sum[i]);
		dCore_total_sum += dCore_sum[i];
		dCore_sum[i].clear();
		if (bias != CNNNoBias)
		{
			NoNan(db_sum[i]);
			db_total_sum += db_sum[i];
		}
		db_sum[i].clear();
	
	}
	ClipByNorm(dCore_total_sum, max_grad);
	if (bias != CNNNoBias) ClipByNorm(db_total_sum, max_grad);
	if (opt == Adam)
	{
		optCore.change(dCore_total_sum);
		if (bias != CNNNoBias)
			optb.change(db_total_sum);
	}
	dCore_total_sum *= lr;
	Core -= dCore_total_sum;
	if (bias != CNNNoBias)
	{
		db_total_sum *= lr;
		b -= db_total_sum;
	}
	
	for (int i = 0; i < Core_nn; i++)
	{
		Core_T.vec[Core_nn - 1 - i] = Core.vec[i];
	}
}
void CNN1DLayer::Save()
{
	Core_final = Core;
	b_final = b;
}
void CNN1DLayer::clear()
{
	for (int i = 0; i < thread_num; i++)
	{
		dCore_sum[i].clear();
		if (bias != CNNNoBias)
			db_sum[i].clear();
	}
}
void CNN1DLayer::all_clear()
{
	for (int i = 0; i < thread_num; i++)
	{
		dCore[i].clear();
		dCore_sum[i].clear();
		if (bias != CNNNoBias)
		{
			db[i].clear();
			db_sum[i].clear();
		}
	}
}
Vector& CNN1DLayer::back_x( const int t_num)
{
	h_back[t_num].clear();
	//memcpy(vector_out_back[t_num].vec + Core_nn - 1, vector_out[t_num].vec, out_num * sizeof(double));
	for (int i = Core_nn - 1; i < in_num; i += step)
		h_back[t_num].vec[i] = z[t_num].vec[(i + 1 - Core_nn) / step];
	//next.matrix_out_back.show();
	//next.matrix_out.show();
	//next.matrix_in.show();
	x[t_num].clear();
	for (int i = 0; i < x[t_num].len; i++)
	{
			x[t_num].vec[i] = dot(h_back[t_num], Core_T, i, i + Core_nn);
	}
	return x[t_num];
}
void CNN1DLayer::train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num)
{
	if (t == DISABLE)
		return;
		if (active == RElU)
		{
			for (int i = 0; i < h[t_num].len; i++)
				z[t_num].vec[i] = h[t_num].vec[i] > 0 ? next_x.vec[i] : 0;
		}
		else if (active == RElUV2)
		{
			for (int i = 0; i < h[t_num].len; i++)
				z[t_num].vec[i] = h[t_num].vec[i] > 0 ? next_x.vec[i] : 0.01 * next_x.vec[i];
		}
		else if (active == sigmoid)
		{
			for (int i = 0; i < h[t_num].len; i++)
				z[t_num].vec[i] = h[t_num].vec[i] * (1 - h[t_num].vec[i]) * next_x.vec[i];
		}
		else if (active == Tanh)
		{
			for (int i = 0; i < h[t_num].len; i++)
				z[t_num].vec[i] = (1 - h[t_num].vec[i] * h[t_num].vec[i]) * next_x.vec[i];
		}
		else if (active == LogRElU)
		{
			for (int i = 0; i < h[t_num].len; i++)
				z[t_num].vec[i] = h[t_num].vec[i] > 0 ? next_x.vec[i] : next_x.vec[i] / (1.0 - z[t_num].vec[i]);
		}
		else if (active == Liner)
		{
			z[t_num] = next_x;
		}
	if (bias == YesBias)db[t_num] = z[t_num];
	else if (bias == NoBias)db[t_num].vec[0] = sum(z[t_num]);
	else db[t_num].vec[0] = 0;
	dCore[t_num].clear();
	for (int out_i = 0; out_i < z[t_num].len; out_i++)
	{
		const int in_start = out_i * step;
		for (int iii = 0; iii < Core_nn; iii++)
		{
			dCore[t_num].vec[iii] += x[t_num].vec[in_start + iii] * z[t_num].vec[out_i] / out_num;
		}
	}
	if (lamda != 0)
	{
		Vector tmpv = Core;
		tmpv*= lamda;
		dCore[t_num] += tmpv;
	}
}
void CNN1DLayer::forward(Vector& last_h, int t_num)
{
	Vector* Core_chose = &Core;
	Vector* b_chose = &b;
	if (finishflag)
	{
		t_num = 0;
		Core_chose = &Core_final;
		b_chose = &b_final;
	}
	//vector_in[t_num].clear();
	x[t_num] = last_h;
	for (int out_i = 0; out_i < z[t_num].len; out_i++)
	{
		const int in_start = out_i * step;
		z[t_num].vec[out_i] = dot(x[t_num], *Core_chose, in_start, in_start + Core_nn);
	}
	if (bias == YesBias)z[t_num] += *b_chose;
	else if (bias == NoBias)z[t_num] += b_chose->vec[0];
	active(h[t_num], z[t_num]);
}
void CNN1DLayer::SaveCsv(ofstream& file)
{
	for (int i = 0; i < Core_nn; i++)
	{
		file << Core_final.vec[i] << ",";
	}
	file << "\n";
	if (bias == YesBias)
	{
		for (int i = 0; i < out_num; i++)
		{
			file << b_final.vec[i] << ",";
		}
		file << "\n";
	}
	else
	{
		file << b_final.vec[0] << ",";
		file << "\n";
	}
}
void CNN1DLayer::ReadCsv(ifstream& file)
{
	string read;
	getline(file, read);
	stringstream readline(read);
	for (int i = 0; i < Core_nn; i++)
	{
		getline(readline, read, ',');
		Core.vec[i] = stod(read);
	}
	if (bias == YesBias)
	{
		getline(file, read);
		readline.clear();
		readline.str(read);
		for (int i = 0; i < out_num; i++)
		{
			getline(readline, read, ',');
			b.vec[i] = stod(read);
		}
	}
	else
	{
		getline(file, read);
		readline.clear();
		readline.str(read);

		getline(readline, read, ',');
		b.vec[0] = stod(read);

	}

	for (int i = 0; i < Core_nn; i++)
	{
		Core_T.vec[Core_nn - 1 - i] = Core.vec[i];
	}
}

CNN2DLayer::CNN2DLayer(int Core_n, int in_r, int in_c, int st, int p, void(*new_active)(Vector&, Vector&),Bias bi, const int t_num, OptimizerChoose o, RandomNum& ra) :
	Core_nn(Core_n), step(st),
	Core(Core_n, Core_n), Core_T(Core_n, Core_n), Core_final(Core_n, Core_n), thread_num(t_num),
	in_row(in_r), in_column(in_c),active(new_active),pad(p),
	dCore_total_sum(Core_n,Core_n),opt(o),optCore(Core_n,Core_n),optb(((in_r - Core_n + 2 * p) / st + 1)* ((in_c - Core_n + 2 * p) / st + 1)),
	b_final(((in_r - Core_n + 2 * p) / st + 1)* ((in_c - Core_n + 2 * p) / st + 1)),
	db_total_sum(((in_r - Core_n + 2 * p) / st + 1)* ((in_c - Core_n + 2 * p) / st + 1)),
	bias(bi)
{
	t = ENABLE;
	in_row_afterpad = in_r + 2 * p;
	in_column_afterpad = in_c + 2 * p;
	out_back_row = in_row_afterpad + Core_n - 1;
	out_back_column = in_column_afterpad + Core_n - 1;
	out_row = (in_r-Core_n+2*p)/st+1;
	out_column = (in_c - Core_n+2*p) / st + 1;
	if (bi == YesBias)
	{
		b.Init(out_row * out_column);
		VectorInit(db, t_num, out_row * out_column);
		VectorInit(db_sum, t_num, out_row * out_column);
	}
	else if(bi==NoBias)
	{
		b.Init(1);
		VectorInit(db, t_num, 1);
		VectorInit(db_sum, t_num, 1);
	}
	VectorInit(x_afterpad, t_num, (in_r+2*p)*(in_c+2*p));
	VectorInit(x, t_num, in_r*in_c);
	VectorInit(z, t_num, out_row * out_column);
	VectorInit(h, t_num, out_row * out_column);
	VectorInit(h_back, t_num, out_back_row*out_back_column);
	
	MatrixInit(dCore, t_num, Core_n, Core_n);
	MatrixInit(dCore_sum, t_num, Core_n, Core_n);
	double range = 0;
	if (new_active == RElU||new_active==softmax|| new_active == RElUV2 || new_active == LogRElU)
		range = sqrt((double)2 / (Core_n*Core_n));
	else if (new_active == sigmoid||new_active==Liner||new_active==Tanh)
		range = sqrt((double)2 / (Core_n*Core_n+Core_n*Core_n ));
	Core.ran(range,ra);
	T(Core, Core_T);
};
void CNN2DLayer::Init(int Core_n, int in_r, int in_c, int st, int p, void(*new_active)(Vector&, Vector&), Bias bi, const int t_num, OptimizerChoose o, RandomNum& ra)
	
{
	Core_nn = Core_n; step = st;
	Core.Init(Core_n, Core_n); Core_T.Init(Core_n, Core_n); Core_final.Init(Core_n, Core_n); thread_num = t_num;
	in_row = in_r; in_column = in_c; active = new_active; pad = p;
	dCore_total_sum.Init(Core_n, Core_n); opt = o; optCore.Init(Core_n, Core_n); optb.Init(((in_r - Core_n + 2 * p) / st + 1) * ((in_c - Core_n + 2 * p) / st + 1));
	b_final.Init(((in_r - Core_n + 2 * p) / st + 1) * ((in_c - Core_n + 2 * p) / st + 1));
	db_total_sum.Init(((in_r - Core_n + 2 * p) / st + 1) * ((in_c - Core_n + 2 * p) / st + 1));
	bias = bi;
	t = ENABLE;
	in_row_afterpad = in_r + 2 * p;
	in_column_afterpad = in_c + 2 * p;
	out_back_row = in_row_afterpad + Core_n - 1;
	out_back_column = in_column_afterpad + Core_n - 1;
	out_row = (in_r - Core_n + 2 * p) / st + 1;
	out_column = (in_c - Core_n + 2 * p) / st + 1;
	if (bi == YesBias)
	{
		b.Init(out_row * out_column);
		VectorInit(db, t_num, out_row * out_column);
		VectorInit(db_sum, t_num, out_row * out_column);
	}
	else if(bi==NoBias)
	{
		b.Init(1);
		VectorInit(db, t_num, 1);
		VectorInit(db_sum, t_num, 1);
	}
	VectorInit(x_afterpad, t_num, (in_r + 2 * p) * (in_c + 2 * p));
	VectorInit(x, t_num, in_r * in_c);
	VectorInit(z, t_num, out_row * out_column);
	VectorInit(h, t_num, out_row * out_column);
	VectorInit(h_back, t_num, out_back_row * out_back_column);

	MatrixInit(dCore, t_num, Core_n, Core_n);
	MatrixInit(dCore_sum, t_num, Core_n, Core_n);
	double range = 0;
	if (new_active == RElU||new_active==softmax|| new_active == RElUV2 || new_active == LogRElU)
		range = sqrt((double)2 / (Core_n*Core_n));
	else if (new_active == sigmoid||new_active==Liner||new_active==Tanh)
		range = sqrt((double)2 / (Core_n*Core_n+Core_n*Core_n ));
	Core.ran(range, ra);
	T(Core, Core_T);
};
void CNN2DLayer::set_Core(double* set)
{
	if (t == ENABLE)
		return;
	Core.clear();
	Core_final.clear();
	memcpy(Core.mat, set , Core_nn * Core_nn * sizeof(double));
	memcpy(Core_final.mat, set , sizeof(double) * Core_nn * Core_nn);
	T(Core, Core_T);
}
void CNN2DLayer::Save()
{
	if (t == DISABLE)
		return;
	if (bias == YesBias)b_final = b;
	Core_final = Core;
}
void CNN2DLayer::change(double lr)
{
	dCore_total_sum.clear();
	db_total_sum.clear();
	for (int i = 0; i < thread_num; i++)
	{
		NoNan(dCore_sum[i]);
		dCore_total_sum += dCore_sum[i];
		dCore_sum[i].clear();
		if (bias == YesBias)
		{
			NoNan(db_sum[i]);
			db_total_sum += db_sum[i];
			db_sum[i].clear();
		}
	}
	ClipByNorm(dCore_total_sum, max_grad);
	if (bias != CNNNoBias) ClipByNorm(db_total_sum, max_grad);
	if (opt == Adam)
	{
		optCore.change(dCore_total_sum);
		if (bias != CNNNoBias)optb.change(db_total_sum);
	}
	dCore_total_sum *= lr;
	Core -= dCore_total_sum;
	if (bias != CNNNoBias)
	{
		db_total_sum *= lr;
		b -= db_total_sum;
	}
	T(Core, Core_T);
}
void CNN2DLayer::finish()
{
	delete[]x_afterpad; x_afterpad = new Vector(in_row_afterpad * in_column_afterpad);
	delete[]x; x = new Vector(in_row * in_column);
	delete[]z; z=new Vector(out_column * out_row);
	delete[]h; h=new Vector(out_column * out_row);

	Core_T.del();
	Core.del();
	if (bias != CNNNoBias)
	{
		b.del();
		
		delete[]db; delete[]db_sum;
		db = nullptr; db_sum = nullptr;
	}
	db_total_sum.del();
	delete[]dCore; delete[]h_back; delete[]dCore_sum;
	dCore = nullptr; h_back = nullptr; dCore_sum = nullptr;
	
	finishflag = true;

}
void CNN2DLayer::all_clear()
{
	for (int i = 0; i < thread_num; i++)
	{
		dCore[i].clear();
		dCore_sum[i].clear();
		if (bias != CNNNoBias)
		{
			db[i].clear();
			db_sum[i].clear();
		}
	}

}
void CNN2DLayer::clear()
{
	for (int i = 0; i < thread_num; i++)
	{
		dCore_sum[i].clear();
		if (bias != CNNNoBias)db_sum[i].clear();
	}
}
Vector& CNN2DLayer::back_x( const int t_num)
{
	h_back[t_num].clear();
	for (int out_i = 0; out_i < out_row; out_i++)
	{
		const int back_i = out_i * step + Core_nn - 1;
		for (int out_ii = 0; out_ii < out_column; out_ii++)
		{
			const int back_ii = out_ii * step + Core_nn - 1;
			h_back[t_num].vec[back_i * out_back_column + back_ii] = z[t_num].vec[out_i * out_column + out_ii];
		}
	}
	x_afterpad[t_num].clear();
	for (int i = 0; i < in_row_afterpad; i++)
	{
		for (int ii = 0; ii < in_column_afterpad; ii++)
		{
			for (int iii = 0; iii < Core_nn; iii++)
			{
				for (int iiii = 0; iiii < Core_nn; iiii++)
				{
					x_afterpad[t_num].vec[i * in_column_afterpad + ii] += h_back[t_num].vec[(i + iii) * out_back_column + ii + iiii] * Core_T.mat[iii*Core_nn+iiii];
				}
			}
		}
	}
	if(pad!=0)
	{
		for (int i = pad; i < in_row_afterpad - pad; i++)
		{
			memcpy(&x[t_num].vec[(i - pad) * in_column], &x_afterpad[t_num].vec[i * in_column_afterpad + pad], sizeof(double) * in_column);
		}
	}
	else
	{
		x[t_num] = x_afterpad[t_num];
	}
	return x[t_num];
}
void CNN2DLayer::Core_to_CoreT()
{
	T(Core, Core_T);
}
void CNN2DLayer::add_change(const int t_num, const int len)
{
	dCore[t_num] /= len;
	NoNan(dCore[t_num]);
	dCore_sum[t_num] += dCore[t_num];
	if (bias != CNNNoBias)
	{
		db[t_num] /= len;
		NoNan(db[t_num]);
		db_sum[t_num] += db[t_num];
	}
}
void CNN2DLayer::train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num)
{
	if (t == DISABLE)
		return;
		if (active == RElU)
		{
			for (int i = 0; i < h[t_num].len; i++)
				z[t_num].vec[i] = h[t_num].vec[i] > 0 ? next_x.vec[i] : 0;
		}
		else if (active == RElUV2)
		{
			for (int i = 0; i < h[t_num].len; i++)
				z[t_num].vec[i] = h[t_num].vec[i] > 0 ? next_x.vec[i] : 0.01 * next_x.vec[i];
		}
		else if (active == sigmoid)
		{
			for (int i = 0; i < h[t_num].len; i++)
				z[t_num].vec[i] = h[t_num].vec[i] * (1 - h[t_num].vec[i]) * next_x.vec[i];
		}
		else if (active == Tanh)
		{
			for (int i = 0; i < h[t_num].len; i++)
				z[t_num].vec[i] = (1 - h[t_num].vec[i] * h[t_num].vec[i]) * next_x.vec[i];
		}
		else if (active == LogRElU)
		{
			for (int i = 0; i < h[t_num].len; i++)
				z[t_num].vec[i] = h[t_num].vec[i] > 0 ? next_x.vec[i] : next_x.vec[i] / (1.0 - z[t_num].vec[i]);
		}
		else if (active == Liner)
		{
			z[t_num] = next_x;
		}
	if (bias == YesBias)db[t_num] = z[t_num];
	else if(bias == NoBias)db[t_num].vec[0] = sum(z[t_num]);
	dCore[t_num].clear();
	for (int out_i = 0; out_i < out_row; out_i++)
	{
		const int in_i = out_i * step;
		for (int out_ii = 0; out_ii < out_column; out_ii++)
		{
			const int in_ii = out_ii * step;
			for (int iii = 0; iii < Core_nn; iii++)
			{
				for (int iiii = 0; iiii < Core_nn; iiii++)
				{
					dCore[t_num].mat[iii * Core_nn + iiii] += x_afterpad[t_num].vec[(in_i + iii) * in_column_afterpad + in_ii + iiii] * z[t_num].vec[out_i * out_column + out_ii] / out_row / out_column;
				}
			}
		}
	}
	if (lamda != 0)
	{
		tmp.row = Core_nn;
		tmp.column = Core_nn;
		tmp = Core;
		tmp*= lamda;
		dCore[t_num] += tmp;
	}
}
void CNN2DLayer::forward(Vector& last_h, int t_num)
{
	Matrix* Core_chose = &Core;
	Vector* b_chose = &b;
	if (finishflag)
	{
		t_num = 0;
		Core_chose = &Core_final;
		b_chose = &b_final;
	}
	//vector_in[t_num].clear();
	x[t_num] = last_h;
	x_afterpad[t_num].clear();
	if (pad == 0)
		x_afterpad[t_num] = last_h;
	else
	{
		for (int i = pad; i < in_row_afterpad - pad; i++)
		{
			memcpy(&x_afterpad[t_num].vec[i * in_column_afterpad + pad], &x[t_num].vec[(i - pad) * in_column], sizeof(double) * in_column);
		}
	}
	z[t_num].clear();
	for (int out_i = 0; out_i < out_row; out_i++)
	{
		const int in_i = out_i * step;
		for (int out_ii = 0; out_ii < out_column; out_ii++)
		{
			const int in_ii = out_ii * step;
			for (int iii = 0; iii < Core_nn; iii++)
			{
				for (int iiii = 0; iiii < Core_nn; iiii++)
				{
					z[t_num].vec[out_i * out_column + out_ii] += x_afterpad[t_num].vec[(in_i + iii) * in_column_afterpad + in_ii + iiii] * (*Core_chose).mat[iii * Core_nn + iiii];
				}
			}
		}
	}
	if (bias == YesBias)z[t_num] += *b_chose;
	else if (bias == NoBias)z[t_num] += b_chose->vec[0];
	active(h[t_num], z[t_num]);
}
void CNN2DLayer::SaveCsv(ofstream& file)
{

	for (int i = 0; i < Core_nn; i++)
	{
		for (int ii = 0; ii < Core_nn; ii++)
		{
			file << Core_final.mat[i * Core_nn + ii] << ",";
		}
	}
	file << "\n";
	if (bias == YesBias)
	{
		for (int i = 0; i < out_row * out_column; i++)
			file << b_final.vec[i] << ",";
		file << "\n";
	}
}
void CNN2DLayer::ReadCsv(ifstream& file)
{
	string read;
	getline(file, read);
	stringstream readline(read);
	for (int i = 0; i < Core_nn; i++)
	{
		for (int ii = 0; ii < Core_nn; ii++)
		{
			getline(readline, read, ',');
			Core.mat[i * Core_nn + ii] = stod(read);
		}
	}

	if (bias == YesBias)
	{
		getline(file, read);
		readline.clear();
		readline.str(read);
		for (int i = 0; i < out_row * out_column; i++)
		{
			getline(readline, read, ',');
			b.vec[i] = stod(read);
		}
	}
	T(Core, Core_T);
}
void CNN2DLayer::Pad(int t_num)
{
	x_afterpad[t_num].clear();
	for (int i = pad; i < in_row_afterpad - pad; i++)
	{
		memcpy(&x_afterpad[t_num].vec[i * in_column_afterpad + pad], &x[t_num].vec[(i - pad) * in_column], sizeof(double) * in_column);
	}
}

CNN3DLayer::CNN3DLayer(int Core_n, int in_r, int in_c, int in_chan, int out_chan, int st, int p, void(*new_active)(Vector&, Vector&), Bias bi,const int t_num, OptimizerChoose o, RandomNum& ra) :
	Core_nn(Core_n), step(st),
	thread_num(t_num),
	in_row(in_r), in_column(in_c), active(new_active), pad(p),
	opt(o),
	in_channel(in_chan), out_channel(out_chan),
	bias(bi)
{
	in_row_afterpad = in_r + 2 * p;
	in_column_afterpad = in_c + 2 * p;
	out_back_row = in_row_afterpad + Core_n - 1;
	out_back_column = in_column_afterpad + Core_n - 1;
	out_row = (in_r - Core_n + 2 * p) / st + 1;
	out_column = (in_c - Core_n + 2 * p) / st + 1;
	if (bias == YesBias)
	{
		b.Init(out_row * out_column * out_chan);
		b_final.Init(out_row * out_column * out_chan);
		db_total_sum.Init(out_row * out_column * out_chan);
		VectorInit(db, t_num, out_row * out_column * out_chan);
		VectorInit(db_sum, t_num, out_row * out_column * out_chan);
		optb.Init(out_row * out_column * out_chan);
	}
	else if(bias==NoBias)
	{
		b.Init(out_chan);
		b_final.Init(out_chan);
		db_total_sum.Init(out_chan);
		VectorInit(db, t_num,out_chan);
		VectorInit(db_sum, t_num,out_chan);
		optb.Init(out_chan);
	}
	VectorInit(x_afterpad, t_num, (in_r + 2 * p) * (in_c + 2 * p) * in_chan);
	VectorInit(x, t_num, in_r * in_c * in_chan);
	VectorInit(z, t_num, out_row * out_column * out_chan);
	VectorInit(h, t_num, out_row * out_column * out_chan);
	VectorInit(h_back, t_num, out_back_row * out_back_column * out_chan);
	
	dCore_total_sum = new Matrix * [out_chan];
	Core = new Matrix * [out_chan];
	Core_T = new Matrix * [out_chan];
	Core_final = new Matrix * [out_chan];
	optCore = new AdamMatrix * [out_chan];
	double range = 0;
	if (new_active == RElU||new_active==softmax|| new_active == RElUV2 || new_active == LogRElU)
		range = sqrt((double)2 / (Core_n*Core_n*in_chan));
	else if (new_active == sigmoid||new_active==Liner||new_active==Tanh)
		range = sqrt((double)2 / (Core_n*Core_n*in_chan+Core_n*Core_n*out_chan ));
	for (int i = 0; i < out_chan; i++)
	{
		optCore[i] = new AdamMatrix[in_chan];
		MatrixInit(dCore_total_sum[i], in_chan, Core_n, Core_n);
		MatrixInit(Core[i], in_chan, Core_n, Core_n);
		MatrixInit(Core_T[i], in_chan, Core_n, Core_n);
		MatrixInit(Core_final[i], in_chan, Core_n, Core_n);

		for (int ii = 0; ii < in_chan; ii++)
		{
			optCore[i][ii].Init(Core_n, Core_n);
			Core[i][ii].ran(range,ra);
			T(Core[i][ii], Core_T[i][ii]);
		}
	}
	dCore = new Matrix * *[t_num];
	dCore_sum = new Matrix * *[t_num];
	for (int j = 0; j < t_num; j++)
	{
		dCore[j] = new Matrix * [out_chan];
		dCore_sum[j] = new Matrix * [out_chan];
		for (int i = 0; i < out_chan; i++)
		{
			MatrixInit(dCore[j][i], in_chan, Core_n, Core_n);
			MatrixInit(dCore_sum[j][i], in_chan, Core_n, Core_n);
		}
	}


}
void CNN3DLayer::Save()
{
	for (int j = 0; j < out_channel; j++)
	{
		for (int ii = 0; ii < in_channel; ii++)
		{
			Core_final[j][ii] = Core[j][ii];
		}
	}
	if(bias!=CNNNoBias)b_final = b;
}
void CNN3DLayer::Core_to_CoreT()
{
	for (int i = 0; i < out_channel; i++)
	{
		for (int ii = 0; ii < in_channel; ii++)
			T(Core[i][ii], Core_T[i][ii]);
	}
}
void CNN3DLayer::add_change(const int t_num, const int len)
{
	for (int i = 0; i < out_channel; i++)
	{
		for (int ii = 0; ii < in_channel; ii++)
		{
			NoNan(dCore[t_num][i][ii]);
			dCore[t_num][i][ii] /= (double)len;
			dCore_sum[t_num][i][ii] += dCore[t_num][i][ii];
		}
	}
	if (bias != CNNNoBias)
	{
		db[t_num] /= (double)len;
		NoNan(db[t_num]);
		db_sum[t_num] += db[t_num];
	}
}
void CNN3DLayer::change(double lr)
{
	for (int i = 0; i < out_channel; i++)
	{
		for (int ii = 0; ii < in_channel; ii++)
		{
			dCore_total_sum[i][ii].clear();
			for (int iii = 0; iii < thread_num; iii++)
			{
				dCore_total_sum[i][ii] += dCore_sum[iii][i][ii];
				dCore_sum[iii][i][ii].clear();
			}
			ClipByNorm(dCore_total_sum[i][ii], max_grad);
			if (opt == Adam)
				optCore[i][ii].change(dCore_total_sum[i][ii]);
			dCore_total_sum[i][ii] *= lr;
			Core[i][ii] -= dCore_total_sum[i][ii];
			T(Core[i][ii], Core_T[i][ii]);
		}
	}
	
	if (bias != CNNNoBias)
	{
		for (int i = 0; i < thread_num; i++)
		{
			db_total_sum += db_sum[i];
			db_sum[i].clear();
		}
		ClipByNorm(db_total_sum, max_grad);
		if (opt == Adam)
			optb.change(db_total_sum);
		db_total_sum *= lr;
		b -= db_total_sum;
		db_total_sum.clear();
	}
}
void CNN3DLayer::finish()
{
	for (int ii = 0; ii < thread_num; ii++)
	{
		for (int i = 0; i < out_channel; i++)
		{
			delete[]dCore[ii][i];  delete[]dCore_sum[ii][i];
			dCore[ii][i] = nullptr;  dCore_sum[ii][i] = nullptr;

		}
		delete[]dCore[ii]; delete[]dCore_sum[ii]; 
		dCore[ii] = nullptr; dCore_sum[ii] = nullptr;
	}
	delete[]dCore; delete[]dCore_sum;
	dCore = nullptr; dCore_sum = nullptr;

	for (int i = 0; i < out_channel; i++)
	{
		delete[]Core[i]; delete[]Core_T[i];
		Core[i] = nullptr; Core_T[i] = nullptr;
	}
	delete[]Core; delete[]Core_T;
	Core = nullptr; Core_T = nullptr;
	if (bias != CNNNoBias)
	{
		delete[]db; delete[]db_sum; delete[]h_back;
		db = nullptr; db_sum = nullptr; h_back = nullptr;
		b.del();

		db_total_sum.del();
	}
	delete[]h; h = new Vector(out_row * out_column * out_channel);
	delete[]x_afterpad; x_afterpad = new Vector(in_row_afterpad * in_column_afterpad * in_channel);
	delete[]x; x = new Vector(in_row * in_column*in_channel);
	delete[]z;z= new Vector(out_row * out_column * out_channel);
	finishflag = true;
}
void CNN3DLayer::all_clear()
{
	for (int ii = 0; ii < thread_num; ii++)
	{
		for (int j = 0; j < in_channel; j++)
		{
			for (int i = 0; i < out_channel; i++)
			{
				dCore[ii][i][j].clear();
				dCore_sum[ii][i][j].clear();
			}
		}
		if (bias != CNNNoBias)
		{
			db[ii].clear();
			db_sum[ii].clear();
		}

	}
}
void CNN3DLayer::clear()
{
	for (int ii = 0; ii < thread_num; ii++)
	{
		for (int j = 0; j < in_channel; j++)
		{
			for (int i = 0; i < out_channel; i++)
			{
				dCore_sum[ii][i][j].clear();
			}
		}
		if (bias != CNNNoBias)db_sum[ii].clear();
	}
}
Vector& CNN3DLayer::back_x(const int t_num)
{
	h_back[t_num].clear();
	x_afterpad[t_num].clear();
	x[t_num].clear();

	for (int j = 0; j < out_channel; j++) {
		// ʹ�þ�ȷ������ӳ�䣬�����������µġ�����(Dilated)���ݶȴ���
		for (int i_out = 0; i_out < out_row; i_out++) {
			for (int ii_out = 0; ii_out < out_column; ii_out++) {
				int i = i_out * step + Core_nn - 1;
				int ii = ii_out * step + Core_nn - 1;
				h_back[t_num].vec[i * out_back_column + ii + j * out_back_column * out_back_row] =
					z[t_num].vec[i_out * out_column + ii_out + j * out_column * out_row];
			}
		}

		for (int k = 0; k < in_channel; k++) {
			// ע�⣡ת�þ���������ı���������Զ��?1 (i++ ������ i+=step)
			for (int i = 0; i < in_row_afterpad; i++) {
				for (int ii = 0; ii < in_column_afterpad; ii++) {
					for (int iii = 0; iii < Core_nn; iii++) {
						for (int iiii = 0; iiii < Core_nn; iiii++) {
							x_afterpad[t_num].vec[i * in_column_afterpad + ii + k * in_column_afterpad * in_row_afterpad] +=
								h_back[t_num].vec[(i + iii) * out_back_column + ii + iiii + j * out_back_column * out_back_row] * Core_T[j][k].mat[iii * Core_nn + iiii];
						}
					}
				}
			}
		}
	}
	// ������ǰ�����ݿٳ���
	for (int ii = 0; ii < in_channel; ii++) {
		for (int i = pad; i < in_row_afterpad - pad; i++) {
			for (int k_idx = pad; k_idx < in_column_afterpad - pad; k_idx++) {
				x[t_num].vec[(i - pad) * in_column + ii * in_column * in_row + k_idx - pad] =
					x_afterpad[t_num].vec[i * in_column_afterpad + ii * in_column_afterpad * in_row_afterpad + k_idx];
			}
		}
	}
	return x[t_num];
}
void CNN3DLayer::train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num)
{
	//memset(vector_out[t_num].vec, 0, sizeof(double) * vector_out[t_num].len);
		if (active == RElU)
		{
			for (int i = 0; i < h[t_num].len; i++)
				z[t_num].vec[i] = h[t_num].vec[i] > 0 ? next_x.vec[i] : 0;
		}
		else if (active == RElUV2)
		{
			for (int i = 0; i < h[t_num].len; i++)
				z[t_num].vec[i] = h[t_num].vec[i] > 0 ? next_x.vec[i] : 0.01 * next_x.vec[i];
		}
		else if (active == sigmoid)
		{
			for (int i = 0; i < h[t_num].len; i++)
				z[t_num].vec[i] = h[t_num].vec[i] * (1 - h[t_num].vec[i]) * next_x.vec[i];
		}
		else if (active == Tanh)
		{
			for (int i = 0; i < h[t_num].len; i++)
				z[t_num].vec[i] = (1 - h[t_num].vec[i] * h[t_num].vec[i]) * next_x.vec[i];
		}
		else if (active == LogRElU)
		{
			for (int i = 0; i < h[t_num].len; i++)
				z[t_num].vec[i] = h[t_num].vec[i] > 0 ? next_x.vec[i] : next_x.vec[i] / (1.0 - z[t_num].vec[i]);
		}
		else if (active == Liner)
		{
			z[t_num] = next_x;
		}
	if (bias == YesBias)db[t_num] = z[t_num];
	else if (bias == NoBias)
	{
		for (int i = 0; i < out_channel; i++)
		{
			db[t_num].vec[i] = sum(z[t_num], i * out_row * out_column, (i + 1) * out_row * out_column);
		}
	}
	for (int j = 0; j < out_channel; j++)
	{
		for (int k = 0; k < in_channel; k++)
		{
			dCore[t_num][j][k].clear();
			for (int out_i = 0; out_i < out_row; out_i++)
			{
				const int in_i = out_i * step;
				for (int out_ii = 0; out_ii < out_column; out_ii++)
				{
					const int in_ii = out_ii * step;
					for (int iii = 0; iii < Core_nn; iii++)
					{
						for (int iiii = 0; iiii < Core_nn; iiii++)
						{
							dCore[t_num][j][k].mat[iii * Core_nn + iiii] += x_afterpad[t_num].vec[(in_i + iii) * in_column_afterpad + in_ii + iiii + k * in_column_afterpad * in_row_afterpad] * z[t_num].vec[out_i * out_column + out_ii + j * out_column * out_row];
						}
					}
				}
			}
			if (lamda != 0)
			{
				tmp.clear();
				tmp.row = Core_nn;
				tmp.column = Core_nn;
				tmp = Core[j][k];
				tmp *= lamda;
				dCore[t_num][j][k] += tmp;
			}
		}
	}
}
void CNN3DLayer::forward(Vector& last_h, int t_num)
{
	Matrix*** Core_chose = &Core;
	Vector* b_chose=&b;
	if (finishflag)
	{
		t_num = 0;
		Core_chose = &Core_final;
		b_chose = &b_final;
	}
	
	if (pad == 0)
		x_afterpad[t_num] = last_h;
	else
	{
		x[t_num] = last_h;
		x_afterpad[t_num].clear();
		for (int ii = 0; ii < in_channel; ii++)
		{
			for (int i = pad; i < in_row_afterpad - pad; i++)
			{
				memcpy(&x_afterpad[t_num].vec[i * in_column_afterpad + pad + ii * in_column_afterpad * in_row_afterpad], &x[t_num].vec[(i - pad) * in_column + ii * in_column * in_row], sizeof(double) * in_column);
			}
		}
	}
	z[t_num].clear();
	for (int j = 0; j < out_channel; j++) {
		// ʹ�� i_out �� ii_out �������Ԫ�أ�i �� ii ��Ϊ��������ƫ����
		for (int i_out = 0; i_out < out_row; i_out++) {
			int i = i_out * step;
			for (int ii_out = 0; ii_out < out_column; ii_out++) {
				int ii = ii_out * step;
				for (int k = 0; k < in_channel; k++) {
					for (int iii = 0; iii < Core_nn; iii++) {
						for (int iiii = 0; iiii < Core_nn; iiii++) {
							z[t_num].vec[i_out * out_column + ii_out + j * out_column * out_row] +=
								x_afterpad[t_num].vec[(i + iii) * in_column_afterpad + ii + iiii + k * in_column_afterpad * in_row_afterpad] * (*Core_chose)[j][k].mat[iii * Core_nn + iiii];
						}
					}
				}
				if (bias == NoBias) z[t_num].vec[i_out * out_column + ii_out + j * out_column * out_row] += b_chose->vec[j];
			}
		}
	}
	if (bias == YesBias)z[t_num] += *b_chose;
	active(h[t_num], z[t_num]);
}
void CNN3DLayer::SaveCsv(ofstream& file)
{
	for (int j = 0; j < out_channel; j++)
	{
		for (int jj = 0; jj < in_channel; jj++)
		{
			for (int i = 0; i < Core_nn; i++)
			{
				for (int ii = 0; ii < Core_nn; ii++)
				{
					file << Core_final[j][jj].mat[i * Core_nn + ii] << ",";
				}
			}
		}
	}
	file << "\n";
	if (bias == YesBias)
	{
		for (int i = 0; i < out_row * out_column * out_channel; i++)
			file << b_final.vec[i] << ",";
		file << "\n";
	}
	else if (bias == NoBias)
	{
		for (int i = 0; i < out_channel; i++)
			file << b_final.vec[i] << ",";
		file << "\n";
	}
}
void CNN3DLayer::ReadCsv(ifstream& file)
{
	string read;
	getline(file, read);
	stringstream readline(read);
	for (int j = 0; j < out_channel; j++)
	{
		for (int jj = 0; jj < in_channel; jj++)
		{
			for (int i = 0; i < Core_nn; i++)
			{
				for (int ii = 0; ii < Core_nn; ii++)
				{
					getline(readline, read, ',');
					Core[j][jj].mat[i * Core_nn + ii] = stod(read);
				}
			}
		}
	}

	if (bias == YesBias)
	{
		getline(file, read);
		readline.clear();
		readline.str(read);
		for (int i = 0; i < out_row * out_column * out_channel; i++)
		{
			getline(readline, read, ',');
			b.vec[i] = stod(read);
		}
	}
	else if (bias == NoBias)
	{
		getline(file, read);
		readline.clear();
		readline.str(read);
		for (int i = 0; i <out_channel; i++)
		{
			getline(readline, read, ',');
			b.vec[i] = stod(read);
		}
	}
	Core_to_CoreT();
}
void CNN3DLayer::Pad(int t_num)
{
	x_afterpad[t_num].clear();
	for (int ii = 0; ii < in_channel; ii++)
	{
		for (int i = pad; i < in_row_afterpad - pad; i++)
		{
			memcpy(&x_afterpad[t_num].vec[i * in_column_afterpad + pad + ii * in_column_afterpad * in_row_afterpad], &x[t_num].vec[(i - pad) * in_column + ii * in_column * in_row], sizeof(double) * in_column);
		}
	}
}

RevolveCNN3DLayer::RevolveCNN3DLayer(int Core_n, int in_r, int in_c, int in_chan, int out_chan, int st, int p, void(*new_active)(Vector&, Vector&), Bias bi, const int t_num, OptimizerChoose o, RandomNum& ra) :
	Core_nn(Core_n), step(st),
	thread_num(t_num),
	in_row(in_r), in_column(in_c), active(new_active), pad(p),
	opt(o),
	in_channel(in_chan), out_channel(out_chan),
	bias(bi),
	cnn(Core_n, in_r, in_c, in_chan*4, out_chan, st, p, new_active, bi, t_num, o, ra)
{
	VectorInit(x, t_num, in_r * in_c * in_chan);
}
Vector& RevolveCNN3DLayer::back_x(const int t_num)
{
	Vector cnn_back = cnn.back_x(t_num);
	x[t_num].clear();

	int channel_size = in_row * in_column;
	Vector tmpc(channel_size);

	for (int j = 0; j < in_channel; j++)
	{
		for (int i = 0; i < 4; i++)
		{
			memcpy(tmpc.vec, cnn_back.vec + j * 4 * channel_size + i * channel_size, sizeof(double) * channel_size);

			for (int r = 0; r < i; r++)
			{
				revolveCCW(tmpc, in_row, in_column);
			}
			for (int k = 0; k < channel_size; k++)
			{
				x[t_num].vec[j * channel_size + k] += tmpc.vec[k];
			}
		}
	}

	return x[t_num];
}
void RevolveCNN3DLayer::train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num)
{
	cnn.train(next_x, tmp, lamda, t_num);
}
void RevolveCNN3DLayer::forward(Vector& last_h, int t_num)
{
	x[t_num] = last_h;
	Vector tmp(in_row * in_column * in_channel * 4);
	Vector tmpc(in_row * in_column);
	for (int j = 0; j < in_channel; j++)
	{
		memcpy(tmpc.vec, x[t_num].vec + j * in_row * in_column, sizeof(double) * in_row * in_column);
		for (int i = 0; i < 4; i++)
		{
			memcpy(tmp.vec+i*in_row*in_column+j*in_row*in_column*4, tmpc.vec, sizeof(double) * in_row * in_column);
			revolveCW(tmpc, in_row, in_column);
		}
	}
	cnn.forward(tmp, t_num);
}


SepCNN3DLayer::SepCNN3DLayer(int Core_n, int in_r, int in_c, int in_chan, int out_chan,
	int st, int p, void(*new_active)(Vector&, Vector&), Bias bi,
	int t_num, OptimizerChoose o, RandomNum& ra) :
	Core_n(Core_n), in_row(in_r), in_col(in_c), in_chan(in_chan), out_chan(out_chan),
	step(st), pad(p), active(new_active), bias(bi), thread_num(t_num), opt(o),
	conv1x1(1, in_r, in_c, in_chan, out_chan, 1, 0, new_active, bi, t_num, o, ra)
{
	// Allocate per-channel convs (same params as CNN3DLayer, one per output channel)
	conv_dw = new CNN3DLayer*[out_chan];
	for (int i = 0; i < out_chan; i++)
	{
		conv_dw[i] = new CNN3DLayer(Core_n, in_r, in_c, 1, 1, st, p, new_active, bi, t_num, o, ra);
	}

	// Compute output spatial dimensions
	out_row = (in_r - Core_n + 2 * p) / st + 1;
	out_col = (in_c - Core_n + 2 * p) / st + 1;

	VectorInit(h, t_num, out_chan * out_row * out_col);
	VectorInit(x, t_num, in_chan * in_row * in_col);
}

void SepCNN3DLayer::forward(Vector& last_h, int t_num)
{
	x[t_num] = last_h;

	// 1. 1x1 conv: in_chan -> out_chan, spatial unchanged
	conv1x1.forward(last_h, t_num);

	// 2. Split 1x1 output and forward each per-channel conv
	Vector& f1x1 = conv1x1.forward_h(t_num);
	double* ptmp = f1x1.vec;
	for (int i = 0; i < out_chan; i++)
	{
		Vector tt(in_row * in_col);
		memcpy(tt.vec, ptmp, sizeof(double) * tt.len);
		ptmp += tt.len;
		conv_dw[i]->forward(tt, t_num);
	}

	// 3. Merge per-channel outputs into h[t_num]
	double* ph = h[t_num].vec;
	for (int i = 0; i < out_chan; i++)
	{
		Vector& dw_out = conv_dw[i]->forward_h(t_num);
		memcpy(ph, dw_out.vec, sizeof(double) * dw_out.len);
		ph += dw_out.len;
	}
}

void SepCNN3DLayer::train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num)
{
	// next_x is gradient from next layer, size = out_chan * out_row * out_col

	// 1. Split gradient and train each per-channel conv
	double* pnext = next_x.vec;
	for (int i = 0; i < out_chan; i++)
	{
		Vector tt(out_row * out_col);
		memcpy(tt.vec, pnext, sizeof(double) * tt.len);
		pnext += tt.len;
		conv_dw[i]->train(tt, tmp, lamda, t_num);
	}

	// 2. Merge per-channel back_x gradients and train 1x1 conv
	Vector merged(out_chan * in_row * in_col);
	double* pmerged = merged.vec;
	for (int i = 0; i < out_chan; i++)
	{
		Vector& dw_back = conv_dw[i]->back_x(t_num);
		memcpy(pmerged, dw_back.vec, sizeof(double) * dw_back.len);
		pmerged += dw_back.len;
	}
	conv1x1.train(merged, tmp, lamda, t_num);

	// 3. Store back-propagated gradient in x[t_num] for back_x()
	x[t_num] = conv1x1.back_x(t_num);
}

void SepCNN3DLayer::clear()
{
	conv1x1.clear();
	for (int i = 0; i < out_chan; i++)
		conv_dw[i]->clear();
}

void SepCNN3DLayer::finish()
{
	conv1x1.finish();
	for (int i = 0; i < out_chan; i++)
		conv_dw[i]->finish();
	finishflag = true;
}

void SepCNN3DLayer::change(double lr)
{
	conv1x1.change(lr);
	for (int i = 0; i < out_chan; i++)
		conv_dw[i]->change(lr);
}

void SepCNN3DLayer::add_change(const int t_num, const int len)
{
	conv1x1.add_change(t_num, len);
	for (int i = 0; i < out_chan; i++)
		conv_dw[i]->add_change(t_num, len);
}

void SepCNN3DLayer::Save()
{
	conv1x1.Save();
	for (int i = 0; i < out_chan; i++)
		conv_dw[i]->Save();
}

void SepCNN3DLayer::SaveCsv(ofstream& file)
{
	conv1x1.SaveCsv(file);
	for (int i = 0; i < out_chan; i++)
		conv_dw[i]->SaveCsv(file);
}

void SepCNN3DLayer::ReadCsv(ifstream& file)
{
	conv1x1.ReadCsv(file);
	for (int i = 0; i < out_chan; i++)
		conv_dw[i]->ReadCsv(file);
}


CNN2DRectLayer::CNN2DRectLayer(int k_row, int k_col, int in_r, int in_c, int st, int p, void(*new_active)(Vector&, Vector&), Bias bi, const int t_num, OptimizerChoose o, RandomNum& ra) :
	kernel_row(k_row), kernel_col(k_col), step(st),
	Core(k_row, k_col), Core_T(k_col, k_row), Core_final(k_row, k_col), thread_num(t_num),
	in_row(in_r), in_column(in_c), active(new_active), pad(p),
	dCore_total_sum(k_row, k_col), opt(o), optCore(k_row, k_col), optb(1),
	b_final(1),
	db_total_sum(1),
	bias(bi)
{
	t = ENABLE;
	in_row_afterpad = in_r + 2 * p;
	in_column_afterpad = in_c + 2 * p;
	out_back_row = in_row_afterpad + k_row - 1;
	out_back_column = in_column_afterpad + k_col - 1;
	out_row = (in_r - k_row + 2 * p) / st + 1;
	out_column = (in_c - k_col + 2 * p) / st + 1;
	if (bi == YesBias)
	{
		b.Init(out_row * out_column);
		b_final.Init(out_row * out_column);
		db_total_sum.Init(out_row * out_column);
		optb.Init(out_row * out_column);
		VectorInit(db, t_num, out_row * out_column);
		VectorInit(db_sum, t_num, out_row * out_column);
	}
	else if (bi == NoBias)
	{
		b.Init(1);
		VectorInit(db, t_num, 1);
		VectorInit(db_sum, t_num, 1);
	}
	VectorInit(x_afterpad, t_num, (in_r + 2 * p) * (in_c + 2 * p));
	VectorInit(x, t_num, in_r * in_c);
	VectorInit(z, t_num, out_row * out_column);
	VectorInit(h, t_num, out_row * out_column);
	VectorInit(h_back, t_num, out_back_row * out_back_column);

	MatrixInit(dCore, t_num, k_row, k_col);
	MatrixInit(dCore_sum, t_num, k_row, k_col);
	double range = 0;
	if (new_active == RElU || new_active == softmax || new_active == RElUV2 || new_active == LogRElU)
		range = sqrt((double)2 / (k_row * k_col));
	else if (new_active == sigmoid || new_active == Liner || new_active == Tanh)
		range = sqrt((double)2 / (k_row * k_col + k_row * k_col));
	Core.ran(range, ra);
	T(Core, Core_T);
}

void CNN2DRectLayer::Init(int k_row, int k_col, int in_r, int in_c, int st, int p, void(*new_active)(Vector&, Vector&), Bias bi, const int t_num, OptimizerChoose o, RandomNum& ra)
{
	kernel_row = k_row; kernel_col = k_col; step = st;
	Core.Init(k_row, k_col); Core_T.Init(k_col, k_row); Core_final.Init(k_row, k_col); thread_num = t_num;
	in_row = in_r; in_column = in_c; active = new_active; pad = p;
	dCore_total_sum.Init(k_row, k_col); opt = o; optCore.Init(k_row, k_col); optb.Init(1);
	b_final.Init(1);
	db_total_sum.Init(1);
	bias = bi;
	t = ENABLE;
	in_row_afterpad = in_r + 2 * p;
	in_column_afterpad = in_c + 2 * p;
	out_back_row = in_row_afterpad + k_row - 1;
	out_back_column = in_column_afterpad + k_col - 1;
	out_row = (in_r - k_row + 2 * p) / st + 1;
	out_column = (in_c - k_col + 2 * p) / st + 1;
	if (bi == YesBias)
	{
		b.Init(out_row * out_column);
		b_final.Init(out_row * out_column);
		db_total_sum.Init(out_row * out_column);
		optb.Init(out_row * out_column);
		VectorInit(db, t_num, out_row * out_column);
		VectorInit(db_sum, t_num, out_row * out_column);
	}
	else if (bi == NoBias)
	{
		b.Init(1);
		VectorInit(db, t_num, 1);
		VectorInit(db_sum, t_num, 1);
	}
	VectorInit(x_afterpad, t_num, (in_r + 2 * p) * (in_c + 2 * p));
	VectorInit(x, t_num, in_r * in_c);
	VectorInit(z, t_num, out_row * out_column);
	VectorInit(h, t_num, out_row * out_column);
	VectorInit(h_back, t_num, out_back_row * out_back_column);

	MatrixInit(dCore, t_num, k_row, k_col);
	MatrixInit(dCore_sum, t_num, k_row, k_col);
	double range = 0;
	if (new_active == RElU || new_active == softmax || new_active == RElUV2 || new_active == LogRElU)
		range = sqrt((double)2 / (k_row * k_col));
	else if (new_active == sigmoid || new_active == Liner || new_active == Tanh)
		range = sqrt((double)2 / (k_row * k_col + k_row * k_col));
	Core.ran(range, ra);
	T(Core, Core_T);
}

void CNN2DRectLayer::set_Core(double* set)
{
	if (t == DISABLE)
		return;
	memcpy(Core.mat, set, sizeof(double) * kernel_row * kernel_col);
	Core_to_CoreT();
}

void CNN2DRectLayer::Save()
{
	if (t == DISABLE)
		return;
	Core_final = Core;
	if (bias != CNNNoBias)
		b_final = b;
}

void CNN2DRectLayer::change(double lr)
{
	dCore_total_sum.clear();
	db_total_sum.clear();
	for (int i = 0; i < thread_num; i++)
	{
		NoNan(dCore_sum[i]);
		dCore_total_sum += dCore_sum[i];
		dCore_sum[i].clear();
		if (bias == YesBias)
		{
			NoNan(db_sum[i]);
			db_total_sum += db_sum[i];
			db_sum[i].clear();
		}
		else if (bias == NoBias)
		{
			NoNan(db_sum[i]);
			db_total_sum += db_sum[i];
			db_sum[i].clear();
		}
	}
	ClipByNorm(dCore_total_sum, max_grad);
	if (bias != CNNNoBias) ClipByNorm(db_total_sum, max_grad);
	if (opt == Adam)
	{
		optCore.change(dCore_total_sum);
		if (bias != CNNNoBias)optb.change(db_total_sum);
	}
	dCore_total_sum *= lr;
	Core -= dCore_total_sum;
	if (bias != CNNNoBias)
	{
		db_total_sum *= lr;
		b -= db_total_sum;
	}
	T(Core, Core_T);
}

void CNN2DRectLayer::finish()
{
	delete[]x_afterpad; x_afterpad = new Vector(in_row_afterpad * in_column_afterpad);
	delete[]x; x = new Vector(in_row * in_column);
	delete[]z; z = new Vector(out_column * out_row);
	delete[]h; h = new Vector(out_column * out_row);
	Core_T.del();
	Core.del();
	if (bias != CNNNoBias)
	{
		b.del();
		delete[]db; delete[]db_sum;
		db = nullptr; db_sum = nullptr;
	}
	db_total_sum.del();
	delete[]dCore; delete[]h_back; delete[]dCore_sum;
	dCore = nullptr; h_back = nullptr; dCore_sum = nullptr;
	finishflag = true;
}

void CNN2DRectLayer::all_clear()
{
	for (int i = 0; i < thread_num; i++)
	{
		dCore[i].clear();
		dCore_sum[i].clear();
		if (bias != CNNNoBias)
		{
			db[i].clear();
			db_sum[i].clear();
		}
	}
}

void CNN2DRectLayer::clear()
{
	for (int i = 0; i < thread_num; i++)
	{
		dCore_sum[i].clear();
		if (bias != CNNNoBias)db_sum[i].clear();
	}
}

Vector& CNN2DRectLayer::back_x(const int t_num)
{
	h_back[t_num].clear();
	for (int out_i = 0; out_i < out_row; out_i++)
	{
		const int back_i = out_i * step + kernel_row - 1;
		for (int out_ii = 0; out_ii < out_column; out_ii++)
		{
			const int back_ii = out_ii * step + kernel_col - 1;
			h_back[t_num].vec[back_i * out_back_column + back_ii] = z[t_num].vec[out_i * out_column + out_ii];
		}
	}
	x_afterpad[t_num].clear();
	for (int i = 0; i < in_row_afterpad; i++)
	{
		for (int ii = 0; ii < in_column_afterpad; ii++)
		{
			for (int iii = 0; iii < kernel_row; iii++)
			{
				const int kr = kernel_row - 1 - iii;
				for (int iiii = 0; iiii < kernel_col; iiii++)
				{
					const int kc = kernel_col - 1 - iiii;
					x_afterpad[t_num].vec[i * in_column_afterpad + ii] += h_back[t_num].vec[(i + iii) * out_back_column + ii + iiii] * Core.mat[kr * kernel_col + kc];
				}
			}
		}
	}
	if (pad != 0)
	{
		for (int i = pad; i < in_row_afterpad - pad; i++)
		{
			memcpy(&x[t_num].vec[(i - pad) * in_column], &x_afterpad[t_num].vec[i * in_column_afterpad + pad], sizeof(double) * in_column);
		}
	}
	else
	{
		x[t_num] = x_afterpad[t_num];
	}
	return x[t_num];
}

void CNN2DRectLayer::train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num)
{
	if (t == DISABLE)
		return;
	if (active == RElU)
	{
		for (int i = 0; i < h[t_num].len; i++)
			z[t_num].vec[i] = h[t_num].vec[i] > 0 ? next_x.vec[i] : 0;
	}
	else if (active == RElUV2)
	{
		for (int i = 0; i < h[t_num].len; i++)
			z[t_num].vec[i] = h[t_num].vec[i] > 0 ? next_x.vec[i] : 0.01 * next_x.vec[i];
	}
	else if (active == sigmoid)
	{
		for (int i = 0; i < h[t_num].len; i++)
			z[t_num].vec[i] = h[t_num].vec[i] * (1 - h[t_num].vec[i]) * next_x.vec[i];
	}
	else if (active == Tanh)
	{
		for (int i = 0; i < h[t_num].len; i++)
			z[t_num].vec[i] = (1 - h[t_num].vec[i] * h[t_num].vec[i]) * next_x.vec[i];
	}
	else if (active == LogRElU)
	{
		for (int i = 0; i < h[t_num].len; i++)
			z[t_num].vec[i] = h[t_num].vec[i] > 0 ? next_x.vec[i] : next_x.vec[i] / (1.0 - z[t_num].vec[i]);
	}
	else if (active == Liner)
	{
		z[t_num] = next_x;
	}
	if (bias == YesBias)db[t_num] = z[t_num];
	else if (bias == NoBias)db[t_num].vec[0] = sum(z[t_num]);
	dCore[t_num].clear();
	for (int out_i = 0; out_i < out_row; out_i++)
	{
		const int in_i = out_i * step;
		for (int out_ii = 0; out_ii < out_column; out_ii++)
		{
			const int in_ii = out_ii * step;
			for (int iii = 0; iii < kernel_row; iii++)
			{
				for (int iiii = 0; iiii < kernel_col; iiii++)
				{
					dCore[t_num].mat[iii * kernel_col + iiii] += x_afterpad[t_num].vec[(in_i + iii) * in_column_afterpad + in_ii + iiii] * z[t_num].vec[out_i * out_column + out_ii] / out_row / out_column;
				}
			}
		}
	}
	if (lamda != 0)
	{
		tmp.row = kernel_row;
		tmp.column = kernel_col;
		tmp = Core;
		tmp *= lamda;
		dCore[t_num] += tmp;
	}
}

void CNN2DRectLayer::forward(Vector& last_h, int t_num)
{
	Matrix* Core_chose = &Core;
	Vector* b_chose = &b;
	if (finishflag)
	{
		t_num = 0;
		Core_chose = &Core_final;
		b_chose = &b_final;
	}
	x[t_num] = last_h;
	x_afterpad[t_num].clear();
	if (pad == 0)
		x_afterpad[t_num] = last_h;
	else
	{
		for (int i = pad; i < in_row_afterpad - pad; i++)
		{
			memcpy(&x_afterpad[t_num].vec[i * in_column_afterpad + pad], &x[t_num].vec[(i - pad) * in_column], sizeof(double) * in_column);
		}
	}
	z[t_num].clear();
	for (int out_i = 0; out_i < out_row; out_i++)
	{
		const int in_i = out_i * step;
		for (int out_ii = 0; out_ii < out_column; out_ii++)
		{
			const int in_ii = out_ii * step;
			for (int iii = 0; iii < kernel_row; iii++)
			{
				for (int iiii = 0; iiii < kernel_col; iiii++)
				{
					z[t_num].vec[out_i * out_column + out_ii] += x_afterpad[t_num].vec[(in_i + iii) * in_column_afterpad + in_ii + iiii] * (*Core_chose).mat[iii * kernel_col + iiii];
				}
			}
		}
	}
	if (bias == YesBias)z[t_num] += *b_chose;
	else if (bias == NoBias)z[t_num] += b_chose->vec[0];
	active(h[t_num], z[t_num]);
}

void CNN2DRectLayer::SaveCsv(ofstream& file)
{
	for (int i = 0; i < kernel_row; i++)
	{
		for (int ii = 0; ii < kernel_col; ii++)
		{
			file << Core_final.mat[i * kernel_col + ii] << ",";
		}
	}
	file << "\n";
	if (bias != CNNNoBias)
	{
		if (bias == YesBias)
		{
			for (int i = 0; i < out_row * out_column; i++)
				file << b_final.vec[i] << ",";
		}
		else
		{
			file << b_final.vec[0] << ",";
		}
		file << "\n";
	}
}

void CNN2DRectLayer::ReadCsv(ifstream& file)
{
	string read;
	getline(file, read);
	stringstream readline(read);
	for (int i = 0; i < kernel_row; i++)
	{
		for (int ii = 0; ii < kernel_col; ii++)
		{
			getline(readline, read, ',');
			Core.mat[i * kernel_col + ii] = stod(read);
		}
	}
	// Read bias line if bias exists
	if (bias != CNNNoBias)
	{
		getline(file, read);
		readline.clear();
		readline.str(read);
		if (bias == YesBias)
		{
			for (int i = 0; i < out_row * out_column; i++)
			{
				getline(readline, read, ',');
				b.vec[i] = stod(read);
			}
		}
		else
		{
			getline(readline, read, ',');
			b.vec[0] = stod(read);
		}
	}
	T(Core, Core_T);
}

void CNN2DRectLayer::Pad(int t_num)
{
	x_afterpad[t_num].clear();
	for (int i = pad; i < in_row_afterpad - pad; i++)
	{
		memcpy(&x_afterpad[t_num].vec[i * in_column_afterpad + pad], &x[t_num].vec[(i - pad) * in_column], sizeof(double) * in_column);
	}
}

void CNN2DRectLayer::Core_to_CoreT()
{
	T(Core, Core_T);
}

void CNN2DRectLayer::add_change(const int t_num, const int len)
{
	dCore[t_num] /= len;
	NoNan(dCore[t_num]);
	dCore_sum[t_num] += dCore[t_num];
	if (bias != CNNNoBias)
	{
		db[t_num] /= len;
		NoNan(db[t_num]);
		db_sum[t_num] += db[t_num];
	}
}



SmallCNN3DLayer::SmallCNN3DLayer(int Core_n, int in_r, int in_c, int in_chan, int out_chan, int t,
	int st, int p, void(*new_active)(Vector&, Vector&), Bias bi,
	int t_num, OptimizerChoose o, RandomNum& ra) :
	conv_expand(1, in_r, in_c, in_chan, in_chan * t, 1, 0, new_active, bi, t_num, o, ra),
	in_chan(in_chan), out_chan(out_chan), t(t),
	thread_num(t_num),
	in_row(in_r), in_col(in_c),
	Core_n(Core_n), step(st), pad(p),
	expanded_chan(in_chan * t),
	conv_project(1, (in_r + 2 * p - Core_n) / st + 1, (in_c + 2 * p - Core_n) / st + 1, in_chan * t, out_chan, 1, 0, Liner, bi, t_num, o, ra),
	conv_1xk(nullptr), conv_kx1(nullptr), h(nullptr), x(nullptr),
	active(new_active), bias(bi), opt(o)
{
	out_row = (in_r + 2 * p - Core_n) / st + 1;
	out_col = (in_c + 2 * p - Core_n) / st + 1;

	int k1_row, k1_col, k2_row, k2_col;
	if (Core_n > 3)
	{
		k1_row = 2;          k1_col = Core_n - 1;
		k2_row = Core_n - 1; k2_col = 2;
		mid_row = in_r - 1 + 2 * p;
		mid_col = in_c - Core_n + 2 * p + 2;
	}
	else
	{
		k1_row = 1;       k1_col = Core_n;
		k2_row = Core_n;  k2_col = 1;
		mid_row = in_r + 2 * p;
		mid_col = in_c - Core_n + 2 * p + 1;
	}

	conv_1xk = new CNN2DRectLayer * [expanded_chan];
	conv_kx1 = new CNN2DRectLayer * [expanded_chan];
	for (int i = 0; i < expanded_chan; i++)
	{
		conv_1xk[i] = new CNN2DRectLayer(k1_row, k1_col, in_r, in_c, 1, p, new_active, bi, t_num, o, ra);
		conv_kx1[i] = new CNN2DRectLayer(k2_row, k2_col, mid_row, mid_col, st, 0, new_active, bi, t_num, o, ra);
	}

	VectorInit(h, t_num, out_chan * out_row * out_col);
	VectorInit(x, t_num, in_chan * in_row * in_col);
}

SmallCNN3DLayer::~SmallCNN3DLayer()
{
	if (conv_1xk) { for (int i = 0; i < expanded_chan; i++) delete conv_1xk[i]; delete[] conv_1xk; conv_1xk = nullptr; }
	if (conv_kx1) { for (int i = 0; i < expanded_chan; i++) delete conv_kx1[i]; delete[] conv_kx1; conv_kx1 = nullptr; }
	delete[] h; h = nullptr;
	delete[] x; x = nullptr;
}

void SmallCNN3DLayer::forward(Vector& last_h, int t_num)
{
	x[t_num] = last_h;

	// 1. 1x1 expand: in_chan -> in_chan*t
	conv_expand.forward(last_h, t_num);

	// 2. Split: each channel goes through 1xCore_n -> Core_nx1
	Vector& f_expand = conv_expand.forward_h(t_num);
	double* ptmp = f_expand.vec;
	for (int i = 0; i < expanded_chan; i++)
	{
		Vector piece(in_row * in_col);
		memcpy(piece.vec, ptmp, sizeof(double) * piece.len);
		ptmp += piece.len;
		conv_1xk[i]->forward(piece, t_num);
		conv_kx1[i]->forward(conv_1xk[i]->forward_h(t_num), t_num);
	}

	// 3. Merge and project: in_chan*t -> out_chan
	Vector merged(expanded_chan * out_row * out_col);
	double* pm = merged.vec;
	for (int i = 0; i < expanded_chan; i++)
	{
		Vector& kx1_out = conv_kx1[i]->forward_h(t_num);
		memcpy(pm, kx1_out.vec, sizeof(double) * kx1_out.len);
		pm += kx1_out.len;
	}
	conv_project.forward(merged, t_num);
	h[t_num] = conv_project.forward_h(t_num);
}

void SmallCNN3DLayer::train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num)
{
	// 1. Train project conv
	conv_project.train(next_x, tmp, lamda, t_num);
	Vector& proj_back = conv_project.back_x(t_num);

	// 2. Split and train per-channel kx1 -> 1xk
	double* pnext = proj_back.vec;
	for (int i = 0; i < expanded_chan; i++)
	{
		Vector grad_kx1(out_row * out_col);
		memcpy(grad_kx1.vec, pnext, sizeof(double) * grad_kx1.len);
		pnext += grad_kx1.len;
		conv_kx1[i]->train(grad_kx1, tmp, lamda, t_num);
	}

	// 3. Train per-channel 1xk (gradient from kx1 back_x)
	Vector merged_1xk(expanded_chan * in_row * in_col);
	double* pm = merged_1xk.vec;
	for (int i = 0; i < expanded_chan; i++)
	{
		Vector& kx1_back = conv_kx1[i]->back_x(t_num);
		conv_1xk[i]->train(kx1_back, tmp, lamda, t_num);
		Vector& x1k_back = conv_1xk[i]->back_x(t_num);
		memcpy(pm, x1k_back.vec, sizeof(double) * x1k_back.len);
		pm += x1k_back.len;
	}

	// 4. Train expand conv
	conv_expand.train(merged_1xk, tmp, lamda, t_num);
	x[t_num] = conv_expand.back_x(t_num);
}

void SmallCNN3DLayer::clear()
{
	conv_expand.clear();
	conv_project.clear();
	for (int i = 0; i < expanded_chan; i++)
	{
		conv_1xk[i]->clear();
		conv_kx1[i]->clear();
	}
}

void SmallCNN3DLayer::finish()
{
	conv_expand.finish();
	conv_project.finish();
	for (int i = 0; i < expanded_chan; i++)
	{
		conv_1xk[i]->finish();
		conv_kx1[i]->finish();
	}
	finishflag = true;
}

void SmallCNN3DLayer::change(double lr)
{
	conv_expand.change(lr);
	conv_project.change(lr);
	for (int i = 0; i < expanded_chan; i++)
	{
		conv_1xk[i]->change(lr);
		conv_kx1[i]->change(lr);
	}
}

void SmallCNN3DLayer::add_change(const int t_num, const int len)
{
	conv_expand.add_change(t_num, len);
	conv_project.add_change(t_num, len);
	for (int i = 0; i < expanded_chan; i++)
	{
		conv_1xk[i]->add_change(t_num, len);
		conv_kx1[i]->add_change(t_num, len);
	}
}

void SmallCNN3DLayer::Save()
{
	conv_expand.Save();
	conv_project.Save();
	for (int i = 0; i < expanded_chan; i++)
	{
		conv_1xk[i]->Save();
		conv_kx1[i]->Save();
	}
}

void SmallCNN3DLayer::SaveCsv(ofstream& file)
{
	conv_expand.SaveCsv(file);
	for (int i = 0; i < expanded_chan; i++)
		conv_1xk[i]->SaveCsv(file);
	for (int i = 0; i < expanded_chan; i++)
		conv_kx1[i]->SaveCsv(file);
	conv_project.SaveCsv(file);
}

void SmallCNN3DLayer::ReadCsv(ifstream& file)
{
	conv_expand.ReadCsv(file);
	for (int i = 0; i < expanded_chan; i++)
		conv_1xk[i]->ReadCsv(file);
	for (int i = 0; i < expanded_chan; i++)
		conv_kx1[i]->ReadCsv(file);
	conv_project.ReadCsv(file);
}


ChannelAttentionLayer::ChannelAttentionLayer(int in_n, int chan, int t_num, OptimizerChoose o, RandomNum& ra) :first(chan, chan, t_num, RElU,YesBias, o, ra), second(chan, chan, t_num, softmax,YesBias, o, ra),
channel(chan), in_num(in_n), thread_num(t_num), opt(o)
{
	VectorInit(x, t_num, in_n * chan);
	VectorInit(h, t_num, in_n * chan);
	VectorInit(pool, t_num, chan);
	VectorInit(weight, t_num, chan);
}
void ChannelAttentionLayer::train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num)
{
	// dL/dw_i = sum_j(dL/dy_{i,j} * x_{i,j})
	Vector dweight(channel);
	Vector dz(channel);
	for (int i = 0; i < channel; i++)
	{
		dweight.vec[i] = 0;
		for (int ii = 0; ii < in_num; ii++)
		{
			dweight.vec[i] += next_x.vec[i * in_num + ii] * x[t_num].vec[i * in_num + ii];
		}
	}
	double weighted_sum = 0;
	for (int i = 0; i < channel; i++)
		weighted_sum += dweight.vec[i] * weight[t_num].vec[i];
	for (int i = 0; i < channel; i++)
		dz.vec[i] = weight[t_num].vec[i] * (dweight.vec[i] - weighted_sum);

	// 先计算乘法分支对输入的梯�? dL/dx += dL/dy * w
	h[t_num] = next_x;
	for (int i = 0; i < channel; i++)
	{
		for (int ii = 0; ii < in_num; ii++)
		{
			x[t_num].vec[i * in_num + ii] = h[t_num].vec[i * in_num + ii] * weight[t_num].vec[i];
		}
	}

	// dL/dw -> second -> first -> pool
	second.train(dz, tmp, lamda, t_num);
	first.train(second.back_x(t_num), tmp, lamda, t_num);
	pool[t_num] = first.back_x(t_num);
	pool[t_num] /= in_num;

	// pool_i = mean(x_i) => dL/dx_{i,j} += dL/dpool_i / in_num
	for (int i = 0; i < channel; i++)
	{
		for (int ii = 0; ii < in_num; ii++)
		{
			x[t_num].vec[i * in_num + ii] += pool[t_num].vec[i];
		}
	}
}
void ChannelAttentionLayer::forward(Vector& last_h, int t_num)
{
	if (finishflag)
		t_num = 0;
	x[t_num] = last_h;
	pool[t_num].clear();
	for (int i = 0; i < channel; i++)
	{
		for (int ii = 0; ii < in_num; ii++)
			pool[t_num].vec[i] += x[t_num].vec[i * in_num + ii];
	}
	pool[t_num] /= in_num;
	::forward(pool[t_num], first, t_num);
	::forward(first, second, t_num);
	h[t_num] = x[t_num];
	weight[t_num] = second.forward_h(t_num);
	for (int i = 0; i < channel; i++)
	{
		for (int ii = 0; ii < in_num; ii++)
		{
			h[t_num].vec[i * in_num + ii] *= weight[t_num].vec[i];
		}
	}
}
void ChannelAttentionLayer::clear()
{
	first.clear();
	second.clear();
}
void ChannelAttentionLayer::finish()
{
	finishflag = true;
	first.finish();
	second.finish();
	delete[]x; x = new Vector(in_num * channel);
	delete[]h; h = new Vector(in_num * channel);
	delete[]pool; pool = new Vector(channel);
	delete[]weight; weight = new Vector(channel);
}
void ChannelAttentionLayer::change(double lr)
{
	first.change(lr);
	second.change(lr);
}
void ChannelAttentionLayer::add_change(const int t_num, const int len)
{
	first.add_change(t_num, len);
	second.add_change(t_num, len);
}
void ChannelAttentionLayer::Save()
{
	first.Save();
	second.Save();
}
void ChannelAttentionLayer::SaveCsv(ofstream& file)
{
	first.SaveCsv(file);
	second.SaveCsv(file);
}
void ChannelAttentionLayer::ReadCsv(ifstream& file)
{
	first.ReadCsv(file);
	second.ReadCsv(file);
}

LayerNormalizationLayer::LayerNormalizationLayer(const int in_n, const int t_num, OptimizerChoose o) :in_num(in_n), thread_num(t_num),opt(o)
{
	VectorInit(h, t_num, in_n);
	VectorInit(x, t_num, in_n);
	dbias = new double[t_num];
	dgama = new double[t_num];
	memset(dbias, 0, sizeof(double) * t_num);
	memset(dgama, 0, sizeof(double) * t_num);
	dbias_sum = new double[t_num];
	dgama_sum = new double[t_num];
	memset(dbias_sum, 0, sizeof(double) * t_num);
	memset(dgama_sum, 0, sizeof(double) * t_num);
	gama = 1;
	bias = 0;
	stdev = new double[t_num];
	average = new double[t_num];
}
void LayerNormalizationLayer::train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num)
{
	// x[t_num] stores normalized input (x_hat) from forward.
	const double eps = 1e-5;
	const double inv_num = 1.0 / in_num;
	const double inv_std = 1.0 / (stdev[t_num] + eps);

	dbias[t_num] = 0;
	dgama[t_num] = 0;
	double sum_dxhat = 0;
	double sum_dxhat_xhat = 0;

	for (int i = 0; i < in_num; i++)
	{
		const double dy = next_x.vec[i];
		const double xhat = x[t_num].vec[i];
		dbias[t_num] += dy;
		dgama[t_num] += dy * xhat;
		const double dxhat = dy * gama;
		sum_dxhat += dxhat;
		sum_dxhat_xhat += dxhat * xhat;
	}

	// Keep parameter-gradient scale compatible with existing add_change pipeline.
	dbias[t_num] *= inv_num;
	dgama[t_num] *= inv_num;

	const double mean_dxhat = sum_dxhat * inv_num;
	const double mean_dxhat_xhat = sum_dxhat_xhat * inv_num;
	for (int i = 0; i < in_num; i++)
	{
		const double xhat = x[t_num].vec[i];
		x[t_num].vec[i] = inv_std * (next_x.vec[i] * gama - mean_dxhat - xhat * mean_dxhat_xhat);
	}
	return;
}
void LayerNormalizationLayer::forward(Vector& last_h, int t_num)
{
	double* gama_chose = &gama;
	double* bias_chose = &bias;
	if (finishflag)
	{
		t_num = 0;
		gama_chose = &gama_final;
		bias_chose = &bias_final;
	}
	x[t_num] = last_h;
	GaussCalculateLayer(stdev[t_num], average[t_num], x[t_num]);
	
	x[t_num] -= average[t_num];
	x[t_num] /= stdev[t_num]+1e-5;

	h[t_num] = x[t_num];
	h[t_num] *= *gama_chose;
	h[t_num] += *bias_chose;
	

}
void LayerNormalizationLayer::clear()
{
	memset(dbias, 0, sizeof(double) * thread_num);
	memset(dgama, 0, sizeof(double) * thread_num);
	return;
}
void LayerNormalizationLayer::finish()
{
	finishflag = true;
	delete[]h;
	h = new Vector(in_num);
	delete[]dbias;
	delete[]dgama;
	delete[]dbias_sum;
	delete[]dgama_sum;
	delete[]stdev; stdev = new double;
	delete[]average; average = new double;
	return;
}
void LayerNormalizationLayer::change(double lr)
{
	dgama_total_sum = 0;
	dbias_total_sum = 0;
	for (int i = 0; i < thread_num; i++)
	{
		dgama_total_sum += dgama_sum[i];
		dbias_total_sum += dbias_sum[i];
	}
	if(opt==Adam)
	{
		optgama.change(dgama_total_sum);
		optbias.change(dbias_total_sum);
	}
	dgama_total_sum *= lr;
	dbias_total_sum *= lr;
	gama -= dgama_total_sum;
	bias -= dbias_total_sum;
	memset(dbias_sum, 0, sizeof(double) * thread_num);
	memset(dgama_sum, 0, sizeof(double) * thread_num);
	return;
}
void LayerNormalizationLayer::add_change(const int t_num, const int len)
{
	dgama[t_num] /= len;
	dbias[t_num] /= len;
	NoNan(dgama[t_num]);
	NoNan(dbias[t_num]);
	dgama_sum[t_num] += dgama[t_num];
	dbias_sum[t_num] += dbias[t_num];
	dgama[t_num] = 0;
	dbias[t_num] = 0;
	return;
}
void LayerNormalizationLayer::Save()
{
	gama_final = gama;
	bias_final = bias;
	return;
}
void LayerNormalizationLayer::SaveCsv(ofstream& file)
{
	file  << gama_final << "," << bias_final << "\n";
}
void LayerNormalizationLayer::ReadCsv(ifstream& file)
{
	string read;
	getline(file, read);
	stringstream readline(read);
	getline(readline, read, ',');
	gama = stod(read);
	getline(readline, read, ',');
	bias = stod(read);
}

MoreChannelNormalizationLayer::MoreChannelNormalizationLayer(const int in_chan, const int in_n, const int t_num, OptimizerChoose o)
	:in_num(in_n), thread_num(t_num), opt(o),channel(in_chan)
{
	stdev = new double*[t_num];
	average = new double*[t_num];
	for (int i = 0; i < t_num; i++)
	{
		stdev[i] = new double[in_chan];
		average[i] = new double[in_chan];
	}
	VectorInit(h, t_num, in_n*in_chan);
	VectorInit(x, t_num, in_n*in_chan);
	dbias = new double*[t_num];
	dgama = new double*[t_num];
	dbias_sum = new double* [t_num];
	dgama_sum = new double* [t_num];
	for(int i=0;i<t_num;i++)
	{
		dbias[i] = new double [in_chan];
		dgama[i] = new double [in_chan];
		dbias_sum[i] = new double [in_chan];
		dgama_sum[i] = new double [in_chan];
		memset(dbias[i], 0, sizeof(double) * in_chan);
		memset(dgama[i], 0, sizeof(double) * in_chan);
		memset(dbias_sum[i], 0, sizeof(double) * in_chan);
		memset(dgama_sum[i], 0, sizeof(double) * in_chan);
	}
	
	dgama_total_sum = new double[in_chan];
	dbias_total_sum = new double[in_chan];
	gama = new double[in_chan];
	bias = new double[in_chan];
	gama_final = new double[in_chan];
	bias_final = new double[in_chan];
	memset(bias, 0, sizeof(double) * in_chan);
	for (int i = 0; i < in_chan; i++)
		gama[i] = 1;
	memset(dbias_total_sum, 0, sizeof(double) * in_chan);
	memset(dgama_total_sum, 0, sizeof(double) * in_chan);
	if(o==Adam)
	{
		optgama = new Adamdouble[in_chan];
		optbias = new Adamdouble[in_chan];
	}
	else
	{
		optgama = nullptr;
		optbias = nullptr;
	}
}
void MoreChannelNormalizationLayer::train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num)
{
	// x[t_num] stores normalized inputs (x_hat) for each channel from forward.
	const double eps = 1e-5;
	const double inv_num = 1.0 / in_num;
	for (int i = 0; i < channel; i++)
	{
		const int base = i * in_num;
		const double inv_std = 1.0 / (stdev[t_num][i] + eps);
		dbias[t_num][i] = 0;
		dgama[t_num][i] = 0;
		double sum_dxhat = 0;
		double sum_dxhat_xhat = 0;
		for (int ii = 0; ii < in_num; ii++)
		{
			const double dy = next_x.vec[base + ii];
			const double xhat = x[t_num].vec[base + ii];
			dbias[t_num][i] += dy;
			dgama[t_num][i] += dy * xhat;
			const double dxhat = dy * gama[i];
			sum_dxhat += dxhat;
			sum_dxhat_xhat += dxhat * xhat;
		}
		// Keep parameter-gradient scale compatible with existing add_change pipeline.
		dbias[t_num][i] *= inv_num;
		dgama[t_num][i] *= inv_num;
		const double mean_dxhat = sum_dxhat * inv_num;
		const double mean_dxhat_xhat = sum_dxhat_xhat * inv_num;
		for (int ii = 0; ii < in_num; ii++)
		{
			const double xhat = x[t_num].vec[base + ii];
			x[t_num].vec[base + ii] = inv_std * (next_x.vec[base + ii] * gama[i] - mean_dxhat - xhat * mean_dxhat_xhat);
		}
	}
	return;
}
void MoreChannelNormalizationLayer::forward(Vector& last_h, int t_num)
{
	double* gama_chose = gama;
	double* bias_chose = bias;
	if (finishflag)
	{
		t_num = 0;
		gama_chose = gama_final;
		bias_chose = bias_final;
	}
	x[t_num] = last_h;
	//double* test =&stdev_chose[3];
	for (int i = 0; i < channel; i++)
	{
		GaussCalculateLayer(stdev[t_num][i], average[t_num][i], x[t_num], i * in_num, (i + 1) * in_num);
		for (int ii = 0; ii < in_num; ii++)
		{
			x[t_num].vec[i * in_num + ii] -= average[t_num][i];
			x[t_num].vec[i * in_num + ii] /= (stdev[t_num][i]+1e-5);
		}
	}
	

	h[t_num] = x[t_num];
	for(int i=0;i<channel;i++)
	{
		for(int ii=0;ii<in_num;ii++)
		{
			h[t_num].vec[i * in_num + ii] *= gama_chose[i];
			h[t_num].vec[i * in_num + ii] += bias_chose[i];
		}
	}

}
void MoreChannelNormalizationLayer::clear()
{
	for(int i=0;i<thread_num;i++)
	{
		memset(dbias[i], 0, sizeof(double) * channel);
		memset(dgama[i], 0, sizeof(double) * channel);
	}
	return;
}
void MoreChannelNormalizationLayer::finish()
{
	finishflag = true;
	delete[]h;
	h = new Vector(in_num*channel);
	for (int i = 0; i < thread_num; i++)
	{
		delete[]dbias[i]; dbias[i] = nullptr;
		delete[]dgama[i]; dgama[i] = nullptr;
		delete[]dbias_sum[i]; dbias_sum[i] = nullptr;
		delete[]dgama_sum[i]; dgama_sum[i] = nullptr;
		delete[]average[i]; delete[]stdev[i];
	}
	delete[]average; average = new double*; *average = new double[channel];
	delete[]stdev; stdev = new double*; *stdev = new double[channel];
	delete[]dbias;
	delete[]dgama;
	delete[]dbias_sum;
	delete[]dgama_sum;
	delete[]dbias_total_sum;
	delete[]dgama_total_sum;
	delete[]optbias;
	delete[]optgama;
	return;
}
void MoreChannelNormalizationLayer::change(double lr)
{
	memset(dbias_total_sum, 0, sizeof(double) * channel);
	memset(dgama_total_sum, 0, sizeof(double) * channel);
	for(int ii=0;ii<channel;ii++)
	{
		for (int i = 0; i < thread_num; i++)
		{
			dgama_total_sum[ii] += dgama_sum[i][ii];
			dbias_total_sum[ii] += dbias_sum[i][ii];
		}
		if(opt==Adam)
		{
			optgama[ii].change(dgama_total_sum[ii]);
			optbias[ii].change(dbias_total_sum[ii]);
		}
		dgama_total_sum[ii] *= lr;
		dbias_total_sum[ii] *= lr;
		gama[ii] -= dgama_total_sum[ii];
		bias[ii] -= dbias_total_sum[ii];
	}
	for (int i = 0; i < thread_num; i++)
	{
		memset(dbias_sum[i], 0, sizeof(double) * channel);
		memset(dgama_sum[i], 0, sizeof(double) * channel);
	}
	
	return;
}
void MoreChannelNormalizationLayer::add_change(const int t_num, const int len)
{
	for(int i=0;i<channel;i++)
	{
		dgama[t_num][i] /= len;
		dbias[t_num][i] /= len;
		NoNan(dgama[t_num][i]);
		NoNan(dbias[t_num][i]);
		dgama_sum[t_num][i] += dgama[t_num][i];
		dbias_sum[t_num][i] += dbias[t_num][i];
		dgama[t_num][i] = 0;
		dbias[t_num][i] = 0;
	}
	return;
}
void MoreChannelNormalizationLayer::Save()
{
	//average_final = average;
	//stdev_final = stdev;
	memcpy(gama_final, gama, sizeof(double) * channel);
	memcpy(bias_final, bias, sizeof(double) * channel);
	return;
}
void MoreChannelNormalizationLayer::SaveCsv(ofstream& file)
{
	for (int i = 0; i < channel; i++)
		file << gama_final[i] << ",";
	file << "\n";
	for (int i = 0; i < channel; i++)
		file << bias_final[i] << ",";
	file << "\n";
}
void MoreChannelNormalizationLayer::ReadCsv(ifstream& file)
{
	string read;
	getline(file, read);
	stringstream readline(read);
	for (int i = 0; i < channel; i++)
	{
		getline(readline, read, ',');
		gama[i] = stod(read);
	}
	getline(file, read);
	readline.clear();
	readline.str(read);
	for (int i = 0; i < channel; i++)
	{
		getline(readline, read, ',');
		bias[i] = stod(read);
	}
}

static void AddTraditionalPositionEncoding(Vector& data, const int position)
{
	if (data.len <= 0)
		return;
	double angle = 0;
	for (int i = 0; i < data.len; i += 2)
	{
		angle = position / pow(10000.0, (double)i / data.len);
		data.vec[i] += sin(angle);
		if (i + 1 < data.len)
			data.vec[i + 1] += cos(angle);
	}
}
static void ApplyRotaryPositionRange(Vector& data, const int begin, const int end, const int position, const bool inverse)
{
	int rotary_dim = end - begin;
	rotary_dim -= rotary_dim % 2;
	if (rotary_dim <= 0)
		return;
	double angle = 0;
	double cs = 0;
	double sn = 0;
	double first = 0;
	double second = 0;
	for (int i = 0; i < rotary_dim; i += 2)
	{
		angle = position / pow(10000.0, (double)i / rotary_dim);
		if (inverse)
			angle = -angle;
		cs = cos(angle);
		sn = sin(angle);
		first = data.vec[begin + i];
		second = data.vec[begin + i + 1];
		data.vec[begin + i] = first * cs - second * sn;
		data.vec[begin + i + 1] = first * sn + second * cs;
	}
}
static void ResolveSpatialPosition(const TransformerDivWay way, const int token_index, const int cut_num_row, const int cut_num_column, int& row_pos, int& col_pos)
{
	if (cut_num_row <= 0 || cut_num_column <= 0)
	{
		row_pos = 0;
		col_pos = 0;
		return;
	}
	if (way == ChannelVision)
	{
		const int spatial_tokens = cut_num_row * cut_num_column;
		const int spatial_index = (spatial_tokens > 0) ? (token_index % spatial_tokens) : 0;
		row_pos = spatial_index / cut_num_column;
		col_pos = spatial_index % cut_num_column;
		return;
	}
	row_pos = token_index / cut_num_column;
	col_pos = token_index % cut_num_column;
}
static void ApplyRotaryPosition2D(Vector& data, const int row_pos, const int col_pos, const bool inverse)
{
	const int rotary_dim = data.len - data.len % 2;
	if (rotary_dim <= 0)
		return;
	int row_dim = rotary_dim / 2;
	row_dim -= row_dim % 2;
	int col_dim = rotary_dim - row_dim;
	col_dim -= col_dim % 2;
	ApplyRotaryPositionRange(data, 0, row_dim, row_pos, inverse);
	ApplyRotaryPositionRange(data, row_dim, row_dim + col_dim, col_pos, inverse);
}
static double AttentionScaleFromDim(const int dim)
{
	if (dim <= 0)
		return 1.0;
	return sqrt((double)dim);
}
static void SoftmaxBackwardInPlace(Vector& grad_soft, const Vector& soft_prob, const int valid_len, const double scale)
{
	if (valid_len <= 0)
		return;
	double weighted_sum = 0;
	for (int i = 0; i < valid_len; i++)
		weighted_sum += grad_soft.vec[i] * soft_prob.vec[i];
	const double used_scale = (scale <= 0) ? 1.0 : scale;
	for (int i = 0; i < valid_len; i++)
		grad_soft.vec[i] = (grad_soft.vec[i] - weighted_sum) * soft_prob.vec[i] / used_scale;
}

TransformerLayer::TransformerLayer(int len, int matrow, int divl,int outl, bool hid, int t_num, OptimizerChoose o, RandomNum& ra, bool rotary_encode, bool rotary_decode) :
	cut_len(divl), in_len(len), row(matrow), column(divl), thread_num(t_num),
	q(divl, matrow, t_num, Liner, NoBias, o, ra),
	k(divl, matrow, t_num, Liner, NoBias, o, ra),
	v(divl, outl/len*divl, t_num, Liner, NoBias, o, ra),
	Hid(hid), use_rotary_encode(rotary_encode), use_rotary_decode(rotary_decode), channel(1), out_len(outl)
{
	cut_num = len / divl;
	out_cut_len = outl / cut_num;
	way = normal;
	afterq = new Vector * [t_num];
	afterk = new Vector * [t_num];
	afterv = new Vector * [t_num];
	z = new Vector * [t_num];
	softz = new Vector * [t_num];
	divx = new Vector * [t_num];
	divh = new Vector * [t_num];
	tmpk = new Vector * [t_num];
	for (int i = 0; i < t_num; i++)
	{
		VectorInit(afterq[i], cut_num, matrow);
		VectorInit(tmpk[i], cut_num, matrow);
		VectorInit(afterk[i], cut_num, matrow);
		VectorInit(afterv[i], cut_num, out_cut_len);
		VectorInit(z[i], cut_num, cut_num);
		VectorInit(softz[i], cut_num, cut_num);
		VectorInit(divx[i], cut_num, divl);
		VectorInit(divh[i], cut_num, out_cut_len);
	}
	VectorInit(x, t_num, len);
	VectorInit(h, t_num, outl);
	VectorInit(tmpv, t_num, out_cut_len);
	VectorInit(tmpq, t_num, matrow);
}
TransformerLayer::TransformerLayer(int inr, int inc, int matrow, int divr, int divc, int outr, int outc, bool hid, int t_num, OptimizerChoose o, RandomNum& ra, bool rotary_encode, bool rotary_decode) :
	cut_len(divr* divc), in_len(inr* inc), in_row(inr), in_column(inc), cut_row(divr), cut_column(divc), row(matrow), column(divc* divr), thread_num(t_num),
	q(divr* divc, matrow, t_num, Liner, NoBias, o, ra),
	k(divr* divc, matrow, t_num, Liner, NoBias, o, ra),
	Hid(hid), use_rotary_encode(rotary_encode), use_rotary_decode(rotary_decode), channel(1),
	out_row(outr),out_column(outc),out_len(outr*outc)
{
	cut_num = inr * inc / (divr * divc);
	cut_num_column = inc / divc;
	cut_num_row = inr / divr;
	out_cut_row = outr / cut_num_row;
	out_cut_column = outc / cut_num_column;
	out_cut_len = out_cut_row * out_cut_column;
	v.Init(divr * divc, out_cut_len, t_num, Liner, NoBias, o, ra);
	way = Vision;
	afterq = new Vector * [t_num];
	afterk = new Vector * [t_num];
	afterv = new Vector * [t_num];
	z = new Vector * [t_num];
	softz = new Vector * [t_num];
	divx = new Vector * [t_num];
	divh = new Vector * [t_num];
	tmpk = new Vector * [t_num];
	for (int i = 0; i < t_num; i++)
	{
		VectorInit(afterq[i], cut_num, matrow);
		VectorInit(tmpk[i], cut_num, matrow);
		VectorInit(afterk[i], cut_num, matrow);
		VectorInit(afterv[i], cut_num, out_cut_len);
		VectorInit(z[i], cut_num, cut_num);
		VectorInit(softz[i], cut_num, cut_num);
		VectorInit(divx[i], cut_num, divr * divc);
		VectorInit(divh[i], cut_num, out_cut_len);
	}
	VectorInit(x, t_num, inr * inc);
	VectorInit(h, t_num, outr * outc);
	VectorInit(tmpv, t_num, out_cut_len);
	VectorInit(tmpq, t_num, matrow);
}
TransformerLayer::TransformerLayer(int inr, int inc, int chan,int matrow, int divr, int divc, int outr, int outc, bool hid, int t_num, OptimizerChoose o, RandomNum& ra, bool rotary_encode, bool rotary_decode) :
	cut_len(divr* divc), in_len(inr* inc), in_row(inr), in_column(inc), cut_row(divr), cut_column(divc), row(matrow), column(divc* divr), thread_num(t_num),
	q(divr* divc, matrow, t_num, Liner, NoBias, o, ra),
	k(divr* divc, matrow, t_num, Liner, NoBias, o, ra),
	Hid(hid), use_rotary_encode(rotary_encode), use_rotary_decode(rotary_decode), channel(chan),
	out_row(outr),out_column(outc),out_len(outr*outc)
{
	cut_num = inr * inc / (divr * divc)*chan;
	cut_num_column = inc / divc;
	cut_num_row = inr / divr;
	out_cut_row = outr / cut_num_row;
	out_cut_column = outc / cut_num_column;
	out_cut_len = out_cut_row * out_cut_column;
	v.Init(divr * divc, out_cut_len, t_num, Liner, NoBias, o, ra),
	way = ChannelVision;
	afterq = new Vector * [t_num];
	afterk = new Vector * [t_num];
	afterv = new Vector * [t_num];
	z = new Vector * [t_num];
	softz = new Vector * [t_num];
	divx = new Vector * [t_num];
	divh = new Vector * [t_num];
	tmpk = new Vector * [t_num];
	for (int i = 0; i < t_num; i++)
	{
		VectorInit(afterq[i], cut_num, matrow);
		VectorInit(tmpk[i], cut_num, matrow);
		VectorInit(afterk[i], cut_num, matrow);
		VectorInit(afterv[i], cut_num, out_cut_len);
		VectorInit(z[i], cut_num, cut_num);
		VectorInit(softz[i], cut_num, cut_num);
		VectorInit(divx[i], cut_num, divr * divc);
		VectorInit(divh[i], cut_num, out_cut_len);
	}
	VectorInit(x, t_num, inr * inc*chan);
	VectorInit(h, t_num, outr * outc*chan);
	VectorInit(tmpv, t_num, out_cut_len);
	VectorInit(tmpq, t_num, matrow);
}
void TransformerLayer::train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num)
{
	h[t_num] = next_x;
	const double attn_scale = AttentionScaleFromDim(row);
	if (way == Vision)
		CutOneMatrix(h[t_num], divh[t_num], out_row, out_column, out_cut_row, out_cut_column);
	else if (way == ChannelVision)
		CutMoreMatrix(h[t_num], divh[t_num], out_row, out_column, out_cut_row, out_cut_column, channel);
	else
		CutOneVector(h[t_num], divh[t_num], out_len, out_cut_len);
	if (use_rotary_decode)
	{
		for (int i = 0; i < cut_num; i++)
		{
			if (way != normal)
			{
				int row_pos = 0;
				int col_pos = 0;
				ResolveSpatialPosition(way, i, cut_num_row, cut_num_column, row_pos, col_pos);
				ApplyRotaryPosition2D(divh[t_num][i], row_pos, col_pos, false);
			}
		}
	}
	for (int i = 0; i < cut_num; i++)
	{
		// Keep forward V_i for dL/dsoftmax score computation before reusing afterv as dL/dV_i.
		tmpv[t_num] = afterv[t_num][i];
		for (int ii = 0; ii < cut_num; ii++)
		{
			z[t_num][ii].vec[i] = dot(tmpv[t_num], divh[t_num][ii]);
		}
		afterv[t_num][i].clear();
		for (int ii = 0; ii < cut_num; ii++)
		{
			tmpv[t_num] = divh[t_num][ii];
			tmpv[t_num] *= softz[t_num][ii].vec[i];
			afterv[t_num][i] += tmpv[t_num];

		}
		v.train(afterv[t_num][i], tmp, lamda, t_num);
		divx[t_num][i] = v.back_x(t_num);
		tmpk[t_num][i] = afterk[t_num][i];
	}
	for (int ii = 0; ii < cut_num; ii++)
	{
		SoftmaxBackwardInPlace(z[t_num][ii], softz[t_num][ii], cut_num, attn_scale);
	}
	for (int i = 0; i < cut_num; i++)
	{
		afterk[t_num][i].clear();
		for (int ii = 0; ii < cut_num; ii++)
		{
			tmpq[t_num] = afterq[t_num][ii];
			tmpq[t_num] *= z[t_num][ii].vec[i];
			afterk[t_num][i] += tmpq[t_num];
		}
		if (use_rotary_encode && way != normal)
		{
			int row_pos = 0;
			int col_pos = 0;
			ResolveSpatialPosition(way, i, cut_num_row, cut_num_column, row_pos, col_pos);
			ApplyRotaryPosition2D(afterk[t_num][i], row_pos, col_pos, true);
		}
		k.train(afterk[t_num][i], tmp, lamda, t_num);
		divx[t_num][i] += k.back_x(t_num);
	}
	for (int i = 0; i < cut_num; i++)
	{
		afterq[t_num][i].clear();
		for (int ii = 0; ii < cut_num; ii++)
		{
			tmpq[t_num] = tmpk[t_num][ii];
			tmpq[t_num] *= z[t_num][ii].vec[i];
			afterq[t_num][i] += tmpq[t_num];
		}
		if (use_rotary_encode && way != normal)
		{
			int row_pos = 0;
			int col_pos = 0;
			ResolveSpatialPosition(way, i, cut_num_row, cut_num_column, row_pos, col_pos);
			ApplyRotaryPosition2D(afterq[t_num][i], row_pos, col_pos, true);
		}
		q.train(afterq[t_num][i], tmp, lamda, t_num);
		divx[t_num][i] += q.back_x(t_num);
	}
	if (way == Vision)
	{
		AssembleMatrix(divx[t_num], x[t_num], cut_row, cut_column, in_row, in_column);
	}
	else if (way == ChannelVision)
	{
		AssembleMoreMatrix(divx[t_num], x[t_num], cut_row, cut_column, in_row, in_column, channel);
	}
	else
	{
		AssembleVector(divx[t_num], x[t_num], cut_len, in_len);
	}
}
void TransformerLayer::forward(Vector& last_h, int t_num)
{
	if (finishflag)
		t_num = 0;
	x[t_num] = last_h;
	if (way == Vision)
	{
		CutOneMatrix(x[t_num], divx[t_num], in_row, in_column, cut_row, cut_column);
	}
	else if (way == ChannelVision)
	{
		CutMoreMatrix(x[t_num], divx[t_num], in_row, in_column, cut_row, cut_column, channel);
	}
	else
	{
		CutOneVector(x[t_num], divx[t_num], in_len, cut_len);
	}
	for (int i = 0; i < cut_num; i++)
	{
		q.forward(divx[t_num][i], t_num);
		afterq[t_num][i] = q.forward_h(t_num);
		k.forward(divx[t_num][i], t_num);
		afterk[t_num][i] = k.forward_h(t_num);
		if (use_rotary_encode)
		{
			if (way == normal)
			{
				AddTraditionalPositionEncoding(afterq[t_num][i], i);
				AddTraditionalPositionEncoding(afterk[t_num][i], i);
			}
			else
			{
				int row_pos = 0;
				int col_pos = 0;
				ResolveSpatialPosition(way, i, cut_num_row, cut_num_column, row_pos, col_pos);
				ApplyRotaryPosition2D(afterq[t_num][i], row_pos, col_pos, false);
				ApplyRotaryPosition2D(afterk[t_num][i], row_pos, col_pos, false);
			}
		}
		v.forward(divx[t_num][i], t_num);
		afterv[t_num][i] = v.forward_h(t_num);
	}
	for (int i = 0; i < cut_num; i++)
	{
		for (int ii = 0; ii < cut_num; ii++)
		{
			if (Hid && ii > i)
				z[t_num][i].vec[ii] = -1e5;
			else
				z[t_num][i].vec[ii] = dot(afterq[t_num][i], afterk[t_num][ii]);
		}
		z[t_num][i] /= sqrt(row);
		softmax(softz[t_num][i], z[t_num][i]);
		divh[t_num][i].clear();
		for (int ii = 0; ii < cut_num; ii++)
		{
			tmpv[t_num] = afterv[t_num][ii];
			tmpv[t_num] *= softz[t_num][i].vec[ii];
			divh[t_num][i] += tmpv[t_num];
		}
		if (use_rotary_decode)
		{
			if (way == normal)
			{
				AddTraditionalPositionEncoding(divh[t_num][i], i);
			}
			else
			{
				int row_pos = 0;
				int col_pos = 0;
				ResolveSpatialPosition(way, i, cut_num_row, cut_num_column, row_pos, col_pos);
				ApplyRotaryPosition2D(divh[t_num][i], row_pos, col_pos, true);
			}
		}
	}
	if (way == Vision)
	{
		AssembleMatrix(divh[t_num], h[t_num], out_cut_row, out_cut_column, out_row, out_column);
	}
	else if (way == ChannelVision)
	{
		AssembleMoreMatrix(divh[t_num], h[t_num], out_cut_row, out_cut_column, out_row, out_column,channel);
	}
	else
	{
		AssembleVector(divh[t_num], h[t_num], out_cut_len, out_len);
	}
}
void TransformerLayer::finish()
{
	q.finish();
	k.finish();
	v.finish();
	delete[]x; x = new Vector(in_len * channel);
	delete[]h; h = new Vector(out_len * channel);
	delete[]tmpv; tmpv = new Vector(out_cut_len);
	delete[]tmpq; tmpq = nullptr;
	delete[]tmpk[0];
	for (int i = 1; i < thread_num; i++)
	{
		delete[]afterq[i]; delete[]afterk[i]; delete[]afterv[i];
		afterq[i] = nullptr; afterk[i] = nullptr; afterv[i] = nullptr;
		delete[]z[i]; delete[]softz[i];
		z[i] = nullptr; softz[i] = nullptr;
		delete[]divx[i]; delete[]divh[i];
		divx[i] = nullptr; divh[i] = nullptr;
		delete[]tmpk[i];
	}
	delete[]tmpk; tmpk = nullptr;
	finishflag=true;
}

MoreHeadTransformerLayer::MoreHeadTransformerLayer(int len, int matrow, int divl, int hd, int outl, bool hid, int t_num, OptimizerChoose o, RandomNum& ra, bool rotary_encode, bool rotary_decode) :
	cut_len(divl), in_len(len), row(matrow), column(divl), thread_num(t_num),
	Hid(hid), use_rotary_encode(rotary_encode), use_rotary_decode(rotary_decode), head(hd), channel(1),
	out_len(outl)
{
	cut_num = len / divl;
	out_cut_len = outl / cut_num;
	way = normal;
	afterq = new Vector * *[t_num];
	afterk = new Vector * *[t_num];
	afterv = new Vector * *[t_num];
	z = new Vector * *[t_num];
	softz = new Vector * *[t_num];
	divh_head = new Vector * *[t_num];
	divx = new Vector * [t_num];
	divh = new Vector * [t_num];
	tmpk = new Vector * [t_num];
	q = new LinerLayer[hd];
	k = new LinerLayer[hd];
	v = new LinerLayer[hd];
	for (int i = 0; i < hd; i++)
	{
		q[i].Init(divl, matrow / hd, t_num, Liner, NoBias, o, ra);
		k[i].Init(divl, matrow / hd, t_num, Liner, NoBias, o, ra);
		v[i].Init(divl, out_cut_len / hd, t_num, Liner, NoBias, o, ra);
	}
	for (int i = 0; i < t_num; i++)
	{
		afterq[i] = new Vector * [cut_num];
		afterk[i] = new Vector * [cut_num];
		afterv[i] = new Vector * [cut_num];
		z[i] = new Vector * [cut_num];
		softz[i] = new Vector * [cut_num];
		divh_head[i] = new Vector * [cut_num];
		VectorInit(divx[i], cut_num, divl);
		VectorInit(divh[i], cut_num, out_cut_len);
		VectorInit(tmpk[i], cut_num, matrow/hd);
		for (int ii = 0; ii < cut_num; ii++)
		{
			VectorInit(afterq[i][ii], hd, matrow / hd);
			VectorInit(afterk[i][ii], hd, matrow / hd);
			VectorInit(afterv[i][ii], hd, out_cut_len / hd);
			VectorInit(z[i][ii], hd, cut_num);
			VectorInit(softz[i][ii], hd, cut_num);
			VectorInit(divh_head[i][ii], hd, out_cut_len / hd);
		}
	}
	VectorInit(x, t_num, len);
	VectorInit(h, t_num, outl);
	VectorInit(tmpv, t_num, out_cut_len /hd);
	VectorInit(tmpq, t_num, matrow/hd);
}
MoreHeadTransformerLayer::MoreHeadTransformerLayer(int inr, int inc, int matrow, int divr, int divc, int outr, int outc, int hd, bool hid, int t_num, OptimizerChoose o, RandomNum& ra, bool rotary_encode, bool rotary_decode) :
	cut_len(divr* divc), in_len(inr* inc), in_row(inr), in_column(inc), cut_row(divr), cut_column(divc), row(matrow), column(divc* divr), thread_num(t_num),
	Hid(hid), use_rotary_encode(rotary_encode), use_rotary_decode(rotary_decode), head(hd), channel(1),
	out_row(outr), out_column(outc), out_len(outr* outc)
{
	cut_num = inr * inc / (divr * divc);
	cut_num_column = inc / divc;
	cut_num_row = inr / divr;
	out_cut_row = outr / cut_num_row;
	out_cut_column = outc / cut_num_column;
	out_cut_len = out_cut_row * out_cut_column;
	way = Vision;
	afterq = new Vector * *[t_num];
	afterk = new Vector * *[t_num];
	afterv = new Vector * *[t_num];
	z = new Vector * *[t_num];
	softz = new Vector * *[t_num];
	divh_head = new Vector * *[t_num];
	divx = new Vector * [t_num];
	divh = new Vector * [t_num];
	tmpk = new Vector * [t_num];
	q = new LinerLayer[hd];
	k = new LinerLayer[hd];
	v = new LinerLayer[hd];
	for (int i = 0; i < hd; i++)
	{
		q[i].Init(divr * divc, matrow / hd, t_num, Liner, NoBias, o, ra);
		k[i].Init(divr * divc, matrow / hd, t_num, Liner, NoBias, o, ra);
		v[i].Init(divr * divc, out_cut_len / hd, t_num, Liner, NoBias, o, ra);
	}
	for (int i = 0; i < t_num; i++)
	{
		afterq[i] = new Vector * [cut_num];
		afterk[i] = new Vector * [cut_num];
		afterv[i] = new Vector * [cut_num];
		z[i] = new Vector * [cut_num];
		softz[i] = new Vector * [cut_num];
		divh_head[i] = new Vector * [cut_num];
		VectorInit(divx[i], cut_num, divr * divc);
		VectorInit(divh[i], cut_num, out_cut_len);
		VectorInit(tmpk[i], cut_num, matrow/hd);
		for (int ii = 0; ii < cut_num; ii++)
		{
			VectorInit(afterq[i][ii], hd, matrow / hd);
			VectorInit(afterk[i][ii], hd, matrow / hd);
			VectorInit(afterv[i][ii], hd, out_cut_len / hd);
			VectorInit(z[i][ii], hd, cut_num);
			VectorInit(softz[i][ii], hd, cut_num);
			VectorInit(divh_head[i][ii], hd, out_cut_len / hd);
		}
	}
	VectorInit(x, t_num, inr * inc);
	VectorInit(h, t_num, outr * outc);
	VectorInit(tmpv, t_num, out_cut_len /hd);
	VectorInit(tmpq, t_num, matrow/hd);
}
MoreHeadTransformerLayer::MoreHeadTransformerLayer(int inr, int inc, int chan, int matrow, int divr, int divc, int outr, int outc, int hd, bool hid, int t_num, OptimizerChoose o, RandomNum& ra, bool rotary_encode, bool rotary_decode) :
	cut_len(divr* divc), in_len(inr* inc), in_row(inr), in_column(inc), cut_row(divr), cut_column(divc), row(matrow), column(divc* divr), thread_num(t_num),
	Hid(hid), use_rotary_encode(rotary_encode), use_rotary_decode(rotary_decode), channel(chan), head(hd),
	out_row(outr), out_column(outc), out_len(outr* outc)
{
	cut_num = inr * inc / (divr * divc)*chan;
	cut_num_column = inc / divc;
	cut_num_row = inr / divr;
	out_cut_row = outr / cut_num_row;
	out_cut_column = outc / cut_num_column;
	out_cut_len = out_cut_row * out_cut_column;
	way = ChannelVision;
	afterq = new Vector ** [t_num];
	afterk = new Vector ** [t_num];
	afterv = new Vector ** [t_num];
	z = new Vector ** [t_num];
	softz = new Vector ** [t_num];
	divh_head = new Vector * *[t_num];
	divx = new Vector * [t_num];
	divh = new Vector * [t_num];
	tmpk = new Vector * [t_num];
	q = new LinerLayer[hd];
	k = new LinerLayer[hd];
	v = new LinerLayer[hd];
	for (int i = 0; i < hd; i++)
	{
		q[i].Init(divr * divc, matrow / hd, t_num, Liner, NoBias, o, ra);
		k[i].Init(divr * divc, matrow / hd, t_num, Liner, NoBias, o, ra);
		v[i].Init(divr * divc, out_cut_len / hd, t_num, Liner, NoBias, o, ra);
	}
	for (int i = 0; i < t_num; i++)
	{
		afterq[i] = new Vector * [cut_num];
		afterk[i] = new Vector * [cut_num];
		afterv[i] = new Vector * [cut_num];
		z[i] = new Vector * [cut_num];
		softz[i] = new Vector * [cut_num];
		divh_head[i] = new Vector * [cut_num];
		VectorInit(divx[i], cut_num, divr * divc);
		VectorInit(divh[i], cut_num, out_cut_len);
		VectorInit(tmpk[i], cut_num, matrow/hd);
		for (int ii = 0; ii < cut_num; ii++)
		{
			VectorInit(afterq[i][ii], hd, matrow/hd);
			VectorInit(afterk[i][ii], hd, matrow / hd);
			VectorInit(afterv[i][ii], hd, out_cut_len / hd);
			VectorInit(z[i][ii], hd, cut_num);
			VectorInit(softz[i][ii], hd, cut_num);
			VectorInit(divh_head[i][ii], hd, out_cut_len / hd);
		}
	}
	VectorInit(x, t_num, inr * inc * chan);
	VectorInit(h, t_num, outr * outc * chan);
	VectorInit(tmpv, t_num, out_cut_len / hd);
	VectorInit(tmpq, t_num, matrow/hd);
}
void MoreHeadTransformerLayer::train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num)
{
	h[t_num] = next_x;
	if (way == Vision)
		CutOneMatrix(h[t_num], divh[t_num], out_row, out_column, out_cut_row, out_cut_column);
	else if (way == ChannelVision)
		CutMoreMatrix(h[t_num], divh[t_num], out_row, out_column, out_cut_row, out_cut_column, channel);
	else
		CutOneVector(h[t_num], divh[t_num], out_len, out_cut_len);
	for (int i = 0; i < cut_num; i++)
	{
		CutOneVector(divh[t_num][i], divh_head[t_num][i], out_cut_len, out_cut_len / head);
		if (use_rotary_decode)
		{
			if (way != normal)
			{
				int row_pos = 0;
				int col_pos = 0;
				ResolveSpatialPosition(way, i, cut_num_row, cut_num_column, row_pos, col_pos);
				for (int j = 0; j < head; j++)
					ApplyRotaryPosition2D(divh_head[t_num][i][j], row_pos, col_pos, false);
			}
		}
		divx[t_num][i].clear();
	}
	for(int j=0;j<head;j++)
	{
		double attn_scale = 1.0;
		if (cut_num > 0)
			attn_scale = AttentionScaleFromDim(afterq[t_num][0][j].len);
		for (int i = 0; i < cut_num; i++)
		{
			// Keep forward V_i^head for dL/dsoftmax score computation before reusing it as dL/dV_i^head.
			tmpv[t_num] = afterv[t_num][i][j];
			for (int ii = 0; ii < cut_num; ii++)
			{
				z[t_num][ii][j].vec[i] = dot(tmpv[t_num], divh_head[t_num][ii][j]);
			}
			afterv[t_num][i][j].clear();
			for (int ii = 0; ii < cut_num; ii++)
			{
				tmpv[t_num] = divh_head[t_num][ii][j];
				tmpv[t_num] *= softz[t_num][ii][j].vec[i];
				afterv[t_num][i][j] += tmpv[t_num];

			}
			v[j].train(afterv[t_num][i][j], tmp, lamda, t_num);
			divx[t_num][i] += v[j].back_x(t_num);
			tmpk[t_num][i] = afterk[t_num][i][j];
		}
		for (int ii = 0; ii < cut_num; ii++)
		{
			SoftmaxBackwardInPlace(z[t_num][ii][j], softz[t_num][ii][j], cut_num, attn_scale);
		}
		for (int i = 0; i < cut_num; i++)
		{
			afterk[t_num][i][j].clear();
			for (int ii = 0; ii < cut_num; ii++)
			{
				tmpq[t_num] = afterq[t_num][ii][j];
				tmpq[t_num] *= z[t_num][ii][j].vec[i];
				afterk[t_num][i][j] += tmpq[t_num];
			}
			if (use_rotary_encode && way != normal)
			{
				int row_pos = 0;
				int col_pos = 0;
				ResolveSpatialPosition(way, i, cut_num_row, cut_num_column, row_pos, col_pos);
				ApplyRotaryPosition2D(afterk[t_num][i][j], row_pos, col_pos, true);
			}
			k[j].train(afterk[t_num][i][j], tmp, lamda, t_num);
			divx[t_num][i] += k[j].back_x(t_num);
		}
		for (int i = 0; i < cut_num; i++)
		{
			afterq[t_num][i][j].clear();
			for (int ii = 0; ii < cut_num; ii++)
			{
				tmpq[t_num] = tmpk[t_num][ii];
				tmpq[t_num] *= z[t_num][ii][j].vec[i];
				afterq[t_num][i][j] += tmpq[t_num];
			}
			if (use_rotary_encode && way != normal)
			{
				int row_pos = 0;
				int col_pos = 0;
				ResolveSpatialPosition(way, i, cut_num_row, cut_num_column, row_pos, col_pos);
				ApplyRotaryPosition2D(afterq[t_num][i][j], row_pos, col_pos, true);
			}
			q[j].train(afterq[t_num][i][j], tmp, lamda, t_num);
			divx[t_num][i] += q[j].back_x(t_num);
		}
	}
	if (way == Vision)
	{
		AssembleMatrix(divx[t_num], x[t_num], cut_row, cut_column, in_row, in_column);
	}
	else if (way == ChannelVision)
	{
		AssembleMoreMatrix(divx[t_num], x[t_num], cut_row, cut_column, in_row, in_column, channel);
	}
	else
	{
		AssembleVector(divx[t_num], x[t_num], cut_len, in_len);
	}
}
void MoreHeadTransformerLayer::forward(Vector& last_h, int t_num)
{
	if (finishflag)
		t_num = 0;
	x[t_num] = last_h;
	if (way == Vision)
	{
		CutOneMatrix(x[t_num], divx[t_num], in_row, in_column, cut_row, cut_column);
	}
	else if (way == ChannelVision)
	{
		CutMoreMatrix(x[t_num], divx[t_num], in_row, in_column, cut_row, cut_column, channel);
	}
	else
	{
		CutOneVector(x[t_num], divx[t_num], in_len, cut_len);
	}
	for(int j=0;j<head;j++)
	{
		double attn_scale = 1.0;
		if (cut_num > 0)
			attn_scale = AttentionScaleFromDim(afterq[t_num][0][j].len);
		for (int i = 0; i < cut_num; i++)
		{
			
			q[j].forward(divx[t_num][i], t_num);
			afterq[t_num][i][j] = q[j].forward_h(t_num);
			k[j].forward(divx[t_num][i], t_num);
			afterk[t_num][i][j] = k[j].forward_h(t_num);
			if (use_rotary_encode)
			{
				if (way == normal)
				{
					AddTraditionalPositionEncoding(afterq[t_num][i][j], i);
					AddTraditionalPositionEncoding(afterk[t_num][i][j], i);
				}
				else
				{
					int row_pos = 0;
					int col_pos = 0;
					ResolveSpatialPosition(way, i, cut_num_row, cut_num_column, row_pos, col_pos);
					ApplyRotaryPosition2D(afterq[t_num][i][j], row_pos, col_pos, false);
					ApplyRotaryPosition2D(afterk[t_num][i][j], row_pos, col_pos, false);
				}
			}
			v[j].forward(divx[t_num][i], t_num);
			afterv[t_num][i][j] = v[j].forward_h(t_num);
		}
		for (int i = 0; i < cut_num; i++)
		{
			for (int ii = 0; ii < cut_num; ii++)
			{
				if (Hid && ii > i)
					z[t_num][i][j].vec[ii] = -1e5;
				else
					z[t_num][i][j].vec[ii] = dot(afterq[t_num][i][j], afterk[t_num][ii][j]);
			}
			z[t_num][i][j] /= attn_scale;
			softmax(softz[t_num][i][j], z[t_num][i][j]);
			divh_head[t_num][i][j].clear();
			for (int ii = 0; ii < cut_num; ii++)
			{
				tmpv[t_num] = afterv[t_num][ii][j];
				tmpv[t_num] *= softz[t_num][i][j].vec[ii];
				divh_head[t_num][i][j] += tmpv[t_num];
			}
			if (use_rotary_decode)
			{
				if (way == normal)
				{
					AddTraditionalPositionEncoding(divh_head[t_num][i][j], i);
				}
				else
				{
					int row_pos = 0;
					int col_pos = 0;
					ResolveSpatialPosition(way, i, cut_num_row, cut_num_column, row_pos, col_pos);
					ApplyRotaryPosition2D(divh_head[t_num][i][j], row_pos, col_pos, true);
				}
			}
		}
	}
	for (int i = 0; i < cut_num; i++)
	{
		AssembleVector(divh_head[t_num][i], divh[t_num][i], out_cut_len / head, out_cut_len);
	}
	if (way == Vision)
	{
		AssembleMatrix(divh[t_num], h[t_num], out_cut_row, out_cut_column, out_row, out_column);
	}
	else if (way == ChannelVision)
	{
		AssembleMoreMatrix(divh[t_num], h[t_num], out_cut_row, out_cut_column, out_row, out_column, channel);
	}
	else
	{
		AssembleVector(divh[t_num], h[t_num], out_cut_len, out_len);
	}
}
void MoreHeadTransformerLayer::finish()
{
	for (int i = 0; i < head; i++)
	{
		q[i].finish();
		k[i].finish();
		v[i].finish();

	}
	delete[]x; x = new Vector(in_len * channel);
	delete[]h; h = new Vector(out_len * channel);
	delete[]tmpv; tmpv = new Vector(out_cut_len/head);
	delete[]tmpq; tmpq = nullptr;
	delete[]tmpk[0];
	for (int i = 1; i < thread_num; i++)
	{
		for (int ii = 0; ii < cut_num; ii++)
		{
			delete[]afterq[i][ii]; delete[]afterk[i][ii]; delete[]afterv[i][ii];
			delete[]z[i][ii]; delete[]softz[i][ii];
			delete[]divh_head[i][ii];
		}
		delete[]afterq[i]; delete[]afterk[i]; delete[]afterv[i];
		afterq[i] = nullptr; afterk[i] = nullptr; afterv[i] = nullptr;
		delete[]z[i]; delete[]softz[i];
		z[i] = nullptr; softz[i] = nullptr;
		delete[]divx[i]; delete[]divh[i];
		divx[i] = nullptr; divh[i] = nullptr;
		delete[]tmpk[i];
	}
	delete[]tmpk; tmpk = nullptr;
	finishflag = true;
}

