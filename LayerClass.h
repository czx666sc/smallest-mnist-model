#pragma once

#include"basictools.h"
#include<iostream>
#include<fstream>
#include<string>
#include<sstream>
#include<limits>

using namespace std;

enum Mode{RestartTrain,ContinueTrain,NoTrain};//选锟斤拷锟斤拷谓锟斤拷锟窖碉拷锟�?

class Adamdouble
{
public:
	double beta1 = 0.9;
	double beta2 = 0.999;
	double epsilon = 1e-8;
	int t = 0;
	double m, v, m_hat, v_hat, tmp;
	Adamdouble() : m(0), m_hat(0), v(0), v_hat(0), tmp(0) {}
	void Init();
	void clear() { t = 0; }//锟斤拷头锟斤拷始锟斤拷锟斤拷
	void allclear()//锟斤拷锟斤拷锟脚伙拷锟斤�?
	{
		m = 0;
		v = 0;
		t = 0;
	}
	void change(double& g);//锟斤拷锟斤拷锟桔加变化锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟脚伙拷锟斤拷浠�锟斤拷锟斤�?
};
class AdamVector
{
public:
	double beta1 = 0.9;
	double beta2 = 0.999;
	double epsilon = 1e-8;
	int t = 0;
	int len=0;
	Vector m, v, m_hat, v_hat,tmp;
	AdamVector(int l):len(l),m(l),m_hat(l),v(l),v_hat(l),tmp(l){}
	void Init(int l);
	AdamVector() {}
	void clear(){t = 0;} // 锟斤拷头锟斤拷始锟斤拷锟斤拷
	void allclear()//锟斤拷锟斤拷锟脚伙拷锟斤�?
	{
		m.clear();
		v.clear();
		t = 0;
	}
	void change(Vector& g);//锟斤拷锟斤拷锟桔加变化锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟脚伙拷锟斤拷浠�锟斤拷锟斤�?
};
class AdamMatrix
{
public:
	double beta1 = 0.9;
	double beta2 = 0.999;
	double epsilon = 1e-8;
	int t = 0;
	int row=0,column=0;
	Matrix m, v, m_hat, v_hat, tmp;
	AdamMatrix(int r,int c) :row(r),column(c),m(r,c),m_hat(r,c),v(r,c),v_hat(r,c),tmp(r,c){}
	void Init(int r, int c);
	AdamMatrix(){}
	void clear(){t = 0;}// 锟斤拷头锟斤拷始锟斤拷锟斤拷
	void allclear()//锟斤拷锟斤拷锟脚伙拷锟斤�?
	{
		m.clear();
		v.clear();
		t = 0;
	}
	void change(Matrix& g);//锟斤拷锟斤拷锟桔加变化锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟脚伙拷锟斤拷浠�锟斤拷锟斤�?
};

enum Bias { NoBias, YesBias ,CNNNoBias};//锟角凤拷锟斤拷锟狡�锟斤�?
class BasicLayer
	//每锟街诧拷母锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷每锟姐都锟斤拷为h=f(x)
	//训锟斤拷时每锟斤拷锟竭筹拷锟叫碉拷锟斤拷锟侥空间，锟斤拷锟斤拷锟斤拷t_num为选锟斤拷诩锟斤拷锟斤拷叱锟�
{
public:
	bool finishflag=false;//锟斤拷锟斤拷欠锟斤拷锟斤拷训锟斤拷锟阶讹�?
	virtual Vector& back_x( const int t_num) = 0;//锟斤拷锟津传诧拷时锟斤拷锟姐并锟斤拷锟截讹拷x锟侥碉拷锟斤�?
	virtual Vector& back_h(const int t_num) = 0;//锟斤拷锟津传诧拷时锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷前锟津传诧拷时锟斤拷锟斤拷锟斤拷锟斤拷习姹撅拷锟斤拷锟斤拷锟斤拷坪锟斤拷锟酵�锟斤拷锟芥本锟斤拷锟铰憋拷锟斤拷锟斤拷)
	virtual void train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num) = 0;//锟斤拷锟津传诧拷时锟斤拷锟姐本锟斤拷锟斤拷锟斤拷锟斤拷牡锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷x锟侥碉拷锟斤拷锟斤拷
	virtual Vector& forward_h(const int t_num) = 0;//前锟津传诧拷时锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟�?
	virtual void forward(Vector& last_h, int t_num) = 0;//前锟津传诧拷时锟斤拷锟姐本锟斤拷锟斤拷锟�?
	//virtual void forward(Vector& last_h, CublasTools&cu,int t_num) = 0;//前锟津传诧拷时锟斤拷锟姐本锟斤拷锟斤拷锟�?
	virtual void clear() = 0;//锟斤拷毡锟斤拷锟斤拷锟斤拷锟竭筹拷锟桔计碉拷锟斤拷锟侥憋拷锟斤拷锟斤拷锟较版本锟斤拷锟斤拷锟斤拷锟狡猴拷锟斤拷通锟斤拷锟芥本锟斤拷锟铰憋拷锟斤拷锟斤拷)
	virtual void finish() = 0;//锟斤拷锟斤拷训锟斤拷锟阶段ｏ拷锟酵凤拷锟诫反锟津传诧拷锟斤拷氐谋锟斤拷锟斤拷占洌�锟斤拷锟斤拷锟斤拷前锟津传诧拷时锟斤拷使锟矫憋拷锟斤拷锟斤拷牟锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷牟锟斤拷锟�?
	virtual void change(double lr) = 0;//锟斤拷锟斤拷锟捷度撅拷锟斤拷锟脚伙拷锟斤拷锟脚伙拷锟斤拷谋锟斤拷锟斤�?
	virtual void add_change(const int t_num, const int len) = 0;//锟斤拷锟斤拷前锟斤拷锟斤拷锟斤拷锟斤拷玫锟斤拷锟斤拷锟斤拷奂拥锟斤拷奂票锟斤拷锟斤拷锟�
	virtual void Save() = 0;//锟斤拷锟芥当前锟斤拷锟轿诧拷锟斤�?
	virtual void SaveCsv(ofstream&file) = 0;//锟斤拷锟斤拷前锟斤拷锟斤拷锟斤拷锟斤拷娴絚sv锟侥硷拷锟斤�?
	virtual void ReadCsv(ifstream& file) = 0;//锟斤拷csv锟侥硷拷锟叫讹拷取锟斤拷前锟斤拷锟斤拷锟�?
};
enum OptimizerChoose{Null,Adam};//选锟斤拷锟脚伙拷锟斤�?

class LinerLayer :public BasicLayer
	//全锟斤拷锟接诧拷
	//锟斤拷锟斤拷为z=w*x+b,h=active(z)锟斤拷active为锟斤拷锟筋函锟斤拷
{
public:
	int in_num, out_num, thread_num;//x锟侥诧拷锟斤拷锟斤拷锟斤拷h锟侥诧拷锟斤拷锟斤拷锟斤拷锟竭筹拷锟斤拷锟斤�?
	void (*active)(Vector&, Vector&);//锟斤拷锟筋函锟斤拷选锟斤拷
	Vector* h, * z, * x,//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷詈�锟斤拷前锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤�?
		b, * db, * db_sum, db_total_sum, b_final;//偏锟矫ｏ拷锟斤拷锟竭程碉拷前锟斤拷锟斤拷锟斤拷偏锟矫碉拷锟捷度ｏ拷锟斤拷锟竭程讹拷偏锟矫碉拷锟捷度和ｏ拷锟斤拷锟斤拷锟竭程讹拷偏锟矫碉拷锟捷度和ｏ拷锟斤拷锟斤拷锟狡�锟斤拷
	Matrix w, * dw, * dw_sum, dw_total_sum, w_final, wT;//锟斤拷锟斤拷元锟斤拷锟接撅拷锟襟，革拷锟竭程碉拷前锟斤拷锟斤拷锟斤拷锟斤拷锟接撅拷锟斤拷锟斤拷荻龋锟斤拷锟斤拷叱潭锟斤拷锟斤拷泳锟斤拷锟斤拷锟捷度和ｏ拷锟斤拷锟斤拷锟竭程讹拷锟斤拷锟接撅拷锟斤拷锟斤拷荻群停锟斤拷锟斤拷锟斤拷锟斤拷锟接撅拷锟斤拷锟斤拷锟接撅拷锟斤拷锟阶�锟斤拷
	OptimizerChoose opt;//锟脚伙拷模式选锟斤拷
	AdamVector optb;//锟斤拷偏锟矫碉拷锟脚伙拷锟斤�?
	AdamMatrix optw;//锟斤拷锟斤拷锟接撅拷锟斤拷锟斤拷呕锟斤拷锟�
	Bias bias;
	LinerLayer(const int in_n, const  int out_n, const int t_num, void(*new_active)(Vector&, Vector&),Bias bi,OptimizerChoose o, RandomNum& ra);
	LinerLayer() { return; }
	void Init(const int in_n, const  int out_n, const int t_num, void(*new_active)(Vector&, Vector&), Bias bi, OptimizerChoose o, RandomNum& ra);
	void Save();
	void all_clear();//锟斤拷崭锟斤拷叱痰锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷荻锟斤拷锟斤拷荻群停锟斤拷坪锟斤拷逊锟斤拷锟斤拷锟�?
	void clear();//锟斤拷崭锟斤拷叱潭锟狡�锟矫★拷锟斤拷锟接撅拷锟斤拷锟斤拷荻群停锟斤拷坪锟斤拷逊锟斤拷锟斤拷锟�?
	void finish();//锟斤拷锟斤拷训锟斤拷锟阶段ｏ拷锟酵凤拷训锟斤拷锟斤拷锟斤拷占锟�
	void change(double lr);//锟斤拷锟斤拷锟捷度撅拷锟斤拷锟脚伙拷锟斤拷锟脚伙拷锟斤拷谋锟狡�锟矫★拷锟斤拷锟接撅拷锟斤拷锟斤拷锟�?
	void add_change(const int t_num, const int len);//锟斤拷锟斤拷前锟竭程碉拷前锟斤拷锟斤拷锟斤拷锟捷度加碉拷锟斤拷前锟竭程碉拷锟捷讹拷锟桔硷拷锟斤拷
	Vector& back_x(const int t_num);
	Vector& back_h(const int t_num);
	void train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num);
	Vector& forward_h(const int t_num);
	void forward(Vector& last_h,int t_num);
#ifdef __USINGCUBLAS_
	void forward(Vector& last_h, CublasTools& cu, int t_num);
#endif
	void SaveCsv(ofstream& file);
	void ReadCsv(ifstream& file);
};
class DropoutLayer :public BasicLayer
{
public:
	int num, thread_num;//锟斤拷锟斤拷锟斤拷锟斤拷锟竭筹拷锟斤�?
	Vector* x, * h,*mask;//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟�
	RandomNum ra;//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟�?
	double pro;//锟斤拷锟斤拷锟斤�?
	int count;//锟斤拷前锟斤拷锟轿憋拷锟斤拷锟斤拷锟侥诧拷锟斤拷锟斤拷锟斤拷
	DropoutLayer(int n, int t_num, double p);
	Vector& back_x(const int t_num){return x[t_num];}
	Vector& back_h(const int t_num) { return h[t_num]; }
	void train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num);
	Vector& forward_h(const int t_num) { return h[t_num]; }
	void forward(Vector& last_h, int t_num);
	void clear() { return; }
	void finish() { finishflag = true; }
	void change(double lr) { return; }
	void add_change(const int t_num, const int len) { return; }
	void Save() { return; }
	void SaveCsv(ofstream& file) { return; }
	void ReadCsv(ifstream& file) { return; }
};



class LearnableActiveLayer :public BasicLayer
	//��ѧϰ����㣬����Ϊh=tanh(a)x+(1-tanh(a))tanh(x)
{
	double a, * da, * da_sum, da_total_sum, a_final, a_after_tanh,a_tmp;//aֵ�����̵߳�ǰ������a���ݶȣ����̶߳�a���ݶȺͣ������̶߳�a���ݶȺͣ������a
	//double b, * db, * db_sum, db_total_sum, b_final, b_after_tanh;//bֵ�����̵߳�ǰ������b���ݶȣ����̶߳�b���ݶȺͣ������̶߳�b���ݶȺͣ������b
	Vector* h, * x, * after_tanh;//����������������ݶȣ���������
	Adamdouble opta;// , optb;//��a,b���Ż���
	int in_num, thread_num;//������������߳���
public:
	LearnableActiveLayer(const int in_n, const int t_num);
	Vector& back_x(const int t_num) { return x[t_num]; }//���򴫲�ʱ���㲢���ض�x�ĵ���
	Vector& back_h(const int t_num) { return h[t_num]; }//���򴫲�ʱ����������ǰ�򴫲�ʱ��������ϰ汾�������ƺ���ͨ���汾���±�����)
	void train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num);
	Vector& forward_h(const int t_num) { return h[t_num]; }
	void forward(Vector& last_h, int t_num);
	void clear() { da_total_sum = 0; }
	void finish();
	void change(double lr);
	void add_change(const int t_num, const int len);
	void Save() { a_final = a;  }
	void SaveCsv(ofstream& file){file << a_final << "\n"; }
	void ReadCsv(ifstream& file);
};

enum Pool_Way { Average, Max };//锟截伙拷锟斤拷鼗锟斤拷锟绞�
class Pool1DLayer :public BasicLayer
	//锟斤拷一维锟斤拷锟斤拷锟侥池伙拷锟斤�?
{
public:
	int in_num, pool_n, out_num, thread_num;//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷鼗锟斤拷锟侥ｏ拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟竭筹拷锟斤�?
	Pool_Way way;//锟截伙拷锟斤拷式
	Vector* h, * h_back, * x;//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷荻龋锟斤拷锟斤拷锟斤拷锟斤拷锟�
	Pool1DLayer(const int in_n, const int out_n, const int t_num, const Pool_Way w);
	void finish();
	Vector& back_x( const int t_num) { return x[t_num]; }
	Vector& back_h(const int t_num) { return h[t_num]; }
	void train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num);
	Vector& forward_h(const int t_num) { return h[t_num]; }
	void forward(Vector& last_h, int t_num);
	void clear() { return; }
	void change(double lr) { return; }
	void add_change(const int t_num, const int len) { return; }
	void Save() { return; }
	void SaveCsv(ofstream& file) { return; }
	void ReadCsv(ifstream& file) { return; }
};
class Pool2DLayer :public BasicLayer
	//锟皆讹拷维锟斤拷锟斤拷某鼗锟斤拷锟�
{
public:
	int in_num,in_row,in_column, //锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟�?
		out_num, out_row,out_column, //锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟�?
		pool_n, thread_num;//锟截伙拷锟斤拷模锟斤拷锟竭筹拷锟斤拷
	Pool_Way way;//锟截伙拷锟斤拷式
	Vector* h, * h_back, * x;//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷荻龋锟斤拷锟斤拷锟斤拷锟斤拷锟�
	Pool2DLayer(const int in_r, const int in_co, const int pool_nn, const int t_num, const Pool_Way w);
	void finish();
	Vector& back_x(const int t_num) { return x[t_num]; }
	Vector& back_h(const int t_num) { return h[t_num]; }
	void train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num);
	Vector& forward_h(const int t_num) { return h[t_num]; }
	void forward(Vector& last_h, int t_num);
	void SaveCsv(ofstream& file) { return; }
	void ReadCsv(ifstream& file) { return; }
};
class Pool3DLayer :public BasicLayer
	//锟皆讹拷通锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷某鼗锟斤拷锟�?
{
public:
	int in_num, in_row, in_column, //锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟矫匡拷锟酵�锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟矫匡拷锟酵�锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟矫匡拷锟酵�锟斤拷锟斤�?
		out_num, out_row, out_column, //锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟矫匡拷锟酵�锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟矫匡拷锟酵�锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟矫匡拷锟酵�锟斤拷锟斤�?
		pool_n, thread_num,channel;//锟截伙拷锟斤拷模锟斤拷锟竭筹拷锟斤拷锟斤拷通锟斤拷锟斤�?
	Pool_Way way;//锟截伙拷锟斤拷式
	Vector* h, * h_back, * x;//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷荻龋锟斤拷锟斤拷锟斤拷锟斤拷锟�
	Pool3DLayer(const int in_r, const int in_co, const int in_chan, const int pool_nn, const int t_num, const Pool_Way w);
	void finish();
	Vector& back_x(const int t_num) { return x[t_num]; }
	Vector& back_h(const int t_num) { return h[t_num]; }
	void train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num);
	Vector& forward_h(const int t_num) { return h[t_num]; }
	void forward(Vector& last_h, int t_num);
	void SaveCsv(ofstream& file) { return; }
	void ReadCsv(ifstream& file) { return; }
	void clear() { return; }
	void change(double lr) { return; }
	void add_change(const int t_num, const int len) { return; }
	void Save() { return; }
};


class LearnablePool3DLayer :public BasicLayer
	//锟斤拷学习锟截伙拷锟姐，锟截伙拷锟斤拷式为锟斤拷权平锟斤拷锟斤拷权锟斤拷通锟斤拷训锟斤拷学习锟矫碉拷
{
	int in_num, pool_n, out_num, thread_num;//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷鼗锟斤拷锟侥ｏ拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟竭筹拷锟斤�?
	int channel;//通锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷为锟斤拷通锟斤拷锟斤拷锟斤拷锟斤拷为每锟斤拷通锟斤拷锟侥诧拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷为1锟斤�?
	int in_row, in_column, out_row, out_column;//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷为锟斤拷通锟斤拷锟斤拷锟斤拷锟斤拷为每锟斤拷通锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷为0锟斤�?
	Vector* h, * h_back, * x;//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷荻龋锟斤拷锟斤拷锟斤拷锟斤拷锟�
	Vector weight, *dweight, *dweight_sum, dweight_total_sum, weight_final,weight_after_sigmoid;//权锟截ｏ拷锟斤拷锟竭程碉拷前锟斤拷锟斤拷锟斤拷权锟截碉拷锟捷度ｏ拷锟斤拷锟竭程讹拷权锟截碉拷锟捷度和ｏ拷锟斤拷锟斤拷锟竭程讹拷权锟截碉拷锟捷度和ｏ拷锟斤拷锟斤拷锟饺�锟斤拷
	OptimizerChoose opt=Adam;//锟脚伙拷锟斤拷选锟斤拷
	AdamVector optweight;//锟斤拷权锟截碉拷锟脚伙拷锟斤�?
	Pool3DLayer max;//锟节诧拷使锟矫碉拷锟斤拷通锟截伙拷锟斤拷
	Pool3DLayer average;//锟节诧拷使锟矫碉拷锟斤拷通锟截伙拷锟斤拷
public:
	LearnablePool3DLayer(const int in_r, const int in_co, const int in_chan, const int pool_nn, const int t_num, RandomNum& ra);
	void finish();
	Vector& back_x(const int t_num) { return x[t_num]; }
	Vector& back_h(const int t_num) { return h[t_num]; }
	void train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num);
	Vector& forward_h(const int t_num) { return h[t_num]; }
	void forward(Vector& last_h, int t_num);
	void clear() { return; }
	void change(double lr);
	void add_change(const int t_num, const int len);
	void Save();
	void SaveCsv(ofstream& file);
	void ReadCsv(ifstream& file);
};

class LearnableScalingLayer :public BasicLayer
	//锟斤拷学习锟斤拷锟斤拷锟姐，y=tanh(a)*x锟斤拷a通锟斤拷训锟斤拷学习锟矫碉拷
{
	int in_num, thread_num;//每锟斤拷通锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷叱锟斤拷锟�
	int channel;//通锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷为锟斤拷通锟斤拷锟斤拷锟斤拷锟斤拷为每锟斤拷通锟斤拷锟侥诧拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷为1锟斤�?
	int in_row, in_column;//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤�?
	Vector* h, * x;//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟�
	Vector weight, * dweight, * dweight_sum, dweight_total_sum, weight_final, weight_after_tanh;//权锟截ｏ拷锟斤拷锟竭程碉拷前锟斤拷锟斤拷锟斤拷权锟截碉拷锟捷度ｏ拷锟斤拷锟竭程讹拷权锟截碉拷锟捷度和ｏ拷锟斤拷锟斤拷锟竭程讹拷权锟截碉拷锟捷度和ｏ拷锟斤拷锟斤拷锟饺�锟斤拷
	OptimizerChoose opt = Adam;//锟脚伙拷锟斤拷选锟斤拷
	AdamVector optweight;//锟斤拷权锟截碉拷锟脚伙拷锟斤�?
public:
	LearnableScalingLayer(const int in_chan, const int in_n, const int t_num, const double start);
	void finish();
	Vector& back_x(const int t_num) { return x[t_num]; }
	Vector& back_h(const int t_num) { return h[t_num]; }
	void train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num);
	Vector& forward_h(const int t_num) { return h[t_num]; }
	void forward(Vector& last_h, int t_num);
	void clear() { return; }
	void change(double lr);
	void add_change(const int t_num, const int len);
	void Save();
	void SaveCsv(ofstream& file);
	void ReadCsv(ifstream& file);
};

class TransitionLayer :public BasicLayer
	//锟斤拷锟斤拷锟斤拷锟斤拷前锟津传诧拷锟诫反锟津传诧拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷胁锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷诓胁睿�?
{
public:
	Vector* h;//锟斤拷时锟芥储锟斤拷锟斤�?
	int num,thread_num;//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟竭筹拷锟斤�?
	TransitionLayer(const int in_num, const int t_num) :num(in_num), thread_num(t_num) { VectorInit(h, t_num, in_num); }
	Vector& back_x(const int t_num) { return h[t_num];  }
	Vector& back_h(const int t_num) { return h[t_num]; }
	void train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num){	h[t_num] = next_x;}
	void finish()
	{
		delete[]h; h = new Vector(num); 
		finishflag = true;
	}
	Vector& forward_h(const int t_num) { return h[t_num]; }
	void forward(Vector& last_h, int t_num)
	{
		if (finishflag)
			t_num = 0;
		h[t_num] = last_h;
	}
	void clear() { return; }
	void change(double lr) { return; }
	void add_change(const int t_num, const int len) { return; }
	void Save() { return; }
	void SaveCsv(ofstream& file) { return; }
	void ReadCsv(ifstream& file) { return; }
};
enum ForwardMDWay { Weight,Add };//锟斤拷锟斤拷前锟津传诧拷锟侥分诧�?锟斤拷锟斤拷戏锟绞�
enum BackwardMDWay { BasicOnWeight,BasicOnOut,NoOps };//锟斤拷锟矫凤拷锟津传诧拷锟侥分诧�?锟斤拷锟斤拷系姆锟绞�?

enum CNN_Train { ENABLE, DISABLE };//锟角凤拷锟斤拷锟斤拷锟斤拷锟斤拷锟剿诧拷锟斤拷锟斤拷锟斤拷锟斤拷谋锟�?
class CNN1DLayer :public BasicLayer
	//锟斤拷一维锟斤拷锟斤拷锟侥撅拷锟斤拷锟斤�?
{
public:
	int in_num, out_num, //锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷
		Core_nn, thread_num,  step;//锟斤拷锟斤拷锟剿边筹拷锟斤拷锟竭筹拷锟斤拷锟斤拷锟斤拷锟斤拷锟剿诧拷锟斤�?
	Vector Core, * dCore, * dCore_sum, dCore_total_sum, Core_final, Core_T,//锟斤拷锟斤拷锟剿ｏ拷锟斤拷锟竭程碉拷前锟斤拷锟斤拷锟皆撅拷锟斤拷锟剿碉拷锟捷度ｏ拷锟斤拷锟竭程对撅拷锟斤拷锟剿碉拷锟捷度和ｏ拷锟斤拷锟斤拷锟竭程对撅拷锟斤拷锟剿碉拷锟捷度和ｏ拷锟斤拷锟斤拷木锟斤拷锟斤拷耍锟斤拷锟斤拷锟斤拷锟阶�锟斤拷
		b,  * db, * db_sum, db_total_sum, b_final,//偏锟矫ｏ拷锟斤拷锟竭程碉拷前锟斤拷锟斤拷锟斤拷偏锟矫碉拷锟捷度ｏ拷锟斤拷锟竭程讹拷偏锟矫碉拷锟捷度和ｏ拷锟斤拷锟斤拷锟竭程讹拷偏锟矫碉拷锟捷度和ｏ拷锟斤拷锟斤拷锟狡�锟斤拷
		* z, * h, * h_back, * x;//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟侥凤拷锟津传伙拷锟捷度ｏ拷锟斤拷锟斤拷锟斤拷锟斤拷
	CNN_Train t;//锟斤拷锟斤拷锟斤拷锟斤拷
	AdamVector optCore,optb;//锟皆撅拷锟斤拷锟斤拷锟脚伙拷锟斤拷锟斤拷锟斤拷偏锟斤拷锟脚伙拷锟斤拷
	OptimizerChoose opt;//锟脚伙拷锟斤拷选锟斤拷
	Bias bias;
	void (*active)(Vector&, Vector&);//锟斤拷锟筋函锟斤拷选锟斤拷
	CNN1DLayer(int Core_n, int in_n, int st, void (*new_active)(Vector&, Vector&),Bias bi, const int t_num,OptimizerChoose o, RandomNum& ra);
	void lock() { t = DISABLE; }//锟斤拷锟斤拷锟斤拷锟剿ｏ拷使锟斤拷锟斤拷锟剿诧拷锟斤拷锟诫反锟津传诧拷锟侥诧拷锟斤拷锟侥憋拷
	void set_Core(double* set);
	void finish();
	void add_change(const int t_num, const int len);
	void change(double lr);
	void Save();
	void clear();
	void all_clear();
	Vector& back_x(const int t_num);
	Vector& back_h(const int t_num) { return h[t_num]; }
	void train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num);
	Vector& forward_h(const int t_num) { return h[t_num]; }
	void forward(Vector& last_h, int t_num);
	void SaveCsv(ofstream& file);
	void ReadCsv(ifstream& file);
};
class CNN2DLayer :public BasicLayer
	//锟皆讹拷维锟斤拷锟斤拷木锟斤拷锟斤拷锟�
{
public:
	Matrix  Core, * dCore, * dCore_sum,dCore_total_sum, Core_final, Core_T;//锟斤拷锟斤拷锟剿ｏ拷锟斤拷锟竭程碉拷前锟斤拷锟斤拷锟皆撅拷锟斤拷锟剿碉拷锟捷度ｏ拷锟斤拷锟竭程对撅拷锟斤拷锟剿碉拷锟捷度和ｏ拷锟斤拷锟斤拷锟竭程对撅拷锟斤拷锟剿碉拷锟捷度和ｏ拷锟斤拷锟斤拷木锟斤拷锟斤拷耍锟斤拷锟斤拷锟斤拷锟阶�锟斤拷
	Vector* z,*h, * h_back, * x, * x_afterpad,//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟侥凤拷锟津传伙拷锟捷度ｏ拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤�?
		b, * db, * db_sum, db_total_sum, b_final;//偏锟矫ｏ拷锟斤拷锟竭程碉拷前锟斤拷锟斤拷锟斤拷偏锟矫碉拷锟捷度ｏ拷锟斤拷锟竭程讹拷偏锟矫碉拷锟捷度和ｏ拷锟斤拷锟斤拷锟竭程讹拷偏锟矫碉拷锟捷度和ｏ拷锟斤拷锟斤拷锟狡�锟斤拷
	int Core_nn, thread_num, step, pad,//锟斤拷锟斤拷锟剿边筹拷锟斤拷锟竭筹拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷模
		out_row, out_column,  out_back_row, out_back_column,//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟襟传伙拷锟捷讹拷锟斤拷锟斤拷锟斤拷锟斤拷锟襟传伙拷锟捷讹拷锟斤拷锟斤拷
		in_row, in_column, in_row_afterpad, in_column_afterpad;//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤�?
	CNN_Train t;//锟斤拷锟斤拷锟斤拷锟斤拷
	OptimizerChoose opt;//锟脚伙拷锟斤拷选锟斤拷
	AdamMatrix optCore;//锟皆撅拷锟斤拷锟斤拷锟脚伙拷锟斤�?
	AdamVector optb;//锟斤拷偏锟斤拷锟脚伙拷锟斤拷
	Bias bias;
	void (*active)(Vector&, Vector&);//锟斤拷锟筋函锟斤拷选锟斤拷
	CNN2DLayer(int Core_n, int in_r, int in_c, int st,int p, void(*new_active)(Vector&, Vector&), Bias bi, const int t_num,OptimizerChoose o, RandomNum& ra);
	CNN2DLayer() { return; }
	void Init(int Core_n, int in_r, int in_c, int st, int p, void(*new_active)(Vector&, Vector&), Bias bi, const int t_num, OptimizerChoose o, RandomNum& ra);
	void lock() { t = DISABLE; }
	void set_Core(double* set);
	void Save();
	void Core_to_CoreT();
	void add_change(const int t_num, const int len);
	void change(double lr);
	void finish();
	void all_clear();
	void clear();
	Vector& back_x( const int t_num);
	Vector& back_h(const int t_num) { return h[t_num]; }
	void train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num);
	Vector& forward_h(int t_num) { return h[t_num]; }
	void forward(Vector& last_h, int t_num);
	void SaveCsv(ofstream& file);
	void ReadCsv(ifstream& file);
	void Pad(int t_num);
};
class CNN3DLayer :public BasicLayer
	//锟皆讹拷通锟斤拷锟斤拷锟斤拷木锟斤拷锟斤拷锟�?
	//Core[锟皆第硷拷锟斤拷锟斤拷锟酵�锟斤拷锟斤拷][锟皆第硷拷锟斤拷锟斤拷锟斤拷通锟斤拷]锟斤拷dCore[锟竭筹拷锟斤拷][锟皆第硷拷锟斤拷锟斤拷锟酵�锟斤拷][锟皆第硷拷锟斤拷锟斤拷锟斤拷通锟斤拷]锟斤拷锟斤拷锟斤拷锟斤拷锟斤�?
{
public:
	Matrix** Core, *** dCore, *** dCore_sum, ** dCore_total_sum, ** Core_final, ** Core_T;//锟斤拷锟斤拷锟剿ｏ拷锟斤拷锟竭程碉拷前锟斤拷锟斤拷锟皆撅拷锟斤拷锟剿碉拷锟捷度ｏ拷锟斤拷锟竭程对撅拷锟斤拷锟剿碉拷锟捷度和ｏ拷锟斤拷锟斤拷锟竭程对撅拷锟斤拷锟剿碉拷锟捷度和ｏ拷锟斤拷锟斤拷木锟斤拷锟斤拷耍锟斤拷锟斤拷锟斤拷锟阶�锟斤拷
	Vector* z, * h, * h_back, * x, * x_afterpad,//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟侥凤拷锟津传伙拷锟捷度ｏ拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤�?
		b, * db, * db_sum, db_total_sum, b_final;//偏锟矫ｏ拷锟斤拷锟竭程碉拷前锟斤拷锟斤拷锟斤拷偏锟矫碉拷锟捷度ｏ拷锟斤拷锟竭程讹拷偏锟矫碉拷锟捷度和ｏ拷锟斤拷锟斤拷锟竭程讹拷偏锟矫碉拷锟捷度和ｏ拷锟斤拷锟斤拷锟狡�锟斤拷
	int Core_nn, thread_num, step, pad, in_channel, out_channel,//锟斤拷锟斤拷锟剿边筹拷锟斤拷锟竭筹拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷模锟斤拷锟斤拷锟斤拷通锟斤拷锟斤拷锟斤拷锟斤拷锟酵�锟斤拷锟斤拷
		out_row, out_column, out_back_row, out_back_column,//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟襟传伙拷锟捷讹拷锟斤拷锟斤拷锟斤拷锟斤拷锟襟传伙拷锟捷讹拷锟斤拷锟斤拷
		in_row, in_column, in_row_afterpad, in_column_afterpad;//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤�?
	OptimizerChoose opt;//锟脚伙拷锟斤拷选锟斤拷
	AdamMatrix** optCore;//锟皆撅拷锟斤拷锟斤拷锟脚伙拷锟斤�?
	AdamVector optb;//锟斤拷偏锟斤拷锟脚伙拷锟斤拷
	Bias bias;
	void (*active)(Vector&, Vector&);//锟斤拷锟筋函锟斤拷选锟斤拷
	CNN3DLayer(int Core_n, int in_r, int in_c, int in_chan, int out_chan, int st, int p, void(*new_active)(Vector&, Vector&),Bias bi, const int t_num, OptimizerChoose o, RandomNum& ra);
	void Save();
	void Core_to_CoreT();
	void add_change(const int t_num, const int len);
	void change(double lr);
	void finish();
	void all_clear();
	void clear();
	Vector& back_x(const int t_num);
	Vector& back_h(const int t_num) { return h[t_num]; }
	void train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num);
	Vector& forward_h(int t_num) { return h[t_num]; }
	void forward(Vector& last_h, int t_num);
	void SaveCsv(ofstream& file);
	void ReadCsv(ifstream& file);
	void Pad(int t_num);
};
class RevolveCNN3DLayer :public BasicLayer
{
public:
	CNN3DLayer cnn;//锟节诧拷使锟矫碉拷锟斤拷通锟斤拷锟斤拷锟斤拷
	Vector* x;//锟斤拷锟斤拷锟斤拷锟斤拷
	int Core_nn, thread_num, step, pad, in_channel, out_channel,//锟斤拷锟斤拷锟剿边筹拷锟斤拷锟竭筹拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷模锟斤拷锟斤拷锟斤拷通锟斤拷锟斤拷锟斤拷锟斤拷锟酵�锟斤拷锟斤拷
		in_row, in_column;//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤�?
	OptimizerChoose opt;//锟脚伙拷锟斤拷选锟斤拷
	Bias bias;
	void (*active)(Vector&, Vector&);//锟斤拷锟筋函锟斤拷选锟斤拷
	RevolveCNN3DLayer(int Core_n, int in_r, int in_c, int in_chan, int out_chan, int st, int p, void(*new_active)(Vector&, Vector&), Bias bi, const int t_num, OptimizerChoose o, RandomNum& ra);
	void Save() {cnn.Save();}
	void Core_to_CoreT() { cnn.Core_to_CoreT(); }
	void add_change(const int t_num, const int len) { cnn.add_change(t_num, len); }
	void change(double lr) { cnn.change(lr); }
	void finish() { cnn.finish(); }
	void all_clear() { cnn.all_clear(); }
	void clear() { cnn.clear(); }
	Vector& back_x(const int t_num);
	Vector& back_h(const int t_num) { return cnn.back_h(t_num); }
	void train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num);
	Vector& forward_h(int t_num) { return cnn.forward_h(t_num); }
	void forward(Vector& last_h, int t_num);
	void SaveCsv(ofstream& file) { cnn.SaveCsv(file); }
	void ReadCsv(ifstream& file) { cnn.ReadCsv(file); }
	void Pad(int t_num) { cnn.Pad(t_num); }
};
class SepCNN3DLayer :public BasicLayer
{
public:
	CNN3DLayer conv1x1;				// 1x1鍗囬�氶亾鍗风�?
	CNN3DLayer** conv_dw;				// per-channel鍗风Н鎸囬拡鏁扮粍[out_chan]
	Vector* h, * x;					// 杈撳嚭鍜岃緭鍏�
	int in_chan, out_chan;
	int thread_num;
	int in_row, in_col, out_row, out_col;
	int Core_n, step, pad;
	void (*active)(Vector&, Vector&);
	Bias bias;
	OptimizerChoose opt;

	SepCNN3DLayer(int Core_n, int in_r, int in_c, int in_chan, int out_chan,
		int st, int p, void(*new_active)(Vector&, Vector&), Bias bi,
		int t_num, OptimizerChoose o, RandomNum& ra);
	~SepCNN3DLayer() { if (conv_dw) { for (int i = 0; i < out_chan; i++) delete conv_dw[i]; delete[] conv_dw; conv_dw = nullptr; } delete[] h; delete[] x; h = nullptr; x = nullptr; }

	Vector& back_x(const int t_num) { return x[t_num]; }
	Vector& back_h(const int t_num) { return h[t_num]; }
	Vector& forward_h(const int t_num) { return h[t_num]; }
	void train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num);
	void forward(Vector& last_h, int t_num);
	void clear();
	void finish();
	void change(double lr);
	void add_change(const int t_num, const int len);
	void Save();
	void SaveCsv(ofstream& file);
	void ReadCsv(ifstream& file);
};

class CNN2DRectLayer :public BasicLayer
{
public:
	Matrix  Core, * dCore, * dCore_sum, dCore_total_sum, Core_final, Core_T;
	Vector* z, * h, * h_back, * x, * x_afterpad,
		b, * db, * db_sum, db_total_sum, b_final;
	int kernel_row, kernel_col, thread_num, step, pad,
		out_row, out_column, out_back_row, out_back_column,
		in_row, in_column, in_row_afterpad, in_column_afterpad;
	CNN_Train t;
	OptimizerChoose opt;
	AdamMatrix optCore;
	AdamVector optb;
	Bias bias;
	void (*active)(Vector&, Vector&);
	CNN2DRectLayer(int k_row, int k_col, int in_r, int in_c, int st, int p, void(*new_active)(Vector&, Vector&), Bias bi, const int t_num, OptimizerChoose o, RandomNum& ra);
	CNN2DRectLayer() { return; }
	void Init(int k_row, int k_col, int in_r, int in_c, int st, int p, void(*new_active)(Vector&, Vector&), Bias bi, const int t_num, OptimizerChoose o, RandomNum& ra);
	void lock() { t = DISABLE; }
	void set_Core(double* set);
	void Save();
	void Core_to_CoreT();
	void add_change(const int t_num, const int len);
	void change(double lr);
	void finish();
	void all_clear();
	void clear();
	Vector& back_x(const int t_num);
	Vector& back_h(const int t_num) { return h[t_num]; }
	void train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num);
	Vector& forward_h(int t_num) { return h[t_num]; }
	void forward(Vector& last_h, int t_num);
	void SaveCsv(ofstream& file);
	void ReadCsv(ifstream& file);
	void Pad(int t_num);
};

class SmallCNN3DLayer :public BasicLayer
{
public:
	CNN3DLayer conv_expand;
	int in_chan, out_chan, t;
	int thread_num;
	int in_row, in_col, mid_row, mid_col, out_row, out_col;
	int Core_n, step, pad;
	int expanded_chan;
	CNN3DLayer conv_project;
	CNN2DRectLayer** conv_1xk;
	CNN2DRectLayer** conv_kx1;
	Vector* h, * x;
	void (*active)(Vector&, Vector&);
	Bias bias;
	OptimizerChoose opt;

	SmallCNN3DLayer(int Core_n, int in_r, int in_c, int in_chan, int out_chan, int t,
		int st, int p, void(*new_active)(Vector&, Vector&), Bias bi,
		int t_num, OptimizerChoose o, RandomNum& ra);
	~SmallCNN3DLayer();

	Vector& back_x(const int t_num) { return x[t_num]; }
	Vector& back_h(const int t_num) { return h[t_num]; }
	Vector& forward_h(const int t_num) { return h[t_num]; }
	void train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num);
	void forward(Vector& last_h, int t_num);
	void clear();
	void finish();
	void change(double lr);
	void add_change(const int t_num, const int len);
	void Save();
	void SaveCsv(ofstream& file);
	void ReadCsv(ifstream& file);
};

class ChannelAttentionLayer :public BasicLayer
	//通锟斤拷注锟斤拷锟斤拷锟斤拷
{
public:
	int channel, in_num,thread_num;//通锟斤拷锟斤拷锟斤拷每锟斤拷通锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟竭筹拷锟斤�?
	Vector *x, *h,*pool,*weight;//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟狡斤拷锟斤拷鼗锟斤拷锟斤拷锟斤拷锟酵�锟斤拷权锟斤拷锟斤拷锟斤拷
	LinerLayer first, second;//锟截伙拷锟斤拷锟揭伙拷锟饺�锟斤拷锟接ｏ拷锟节讹拷锟斤拷全锟斤拷锟斤�?
	OptimizerChoose opt;//锟脚伙拷锟斤拷选锟斤拷
	ChannelAttentionLayer(int in_n, int chan, int t_num, OptimizerChoose o, RandomNum& ra);
	Vector& back_x(const int t_num) { return x[t_num]; }//锟斤拷锟津传诧拷时锟斤拷锟姐并锟斤拷锟截讹拷x锟侥碉拷锟斤�?
	Vector& back_h(const int t_num) { return h[t_num]; }//锟斤拷锟津传诧拷时锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷前锟津传诧拷时锟斤拷锟斤拷锟斤拷锟斤拷习姹撅拷锟斤拷锟斤拷锟斤拷坪锟斤拷锟酵�锟斤拷锟芥本锟斤拷锟铰憋拷锟斤拷锟斤拷)
	void train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num);//锟斤拷锟津传诧拷时锟斤拷锟姐本锟斤拷锟斤拷锟斤拷锟斤拷牡锟斤拷锟�?
	Vector& forward_h(const int t_num) { return h[t_num]; }//前锟津传诧拷时锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟�?
	void forward(Vector& last_h, int t_num);//前锟津传诧拷时锟斤拷锟姐本锟斤拷锟斤拷锟�?
	void clear();//锟斤拷毡锟斤拷锟斤拷锟斤拷锟竭筹拷锟桔计碉拷锟斤拷锟侥憋拷锟斤拷锟斤拷锟较版本锟斤拷锟斤拷锟斤拷锟狡猴拷锟斤拷通锟斤拷锟芥本锟斤拷锟铰憋拷锟斤拷锟斤拷)
	void finish();//锟斤拷锟斤拷训锟斤拷锟阶段ｏ拷锟酵凤拷锟诫反锟津传诧拷锟斤拷氐谋锟斤拷锟斤拷占洌�锟斤拷锟斤拷锟斤拷前锟津传诧拷时锟斤拷使锟矫憋拷锟斤拷锟斤拷牟锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷牟锟斤拷锟�?
	void change(double lr);//锟斤拷锟斤拷锟捷度撅拷锟斤拷锟脚伙拷锟斤拷锟脚伙拷锟斤拷谋锟斤拷锟斤�?
	void add_change(const int t_num, const int len);//锟斤拷锟斤拷前锟斤拷锟斤拷锟斤拷锟斤拷玫锟斤拷锟斤拷锟斤拷奂拥锟斤拷奂票锟斤拷锟斤拷锟�
	void Save();//锟斤拷锟芥当前锟斤拷锟轿诧拷锟斤�?
	void SaveCsv(ofstream& file);//锟斤拷锟斤拷前锟斤拷锟斤拷锟斤拷锟斤拷娴絚sv锟侥硷拷锟斤�?
	void ReadCsv(ifstream& file);//锟斤拷csv锟侥硷拷锟叫讹拷取锟斤拷前锟斤拷锟斤拷锟�?
};

class LayerNormalizationLayer:public BasicLayer
	//锟皆碉拷通锟斤拷锟侥癸拷一锟斤拷锟斤拷锟斤�?
	//锟斤拷锟斤拷为x=N(x),h=gama*x+bias,N为锟斤拷一锟斤�?
{
public:
	Vector *h,*x;//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟�
	double gama, * dgama, * dgama_sum, dgama_total_sum, gama_final,//gama值锟斤拷锟斤拷锟竭程碉拷前锟斤拷锟斤拷锟斤拷gama锟斤拷锟捷度ｏ拷锟斤拷锟竭程讹拷gama锟斤拷锟捷度和ｏ拷锟斤拷锟斤拷锟竭程讹拷gama锟斤拷锟捷度和ｏ拷锟斤拷锟斤拷锟絞ama
		bias,*dbias,*dbias_sum, dbias_total_sum, bias_final,//bias值锟斤拷锟斤拷锟竭程碉拷前锟斤拷锟斤拷锟斤拷bias锟斤拷锟捷度ｏ拷锟斤拷锟竭程讹拷bias锟斤拷锟捷度和ｏ拷锟斤拷锟斤拷锟竭程讹拷bias锟斤拷锟捷度和ｏ拷锟斤拷锟斤拷锟絙ias
		*average,//锟皆碉拷前锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷木锟街碉拷锟斤拷锟斤拷锟侥撅拷�?
		*stdev;//锟皆碉拷前锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷谋锟阶硷拷睿�锟斤拷锟斤拷谋锟阶硷拷锟�?
	int in_num,thread_num;//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷叱锟斤拷锟�
	OptimizerChoose opt;//锟脚伙拷锟斤拷选锟斤拷
	Adamdouble optgama,optbias;//锟斤拷gama锟斤拷锟脚伙拷锟斤拷锟斤拷锟斤拷bias锟斤拷锟脚伙拷锟斤拷
	LayerNormalizationLayer(const int in_n, const int t_num, OptimizerChoose o);
	Vector& back_x(const int t_num) { return x[t_num]; }
	Vector& back_h(const int t_num) { return h[t_num]; }
	void train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num);
	Vector& forward_h(const int t_num) { return h[t_num]; }
	void forward(Vector& last_h, int t_num);
	void clear();
	void finish();
	void change(double lr);
	void add_change(const int t_num, const int len);
	void Save();
	void SaveCsv(ofstream& file);
	void ReadCsv(ifstream& file);
};
class MoreChannelNormalizationLayer :public BasicLayer
	//锟皆讹拷通锟斤拷锟侥癸拷一锟斤拷锟斤拷锟斤拷锟斤拷每锟斤拷通锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤�?
	//锟斤拷锟斤拷为x=N(x),h=gama*x+bias,N为锟斤拷一锟斤�?
{
public:
	Vector  * h, * x;//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟�
	double *gama, ** dgama, ** dgama_sum, * dgama_total_sum, * gama_final, //gama值锟斤拷锟斤拷锟竭程碉拷前锟斤拷锟斤拷锟斤拷gama锟斤拷锟捷度ｏ拷锟斤拷锟竭程讹拷gama锟斤拷锟捷度和ｏ拷锟斤拷锟斤拷锟竭程讹拷gama锟斤拷锟捷度和ｏ拷锟斤拷锟斤拷锟絞ama
		*bias, ** dbias, ** dbias_sum, * dbias_total_sum, *bias_final,//bias值锟斤拷锟斤拷锟竭程碉拷前锟斤拷锟斤拷锟斤拷bias锟斤拷锟捷度ｏ拷锟斤拷锟竭程讹拷bias锟斤拷锟捷度和ｏ拷锟斤拷锟斤拷锟竭程讹拷bias锟斤拷锟捷度和ｏ拷锟斤拷锟斤拷锟絙ias
		 **average,//锟皆碉拷前锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷木锟街碉拷锟斤拷锟斤拷锟侥撅拷�?
		** stdev;//锟皆碉拷前锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷谋锟阶硷拷睿�锟斤拷锟斤拷谋锟阶硷拷锟�?
	int in_num, thread_num,channel;//每锟斤拷通锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷叱锟斤拷锟斤拷锟酵�锟斤拷锟斤拷
	OptimizerChoose opt;//锟脚伙拷锟斤拷选锟斤拷
	Adamdouble *optgama, *optbias;//锟斤拷gama锟斤拷锟脚伙拷锟斤拷锟斤拷锟斤拷bias锟斤拷锟脚伙拷锟斤拷
	MoreChannelNormalizationLayer(const int in_chan,const int in_n, const int t_num, OptimizerChoose o);
	Vector& back_x(const int t_num) { return x[t_num]; }
	Vector& back_h(const int t_num) { return h[t_num]; }
	void train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num);
	Vector& forward_h(const int t_num) { return h[t_num]; }
	void forward(Vector& last_h, int t_num);
	void clear();
	void finish();
	void change(double lr);
	void add_change(const int t_num, const int len);
	void Save();
	void SaveCsv(ofstream& file);
	void ReadCsv(ifstream& file);
};

enum TransformerDivWay{normal,Vision,ChannelVision};
class TransformerLayer :public BasicLayer
{
public:
	//Matrix q, * dq, * dq_sum, dq_total_sum, k, * dk, * dk_sum, dk_total_sum, v, * dv, * dv_sum, dv_total_sum;
	LinerLayer q, k, v;
	int row, column;
	Vector** afterq, ** afterk, ** afterv;
	Vector *x, **z,**softz, *h;
	Vector** divx,**divh,*tmpv;
	Vector** tmpk,*tmpq;
	int in_len,thread_num,cut_len;
	int in_row, in_column, cut_row, cut_column;
	int out_row, out_column,out_len;
	int out_cut_row, out_cut_column, out_cut_len;
	int channel;
	int cut_num;
	int cut_num_column,cut_num_row;
	TransformerDivWay way;
	bool Hid;
	bool use_rotary_encode;
	bool use_rotary_decode;
	Bias bias;
	TransformerLayer(int len, int matrow, int divl, int outl, bool hid, int t_num, OptimizerChoose o, RandomNum& ra, bool rotary_encode = false, bool rotary_decode = false);
	TransformerLayer(int inr, int inc, int matrow, int divr, int divc,int outr,int outc, bool hid, int t_num, OptimizerChoose o, RandomNum& ra, bool rotary_encode = false, bool rotary_decode = false);
	TransformerLayer(int inr, int inc, int chan,int matrow, int divr, int divc, int outr, int outc, bool hid, int t_num, OptimizerChoose o, RandomNum& ra, bool rotary_encode = false, bool rotary_decode = false);
	Vector& back_x(const int t_num) { return x[t_num]; }//锟斤拷锟津传诧拷时锟斤拷锟姐并锟斤拷锟截讹拷x锟侥碉拷锟斤�?
	Vector& back_h(const int t_num) { return h[t_num]; }//锟斤拷锟津传诧拷时锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷前锟津传诧拷时锟斤拷锟斤拷锟斤拷锟斤拷习姹撅拷锟斤拷锟斤拷锟斤拷坪锟斤拷锟酵�锟斤拷锟芥本锟斤拷锟铰憋拷锟斤拷锟斤拷)
	void train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num);
	Vector& forward_h(const int t_num) {return h[t_num];}//前锟津传诧拷时锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟�?
	void forward(Vector& last_h, int t_num);
	void clear()
	{
		q.clear();
		k.clear();
		v.clear();
	}
	void finish();
	void change(double lr)
	{
		q.change(lr);
		k.change(lr);
		v.change(lr);
	}
	void add_change(const int t_num, const int len)
	{
		q.add_change(t_num,len);
		k.add_change(t_num,len);
		v.add_change(t_num,len);
	}
	void Save()
	{
		q.Save();
		k.Save();
		v.Save();
	}
	void SaveCsv(ofstream& file)
	{
		q.SaveCsv(file);
		k.SaveCsv(file);
		v.SaveCsv(file);
	}
	void ReadCsv(ifstream& file) {
		q.ReadCsv(file);
		k.ReadCsv(file);
		v.ReadCsv(file);
	}
};
class MoreHeadTransformerLayer :public BasicLayer
{
public:
	//Matrix q, * dq, * dq_sum, dq_total_sum, k, * dk, * dk_sum, dk_total_sum, v, * dv, * dv_sum, dv_total_sum;
	LinerLayer *q, *k, *v;
	int row, column;
	Vector*** afterq, *** afterk, *** afterv;
	Vector* x, *** z, *** softz, * h;
	Vector** divx, *** divh_head,**divh, * tmpv;
	Vector** tmpk, * tmpq;
	int in_len, thread_num, cut_len;
	int in_row, in_column, cut_row, cut_column;
	int out_row, out_column, out_len;
	int out_cut_row, out_cut_column, out_cut_len;
	int channel;
	int cut_num;
	int cut_num_column,cut_num_row;
	int head;
	TransformerDivWay way;
	bool Hid;
	bool use_rotary_encode;
	bool use_rotary_decode;
	MoreHeadTransformerLayer(int len, int matrow, int divl,int hd, int outl, bool hid, int t_num, OptimizerChoose o, RandomNum& ra, bool rotary_encode = false, bool rotary_decode = false);
	MoreHeadTransformerLayer(int inr, int inc, int matrow, int divr, int divc, int outr, int outc, int hd, bool hid, int t_num, OptimizerChoose o, RandomNum& ra, bool rotary_encode = false, bool rotary_decode = false);
	MoreHeadTransformerLayer(int inr, int inc, int chan, int matrow, int divr, int divc, int outr, int outc, int hd, bool hid, int t_num, OptimizerChoose o, RandomNum& ra, bool rotary_encode = false, bool rotary_decode = false);
	Vector& back_x(const int t_num) { return x[t_num]; }//锟斤拷锟津传诧拷时锟斤拷锟姐并锟斤拷锟截讹拷x锟侥碉拷锟斤�?
	Vector& back_h(const int t_num) { return h[t_num]; }//锟斤拷锟津传诧拷时锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷前锟津传诧拷时锟斤拷锟斤拷锟斤拷锟斤拷习姹撅拷锟斤拷锟斤拷锟斤拷坪锟斤拷锟酵�锟斤拷锟芥本锟斤拷锟铰憋拷锟斤拷锟斤拷)
	void train(Vector& next_x, Matrix& tmp, const double lamda, const int t_num);
	Vector& forward_h(const int t_num) { return h[t_num]; }//前锟津传诧拷时锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟�?
	void forward(Vector& last_h, int t_num);
	void clear()
	{
		for(int i=0;i<head;i++)
		{
			q[i].clear();
			k[i].clear();
			v[i].clear();
		}
	}
	void finish();
	void change(double lr)
	{
		for (int i = 0; i < head; i++)
		{
			q[i].change(lr);
			k[i].change(lr);
			v[i].change(lr);
		}
	}
	void add_change(const int t_num, const int len)
	{
		for (int i = 0; i < head; i++)
		{
			q[i].add_change(t_num, len);
			k[i].add_change(t_num, len);
			v[i].add_change(t_num, len);
		}
	}
	void Save()
	{
		for (int i = 0; i < head; i++)
		{
			q[i].Save();
			k[i].Save();
			v[i].Save();
		}
	}
	void SaveCsv(ofstream& file)
	{
		for (int i = 0; i < head; i++)
		{
			q[i].SaveCsv(file);
			k[i].SaveCsv(file);
			v[i].SaveCsv(file);
		}
	}
	void ReadCsv(ifstream& file) 
	{
		for (int i = 0; i < head; i++)
		{
			q[i].ReadCsv(file);
			k[i].ReadCsv(file);
			v[i].ReadCsv(file);
		}
	}
};

void clear(BasicLayer**pbl,const int bl_num);//统一锟斤拷锟斤拷锟斤拷锟叫诧拷锟絚lear()锟斤拷锟斤拷
void finish(BasicLayer** pbl, const int bl_num); // 统一锟斤拷锟斤拷锟斤拷锟叫诧拷锟絝inish()锟斤拷锟斤拷
void Save(BasicLayer** pbl, const int bl_num); // 统一锟斤拷锟斤拷锟斤拷锟叫诧拷锟絊ave()锟斤拷锟斤拷
void change(BasicLayer** pbl, const int bl_num,double lr);// 统一锟斤拷锟斤拷锟斤拷锟叫诧拷锟絚hange()锟斤拷锟斤拷
void add_change(BasicLayer** pbl, const int bl_num,const int t_num, const int len);// 统一锟斤拷锟斤拷锟斤拷锟叫诧拷锟絘dd_change()锟斤拷锟斤拷
void SaveCsv(BasicLayer** pbl, const int bl_num,ofstream&file);// 统一锟斤拷锟斤拷锟斤拷锟叫诧拷锟絊aveCsv()锟斤拷锟斤拷
void ReadCsv(BasicLayer** pbl, const int bl_num, ifstream& file);// 统一锟斤拷锟斤拷锟斤拷锟叫诧拷锟絉eadCsv()锟斤拷锟斤拷

void RElU(Vector& y, Vector& x);//RElU锟斤拷锟筋函锟斤�?
void sigmoid(Vector& y, Vector& x);//sigmoid锟斤拷锟筋函锟斤�?
void RElUV2(Vector& y, Vector& x);
void Tanh(Vector& y, Vector& x);
void softmax(Vector& y, Vector& x);//softmax锟斤拷锟筋函锟斤�?
void Liner(Vector& y, Vector& x);//Liner锟斤拷锟筋函锟斤拷锟斤拷锟斤拷锟斤拷使锟矫硷拷锟筋函锟斤�?
void LogRElU(Vector& y, Vector& x);//LogReLU activation function, x>=0: x, x<0: -ln(-x+1)


void one_out(Vector& y_hat);//锟斤拷y_hat锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷为1锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟轿�0
void one_out(Vector& y_hat, int* y);//锟斤拷y_hat锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷为1锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟轿�0锟斤拷锟斤拷锟斤拷锟斤拷娴統锟斤�?
void one_zero_out(Vector& y_hat, const double gate=0.5);//锟斤拷锟斤拷值锟斤拷小锟斤拷gate锟斤拷锟较碉拷锟斤拷锟斤拷为1锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟轿�0

double BinaryLoss(Vector& Y, Vector& Y_hat);//锟斤拷锟姐交锟斤拷锟斤拷锟斤拷失锟斤拷锟斤拷
double BinaryLoss(int* Y, Vector& Y_hat);//锟斤拷锟姐交锟斤拷锟斤拷锟斤拷失锟斤拷锟斤拷
double BinaryLoss(Vector* Y, Vector* Y_hat, int len);//锟斤拷锟姐交锟斤拷锟斤拷锟斤拷失锟斤拷锟斤拷
double Loss(Vector& Y, Vector& Y_hat);//锟斤拷锟斤拷锟斤拷失锟斤拷锟斤拷
double Loss(Vector* Y, Vector* Y_hat, int len);//锟斤拷锟斤拷锟斤拷失锟斤拷锟斤拷

void forward(BasicLayer& input, BasicLayer& output, const int thread_num);//锟斤拷锟斤拷锟斤拷前锟津传诧�?
void forward(Vector& input, BasicLayer& output, const int thread_num);//锟斤拷锟斤拷锟斤拷锟斤拷前锟津传诧拷
void forward_div(BasicLayer& input, BasicLayer** output, const int output_num, ForwardMDWay w, double* weight, const int thread_num);//锟斤拷锟斤拷远锟斤拷锟角帮拷虼�诧拷锟斤拷锟斤拷锟斤拷锟节残诧拷锟斤拷录x锟斤�?
void forward_cut_div(BasicLayer& input, BasicLayer** output, const int output_num, const int in_num,int* weight, const int thread_num);
void forward_mix(BasicLayer** input, const int input_num, BasicLayer& output, ForwardMDWay w, double* weight, const int thread_num);//锟斤拷锟皆碉拷锟斤拷锟角帮拷虼�诧拷锟斤拷锟斤拷锟斤拷锟节残诧拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷樱锟�
void forward_ass_mix(BasicLayer** input, const int input_num, const int in_num, int* weight, BasicLayer& output, const int thread_num);//锟斤拷锟皆碉拷锟斤拷锟角帮拷虼�诧拷锟斤拷锟斤拷使锟斤拷锟斤拷佣锟绞癸拷锟酵肺财达拷樱锟斤拷锟斤拷AssemblyLayer使锟斤拷

#ifdef __USINGCUBLAS_
void forward(BasicLayer& input, BasicLayer& output, CublasTools& cu, const int thread_num);//锟斤拷锟斤拷锟斤拷前锟津传诧�?
void forward(Vector& input, BasicLayer& output,  CublasTools& cu, const int thread_num);//锟斤拷锟斤拷锟斤拷锟斤拷前锟津传诧拷
void forward_div(BasicLayer& input, BasicLayer** output, const int output_num, ForwardMDWay w, double* weight,  CublasTools& cu, const int thread_num);//锟斤拷锟斤拷远锟斤拷锟角帮拷虼�诧拷锟斤拷锟斤拷锟斤拷锟节残诧拷锟斤拷录x锟斤�?
void forward_mix(BasicLayer** input, const int input_num, BasicLayer& output, ForwardMDWay w, double* weight,  CublasTools& cuconst ,int thread_num);//锟斤拷锟皆碉拷锟斤拷锟角帮拷虼�诧拷锟斤拷锟斤拷锟斤拷锟节残诧拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷樱锟�
#endif

void dropout(Vector& output, const double pro, const int t_num, RandomNum& ra);//锟皆达拷锟斤拷锟給utput锟斤拷锟斤拷锟斤拷锟斤拷dropout锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷屑锟斤拷詈�锟斤拷RElU锟斤拷sigmoid锟侥诧拷使锟斤拷

void backward(BasicLayer& now, BasicLayer& next, Matrix& tmp, const double lamda, const int thread_num);//锟斤拷锟斤拷锟街�锟斤拷姆锟斤拷虼�诧拷
void backward(BasicLayer& now, Vector& next, Matrix& tmp, const double lamda, const int thread_num);//锟斤拷锟斤拷锟斤拷锟街�锟斤拷姆锟斤拷虼�诧�?
void backward_div(BasicLayer** now, const int now_num, BasicLayer& next,  BackwardMDWay w, double* weight, Matrix& tmp, const double lamda, const int thread_num);//锟斤拷锟斤拷远锟斤拷姆锟斤拷虼�诧拷锟斤拷锟界将锟捷度达拷锟斤拷锟叫诧拷悖�
void backward_mix(BasicLayer& now, BasicLayer** next, const int next_num, BackwardMDWay w, double* weight, Matrix& tmp, const double lamda, const int thread_num);//锟斤拷锟皆碉拷锟斤拷姆锟斤拷虼�诧拷锟斤拷锟界将锟叫诧拷锟斤拷荻锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟接ｏ�?
void backward_ass_mix(BasicLayer& now, BasicLayer** next, const int next_num,const int in_num,  int* weight, Matrix& tmp, const double lamda, const int thread_num);
void backward_cut_div(BasicLayer** now, const int input_num, const int in_num, int* weight,BasicLayer& next, Matrix& tmp, const double lamda, const int thread_num);//锟斤拷锟斤拷远锟斤拷姆锟斤拷虼�诧拷锟斤拷锟斤拷锟节诧拷锟狡达拷佣锟斤拷傻牟愕斤拷锟斤拷锟斤拷悖�锟斤拷锟紸ssemblyLayer使锟斤拷

void HalfLRChangeOnLoss(double& LR, const double loss, const double min_loss, const double minepoch, const double min_lr);//锟斤拷锟斤拷锟斤拷失锟斤拷锟桔半动态锟斤拷锟斤拷学习锟斤拷
void HalfLRChangeOnRight(double& LR, const double right, const double min_right, const double minepoch, const double min_lr);//锟斤拷锟斤拷锟斤拷证锟斤拷锟斤拷确锟绞碉拷锟桔半动态锟斤拷锟斤拷学习锟斤拷
void FireLRChangeReopen(const double max_lr, const double max_lr_dec, const double max_lr_min, const double min_lr, const double t_m, const int t0, double& lr);//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟剿伙拷学习锟绞碉拷锟斤拷
void FireLRChange(const double max_lr, const double min_lr, const int t0, double& lr);//锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷锟剿伙拷学习锟绞碉拷锟斤拷

enum AfterTrainDecision { Ignore, SaveMode, EndTrain, Nanloss };
AfterTrainDecision EarlyEndOnLoss(const int epoch, const int start, const double loss, const int patience_count, const double patience_loss);//锟斤拷锟斤拷锟斤拷失锟斤拷锟斤拷锟角凤拷锟斤拷停
AfterTrainDecision EarlyEndOnRight(const int epoch, const int start, const double rit, const int patience_count, const double patience_rit);//锟斤拷锟斤拷锟斤拷证锟斤拷锟斤拷确锟绞撅拷锟斤拷锟角凤拷锟斤拷停

void fit(Vector* X, Vector Y, Vector w, double& b, int epoch, double LR);//锟斤拷一锟斤拷锟斤拷锟斤拷锟斤拷锟斤拷一锟轿猴拷锟斤拷锟斤拷锟斤拷锟斤拷希锟斤拷逊锟斤拷锟斤拷锟�?


