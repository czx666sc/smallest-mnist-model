#pragma once
#include<iostream>
#include"basictools.h"
#include"LayerClass.h"

const int Example_num = 59000;//训练样本数量
const int Test_num = 1000;  // 验证集：mnist_train 最后 1000 行//验证集数量
const int  Epoch = 20;//每轮epoch数
const int thread_num = 20;//线程数
const int MaxEpoch = 500;//最大epoch数
const double Target = 0.98;//目标正确率
const int gro = 3000;//改变参数组大小
//const Mode trainmode = RestartTrain;//训练模式选择
const Mode trainmode =ContinueTrain;//训练模式选择
//const Mode trainmode = NoTrain;//训练模式选择
const int FinalTestNum = 10000;//最终测试集数量
double LR = 0.002;//学习率
const bool OpenEarlyEnd = false;//是否开启早停
const int PrintCycle = 1;//几轮epoch打印一次数据1
double lamda = 0;//正则化参数
double max_grad = 5.0;

string savelayerlocate("save.csv");//参数保存文件名5
 
RandomNum ra;//随机数生成器

CNN3DLayer Conv1(3, 28, 28, 1, 2, 1, 1, Liner, CNNNoBias, thread_num, Adam, ra);
LearnableActiveLayer LA1(28 * 28 * 2, thread_num);                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               
LearnablePool3DLayer LP1(28, 28, 2, 2, thread_num,ra);

CNN3DLayer Conv2(3, 14, 14, 2, 3, 1, 0, Liner, CNNNoBias, thread_num, Adam, ra);
LearnableActiveLayer LA2(12 * 12 * 3, thread_num);
LearnablePool3DLayer LP2(12, 12, 3, 2, thread_num, ra);

CNN3DLayer Conv3(1, 6, 6, 3, 4, 1, 0, Liner, CNNNoBias, thread_num, Adam, ra);

CNN3DLayer Conv4_1(3, 6, 6, 1, 1, 1, 0, Liner, CNNNoBias, thread_num, Adam, ra);
LearnableActiveLayer LA4_1(1 * 4 * 4, thread_num);
CNN3DLayer Conv4_2(3, 6, 6, 1, 1, 1, 0, Liner, CNNNoBias, thread_num, Adam, ra);
LearnableActiveLayer LA4_2(1 * 4 * 4, thread_num);
CNN3DLayer Conv4_3(3, 6, 6, 1, 1, 1, 0, Liner, CNNNoBias, thread_num, Adam, ra);
LearnableActiveLayer LA4_3(1 * 4 * 4, thread_num);
CNN3DLayer Conv4_4(3, 6, 6, 1, 1, 1, 0, Liner, CNNNoBias, thread_num, Adam, ra);
LearnableActiveLayer LA4_4(1 * 4 * 4, thread_num);
BasicLayer* tr5in[6] = { &Conv4_1,&Conv4_2,&Conv4_3,&Conv4_4 };
BasicLayer* tr5out[4] = { &LA4_1,&LA4_2,&LA4_3,&LA4_4 };
int tr5inweight[6] = { 1,1,1,1,1,1 };
int tr5outweight[5] = { 1,1,1,1,1 };
int tr5insize = 6 * 6;
int tr5outsize = 4 * 4;

TransitionLayer Conv5(4*4*4, thread_num);
LearnablePool3DLayer LP5(4, 4, 4, 2, thread_num, ra);


DropoutLayer drop6_1(16, thread_num, 0.0);
LinerLayer Lout(16, 10, thread_num, softmax,NoBias, Adam, ra);


const int layer_num = 18;
BasicLayer* p[layer_num] = { &Conv1,&LA1,&LP1,&Conv2,&LA2,&LP2,&Conv3,
								&Conv4_1,&LA4_1,&Conv4_2,&LA4_2,&Conv4_3,&LA4_3,&Conv4_4,&LA4_4,&Conv5,&LP5,&Lout };
const int Xnum = 784;//每个样本输入量
const int Ynum = 10;//每个样本输出量

Matrix* tmp = nullptr;//临时矩阵
const int tmpsize = 785;//临时矩阵，要求大于线性层矩阵大小
//CublasTools* cu = new CublasTools[thread_num];

auto forward_total_train = [&](Vector& input, const int t_num)
	{
		forward(input, Conv1, t_num);
		forward(Conv1, LA1, t_num);
		forward(LA1, LP1, t_num);
		
		
		forward(LP1, Conv2, t_num);
		
		forward(Conv2, LA2, t_num);
		forward(LA2, LP2, t_num);
		
		forward(LP2, Conv3, t_num);
		
		forward_cut_div(Conv3, tr5in, 4, tr5insize, tr5inweight, t_num);
		forward(Conv4_1, LA4_1, t_num);
		forward(Conv4_2, LA4_2, t_num);
		forward(Conv4_3, LA4_3, t_num);
		forward(Conv4_4, LA4_4, t_num);
		forward_ass_mix(tr5out, 4, tr5outsize, tr5outweight, Conv5, t_num);
		forward(Conv5, LP5, t_num);

		forward(LP5, drop6_1, t_num);
		forward(drop6_1, Lout, t_num);
		
	};
auto forward_total = [&](Vector& input, const int t_num)
	{
		forward(input, Conv1, t_num);
		forward(Conv1, LA1, t_num);
		forward(LA1, LP1, t_num);

		forward(LP1, Conv2, t_num);

		forward(Conv2, LA2, t_num);
		forward(LA2, LP2, t_num);
		
		forward(LP2, Conv3, t_num);

		forward_cut_div(Conv3, tr5in, 4, tr5insize, tr5inweight, t_num);
		forward(Conv4_1, LA4_1, t_num);
		forward(Conv4_2, LA4_2, t_num);
		forward(Conv4_3, LA4_3, t_num);
		forward(Conv4_4, LA4_4, t_num);
		forward_ass_mix(tr5out, 4, tr5outsize, tr5outweight, Conv5, t_num);
		forward(Conv5, LP5, t_num);

		forward(LP5, Lout, t_num);
	};
auto backward_total = [&](Vector& Y, const int t_num)
	{
		backward(Lout, Y, tmp[t_num], lamda, t_num);
		backward(drop6_1, Lout, tmp[t_num], lamda, t_num);
		backward(LP5, drop6_1, tmp[t_num], lamda, t_num);

		backward(Conv5, LP5, tmp[t_num], lamda, t_num);
		backward_cut_div(tr5out, 4, tr5outsize, tr5outweight, Conv5, tmp[t_num], lamda, t_num);
		backward(Conv4_4, LA4_4, tmp[t_num], lamda, t_num);
		backward(Conv4_3, LA4_3, tmp[t_num], lamda, t_num);
		backward(Conv4_2, LA4_2, tmp[t_num], lamda, t_num);
		backward(Conv4_1, LA4_1, tmp[t_num], lamda, t_num);
		backward_ass_mix(Conv3, tr5in, 4, tr5insize, tr5inweight, tmp[t_num], lamda, t_num);

		backward(LP2, Conv3, tmp[t_num], lamda, t_num);
		backward(LA2, LP2, tmp[t_num], lamda, t_num);
		backward(Conv2, LA2, tmp[t_num], lamda, t_num);

		backward(LP1, Conv2, tmp[t_num], lamda, t_num);
		
		backward(LA1, LP1, tmp[t_num], lamda, t_num);
		backward(Conv1, LA1, tmp[t_num], lamda, t_num);

		add_change(p, layer_num, t_num, gro);
	};