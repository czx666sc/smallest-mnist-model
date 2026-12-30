#include"basictools.h"
#include"LayerClass.h"
#include"mode.h"
#include<thread>
#include<atomic>
#include<fstream>
#include<string>
#include<sstream>


//mutex mtx;
using namespace std;

ifstream file;
ifstream readlayer;
ofstream savelayer;
string mntest("mnist_test.csv");
string mntrain("mnist_train.csv");

int main()
{

#if 1
	
	
	atomic<double> t_loss = 0;
	double total_loss = 1e5, tmp_loss, last_loss = 0;
	int total_epoch = 1;
	double lrred = 0;

	atomic<int>lock = thread_num;
	bool endflag = true;
	bool normalflag = false;

	thread** line = nullptr;
	/*
	double core[9] =
	{ 0.0778332,0.1233256,0.0778332,
	0.1233256,0.195336,0.1233256,
	0.0778332,0.1233256,0.0778332 };
	*/

	double rit = 0;

	
	AfterTrainDecision option = Ignore;
	int best_epoch = 0;
	double best_loss = 1e5,best_rit=0;
	
	

	Vector *X=nullptr, *Y=nullptr;
	

	Vector *X_test=nullptr;
	int Y_test[Test_num][Ynum];

	
	int tmpv[Ynum];

	if(trainmode==ContinueTrain||trainmode==RestartTrain)
	{
		VectorInit(X, Example_num, Xnum);
		VectorInit(Y, Example_num, 10);
		MatrixInit(tmp, thread_num, tmpsize, tmpsize);
		VectorInit(X_test, Test_num, Xnum);
	}


	Vector* X_finaltest = nullptr;
	VectorInit(X_finaltest, FinalTestNum, Xnum);
	int Y_finaltest[10000][Ynum];
	

	
	string tmpstr;
	stringstream tmpstre;
	int tmpint;
	
	auto test = [&]
		{
			rit = 0;
			for (int i = 0; i < Test_num; i++)
			{
				forward_total(X_test[i], 0);
				one_out(Lout.forward_h(0), tmpv);
				for (int j = 0; j < 10; j++)
				{
					if (Y_test[i][j] == 1 && tmpv[j] == 1)
						rit++;
				}
			}
			rit /= Test_num;
		};
	auto train = [&](const int t_num)
		{
			double loss = 0;
			int count = 0;
			int in = 0;
			while (endflag);
			while (!endflag)
			{
				while (lock != 0);
				if (!endflag)
				{
					in = t_num;
					for (; in < gro && count + in < Example_num; in += thread_num)
					{
						forward_total_train(X[count + in], t_num);
						loss += BinaryLoss(Y[count + in], Lout.h[t_num]);
						backward_total(Y[count + in], t_num);

					}
					t_loss.fetch_add(loss, memory_order_relaxed);
					loss = 0;
					count += gro;
					if (count >= Example_num)
						count = 0;
					lock++;
				}
			}
		};
	auto LRDisition = [&]
		{
			//FireLRChangeReopen(0.01, 0.005, 0.005, 0.001, 1, 100, LR);
			//FireLRChangeReopen(0.004, 0.001, 0.001, 0.001, 1.3, 7, LR);
			//HalfLRChangeOnLoss(LR, total_loss, 0.01, 2, 0.005);
			//if (total_epoch <= 50)
				//FireLRChange(0.008, 0.003, MaxEpoch, LR);
				//if (total_epoch > MaxEpoch / 2)
					//LR = 0.003;
			
			//else LR = 0.001
			//if (trainmode == ContinueTrain && total_epoch == 1)
				//LR = 0.001;
			
		};
	auto ESDisition = [&]
		{
			//option = EarlyEndOnLoss(epoch, 1000, total_loss, 15, 0.001);

			//if (total_epoch > 5)
			{
				if (rit > best_rit)
					option = SaveMode;
				else
				{
					if (rit == best_rit && total_loss < best_loss)
						option = SaveMode;
					else
						option = Ignore;
				}
			}
			if (best_rit - rit > 0.01&&total_epoch-best_epoch>10&&best_loss<total_loss)
				option = EndTrain;
			else if (total_loss > 1000&&total_epoch>2 )
				option = EndTrain;
			/*
			if (total_loss < best_loss)
				option = SaveMode;
			
			else
			{
				if (rit == best_rit && rit > best_rit)
					option = SaveMode;
				else
					option = Ignore;
			}
			*/

			//option = EarlyEndOnRight(total_epoch, 1000, rit, 15, 0.0001);
		};

	if(trainmode==RestartTrain||trainmode==ContinueTrain)
	{
		file.open(mntrain);
		cout << "start read train" << endl;
		for (int i = 0; i < Example_num; i++)
		{
			getline(file, tmpstr);
			tmpstre.clear();
			tmpstre.str(tmpstr);
			getline(tmpstre, tmpstr, ',');
			tmpint = stoi(tmpstr);
			memset(Y[i].vec, 0, sizeof(double) * 10);
			Y[i].vec[tmpint] = 1;
			for (int j = 0; j < 784; j++)
			{
				getline(tmpstre, tmpstr, ',');
				X[i].vec[j] = stod(tmpstr);
			}
			//X[i] -= 128;
			//X[i] /= 256;
		}
		MaxNormalizationOnSingleNum(X, Example_num, 256);
		cout << "end read train" << endl;

		file.close();

		// 验证集：mnist_train 的 59000..59999（不再碰测试集）
		file.open(mntrain);
		cout << "start read val" << endl;
		for (int i = 0; i < Example_num; i++) getline(file, tmpstr);
		for (int i = 0; i < Test_num; i++)
		{
			getline(file, tmpstr);
			tmpstre.clear();
			tmpstre.str(tmpstr);
			getline(tmpstre, tmpstr, ',');
			tmpint = stoi(tmpstr);
			memset(Y_test[i], 0, sizeof(int) * 10);
			Y_test[i][tmpint] = 1;
			for (int j = 0; j < 784; j++)
			{
				getline(tmpstre, tmpstr, ',');
				X_test[i].vec[j] = stoi(tmpstr);
			}
			//X_T[i] /= 256;
			//X_test[i] -= 128;
		}
		MaxNormalizationOnSingleNum(X_test, Test_num, 256);
		cout << "end read val" << endl;
		file.close();

		
	}
	

	if (trainmode == ContinueTrain||trainmode==NoTrain)
	{
		readlayer.open(savelayerlocate);
		ReadCsv(p, layer_num, readlayer);
		readlayer.close();
	}
	if (trainmode == NoTrain)
	{
		Save(p, layer_num);
	}

	

	if (trainmode == RestartTrain || trainmode == ContinueTrain)
	{
		
		line = new thread * [thread_num];
		for (int i = 0; i < thread_num; i++)
			line[i] = new thread(train, i);

		while ((best_rit < Target) && total_epoch < MaxEpoch)
		{
			endflag = false;
			cout << "start train" << endl;
			for (int epoch = 0; epoch < Epoch; epoch++, total_epoch++)
			{
				LRDisition();

				total_loss = 0;

				for (int i = 0; i < Example_num; i += gro)
				{
					lock = 0;
					while (lock != thread_num);


					change(p, layer_num, LR);
					//clear(p, layer_num);

					tmp_loss = t_loss;
					tmp_loss /= Example_num;

					t_loss = 0;
					total_loss += tmp_loss;
					tmp_loss = 0;
				}



				test();

				

				if (total_epoch % PrintCycle == 0 || total_epoch == 1)
				{
					cout << "Epoch=" << total_epoch << "\tRight=" << rit << "\tLoss=" << total_loss << "\tLR=" << LR << endl;
				}

				ESDisition();
				if (option == SaveMode)
				{
					Save(p, layer_num);
					best_epoch = total_epoch;
					best_rit = rit;
					best_loss = total_loss;
				}
				if (OpenEarlyEnd)
				{
					if (option == EndTrain || option == Nanloss)
					{
						total_epoch = MaxEpoch;
						epoch = Epoch;
					}
					//break;
				}

				
			}
			cout << "Best_Epoch=" << best_epoch << "\tBest_Right=" << best_rit << "\tBest_Loss=" << best_loss << endl;
		}
		lock = 0;
		endflag = true;

		for (int i = 0; i < thread_num; i++)
		{
			line[i]->join();
			delete line[i];
		}
		delete[]line;
		line = nullptr;

		//cout << "Best_Epoch=" << best_epoch + 1 << "\tBest_Right=" << best_rit << "\tBest_Loss=" << best_loss << endl;

		savelayer.open(savelayerlocate);
		SaveCsv(p, layer_num, savelayer);
		savelayer.close();


		for (int i = 0; i < Example_num; i++)
		{
			X[i].del();
			Y[i].del();
		}
		for (int i = 0; i < Test_num; i++)
		{
			X_test[i].del();
		}
		delete[]X;
		delete[]Y;

		for (int i = 0; i < thread_num; i++)
			tmp[i].del();
	}

	//if (trainmode == RestartTrain || trainmode == ContinueTrain)
	//	return 0;
	finish(p, layer_num);

	

	//num = 10000;
	
	
	{

#if 1
		
		
		file.open(mntest);
		cout << "start read final test" << endl;
		for (int i = 0; i < FinalTestNum; i++)
		{
			getline(file, tmpstr);
			tmpstre.clear();
			tmpstre.str(tmpstr);
			getline(tmpstre, tmpstr, ',');
			tmpint = stoi(tmpstr);
			memset(Y_finaltest[i], 0, sizeof(int) * 10);
			Y_finaltest[i][tmpint] = 1;
			for (int j = 0; j < 784; j++)
			{
				getline(tmpstre, tmpstr, ',');
				X_finaltest[i].vec[j] = stoi(tmpstr);
			}
			//X_finaltest[i] -= 128;
			//X_T[i] /= 256;
		}
		MaxNormalizationOnSingleNum(X_finaltest, FinalTestNum, 256);
		cout << "end read final test" << endl;
		file.close();
		
		rit = 0;
		for (int i = 0; i < FinalTestNum; i++)
		{
			//X_T.show();
 			forward_total(X_finaltest[i], 0);
			//cout << "z0=" << z3.vec[0] << "z1=" << z3.vec[1] << "z2=" << z3.vec[2] << endl << endl;

			one_out(Lout.h[0],tmpv);

			for (int j = 0; j < 10; j++)
			{
				if (Y_finaltest[i][j] == 1 && tmpv[j] == 1)
				{
					rit++;
					break;
				}
			}
		}
		rit /= FinalTestNum;
		cout << "rit=" << rit << endl;


		system("pause");
		
#endif
	}
#endif
}