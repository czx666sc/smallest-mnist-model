#pragma once
#include <iostream>
#include<ctime>
#include<random>


//#define __USINGCUBLAS_

#ifdef __USINGCUBLAS_
#include <cuda_runtime.h>
#include <cublas_v2.h>
#endif
using namespace std;

class RandomNum
	//随机数生成器
{
private:
	random_device rd;//随机数生成器
	mt19937 engine;//种子
	normal_distribution<double> gauss;
	uniform_real_distribution<double> probability;
public:
	RandomNum():engine(rd()), gauss(0, 1) ,probability(0,1)
	{}
	double RandomInGauss()//返回标准正态发布的随机数
	{
		return gauss(engine);
	}
	double RandomInAverage()//返回0~1的平均分布的随机数
	{
		return probability(engine);
	}
};

class Matrix
	//矩阵类
{
public:
	int row;//矩阵行数
	int column;//矩阵列数
	double* mat=nullptr;//矩阵
	Matrix()
	{
		row = 0; column = 0; mat = nullptr;
	}
	Matrix(int new_row, int new_column);
	Matrix(const Matrix& m);
	Matrix& operator=(const Matrix& m);//复制矩阵内容
	void Init(int new_row, int new_column);//初始化矩阵类
	Matrix& operator-=(const Matrix& x);//对矩阵对应位置的每个元素相减
	Matrix& operator-=(const double x);//对矩阵每个元素减去x
	Matrix& operator+=(const Matrix& x);//对矩阵对应位置的每个元素相加
	Matrix& operator+=(const double x);//对矩阵每个元素加上x
	Matrix& operator*=(const Matrix& x);//对矩阵对应位置的每个元素相乘
	Matrix& operator*=(const double x);//对矩阵每个元素乘x
	Matrix& operator/=(const double x);//对矩阵每个元素除x
	Matrix& operator/=(const Matrix& x);//对矩阵对应位置的每个元素相减除
	void clear();//清空矩阵
	void ran(double range,RandomNum& ra);//对每个元素基于正态分布(0,range^2)进行随机生成
	void del();//释放空间
	~Matrix();
	void show();//打印矩阵
};
class Vector 
	//向量类
{
public:
	int len;//向量长度
	double* vec=nullptr;//向量数组
	Vector()
	{
		len = 0;vec = nullptr;
	}
	Vector(int new_len);
	Vector(const Vector& v);
	Vector& operator=(const Vector& x);//复制向量元素
	Vector& operator=(const double x);//复制向量元素
	~Vector();
	void del();//释放空间
	void Init(int new_len,double start=0);//初始化向量类
	Vector& operator+=(const Vector& x);//对向量对应位置的每个元素相加
	Vector& operator+=(const double& x);//对向量每个元素加上x
	Vector& operator/=(const Vector& x);//对向量对应位置的每个元素相除
	Vector& operator/=(const double& x);//对向量每个元素除x
	Vector& operator*=(const Vector& x);//对向量对应位置的每个元素相乘
	Vector& operator*=(const double& x);//对向量每个元素乘x
	Vector& operator-=(const Vector& x);//对向量对应位置的每个元素相减
	Vector& operator-=(const double& x);//对向量每个元素减去x
	void clear();//清空向量
	void ran(double range,RandomNum& ra);//对每个元素基于正态分布(0,range^2)进行随机生成
	void show();//打印向量内容
	void set(double* v);//将数组v内容转移至类中
	void set(double d);
	void read(double* v);//将类内容转移至数组
	void set(int* v);//将数组v内容转移至类中
	void read(int* v);//将类内容转移至数组
};

#ifdef __USINGCUBLAS_
class CublasTools
{
public:
	CublasTools() {
		// 创建CUBLAS句柄
		cublasStatus_t status = cublasCreate(&handle_);
		if (status != CUBLAS_STATUS_SUCCESS) {
			std::cerr << "CUBLAS initialization failed" << std::endl;
			handle_ = nullptr;
		}
	}

	~CublasTools() {
		// 销毁CUBLAS句柄
		if (handle_) {
			cublasDestroy(handle_);
		}
	}

	// 计算两个数组的点积（逐项相乘后求和）
	double VVDot(const double* a, const double* b, int n) {
		if (!handle_ || !a || !b || n <= 0) {
			return 0.0;
		}

		double* d_a = nullptr;
		double* d_b = nullptr;
		double result = 0.0;
		cublasStatus_t status;

		// 1. 分配设备内存
		cudaError_t cudaStatus = cudaMalloc((void**)&d_a, n * sizeof(double));
		if (cudaStatus != cudaSuccess) {
			std::cerr << "cudaMalloc failed for d_a" << std::endl;
			return 0.0;
		}

		cudaStatus = cudaMalloc((void**)&d_b, n * sizeof(double));
		if (cudaStatus != cudaSuccess) {
			std::cerr << "cudaMalloc failed for d_b" << std::endl;
			cudaFree(d_a);
			return 0.0;
		}

		// 2. 将数据从主机复制到设备
		status = cublasSetVector(n, sizeof(double), a, 1, d_a, 1);
		if (status != CUBLAS_STATUS_SUCCESS) {
			std::cerr << "cublasSetVector failed for a" << std::endl;
			cleanup(d_a, d_b);
			return 0.0;
		}

		status = cublasSetVector(n, sizeof(double), b, 1, d_b, 1);
		if (status != CUBLAS_STATUS_SUCCESS) {
			std::cerr << "cublasSetVector failed for b" << std::endl;
			cleanup(d_a, d_b);
			return 0.0;
		}

		// 3. 使用CUBLAS计算点积
		status = cublasDdot(handle_, n, d_a, 1, d_b, 1, &result);
		if (status != CUBLAS_STATUS_SUCCESS) {
			std::cerr << "cublasDdot failed" << std::endl;
			cleanup(d_a, d_b);
			return 0.0;
		}

		// 4. 清理设备内存
		cleanup(d_a, d_b);

		return result;
	}
	bool MVDot(const double* A, const double* x, double* y, int A_row, int x_len,double alpha,double beta) {
		if (!handle_) {
			std::cerr << "CUBLAS handle not initialized" << std::endl;
			return false;
		}

		if (!A || !x || !y) {
			std::cerr << "Null pointer input" << std::endl;
			return false;
		}

		if (A_row <= 0 || x_len <= 0) {
			std::cerr << "Invalid dimensions: m=" << A_row << ", n=" << x_len << std::endl;
			return false;
		}

		double* d_A = nullptr;
		double* d_x = nullptr;
		double* d_y = nullptr;
		cublasStatus_t cublasStatus;
		cudaError_t cudaStatus;

		// 1. 分配设备内存
		cudaStatus = cudaMalloc((void**)&d_A, A_row * x_len * sizeof(double));
		if (cudaStatus != cudaSuccess) {
			std::cerr << "cudaMalloc failed for matrix A: " << cudaGetErrorString(cudaStatus) << std::endl;
			return false;
		}

		cudaStatus = cudaMalloc((void**)&d_x, x_len * sizeof(double));
		if (cudaStatus != cudaSuccess) {
			std::cerr << "cudaMalloc failed for vector x: " << cudaGetErrorString(cudaStatus) << std::endl;
			cudaFree(d_A);
			return false;
		}

		cudaStatus = cudaMalloc((void**)&d_y, A_row * sizeof(double));
		if (cudaStatus != cudaSuccess) {
			std::cerr << "cudaMalloc failed for vector y: " << cudaGetErrorString(cudaStatus) << std::endl;
			cudaFree(d_A);
			cudaFree(d_x);
			return false;
		}

		// 2. 将数据从主机复制到设备
		// 复制矩阵A（行主序）
		cublasStatus = cublasSetMatrix(A_row, x_len, sizeof(double), A, A_row, d_A, A_row);
		if (cublasStatus != CUBLAS_STATUS_SUCCESS) {
			std::cerr << "cublasSetMatrix failed for A with error: " << cublasStatus << std::endl;
			cleanup(d_A, d_x, d_y);
			return false;
		}

		// 复制向量x
		cublasStatus = cublasSetVector(x_len, sizeof(double), x, 1, d_x, 1);
		if (cublasStatus != CUBLAS_STATUS_SUCCESS) {
			std::cerr << "cublasSetVector failed for x with error: " << cublasStatus << std::endl;
			cleanup(d_A, d_x, d_y);
			return false;
		}

		// 3. 初始化输出向量y为0
		cublasStatus = cublasSetVector(A_row, sizeof(double), y, 1, d_y, 1);
		if (cublasStatus != CUBLAS_STATUS_SUCCESS) {
			std::cerr << "cublasSetVector failed for y with error: " << cublasStatus << std::endl;
			cleanup(d_A, d_x, d_y);
			return false;
		}

		// 5. 执行矩阵向量乘法
		cublasStatus = cublasDgemv_v2(handle_,
			CUBLAS_OP_T,    // 转置操作
			x_len,              // 转置后的列数（原矩阵的行数）
			A_row,              // 转置后的行数（原矩阵的列数）
			&alpha,
			d_A, x_len,         // lda = n
			d_x, 1,         // incx = 1
			&beta,
			d_y, 1);        // incy = 1

		if (cublasStatus != CUBLAS_STATUS_SUCCESS) {
			std::cerr << "Alternative method also failed with error: " << cublasStatus << std::endl;
			cleanup(d_A, d_x, d_y);
			return false;
		}

		// 6. 将结果复制回主机
		cublasStatus = cublasGetVector(A_row, sizeof(double), d_y, 1, y, 1);
		if (cublasStatus != CUBLAS_STATUS_SUCCESS) {
			std::cerr << "cublasGetVector failed for y with error: " << cublasStatus << std::endl;
			cleanup(d_A, d_x, d_y);
			return false;
		}

		// 7. 清理设备内存
		cleanup(d_A, d_x, d_y);

		return true;
	}

  

private:
	cublasHandle_t handle_;

	void cleanup(double* d_a, double* d_b) {
		if (d_a) cudaFree(d_a);
		if (d_b) cudaFree(d_b);
	}
	void cleanup(double* d_A, double* d_x, double* d_y) {
		if (d_A) cudaFree(d_A);
		if (d_x) cudaFree(d_x);
		if (d_y) cudaFree(d_y);
	}
};
#endif

void WeightToUnder1(double* weight, const int num);//将权重数组的各权重和调整至1

void VectorInit(Vector*& pvector, const int num, const int vector_len);//对向量数组的初始化
void MatrixInit(Matrix*& pmatrix, const int num, const int row, const int column);//对矩阵数组的初始化
void VectorToMatrix(Vector& input, Matrix& output);//将向量数据传输至矩阵
void MatrixToVector(Matrix& input, Vector& output);//将矩阵数据传输至向量

void CutOneMatrix(Vector& beforecut, Vector* aftercut, int beforerow, int beforecolumn, int cutrow, int cutcolumn, int aftercutnum=-1,  int startrow=0, int startcolumn=0);//将矩阵输出切割成多个小矩阵
void CutMoreMatrix(Vector& beforecut, Vector* aftercut, int beforerow, int beforecolumn, int cutrow, int cutcolumn,int channel, int aftercutnum = -1);//将矩阵输出切割成多个小矩阵
void AssembleMatrix(Vector*beforeass,Vector&afterass, int beforerow, int beforecolumn, int assrow, int asscolumn);
void AssembleMoreMatrix(Vector* beforeass, Vector& afterass, int beforerow, int beforecolumn, int assrow, int asscolumn,int channel);
void CutOneVector(Vector& beforecut, Vector* aftercut, int beforenum, int cutnum, int aftercutnum = -1, int startnum = 0);
void AssembleVector(Vector* beforeass, Vector& afterass, int beforenum, int assnum);

void MaxNormalization(Vector* input,const int num, double* max);//对样本每个值单独进行最大值归一化
void MaxNormalization(Vector input);//对样本每个值单独进行最大值归一化
void MaxNormalizationOnSingleNum(Vector* input, const int num, double max);//对样本总体进行最大值归一化
void MaxNormalizationOnSingleNum(Vector input);//对样本总体进行最大值归一化

double dot(Vector& first, Vector& second, int firststart = 0, int firstend = -1, int secondstart = 0, int secondend = -1);//两向量点乘，返回点乘结果
void dot(Vector& in1, Matrix& in2, Vector& out);//矩阵与向量点乘，结果储存在out中
void dot(Vector& in1, Vector& in2, Matrix& out);//向量与向量叉乘，结果储存在out中
double powdot(Vector& in1, Vector& in2);//向量与向量点乘，其中in2进行两次点乘（似乎已废弃）
void T(Matrix& before, Matrix& after);//将矩阵转置
int AddWhenPoint(double a);//小数点后不为0就进位（似乎已废弃）

#ifdef __USINGCUBLAS_
double dot(Vector& first, Vector& second, CublasTools& cu, int firststart = 0, int firstend = -1, int secondstart = 0, int secondend = -1);
#endif


void NoNan(Vector& v);//将nan强制转为0
void NoNan(Matrix& m);//将nan强制转为0
void NoNan(double& d);//将nan强制转为0
void Limit(Vector& v);
void Limit(Matrix& m);
void Limit(double& d);
void ClipByNorm(Vector& v, double max_norm);
void ClipByNorm(Matrix& m, double max_norm);

double sum(Vector& v, int start=0, int end=-1);//对向量从start到end位置的元素求和（end为-1时表示对start后的所有项求和）
double sum(Matrix& m);//对矩阵的所有元素求和
void revolveCW(Matrix& m);//顺时针选择90度
void revolveCW(Vector& v, int row, int column);//顺时针选择90度
void revolveCCW(Matrix& m);//逆时针选择90度
void revolveCCW(Vector& v, int row, int column);//逆时针选择90度

void sqrt(Vector& v);//对向量的所有元素开平方
void sqrt(Matrix& m);//对矩阵的所有元素开平方
void pow(Vector& v,int n=2);//对向量所有元素计算n次方
void pow(Matrix& m, int n=2);//对矩阵所有元素计算n次方
void GaussCalculateEveryNum(Vector& stdev, Vector& average, Vector* v, int len);//对向量中每个元素单独求均值与标准差
void GaussCalculateLayer(double& stdev, double& average, Vector* v, int len,int start=0,int end=-1);//对向量中从start到end位置的所有元素统一求均值与方差（end为-1时表示对start后的所有项进行操作）
void GaussCalculateLayer(double& stdev, double& average, Vector v,int start = 0, int end = -1);//对向量中从start到end位置的所有元素统一求均值与方差（end为-1时表示对start后的所有项进行操作）