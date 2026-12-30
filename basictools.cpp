#include<iostream>
#include<cmath>
#include"basictools.h"

using namespace std;

void WeightToUnder1(double* weight, const int num)
{
	double sum = 0;
	for (int i = 0; i < num; i++)
	{
		sum += weight[i];
	}
	for (int i = 0; i < num; i++)
	{
		weight[i] /= sum;
	}

}


void VectorInit(Vector*& pvector, const int num, const int vector_len)
{
	//if (pvector != nullptr)
	//	return;
	pvector = new Vector[num];
	for (int i = 0; i < num; i++)
	{
		pvector[i].Init(vector_len);
	}
}
void MatrixInit(Matrix*& pmatrix, const int num, const int row, const int column)
{
	//if (pmatrix != nullptr)
	//	return;
	pmatrix = new Matrix[num];
	for (int i = 0; i < num; i++)
	{
		pmatrix[i].Init(row, column);
	}
}
void VectorToMatrix(Vector& input, Matrix& output)
{
	if (output.row * output.column != input.len)
	{
		cout << "void_Vector_to_Matrix_Error" << endl;
		return;
	}
	output.clear();
	for (int i = 0; i < output.row; i++)
	{
		for (int ii = 0; ii < output.column; ii++)
		{
			output.mat[i*output.column+ii] = input.vec[i * output.column + ii];
		}
	}
}
void MatrixToVector(Matrix& input, Vector& output)
{
	if (input.row * input.column != output.len)
	{
		cout << "void_Matrix_to_Vector_Error" << endl;
		return;
	}
	output.clear();
	for (int i = 0; i < input.row; i++)
	{
		for (int ii = 0; ii < input.column; ii++)
		{
			output.vec[i * input.column + ii] = input.mat[i*input.column+ii];
		}
	}
}

void CutOneMatrix(Vector& beforecut, Vector* aftercut, int beforerow, int beforecolumn, int cutrow, int cutcolumn, int aftercutnum,int startrow,int startcolumn)
{
	int columnnum = beforecolumn / cutcolumn;
	int rownum = beforerow / cutrow;
	startrow *= beforecolumn;
	for (int i = 0; i < rownum; i++)
	{
		for (int ii = 0; ii < columnnum; ii++)
		{
			for (int iii = 0; iii < cutrow; iii++)
			{
				for (int iiii = 0; iiii < cutcolumn; iiii++)
				{
					aftercut[i * columnnum + ii].vec[iii * cutcolumn + iiii] = beforecut.vec[i * cutrow * beforecolumn + ii * cutcolumn + iii * beforecolumn + iiii + startrow + startcolumn];
				}
			}
			if (i*rownum+ii+1 == aftercutnum)
				return;
		}
		
	}
}
void CutMoreMatrix(Vector& beforecut, Vector* aftercut, int beforerow, int beforecolumn, int cutrow, int cutcolumn, int channel, int aftercutnum)
{
	int columnnum = beforecolumn / cutcolumn;
	int rownum = beforerow / cutrow;
	for(int j=0;j<channel;j++)
	{
		for (int i = 0; i < rownum; i++)
		{
			for (int ii = 0; ii < columnnum; ii++)
			{
				for (int iii = 0; iii < cutrow; iii++)
				{
					for (int iiii = 0; iiii < cutcolumn; iiii++)
					{
						aftercut[j*columnnum*rownum+i * columnnum + ii].vec[iii * cutcolumn + iiii] = beforecut.vec[j*beforerow*beforecolumn+i * cutrow * beforecolumn + ii * cutcolumn + iii * beforecolumn + iiii];
					}
				}
				if (j*columnnum*rownum+i * columnnum + ii + 1 == aftercutnum)
					return;
			}
		}
	}
}
void AssembleMatrix(Vector* beforeass, Vector& afterass, int beforerow, int beforecolumn, int assrow, int asscolumn)
{
	int columnnum = asscolumn / beforecolumn;
	int rownum = assrow / beforerow;
	for (int i = 0; i < rownum; i++)
	{
		for (int ii = 0; ii < columnnum; ii++)
		{
			for (int iii = 0; iii < beforerow; iii++)
			{
				for (int iiii = 0; iiii < beforecolumn; iiii++)
				{
					 afterass.vec[i * beforerow * asscolumn + ii * beforecolumn + iii * asscolumn + iiii]= beforeass[i * columnnum + ii].vec[iii * beforecolumn + iiii];
				}
			}
		}

	}
}
void AssembleMoreMatrix(Vector* beforeass, Vector& afterass, int beforerow, int beforecolumn, int assrow, int asscolumn,int channel)
{
	int columnnum = asscolumn / beforecolumn;
	int rownum = assrow / beforerow;
	for(int j=0;j<channel;j++)
	{
		for (int i = 0; i < rownum; i++)
		{
			for (int ii = 0; ii < columnnum; ii++)
			{
				for (int iii = 0; iii < beforerow; iii++)
				{
					for (int iiii = 0; iiii < beforecolumn; iiii++)
					{
						afterass.vec[j*assrow*asscolumn+i * beforerow * asscolumn + ii * beforecolumn + iii * asscolumn + iiii] = beforeass[j*columnnum*rownum+i * columnnum + ii].vec[iii * beforecolumn + iiii];
					}
				}
			}
		}
	}
}
void CutOneVector(Vector& beforecut, Vector* aftercut, int beforenum, int cutnum, int aftercutnum, int startnum)
{
	int num = beforenum / cutnum;
	for (int i = 0; i < num; i++)
	{
		for (int ii = 0; ii < cutnum; ii++)
		{
			aftercut[i].vec[ii] = beforecut.vec[i * cutnum + ii + startnum];
		}
		if (i == aftercutnum)
			return;
	}
}
void AssembleVector(Vector* beforeass, Vector& afterass, int beforenum, int assnum)
{
	int num = assnum/beforenum;
	for (int i = 0; i < num; i++)
	{
		for (int ii = 0; ii < beforenum; ii++)
		{
			afterass.vec[i * beforenum + ii] = beforeass[i].vec[ii];
		}
	}
}

double* Normal_Max ;
void MaxNormalization(Vector* input, const int num, double* max)
{
	static bool first_time = true;
	if(first_time==true)
	{
		Normal_Max = new double[input[0].len];
		memset(Normal_Max, 0, sizeof(double) * input[0].len);
		if (max == nullptr)
		{
			for (int i = 0; i < num; i++)
			{
				for (int ii = 0; ii < input[0].len; ii++)
				{
					if (fabs(input[i].vec[ii]) > Normal_Max[ii])Normal_Max[ii] = fabs(input[i].vec[ii]);
				}
			}
		}
		else
			memcpy(Normal_Max, max, sizeof(double) * input[0].len);
		first_time = false;
	}
	for (int i = 0; i < num; i++)
	{
		for (int ii = 0; ii < input[0].len; ii++)
		{
			input[i].vec[ii]/= Normal_Max[ii];
		}
	}
}
void MaxNormalization(Vector input)
{
	for (int ii = 0; ii < input.len; ii++)
	{
		input.vec[ii] /= Normal_Max[ii];
	}
}
double Normal_Max_Single = 0;
void MaxNormalizationOnSingleNum(Vector* input, const int num, double max)
{
	static bool first_time = true;
	if (first_time == true)
	{
		Normal_Max_Single = 0;
		if (max == -1)
		{
			for (int i = 0; i < num; i++)
			{
				for (int ii = 0; ii < input[0].len; ii++)
				{
					if (fabs(input[i].vec[ii]) > Normal_Max_Single)Normal_Max_Single = fabs(input[i].vec[ii]);
				}
			}
		}
		else
			Normal_Max_Single = max;
		first_time = false;
	}
	for (int i = 0; i < num; i++)
	{
		input[i] /= Normal_Max_Single;
	}
}
void MaxNormalizationOnSingleNum(Vector input)
{
	input /= Normal_Max_Single;
}


double dot(Vector& first, Vector& second, int firststart, int firstend , int secondstart, int secondend)
{
	if (firstend == -1)
		firstend = first.len;
	if (secondend == -1)
		secondend = second.len;
	int edge = firstend - firststart;
	if ( edge!= secondend-secondstart)
	{
		cout << "double_dot_Vector_Vector_Error" << endl;
		return 0;
	}
	double sum = 0;
	for (int i = 0; i < edge; i++)
		sum += (first.vec[firststart+i] * second.vec[secondstart+i]);
	return sum;
}
#ifdef __USINGCUBLAS_
double dot(Vector& first, Vector& second, CublasTools& cu, int firststart, int firstend, int secondstart, int secondend)
{
	if (firstend == -1)
		firstend = first.len;
	if (secondend == -1)
		secondend = second.len;
	int edge = firstend - firststart;
	if (edge != secondend - secondstart)
	{
		cout << "double_dot_Vector_Vector_Error" << endl;
		return 0;
	}
	return cu.VVDot(first.vec+firststart, second.vec+secondstart, edge);
}
#endif

double powdot(Vector&in1, Vector& in2)
{
	if (in1.len != in2.len)
	{
		cout << "double_powdot_Vector_Vector_Error" << endl;
		return 0;
	}
	double sum = 0;
	for (int i = 0; i < in1.len; i++)
		sum += (in1.vec[i] * in2.vec[i]*in2.vec[i]);
	return sum;
}
void dot(Vector& in1, Matrix& in2, Vector& out)
{
	if (in1.len != in2.column || out.len != in2.row)
	{
		cout << "void_dot_Vector_Matrix_Vector_Error" << endl;
		return ;
	}
	for (int i = 0; i < in2.row; i++)
	{
		out.vec[i] = 0;
		for (int j = 0; j < in2.column; j++)
		{
			out.vec[i] += in1.vec[j] * in2.mat[i*in2.column+j];
		}
	}
}
void dot(Vector &in1, Vector &in2, Matrix &out)
{
	if (out.row != in1.len || out.column != in2.len)
	{
		cout << "void_dot_Vector_Vector_Matrix_Error" << endl;
		return ;
	}
	for (int i = 0; i < out.row; i++)
	{
		for (int j = 0; j < out.column; j++)
		{
			out.mat[i*out.column+j] = in1.vec[i] * in2.vec[j];
		}
	}
}
void T(Matrix& before, Matrix &after)
{
	after.clear();
	after.row = before.column;
	after.column = before.row;
	for (int i = 0; i < before.row; i++)
	{
		for (int j = 0; j < before.column; j++)
			after.mat[j*after.column+i] = before.mat[i*before.column+j];
	}
}

const double dlimit = 1;// numeric_limits<double>::infinity();
void NoNan(Vector& v)
{
	for (int i = 0; i < v.len; i++)
	{
		NoNan(v.vec[i]);
	}
}
void NoNan(Matrix& m)
{
	for (int i = 0; i < m.row; i++)
	{
		
		for (int ii = 0; ii < m.column; ii++)
			NoNan(m.mat[i * m.column + ii]);
	}
}
void NoNan(double& d)
{
	//return;
	if (isnan(d) || isinf(d)) //|| fabs(d) > dlimit)
	{
		//cout << "Nan" << endl;
		if (signbit(d))
			d = -dlimit;// -numeric_limits<double>::infinity();
		else
			d = dlimit;// numeric_limits<double>::infinity();
	}
	//d = clamp(d, -dlimit, dlimit);
}

const double limit = 5;
void Limit(Vector& v)
{
	//return;
	for (int i = 0; i < v.len; i++)
	{
		Limit(v.vec[i]);
	}
}
void Limit(Matrix& m)
{
	//return;
	for (int i = 0; i < m.row; i++)
	{
		for (int ii = 0; ii < m.column; ii++)
			Limit(m.mat[i * m.column + ii]);
	}
}
void Limit(double& d)
{
	//return;
	if (isnan(d) || isinf(d))
	{
		cout << "Nan" << endl;
		if (signbit(d))
			d = -limit;
		else
			d = limit;
	}
	d=clamp(d, -limit, limit);
}
void ClipByNorm(Vector& v, double max_norm)
{
	double norm_sq = 0;
	for (int i = 0; i < v.len; i++) {
		if (isnan(v.vec[i])) v.vec[i] = 0; // ��ֹNaN�ƻ���������
		norm_sq += v.vec[i] * v.vec[i];
	}
	double norm = std::sqrt(norm_sq);
	if (norm > max_norm && norm > 1e-8) {
		double scale = max_norm / norm;
		for (int i = 0; i < v.len; i++) {
			v.vec[i] *= scale;
		}
	}
}

void ClipByNorm(Matrix& m, double max_norm)
{
	double norm_sq = 0;
	int total_len = m.row * m.column;
	for (int i = 0; i < total_len; i++) {
		if (isnan(m.mat[i])) m.mat[i] = 0;
		norm_sq += m.mat[i] * m.mat[i];
	}
	double norm = std::sqrt(norm_sq);
	if (norm > max_norm && norm > 1e-8) {
		double scale = max_norm / norm;
		for (int i = 0; i < total_len; i++) {
			m.mat[i] *= scale;
		}
	}
}

double sum(Vector& v, int start,int end)
{
	double sum = 0;
	if (end == -1 || end > v.len)
		end = v.len;
	for (int i = start;i < end; i++)
	{
		//NoNan(v.vec[i]);
		sum += v.vec[i];
	}
	return sum;
}
double sum(Matrix& m)
{
	double sum = 0;
	for (int i = 0; i < m.row; i++)
	{
		for (int ii = 0; ii < m.column; ii++)
		{
			//NoNan(m.mat[i * m.column + ii]);
			sum += m.mat[i * m.column + ii];
		}
	}
	return sum;
}
void revolveCW(Matrix& m)
{
	// �������Ϊ�գ���ֱ�ӷ���
	if (m.mat == nullptr || m.row == 0 || m.column == 0)
		return;

	int new_row = m.column;
	int new_column = m.row;

	// �����¾�����ڴ�
	double* new_mat = new double[new_row * new_column];

	// ˳ʱ����ת90�ȣ�ԭ���� (i, j) ��ӳ�䵽������ (j, m.row - 1 - i)
	for (int i = 0; i < m.row; i++)
	{
		for (int j = 0; j < m.column; j++)
		{
			new_mat[j * new_column + (m.row - 1 - i)] = m.mat[i * m.column + j];
		}
	}

	// �ͷž��ڴ�
	delete[] m.mat;

	// ���¾�������
	m.mat = new_mat;
	m.row = new_row;
	m.column = new_column;
}
void revolveCW(Vector& v, int row, int column)
{
	// �������Ϊ�ջ���ά�Ȳ�ƥ�䣬��ֱ�ӷ���
	if (v.vec == nullptr || row * column != v.len)
		return;

	// �����¾�����ڴ�
	double* new_mat = new double[row * column];

	for (int i = 0; i < row; i++)
	{
		for (int j = 0; j < column; j++)
		{
			new_mat[j * row + (row - 1 - i)] = v.vec[i * column + j];
		}
	}

	// �ͷž��ڴ�
	delete[] v.vec;

	// ����Vector������
	v.vec = new_mat;
}
void revolveCCW(Matrix& m)
{
	// �������Ϊ�գ���ֱ�ӷ���
	if (m.mat == nullptr || m.row == 0 || m.column == 0)
		return;

	int new_row = m.column;
	int new_column = m.row;

	// �����¾�����ڴ�
	double* new_mat = new double[new_row * new_column];

	// ��ʱ����ת90�ȣ�ԭ���� (i, j) ��ӳ�䵽������ (m.column - 1 - j, i)
	for (int i = 0; i < m.row; i++)
	{
		for (int j = 0; j < m.column; j++)
		{
			new_mat[(m.column - 1 - j) * new_column + i] = m.mat[i * m.column + j];
		}
	}

	// �ͷž��ڴ�
	delete[] m.mat;

	// ���¾�������
	m.mat = new_mat;
	m.row = new_row;
	m.column = new_column;
}

void revolveCCW(Vector& v, int row, int column)
{
	// �������Ϊ�ջ���ά�Ȳ�ƥ�䣬��ֱ�ӷ���
	if (v.vec == nullptr || row * column != v.len)
		return;

	// �����¾�����ڴ�
	double* new_mat = new double[row * column];

	// ��ʱ����ת90��
	for (int i = 0; i < row; i++)
	{
		for (int j = 0; j < column; j++)
		{
			new_mat[(column - 1 - j) * row + i] = v.vec[i * column + j];
		}
	}

	// �ͷž��ڴ�
	delete[] v.vec;

	// ����Vector������
	v.vec = new_mat;
}

void sqrt(Vector& v)
{
	for (int i = 0; i < v.len; i++)
	{
		v.vec[i] = sqrt(v.vec[i] + 1e-8);
	}
}
void sqrt(Matrix& m)
{
	for (int i = 0; i < m.row; i++)
	{
		for (int ii = 0; ii < m.column; ii++)
			m.mat[i * m.column + ii] = sqrt(m.mat[i * m.column + ii] + 1e-8);
	}
}
void pow(Vector& v, int n)
{
	for (int i = 0; i < v.len; i++)
	{
		v.vec[i] = pow(v.vec[i],n);
	}
}
void pow(Matrix& m, int n)
{
	for (int i = 0; i < m.row; i++)
	{
		for (int ii = 0; ii < m.column; ii++)
			m.mat[i * m.column + ii] = pow(m.mat[i * m.column + ii],n);
	}
}
void GaussCalculateEveryNum(Vector& stdev, Vector& average, Vector* v, int len)
{
	Vector sum(stdev.len);
	Vector powsum(stdev.len);
	stdev.clear();
	average.clear();
	for (int i = 0; i < len; i++)
	{
		for (int ii = 0; ii < stdev.len; ii++)
		{
			sum.vec[ii] += v[i].vec[ii];
			powsum.vec[ii] += v[i].vec[ii] * v[i].vec[ii];
		}
	}
	powsum /= len;
	stdev = powsum;
	sum /= len;
	average = sum;
	pow(sum);
	stdev -= sum;
	sqrt(stdev);
}
void GaussCalculateLayer(double& stdev, double& average, Vector* v, int len, int start, int end)
{
	double sum = 0;
	double powsum = 0;
	stdev = 0;
	average = 0;
	if (end == -1)
		end = v[0].len;
	for (int i = 0; i < len; i++)
	{
		for (int ii = start; ii < end; ii++)
		{
			sum += v[i].vec[ii];
			powsum += v[i].vec[ii] * v[i].vec[ii];
		}
	}
	powsum /= len*(end-start);
	stdev = powsum;
	sum /= len * (end - start);
	average = sum;
	sum *= sum;
	stdev -= sum;
	if (stdev < 0) stdev = 0; // �����Ա��
	stdev = sqrt(stdev);
}
void GaussCalculateLayer(double& stdev, double& average, Vector v, int start, int end)
{
	double sum = 0;
	double powsum = 0;
	stdev = 0;
	average = 0;
	if (end == -1)
		end = v.len;
	for (int ii = start; ii < end; ii++)
	{
		sum += v.vec[ii];
		powsum += v.vec[ii] * v.vec[ii];
	}
	powsum /= (end - start);
	stdev = powsum;
	sum /= (end - start);
	average = sum;
	sum *= sum;
	stdev -= sum;
	if (stdev < 0) stdev = 0; // �����Ա��
	stdev = sqrt(stdev);
}
int AddWhenPoint(double a)
{
	int s = a * 1e4;
	double t = s / 10000.0;
	return t == static_cast<int>(t) ? t : ceil(t);
}

Matrix::Matrix(int new_row, int new_column)
{
	row = new_row; column = new_column;
	mat = new double [row*column];
	memset(mat, 0, column *row* sizeof(double));
}
Matrix::Matrix(const Matrix& m)
{
	row = m.row; column = m.column;
	if (mat == nullptr)
		mat = new double[row * column];
	memcpy(mat, m.mat,row* column * sizeof(double));
}
Matrix& Matrix::operator=(const Matrix& m)
{

	if (mat == nullptr)
	{
		row = m.row; column = m.column;
		mat = new double[row * column];
	}
	else if (row != m.row || column != m.column)
		cout << "Matrix = WARNING" << endl;
	memcpy(mat, m.mat, row * column * sizeof(double));
	return *this;
}
void Matrix::Init(int new_row, int new_column)
{
	row = new_row; column = new_column;
	mat = new double[row * column];
	memset(mat, 0, column * row * sizeof(double));
}
Matrix& Matrix::operator-=(const Matrix& x)
{
	if (this->row != x.row || this->column != x.column)
		return *this;
	for (int i = 0; i < x.row; i++)
		for (int j = 0; j < x.column; j++)
			this->mat[i*column+j] -= x.mat[i*column+j];
	return *this;
}

Matrix& Matrix::operator-=(const double x)
{
	for (int i = 0; i < row; i++)
		for (int j = 0; j < column; j++)
			this->mat[i*column+j] -= x;
	return *this;
}
Matrix& Matrix::operator+=(const Matrix& x)
{
	if (this->row != x.row || this->column != x.column)
		return *this;
	for (int i = 0; i < x.row; i++)
		for (int j = 0; j < x.column; j++)
			this->mat[i * column + j] += x.mat[i * column + j];
	return *this;
}
Matrix& Matrix::operator+=(const double x)
{
	for (int i = 0; i < row; i++)
		for (int j = 0; j < column; j++)
			this->mat[i * column + j] += x;
	return *this;
}
Matrix& Matrix::operator*=(const Matrix& x)
{
	if (this->row != x.row || this->column != x.column)
		return *this;
	for (int i = 0; i < x.row; i++)
		for (int j = 0; j < x.column; j++)
			this->mat[i * column + j] *= x.mat[i * column + j];
	return *this;
}
Matrix& Matrix::operator*=(const double x)
{
	for (int i = 0; i < row; i++)
		for (int j = 0; j < column; j++)
			this->mat[i * column + j] *= x;
	return *this;
}
Matrix& Matrix::operator/=(const double x)
{
	double tmp = x;
	if (tmp == 0)
		tmp = 1e-5;
	for (int i = 0; i < row; i++)
		for (int j = 0; j < column; j++)
			this->mat[i * column + j] /= tmp;
	return *this;
}
Matrix& Matrix::operator/=(const Matrix& x)
{
	if (this->row != x.row || this->column != x.column)
		return *this;
	for (int i = 0; i < x.row; i++)
		for (int j = 0; j < x.column; j++)
		{
			if (x.mat[i * column + j] == 0)
			{
				this->mat[i * column + j] /= 1e-8;
				continue;
			}
			this->mat[i * column + j] /= x.mat[i * column + j];
		}
	return *this;
}
void Matrix::clear()
{
	memset(mat, 0, column *row* sizeof(double));
}
void Matrix::ran(double range,RandomNum& ra)
{

	for (int i = 0; i < row; i++)
		for (int j = 0; j < column; j++)
		{
			mat[i * column + j] = ra.RandomInGauss()*range;
		}
}
void Matrix::del()
{
	delete[] mat;
	mat = nullptr;
	row = column = 0;
}
Matrix::~Matrix()
{
	delete[] mat;
	mat = nullptr;
	row = column = 0;
}
void Matrix::show()
{
	for (int i = 0; i < row; i++)
	{
		for (int ii = 0; ii < column; ii++)
		{
			cout << mat[i * column + ii] << "\t";
		}
		cout << endl;
	}
	cout << endl;
}

Vector::Vector(int new_len)
{
	len = new_len;
	vec = new double[new_len];
	memset((void*)vec, 0, len * sizeof(double));
}
Vector::Vector(const Vector& v)
{
	//delete[]vec;
	len = v.len;
	if (vec == nullptr)
		vec = new double[len];
	memcpy(vec, v.vec, len * sizeof(double));
}
Vector& Vector::operator=(const Vector& x)
{
	if (vec == nullptr)
	{
		len = x.len;
		vec = new double[len];

	}
	else if (len != x.len)
		cout << "Vector = WARNING" << endl;
	memcpy(vec, x.vec, len * sizeof(double));
	return *this;
}
Vector& Vector::operator=(const double x)
{
	for (int i = 0; i < len; i++)
		this->vec[i] = x;
	return *this;
}
Vector::~Vector()
{
	len = 0;
	delete[] vec;
	vec = nullptr;
}
void Vector::del()
{
	len = 0;
	delete[] vec;
	vec = nullptr;
}
void Vector::Init(int new_len,double start)
{
	if (vec != nullptr)delete[]vec;
	len = new_len;
	vec = new double[new_len];
	memset((void*)vec, start, len * sizeof(double));
}
Vector& Vector::operator+=(const Vector& x)
{
	if (this->len != x.len)
	{
		cout << "Vector += WARNING" << endl;
		return *this;
	}
	for (int i = 0; i < x.len; i++)
		this->vec[i] += x.vec[i];
	return *this;
}
Vector& Vector::operator+=(const double& x)
{
	for (int i = 0; i < len; i++)
		this->vec[i] += x;
	return *this;
}
Vector& Vector::operator/=(const double& x)
{
	double tmp = x;
	if (tmp == 0)
		tmp = 1e-5;
	for (int i = 0; i < len; i++)
		this->vec[i] /= tmp;
	return *this;
}
Vector& Vector::operator/=(const Vector& x)
{
	if (this->len != x.len)
	{
		cout << "Vector /= WARNING" << endl;
		return *this;
	}
	for (int i = 0; i < x.len; i++)
	{
		double div = x.vec[i];
		if (div == 0) div = 1e-5;
		this->vec[i] /= div;

	}
	return *this;
}

Vector& Vector::operator*=(const Vector& x)
{
	if (this->len != x.len)
	{
		cout << "Vector *= WARNING" << endl;
		return *this;
	}
	for (int i = 0; i < x.len; i++)
		this->vec[i] *= x.vec[i];
	return *this;
}
Vector& Vector::operator*=(const double& x)
{
	for (int i = 0; i < len; i++)
		this->vec[i] *= x;
	return *this;
}
Vector& Vector::operator-=(const Vector& x)
{
	if (this->len != x.len)
	{
		cout << "Vector -= WARNING" << endl;
		return *this;
	}
	for (int i = 0; i < x.len; i++)
		this->vec[i] -= x.vec[i];
	return *this;
}
Vector& Vector::operator-=(const double& x)
{
	for (int i = 0; i < len; i++)
		this->vec[i] -= x;
	return *this;
}
void Vector::clear()
{
	//if(vec!=nullptr)
	memset(vec, 0, len * sizeof(double));
}
void Vector::ran(double range,RandomNum& ra)
{
	for (int i = 0; i < len; i++)
	{
		vec[i] = ra.RandomInGauss()*range;
	}
}
void Vector::show()
{
	for (int i = 0; i < len; i++)
		cout << vec[i] << "\t";
	cout << endl;
}
void Vector::set(double* v)
{
	memcpy(vec, v, sizeof(double) * len);
}
void Vector::read(double* v)
{
	memcpy(v, vec, sizeof(double) * len);
}
void Vector::set(int* v)
{
	for (int i = 0; i < len; i++)
		vec[i] = v[i];
}
void Vector::set(double d)
{
	memset((void*)vec, d, len * sizeof(double));
}
void Vector::read(int* v)
{
	for (int i = 0; i < len; i++)
		v[i] = vec[i];
}
