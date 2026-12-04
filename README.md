# Franka 单重打靶MPC：使用SQP求解器

使用单重打靶法实现MPC控制器，使用Pinocchio计算ABA，使用显式欧拉积分预测

力矩初始猜测使用RNEA计算，方便优化器计算

## 实现流程

### 动力学建模与递推
主要代码实在在文件：`src\Control_Dynamics.cpp`  

首先是加载模型的函数 `loadModel(const std::string& urdf)`  输入URDF地址即可建立无重力补偿模型

之后，创建构造函数，进行成员初始化

```c++
ControlDynamics::ControlDynamics(const std::string& urdf)
    : model_(loadModel(urdf)), data_(model_)
{
}
```

然后，写推进下一状态的函数step，其中变量类型`AugmentedState`等可以在头文件`include\franka_types.h` 里面查看

```c++
AugmentedState ControlDynamics::step(const AugmentedState& x, const JointVector& u, double dt)
{
    const auto q = x.head<kJoints>();
    const auto dq = x.segment<kJoints>(kJoints);
    const JointVector ddq = pinocchio::aba(model_, data_, q, dq, u);
    AugmentedState next;
    next << q + dt * dq, dq + dt * ddq, u;
    return next;
}
```

同时也提供了其余的计算函数，如计算加速度雅可比矩阵的函数：  `AccelerationJacobian accelerationJacobian(const State& x, const JointVector& u);`  即 $J_u = \frac{\partial ddq}{\partial u} $ ，还有计算RNEA的函数 `JointVector inverseDynamics(const State& x, const JointVector& acceleration);`

### 代价函数
先说代价函数，代价函数相对来说好构建一些，单个预测节点的原始数学公式为：

$$
\begin{equation*}
\ell_k(x_k, u_k)
= \big(s_k - s_k^{\mathrm{ref}}\big)^\top Q \big(s_k - s_k^{\mathrm{ref}}\big)
+ 10^{-4} \|u_k - u_{k-1}\|_2^2
\end{equation*}
$$

其中 $s_k$ 为所有状态向量，前面为期望位置，后面为期望速度。上述公式前面一项为误差计算，后面一项为力矩平滑项

之后，还有计算代价函数梯度的函数`cost_fun_gradient(const AugmentedState& x, const JointVector& torque, const State& reference,Eigen::Ref<Eigen::VectorXd> Lx, Eigen::Ref<Eigen::VectorXd> Lu, const TrackingQ& Q)`

代码使用计算之后的梯度

$$
\frac{\partial}{\partial s_i} \big[ w_i (s_i - s_i^{\mathrm{ref}})^2 \big]
= 2 w_i (s_i - s_i^{\mathrm{ref}}).
$$

之后再后面加入代价函数对力矩的梯度

$$
\frac{\partial \ell_{\Delta u}}{\partial u_k}
= 2\lambda \left(u_k - u_{k-1}\right).
$$

后面还有计算代价函数Hessian的函数

以第七轴位置误差加了权重10为例，得到Hessian计算为：

$$
\underbrace{10(q_7 - q_7^{\mathrm{ref}})^2}_{\text{代价}}
\xrightarrow{\text{求一次导数}}
\underbrace{20(q_7 - q_7^{\mathrm{ref}})}_{\text{梯度}}
\xrightarrow{\text{再求一次导数}}
\underbrace{20}_{\text{Hessian 对应元素}}.
$$

这里可以使用MATLAB方便计算Hessian的符号表达式，参见代码：`MATLAB_code\Hessian_test.m`

<div align="center">
    <img src="fig\Hessian符号求解.png">
    <br>
</div>

### 约束函数

这里约束函数只有不等式约束，比较简单，不再进行说明，参考代码`src\nonlcon.cpp`

### 控制器函数


## 实验

## 3 RTI_SQP效果

### 3.1 预测时间离散节点改变
这一组使用0.08s的预测时间，选择节点分别是6,21,41，81,其中，81个节点已经不能完成任务，对比图如下：

<div align="center">
    <img src="fig/增加节点.png">
    <br>
</div>

增加节点确实会增加轨迹精度，但是节点太多也会增加耗时

耗时分析：

| 节点数 | 动力学雅可比 (ms) | Hessian 组装与传播 (ms) | QP 求解 (ms) |
|---:|---:|---:|---:|
| 6 | 0.027 | 0.045 | 0.019 |
| 21 | 0.098 | 0.322 | 0.142 |
| 41 | 0.193 | 1.013 | 0.674 |
| 81 | 0.419 | 3.693 | 5.563 |

下面增加一组使用2s的预测时间，选择节点分别是41,81,101,其中101节点已经不能完成任务，对比图如下：

<div align="center">
    <img src="fig/预测时间2增加节点.png">
    <br>
</div>

### 3.2 预测时间改变
这一组对照实验选择节点41,对照预测时间0.08，0.1,1,2的结果，对比图如下：

<div align="center">
    <img src="fig/预测时间对比.png">
    <br>
</div>

在相同节点下，增加预测时间确实会引起误差，因为预测时间变长，离散时间间隔h变长，欧拉法的累积误差会更多

| 预测时域 | 动力学雅可比 (ms) | Hessian 组装与传播 (ms) | QP 求解 (ms) | 超过 2 ms 的轮次 |
|---:|---:|---:|---:|---:|
| 0.08 s | 0.193 | 1.013 | 0.674 | 99.9% |
| 0.10 s | 0.197 | 1.025 | 0.693 | 99.8% |
| 1.00 s | 0.196 | 1.031 | 0.478 | 57.7% |
| 2.00 s | 0.203 | 1.038 | 0.492 | 72.1% |

相同的节点，1s和2s相对于短预测时间，QP求解时间会降低

推测可能是QP内部的迭代次数少了

### 3.3 增大关节代价函数惩罚
这一组对照实验选择节点41,预测时间0.08s，关节代价惩罚分别为7轴10与7轴1，对比图如下：

<div align="center">
    <img src="fig/权重改变.png">
    <br>
</div>

增加权重会增加轨迹跟踪精度

### 3.4 更换积分预测方法
这一组对照实验更换积分方法，分别更换积分方法为一阶显式欧拉、二阶梯形法，四阶RK4，预测时间长，预测节点少，才能凸显积分预测方法对MPC的作用，因此使用1s下，使用41节点，看误差关系

<div align="center">
    <img src="fig/积分方法改变.png">
    <br>
</div>

| 积分方法 | 位置 RMSE（mrad） | 速度 RMSE（mrad/s） | 平均 MPC 求解耗时（ms） | 平均力矩更新间隔（ms） |
|---|---:|---:|---:|---:|
| 显式欧拉 | 40.00 | 51.11 | 1.99 | 2.14 |
| 梯形法 | 39.60 | 52.87 | 2.37 | 2.40 |
| RK4 | 40.29 | 53.03 | 3.18 | 3.20 |

换成梯形法或 RK4 对提高跟踪精度没什么用，还增加了求解耗时。