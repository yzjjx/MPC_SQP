q = sym('q',[7,1]);
dq = sym('dq',[7,1]);
tau = sym('tau',[7,1]);
s = [q;dq];

% 创建对角矩阵
Q = sym('Q',[14,1]);
Q = diag(Q);

c = sym('c',[7,1]);
c = diag(c);

tau_prev = sym('tau_prev', [7, 1]);  % 上一拍力矩
lambda = sym('lambda', 'real');

e = s - ones(14, 1);
delta_tau = tau - tau_prev;

cost_fun = e.' * Q * e + lambda * (delta_tau.' * delta_tau);

x = [s; tau_prev];  % 21×1 增广状态
z = [x; tau];       % 28×1 求导变量
H = hessian(cost_fun, z);