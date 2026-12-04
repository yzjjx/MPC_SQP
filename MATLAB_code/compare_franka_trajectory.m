function compare_franka_trajectory(referenceFile, measuredFile)
%COMPARE_FRANKA_TRAJECTORY 绘制 Franka 七轴参考与实测轨迹对比图。
%   compare_franka_trajectory() 使用项目默认参考轨迹和 Traj_out 中最近修改的 TXT。
%   compare_franka_trajectory(referenceFile, measuredFile) 对比指定的两个文件。

projectDir = fileparts(fileparts(mfilename('fullpath')));
if nargin < 1 || isempty(referenceFile)
    referenceFile = fullfile(projectDir, 'Traj_in', 'circle_R200_joint_poses_Franka_V100.txt');
end
if nargin < 2 || isempty(measuredFile)
    files = dir(fullfile(projectDir, 'Traj_out', '1_41_500Hz.txt'));
    files = files(~[files.isdir]);
    assert(~isempty(files), 'Traj_out 中没有实测轨迹 TXT 文件。');
    [~, latest] = max([files.datenum]);
    measuredFile = fullfile(files(latest).folder, files(latest).name);
end

joints = 1:7;
columns = ["time_s", compose("q%d_rad", joints), compose("dq%d_rad_s", joints)];
reference = readTrajectory(referenceFile, columns);
measured = readTrajectory(measuredFile, columns);
assert(size(reference, 1) >= 2, '参考轨迹至少需要两个采样点。');

% C++ 将参考时间归零，实测时间已经相对于 MPC 跟踪起点。
referenceTime = reference(:, 1) - reference(1, 1);
measuredTime = measured(:, 1);
[~, runName] = fileparts(measuredFile);

plotJoints(referenceTime, reference(:, 1 + joints), measuredTime, measured(:, 1 + joints), ...
    'Joint position tracking', 'Position (rad)', runName);
plotJoints(referenceTime, reference(:, 8 + joints), measuredTime, measured(:, 8 + joints), ...
    'Joint velocity tracking', 'Velocity (rad/s)', runName);
end

function values = readTrajectory(path, columns)
assert(isfile(path), '找不到轨迹文件 %s。', path);
options = detectImportOptions(path, 'FileType', 'text', 'Delimiter', '\t');
assert(all(ismember(columns, options.VariableNames)), ...
    '%s 缺少时间、关节位置或关节速度列。', path);
options.SelectedVariableNames = cellstr(columns);
options = setvartype(options, options.SelectedVariableNames, 'double');
data = readtable(path, options);
values = data{:, cellstr(columns)};
assert(~isempty(values) && all(isfinite(values(:))), '%s 没有有效的轨迹数据。', path);
assert(all(diff(values(:, 1)) > 0), '%s 的时间戳必须严格递增。', path);
end

function plotJoints(referenceTime, reference, measuredTime, measured, heading, yLabel, runName)
fig = figure('Name', heading, 'Color', 'white');
layout = tiledlayout(fig, 4, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
title(layout, sprintf('%s | %s', heading, runName), 'Interpreter', 'none');
xlabel(layout, 'Time (s)');
ylabel(layout, yLabel);

measuredStyle = 'b-';
if isscalar(measuredTime)
    measuredStyle = 'b.';
end
axesHandles = gobjects(1, size(reference, 2));
for joint = 1:numel(axesHandles)
    ax = nexttile(layout);
    axesHandles(joint) = ax;
    plot(ax, referenceTime, reference(:, joint), 'k--', 'DisplayName', 'Reference');
    hold(ax, 'on');
    plot(ax, measuredTime, measured(:, joint), measuredStyle, 'DisplayName', 'Measured');
    title(ax, sprintf('Joint %d', joint));
    grid(ax, 'on');
end
legend(axesHandles(1), 'Location', 'best');
linkaxes(axesHandles, 'x');
end
