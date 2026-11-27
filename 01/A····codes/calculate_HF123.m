% 按论文第2.2节公式(1)-(3)，读取NASA原始数据并在命令行打印HF。
% 直接运行本脚本。HF_results保留全部结果，HF1/HF2/HF3为对应列向量。
% 自动保存到01/B···results/HF_results.csv和HF_results.mat。
% 论文正文HF1/HF2的名称与公式颠倒，此处严格采用公式：
% HF1 = tVmax-t0；HF2 = tImin-tVmax；HF3 = t4.0-t3.8（秒）。
% 阈值：Vmax=4.2 V，Imin=0.02 A；取首次达到阈值的采样时刻。
% 实现约定：首次正向电流>0.02 A作为充电起点，排除记录前的静置/放电脉冲。
% 不插值、不平滑；阈值缺失或起点已越过电压阈值时保留NaN。
% 每行对应一个原始charge记录，不依赖容量文件，不与放电循环强行配对。
% 每块电池、每列HF分别作Min-Max到[0,1]，再映射到[-1,1]供tanh使用。
% 此处用完整寿命作描述性预处理；正式训练须仅用训练数据拟合缩放参数。
% 条件c包含NASA/LiCoO2类型、周期序号及实际充电电压窗口；SOH不是条件。
clc;
projectDir = fileparts(fileparts(fileparts(mfilename('fullpath'))));
dataDir = fullfile(projectDir,'数据','5. Battery Data Set', ...
    '1. BatteryAgingARC-FY08Q4');
batteryIDs = {'B0005','B0006','B0007','B0018'};
HF_results = table();
HF_scalers = table();
fprintf('HF1=tVmax-t0, HF2=tImin-tVmax, HF3=t4.0-t3.8; unit: s\n');
for b = 1:numel(batteryIDs)
    id = batteryIDs{b};
    file = fullfile(dataDir,[id '.mat']);
    assert(isfile(file),'找不到NASA原始数据：%s',file);
    raw = load(file,id);
    cycles = raw.(id).cycle;
    records = find(strcmp({cycles.type},'charge'));
    n = numel(records);
    values = nan(n,3);
    status = strings(n,1);
    voltageWindow = nan(n,2);
    for k = 1:n
        [values(k,:),status(k)] = chargeHF(cycles(records(k)).data);
        d = cycles(records(k)).data;
        if all(isfield(d,{'Current_measured','Voltage_measured'}))
            current = double(d.Current_measured(:));
            voltage = double(d.Voltage_measured(:));
            start = find(current>0.02,1,'first');
            if ~isempty(start) && numel(current)==numel(voltage) ...
                    && all(isfinite(voltage(start:end)))
                voltageWindow(k,:) = [min(voltage(start:end)),max(voltage(start:end))];
            end
        end
    end
    T = table(repmat(string(id),n,1),(1:n)',records(:), ...
        values(:,1),values(:,2),values(:,3),status, ...
        'VariableNames',{'Battery','ChargeCycle','RawRecord', ...
        'HF1_s','HF2_s','HF3_s','Status'});
    % 缺失值保持NaN；常数列有限值归一化为0，避免除零。
    normalized = nan(n,3);
    for j = 1:3
        finiteRows = isfinite(values(:,j));
        assert(any(finiteRows),'%s HF%d没有有限值，无法归一化',id,j);
        low = min(values(finiteRows,j));
        high = max(values(finiteRows,j));
        span = high-low;
        if span==0
            normalized(finiteRows,j) = 0;
        else
            normalized(finiteRows,j) = (values(finiteRows,j)-low)/span;
        end
        HF_scalers = [HF_scalers; table(string(id),j,low,high,span,sum(finiteRows), ...
            'VariableNames',{'Battery','Feature','Min_s','Max_s','Range_s','FitCount'})]; %#ok<AGROW>
    end
    T.HF1_minmax = normalized(:,1);
    T.HF2_minmax = normalized(:,2);
    T.HF3_minmax = normalized(:,3);
    T.HF1_gan = 2*normalized(:,1)-1;
    T.HF2_gan = 2*normalized(:,2)-1;
    T.HF3_gan = 2*normalized(:,3)-1;
    T.ValidHF = all(isfinite(values),2);
    % 全部四块电池均为NASA LiCoO2，类型编码1，并非电池ID的顺序编码。
    T.BatteryType = repmat("NASA_LiCoO2",n,1);
    T.TypeCode = ones(n,1);
    T.Cycle_minmax = ((1:n)'-1)/max(n-1,1);
    T.VoltageMin_V = voltageWindow(:,1);
    T.VoltageMax_V = voltageWindow(:,2);
    T.HF3WindowMin_V = repmat(3.8,n,1);
    T.HF3WindowMax_V = repmat(4.0,n,1);
    fprintf('\n%s: %d charge records; %d complete HF rows\n', ...
        id,n,sum(all(isfinite(values),2)));
    fprintf('ChargeCycle RawRecord       HF1(s)       HF2(s)       HF3(s)  Status\n');
    for k = 1:n
        fprintf('%11d %9d %12.6f %12.6f %12.6f  %s\n', ...
            k,records(k),values(k,1),values(k,2),values(k,3),char(status(k)));
    end
    HF_results = [HF_results; T]; %#ok<AGROW>
end
HF1 = HF_results.HF1_s;
HF2 = HF_results.HF2_s;
HF3 = HF_results.HF3_s;
% X_health每行三项健康特征；c_condition与其逐行对应，保留缺失行供追溯。
X_health = HF_results{:,{'HF1_minmax','HF2_minmax','HF3_minmax'}};
X_gan = HF_results{:,{'HF1_gan','HF2_gan','HF3_gan'}};
conditionNames = {'TypeCode','Cycle_minmax','VoltageMin_V','VoltageMax_V'};
c_condition = HF_results{:,conditionNames};
validRows = HF_results.ValidHF & all(isfinite(c_condition),2);
preprocessing = struct('fitScope','per-battery full-life finite values; descriptive only', ...
    'healthRange',[0,1],'ganRange',[-1,1], ...
    'conditionNames',{conditionNames},'typeCode1','NASA LiCoO2', ...
    'voltageWindow','measured min/max after positive charge start, in volts', ...
    'trainingNote','Refit scalers using training data only before model evaluation.');
resultDir = fullfile(projectDir,'01','B···results');
if ~isfolder(resultDir), mkdir(resultDir); end
writetable(HF_results,fullfile(resultDir,'HF_results.csv'));
writetable(HF_scalers,fullfile(resultDir,'HF_scalers.csv'));
save(fullfile(resultDir,'HF_results.mat'),'HF_results','HF1','HF2','HF3', ...
    'X_health','X_gan','c_condition','conditionNames','validRows','HF_scalers','preprocessing');
fprintf('\nAll results are available in HF_results; units: seconds.\n');
fprintf('CSV and MAT saved to: %s\n',resultDir);

function [hf,status] = chargeHF(d)
hf = nan(1,3);
status = "";
if ~all(isfield(d,{'Time','Voltage_measured','Current_measured'}))
    status = "missing_signal"; return;
end
t = double(d.Time(:));
v = double(d.Voltage_measured(:));
i = double(d.Current_measured(:));
if isempty(t) || numel(t)~=numel(v) || numel(t)~=numel(i) ...
        || any(~isfinite([t;v;i])) || any(diff(t)<=0)
    status = "invalid_signal"; return;
end
start = find(i>0.02,1,'first');
if isempty(start), status = "no_charge_start"; return; end
t = t(start:end); v = v(start:end); i = i(start:end);
upper = find(v>=4.2,1,'first');
if v(1)>=4.2
    status = status + "CC_start_left_censored;";
elseif isempty(upper)
    status = status + "missing_4p2V;";
else
    hf(1) = t(upper)-t(1);
    finish = find((1:numel(t))'>=upper & abs(i)<=0.02,1,'first');
    if isempty(finish)
        status = status + "missing_0p02A;";
    else
        hf(2) = t(finish)-t(upper);
    end
end
low = find(v>=3.8,1,'first');
high = find(v>=4.0,1,'first');
if v(1)>=3.8
    status = status + "3p8V_start_left_censored;";
elseif isempty(low) || isempty(high)
    status = status + "missing_3p8_or_4p0V;";
else
    hf(3) = t(high)-t(low);
end
if strlength(status)==0, status = "ok"; end
end
