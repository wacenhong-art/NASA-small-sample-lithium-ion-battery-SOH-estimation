% 仅评价已有最终预测：先在命令行设置 SOHEvaluationOnly=true，再运行main。
% 默认仍执行完整训练流程；仅评价完成后自动清除此开关。
if exist('SOHEvaluationOnly','var') && isequal(SOHEvaluationOnly,true)
    clear SOHEvaluationOnly
    evaluationDir=fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), ...
        '01','B···results');
    cached=load(fullfile(evaluationDir,'SCFGAN_results.mat'),'result');
    cached.result=addSOHEvaluation(cached.result,evaluationDir);
    save(fullfile(evaluationDir,'SCFGAN_results.mat'),'-struct','cached','-v7.3');
    SCFGAN_result=cached.result;
    return
end
% 完整流程：HF提取 -> SCF-GAN增强 -> STL分解 -> 分量预测 -> 重要性加权 -> BiLSTM时间特征 -> Temporal attention时间上下文 -> 动态融合与SOH回归。
% 所有实现及辅助函数均在本文件中，直接运行main即可。
%% 1. HF提取与描述性预处理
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

%% 2–6. SCF-GAN -> STL -> 分量预测 -> 重要性加权 -> BiLSTM -> Temporal attention
% 训练部分重新拟合缩放参数，不使用上面的全寿命描述性归一化结果。
% 下方调用本文件的局部函数；配置参数及实现约定见下方函数注释。
SCFGAN_result = train_SCFGAN(HF_results);

%% HF提取辅助函数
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

%% 2. SCF-GAN增强：配置、源电池训练及目标电池数据生成
function result = train_SCFGAN(HF_results, cfg)
% SCF-GAN + STL + TimesNet/iTransformer + 9维特征及component attention，公式(5)-(26)。
% 本局部函数由main调用；省略HF表时读取已有HF_results.mat。
% 以下选项示例需用于上方main中的局部函数调用，不能在命令行独立调用。
% train_SCFGAN(ForecastOnly=true) 复用已有STL，仅训练三个分量模型。
% train_SCFGAN(AttentionOnly=true) 复用已有9维特征，仅执行公式(25)。
% AttentionTheta为9个特征对应的logits；默认零初始化，尚未经训练。
% train_SCFGAN(TemporalOnly=true) 复用加权特征，训练BiLSTM及Temporal attention并导出64维时间上下文。
% 输出四维[HF1,HF2,HF3,SOH]，SOH=放电容量/2.0 Ah，绝非条件输入。
arguments
    HF_results table = table()
    cfg.Seed (1,1) double = 42
    cfg.MaxEpochs (1,1) double = 500
    cfg.Patience (1,1) double = 50
    cfg.BatchSize (1,1) double = 32
    cfg.LearnRate (1,1) double = 0.001
    cfg.LambdaFM (1,1) double = 0.1
    cfg.NoiseDim (1,1) double = 16
    cfg.Hidden (1,3) double = [256 512 256]
    cfg.SyntheticSets (1,1) double = 5
    cfg.UseGPU (1,1) logical = false
    cfg.STLOnly (1,1) logical = false
    cfg.ForecastOnly (1,1) logical = false
    cfg.RunForecast (1,1) logical = true
    cfg.TemporalOnly (1,1) logical = false
    cfg.RunTemporal (1,1) logical = true
    cfg.RunFusionWeights (1,1) logical = true
    cfg.FusionOnly (1,1) logical = false
    cfg.FusionHidden (1,3) double {mustBeInteger,mustBePositive} = [64 32 16]
    cfg.FusionEpochs (1,1) double {mustBeInteger,mustBePositive} = 100
    cfg.RegressionHidden (1,1) double {mustBeInteger,mustBePositive} = 16
    cfg.TemporalWindow (1,1) double {mustBeInteger,mustBePositive} = 10
    cfg.TemporalHidden (1,1) double {mustBeInteger,mustBePositive} = 32
    cfg.TemporalEpochs (1,1) double {mustBeInteger,mustBePositive} = 100
    cfg.AttentionOnly (1,1) logical = false
    cfg.AttentionTheta (1,9) double {mustBeFinite} = zeros(1,9)
    cfg.ForecastEpochs (1,1) double {mustBeInteger,mustBePositive} = 100
    cfg.ForecastBatchSize (1,1) double {mustBeInteger,mustBePositive} = 64
    cfg.ForecastLearnRate (1,1) double {mustBePositive} = 0.001
    cfg.STLPeriod (1,1) double {mustBeInteger,mustBeGreaterThanOrEqual(cfg.STLPeriod,2)} = 5
    cfg.STLSeasonalWindow (1,1) double {mustBeInteger,mustBeGreaterThanOrEqual(cfg.STLSeasonalWindow,3)} = 7
    cfg.STLRobustIterations (1,1) double {mustBeInteger,mustBeNonnegative} = 2
end
assert(cfg.MaxEpochs>=1 && cfg.Patience>=1 && cfg.BatchSize>=2);
assert(all(cfg.Hidden>=1) && cfg.NoiseDim>=1 && cfg.SyntheticSets==5);
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
outDir = fullfile(root,'01','B···results');
assert(sum([cfg.FusionOnly cfg.TemporalOnly cfg.AttentionOnly cfg.ForecastOnly cfg.STLOnly])<=1, ...
    'FusionOnly、TemporalOnly、AttentionOnly、ForecastOnly和STLOnly不能同时启用');
% train_SCFGAN(FusionOnly=true) 复用已有时间上下文，训练公式(27)-(28)并生成最终SOH。
if cfg.FusionOnly
    loaded = load(fullfile(outDir,'SCFGAN_results.mat'),'result');
    result = addFusionWeights(loaded.result,cfg,outDir);
    save(fullfile(outDir,'SCFGAN_results.mat'),'result','-v7.3');
    return
end
if cfg.TemporalOnly
    loaded = load(fullfile(outDir,'SCFGAN_results.mat'),'result');
    result = addTemporalFeatures(loaded.result,cfg,outDir);
    save(fullfile(outDir,'SCFGAN_results.mat'),'result','-v7.3');
    return
end
if cfg.AttentionOnly
    loaded = load(fullfile(outDir,'SCFGAN_results.mat'),'result');
    result = addComponentAttention(loaded.result,cfg,outDir);
    save(fullfile(outDir,'SCFGAN_results.mat'),'result','-v7.3');
    return
end
% 复用已有STL数据，跳过GAN与STL重算。
if cfg.ForecastOnly
    loaded = load(fullfile(outDir,'SCFGAN_results.mat'),'result');
    result = addComponentForecast(loaded.result,cfg,outDir);
    save(fullfile(outDir,'SCFGAN_results.mat'),'result','-v7.3');
    return
end
% 已有增强数据可直接运行 train_SCFGAN(STLOnly=true)，不重新训练GAN。
if cfg.STLOnly
    loaded = load(fullfile(outDir,'SCFGAN_results.mat'),'result');
    result = addSTL(loaded.result,cfg,outDir);
    save(fullfile(outDir,'SCFGAN_results.mat'),'result','-v7.3');
    return
end
if isempty(HF_results)
    loaded = load(fullfile(outDir,'HF_results.mat'),'HF_results');
    HF_results = loaded.HF_results;
end
rng(cfg.Seed,'twister');
sourceIDs = ["B0005","B0006"];
targetIDs = ["B0007","B0018"];
% 按原始记录唯一配对充电/随后放电；不用两个向量的相同下标强配。
data = pairCapacity(HF_results,root);
sourceTrain = false(height(data),1); sourceValidation = sourceTrain;
data.Split = repmat("unused",height(data),1);
for id = sourceIDs
    rows = find(data.Battery==id);
    % 完整覆盖所有三个固定HF所需阈值：3.8 -> 4.0 -> 4.2 V和截止电流。
    usable = data.Valid(rows) & data.VoltageMin_V(rows)<3.8 ...
        & data.VoltageMax_V(rows)>=4.2;
    eligible = rows(usable);
    cut = floor(0.8*numel(eligible));
    assert(cut>=2 && cut<numel(eligible),'源电池有效记录不足');
    sourceTrain(eligible(1:cut)) = true;
    sourceValidation(eligible(cut+1:end)) = true;
    data.Split(rows(sourceTrain(rows))) = "gan_train";
    data.Split(rows(sourceValidation(rows))) = "gan_validation";
end
for id = targetIDs
    rows = find(data.Battery==id); n = max(data.Cycle(rows));
    k = data.Cycle(rows);
    split = repmat("heldout_20_60",numel(rows),1);
    split(k<=floor(0.2*n)) = "target_real_train";
    split(k>floor(0.6*n) & k<=floor(0.8*n)) = "target_validation";
    split(k>floor(0.8*n)) = "target_test";
    data.Split(rows) = split;
end
assert(any(sourceTrain) && any(sourceValidation),'源训练集或源验证集为空');
assert(~any(ismember(data.Battery(sourceTrain|sourceValidation),targetIDs)));
names = {'HF1_s','HF2_s','HF3_s','SOH'};
rawX = data{:,names};
scaler.Low = min(rawX(sourceTrain,:),[],1);
scaler.Span = max(rawX(sourceTrain,:),[],1)-scaler.Low;
scaler.Span(scaler.Span==0) = 1;
scaler.CycleMax = max(data.Cycle(sourceTrain));
scaler.FitBatteries = sourceIDs;
scaler.FitRows = find(sourceTrain);
% c=[类型,绝对循环/源训练最大循环,固定充电窗口起点/4.2,终点/4.2]。
% 固定窗口不读取目标后期实际电压。当前数据只支持这一窗口，不声称学到任意窗口迁移。
C = conditions(data.Cycle,scaler);
X = single((2*(rawX-scaler.Low)./scaler.Span-1)');
Xtr = X(:,sourceTrain); Ctr = C(:,sourceTrain);
Xval = X(:,sourceValidation); Cval = C(:,sourceValidation);
fprintf('SCF-GAN: source train=%d, source validation=%d; targets excluded.\n', ...
    size(Xtr,2),size(Xval,2));
fprintf('Output: HF1/HF2/HF3/SOH; source-training-only scalers; seed=%d\n',cfg.Seed);
G = initGenerator(cfg.NoiseDim+size(C,1),size(C,1),cfg.Hidden,4);
D = initDiscriminator(4+size(C,1),cfg.Hidden);
if cfg.UseGPU
    assert(canUseGPU,'GPU不可用');
    G = dlupdate(@gpuArray,G); D = dlupdate(@gpuArray,D);
    Xtr=gpuArray(Xtr); Ctr=gpuArray(Ctr); Xval=gpuArray(Xval); Cval=gpuArray(Cval);
end
bn = initBN(cfg.Hidden,G.W1);
sn = initSN(D);
avgG=[]; sqG=[]; avgD=[]; sqD=[]; step=0;
bestScore=inf; stale=0; bestEpoch=0;
history = nan(cfg.MaxEpochs,7);
% 固定源验证噪声，验证指标不随随机重采样漂移，不访问目标数据。
zval = randn(cfg.NoiseDim,size(Xval,2),'like',Xval);
for epoch = 1:cfg.MaxEpochs
    order = randperm(size(Xtr,2));
    % 合并最后不足2个的样本，CBN禁止单样本方差为零的训练批次。
    batches = ceil(numel(order)/cfg.BatchSize);
    if mod(numel(order),cfg.BatchSize)==1 && batches>1, batches=batches-1; end
    sums=zeros(1,4); count=0;
    for batch=1:batches
        lo=(batch-1)*cfg.BatchSize+1;
        hi=min(batch*cfg.BatchSize,numel(order));
        if batch==batches, hi=numel(order); end
        idx=order(lo:hi); b=numel(idx); step=step+1;
        real=dlarray(Xtr(:,idx)); c=dlarray(Ctr(:,idx));
        z=dlarray(randn(cfg.NoiseDim,b,'like',Xtr)); % (6)
        sn=updateSN(D,sn,3); % (9)-(10)，逐次保留幂迭代向量
        [ld,gd]=dlfeval(@discriminatorLoss,G,D,real,c,z,sn,bn);
        [D,avgD,sqD]=adamupdate(D,gd,avgD,sqD,step,cfg.LearnRate,0.9,0.999); % (16)
        sn=updateSN(D,sn,3);
        [lg,gg,fm,adv,newBN]=dlfeval(@generatorLoss,G,D,real,c,z,sn,bn,cfg.LambdaFM);
        [G,avgG,sqG]=adamupdate(G,gg,avgG,sqG,step,cfg.LearnRate,0.9,0.999); % (15)
        bn=newBN;
        losses=double(gather(extractdata([ld lg fm adv])));
        assert(all(isfinite(losses)),'训练损失非有限值，epoch=%d',epoch);
        sums=sums+b*losses; count=count+b;
    end
    sn=updateSN(D,sn,10);
    [score,valLG,valFM]=validationScore(G,D,Xval,Cval,zval,sn,bn,cfg.LambdaFM);
    history(epoch,:)=[sums/count score valLG valFM];
    if score<bestScore-1e-6
        bestScore=score; bestG=G; bestD=D; bestBN=bn; bestSN=sn;
        bestEpoch=epoch; stale=0;
    else
        stale=stale+1;
    end
    if epoch==1 || mod(epoch,10)==0
        fprintf('Epoch %d: LD=%.4f LG=%.4f FM=%.4f sourceVal=%.4f stale=%d\n', ...
            epoch,history(epoch,1:3),score,stale);
    end
    if stale>=cfg.Patience, break; end
end
G=bestG; D=bestD; bn=bestBN; sn=bestSN;
trainingHistory=array2table([(1:epoch)' history(1:epoch,:)], ...
    'VariableNames',{'Epoch','LD','LG','LFM','GAdversarial','SourceValMSE','SourceValLG','SourceValFM'});
% 五个独立噪声实现；每组覆盖原始前20%的循环网格，不生成验证/测试循环。
synthetic=table();
for id=targetIDs
    rows=find(data.Battery==id & data.Split=="target_real_train");
    c=conditions(data.Cycle(rows),scaler);
    if cfg.UseGPU, c=gpuArray(c); end
    for setID=1:cfg.SyntheticSets
        z=randn(cfg.NoiseDim,numel(rows),'like',c);
        y=generator(G,dlarray(z),dlarray(c),bn,false);
        y=double(gather(extractdata(y)))';
        physical=(y+1)/2.*scaler.Span+scaler.Low;
        T=data(rows,{'Battery','Cycle'});
        T.SyntheticSet=repmat(setID,height(T),1);
        T.HF1_s=physical(:,1); T.HF2_s=physical(:,2); T.HF3_s=physical(:,3);
        T.SOH=physical(:,4); T.Capacity_Ah=2*T.SOH;
        T.IsSynthetic=true(height(T),1);
        synthetic=[synthetic;T]; %#ok<AGROW>
    end
end
assert(all(isfinite(synthetic{:,{'HF1_s','HF2_s','HF3_s','SOH'}}),'all'));
assert(all(synthetic{:,{'HF1_s','HF2_s','HF3_s','SOH'}}>0,'all'));
realTrain=data(data.Split=="target_real_train" & data.Valid, ...
    {'Battery','Cycle','HF1_s','HF2_s','HF3_s','SOH','Capacity_Ah'});
realTrain.SyntheticSet=zeros(height(realTrain),1);
realTrain.IsSynthetic=false(height(realTrain),1);
augmented=[realTrain;synthetic(:,realTrain.Properties.VariableNames)];
validation=data(data.Split=="target_validation",:);
test=data(data.Split=="target_test",:);
% 无效真实样本保留在validation/test表，Valid列供后续模型筛选，不补值。
protocol=struct('SourceBatteries',sourceIDs,'TargetBatteries',targetIDs, ...
    'RatedCapacity_Ah',2,'RealTrainingFraction',0.2, ...
    'UnusedInterval',[0.2 0.6],'ValidationInterval',[0.6 0.8], ...
    'TestInterval',[0.8 1],'GenerationWindow_V',[3.8 4.2], ...
    'GenerationCycles','first 20% only; 5 independent draws per cycle', ...
    'ConditionNames',{{'NASA_LiCoO2','Cycle/sourceTrainMax','3.8/4.2','4.2/4.2'}}, ...
    'EarlyStopping','last 20% eligible source rows; normalized joint output MSE with fixed noise', ...
    'BestEpoch',bestEpoch,'BestSourceValMSE',bestScore);
% 保存CPU模型，便于在无GPU设备上加载。
G=dlupdate(@gather,G); D=dlupdate(@gather,D);
for j=1:3, bn.mu{j}=gather(bn.mu{j}); bn.var{j}=gather(bn.var{j}); end
for j=1:4, sn.u{j}=gather(sn.u{j}); sn.v{j}=gather(sn.v{j}); end
result=struct('Generator',G,'Discriminator',D,'BN',bn,'SN',sn, ...
    'Config',cfg,'Scaler',scaler,'Protocol',protocol,'TrainingHistory',trainingHistory, ...
    'Synthetic',synthetic,'AugmentedTrain',augmented,'Validation',validation, ...
    'Test',test,'DataUsage',data);
result = addSTL(result,cfg,outDir);
if cfg.RunForecast, result = addComponentForecast(result,cfg,outDir); end
save(fullfile(outDir,'SCFGAN_results.mat'),'result','-v7.3');
writetable(synthetic,fullfile(outDir,'SCFGAN_synthetic.csv'));
writetable(augmented,fullfile(outDir,'SCFGAN_augmented_train.csv'));
writetable(validation,fullfile(outDir,'SCFGAN_validation.csv'));
writetable(test,fullfile(outDir,'SCFGAN_test.csv'));
writetable(data,fullfile(outDir,'SCFGAN_data_usage.csv'));
writetable(trainingHistory,fullfile(outDir,'SCFGAN_training_history.csv'));
fprintf('Best source epoch=%d. Real train=%d + synthetic=%d = %d.\n', ...
    bestEpoch,height(realTrain),height(synthetic),height(augmented));
end

%% 3. STL分解
function result=addSTL(result,cfg,outDir)
% 论文(17): X_t=T_t+S_t+R_t。周期/窗口未在论文中指定，以下为可调实现参数。
% 每个电池、每个SyntheticSet独立处理；仅使用增强训练段，不读取验证/测试。
% 重算分解后旧分量模型不再对应新数据，清除旧缓存。
if isfield(result,'ComponentForecast'), result=rmfield(result,'ComponentForecast'); end
if isfield(result,'ComponentAttention'), result=rmfield(result,'ComponentAttention'); end
if isfield(result,'TemporalFeatures'), result=rmfield(result,'TemporalFeatures'); end
input=result.AugmentedTrain;
names={'HF1_s','HF2_s','HF3_s','SOH'};
output=input;
for j=1:numel(names)
    for suffix=["_T","_S","_R"]
        output.(string(names{j})+suffix)=nan(height(input),1);
    end
end
p=cfg.STLPeriod; ns=cfg.STLSeasonalWindow;
assert(mod(ns,2)==1,'STLSeasonalWindow必须为奇数');
nt=ceil(1.5*p/(1-1.5/ns)); nt=nt+mod(nt+1,2);
nl=p+mod(p+1,2);
for id=unique(input.Battery)'
    sets=unique(input.SyntheticSet(input.Battery==id))';
    for setID=sets
        rows=find(input.Battery==id & input.SyntheticSet==setID);
        [cycle,order]=sort(input.Cycle(rows)); rows=rows(order);
        assert(all(diff(cycle)>0),'电池%s组%d循环号重复',id,setID);
        grid=(cycle(1):cycle(end))';
        assert(numel(rows)>=2*p,'电池%s组%d不足两个STL周期',id,setID);
        positions=cycle-cycle(1)+1;
        for j=1:numel(names)
            x=input{rows,names(j)};
            assert(all(isfinite(x)),'STL输入必须为有限值');
            % 仅在本组训练范围内插值缺口，不压缩时间轴；输出只保留原样本。
            filled=interp1(cycle,x,grid,'linear');
            [trend,season,residual]=stlLoess(filled,p,ns,nt,nl,cfg.STLRobustIterations);
            trend=trend(positions); season=season(positions); residual=residual(positions);
            output{rows,{[names{j} '_T'],[names{j} '_S'],[names{j} '_R']}}= ...
                [trend season residual];
            assert(max(abs(x-trend-season-residual))<=1e-10*max(1,max(abs(x))), ...
                'STL重构误差过大');
        end
    end
end
result.STL=struct('Train',output,'Variables',{names},'Period',p, ...
    'SeasonalWindow',ns,'TrendWindow',nt,'LowpassWindow',nl, ...
    'RobustIterations',cfg.STLRobustIterations, ...
    'Equation','X = T + S + R', ...
    'ParameterNote','Paper does not specify STL period/windows; configurable implementation assumptions', ...
    'MissingCycles','Linear interpolation inside each training group only; output retains original rows', ...
    'Grouping','Battery + SyntheticSet; training cycles only');
writetable(output,fullfile(outDir,'SCFGAN_augmented_train_STL.csv'));
fprintf('STL: %d rows, HF1/HF2/HF3/SOH -> T/S/R; period=%d cycles.\n',height(output),p);
end

%% 4. TimesNet/iTransformer分量预测与9维融合特征
function result=addComponentForecast(result,cfg,outDir)
% (18)-(23)：三个HF分量的10步历史 -> 下一步SOH对应分量。
% 仅处理离线增强训练段；所有预测为拟合值，绝非独立测试结果。
assert(isfield(result,'STL'),'请先运行STL分解');
rng(cfg.Seed,'twister');
t=result.STL.Train; L=10; components=["T","S","R"];
predictions=table(); fusion=table(); models=struct(); sequences=struct();
featureNames={'PredT','PredS','PredR','LagErrorT','LagErrorS','LagErrorR', ...
    'RatioT','RatioS','RatioR'};
for id=unique(t.Battery)'
    rowsAll=find(t.Battery==id); meta=table(); X=cell(1,3); Y=[];
    % 真实/五组合成不拼成长序列，窗口不得跨组或跨缺失循环。
    for setID=unique(t.SyntheticSet(rowsAll))'
        rows=find(t.Battery==id & t.SyntheticSet==setID);
        [cycles,order]=sort(t.Cycle(rows)); rows=rows(order);
        for n=L+1:numel(rows)
            r=rows(n-L:n);
            if any(diff(cycles(n-L:n))~=1), continue; end
            meta=[meta;t(r(end),{'Battery','Cycle','SyntheticSet','IsSynthetic'})]; %#ok<AGROW>
            for c=1:3
                cols=cellstr(["HF1_s_","HF2_s_","HF3_s_"]+components(c));
                X{c}(:,:,height(meta))=single(t{r(1:L),cols});
                Y(height(meta),c)=t{r(end),cellstr("SOH_"+components(c))}; %#ok<AGROW>
            end
        end
    end
    N=height(meta); assert(N>0,'电池%s没有连续的11步样本',id);
    prediction=zeros(N,3); model=cell(1,3);
    for c=1:3
        [model{c},prediction(:,c)]=fitComponent(X{c},single(Y(:,c)'),c,cfg);
    end
    lagError=zeros(N,3); hasLag=false(N,1);
    for n=2:N
        if meta.SyntheticSet(n)==meta.SyntheticSet(n-1) && meta.Cycle(n)==meta.Cycle(n-1)+1
            lagError(n,:)=Y(n-1,:)-prediction(n-1,:); hasLag(n)=true;
        end
    end
    denominator=sum(abs(prediction),2);
    ratio=abs(prediction)./max(denominator,eps);
    ratio(denominator<=eps,:)=1/3;
    f=[prediction lagError ratio]; assert(size(f,2)==9 && all(isfinite(f),'all'));
    p=meta; p.TrueT=Y(:,1); p.TrueS=Y(:,2); p.TrueR=Y(:,3);
    p.PredT=prediction(:,1); p.PredS=prediction(:,2); p.PredR=prediction(:,3);
    p.TrueSOH=sum(Y,2); p.SumPredSOH=sum(prediction,2);
    p.ErrorT=Y(:,1)-prediction(:,1); p.ErrorS=Y(:,2)-prediction(:,2);
    p.ErrorR=Y(:,3)-prediction(:,3); % 当步误差仅用于诊断，不放入融合输入
    q=[meta array2table(f,'VariableNames',featureNames)]; q.HasLagError=hasLag;
    predictions=[predictions;p]; fusion=[fusion;q]; %#ok<AGROW>
    models.(char(id))=model;
    sequences.(char(id))=struct('T',X{1},'S',X{2},'R',X{3}, ...
        'Targets',Y,'Metadata',meta);
end
result.ComponentForecast=struct('Models',models,'Sequences',sequences, ...
    'Predictions',predictions,'Fusion',fusion,'FeatureNames',{featureNames}, ...
    'WindowLength',L,'Horizon',1,'Config',cfg, ...
    'InputVariables',{{'HF1_s','HF2_s','HF3_s'}},'Target','SOH component', ...
    'ErrorDefinition','previous consecutive sample: actual - prediction; first/missing = 0', ...
    'RatioDefinition','abs(prediction_i)/sum(abs(predictions)); all-zero = 1/3', ...
    'Scope','Offline augmented training only; fitted predictions, not out-of-fold or validation/test', ...
    'STLCaveat','Existing two-sided STL uses future values within training segment; not online evaluation');
writetable(predictions,fullfile(outDir,'SCFGAN_component_predictions.csv'));
writetable(fusion,fullfile(outDir,'SCFGAN_fusion9.csv'));
fprintf('Component forecasts: %d training windows, 9 fusion features.\n',height(fusion));
result=addComponentAttention(result,cfg,outDir);
end

%% 5. 特征重要性加权
function result=addComponentAttention(result,cfg,outDir)
% (25) x_attn = x .* softmax(theta_c)，softmax沿9维特征轴计算。
% 输入表每行对应一个时间步；相同权重广播至所有批次及时间步。
% 此处只实现component attention；theta_c须在后续权重学习器中联合训练。
assert(isfield(result,'ComponentForecast'),'请先生成9维融合特征');
names=result.ComponentForecast.FeatureNames;
fusion=result.ComponentForecast.Fusion;
x=fusion{:,names};
assert(size(x,2)==9 && ~isempty(x) && all(isfinite(x),'all'), ...
    '融合特征必须是非空有限值N×9矩阵');
theta=cfg.AttentionTheta;
weights=exp(theta-max(theta)); weights=weights/sum(weights);
xattn=x.*weights;
weightedNames=cellstr("Attn_"+string(names));
weighted=fusion(:,{'Battery','Cycle','SyntheticSet','IsSynthetic'});
weighted=[weighted array2table(xattn,'VariableNames',weightedNames)];
weighted.HasLagError=fusion.HasLagError;
weightTable=table(string(names(:)),theta(:),weights(:), ...
    'VariableNames',{'Feature','ThetaC','AttentionWeight'});
result.ComponentAttention=struct('ThetaC',theta,'Weights',weights, ...
    'FeatureNames',{names},'WeightedFeatureNames',{weightedNames}, ...
    'WeightedFeatures',weighted,'Equation','x_attn = x .* softmax(theta_c)', ...
    'SoftmaxDimension','9 feature channels; shared across batches and time steps', ...
    'ParameterStatus','Configured logits; default zero initialization, no attention training performed', ...
    'Scope',result.ComponentForecast.Scope);
writetable(weighted,fullfile(outDir,'SCFGAN_fusion9_attention.csv'));
writetable(weightTable,fullfile(outDir,'SCFGAN_component_attention_weights.csv'));
fprintf('Component attention (25): %d x 9 weighted features; configured logits, not trained here.\n',size(x,1));
if isfield(result,'TemporalFeatures'), result=rmfield(result,'TemporalFeatures'); end
if cfg.RunTemporal, result=addTemporalFeatures(result,cfg,outDir); end
end

%% 6. BiLSTM时间依赖特征
function result=addTemporalFeatures(result,cfg,outDir)
% 连续历史窗口 -> BiLSTM全部隐藏状态 -> 公式(26)时间上下文(2*hidden维)。
% 用窗口末步SOH监督训练辅助回归头；导出回归头之前的时间上下文z。
% 双向仅遍历窗口内数据；上游双侧STL及拟合预测仍限制其为离线训练特征。
assert(isfield(result,'ComponentAttention'),'请先生成重要性加权特征');
rng(cfg.Seed,'twister');
t=result.ComponentAttention.WeightedFeatures;
names=result.ComponentAttention.WeightedFeatureNames;
p=result.ComponentForecast.Predictions;
keys={'Battery','Cycle','SyntheticSet','IsSynthetic'};
assert(isequal(t(:,keys),p(:,keys)),'加权特征与SOH标签行顺序不一致');
L=cfg.TemporalWindow; X=cell(0,1); Y=zeros(0,1); endRows=zeros(0,1);
for id=unique(t.Battery)'
    for setID=unique(t.SyntheticSet(t.Battery==id))'
        rows=find(t.Battery==id & t.SyntheticSet==setID);
        [cycles,order]=sort(t.Cycle(rows)); rows=rows(order);
        assert(all(diff(cycles)>0),'同组循环号必须唯一');
        for n=L:numel(rows)
            if any(diff(cycles(n-L+1:n))~=1), continue; end
            r=rows(n-L+1:n);
            X{end+1,1}=single(t{r,names}'); %#ok<AGROW>
            Y(end+1,1)=p.TrueSOH(r(end)); %#ok<AGROW>
            endRows(end+1,1)=r(end); %#ok<AGROW>
        end
    end
end
assert(numel(Y)>=2 && all(isfinite(Y)),'连续窗口不足或SOH标签无效');
assert(all(cellfun(@(x) all(isfinite(x),'all'),X)),'时间窗口含无效值');
% 仅用训练窗口拟合归一化参数，不读取验证/测试数据。
a=cat(2,X{:}); mu=mean(a,2); sigma=max(std(a,0,2),single(1e-6));
X=cellfun(@(x) (x-mu)./sigma,X,'UniformOutput',false);
ym=mean(Y); ys=max(std(Y),1e-6);
% 论文未定义a_t的具体映射，此处约定a_t=tanh(Wa*h_t+ba)。
% BiLSTM、注意力映射/向量及辅助SOH回归头共同训练；公式(27)-(28)另接可训练融合回归头。
layers=[sequenceInputLayer(numel(names),'Normalization','none','Name','weighted_input')
    bilstmLayer(cfg.TemporalHidden,'OutputMode','sequence','Name','temporal_bilstm')];
net=dlnetwork(layers);
D=2*cfg.TemporalHidden;
params.Wa=dlarray(single(sqrt(2/(2*D))*randn(D,D)));
params.ba=dlarray(zeros(D,1,'single'));
params.v=dlarray(single(randn(1,D)/sqrt(D)));
params.Wp=dlarray(single(randn(1,D)/sqrt(D)));
params.bp=dlarray(single(0));
assert(~cfg.UseGPU,'Temporal attention目前使用CPU，请设置UseGPU=false');
inputs=permute(cat(3,X{:}),[1 3 2]); % features x batch x time
labels=single((Y-ym)/ys)';
netAvg=[]; netSq=[]; paramAvg=[]; paramSq=[]; iteration=0;
lossHistory=zeros(cfg.TemporalEpochs,1);
for epoch=1:cfg.TemporalEpochs
    order=randperm(numel(Y)); total=0;
    for first=1:cfg.ForecastBatchSize:numel(Y)
        idx=order(first:min(first+cfg.ForecastBatchSize-1,numel(Y)));
        xb=dlarray(inputs(:,idx,:),'CBT');
        yb=dlarray(labels(:,idx));
        [loss,gn,gp]=dlfeval(@temporalLoss,net,params,xb,yb);
        iteration=iteration+1;
        [net,netAvg,netSq]=adamupdate(net,gn,netAvg,netSq,iteration,cfg.ForecastLearnRate);
        [params,paramAvg,paramSq]=adamupdate(params,gp,paramAvg,paramSq,iteration,cfg.ForecastLearnRate);
        total=total+double(extractdata(loss))*numel(idx);
    end
    lossHistory(epoch)=total/numel(Y);
end
h=zeros(numel(Y),D); alpha=zeros(numel(Y),L);
for first=1:cfg.ForecastBatchSize:numel(Y)
    idx=first:min(first+cfg.ForecastBatchSize-1,numel(Y));
    hidden=predict(net,dlarray(inputs(:,idx,:),'CBT'));
    [context,weights]=temporalContext(hidden,params);
    h(idx,:)=double(extractdata(context))';
    alpha(idx,:)=reshape(double(extractdata(weights)),numel(idx),L);
end
info=struct('TrainingLoss',lossHistory);
assert(all(isfinite(alpha),'all') && all(abs(sum(alpha,2)-1)<1e-5), ...
    'Temporal attention权重必须有限且沿时间轴和为1');
assert(isequal(size(h),[numel(Y),2*cfg.TemporalHidden]) && all(isfinite(h),'all'), ...
    'BiLSTM隐藏特征维度或数值异常');
featureNames=cellstr("Temporal_"+compose('%03d',1:size(h,2)));
features=[t(endRows,keys) array2table(h,'VariableNames',featureNames)];
result.TemporalFeatures=struct('Network',net,'TrainingInfo',info,'AttentionParameters',params, ...
    'Features',features,'FeatureNames',{featureNames},'InputNames',{names}, ...
    'InputMean',mu,'InputStd',sigma,'TargetMean',ym,'TargetStd',ys, ...
    'WindowLength',L,'HiddenUnits',cfg.TemporalHidden,'EndRows',endRows, ...
    'Config',cfg,'TrainingTarget','SOH at window end', ...
    'Scope','Offline augmented training fitted features only; no validation/test evaluation', ...
    'AttentionStatus',result.ComponentAttention.ParameterStatus);
writetable(features,fullfile(outDir,'SCFGAN_bilstm_temporal_features.csv'));
% 保留原TemporalFeatures字段/CSV接口，数值现在为公式(26)的上下文z。
weightNames=cellstr("Alpha_"+compose('%03d',1:L));
weightTable=[t(endRows,keys) array2table(alpha,'VariableNames',weightNames)];
result.TemporalFeatures.Representation='Temporal context z, equation (26)';
result.TemporalFeatures.AttentionWeights=weightTable;
result.TemporalFeatures.AttentionMapping='a_t=tanh(Wa*h_t+ba); scores=v*a_t; softmax over time';
result.TemporalFeatures.TemporalAttentionStatus='Jointly trained with BiLSTM using auxiliary SOH regression loss';
writetable(features,fullfile(outDir,'SCFGAN_temporal_context.csv'));
writetable(weightTable,fullfile(outDir,'SCFGAN_temporal_attention_weights.csv'));
fprintf('Temporal attention (26): %d windows x %d context features.\n',height(features),size(h,2));
if cfg.RunFusionWeights, result=addFusionWeights(result,cfg,outDir); end
end

%% 7. 全连接网络与Softmax：公式(27)的三个融合权重
function result=addFusionWeights(result,cfg,outDir)
% z -> FC1/ReLU -> FC2/ReLU -> FC3/ReLU(z3) -> FC4 -> Softmax。
% 论文未指定z3处理层的宽度/激活，此处采用可配置的三层ReLU MLP。
% 固定上游时间上下文，联合训练公式(27)权重头和公式(28)回归头。
assert(isfield(result,'TemporalFeatures'),'请先生成公式(26)时间上下文');
f=result.TemporalFeatures;
x=single(f.Features{:,f.FeatureNames}');
assert(~isempty(x) && all(isfinite(x),'all'),'时间上下文为空或含非有限值');
stream=RandStream('mt19937ar','Seed',cfg.Seed);
widths=[size(x,1),cfg.FusionHidden,3];
params=struct();
for layer=1:4
    W=single(sqrt(2/widths(layer))*randn(stream,widths(layer+1),widths(layer)));
    b=zeros(widths(layer+1),1,'single');
    params.(['W' num2str(layer)])=W;
    params.(['b' num2str(layer)])=b;
end
% 按时间窗口末行匹配三个分量；禁止用错循环或把真实分量作为输入。
keys={'Battery','Cycle','SyntheticSet','IsSynthetic'};
p=result.ComponentForecast.Predictions(f.EndRows,:);
assert(isequal(f.Features(:,keys),p(:,keys)),'融合上下文与分量预测行不一致');
comp=single(p{:,{'PredT','PredS','PredR'}}');
y=single(p.TrueSOH');
assert(all(isfinite(comp),'all') && all(isfinite(y),'all'),'融合训练数据含无效值');
params.Wf=single(sqrt(2)*randn(stream,cfg.RegressionHidden,1));
params.bf=zeros(cfg.RegressionHidden,1,'single');
params.Wp=single(randn(stream,1,cfg.RegressionHidden)/sqrt(cfg.RegressionHidden));
params.bp=mean(y);
params=dlupdate(@dlarray,params);
avg=[]; sq=[]; step=0; history=zeros(cfg.FusionEpochs,1);
for epoch=1:cfg.FusionEpochs
    order=randperm(numel(y)); total=0;
    for first=1:cfg.ForecastBatchSize:numel(y)
        idx=order(first:min(first+cfg.ForecastBatchSize-1,numel(y)));
        [loss,grad]=dlfeval(@fusionLoss,params,dlarray(x(:,idx)), ...
            dlarray(comp(:,idx)),dlarray(y(:,idx)));
        value=double(extractdata(loss));
        assert(isfinite(value),'融合回归损失非有限');
        step=step+1;
        [params,avg,sq]=adamupdate(params,grad,avg,sq,step,cfg.ForecastLearnRate);
        total=total+value*numel(idx);
    end
    history(epoch)=total/numel(y);
end
[pred,weights,fused,z3]=fusionForward(params,dlarray(x),dlarray(comp));
pred=double(extractdata(pred))'; fused=double(extractdata(fused))';
weights=double(extractdata(weights)); z3=double(extractdata(z3));
assert(all(isfinite(pred)) && all(isfinite(fused)),'最终SOH预测非有限');
params=dlupdate(@extractdata,params);
% 每个样本的三个分量权重非负且和为1。
assert(size(weights,1)==3 && all(isfinite(weights),'all') ...
    && all(weights>=0 & weights<=1,'all') ...
    && all(abs(sum(weights,1)-1)<1e-6),'公式(27)融合权重无效');
keys={'Battery','Cycle','SyntheticSet','IsSynthetic'};
weightTable=[f.Features(:,keys),array2table(double(weights'), ...
    'VariableNames',{'wT','wS','wR'})];
result.FusionWeights=struct('Weights',weightTable,'Parameters',params, ...
    'ProcessedContext',z3','InputFeatureNames',{f.FeatureNames}, ...
    'HiddenWidths',cfg.FusionHidden,'Seed',cfg.Seed, ...
    'Equation','w = Softmax(W4*z3 + b4)', ...
    'ComponentOrder',{{'trend','seasonal','residual'}}, ...
    'ParameterStatus','Weight and regression heads jointly trained with SOH MSE; upstream frozen', ...
    'ArchitectureConvention','Three fully connected ReLU layers; widths not specified by paper', ...
    'Scope',f.Scope);
writetable(weightTable,fullfile(outDir,'SCFGAN_fusion_weights.csv'));
output=[p(:,keys),p(:,{'PredT','PredS','PredR','TrueSOH'})];
output.wT=weights(1,:)'; output.wS=weights(2,:)'; output.wR=weights(3,:)';
output.WeightedComponent=fused; output.PredSOH=pred;
output.ErrorSOH=pred-output.TrueSOH;
result.SOHPrediction=struct('Predictions',output,'Parameters',params, ...
    'TrainingLoss',history,'Config',cfg, ...
    'Equation','yhat = Wp*ReLU(Wf*sum(w_i*Xcomp_i)+bf)+bp', ...
    'RMSE',sqrt(mean(output.ErrorSOH.^2)),'MAE',mean(abs(output.ErrorSOH)), ...
    'Scope',f.Scope,'TrainingStatus','Frozen upstream; equations (27)-(28) heads trained with MSE');
writetable(output,fullfile(outDir,'SCFGAN_soh_predictions.csv'));
writetable(table((1:cfg.FusionEpochs)',history,'VariableNames',{'Epoch','MSE'}), ...
    fullfile(outDir,'SCFGAN_fusion_training_history.csv'));
result=addSOHEvaluation(result,outDir);
end

%% 8. 最终SOH预测性能：公式(30)
function result=addSOHEvaluation(result,outDir)
% SOH为容量比值。RMSE/MAE同时输出原值和乘100的百分点值。
% 常规MAPE = mean(abs((yhat-y)./y))*100；零真实值时未定义，返回NaN。
% 论文(30)标为MAPE的式子是sum(abs(yhat-y))/sum(y)，另列保留此口径。
% R2使用1-SSE/sum((y-mean(y)).^2)，常数真实值或单样本时返回NaN。
assert(isfield(result,'SOHPrediction'),'尚无最终SOH预测，请先运行融合回归');
p=result.SOHPrediction.Predictions;
assert(~isempty(p) && all(isfinite(p.TrueSOH)) && all(isfinite(p.PredSOH)), ...
    'SOH评价要求非空且真实值、预测值全部有限');
assert(all(p.TrueSOH>=0),'SOH真实值不能为负');
summary=table();
batteries=["ALL";unique(string(p.Battery),'stable')];
for b=1:numel(batteries)
    for kind=["All","Real","Synthetic"]
        selected=true(height(p),1);
        if b>1, selected=string(p.Battery)==batteries(b); end
        if kind=="Real", selected=selected & ~logical(p.IsSynthetic); end
        if kind=="Synthetic", selected=selected & logical(p.IsSynthetic); end
        if ~any(selected), continue; end
        y=double(p.TrueSOH(selected)); yhat=double(p.PredSOH(selected));
        err=yhat-y; n=numel(y);
        rmse=sqrt(mean(err.^2)); mae=mean(abs(err));
        mape=NaN; paperMAPE=NaN; r2=NaN;
        if all(y~=0), mape=100*mean(abs(err./y)); end
        if sum(y)>0, paperMAPE=100*sum(abs(err))/sum(y); end
        sst=sum((y-mean(y)).^2);
        if n>1 && sst>0, r2=1-sum(err.^2)/sst; end
        row=table(batteries(b),kind,n,rmse,mae,100*rmse,100*mae,mape,r2,paperMAPE, ...
            'VariableNames',{'Battery','Samples','N','RMSE','MAE','RMSE_pp', ...
            'MAE_pp','MAPE_percent','R2','Eq30_MAPE_percent'});
        summary=[summary;row]; %#ok<AGROW>
    end
end
scope=string(result.SOHPrediction.Scope);
summary.Scope=repmat(scope,height(summary),1);
result.SOHPrediction.RMSE=summary.RMSE(1);
result.SOHPrediction.MAE=summary.MAE(1);
result.SOHPrediction.MAPE=summary.MAPE_percent(1);
result.SOHPrediction.R2=summary.R2(1);
result.SOHPrediction.Evaluation=struct('Summary',summary, ...
    'Reference','Paper equation (30)', ...
    'MAPEDefinition','mean(abs((prediction-reference)/reference))*100; zero reference => NaN', ...
    'Eq30MAPEDefinition','sum(abs(prediction-reference))/sum(reference)*100', ...
    'R2Definition','1-sum((prediction-reference).^2)/sum((reference-mean(reference)).^2)', ...
    'Units','RMSE/MAE: SOH ratio; *_pp: percentage points; MAPE columns: percent', ...
    'Scope',scope);
writetable(summary,fullfile(outDir,'SCFGAN_soh_metrics.csv'));
fprintf('\nFinal SOH evaluation (equation 30); scope: %s\n',char(scope));
disp(summary(:,1:end-1));
fprintf('RMSE_pp/MAE_pp: percentage points; MAPE columns: percent.\n');
fprintf('These are fitted training predictions, including synthetic samples; not validation/test performance.\n');
end

function [pred,w,fused,z3]=fusionForward(p,x,comp)
z=x;
for k=1:3
    z=max(p.(['W' num2str(k)])*z+p.(['b' num2str(k)]),0);
end
z3=z;
w=softmaxLocal(p.W4*z3+p.b4,1);
fused=sum(w.*comp,1);
pred=p.Wp*max(p.Wf*fused+p.bf,0)+p.bp;
end

function [loss,grad]=fusionLoss(p,x,comp,y)
pred=fusionForward(p,x,comp);
loss=mean((pred-y).^2,'all');
grad=dlgradient(loss,p);
end

function [z,alpha]=temporalContext(hidden,p)
% hidden: D x B x T；每个窗口单独在T轴归一化，绝不跨窗口加权。
h=stripdims(hidden);
D=size(h,1); B=size(h,2); T=size(h,3);
a=tanh(p.Wa*reshape(h,D,[])+p.ba);
scores=reshape(p.v*a,1,B,T);
alpha=softmaxLocal(scores,3);
z=sum(h.*alpha,3);
end

function [loss,gn,gp]=temporalLoss(net,p,x,y)
hidden=forward(net,x);
z=temporalContext(hidden,p);
pred=p.Wp*z+p.bp;
loss=mean((pred-y).^2,'all');
[gn,gp]=dlgradient(loss,net.Learnables,p);
end

%% 模型训练、网络结构及数据处理辅助函数
function [model,prediction]=fitComponent(x,y,component,cfg)
L=size(x,1); C=size(x,2); N=size(x,3);
assert(N==numel(y) && all(isfinite(x),'all') && all(isfinite(y)));
mu=mean(x,[1 3]); sigma=std(x,0,[1 3]); sigma=max(sigma,1e-6);
ym=mean(y); ys=max(std(y),1e-6);
x=(x-mu)./sigma; y=(y-ym)/ys;
if component==1
    architecture=struct('Kind','TimesNet','Depth',3,'Width',32,'Hidden',64,'TopK',3,'Kernels',[1 3 5]);
elseif component==2
    architecture=struct('Kind','TimesNet','Depth',1,'Width',16,'Hidden',32,'TopK',2,'Kernels',[1 3]);
else
    architecture=struct('Kind','iTransformer','Depth',2,'Width',32,'Hidden',64,'Heads',4);
end
p=initComponent(architecture,L,C); avg=[]; sq=[]; step=0;
if cfg.UseGPU
    assert(canUseGPU,'GPU不可用'); p=dlupdate(@gpuArray,p); x=gpuArray(x); y=gpuArray(y);
end
history=zeros(cfg.ForecastEpochs,1);
for epoch=1:cfg.ForecastEpochs
    order=randperm(N); total=0;
    for start=1:cfg.ForecastBatchSize:N
        idx=order(start:min(start+cfg.ForecastBatchSize-1,N)); step=step+1;
        [loss,grad]=dlfeval(@componentLoss,p,dlarray(x(:,:,idx)),dlarray(y(:,idx)),architecture);
        value=double(gather(extractdata(loss)));
        assert(isfinite(value),'分量%d epoch%d损失非有限',component,epoch);
        grad=dlupdate(@(g) max(min(g,1),-1),grad);
        [p,avg,sq]=adamupdate(p,grad,avg,sq,step,cfg.ForecastLearnRate);
        total=total+numel(idx)*value;
    end
    history(epoch)=total/N;
    if epoch==1 || mod(epoch,20)==0 || epoch==cfg.ForecastEpochs
        fprintf('Component %d (%s) epoch %d/%d training MSE=%.6g\n', ...
            component,architecture.Kind,epoch,cfg.ForecastEpochs,history(epoch));
    end
end
% 单样本推理使FFT选频不依赖预测批次的组成，便于独立复用模型。
prediction=zeros(N,1);
for n=1:N
    prediction(n)=double(gather(extractdata(componentForward(p,dlarray(x(:,:,n)),architecture))))*ys+ym;
end
model=struct('Parameters',dlupdate(@gather,p),'Architecture',architecture, ...
    'InputMean',gather(mu),'InputStd',gather(sigma),'TargetMean',gather(ym), ...
    'TargetStd',gather(ys),'TrainingMSE',history,'Seed',cfg.Seed);
end

function p=initComponent(a,L,C)
D=a.Width; H=a.Hidden;
if strcmp(a.Kind,'TimesNet')
    p.Embed=weight(D,C); p.EmbedBias=dlarray(zeros(D,1,'single'));
    for l=1:a.Depth
        for j=1:numel(a.Kernels)
            k=a.Kernels(j);
            p.Block{l}.W1{j}=dlarray(randn(k,k,D,H,'single')*sqrt(2/(k*k*D)));
            p.Block{l}.B1{j}=dlarray(zeros(H,1,'single'));
            p.Block{l}.W2{j}=dlarray(randn(k,k,H,D,'single')*sqrt(2/(k*k*H)));
            p.Block{l}.B2{j}=dlarray(zeros(D,1,'single'));
        end
        p.Block{l}.Gain=dlarray(ones(1,D,1,'single'));
        p.Block{l}.Offset=dlarray(zeros(1,D,1,'single'));
    end
    p.Out=weight(1,L*D); p.OutBias=dlarray(single(0));
else
    p.Embed=weight(D,L); p.EmbedBias=dlarray(zeros(D,1,'single'));
    p.Embed2=weight(D,D); p.Embed2Bias=dlarray(zeros(D,1,'single'));
    for l=1:a.Depth
        for name=["Q","K","V","O"]
            p.Block{l}.(name)=weight(D,D);
        end
        p.Block{l}.F1=weight(H,D); p.Block{l}.B1=dlarray(zeros(H,1,'single'));
        p.Block{l}.F2=weight(D,H); p.Block{l}.B2=dlarray(zeros(D,1,'single'));
        p.Block{l}.G1=dlarray(ones(D,1,'single')); p.Block{l}.A1=dlarray(zeros(D,1,'single'));
        p.Block{l}.G2=dlarray(ones(D,1,'single')); p.Block{l}.A2=dlarray(zeros(D,1,'single'));
    end
    p.Project1=weight(H,D); p.ProjectBias1=dlarray(zeros(H,1,'single'));
    p.Project2=weight(1,H); p.ProjectBias2=dlarray(single(0));
    % 共享MLP先投影每个变量token，再学习三个HF到SOH的读出。
    p.Readout=weight(1,C); p.ReadoutBias=dlarray(single(0));
end
end

function [loss,grad]=componentLoss(p,x,y,a)
prediction=componentForward(p,x,a);
loss=mean((prediction-y).^2,'all'); grad=dlgradient(loss,p);
end

function y=componentForward(p,x,a)
L=size(x,1); C=size(x,2); B=size(x,3); D=a.Width;
if strcmp(a.Kind,'TimesNet')
    z=reshape(p.Embed*reshape(permute(x,[2 1 3]),C,[])+p.EmbedBias,D,L,B);
    z=permute(z,[2 1 3]);
    for l=1:a.Depth
        z=timesBlock(z,p.Block{l},a);
    end
    y=p.Out*reshape(z,L*D,B)+p.OutBias;
else
    % (21) 每个变量的整个10步历史成为一个token，attention在变量轴上。
    z=reshape(p.Embed*reshape(x,L,[])+p.EmbedBias,D,C,B);
    z=reshape(p.Embed2*reshape(geluLocal(z),D,[])+p.Embed2Bias,D,C,B);
    for l=1:a.Depth
        block=p.Block{l}; outputs=cell(1,B); dh=D/a.Heads;
        for b=1:B
            h=z(:,:,b); q=block.Q*h; k=block.K*h; v=block.V*h;
            heads=cell(1,a.Heads);
            for head=1:a.Heads
                r=(head-1)*dh+(1:dh);
                attention=softmaxLocal((q(r,:)'*k(r,:))/sqrt(dh),2);
                heads{head}=v(r,:)*attention';
            end
            h=normLocal(h+block.O*cat(1,heads{:}),1,block.G1,block.A1);
            ff=block.F2*geluLocal(block.F1*h+block.B1)+block.B2;
            outputs{b}=normLocal(h+ff,1,block.G2,block.A2);
        end
        z=cat(3,outputs{:});
    end
    tokenPred=p.Project2*geluLocal(p.Project1*reshape(z,D,[])+p.ProjectBias1)+p.ProjectBias2;
    y=p.Readout*reshape(tokenPred,C,B)+p.ReadoutBias; % (23)
end
end

function out=timesBlock(x,p,a)
L=size(x,1); D=size(x,2); B=size(x,3);
% (18) 每个样本独立FFT选频，去掉DC；深浅网络均逐块自适应选频。
% 离散top-k不求导；选中频点的DFT幅值用实数运算重算，融合权重参与反传。
raw=gather(extractdata(x));
spectrum=mean(abs(fft(raw,[],1)),2);
[~,order]=sort(spectrum(2:floor(L/2)+1,:,:),1,'descend');
F=floor(L/2); mask=false(F,1,B);
for b=1:B, mask(order(1:min(a.TopK,F),1,b),1,b)=true; end
values=cell(1,F); amplitudes=cell(1,F);
for f=1:F
    period=ceil(L/f); padded=ceil(L/period)*period;
    % (19) 每列一个周期；补零、二维卷积后裁回原始长度。
    hp=cat(1,x,zeros(padded-L,D,B,'like',extractdata(x)));
    image=reshape(hp,period,padded/period,D,B);
    v=inceptionLocal(image,p.W1,p.B1);
    v=inceptionLocal(geluLocal(v),p.W2,p.B2);
    v=reshape(v,padded,D,B); values{f}=v(1:L,:,:);
    angle=single(2*pi*f*(0:L-1)'/L);
    if isa(extractdata(x),'gpuArray'), angle=gpuArray(angle); end
    re=sum(x.*cos(angle),1); im=sum(x.*sin(angle),1);
    amplitudes{f}=mean(sqrt(re.^2+im.^2+1e-8),2);
end
penalty=single(~mask).*(-1e9);
if isa(extractdata(x),'gpuArray'), penalty=gpuArray(penalty); end
weights=softmaxLocal(cat(1,amplitudes{:})+penalty,1);
merged=values{1}.*weights(1,1,:);
for f=2:F, merged=merged+values{f}.*weights(f,1,:); end
% (20) 批量计算所有候选周期；未入选周期权重严格下溢到零。
out=normLocal(x+merged,2,p.Gain,p.Offset);
end

function y=inceptionLocal(x,weights,biases)
for j=1:numel(weights)
    v=dlconv(x,weights{j},biases{j},'Padding','same','DataFormat','SSCB');
    if j==1, y=v; else, y=y+v; end
end
y=y/numel(weights);
end

function y=normLocal(x,dim,gain,offset)
m=mean(x,dim); y=(x-m)./sqrt(mean((x-m).^2,dim)+1e-5);
y=y.*gain+offset;
end

function y=softmaxLocal(x,dim)
e=exp(x-max(x,[],dim)); y=e./sum(e,dim);
end

function y=geluLocal(x)
y=0.5*x.*(1+tanh(sqrt(2/pi)*(x+0.044715*x.^3)));
end

function [trend,season,residual]=stlLoess(x,p,ns,nt,nl,outer)
% STL内循环：去趋势、周期子序列LOESS、低通、去季节、趋势LOESS。
% 外循环用bisquare残差权重抑制异常点；不强制趋势单调。
x=double(x(:)); n=numel(x); t=(1:n)';
trend=zeros(n,1); weights=ones(n,1);
for robust=0:outer
    for inner=1:2
        detrended=x-trend;
        extended=zeros(n+2*p,1);
        for phase=1:p
            idx=(phase:p:n)';
            query=(phase-p:p:n+p)';
            extended(query+p)=localLoess(idx,detrended(idx),query,ns,weights(idx));
        end
        % 两次p点和一次3点移动平均，去掉扩展端后恰好n点。
        low=conv(conv(conv(extended,ones(p,1)/p,'valid'), ...
            ones(p,1)/p,'valid'),ones(3,1)/3,'valid');
        low=localLoess(t,low,t,nl,ones(n,1));
        season=extended(p+1:p+n)-low;
        trend=localLoess(t,x-season,t,nt,weights);
    end
    residual=x-trend-season;
    if robust<outer
        scale=6*median(abs(residual));
        if scale<=eps(max(1,max(abs(x)))), break; end
        u=abs(residual)/scale;
        weights=(1-u.^2).^2; weights(u>=1)=0;
    end
end
end

function fitted=localLoess(t,y,query,span,robust)
% 局部一次加权回归：tricube距离权重乘外循环稳健权重；支持端点外推。
fitted=zeros(size(query)); k=min(span,numel(t));
for i=1:numel(query)
    [distance,order]=sort(abs(t-query(i)));
    idx=order(1:k); d=distance(1:k);
    bandwidth=max(d)*(1+1e-12);
    if bandwidth==0, fitted(i)=y(idx(1)); continue; end
    w=(1-(d/bandwidth).^3).^3.*robust(idx);
    if nnz(w)>0
        a=[ones(k,1),t(idx)-query(i)];
        aw=a.*sqrt(w); yw=y(idx).*sqrt(w);
        if rank(aw)==2
            beta=aw\yw; fitted(i)=beta(1);
        else
            fitted(i)=sum(w.*y(idx))/sum(w);
        end
    else
        % 极端稳健权重退化时回退到同一局部邻域的距离权重。
        w=(1-(d/bandwidth).^3).^3;
        a=[ones(k,1),t(idx)-query(i)];
        beta=pinv(a.*sqrt(w))*(y(idx).*sqrt(w)); fitted(i)=beta(1);
    end
end
end

function data=pairCapacity(hf,root)
data=table();
for id=["B0005","B0006","B0007","B0018"]
    raw=load(fullfile(root,'数据','5. Battery Data Set', ...
        '1. BatteryAgingARC-FY08Q4',id+".mat"),id);
    cycles=raw.(id).cycle;
    discharge=find(strcmp({cycles.type},'discharge'));
    previousDischarge=0;
    for k=1:numel(discharge)
        rec=discharge(k);
        between=(previousDischarge+1):(rec-1);
        charges=between(strcmp({cycles(between).type},'charge'));
        previousDischarge=rec;
        values=nan(1,3); v=nan(1,2); chargeRecord=NaN;
        if isscalar(charges)
            chargeRecord=charges(1);
            row=find(string(hf.Battery)==id & hf.RawRecord==chargeRecord);
            assert(isscalar(row),'HF表的原始充电记录不唯一');
            values=hf{row,{'HF1_s','HF2_s','HF3_s'}};
            v=hf{row,{'VoltageMin_V','VoltageMax_V'}};
        end
        cap=double(cycles(rec).data.Capacity);
        assert(isscalar(cap),'容量必须是标量');
        valid=all(isfinite([values cap])) && all(values>0) && cap>0;
        T=table(id,k,chargeRecord,rec,values(1),values(2),values(3), ...
            cap,cap/2,v(1),v(2),valid,'VariableNames', ...
            {'Battery','Cycle','ChargeRecord','DischargeRecord','HF1_s','HF2_s', ...
            'HF3_s','Capacity_Ah','SOH','VoltageMin_V','VoltageMax_V','Valid'});
        data=[data;T]; %#ok<AGROW>
    end
end
end

function c=conditions(cycle,scaler)
n=numel(cycle);
c=single([ones(n,1) double(cycle)/scaler.CycleMax ...
    repmat(3.8/4.2,n,1) ones(n,1)]');
end

function p=initGenerator(input,nc,width,output)
last=input;
for j=1:3
    key=num2str(j);
    p.(['W' key])=weight(width(j),last);
    p.(['b' key])=dlarray(zeros(width(j),1,'single'));
    % 真正的CBN：gamma(c)=1+Ag*c，beta(c)=Ab*c，逐层条件调制(8)。
    p.(['Ag' key])=dlarray(0.01*randn(width(j),nc,'single'));
    p.(['Ab' key])=dlarray(zeros(width(j),nc,'single'));
    last=width(j);
end
p.W4=weight(output,last); p.b4=dlarray(zeros(output,1,'single'));
end

function p=initDiscriminator(input,width)
last=input;
for j=1:4
    if j<=3, n=width(j); else, n=1; end
    key=num2str(j); p.(['W' key])=weight(n,last);
    p.(['b' key])=dlarray(zeros(n,1,'single')); last=n;
end
end

function w=weight(out,in)
w=dlarray(randn(out,in,'single')*sqrt(2/(in+out)));
end

function bn=initBN(width,prototype)
for j=1:3
    bn.mu{j}=zeros(width(j),1,'like',extractdata(prototype));
    bn.var{j}=ones(width(j),1,'like',extractdata(prototype));
end
end

function [x,bn]=generator(p,z,c,bn,training)
x=[z;c]; % (7)
for j=1:3
    key=num2str(j); x=p.(['W' key])*x+p.(['b' key]);
    if training
        mu=mean(x,2); variance=mean((x-mu).^2,2);
        bn.mu{j}=0.9*bn.mu{j}+0.1*extractdata(mu);
        bn.var{j}=0.9*bn.var{j}+0.1*extractdata(variance);
    else
        mu=bn.mu{j}; variance=bn.var{j};
    end
    x=(1+p.(['Ag' key])*c).*((x-mu)./sqrt(variance+1e-5))+p.(['Ab' key])*c;
    x=max(x,0)+0.2*min(x,0); % 依公式(7)用LeakyReLU，表2/Fig3写ReLU
end
x=tanh(p.W4*x+p.b4);
end

function sn=initSN(p)
for j=1:4
    w=extractdata(p.(['W' num2str(j)]));
    u=ones(size(w,1),1,'like',w); sn.u{j}=u/norm(u);
    sn.v{j}=ones(size(w,2),1,'like',w)/sqrt(size(w,2));
end
sn=updateSN(p,sn,30);
end

function sn=updateSN(p,sn,iterations)
% 仅奇异向量脱离计算图；sigma=u'*W*v保留对W的梯度。
for j=1:4
    w=extractdata(p.(['W' num2str(j)])); u=sn.u{j};
    for k=1:iterations
        v=w'*u; v=v/max(sqrt(sum(v.^2)),1e-12);
        u=w*v; u=u/max(sqrt(sum(u.^2)),1e-12);
    end
    sn.u{j}=u; sn.v{j}=v;
end
end

function [logit,feature]=discriminator(p,x,c,sn)
x=[x;c];
for j=1:4
    key=num2str(j); w=p.(['W' key]);
    sigma=sn.u{j}'*w*sn.v{j}; % (9)
    w=w./max(abs(sigma),1e-8); % (10)，包括输出层
    x=w*x+p.(['b' key]);
    if j<=3
        x=max(x,0)+0.2*min(x,0);
        if j==3, feature=x; end % (11)-(12) 第三隐藏层
    end
end
logit=x; % sigmoid仅解释为概率，损失直接使用logits避免log(0)
end

function y=softplus(x)
y=max(x,0)+log(1+exp(-abs(x)));
end

function [loss,grad]=discriminatorLoss(g,d,real,c,z,sn,bn)
fake=generator(g,z,c,bn,true);
fake=dlarray(extractdata(fake)); % D更新时切断G梯度
realLogit=discriminator(d,real,c,sn);
fakeLogit=discriminator(d,fake,c,sn);
loss=mean(softplus(-realLogit)+softplus(fakeLogit),'all'); % (5),(13)
grad=dlgradient(loss,d);
end

function [loss,grad,fm,adv,bn]=generatorLoss(g,d,real,c,z,sn,bn,lambda)
[fake,bn]=generator(g,z,c,bn,true);
[logit,ff]=discriminator(d,fake,c,sn);
[~,fr]=discriminator(d,real,c,sn);
fr=dlarray(extractdata(fr));
% 严格按(12)：匹配同一条件下的逐样本特征平方L2，不改为批均值匹配。
fm=mean(sum((ff-fr).^2,1),'all');
adv=mean(softplus(-logit),'all');
loss=adv+lambda*fm; % (14)，lambda=0.1
grad=dlgradient(loss,g);
end

function [score,lgValue,fmValue]=validationScore(g,d,x,c,z,sn,bn,lambda)
fake=generator(g,dlarray(z),dlarray(c),bn,false);
[logit,ff]=discriminator(d,fake,dlarray(c),sn);
[~,fr]=discriminator(d,dlarray(x),dlarray(c),sn);
fm=mean(sum((ff-fr).^2,1),'all');
lgValue=double(gather(extractdata(mean(softplus(-logit),'all')+lambda*fm)));
% 用独立于判别器变化的固定源验证四维误差选轮次；不是额外的G训练损失。
score=double(gather(extractdata(mean((fake-dlarray(x)).^2,'all'))));
fmValue=double(gather(extractdata(fm)));
assert(isfinite(score),'源验证损失非有限值');
end
