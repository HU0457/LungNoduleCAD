% =========================================================================
% verify_metrics.m - MATLAB 独立临床评估指标交叉核验脚本
% 用法：verify_metrics('../outputs/stage2_test_predictions.csv')
% 功能：读取 Python 导出的逐例预测概率，独立计算 ROC-AUC、Brier Score、
%       灵敏度、特异度与临床决策曲线（DCA）净获益，验证算法指标一致性。
% =========================================================================
function results = verify_metrics(csvPath)
    if nargin < 1
        csvPath = '../outputs/stage2_test_predictions.csv';
    end
    T = readtable(csvPath);
    y = double(T.y_true);
    p_raw = double(T.prob_raw);
    p_cal = double(T.prob_calibrated);
    thresh = 0.35;

    % 1. Brier Score
    brier_raw = mean((p_raw - y).^2);
    brier_cal = mean((p_cal - y).^2);

    % 2. 混淆矩阵指标（校准后，阈值 0.35）
    pred = double(p_cal >= thresh);
    TP = sum((y == 1) & (pred == 1));
    TN = sum((y == 0) & (pred == 0));
    FP = sum((y == 0) & (pred == 1));
    FN = sum((y == 1) & (pred == 0));
    sens = TP / max(1, TP + FN);
    spec = TN / max(1, TN + FP);
    acc  = (TP + TN) / numel(y);

    % 3. 梯形积分 ROC-AUC
    [~, idx] = sort(p_cal, 'descend');
    y_sorted = y(idx);
    tpr = [0; cumsum(y_sorted == 1) / max(1, sum(y == 1)); 1];
    fpr = [0; cumsum(y_sorted == 0) / max(1, sum(y == 0)); 1];
    auc = trapz(fpr, tpr);

    % 4. 决策曲线分析（DCA）在阈值 pt = 0.35 处的净获益
    w = thresh / (1 - thresh);
    net_benefit = (TP / numel(y)) - (FP / numel(y)) * w;

    fprintf('=== MATLAB 独立临床指标交叉核验结果 ===\n');
    fprintf('样本量 N         : %d\n', numel(y));
    fprintf('ROC-AUC          : %.4f\n', auc);
    fprintf('Brier (校准前/后): %.4f -> %.4f\n', brier_raw, brier_cal);
    fprintf('灵敏度 (Sens)    : %.4f\n', sens);
    fprintf('特异度 (Spec)    : %.4f\n', spec);
    fprintf('准确率 (Acc)     : %.4f\n', acc);
    fprintf('DCA 净获益(@0.35): %.4f\n', net_benefit);

    results = struct('auc', auc, 'brier_raw', brier_raw, 'brier_cal', brier_cal, ...
                     'sensitivity', sens, 'specificity', spec, 'accuracy', acc, ...
                     'net_benefit', net_benefit);
end
