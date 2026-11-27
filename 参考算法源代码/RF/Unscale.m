function [unscaledData] = Unscale(lowerScale,upperScale,dataMinimum,dataMaximum,scaledData)

% Function for unscaling/rescaling data back to their original values

% lowerScale is the minimum of the scaled data
% upperScale is the maximum of the scaled data
% dataMinimum is the minimum of the original unscaled data
% dataMaximum is the maximum of the original unscaled data
% scaledData is the data selected for unscaling/rescaling
% unscaledData is the data containing the unscaled/rescaled values

unscaledData = (((dataMaximum - dataMinimum).*(scaledData - lowerScale))./(upperScale - lowerScale)) + dataMinimum;

end