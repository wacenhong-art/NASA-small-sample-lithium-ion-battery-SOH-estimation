function [scaledData] = MinMaxScale(lowerScale,upperScale,dataMinimum,dataMaximum,data)

% Function for scaling data relative to some specified minimum and maximum

% lowerScale is the minimum value the scaledData will have
% upperScale is the maximum value the scaledData will have
% dataMinimum is the minimum of the original unscaled data
% dataMaximum is the maximum of the original unscaled data
% data is the data selected for scaling
% scaledData is the data containing the scaled values

scaledData = (((upperScale - lowerScale).*(data - dataMinimum))./(dataMaximum - dataMinimum)) + lowerScale;

end