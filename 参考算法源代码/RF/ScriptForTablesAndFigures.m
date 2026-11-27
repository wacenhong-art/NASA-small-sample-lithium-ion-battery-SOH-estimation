% Script for the tables and figures


%% R2, MSE, and RMSE for Scenario 1

% Make sure to have the Scenario 1 dataset loaded, along with the MLR, RF,
% and NNEs trained from Scenario 1

% R2 values, MSE, and RMSE for MLR, RF, and NNE in Scenario 1; there are
% two separate tables (one for the Training subset and one for the Testing
% subset)

S1Training = table('Size',[3 3],'VariableTypes',{'double','double','double'},'VariableNames',{'R-squared','MSE','RMSE'},'RowNames',{'MLR','RF','NNE'});
S1Testing = table('Size',[3 3],'VariableTypes',{'double','double','double'},'VariableNames',{'R-squared','MSE','RMSE'},'RowNames',{'MLR','RF','NNE'});

% MLR Training subset

tempArray = predict(Mdl_mlr,dataTraining(:,pred));
tempArrayUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),tempArray);
dataTrainingUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),dataTraining(:,resp)); % Unscale function
tempR2 = corrcoef(tempArrayUS,dataTrainingUS);
S1Training{1,1} = tempR2(1,2).^2;
S1Training{1,2} = immse(tempArrayUS,dataTrainingUS);
S1Training{1,3} = sqrt(immse(tempArrayUS,dataTrainingUS));

% RF Training subset

tempArray = predict(Mdl_rf,dataTraining(:,pred));
tempArrayUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),tempArray);
dataTrainingUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),dataTraining(:,resp)); % Unscale function
tempR2 = corrcoef(tempArrayUS,dataTrainingUS);
S1Training{2,1} = tempR2(1,2).^2;
S1Training{2,2} = immse(tempArrayUS,dataTrainingUS);
S1Training{2,3} = sqrt(immse(tempArrayUS,dataTrainingUS));

% NNE Training subset

clear tempArray
for i = 1:size(nne,1)
    tempArray(:,i) = nne{i}(dataTraining(:,pred)');
end
tempArrayUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),tempArray);
dataTrainingUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),dataTraining(:,resp)); % Unscale function
tempR2 = corrcoef(mean(tempArrayUS,2),dataTrainingUS);
S1Training{3,1} = tempR2(1,2).^2;
S1Training{3,2} = immse(mean(tempArrayUS,2),dataTrainingUS);
S1Training{3,3} = sqrt(immse(mean(tempArrayUS,2),dataTrainingUS));

% MLR Testing subset

tempArray = predict(Mdl_mlr,dataTesting(:,pred));
tempArrayUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),tempArray);
dataTestingUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),dataTesting(:,resp)); % Unscale function
tempR2 = corrcoef(tempArrayUS,dataTestingUS);
S1Testing{1,1} = tempR2(1,2).^2;
S1Testing{1,2} = immse(tempArrayUS,dataTestingUS);
S1Testing{1,3} = sqrt(immse(tempArrayUS,dataTestingUS));

% RF Testing subset

tempArray = predict(Mdl_rf,dataTesting(:,pred));
tempArrayUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),tempArray);
dataTestingUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),dataTesting(:,resp)); % Unscale function
tempR2 = corrcoef(tempArrayUS,dataTestingUS);
S1Testing{2,1} = tempR2(1,2).^2;
S1Testing{2,2} = immse(tempArrayUS,dataTestingUS);
S1Testing{2,3} = sqrt(immse(tempArrayUS,dataTestingUS));

% NNE Testing subset

clear tempArray
for i = 1:size(nne,1)
    tempArray(:,i) = nne{i}(dataTesting(:,pred)');
end
tempArrayUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),tempArray);
dataTestingUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),dataTesting(:,resp)); % Unscale function
tempR2 = corrcoef(mean(tempArrayUS,2),dataTestingUS);
S1Testing{3,1} = tempR2(1,2).^2;
S1Testing{3,2} = immse(mean(tempArrayUS,2),dataTestingUS);
S1Testing{3,3} = sqrt(immse(mean(tempArrayUS,2),dataTestingUS));

%% Contour plots for true response and predictions for MLR, RF, and NNE and the error plots

% Make sure to have the Scenario 1 dataset loaded, along with the MLR, RF,
% and NNEs trained from Scenario 1

refIndVector = [1:1:120*80*12];
refIndMatrix = reshape(refIndVector,[120,80,12]);

mlrFinalPred = predict(Mdl_mlr,finalRS(:,pred));
rfFinalPred = predict(Mdl_rf,finalRS(:,pred));
for i = 1:NNEnum
    nneFinalPred(:,i) = nne{i}(finalRS(:,pred)');
end

obsFinalUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),finalRS(:,resp));
mlrFinalPredUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),mlrFinalPred);
rfFinalPredUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),rfFinalPred);
nneFinalPredUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),nneFinalPred);

obsFinalMatrix = NaN(120,80,12);
mlrPredMatrix = NaN(120,80,12);
rfPredMatrix = NaN(120,80,12);
nnePredMatrix = NaN(120,80,12);

for i = 1:size(lat,1)
    for j = 1:size(lat,2)
        for k = 1:size(timeInitial)
            row = find(refIndMatrix(i,j,k) == final(:,1));
            if isempty(row)
                continue
            else
                obsFinalMatrix(i,j,k) = obsFinalUS(row,1);
                mlrPredMatrix(i,j,k) = mlrFinalPredUS(row,1);
                rfPredMatrix(i,j,k) = rfFinalPredUS(row,1);
                nnePredMatrix(i,j,k) = mean(nneFinalPredUS(row,:),2);
            end
        end
    end
end

% Setting the minimum and maximum for the contour plots

tempMin = min([nanmean(obsFinalMatrix,3),nanmean(mlrPredMatrix,3),nanmean(rfPredMatrix,3),nanmean(nnePredMatrix,3)],[],'all');
tempMax = max([nanmean(obsFinalMatrix,3),nanmean(mlrPredMatrix,3),nanmean(rfPredMatrix,3),nanmean(nnePredMatrix,3)],[],'all');
cInterval = tempMin:(tempMax-tempMin)/20:tempMax;

% Contour plot for true response

fig = figure;
contourf(lon(:,1),lat(1,:),nanmean(obsFinalMatrix,3)',cInterval);
colormap(jet)
% colorbar
caxis([tempMin tempMax])
title('True Response')
xlabel('Longitude');
ylabel('Latitude');
set(gca,'FontSize',14)

print(fig,'contourObsS1','-djpeg');
movefile('contourObsS1.jpg','Figures/');

% Contour plot for MLR predictions

fig = figure;
contourf(lon(:,1),lat(1,:),nanmean(mlrPredMatrix,3)',cInterval);
colormap(jet)
% colorbar
caxis([tempMin tempMax])
title('MLR Predictions')
xlabel('Longitude');
ylabel('Latitude');
set(gca,'FontSize',14)

print(fig,'contourMLRS1','-djpeg');
movefile('contourMLRS1.jpg','Figures/');

% Contour plot for RF predictions

fig = figure;
contourf(lon(:,1),lat(1,:),nanmean(rfPredMatrix,3)',cInterval);
colormap(jet)
% colorbar
caxis([tempMin tempMax])
title('RF Predictions')
xlabel('Longitude');
ylabel('Latitude');
set(gca,'FontSize',14)

print(fig,'contourRFS1','-djpeg');
movefile('contourRFS1.jpg','Figures/');

% Contour plot for NNE predictions

fig = figure;
contourf(lon(:,1),lat(1,:),nanmean(nnePredMatrix,3)',cInterval);
colormap(jet)
% colorbar
caxis([tempMin tempMax])
title('NNE Predictions')
xlabel('Longitude');
ylabel('Latitude');
set(gca,'FontSize',14)

print(fig,'contourNNES1','-djpeg');
movefile('contourNNES1.jpg','Figures/');

% Label for the colorbar that is universal to all of the above the previous
% contour plots

fig = figure;
contourf(lon(:,1),lat(1,:),nanmean(bio,3)',cInterval);
colormap(jet)
h = colorbar;
caxis([tempMin tempMax]);
ylabel(h,'Biomass (mol kg^{-1})')
set(gca,'FontSize',14)

print(fig,'contourColorbarS1','-djpeg');
movefile('contourColorbarS1.jpg','Figures/');

tempMin = min([log10(abs(nanmean(obsFinalMatrix,3)-nanmean(mlrPredMatrix,3))),log10(abs(nanmean(obsFinalMatrix,3)-nanmean(rfPredMatrix,3))),log10(abs(nanmean(obsFinalMatrix,3)-nanmean(nnePredMatrix,3)))],[],'all');
tempMax = max([log10(abs(nanmean(obsFinalMatrix,3)-nanmean(mlrPredMatrix,3))),log10(abs(nanmean(obsFinalMatrix,3)-nanmean(rfPredMatrix,3))),log10(abs(nanmean(obsFinalMatrix,3)-nanmean(nnePredMatrix,3)))],[],'all');
cInterval = tempMin:(tempMax-tempMin)/20:tempMax;

% Contour plot for differences between Actual and MLR predictions

fig = figure;
contourf(lon(:,1),lat(1,:),log10(abs(nanmean(obsFinalMatrix,3)-nanmean(mlrPredMatrix,3)))',cInterval);
colormap(hot)
% colorbar
caxis([tempMin tempMax])
title('MLR Log_{10} Absolute Error')
xlabel('Longitude');
ylabel('Latitude');
set(gca,'FontSize',14)

print(fig,'contourDiffMLRS1','-djpeg');
movefile('contourDiffMLRS1.jpg','Figures/');

% Contour plot for differences between Actual and RF predictions

fig = figure;
contourf(lon(:,1),lat(1,:),log10(abs(nanmean(obsFinalMatrix,3)-nanmean(rfPredMatrix,3)))',cInterval);
colormap(hot)
% colorbar
caxis([tempMin tempMax])
title('RF Log_{10} Absolute Error')
xlabel('Longitude');
ylabel('Latitude');
set(gca,'FontSize',14)

print(fig,'contourDiffRFS1','-djpeg');
movefile('contourDiffRFS1.jpg','Figures/');

% Contour plot for differences between Actual and NNE predictions

fig = figure;
contourf(lon(:,1),lat(1,:),log10(abs(nanmean(obsFinalMatrix,3)-nanmean(nnePredMatrix,3)))',cInterval);
colormap(hot)
% colorbar
caxis([tempMin tempMax])
title('NNE Log_{10} Absolute Error')
xlabel('Longitude');
ylabel('Latitude');
set(gca,'FontSize',14)

print(fig,'contourDiffNNES1','-djpeg');
movefile('contourDiffNNES1.jpg','Figures/');

% Label for the colorbar that is universal to all of the above contour
% plots showing the differences between the actual and predicted values for
% each method

fig = figure;
contourf(lon(:,1),lat(1,:),log10(abs(nanmean(obsFinalMatrix,3)-nanmean(nnePredMatrix,3)))',cInterval);
colormap(hot)
h = colorbar;
caxis([tempMin tempMax]);
ylabel(h,'Log_{10} Absolute Error')
set(gca,'FontSize',14)

print(fig,'contourDiffColorbarS1','-djpeg');
movefile('contourDiffColorbarS1.jpg','Figures/');


%% Sensitivity Analysis for Scenario 1

% Make sure to have the Scenario 1 dataset loaded, along with the MLR, RF,
% and NNEs trained from Scenario 1

% The kN values for the NNEs in Scenario 1 are also calculated in this 
% for loop

idx = pred; 
pct = [25,50,75]; % Percentile values at which to set the other variables
subplotIndex = reshape(1:9,3,3).';

clear predictions nneSens nneSensAvg nneSensAvgUS predictionsUS X1 X2 Y1 Y2 rfSens rfSensAvg rfSensAvgUS

fig = figure('visible','on');

for i = [pred]
    for w = 1:size(pct,2)

        predictionsObs(:,i) = linspace(min(final(:,i)),max(final(:,i)),1000); 
        diffObs = setdiff(idx,i);
        avgsObs = prctile(final(:,[diffObs]),pct(1,w),1);
        for j = 1:size(avgsObs,2)
            predictionsObs(:,diffObs(j)) = avgsObs(1,j);
        end

        pstar = 1.9e-6;
        phosObs = predictionsObs(:,5)./(1e-7+predictionsObs(:,5));
        ironObs = predictionsObs(:,6)./(2e-10+predictionsObs(:,6));
        lightObs = 1-exp(-predictionsObs(:,7)./34.3);

        for z = 1:size(predictionsObs,1)
            if phosObs(z,1) < ironObs(z,1)
                predictionsObs(z,resp) = pstar.*phosObs(z,1).*lightObs(z,1);
            else
                predictionsObs(z,resp) = pstar.*ironObs(z,1).*lightObs(z,1);
            end
        end

        predictions(:,i) = linspace(min(finalRS(:,i)),max(finalRS(:,i)),1000); 
        diff = setdiff(idx,i);
        avgs = prctile(finalRS(:,[diff]),pct(1,w),1);
        for j = 1:size(avgs,2)
            predictions(:,diff(j)) = avgs(1,j);
        end

        predmlr(:,1) = predict(Mdl_mlr,predictions(:,pred));
        
        for m = 1:500
            rfSens(:,m) = predict(Mdl_rf.Trees{m},predictions(:,pred));
        end
        
        rfSensAvg = mean(rfSens,2);
        rfSensUpper = mean(rfSens,2) + std(rfSens,0,2);
        rfSensLower = mean(rfSens,2) - std(rfSens,0,2);

        for k = 1:NNEnum
            nneSens(:,k) = nne{k}(predictions(:,pred)'); 
        end

        nneSensAvg = mean(nneSens,2);
        nneSensUpper = mean(nneSens,2) + std(nneSens,0,2);
        nneSensLower = mean(nneSens,2) - std(nneSens,0,2);

        predictionsUS = Unscale(lScale,uScale,colmin(1,i),colmax(1,i),predictions);
        predmlrUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),predmlr);
        rfSensAvgUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),rfSensAvg);
        rfSensUpperUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),rfSensUpper);
        rfSensLowerUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),rfSensLower);
        nneSensAvgUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),nneSensAvg);
        nneSensUpperUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),nneSensUpper);
        nneSensLowerUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),nneSensLower);

        X1 = [predictionsUS(:,i)' flipud(predictionsUS(:,i))'];
        Y1 = [nneSensUpperUS(:,1)' flipud(nneSensLowerUS(:,1))']; 
        X2 = [predictionsUS(:,i)' flipud(predictionsUS(:,i))'];
        Y2 = [rfSensUpperUS(:,1)' flipud(rfSensLowerUS(:,1))']; 

        if i == 5
            subplot(3,3,subplotIndex(w,1))
        elseif i == 6
            subplot(3,3,subplotIndex(w,2))
        elseif i == 7
            subplot(3,3,subplotIndex(w,3))
        end

        hold on
        h1 = fill(X1,Y1,[0 1 0],'LineStyle','none');
        h2 = fill(X2,Y2,[0 0 1],'LineStyle','none');
        set(h1,'facealpha',0.2)
        set(h2,'facealpha',0.2)
        o1 = plot(predictionsObs(:,i),predictionsObs(:,resp),'k','LineWidth',1);
        p1 = plot(predictionsUS(:,i),predmlrUS(:,1),'--r','LineWidth',1);
        p2 = plot(predictionsUS(:,i),rfSensAvgUS(:,1),'--b','LineWidth',1);
        p3 = plot(predictionsUS(:,i),nneSensAvgUS(:,1),'--g','LineWidth',1);
        
        % Add title, axis labels, and legend when needed; 
        % for the manuscript the labels were added
        % manually in another program so the appearance
        % of the figure was more presentable
        
        % Calculation of kN for the NNEs
        
        tbl = table(predictionsUS(:,i),nneSensAvgUS);
        modelfun = @(b,x) b(1).*x(:,1)./(b(2) + x(:,1));
        beta0 = [1e-10 1e-10];
        mdl = fitnlm(tbl,modelfun,beta0);
        knNNE(w,i) = mdl.Coefficients{2,1};
    end
end

print(fig,'SensitivityAnalysisS1','-djpeg');
movefile('SensitivityAnalysisS1.jpg','Figures/');

% Short script for a separate figure to acquire a legend for the above
% sensitivity analysis; add when needed

% fig = figure;
% hold on
% plot(predictionsObs(:,8),predictionsObs(:,resp),'k','LineWidth',2);
% plot(predictionsUS(:,8),predmlrUS(:,1),'--r','LineWidth',2);
% plot(predictionsUS(:,8),rfSensAvgUS(:,1),'--b','LineWidth',2);
% plot(predictionsUS(:,8),nneSensAvgUS(:,1),'--g','LineWidth',2);
% legend('True Response','MLR','RF','NNE','Location','eastoutside','FontSize',14)

%% Two-variable interaction plots and the contour plots for density of observations for Scenario 1

clear varInt temp tempMat predictorVals diff diffPrctile nneSensVec nneSensVecAvg tempUS predictorValsUS nneSensVecAvgUS row nneMatrixUS dets2 histvals2 histx2 histy2

% Two-variable interaction plots

varInt = pred;

for a = 1:size(varInt,2)
    for b = 1:size(varInt,2)
        if a >= b || b <= a
            continue
        else
            temp1 = linspace(min(final(:,varInt(a))),max(final(:,varInt(a))),40)';
            temp2 = linspace(min(final(:,varInt(b))),max(final(:,varInt(b))),35)';
            [tempMat1,tempMat2] = meshgrid(temp1,temp2);
            predictorVals(:,varInt(a)) = reshape(tempMat1,[],1);
            predictorVals(:,varInt(b)) = reshape(tempMat2,[],1);

            diff = setdiff(varInt,[varInt(a) varInt(b)]); 
            diffPrctile = prctile(final(:,[diff]),50,1);
            predictorVals(:,[diff]) = diffPrctile;
            
            pstar = 1.9e-6;
            tPhosLimitation = predictorVals(:,5)./(1e-7+predictorVals(:,5));
            tIronLimitation = predictorVals(:,6)./(2e-10+predictorVals(:,6));
            tLightLimitation = 1-exp(-predictorVals(:,7)./34.3);

            for z = 1:size(predictorVals,1)
                if tPhosLimitation(z,1) < tIronLimitation(z,1)
                    tBiomass(z,1) = pstar.*tPhosLimitation(z,1).*tLightLimitation(z,1);
                else
                    tBiomass(z,1) = pstar.*tIronLimitation(z,1).*tLightLimitation(z,1);
                end
            end
            
            predictorValsRS(:,[varInt]) = MinMaxScale(lScale,uScale,colmin(:,[varInt]),colmax(:,[varInt]),predictorVals(:,[varInt])); % Rescale function
            
            mlrSensVec(:,1) = predict(Mdl_mlr,predictorValsRS(:,varInt));
        
            for m = 1:500
                rfSensVec(:,m) = predict(Mdl_rf.Trees{m},predictorValsRS(:,varInt));
            end

            rfSensVecAvg = mean(rfSensVec,2);

            for c = 1:NNEnum
                nneSensVec(:,c) = nne{c,1}(predictorValsRS(:,varInt)');
            end

            nneSensVecAvg = mean(nneSensVec,2);

            predictorValsUS = Unscale(lScale,uScale,colmin(1,[varInt]),colmax(1,[varInt]),predictorValsRS(:,[varInt]));
            mlrSensVecUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),mlrSensVec);
            rfSensVecAvgUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),rfSensVecAvg);
            nneSensVecAvgUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),nneSensVecAvg);

            for i = 1:size(temp1,1)
                for ii = 1:size(temp2,1)
                    row = find(temp1(i,1) == predictorVals(:,varInt(a)) & temp2(ii,1) == predictorVals(:,varInt(b)));
                    if isempty(row)
                        continue
                    else
                        tBiomassMatrix(i,ii) = tBiomass(row,1);
                        mlrMatrixUS(i,ii) = mlrSensVecUS(row,1);
                        rfMatrixUS(i,ii) = rfSensVecAvgUS(row,1);
                        nneMatrixUS(i,ii) = nneSensVecAvgUS(row,1);
                    end
                end
            end
            
            fig = figure('visible','on');
            surf(temp1,temp2,tBiomassMatrix','FaceAlpha',0,'EdgeColor','flat','LineWidth',2)
            xlabel(sprintf('%s (%s)',variables{varInt(a)},units{varInt(a)}))
            ylabel(sprintf('%s (%s)',variables{varInt(b)},units{varInt(b)}))
            zlabel(sprintf('%s (%s)',variables{resp},units{resp}))
            set(gca,'FontSize',14)
            view(-45,25)
            
            print(fig,sprintf('InteractionAnalysisS1True_%s_%s',variables{varInt(a)},variables{varInt(b)}),'-djpeg');
            movefile(sprintf('InteractionAnalysisS1True_%s_%s.jpg',variables{varInt(a)},variables{varInt(b)}),'Figures/');
            
            fig = figure('visible','on');
            surf(temp1,temp2,mlrMatrixUS','FaceAlpha',0,'EdgeColor','flat','LineWidth',2)
            xlabel(sprintf('%s (%s)',variables{varInt(a)},units{varInt(a)}))
            ylabel(sprintf('%s (%s)',variables{varInt(b)},units{varInt(b)}))
            zlabel(sprintf('%s (%s)',variables{resp},units{resp}))
            set(gca,'FontSize',14)
            if a == 1 && b == 2
                view(-135,25)
            else
                view(-45,25)
            end
            
            print(fig,sprintf('InteractionAnalysisS1MLR_%s_%s',variables{varInt(a)},variables{varInt(b)}),'-djpeg');
            movefile(sprintf('InteractionAnalysisS1MLR_%s_%s.jpg',variables{varInt(a)},variables{varInt(b)}),'Figures/');
            
            fig = figure('visible','on');
            surf(temp1,temp2,rfMatrixUS','FaceAlpha',0,'EdgeColor','flat','LineWidth',2)
            xlabel(sprintf('%s (%s)',variables{varInt(a)},units{varInt(a)}))
            ylabel(sprintf('%s (%s)',variables{varInt(b)},units{varInt(b)}))
            zlabel(sprintf('%s (%s)',variables{resp},units{resp}))
            set(gca,'FontSize',14)
            view(-45,25)
            
            print(fig,sprintf('InteractionAnalysisS1RF_%s_%s',variables{varInt(a)},variables{varInt(b)}),'-djpeg');
            movefile(sprintf('InteractionAnalysisS1RF_%s_%s.jpg',variables{varInt(a)},variables{varInt(b)}),'Figures/');
            
            fig = figure('visible','on');
            surf(temp1,temp2,nneMatrixUS','FaceAlpha',0,'EdgeColor','flat','LineWidth',2)
            xlabel(sprintf('%s (%s)',variables{varInt(a)},units{varInt(a)}))
            ylabel(sprintf('%s (%s)',variables{varInt(b)},units{varInt(b)}))
            zlabel(sprintf('%s (%s)',variables{resp},units{resp}))
            set(gca,'FontSize',14)
            view(-45,25)
            
            print(fig,sprintf('InteractionAnalysisS1NNE_%s_%s',variables{varInt(a)},variables{varInt(b)}),'-djpeg');
            movefile(sprintf('InteractionAnalysisS1NNE_%s_%s.jpg',variables{varInt(a)},variables{varInt(b)}),'Figures/');

            fig = figure('visible','on');
            dets2 = histogram2(final(:,varInt(a)),final(:,varInt(b)),35,'Normalization','pdf');
            histvals2 = dets2.Values;
            histvals2(histvals2 == 0) = NaN;
            histx2 = dets2.XBinEdges;
            histy2 = dets2.YBinEdges;
            contourf(linspace(min(histx2),max(histx2),35),linspace(min(histy2),max(histy2),35),histvals2','LineStyle','none')
            colormap(jet)
            colorbar
            xlabel(sprintf('%s (%s)',variables{varInt(a)},units{varInt(a)}))
            ylabel(sprintf('%s (%s)',variables{varInt(b)},units{varInt(b)}))
            set(gca,'FontSize',14)
            
            print(fig,sprintf('2DHistogramS1_%s_%s',variables{varInt(a)},variables{varInt(b)}),'-djpeg');
            movefile(sprintf('2DHistogramS1_%s_%s.jpg',variables{varInt(a)},variables{varInt(b)}),'Figures/');
        end
    end
end


%% R2, MSE, and RMSE for Scenario 2

% Make sure to have the Scenario 2 dataset loaded, along with the MLR, RF,
% and NNEs trained from Scenario 2

% R2 values, MSE, and RMSE for MLR, RF, and NNE in Scenario 2; there are
% two separate tables (one for the Training subset and one for the Testing
% subset); each row is labelled with the method (MLR, RF, NNE) used and
% time-averaging used (daily, weekly, monthly)

S2Training = table('Size',[9 3],'VariableTypes',{'double','double','double'},'VariableNames',{'R-squared','MSE','RMSE'},'RowNames',{'MLR - Daily','RF - Daily','NNE - Daily','MLR - Weely','RF - Weely','NNE - Weekly','MLR - Monthly','RF - Monthly','NNE - Monthly'});
S2Testing = table('Size',[9 3],'VariableTypes',{'double','double','double'},'VariableNames',{'R-squared','MSE','RMSE'},'RowNames',{'MLR - Daily','RF - Daily','NNE - Daily','MLR - Weely','RF - Weely','NNE - Weekly','MLR - Monthly','RF - Monthly','NNE - Monthly'});

% MLR Training subset

for i = 1:3
    clear tempArray tempArrayUS
    tempArray = predict(Mdl_mlr{i},dataTraining{i}(:,pred));
    tempArrayUS = Unscale(lScale,uScale,min(final{i}(:,resp)),max(final{i}(:,resp)),tempArray);
    dataTrainingUS{i} = Unscale(lScale,uScale,min(final{i}(:,resp)),max(final{i}(:,resp)),dataTraining{i}(:,resp)); % Unscale function
    tempR2 = corrcoef(tempArrayUS,dataTrainingUS{i});
    S2Training{i*3-2,1} = tempR2(1,2).^2;
    S2Training{i*3-2,2} = immse(tempArrayUS,dataTrainingUS{i});
    S2Training{i*3-2,3} = sqrt(immse(tempArrayUS,dataTrainingUS{i}));
end
    
% RF Training subset

for i = 1:3
    clear tempArray tempArrayUS
    tempArray = predict(Mdl_rf{i},dataTraining{i}(:,pred));
    tempArrayUS = Unscale(lScale,uScale,min(final{i}(:,resp)),max(final{i}(:,resp)),tempArray);
    dataTrainingUS{i} = Unscale(lScale,uScale,min(final{i}(:,resp)),max(final{i}(:,resp)),dataTraining{i}(:,resp)); % Unscale function
    tempR2 = corrcoef(tempArrayUS,dataTrainingUS{i});
    S2Training{i*3-1,1} = tempR2(1,2).^2;
    S2Training{i*3-1,2} = immse(tempArrayUS,dataTrainingUS{i});
    S2Training{i*3-1,3} = sqrt(immse(tempArrayUS,dataTrainingUS{i}));
end

% NNE Training subset

for j = 1:3
    clear tempArray tempArrayUS
    for i = 1:size(nne,1)
        tempArray(:,i) = nne{i,j}(dataTraining{j}(:,pred)');
    end
    tempArrayUS = Unscale(lScale,uScale,min(final{j}(:,resp)),max(final{j}(:,resp)),mean(tempArray,2));
    dataTrainingUS{j} = Unscale(lScale,uScale,min(final{j}(:,resp)),max(final{j}(:,resp)),dataTraining{j}(:,resp)); % Unscale function
    tempR2 = corrcoef(tempArrayUS,dataTrainingUS{j});
    S2Training{j*3,1} = tempR2(1,2).^2;
    S2Training{j*3,2} = immse(mean(tempArrayUS,2),dataTrainingUS{j});
    S2Training{j*3,3} = sqrt(immse(mean(tempArrayUS,2),dataTrainingUS{j}));
end

% MLR Testing subset

for i = 1:3
    clear tempArray tempArrayUS
    tempArray = predict(Mdl_mlr{i},dataTesting{i}(:,pred));
    tempArrayUS = Unscale(lScale,uScale,min(final{i}(:,resp)),max(final{i}(:,resp)),tempArray);
    dataTestingUS{i} = Unscale(lScale,uScale,min(final{i}(:,resp)),max(final{i}(:,resp)),dataTesting{i}(:,resp)); % Unscale function
    tempR2 = corrcoef(tempArrayUS,dataTestingUS{i});
    S2Testing{i*3-2,1} = tempR2(1,2).^2;
    S2Testing{i*3-2,2} = immse(tempArrayUS,dataTestingUS{i});
    S2Testing{i*3-2,3} = sqrt(immse(tempArrayUS,dataTestingUS{i}));
end
    
% RF Testing subset

for i = 1:3
    clear tempArray tempArrayUS
    tempArray = predict(Mdl_rf{i},dataTesting{i}(:,pred));
    tempArrayUS = Unscale(lScale,uScale,min(final{i}(:,resp)),max(final{i}(:,resp)),tempArray);
    dataTestingUS{i} = Unscale(lScale,uScale,min(final{i}(:,resp)),max(final{i}(:,resp)),dataTesting{i}(:,resp)); % Unscale function
    tempR2 = corrcoef(tempArrayUS,dataTestingUS{i});
    S2Testing{i*3-1,1} = tempR2(1,2).^2;
    S2Testing{i*3-1,2} = immse(tempArrayUS,dataTestingUS{i});
    S2Testing{i*3-1,3} = sqrt(immse(tempArrayUS,dataTestingUS{i}));
end

% NNE Testing subset

for j = 1:3
    clear tempArray tempArrayUS
    for i = 1:size(nne,1)
        tempArray(:,i) = nne{i,j}(dataTesting{j}(:,pred)');
    end
    tempArrayUS = Unscale(lScale,uScale,min(final{j}(:,resp)),max(final{j}(:,resp)),mean(tempArray,2));
    dataTestingUS{j} = Unscale(lScale,uScale,min(final{j}(:,resp)),max(final{j}(:,resp)),dataTesting{j}(:,resp)); % Unscale function
    tempR2 = corrcoef(tempArrayUS,dataTestingUS{j});
    S2Testing{j*3,1} = tempR2(1,2).^2;
    S2Testing{j*3,2} = immse(mean(tempArrayUS,2),dataTestingUS{j});
    S2Testing{j*3,3} = sqrt(immse(mean(tempArrayUS,2),dataTestingUS{j}));
end

%% Sensitivity Analysis for Scenario 2

% Make sure to have the Scenario 2 dataset loaded, along with the MLR, RF,
% and NNEs trained from Scenario 2

idx = pred;
pct = [25,50,75]; % Percentile values
testIndex = reshape(1:9,3,3).';

clear predictions nneSens nneSensAvg nneSensAvgUS predictionsUS X1 X2 X3 Y1 h1 rfSens rfSensAvg rfSensAvgUS

fig = figure('visible','on');

for i = [pred]
    for w = 1:size(pct,2)
        predictionsObs(:,i) = linspace(min(final{3}(:,i)),max(final{3}(:,i)),1000); 
        diffObs = setdiff(idx,i);
        avgsObs = prctile(final{3}(:,[diffObs]),pct(1,w),1);
        for k = 1:size(avgsObs,2)
            predictionsObs(:,diffObs(k)) = avgsObs(1,k);
        end

        pstar = 1.9e-6;
        phosObs = predictionsObs(:,5)./(1e-7+predictionsObs(:,5));
        ironObs = predictionsObs(:,6)./(2e-10+predictionsObs(:,6));
        lightObs = 1-exp(-predictionsObs(:,7)./34.3);

        for z = 1:size(predictionsObs,1)
            if phosObs(z,1) < ironObs(z,1)
                predictionsLimObs(z,resp) = pstar.*phosObs(z,1).*lightObs(z,1);
            else
                predictionsLimObs(z,resp) = pstar.*ironObs(z,1).*lightObs(z,1);
            end
        end

        for j = 3
            predictions{j}(:,i) = linspace(min(finalRS{3}(:,i)),max(finalRS{3}(:,i)),1000);
            diff{j} = setdiff(idx,i);
            avgs{j} = prctile(finalRS{3}(:,[diff{j}]),pct(1,w),1);
            for k = 1:size(avgs{j},2)
                predictions{j}(:,diff{j}(k)) = avgs{j}(1,k);
            end
            
            mlrSens{j} = predict(Mdl_mlr{j},predictions{j}(:,pred));
            
            for m = 1:500
                rfSens{j}(:,m) = predict(Mdl_rf{j}.Trees{m},predictions{j}(:,pred));
            end

            for k = 1:NNEnum
                nneSens{j}(:,k) = nne{k,j}(predictions{j}(:,pred)'); 
            end
            
            rfSensAvg{j} = mean(rfSens{j},2);
            rfSensUpper{j} = mean(rfSens{j},2) + std(rfSens{j},0,2);
            rfSensLower{j} = mean(rfSens{j},2) - std(rfSens{j},0,2);

            nneSensAvg{j} = mean(nneSens{j},2);
            nneSensUpper{j} = mean(nneSens{j},2) + std(nneSens{j},0,2);
            nneSensLower{j} = mean(nneSens{j},2) - std(nneSens{j},0,2);
            
            predictionsUS{j} = Unscale(lScale,uScale,min(final{3}(:,i)),max(final{3}(:,i)),predictions{3});
            mlrSensUS{j} = Unscale(lScale,uScale,min(final{j}(:,resp)),max(final{j}(:,resp)),mlrSens{j});
            rfSensAvgUS{j} = Unscale(lScale,uScale,min(final{j}(:,resp)),max(final{j}(:,resp)),rfSensAvg{j});
            rfSensUpperUS{j} = Unscale(lScale,uScale,min(final{j}(:,resp)),max(final{j}(:,resp)),rfSensUpper{j});
            rfSensLowerUS{j} = Unscale(lScale,uScale,min(final{j}(:,resp)),max(final{j}(:,resp)),rfSensLower{j});
            nneSensAvgUS{j} = Unscale(lScale,uScale,min(final{j}(:,resp)),max(final{j}(:,resp)),nneSensAvg{j});
            nneSensUpperUS{j} = Unscale(lScale,uScale,min(final{j}(:,resp)),max(final{j}(:,resp)),nneSensUpper{j});
            nneSensLowerUS{j} = Unscale(lScale,uScale,min(final{j}(:,resp)),max(final{j}(:,resp)),nneSensLower{j});

            X1{j} = [predictionsUS{j}(:,i)' flipud(predictionsUS{j}(:,i))'];
            rfRange{j} = [rfSensUpperUS{j}(:,1)' flipud(rfSensLowerUS{j}(:,1))']; 
            nneRange{j} = [nneSensUpperUS{j}(:,1)' flipud(nneSensLowerUS{j}(:,1))']; 
        end

        if i == 5
            subplot(3,3,testIndex(w,1))
        elseif i == 6
            subplot(3,3,testIndex(w,2))
        elseif i == 7
            subplot(3,3,testIndex(w,3))
        end

        hold on
        h1{1} = fill(X1{3},rfRange{3},[0 0 1],'LineStyle','none');
        set(h1{1},'facealpha',0.2)
        h1{2} = fill(X1{3},nneRange{3},[0 1 0],'LineStyle','none');
        set(h1{2},'facealpha',0.2)
        o1 = plot(predictionsObs(:,i),predictionsLimObs(:,resp),'k','LineWidth',1);
        p1{1} = plot(predictionsUS{j}(:,i),mlrSensUS{j}(:,1),'--r','LineWidth',1);
        p1{2} = plot(predictionsUS{j}(:,i),rfSensAvgUS{j}(:,1),'--b','LineWidth',1);
        p1{3} = plot(predictionsUS{j}(:,i),nneSensAvgUS{j}(:,1),'--g','LineWidth',1);

        % Add title, axis labels, and legend when needed; 
        % for the manuscript the labels were added
        % manually in another program so the appearance
        % of the figure was more presentable
    end
end

print(fig,'SensitivityAnalysisS2AllMLMethods','-djpeg');
movefile('SensitivityAnalysisS2AllMLMethods.jpg','Figures/');

% Short script for a separate figure to acquire a legend for the above
% sensitivity analysis; add when needed

% fig = figure;
% hold on
% o1 = plot(predictionsObs(:,7),predictionsLimObs(:,resp),'k','LineWidth',2);
% p1{1} = plot(predictionsUS{3}(:,7),mlrSensUS{3}(:,1),'--r','LineWidth',2);
% p1{2} = plot(predictionsUS{3}(:,7),rfSensAvgUS{3}(:,1),'--b','LineWidth',2);
% p1{3} = plot(predictionsUS{3}(:,7),nneSensAvgUS{3}(:,1),'--g','LineWidth',2);
% legend([o1 p1{1} p1{2} p1{3}],'True Response','MLR','RF','NNE','Location','eastoutside','FontSize',14)

%% Sensitivity Analysis for Scenario 2 comparing the different timescales for NNEs

% Make sure to have the Scenario 2 dataset loaded, along with the MLR, RF,
% and NNEs trained from Scenario 2

% The kN values for the NNEs in Scenario 2 are also calculated in this 
% for loop and can be found in Table 4

idx = pred;
pct = [25,50,75];
testIndex = reshape(1:9,3,3).';

clear predictions nneSens nneSensAvg nneSensAvgUS predictionsUS X1 X2 X3 Y1 h1 rfSens rfSensAvg rfSensAvgUS

fig = figure('visible','on');

for i = [pred]
    for w = 1:size(pct,2)
        predictionsObs(:,i) = linspace(min(final{3}(:,i)),max(final{3}(:,i)),1000); 
        diffObs = setdiff(idx,i);
        avgsObs = prctile(final{3}(:,[diffObs]),pct(1,w),1);
        for k = 1:size(avgsObs,2)
            predictionsObs(:,diffObs(k)) = avgsObs(1,k);
        end

        pstar = 1.9e-6;
        phosObs = predictionsObs(:,5)./(1e-7+predictionsObs(:,5));
        ironObs = predictionsObs(:,6)./(2e-10+predictionsObs(:,6));
        lightObs = 1-exp(-predictionsObs(:,7)./34.3);

        for z = 1:size(predictionsObs,1)
            if phosObs(z,1) < ironObs(z,1)
                predictionsLimObs(z,resp) = pstar.*phosObs(z,1).*lightObs(z,1);
            else
                predictionsLimObs(z,resp) = pstar.*ironObs(z,1).*lightObs(z,1);
            end
        end

        for j = 1:3
            predictions{j}(:,i) = linspace(min(final{3}(:,i)),max(final{3}(:,i)),1000); % Each timescale has to be given the same predictor conditions and then have those conditions scaled down relative to their own scalings
            diff{j} = setdiff(idx,i);
            avgs{j} = prctile(final{3}(:,[diff{j}]),pct(1,w),1);
            for k = 1:size(avgs{j},2)
                predictions{j}(:,diff{j}(k)) = avgs{j}(1,k);
            end
            
            for ii = 1:size(predictions{j},2)
                predictionsRS{j}(:,ii) = MinMaxScale(lScale,uScale,min(final{j}(:,ii)),max(final{j}(:,ii)),predictions{j}(:,ii)); % Rescale function
            end

            for kk = 1:NNEnum
                nneSens{j}(:,kk) = nne{kk,j}(predictionsRS{j}(:,pred)'); 
            end

            nneSensAvg{j} = mean(nneSens{j},2);
            nneSensUpper{j} = mean(nneSens{j},2) + std(nneSens{j},0,2);
            nneSensLower{j} = mean(nneSens{j},2) - std(nneSens{j},0,2);
            
            predictionsUS{j}(:,i) = Unscale(lScale,uScale,min(final{j}(:,i)),max(final{j}(:,i)),predictionsRS{j}(:,i));
            nneSensAvgUS{j} = Unscale(lScale,uScale,min(final{j}(:,resp)),max(final{j}(:,resp)),nneSensAvg{j});
            nneSensUpperUS{j} = Unscale(lScale,uScale,min(final{j}(:,resp)),max(final{j}(:,resp)),nneSensUpper{j});
            nneSensLowerUS{j} = Unscale(lScale,uScale,min(final{j}(:,resp)),max(final{j}(:,resp)),nneSensLower{j});

            X1{j} = [predictionsUS{j}(:,i)' flipud(predictionsUS{j}(:,i))'];
            nneRange{j} = [nneSensUpperUS{j}(:,1)' flipud(nneSensLowerUS{j}(:,1))']; 
            
            % Calculation of kN for the NNEs
            
            tbl = table(predictionsUS{j}(:,i),nneSensAvgUS{j});
            modelfun = @(b,x) b(1).*x(:,1)./(b(2) + x(:,1));
            beta0 = [1e-10 1e-10];
            mdl = fitnlm(tbl,modelfun,beta0);
            knNNE{j}(w,i) = mdl.Coefficients{2,1};
        end

        if i == 5
            subplot(3,3,testIndex(w,1))
        elseif i == 6
            subplot(3,3,testIndex(w,2))
        elseif i == 7
            subplot(3,3,testIndex(w,3))
        end

        hold on
        h1{1} = fill(X1{1},nneRange{1},[1 0 0],'LineStyle','none');
        set(h1{1},'facealpha',0.2)
        h1{2} = fill(X1{2},nneRange{2},[0 0 1],'LineStyle','none');
        set(h1{2},'facealpha',0.2)
        h1{3} = fill(X1{3},nneRange{3},[0 1 0],'LineStyle','none');
        set(h1{3},'facealpha',0.2)
        o1 = plot(predictionsObs(:,i),predictionsLimObs(:,resp),'k','LineWidth',1);
        p1{1} = plot(predictionsUS{1}(:,i),nneSensAvgUS{1}(:,1),'--r','LineWidth',1);
        p1{2} = plot(predictionsUS{2}(:,i),nneSensAvgUS{2}(:,1),'--b','LineWidth',1);
        p1{3} = plot(predictionsUS{3}(:,i),nneSensAvgUS{3}(:,1),'--g','LineWidth',1);
        
        % Add title, axis labels, and legend when needed; 
        % for the manuscript the labels were added
        % manually in another program so the appearance
        % of the figure was more presentable
    end
end

print(fig,'SensitivityAnalysisS2OnlyNNEs','-djpeg');
movefile('SensitivityAnalysisS2OnlyNNEs.jpg','Figures/');

% Short script for a separate figure to acquire a legend for the above
% sensitivity analysis; add when needed

% fig = figure;
% hold on
% o1 = plot(predictionsObs(:,7),predictionsLimObs(:,resp),'k','LineWidth',2);
% p1{1} = plot(predictionsUS{1}(:,7),nneSensAvgUS{1}(:,1),'--r','LineWidth',2);
% p1{2} = plot(predictionsUS{2}(:,7),nneSensAvgUS{2}(:,1),'--b','LineWidth',2);
% p1{3} = plot(predictionsUS{3}(:,7),nneSensAvgUS{3}(:,1),'--g','LineWidth',2);
% legend([o1 p1{1} p1{2} p1{3}],'True Response','Daily','Weekly','Monthly','Location','eastoutside','FontSize',14)

%% Two-variable interaction plots and the contour plots for density of observations for Scenario 2 (NNEs over daily, weekly, monthly)

clear varInt temp tempMat predictorVals predictorValsRS diff diffPrctile nneSensVec nneSensVecAvg tempUS predictorValsUS nneSensVecAvgUS row nneMatrixUS dets2 histvals2 histx2 histy2

% Two-variable interaction plots

varInt = pred;

for aa = 1:size(final,1)
    for a = 1:size(varInt,2)
        for b = 1:size(varInt,2)
            if a >= b || b <= a
                continue
            else
                temp1 = linspace(min(final{3}(:,varInt(a))),max(final{3}(:,varInt(a))),40)';
                temp2 = linspace(min(final{3}(:,varInt(b))),max(final{3}(:,varInt(b))),35)';
                [tempMat1,tempMat2] = meshgrid(temp1,temp2);
                predictorVals(:,varInt(a)) = reshape(tempMat1,[],1);
                predictorVals(:,varInt(b)) = reshape(tempMat2,[],1);

                diff = setdiff(varInt,[varInt(a) varInt(b)]); 
                diffPrctile = prctile(final{3}(:,[diff]),50,1);
                predictorVals(:,[diff]) = diffPrctile;
                
                pstar = 1.9e-6;
                tPhosLimitation = predictorVals(:,5)./(1e-7+predictorVals(:,5));
                tIronLimitation = predictorVals(:,6)./(2e-10+predictorVals(:,6));
                tLightLimitation = 1-exp(-predictorVals(:,7)./34.3);

                for z = 1:size(predictorVals,1)
                    if tPhosLimitation(z,1) < tIronLimitation(z,1)
                        tBiomass(z,1) = pstar.*tPhosLimitation(z,1).*tLightLimitation(z,1);
                    else
                        tBiomass(z,1) = pstar.*tIronLimitation(z,1).*tLightLimitation(z,1);
                    end
                end
                
                predictorValsRS(:,[varInt]) = MinMaxScale(lScale,uScale,colmin{aa}(:,[varInt]),colmax{aa}(:,[varInt]),predictorVals(:,[varInt])); % Rescale function

                for i = 1:NNEnum
                    nneSensVec(:,i) = nne{i,aa}(predictorValsRS(:,varInt)');
                end

                nneSensVecAvg = mean(nneSensVec,2);

                predictorValsUS = Unscale(lScale,uScale,colmin{aa}(1,[varInt]),colmax{aa}(1,[varInt]),predictorValsRS(:,[varInt]));
                nneSensVecAvgUS = Unscale(lScale,uScale,colmin{aa}(1,resp),colmax{aa}(1,resp),nneSensVecAvg);

                for i = 1:size(temp1,1)
                    for ii = 1:size(temp2,1)
                        row = find(temp1(i,1) == predictorVals(:,varInt(a)) & temp2(ii,1) == predictorVals(:,varInt(b)));
                        if isempty(row)
                            continue
                        else
                            tBiomassMatrix(i,ii) = tBiomass(row,1);
                            nneMatrixUS(i,ii) = nneSensVecAvgUS(row,1);
                        end
                    end
                    i
                end
                
                fig = figure('visible','on');
                surf(temp1,temp2,tBiomassMatrix','FaceAlpha',0,'EdgeColor','flat','LineWidth',2)
                xlabel(sprintf('%s (%s)',variables{varInt(a)},units{varInt(a)}))
                ylabel(sprintf('%s (%s)',variables{varInt(b)},units{varInt(b)}))
                zlabel(sprintf('%s (%s)',variables{resp},units{resp}))
                set(gca,'FontSize',14)
                view(-45,25)
                
                print(fig,sprintf('InteractionAnalysisS2True_%s_%s',variables{varInt(a)},variables{varInt(b)}),'-djpeg');
                movefile(sprintf('InteractionAnalysisS2True_%s_%s.jpg',variables{varInt(a)},variables{varInt(b)}),'Figures/');

                fig = figure('visible','on');
                surf(temp1,temp2,nneMatrixUS','FaceAlpha',0,'EdgeColor','flat','LineWidth',2)
                xlabel(sprintf('%s (%s)',variables{varInt(a)},units{varInt(a)}))
                ylabel(sprintf('%s (%s)',variables{varInt(b)},units{varInt(b)}))
                zlabel(sprintf('%s (%s)',variables{resp},units{resp}))
                set(gca,'FontSize',14)
                view(-45,25)
                
                print(fig,sprintf('InteractionAnalysisS2NNE_%s_%s_%s',timeUnits{aa},variables{varInt(a)},variables{varInt(b)}),'-djpeg');
                movefile(sprintf('InteractionAnalysisS2NNE_%s_%s_%s.jpg',timeUnits{aa},variables{varInt(a)},variables{varInt(b)}),'Figures/');

                fig = figure('visible','on');
                dets2 = histogram2(final{aa}(:,varInt(a)),final{aa}(:,varInt(b)),35,'Normalization','pdf');
                histvals2 = dets2.Values;
                histvals2(histvals2 == 0) = NaN;
                histx2 = dets2.XBinEdges;
                histy2 = dets2.YBinEdges;
                contourf(linspace(min(histx2),max(histx2),35),linspace(min(histy2),max(histy2),35),histvals2','LineStyle','none')
                colormap(jet)
                xlabel(sprintf('%s (%s)',variables{varInt(a)},units{varInt(a)}))
                ylabel(sprintf('%s (%s)',variables{varInt(b)},units{varInt(b)}))
                set(gca,'FontSize',14)

                print(fig,sprintf('2DHistogramS2_%s_%s_%s',timeUnits{aa},variables{varInt(a)},variables{varInt(b)}),'-djpeg');
                movefile(sprintf('2DHistogramS2_%s_%s_%s.jpg',timeUnits{aa},variables{varInt(a)},variables{varInt(b)}),'Figures/');
            end
        end
    end
end

%% R2, MSE, and RMSE for Scenario 3

% Make sure to have the Scenario 3 dataset loaded, along with the MLR, RF,
% and NNEs trained from Scenario 3

% R2 values, MSE, and RMSE for MLR, RF, and NNE in Scenario 3; there are
% two separate tables (one for the Training subset and one for the Testing
% subset)

S3Training = table('Size',[3 3],'VariableTypes',{'double','double','double'},'VariableNames',{'R-squared','MSE','RMSE'},'RowNames',{'MLR','RF','NNE'});
S3Testing = table('Size',[3 3],'VariableTypes',{'double','double','double'},'VariableNames',{'R-squared','MSE','RMSE'},'RowNames',{'MLR','RF','NNE'});

% MLR Training subset

tempArray = predict(Mdl_mlr,dataTraining(:,pred));
tempArrayUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),tempArray);
dataTrainingUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),dataTraining(:,resp)); % Unscale function
tempR2 = corrcoef(tempArrayUS,dataTrainingUS);
S3Training{1,1} = tempR2(1,2).^2;
S3Training{1,2} = immse(tempArrayUS,dataTrainingUS);
S3Training{1,3} = sqrt(immse(tempArrayUS,dataTrainingUS));

% RF Training subset

tempArray = predict(Mdl_rf,dataTraining(:,pred));
tempArrayUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),tempArray);
dataTrainingUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),dataTraining(:,resp)); % Unscale function
tempR2 = corrcoef(tempArrayUS,dataTrainingUS);
S3Training{2,1} = tempR2(1,2).^2;
S3Training{2,2} = immse(tempArrayUS,dataTrainingUS);
S3Training{2,3} = sqrt(immse(tempArrayUS,dataTrainingUS));

% NNE Training subset

clear tempArray
for i = 1:size(nne,1)
    tempArray(:,i) = nne{i}(dataTraining(:,pred)');
end
tempArrayUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),tempArray);
dataTrainingUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),dataTraining(:,resp)); % Unscale function
tempR2 = corrcoef(mean(tempArrayUS,2),dataTrainingUS);
S3Training{3,1} = tempR2(1,2).^2;
S3Training{3,2} = immse(mean(tempArrayUS,2),dataTrainingUS);
S3Training{3,3} = sqrt(immse(mean(tempArrayUS,2),dataTrainingUS));

% MLR Testing subset

tempArray = predict(Mdl_mlr,dataTesting(:,pred));
tempArrayUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),tempArray);
dataTestingUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),dataTesting(:,resp)); % Unscale function
tempR2 = corrcoef(tempArrayUS,dataTestingUS);
S3Testing{1,1} = tempR2(1,2).^2;
S3Testing{1,2} = immse(tempArrayUS,dataTestingUS);
S3Testing{1,3} = sqrt(immse(tempArrayUS,dataTestingUS));

% RF Testing subset

tempArray = predict(Mdl_rf,dataTesting(:,pred));
tempArrayUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),tempArray);
dataTestingUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),dataTesting(:,resp)); % Unscale function
tempR2 = corrcoef(tempArrayUS,dataTestingUS);
S3Testing{2,1} = tempR2(1,2).^2;
S3Testing{2,2} = immse(tempArrayUS,dataTestingUS);
S3Testing{2,3} = sqrt(immse(tempArrayUS,dataTestingUS));

% NNE Testing subset

clear tempArray
for i = 1:size(nne,1)
    tempArray(:,i) = nne{i}(dataTesting(:,pred)');
end
tempArrayUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),tempArray);
dataTestingUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),dataTesting(:,resp)); % Unscale function
tempR2 = corrcoef(mean(tempArrayUS,2),dataTestingUS);
S3Testing{3,1} = tempR2(1,2).^2;
S3Testing{3,2} = immse(mean(tempArrayUS,2),dataTestingUS);
S3Testing{3,3} = sqrt(immse(mean(tempArrayUS,2),dataTestingUS));

%% Sensitivity Analysis for Scenario 3

% Make sure to have the Scenario 3 dataset loaded, along with the MLR, RF,
% and NNEs trained from Scenario 3 

% The kN values for the NNEs in Scenario 3 are also calculated in this 
% for loop 

idx = pred; 
pct = [25,50,75];
subplotIndex = reshape(1:9,3,3).';

clear predictions nneSens nneSensAvg nneSensAvgUS predictionsUS X1 X2 Y1 Y2 rfSens rfSensAvg rfSensAvgUS

fig = figure('visible','on');

for i = [pred]
    for w = 1:size(pct,2)

        predictions(:,i) = linspace(min(finalRS(:,i)),max(finalRS(:,i)),1000); 
        diff = setdiff(idx,i);
        avgs = prctile(finalRS(:,[diff]),pct(1,w),1);
        for j = 1:size(avgs,2)
            predictions(:,diff(j)) = avgs(1,j);
        end

        predmlr(:,1) = predict(Mdl_mlr,predictions(:,pred));
        
        for m = 1:500
            rfSens(:,m) = predict(Mdl_rf.Trees{m},predictions(:,pred));
        end
        
        rfSensAvg = mean(rfSens,2);
        rfSensUpper = mean(rfSens,2) + std(rfSens,0,2);
        rfSensLower = mean(rfSens,2) - std(rfSens,0,2);

        for k = 1:NNEnum
            nneSens(:,k) = nne{k}(predictions(:,pred)'); 
        end

        nneSensAvg = mean(nneSens,2);
        nneSensUpper = mean(nneSens,2) + std(nneSens,0,2);
        nneSensLower = mean(nneSens,2) - std(nneSens,0,2);

        predictionsUS = Unscale(lScale,uScale,colmin(1,i),colmax(1,i),predictions);
        predmlrUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),predmlr);
        rfSensAvgUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),rfSensAvg);
        rfSensUpperUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),rfSensUpper);
        rfSensLowerUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),rfSensLower);
        nneSensAvgUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),nneSensAvg);
        nneSensUpperUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),nneSensUpper);
        nneSensLowerUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),nneSensLower);

        X1 = [predictionsUS(:,i)' flipud(predictionsUS(:,i))'];
        Y1 = [nneSensUpperUS(:,1)' flipud(nneSensLowerUS(:,1))']; 
        X2 = [predictionsUS(:,i)' flipud(predictionsUS(:,i))'];
        Y2 = [rfSensUpperUS(:,1)' flipud(rfSensLowerUS(:,1))']; 

        if i == 5
            subplot(3,3,subplotIndex(w,1))
        elseif i == 6
            subplot(3,3,subplotIndex(w,2))
        elseif i == 7
            subplot(3,3,subplotIndex(w,3))
        end

        dets2 = histogram2(final(:,i),final(:,resp),50,'Normalization','pdf');
        histvals2 = dets2.Values;
        histvals2(histvals2 == 0) = NaN;
        histx2 = dets2.XBinEdges;
        histy2 = dets2.YBinEdges;
        contourf(linspace(min(histx2),max(histx2),50),linspace(min(histy2),max(histy2),50),log10(histvals2'),'LineStyle','none')
        colormap(gray)
        
        hold on
        h1 = fill(X1,Y1,[0 1 0],'LineStyle','none');
        set(h1,'facealpha',0.2)
        p3 = plot(predictionsUS(:,i),nneSensAvgUS(:,1),'--g','LineWidth',1);
        
        % Add title, axis labels, and legend when needed; 
        % for the manuscript the labels were added
        % manually in another program so the appearance
        % of the figure was more presentable
        
        % Calculation of kN for the NNEs
        
        tbl = table(predictionsUS(:,i),nneSensAvgUS);
        modelfun = @(b,x) b(1).*x(:,1)./(b(2) + x(:,1));
        beta0 = [1e-10 1e-10];
        mdl = fitnlm(tbl,modelfun,beta0);
        knNNE(w,i) = mdl.Coefficients{2,1};
    end
end

print(fig,'SensitivityAnalysisS3','-djpeg');
movefile('SensitivityAnalysisS3.jpg','Figures/');

%%

% Short script for a separate figure to acquire a legend for the above
% sensitivity analysis; add when needed

fig = figure;
hold on
f1 = scatter(final(:,i),final(:,resp),'filled');
set(f1,'MarkerFaceColor',[0 0 0])
% p1 = plot(predictionsUS(:,i),predmlrUS(:,1),'--r','LineWidth',2);
% p2 = plot(predictionsUS(:,i),rfSensAvgUS(:,1),'--y','LineWidth',2);
p3 = plot(predictionsUS(:,i),nneSensAvgUS(:,1),'--g','LineWidth',2);
% legend([f1 p1 p2 p3],'BLING Output','MLR','RF','NNE','Location','eastoutside','Color',[0.90 0.90 0.90],'FontSize',14)
legend([f1 p3],'BLING Output','NNE','Location','eastoutside','Color',[0.90 0.90 0.90],'FontSize',14)

print(fig,'SensitivityAnalysisS3Legend','-djpeg');
movefile('SensitivityAnalysisS3Legend.jpg','Figures/');

%% Two-variable interaction plots and the contour plots for density of observations (Scenario 3)

clear varInt temp tempMat predictorVals diff diffPrctile nneSensVec nneSensVecAvg tempUS predictorValsUS nneSensVecAvgUS row nneMatrixUS dets2 histvals2 histx2 histy2

% Two-variable sensitivity analyses

varInt = pred;

for a = 1:size(varInt,2)
    for b = 1:size(varInt,2)
        if a >= b || b <= a
            continue
        else
            temp1 = linspace(min(finalRS(:,varInt(a))),max(finalRS(:,varInt(a))),40)';
            temp2 = linspace(min(finalRS(:,varInt(b))),max(finalRS(:,varInt(b))),35)';
            [tempMat1,tempMat2] = meshgrid(temp1,temp2);
            predictorVals(:,varInt(a)) = reshape(tempMat1,[],1);
            predictorVals(:,varInt(b)) = reshape(tempMat2,[],1);

            diff = setdiff(varInt,[varInt(a) varInt(b)]); 
            diffPrctile = prctile(finalRS(:,[diff]),50,1);
            predictorVals(:,[diff]) = diffPrctile;

            for i = 1:NNEnum
                nneSensVec(:,i) = nne{i,1}(predictorVals(:,varInt)');
            end

            nneSensVecAvg = mean(nneSensVec,2);

            temp1US = Unscale(lScale,uScale,colmin(1,varInt(a)),colmax(1,varInt(a)),temp1);
            temp2US = Unscale(lScale,uScale,colmin(1,varInt(b)),colmax(1,varInt(b)),temp2);
            predictorValsUS = Unscale(lScale,uScale,colmin(1,[varInt]),colmax(1,[varInt]),predictorVals(:,[varInt]));
            nneSensVecAvgUS = Unscale(lScale,uScale,colmin(1,resp),colmax(1,resp),nneSensVecAvg);

            for i = 1:size(temp1,1)
                for ii = 1:size(temp2,1)
                    row = find(temp1(i,1) == predictorVals(:,varInt(a)) & temp2(ii,1) == predictorVals(:,varInt(b)));
                    if isempty(row)
                        continue
                    else
                        nneMatrixUS(i,ii) = nneSensVecAvgUS(row,1);
                    end
                end
                i
            end
            
            fig = figure('visible','on');
            surf(temp1US,temp2US,nneMatrixUS','FaceAlpha',0,'EdgeColor','flat','LineWidth',2) 
            xlabel(sprintf('%s (%s)',variables{varInt(a)},units{varInt(a)}))
            ylabel(sprintf('%s (%s)',variables{varInt(b)},units{varInt(b)}))
            zlabel(sprintf('%s (%s)',variables{resp},units{resp}))
            set(gca,'FontSize',14)
            view(-45,25)
            
            print(fig,sprintf('InteractionAnalysisS3NNE_%s_%s',variables{varInt(a)},variables{varInt(b)}),'-djpeg');
            movefile(sprintf('InteractionAnalysisS3NNE_%s_%s.jpg',variables{varInt(a)},variables{varInt(b)}),'Figures/');
            
            fig = figure('visible','on');
            dets2 = histogram2(final(:,varInt(a)),final(:,varInt(b)),35,'Normalization','pdf');
            histvals2 = dets2.Values;
            histvals2(histvals2 == 0) = NaN;
            histx2 = dets2.XBinEdges;
            histy2 = dets2.YBinEdges;
            contourf(linspace(min(histx2),max(histx2),35),linspace(min(histy2),max(histy2),35),histvals2','LineStyle','none')
            colormap(jet)
            xlabel(sprintf('%s (%s)',variables{varInt(a)},units{varInt(a)}))
            ylabel(sprintf('%s (%s)',variables{varInt(b)},units{varInt(b)}))
            set(gca,'FontSize',14)
            
            print(fig,sprintf('2DHistogramS3_%s_%s',variables{varInt(a)},variables{varInt(b)}),'-djpeg');
            movefile(sprintf('2DHistogramS3_%s_%s.jpg',variables{varInt(a)},variables{varInt(b)}),'Figures/');
        end
    end
end

%% Boxplots for Scenario 1

invIdx = [1];

for i = [pred,resp]
    fig = figure;
    bpData = [final(:,i)];
    bpGroups = [zeros(1,size(final(:,i),1))];
    hAx = axes;
    boxplot(bpData,bpGroups,'Labels',{''},'Symbol','')
    ylabel(sprintf('%s (%s)',variables{i},units{i}))
    lines = hAx.Children;
    uw = findobj(lines, 'tag', 'Upper Whisker');           % get handle to "Upper Whisker" line
    uav = findobj(lines, 'tag', 'Upper Adjacent Value');   %get handle to "Upper Adjacent Value" line
    lw = findobj(lines, 'tag', 'Lower Whisker');           % get handle to "Lower Whisker" line
    lav = findobj(lines, 'tag', 'Lower Adjacent Value');   %get handle to "Lower Adjacent Value" line
    uw(invIdx).YData(1,2) = max(final(:,i));
    uav(invIdx).YData(:) = max(final(:,i));
    lw(invIdx).YData(1,1) = min(final(:,i));
    lav(invIdx).YData(:) = min(final(:,i));
    
    set(gca,'FontSize',14)
    
    print(fig,sprintf('bp_Scenario1_%s',variables{i}),'-djpeg');
    movefile(sprintf('bp_Scenario1_%s.jpg',variables{i}),'Figures/');
end

%% Boxplots for Scenario 2

clear HourFinal

HourFinal = zeros(size(po4Int,1)*size(po4Int,2)*size(po4Int,3),8);

HourFinal(:,5) = reshape(po4Int,[],1);
HourFinal(:,6) = reshape(fedInt,[],1);
HourFinal(:,7) = reshape(irrInt,[],1);
HourFinal(:,8) = reshape(biomassLim,[],1);

HourFinal(any(isnan(HourFinal),2),:) = [];

invIdx = [4 3 2 1];

for i = [pred,resp]
    fig = figure;
    bpData = [HourFinal(:,i);final{1}(:,i);final{2}(:,i);final{3}(:,i)];
    bpGroups = [zeros(1,size(HourFinal(:,i),1)),ones(1,size(final{1}(:,i),1)),2.*ones(1,size(final{2}(:,i),1)),3.*ones(1,size(final{3}(:,i),1))];
    hAx = axes;
    boxplot(bpData,bpGroups,'Labels',{'Hourly','Daily','Weekly','Monthly'},'Symbol','')
    ylabel(sprintf('%s (%s)',variables{i},units{i}))
    lines = hAx.Children;
    uw = findobj(lines, 'tag', 'Upper Whisker');           % get handle to "Upper Whisker" line
    uav = findobj(lines, 'tag', 'Upper Adjacent Value');   %get handle to "Upper Adjacent Value" line
    lw = findobj(lines, 'tag', 'Lower Whisker');           % get handle to "Lower Whisker" line
    lav = findobj(lines, 'tag', 'Lower Adjacent Value');   %get handle to "Lower Adjacent Value" line
    for j = 1:size(final,1)+1
        if j == 1
            uw(invIdx(j)).YData(1,2) = max(HourFinal(:,i));
            uav(invIdx(j)).YData(:) = max(HourFinal(:,i));
            lw(invIdx(j)).YData(1,1) = min(HourFinal(:,i));
            lav(invIdx(j)).YData(:) = min(HourFinal(:,i));
        else
            uw(invIdx(j)).YData(1,2) = max(final{j-1}(:,i));
            uav(invIdx(j)).YData(:) = max(final{j-1}(:,i));
            lw(invIdx(j)).YData(1,1) = min(final{j-1}(:,i));
            lav(invIdx(j)).YData(:) = min(final{j-1}(:,i));
        end
    end
    
    set(gca,'FontSize',14)
    
    print(fig,sprintf('bp_Scenario2_%s',variables{i}),'-djpeg');
    movefile(sprintf('bp_Scenario2_%s.jpg',variables{i}),'Figures/');
end

%% Boxplots for Scenario 3

invIdx = [1];

for i = [pred,resp]
    fig = figure;
    bpData = [final(:,i)];
    bpGroups = [zeros(1,size(final(:,i),1))];
    hAx = axes;
    boxplot(bpData,bpGroups,'Labels',{''},'Symbol','')
    ylabel(sprintf('%s (%s)',variables{i},units{i}))
    lines = hAx.Children;
    uw = findobj(lines, 'tag', 'Upper Whisker');           % get handle to "Upper Whisker" line
    uav = findobj(lines, 'tag', 'Upper Adjacent Value');   %get handle to "Upper Adjacent Value" line
    lw = findobj(lines, 'tag', 'Lower Whisker');           % get handle to "Lower Whisker" line
    lav = findobj(lines, 'tag', 'Lower Adjacent Value');   %get handle to "Lower Adjacent Value" line
    uw(invIdx).YData(1,2) = max(final(:,i));
    uav(invIdx).YData(:) = max(final(:,i));
    lw(invIdx).YData(1,1) = min(final(:,i));
    lav(invIdx).YData(:) = min(final(:,i));
    
    set(gca,'FontSize',14)
    
    print(fig,sprintf('bp_Scenario3_%s',variables{i}),'-djpeg');
    movefile(sprintf('bp_Scenario3_%s.jpg',variables{i}),'Figures/');
end
