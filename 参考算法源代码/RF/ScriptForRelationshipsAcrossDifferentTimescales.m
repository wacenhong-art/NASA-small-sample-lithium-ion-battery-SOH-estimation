%% Scenario 2 - Relationships across different timescales

% This script calculates the averages of different timespans for the data
% from Scenario 2. It will allow one to see how the relationships change
% from shorter timescales to longer timescales. Please note that it will
% take some time to run this particular script.

% Scenario 2 - Derivative Test

% Loading Dataset

close all
clear all

% Source file of the data (change as needed)

source = 'Scenario2SourceFile.nc'; % Source file

% Assign the data to the proper variable and assign names; most of the
% variables have latitude, longitude, month, and depth; for Scenario 2
% we are just using the surface values (ie. depth=1)

lat = ncread(source,'YT_OCEAN'); % Latitude; Size is 80x1
lon = ncread(source,'XT_OCEAN'); % Longitude; Size is 120x1
po4 = squeeze(ncread(source,'PO4')); % Phosphate; Size is 120x80x1x365
fed = squeeze(ncread(source,'FED')); % Dissolved Iron; Size is 120x80x1x365
irr_mix = squeeze(ncread(source,'IRR_MIX')); % Irradiance of Mixed Layer; Size is 120x80x1x365

timeInitial = [1:1:365]; % Time vector for days in a year
tInt = linspace(1,366,365*24); % Tine vector for hours in a year
po4Int = NaN(size(lon,1),size(lat,1),size(tInt,2)); % Initializes the phosphate interpolation matrix
fedInt = NaN(size(lon,1),size(lat,1),size(tInt,2)); % Initializes the iron interpolation matrix

% Creates hourly interpolations for phosphate and iron from the daily
% dataset for each lat/lon pair; this gives matrices for phosphate and iron
% that contain hourly values for each lat/lon pair over the course of a
% year

for i = 1:size(lon,1)
    for j = 1:size(lat,1)
        if isnan(squeeze(po4(i,j,1))) % If the po4 matrix has any NaN's it skips those cells
            continue
        else
            po4Int(i,j,:) = interp1(timeInitial,squeeze(po4(i,j,:)),tInt); % Interpolates the phosphate values
            fedInt(i,j,:) = interp1(timeInitial,squeeze(fed(i,j,:)),tInt); % Interpolates the iron values
        end
    end
end

delta = -23.5.*cosd(360/365.*(timeInitial+10)); % Declination angle based on the day of the year

for i = 1:size(lat,1)
    for j = 1:size(delta,2)
        lod(i,j) = real(acosd(-tand(lat(i,1))*tand(delta(1,j)))*(2*24/360)); % Calculates the length of day for each lat over the year
    end
end

timed = [-11.5:1:12.5]; % Creates vector specific to a particular hour on any given day (negative (AM) to postive (PM))
irrInt = zeros(size(lon,1),size(lat,1),size(tInt,2)); % Initialize the irradiance interpolation matrix 

for a = 1:size(lon,1)
    for b = 1:size(lat,1)
        for j = 1:365
            sunrise(b,j) = 0.5-lod(b,j)/2; % Calculates sunrise time based on latitude, day of year, and the length of day
            sunset(b,j) = 0.5+lod(b,j)/2; % Calculates sunset time based on latitude, day of year, and the length of day
            for k = 1:24
                if (timed(1,k) >= sunrise(b,j) && timed(1,k) <= sunset(b,j)) % If the hour of day for a particular latitude and day of year is within the range of times for sunrise and sunset, it calculates the irradiance based on the following formula otherwise it skips it.
%                     irrInt(a,b,((j-1)*24)+k)=irr_mix(a,b,j)*pi/2*sin(pi*(timed(1,k)-sunrise(b,j))/lod(b,j))*24/lod(b,j);
                    irrInt(a,b,((j-1)*24)+k) = ((12*pi*irr_mix(a,b,j))./lod(b,j))*sin((pi*(timed(1,k) - sunrise(b,j)))./lod(b,j)); % Irradiance interpolation
                end
            end
        end
    end
end

pstar = 1.9e-6; % Scaling factor
phosLim = po4Int./(1e-7+po4Int); % Phosphate limitation
ironLim = fedInt./(2e-10+fedInt); % Iron limitation
lightLim = irrInt./(34.3+irrInt); % Light limitation

biomassLim = NaN(size(lon,1),size(lat,1),size(tInt,2)); % Initialize biomass matrix

for i = 1:size(phosLim,1)
    for j = 1:size(phosLim,2)
        for k = 1:size(phosLim,3)
            if phosLim(i,j,k) < ironLim(i,j,k) % Test to determine if the phosphate limitation is less than the iron limitation
                biomassLim(i,j,k) = pstar.*phosLim(i,j,k).*lightLim(i,j,k);
            else % If iron is the limiting factor, multiply the iron limitation by the light limitation
                biomassLim(i,j,k) = pstar.*ironLim(i,j,k).*lightLim(i,j,k);
            end
        end
    end
end

% This section averages the model output over the different timescales

avgSpan = [1 2 3 4 6 8 12 24 48 72 168 720]; % Hourly increments

time = cell(1,size(avgSpan,2));
phos = cell(1,size(avgSpan,2));
iron = cell(1,size(avgSpan,2));
light = cell(1,size(avgSpan,2));
bio = cell(1,size(avgSpan,2));
lightLimAvg = cell(1,size(avgSpan,2));

for i = 1:size(avgSpan,2)
    time{i} = [1:avgSpan(1,i):avgSpan(1,i).*floor(8760./avgSpan(1,i))];
end

% Averaging over the different timescales

for i = 1:size(avgSpan,2)
    for j = 1:size(time{i},2)
        if avgSpan(1,i) == 1
            phos{i} = po4Int;
            iron{i} = fedInt;
            light{i} = irrInt;
            bio{i} = biomassLim;
        else
            if j == size(time{i},2)
                continue
            else
                phos{i}(:,:,j) = nanmean(po4Int(:,:,time{i}(1,j):time{i}(1,j+1)-1),3);
                iron{i}(:,:,j) = nanmean(fedInt(:,:,time{i}(1,j):time{i}(1,j+1)-1),3);
                light{i}(:,:,j) = nanmean(irrInt(:,:,time{i}(1,j):time{i}(1,j+1)-1),3);
                bio{i}(:,:,j) = nanmean(biomassLim(:,:,time{i}(1,j):time{i}(1,j+1)-1),3);
            end
        end
    end
end

% Because of the size of some of the datasets, it selects 100000
% observations (in total) from each time interval to be selected for use in the
% training and testing subsets

for i = 1:size(time,2)
    rng(123,'twister'); 
    final{i}(:,1) = phos{i}(randperm(numel(phos{i}),100000));
    rng(123,'twister'); 
    final{i}(:,2) = iron{i}(randperm(numel(iron{i}),100000));
    rng(123,'twister'); 
    final{i}(:,3) = light{i}(randperm(numel(light{i}),100000));
    rng(123,'twister'); 
    final{i}(:,4) = bio{i}(randperm(numel(bio{i}),100000));
end

for i = 1:size(time,2)
    final{i}(any(isnan(final{i}),2),:) = []; % Removes any rows with a NaN value; keeps all columns
end

% Create vectors for variable names and units

variables = {'Index','Latitude','Longitude','Month','Phosphate','Iron','Irradiance','Time'};
units = {'','^{o} E','^{o} N','','mol kg^{-1}','mol kg^{-1}','W m^{-2}','mol P kg^{-1}'};

resp = [4]; % Specify the column of the variable "final" which contains the response variable

pred = [1:1:3]; % Specify the columns of the variable "final" which contain predictor variables

% Rescale the data between -1 and 1 for each column; the observations are scaled according
% to the min-max range for each variable and for each timescale

finalRS = cell(1,size(avgSpan,2));
colmax = cell(1,size(avgSpan,2));
colmin = cell(1,size(avgSpan,2));
lScale = -1; % Lower limit of scaling
uScale = 1; % Upper limit of scaling

for i = 1:size(final,2)
    finalRS{i} = NaN(size(final{i},1),size(final{i},2)); % Initialize rescale matrix
    colmax{i} = max(final{i}(:,:)); % Maximum value in each column
    colmin{i} = min(final{i}(:,:)); % Minimum value in each column
    for j = 1:size(final{i},2)
        finalRS{i}(:,j) = MinMaxScale(lScale,uScale,min(final{i}(:,j)),max(final{i}(:,j)),final{i}(:,j)); % Rescale function
    end
end

% Create training and testing datasets; the training and testing datasets
% are created using the randomly selected samples from the previous
% for-loop

clear index

for i = 1:size(time,2)
    p = 0.6; % Percentage of rows to select for training; 60% in this case
    rng(123,'twister'); % rng stands for random number generation; makes the results reproducible (same thing each time)
    index{i} = randsample(1:length(finalRS{i}),length(finalRS{i})); % Create random number indexes for random sampling of the data
    dataTraining{i} = finalRS{i}(index{i}(1:(round(p*length(finalRS{i})))),:); % Create the training dataset
    dataTesting{i} = finalRS{i}(index{i}(round(p*length(finalRS{i})):end),:); % Create the test dataset; observations that aren't used in the training set
end

%% Single Layer Neural Network Ensembles for Scenario 2

clear nne tr % Clear these variables to make it easier to run this portion of script

NNEnum = 10; % Number of individual neural networks for the neural network ensemble

nne = cell(NNEnum,size(time,2)); % Stands for neural network ensemble; Initializes nne cell
tr = cell(NNEnum,size(time,2)); % Stands for training; Initializes tr cell

% ***This process will take a while***

for j = 1:size(time,2)
    for i = 1:NNEnum
        rng(i,'twister') % For reproducability; different random number seed for each neural network
        nne{i,j} = feedforwardnet([25]); % Creates framework for neural network; sets number of nodes; currently set at 25 nodes
        nne{i,j}.trainParam.epochs = 100000; % Sets the maximum number of training epochs; the large number helps to ensure that the neural network stops training due to validation stops instead of reaching a certain number of epochs
        [nne{i,j},tr{i,j}] = train(nne{i,j},dataTraining{j}(:,pred)',dataTraining{j}(:,resp)','useParallel','yes'); % Train the neural network
        fprintf('NN %d - %d \n',i,j) % Displays completion of current neural network number in the command line
    end
end

%% Surface plot for showing relationship change through time

% This section will allow you to individually construct surface plots
% showing how the relationships changes through time

idx = pred;
pct = [50]; % Percentile value

clear predictions nneSens nneSensAvg nneSensAvgUS predictionsUS X1 X2 X3 Y1 h1 rfSens rfSensAvg rfSensAvgUS

for i = 1 % Select which predictor you would like to visualize (1 - macronutrient, 2 - micronutrient, 3 - light)
    for w = 1:size(pct,2)
        predictionsObs(:,i) = linspace(min(final{12}(:,i)),max(final{12}(:,i)),100); 
        diffObs = setdiff(idx,i);
        avgsObs = prctile(final{12}(:,[diffObs]),pct(1,w),1);
        for k = 1:size(avgsObs,2)
            predictionsObs(:,diffObs(k)) = avgsObs(1,k);
        end

        pstar = 1.9e-6;
        phosObs = predictionsObs(:,1)./(1e-7+predictionsObs(:,1));
        ironObs = predictionsObs(:,2)./(2e-10+predictionsObs(:,2));
        lightObs = predictionsObs(:,3)./(34.3+predictionsObs(:,3));

        for z = 1:size(predictionsObs,1)
            if phosObs(z,1) < ironObs(z,1)
                predictionsLimObs(z,resp) = pstar.*phosObs(z,1).*lightObs(z,1);
            else
                predictionsLimObs(z,resp) = pstar.*ironObs(z,1).*lightObs(z,1);
            end
        end

        for j = 1:size(time,2)
            predictions{j}(:,i) = linspace(min(final{12}(:,i)),max(final{12}(:,i)),100); % Each timescale has to be given the same predictor conditions and then have those conditions scaled down relative to their own scalings
            diff{j} = setdiff(idx,i);
            avgs{j} = prctile(final{12}(:,[diff{j}]),pct(1,w),1);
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
            
        end
    end
end

% Combine all of the relationships into a single matrix so it can be
% plotted as a surface plot

for i = 1:size(time,2)
    combPredMat(:,i) = nneSensAvgUS{i}(:,1);
end

% Creates figure showing all time intervals from 1 hour to 720 hours; if
% you would like to see the first 24 hours only then change the 1:12 in the
% surf function to 1:8

figure
surf(avgSpan(1:12),predictionsUS{1}(:,1),combPredMat(:,1:12),combPredMat(:,1:12),'EdgeColor','none')
xlabel('Hours Averaged')
% ylabel('Macronutrient Concentration')
zlabel('Biomass')

