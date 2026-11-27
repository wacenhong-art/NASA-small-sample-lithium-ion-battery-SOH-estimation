%% Script for Linking Intrinsic and Apparent Relationships between Phytoplankton and Environmental Forcings Using Machine Learning - What are the challenges?

% In this script, phosphate is considered the "Macronutrient", dissolved
% iron is the "Micronutrient", and Irradiance of the Mixed Layer is
% labelled as "Light"

% Close all windows and clear all variables

close all
clear all

% Source file of the data (change as needed)

source = 'Scenario1SourceFile.nc'; % Source file

%% Scenario 1

% Assign the data to the proper variable and assign names; most of the
% variables have latitude, longitude, month, and depth; for Scenario 1
% we are just using the surface values (ie. depth=1)

lat = ncread(source,'GEOLAT_T'); % Latitude; Size is 120x80
lon = ncread(source,'GEOLON_T'); % Longitude; Size is 120x80
timeInitial = ncread(source,'TIME'); % Time (month); Size is 12x1
po4 = squeeze(ncread(source,'PO4')); % Phosphate(macronutrient); Size is 120x80x1x12
fed = squeeze(ncread(source,'FED')); % Dissolved Iron (micronutrient); Size is 120x80x1x12
irr_mix = squeeze(ncread(source,'IRR_MIX')); % Irradiance of Mixed Layer (light); Size is 120x80x1x12

phoslim = NaN(120,80,12); % Initialize the phosphate limitation matrix
ironlim = NaN(120,80,12); % Initialize the iron limitation matrix
lightlim = NaN(120,80,12); % Initialize the light limitation matrix

pstar = 1.9e-6; % Set the scaling factor

% Calculate the limitation terms based on the inputs from phosphate, iron,
% and irradiance

for i = 1:size(po4,1)
    for j = 1:size(po4,2)
        for k = 1:size(po4,3)
            phoslim(i,j,k) = po4(i,j,k)./(1e-7+po4(i,j,k)); % Phosphate limitation
            ironlim(i,j,k) = fed(i,j,k)./(2e-10+fed(i,j,k)); % Iron limitation
            lightlim(i,j,k) = 1-exp(-irr_mix(i,j,k)/34.3); % Light limitation
        end
    end
end

% Calculate the biomass from the Scenario 1 equation

bio = NaN(120,80,12); % Initialize the biomass matrix

for i = 1:size(phoslim,1)
    for j = 1:size(phoslim,2)
        for k = 1:size(phoslim,3)
            test(i,j,k) = phoslim(i,j,k) + ironlim(i,j,k) + lightlim(i,j,k);  % Test condition to see if there are any NaN values; skips any that have NaN
            if (~isnan(test(i,j,k))) % Skips any that have NaN values
                if phoslim(i,j,k) < ironlim(i,j,k) % Test to determine if the phosphate limitation is less than the iron limitation
                    bio(i,j,k) = pstar.*phoslim(i,j,k).*lightlim(i,j,k); % Biomass calculation; Here, it is the scaling factor * phosphate limitation * light limitation
                elseif ironlim(i,j,k) < phoslim(i,j,k) % Test to determine if the iron limitation is less than the phosphate limitation
                    bio(i,j,k) = pstar.*ironlim(i,j,k).*lightlim(i,j,k); % Biomass calculation; Here, it is the scaling factor * iron limitation * light limitation
                end
            end
        end
    end
end

% Move the values from each matrix into a column corresponding to the
% correct latitude, longitude, and month; creates matrix where each column
% corresponds to a variable and each row corresponds to an observation

index_matrix = [1:1:9600]; % Assign an index number for each lat/lon pair
index_matrix = reshape(index_matrix,[120,80]); % Reshape the matrix to be the same size as the lat and lon matrices

for i = 1:size(lat,1)
    for j = 1:size(lat,2)
        for k = 1:size(timeInitial,1)
            index_number = index_matrix(i,j);
            final(index_number+((k-1)*9600),1) = index_number+((k-1)*9600); % Index number assigned to observation
            final(index_number+((k-1)*9600),2) = lat(i,j); % Latitude
            final(index_number+((k-1)*9600),3) = lon(i,j); % Longitude
            final(index_number+((k-1)*9600),4) = timeInitial(k,1); % Month
            final(index_number+((k-1)*9600),5) = po4(i,j,k); % Phosphate concentration (not the phosphate limitation value)
            final(index_number+((k-1)*9600),6) = fed(i,j,k); % Iron concentration (not the iron limitation value)
            final(index_number+((k-1)*9600),7) = irr_mix(i,j,k);% Irradiance/light (not the light limitation value)
            final(index_number+((k-1)*9600),8) = bio(i,j,k); % Biomass
        end
    end
end

final(any(isnan(final),2),:) = []; % Removes any rows with a NaN value; keeps all columns

% Create vectors for variable names and units

variables = {'Index','Latitude','Longitude','Month','Macronutrient','Micronutrient','Irradiance','Biomass'};
units = {'','^{o} E','^{o} N','','mol kg^{-1}','mol kg^{-1}','W m^{-2}','mol kg^{-1}'};

% Create the labels for the response and predictors

resp = [8]; % Specify the column of the variable "final" which contains the response variable

pred = [5:1:7]; % Specify the columns of the variable "final" which contain predictor variables

% Rescale the data between -1 and 1 for each column; the observations are scaled according
% to the min-max range for each variable

finalRS = NaN(size(final,1),size(final,2)); % Initialize rescale matrix

colmax = max(final(:,:)); % Maximum value in each column
colmin = min(final(:,:)); % Minimum value in each column
lScale = -1; % Lower limit of scaling
uScale = 1; % Upper limit of scaling
for i = 1:size(final,2)
    finalRS(:,i) = MinMaxScale(lScale,uScale,colmin(1,i),colmax(1,i),final(:,i)); % Rescale function
end

% Create training and testing datasets

p = 0.6; % Percentage of rows to select for training; 60% in this case
rng(123,'twister'); % rng stands for random number generation; makes the results reproducible (same thing each time)
index = randsample(1:size(finalRS,1),size(finalRS,1)); % Create random number indexes for random sampling of the data
dataTraining = finalRS(index(1:(round(p*size(finalRS,1)))),:); % Create the training dataset
dataTesting = finalRS(index(round(p*size(finalRS,1)):end),:); % Create the test dataset; observations that aren't used in the training set

%% Multiple Linear Regression for Scenario 1

% Create a multiple linear regression (MLR) model using phosphate, iron, and
% light as predictors and biomass as response

rng(123,'twister') % For reproducability
Mdl_mlr = fitlm(dataTraining(:,pred),dataTraining(:,resp)); % MLR model


%% Random Forest Analysis for Scenario 1

% cd(root) % Makes sure you're in the correct directory

% Create a random forest model with the same predictors and outcome as the
% MLR model (Options: predictor importance is on, allows for interactions
% between variables, creates regression trees instead of classification
% trees, displays the number of trees created in the command line every 10
% trees)

% **** This process will take several minutes ****

rng(123,'twister') % For reproducability
Mdl_rf = TreeBagger(500,dataTraining(:,pred),dataTraining(:,resp),'OOBPredictorImportance','on','PredictorSelection','interaction-curvature','Method','regression','NumPrint',10); % RF model


%% Single Layer Neural Network Ensembles for Scenario 1

% cd(root) % Makes sure you're in the correct directory

clear nne tr % Clear these variables to make it easier to run this portion of script

NNEnum = 10; % Number of individual neural networks for the neural network ensemble

nne = cell(NNEnum,1); % Stands for neural network ensemble; Initializes nne cell
tr = cell(NNEnum,1); % Stands for training; Initializes tr cell

% ***This process will take several minutes***

for i = 1:NNEnum
    rng(i,'twister') % For reproducability; different random number seed for each neural network
    nne{i} = feedforwardnet([25]); % Creates framework for neural network; sets number of nodes; currently set at 25 nodes
    nne{i}.trainParam.epochs = 100000; % Sets the maximum number of training epochs; the large number helps to ensure that the neural network stops training due to validation stops instead of reaching a certain number of epochs
    [nne{i},tr{i}] = train(nne{i},dataTraining(:,pred)',dataTraining(:,resp)','useParallel','yes'); % Train the neural network
    fprintf('NN %d \n',i) % Displays completion of current neural network number in the command line
end

%% Save the NNEs for Scenario 1

close all
% save('scenario1_nne.mat','nne','tr',NNEnum)

%% Scenario 2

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
                    irrInt(a,b,((j-1)*24)+k) = ((12*pi*irr_mix(a,b,j))./lod(b,j))*sin((pi*(timed(1,k) - sunrise(b,j)))./lod(b,j)); % Irradiance interpolation
                end
            end
        end
    end
end

pstar = 1.9e-6; % Scaling factor
phosLim = po4Int./(1e-7+po4Int); % Phosphate limitation
ironLim = fedInt./(2e-10+fedInt); % Iron limitation
lightLim = 1-exp(-irrInt./34.3); % Light limitation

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

% Averages values across different time scales (daily, weekly, monthly)

time = cell(3,1); % Cells for time (daily weekly monthly, respectively)
phos = cell(3,1); % Cells for phosphate
iron = cell(3,1); % Cells for iron
light = cell(3,1); % Cells for light
bio = cell(3,1); % Cells for biomass
lightLimAvg = cell(3,1); % Cells for average of light limitation

time{1} = [1:24:366*24]; % Start and end for days into hours (Day 1 goes 1 to 24 hours, Day 2 goes 25 to 48 hours, etc.)
time{2} = [1:24*7:371*24+1]; % Start and end for weeks into hours (Week 1 goes 1 to 168 hours, Week 2 goes 169 to 336 hours, etc.)

monthDays = [31 28 31 30 31 30 31 31 30 31 30 31]; % Days per month
% For-loop for start and end for months into hours (Month 1 goes 1 to 744 hours, Month 2 goes 745 to 1416 hours, etc.)
for i = 1:size(monthDays,2)+1
    if i == 1
        temp(1,i) = 1; % Creates temporary vector to hold monthly hour values
    else
        temp(1,i) = temp(1,i-1)+monthDays(1,i-1).*24;
    end
end
time{3} = temp; % Monthly hour values in the temporary vector are transferred to the time cell

for i = 1:3
    time{i}(1,end) = 8761; % This gives a final edge to the bin for the calculation of the last average in each of the three time averages
end

% Calculates daily, weekly, and monthly averages; weekly had to be
% calculated slightly differently since there are less than seven days
% remaining in the final week;

for n = 1:3
    if n == 2 % Weekly average
        for k = 1:size(time{n},2)-2
            phos{n}(:,:,k) = nanmean(po4Int(:,:,time{n}(1,k):time{n}(1,k+1)-1),3); % Phosphate average
            iron{n}(:,:,k) = nanmean(fedInt(:,:,time{n}(1,k):time{n}(1,k+1)-1),3); % Iron average
            light{n}(:,:,k) = nanmean(irrInt(:,:,time{n}(1,k):time{n}(1,k+1)-1),3); % Light average
            bio{n}(:,:,k) = nanmean(biomassLim(:,:,time{n}(1,k):time{n}(1,k+1)-1),3); % Biomass average
            lightLimAvg{n}(:,:,k) = nanmean(lightLim(:,:,time{n}(1,k):time{n}(1,k+1)-1),3); % Light limitation average
        end
    else
        for k = 1:size(time{n},2)-1 % Daily and monthly average
            phos{n}(:,:,k) = nanmean(po4Int(:,:,time{n}(1,k):time{n}(1,k+1)-1),3); % Phosphate average
            iron{n}(:,:,k) = nanmean(fedInt(:,:,time{n}(1,k):time{n}(1,k+1)-1),3); % Iron average
            light{n}(:,:,k) = nanmean(irrInt(:,:,time{n}(1,k):time{n}(1,k+1)-1),3); % Light average
            bio{n}(:,:,k) = nanmean(biomassLim(:,:,time{n}(1,k):time{n}(1,k+1)-1),3); % Biomass average
            lightLimAvg{n}(:,:,k) = nanmean(lightLim(:,:,time{n}(1,k):time{n}(1,k+1)-1),3); % Light limitation average
        end
    end
end

index_matrix = [1:1:9600]; % Assign an index number for each lat/lon pair
index_matrix = reshape(index_matrix,[120,80]); % Reshape the matrix to be the same size as the lat and lon matrices

timeScale{1} = [1:1:365]; % Day of year
timeScale{2} = [1:1:52]; % Week of year
timeScale{3} = [1:1:12]; % Month of year

clear final % Clear final

final = cell(3,1); % Initializes cell and matrices for "final"
for i = 1:3
    final{i} = NaN(size(lat,1)*size(lon,1)*size(timeScale{i},2),8);
end

% Move the values from each matrix into a column corresponding to the
% correct latitude, longitude, and timescale; creates matrix where each column
% corresponds to a variable and each row corresponds to an observation

for n = 1:3
    for i = 1:size(lon,1)
        for j = 1:size(lat,1)
            for k = 1:size(timeScale{n},2)
                index_number = index_matrix(i,j);
                final{n}(index_number+((k-1)*9600),1) = index_number+((k-1)*9600); % Index number assigned to observation
                final{n}(index_number+((k-1)*9600),2) = lat(j,1); % Latitude
                final{n}(index_number+((k-1)*9600),3) = lon(i,1); % Longitude
                final{n}(index_number+((k-1)*9600),4) = timeScale{n}(1,k); % Timescale
                final{n}(index_number+((k-1)*9600),5) = phos{n}(i,j,k); % Phosphate concentration (not the phosphate limitation value)
                final{n}(index_number+((k-1)*9600),6) = iron{n}(i,j,k); % Iron concentration (not the iron limitation value)
                final{n}(index_number+((k-1)*9600),7) = light{n}(i,j,k); % Irradiance/light (not the light limitation value)
                final{n}(index_number+((k-1)*9600),8) = bio{n}(i,j,k); % Biomass
            end
            fprintf('%d - %d - %d \n',n,i,j) % Prints the status of the for-loop in the command line (timescale - longitude - latitude)
        end
    end
end

for i = 1:3
    final{i}(any(isnan(final{i}),2),:) = []; % Removes any rows with a NaN value; keeps all columns
end

% Create vectors for variable names and units

variables = {'Index','Latitude','Longitude','Month','Macronutrient','Micronutrient','Irradiance','Biomass'};
units = {'','^{o} E','^{o} N','','mol kg^{-1}','mol kg^{-1}','W m^{-2}','mol kg^{-1}'};

timeUnits = {'Daily','Weekly','Monthly'}; % Labels for the timescales

resp = [8]; % Specify the column of the variable "final" which contains the response variable

pred = [5:1:7]; % Specify the columns of the variable "final" which contain predictor variables

% Rescale the data between -1 and 1 for each column; the observations are scaled according
% to the min-max range for each variable and for each timescale

finalRS = cell(3,1); % Initialize finalRS cell
colmax = cell(3,1); % Initialize colmax cell
colmin = cell(3,1); % Initialize colmin cell
lScale = -1; % Lower limit of scaling
uScale = 1; % Upper limit of scaling

for i = 1:3
    finalRS{i} = NaN(size(final{i},1),size(final{i},2)); % Initialize rescale matrix
    colmax{i} = max(final{i}(:,:)); % Maximum value in each column
    colmin{i} = min(final{i}(:,:)); % Minimum value in each column
    for j = 1:size(final{i},2)
        finalRS{i}(:,j) = MinMaxScale(lScale,uScale,min(final{i}(:,j)),max(final{i}(:,j)),final{i}(:,j)); % Rescale function
    end
end

% Including all observations for each timescale causes computer to crash
% because of large number of observations; to combat this a portion of
% observations from each timescale is randomly selected from the full
% dataset and the final number of observations for each timescale is
% relatively equal; a sensitivity analysis was performed and this did not
% seem to affect the results since this is still a relatively simple system

pData = [0.045 0.30 1]; % Percentage of the data that will be randomly sampled from each timescale (1 = 100%)

dataPortion = cell(3,1); % Initialize dataPortion cell
for i = 1:3
    rng(123,'twister'); % rng stands for random number generation; makes the results reproducible (same thing each time)
    index{i} = randsample(1:length(finalRS{i}),length(finalRS{i})); % Create random number indexes for random sampling of the data
    dataPortion{i} = finalRS{i}(index{i}(1:(round(pData(i)*length(finalRS{i})))),:); % Randomly selects the specified percentage of samples from each timescale
end

% Create training and testing datasets; the training and testing datasets
% are created using the randomly selected samples from the previous
% for-loop

clear index

for i = 1:3
    p = 0.6; % Percentage of rows to select for training; 60% in this case
    rng(123,'twister'); % rng stands for random number generation; makes the results reproducible (same thing each time)
    index{i} = randsample(1:length(dataPortion{i}),length(dataPortion{i})); % Create random number indexes for random sampling of the data
    dataTraining{i} = dataPortion{i}(index{i}(1:(round(p*length(dataPortion{i})))),:); % Create the training dataset
    dataTesting{i} = dataPortion{i}(index{i}(round(p*length(dataPortion{i})):end),:); % Create the test dataset; observations that aren't used in the training set
end

%% Multiple Linear Regression for Scenario 2

% Create a multiple linear regression (MLR) model using phosphate, iron, and
% light as predictors and biomass as response for each timescale

for i = 1:3

    % Create a multiple linear regression model

    rng(123,'twister') % For reproducability
    Mdl_mlr{i} = fitlm(dataTraining{i}(:,pred),dataTraining{i}(:,resp)); % MLR model
end

%% Random Forest Analysis for Scenario 2

for i = 1:3 
    % Create a random forest model with the same predictors and outcome as the
    % MLR model (Options: predictor importance is on, allows for interactions
    % between variables, creates regression trees instead of classification
    % trees, displays the number of trees created in the command line every 10
    % trees)
    
    % **** This process will take several minutes ****

    rng(123,'twister') % For reproducability
    Mdl_rf{i} = TreeBagger(500,dataTraining{i}(:,pred),dataTraining{i}(:,resp),'OOBPredictorImportance','on','PredictorSelection','interaction-curvature','Method','regression','NumPrint',10); % RF model
end

%% Single Layer Neural Network Ensembles for Scenario 2

clear nne tr % Clear these variables to make it easier to run this portion of script

NNEnum = 10; % Number of individual neural networks for the neural network ensemble

nne = cell(NNEnum,3); % Stands for neural network ensemble; Initializes nne cell
tr = cell(NNEnum,3); % Stands for training; Initializes tr cell

% ***This process will take several minutes***

for j = 1:3
    for i = 1:NNEnum
        rng(i,'twister') % For reproducability; different random number seed for each neural network
        nne{i,j} = feedforwardnet([25]); % Creates framework for neural network; sets number of nodes; currently set at 25 nodes
        nne{i,j}.trainParam.epochs = 100000; % Sets the maximum number of training epochs; the large number helps to ensure that the neural network stops training due to validation stops instead of reaching a certain number of epochs
        [nne{i,j},tr{i,j}] = train(nne{i,j},dataTraining{j}(:,pred)',dataTraining{j}(:,resp)','useParallel','yes'); % Train the neural network
        fprintf('NN %d - %d \n',i,j) % Displays completion of current neural network number in the command line
    end
end

%% Save the NNEs for Scenario 2

% save('scenario2_nne.mat','nne','tr',NNEnum)

%% Scenario 3

% Close all windows and clear all variables

close all
clear all

% Source file of the data (change as needed)

source = 'Scenario3SourceFile.nc'; % Source file

% Assign the data to the proper variable and assign names; most of the
% variables have latitude, longitude, month, and depth; for Scenario 3
% we are just using the surface values (ie. depth=1)

lat = ncread(source,'yt_ocean'); % Latitude; Size is 80x1; Degrees N
lon = ncread(source,'xt_ocean'); % Longitude; Size is 120x1; Degrees E
timeInitial = [1:1:12]'; % Time; Size is 12x1; Month
depth = ncread(source,'st_ocean'); % Depth; Size is 28x1; dbars
po4 = squeeze(ncread(source,'po4')); % Phosphate; Size is 120x80x28x12; mol/kg
fed = squeeze(ncread(source,'fed')); % Dissolved Iron; Size is 120x80x28x12; mol/kg
irr_mix = squeeze(ncread(source,'irr_mix')); % Irradiance of Mixed Layer (light); Size is 120x80x28x12; W/m2
biomass_p = ncread(source,'biomass_p'); % Biomass; Size is 120x80x28x12; mol P/kg

po4(po4<-1.0000e+9) = NaN; % Replaces missing values with NaN
fed(fed<-1.0000e+9) = NaN; % Replaces missing values with NaN
irr_mix(irr_mix<-1.0000e+9) = NaN; % Replaces missing values with NaN
biomass_p(biomass_p<-1.0000e+9) = NaN; % Replaces missing values with NaN

% Move the values from each matrix into a column corresponding to the
% correct latitude, longitude, and month; creates matrix where each column
% corresponds to a variable and each row corresponds to an observation

index_matrix = [1:1:9600]; % Assign an index number for each lat/lon pair
index_matrix = reshape(index_matrix,[120,80]); % Reshape the matrix to be the same size as the lat and lon matrices

for i = 1:size(lon,1)
    for j = 1:size(lat,1)
        for k = 1:size(timeInitial,1)
            for m = 1:1 % Only using the surface layer
                index_number = index_matrix(i,j);
                final(((index_number+((k-1)*9600))+((m-1)*115200)),1) = ((index_number+((k-1)*9600))+((m-1)*115200)); % Index number assigned to observation
                final(((index_number+((k-1)*9600))+((m-1)*115200)),2) = lat(j,1); % Latitude
                final(((index_number+((k-1)*9600))+((m-1)*115200)),3) = lon(i,1); % Longitude
                final(((index_number+((k-1)*9600))+((m-1)*115200)),4) = timeInitial(k,1); % Month
                final(((index_number+((k-1)*9600))+((m-1)*115200)),5) = po4(i,j,m,k); % Phosphate concentration
                final(((index_number+((k-1)*9600))+((m-1)*115200)),6) = fed(i,j,m,k); % Iron concentration
                final(((index_number+((k-1)*9600))+((m-1)*115200)),7) = irr_mix(i,j,m,k); % Irradiance/light
                final(((index_number+((k-1)*9600))+((m-1)*115200)),8) = biomass_p(i,j,m,k); % Biomass
            end
        end
    end
end

final(any(isnan(final),2),:) = []; % Removes any rows with a NaN value; keeps all columns

% Create vectors for variable names and units

variables = {'Index','Latitude','Longitude','Month','Macronutrient','Micronutrient','Irradiance','Biomass'};
units = {'','^{o} E','^{o} N','','mol kg^{-1}','mol kg^{-1}','W m^{-2}','mol kg^{-1}'};

% Create the labels for the response and predictors

resp = [8]; % Specify the column of the variable "final" which contains the response variable

pred = [5:1:7]; % Specify the columns of the variable "final" which contain predictor variables

% Rescale the data between -1 and 1 for each column; the observations are scaled according
% to the min-max range for each variable

finalRS = NaN(size(final,1),size(final,2)); % Initialize rescale matrix

colmax = max(final(:,:)); % Maximum value in each column
colmin = min(final(:,:)); % Minimum value in each column
lScale = -1; % Lower limit of scaling
uScale = 1; % Upper limit of scaling

for i = 1:size(final,2)
    finalRS(:,i) = MinMaxScale(lScale,uScale,colmin(1,i),colmax(1,i),final(:,i)); % Rescale function
end

% Create training and testing datasets

p = 0.6; % Percentage of rows to select for training; 60% in this case
rng(123,'twister'); % rng stands for random number generation; makes the results reproducible (same thing each time)
index = randsample(1:size(finalRS,1),size(finalRS,1)); % Create random number indexes for random sampling of the data
dataTraining = finalRS(index(1:(round(p*size(finalRS,1)))),:); % Create the training dataset
dataTesting = finalRS(index(round(p*size(finalRS,1)):end),:); % Create the test dataset; observations that aren't used in the training set

%% Multiple Linear Regression for Scenario 3

% Create a multiple linear regression (MLR) model using phosphate, iron, and
% light as predictors and biomass as response

rng(123,'twister') % For reproducability
Mdl_mlr = fitlm(dataTraining(:,pred),dataTraining(:,resp)); % MLR model

%% Random Forest Analysis for Scenario 3

% Create a random forest model with the same predictors and outcome as the
% MLR model (Options: predictor importance is on, allows for interactions
% between variables, creates regression trees instead of classification
% trees, displays the number of trees created in the command line every 10
% trees)

% **** This process will take several minutes ****

rng(123,'twister') % For reproducability
Mdl_rf = TreeBagger(500,dataTraining(:,pred),dataTraining(:,resp),'OOBPredictorImportance','on','PredictorSelection','interaction-curvature','Method','regression','NumPrint',10); % RF model


%% Single Layer Neural Network Ensembles for Scenario 3

clear nne tr % Clear these variables to make it easier to run this portion of script

NNEnum = 10; % Number of individual neural networks for the neural network ensemble

nne = cell(NNEnum,1); % Stands for neural network ensemble; Initializes nne cell
tr = cell(NNEnum,1); % Stands for training; Initializes tr cell

% ***This process will take several minutes***

for i = 1:NNEnum
    rng(i,'twister') % For reproducability; different random number seed for each neural network
    nne{i} = feedforwardnet([25]); % Creates framework for neural network; sets number of nodes; currently set at 25 nodes
    nne{i}.trainParam.epochs = 100000; % Sets the maximum number of training epochs; the large number helps to ensure that the neural network stops training due to validation stops instead of reaching a certain number of epochs
    [nne{i},tr{i}] = train(nne{i},dataTraining(:,pred)',dataTraining(:,resp)','useParallel','yes'); % Train the neural network
    fprintf('NN %d \n',i) % Displays completion of current neural network number in the command line
end

%% Save the NNEs for Scenario 3

close all
% save('scenario3_nne.mat','nne','tr',NNEnum)

