function tunedCfg = tuneNavCoreParameters(outputYamlPath, plotPath)
% tuneNavCoreParameters Optimize 21-state ESKF parameters on UAV Toolbox scenario data.
%   tunedCfg = tuneNavCoreParameters(outputYamlPath, plotPath) uses Navigation Toolbox
%   allanvar for IMU noise characterization, UAV Toolbox uavScenario for trajectory
%   and sensor generation, and Optimization Toolbox fmincon for Q/R tuning.

    arguments
        outputYamlPath (1, 1) string = ""
        plotPath (1, 1) string = ""
    end

    rootDir = fileparts(fileparts(fileparts(mfilename("fullpath"))));
    addpath(fullfile(rootDir, "matlab", "src"));
    if strlength(outputYamlPath) == 0
        outputYamlPath = fullfile(rootDir, "config", "noise_params_tuned.yaml");
    end
    if strlength(plotPath) == 0
        plotPath = fullfile(rootDir, "results", "matlab_tuning_report.png");
    end

    rng(42);
    fs = 50.0;

    % 1. Stationary Allan variance characterization using Navigation Toolbox allanvar
    imuStatic = imuSensor("accel-gyro-mag", SampleRate=fs, ReferenceFrame="NED");
    imuStatic.Accelerometer.NoiseDensity = 0.006;
    imuStatic.Accelerometer.BiasInstability = 0.015;
    nStat = 2500;
    statAcc = zeros(nStat, 3);
    for k = 1:nStat
        [aS, ~, ~] = imuStatic([0, 0, 0], [0, 0, 0], quaternion(1, 0, 0, 0));
        statAcc(k, :) = aS;
    end
    [avar, taus] = allanvar(statAcc(:, 1), "octave", fs);
    adev = sqrt(avar);
    [~, idxMin] = min(adev);
    estBiasInst = adev(idxMin) * 0.664;
    fprintf("MATLAB allanvar min ADEV=%.5f m/s^2 at tau=%.2fs (bias inst=%.5f)\n", ...
        adev(idxMin), taus(idxMin), estBiasInst);

    % 2. Build UAV Toolbox scenario dataset
    simData = buildUavScenarioSim( ...
        TrajectoryType="figure8", ...
        SampleRateHz=fs, ...
        DurationS=20.0, ...
        GpsOutageStartS=8.0, ...
        GpsOutageEndS=12.0, ...
        VibBurstStartS=11.0, ...
        VibBurstEndS=14.0, ...
        Seed=42 ...
    );

    baseParams = [0.05, 0.005, 0.30, 0.02, 1.0];
    baseMetrics = evalFilterObjective(baseParams, simData, true);

    lb = [0.015, 0.001, 0.08, 0.005, 0.35];
    ub = [0.250, 0.030, 1.20, 0.120, 4.00];
    opts = optimoptions("fmincon", ...
        Algorithm="sqp", ...
        Display="off", ...
        MaxIterations=25, ...
        MaxFunctionEvaluations=120);

    objFn = @(p) evalFilterObjective(p, simData, false);
    [optParams, optCost] = fmincon(objFn, baseParams, [], [], [], [], lb, ub, [], opts);
    optMetrics = evalFilterObjective(optParams, simData, true);

    fprintf("UAV Toolbox ESKF Tuning | Base RMSE=%.3f m | Tuned RMSE=%.3f m | OptCost=%.4f\n", ...
        baseMetrics.posRmse, optMetrics.posRmse, optCost);

    tunedCfg = struct( ...
        "accelStd", optParams(1), ...
        "accelBiasStd", max(0.005, min(0.08, estBiasInst)), ...
        "accelBiasTau", 300.0, ...
        "gyroStd", optParams(2), ...
        "gyroBiasStd", 0.001, ...
        "gyroBiasTau", 300.0, ...
        "baroStd", optParams(3), ...
        "magStd", optParams(4), ...
        "gpsPosStd", 1.50, ...
        "flowStd", 0.25, ...
        "qVelScale", optParams(5) ...
    );

    writeTunedYaml(outputYamlPath, tunedCfg);
    saveTuningPlot(plotPath, simData, baseMetrics, optMetrics, taus, adev);
end

function out = evalFilterObjective(p, simData, returnStruct)
    noiseCfg = struct( ...
        "accelStd", p(1), ...
        "accelBiasStd", 0.02, ...
        "accelBiasTau", 300.0, ...
        "gyroStd", p(2), ...
        "gyroBiasStd", 0.001, ...
        "gyroBiasTau", 300.0, ...
        "baroStd", p(3), ...
        "magStd", p(4), ...
        "gpsPosStd", 1.50, ...
        "flowStd", 0.25 ...
    );

    eskf = eskf21Init(noiseCfg);
    eskf.x(1:3) = simData.posTrue(:, 1);
    eskf.x(4:6) = simData.velTrue(:, 1);
    eskf.x(7:10) = simData.quatTrue(:, 1);
    eskf.qVelScale = p(5);
    eskf.Q(4:6, 4:6) = eskf.qBase(4:6, 4:6) * p(5);

    mbl = mblRlsCompensator(struct(), "init");
    nSteps = numel(simData.tVec);
    dt = simData.dt;
    posEst = zeros(3, nSteps);
    posEst(:, 1) = eskf.x(1:3);
    neesSum = 0.0;
    lastGpsT = 0.0;

    for k = 2:nSteps
        t = simData.tVec(k);
        vPrev = eskf.x(4:6);
        aIn = simData.accelAerospace(:, k);
        gIn = simData.gyroMeas(:, k);
        [mbl, resCorr] = mblRlsCompensator(mbl, "predict", vPrev, aIn, gIn);
        eskf = eskf21Predict(eskf, aIn, gIn, dt, resCorr);

        if mod(k, 2) == 0
            [eskf, ~] = eskf21UpdateSensor(eskf, "baro", simData.baroNed(k));
        end
        if mod(k, 3) == 0
            mVec = simData.magMeas(:, k);
            yawMeas = atan2(-mVec(2), mVec(1));
            [eskf, ~] = eskf21UpdateSensor(eskf, "mag", yawMeas, struct("tNow", t, "magNorm", norm(mVec)));
        end
        if simData.gpsValid(k)
            [eskf, okGps] = eskf21UpdateSensor(eskf, "gps", simData.gpsLla(:, k), struct("hdop", 1.0));
            if okGps && (t - lastGpsT) > 0.05
                dtG = t - lastGpsT;
                velDeltaRes = (simData.gpsVel(:, k) - eskf.x(4:6)) / max(dtG, 0.1);
                mbl = mblRlsCompensator(mbl, "update", vPrev, aIn, gIn, velDeltaRes * 0.2);
                lastGpsT = t;
            end
        end

        posEst(:, k) = eskf.x(1:3);
        pMat = eskf.U' * eskf.U;
        dx = simData.posTrue(:, k) - eskf.x(1:3);
        neesSum = neesSum + double(dx' * ((pMat(1:3, 1:3) + eye(3) * 1.0e-6) \ dx));
    end

    errs = vecnorm(posEst - simData.posTrue, 2, 1);
    posRmse = sqrt(mean(errs.^2));
    meanNees = neesSum / max(nSteps - 1, 1);
    cost = posRmse + 0.05 * abs(log(max(meanNees, 0.1) / 3.0));

    if returnStruct
        out = struct("posEst", posEst, "errs", errs, "posRmse", posRmse, "meanNees", meanNees, "cost", cost);
    else
        out = cost;
    end
end

function writeTunedYaml(yamlPath, cfg)
    outDir = fileparts(yamlPath);
    if ~isfolder(outDir)
        mkdir(outDir);
    end
    fid = fopen(yamlPath, "w");
    fprintf(fid, "# Auto-tuned sensor noise parameters from UAV Toolbox + fmincon\n\n");
    fprintf(fid, "imu:\n");
    fprintf(fid, "  accel_std: %.6f\n", cfg.accelStd);
    fprintf(fid, "  accel_bias_std: %.6f\n", cfg.accelBiasStd);
    fprintf(fid, "  accel_bias_tau: %.1f\n", cfg.accelBiasTau);
    fprintf(fid, "  accel_bias_limit: 2.0\n");
    fprintf(fid, "  gyro_std: %.6f\n", cfg.gyroStd);
    fprintf(fid, "  gyro_bias_std: %.6f\n", cfg.gyroBiasStd);
    fprintf(fid, "  gyro_bias_tau: %.1f\n", cfg.gyroBiasTau);
    fprintf(fid, "  gyro_bias_limit: 0.1\n\n");
    fprintf(fid, "baro:\n");
    fprintf(fid, "  std: %.6f\n\n", cfg.baroStd);
    fprintf(fid, "mag:\n");
    fprintf(fid, "  std: %.6f\n\n", cfg.magStd);
    fprintf(fid, "gps:\n");
    fprintf(fid, "  pos_std: %.6f\n", cfg.gpsPosStd);
    fprintf(fid, "  vel_std: 0.10\n\n");
    fprintf(fid, "flow:\n");
    fprintf(fid, "  std: %.6f\n", cfg.flowStd);
    fclose(fid);
end

function saveTuningPlot(plotPath, simData, baseM, optM, taus, adev)
    outDir = fileparts(plotPath);
    if ~isfolder(outDir)
        mkdir(outDir);
    end
    fig = figure(Visible="off", Position=[100, 100, 1250, 400]);

    subplot(1, 3, 1);
    plot(simData.posTrue(2, :), simData.posTrue(1, :), "k-", LineWidth=1.8);
    hold on;
    plot(baseM.posEst(2, :), baseM.posEst(1, :), "r--", LineWidth=1.2);
    plot(optM.posEst(2, :), optM.posEst(1, :), "b-", LineWidth=1.4);
    grid on;
    xlabel("East (m)");
    ylabel("North (m)");
    title("UAV Toolbox Scenario Trajectory");
    legend("Truth", "Baseline ESKF", "Tuned ESKF+MBL", Location="best");

    subplot(1, 3, 2);
    plot(simData.tVec, baseM.errs, "r--", LineWidth=1.2);
    hold on;
    plot(simData.tVec, optM.errs, "b-", LineWidth=1.4);
    grid on;
    xlabel("Time (s)");
    ylabel("3D Error (m)");
    title(sprintf("RMSE: Base=%.2fm -> Tuned=%.2fm", baseM.posRmse, optM.posRmse));
    legend("Baseline", "Tuned", Location="best");

    subplot(1, 3, 3);
    loglog(taus, adev, "m-o", LineWidth=1.3, MarkerSize=4);
    grid on;
    xlabel("Cluster Time tau (s)");
    ylabel("Allan Deviation (m/s^2)");
    title("IMU Allan Deviation (allanvar)");

    saveas(fig, plotPath);
    close(fig);
end
