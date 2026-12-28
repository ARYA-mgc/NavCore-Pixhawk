function rlSummary = tuneAndTestRLSystem(plotPath)
% tuneAndTestRLSystem Multi-toolbox MATLAB verification: UAV, Sensor Fusion, SysID, Control, and RL.
%   rlSummary = tuneAndTestRLSystem(plotPath) identifies drone dynamics via System
%   Identification Toolbox (iddata/ssest), tunes outer-loop control (Control System Toolbox),
%   trains an rlPPOAgent inside UAV Toolbox scenario data, and benchmarks against
%   biased Dead Reckoning and MATLAB insfilterErrorState.

    arguments
        plotPath (1, 1) string = ""
    end

    rootDir = fileparts(fileparts(fileparts(mfilename("fullpath"))));
    addpath(fullfile(rootDir, "matlab", "src"));
    if strlength(plotPath) == 0
        plotPath = fullfile(rootDir, "results", "matlab_rl_sitl_comparison.png");
    end

    rng(7);

    % 1. Build realistic UAV Toolbox scenario with MEMS bias, vibration, and GPS outage
    simData = buildUavScenarioSim( ...
        TrajectoryType="figure8", ...
        SampleRateHz=50.0, ...
        DurationS=20.0, ...
        GpsOutageStartS=8.0, ...
        GpsOutageEndS=13.0, ...
        VibBurstStartS=10.0, ...
        VibBurstEndS=14.0, ...
        Seed=7 ...
    );

    % 2. System Identification Toolbox (iddata + ssest) + Control System Toolbox (pidtune/stepinfo)
    tId = (0:simData.dt:10.0)';
    uCmd = sin(1.5 * tId) + 0.5 * cos(3.2 * tId);
    gNom = tf(1.0, [0.25, 1.0]);
    yResp = lsim(gNom, uCmd, tId) + 0.01 * randn(size(tId));
    sysIdData = iddata(yResp, uCmd, simData.dt);
    identifiedPlant = ssest(sysIdData, 1);
    ctrlPid = pidtune(identifiedPlant, "PIDF");
    clSys = feedback(ctrlPid * identifiedPlant, 1.0);
    stepStats = stepinfo(clSys);
    fprintf("SysID + PIDtune: Fit=%.1f%% | SettlingTime=%.2fs | Overshoot=%.1f%%\n", ...
        identifiedPlant.Report.Fit.FitPercent, stepStats.SettlingTime, stepStats.Overshoot);

    % 3. Reinforcement Learning Toolbox rlFunctionEnv + rlPPOAgent on UAV Toolbox data
    obsInfo = rlNumericSpec([10, 1], LowerLimit=-5.0, UpperLimit=5.0);
    actInfo = rlNumericSpec([5, 1], LowerLimit=-1.0, UpperLimit=1.0);
    stepHandle = @(act, logged) navEnvStep(act, logged, simData);
    resetHandle = @() navEnvReset(simData);

    env = rlFunctionEnv(obsInfo, actInfo, stepHandle, resetHandle);
    validateEnvironment(env);

    agentOpts = rlPPOAgentOptions( ...
        ExperienceHorizon=64, ...
        ClipFactor=0.2, ...
        EntropyLossWeight=0.01, ...
        MiniBatchSize=32, ...
        NumEpoch=2, ...
        DiscountFactor=0.98 ...
    );
    agent = rlPPOAgent(obsInfo, actInfo, agentOpts);

    trainOpts = rlTrainingOptions( ...
        MaxEpisodes=6, ...
        MaxStepsPerEpisode=100, ...
        Verbose=false, ...
        Plots="none", ...
        ScoreAveragingWindowLength=3 ...
    );
    trainStats = train(agent, env, trainOpts);
    meanReward = mean(trainStats.EpisodeReward);
    fprintf("MATLAB RL PPO trained %d episodes, mean episode reward=%.2f\n", ...
        numel(trainStats.EpisodeReward), meanReward);

    % 4. Four-way benchmark and Simulink Simulation Data Inspector (SDI) logging
    simOut = runFourWayComparison(simData, agent);
    logToSimulationDataInspector(simOut);
    saveComparisonPlot(plotPath, simOut);

    rlSummary = struct( ...
        "sysIdFitPct", identifiedPlant.Report.Fit.FitPercent, ...
        "settlingTimeS", stepStats.SettlingTime, ...
        "overshootPct", stepStats.Overshoot, ...
        "episodesTrained", numel(trainStats.EpisodeReward), ...
        "meanEpisodeReward", meanReward, ...
        "drRmseM", simOut.drRmse, ...
        "matlabInsFilterRmseM", simOut.insFiltRmse, ...
        "baseEskfRmseM", simOut.baseRmse, ...
        "mblRlEskfRmseM", simOut.rlRmse, ...
        "identifiedPlant", identifiedPlant, ...
        "ctrlPid", ctrlPid, ...
        "rlEnv", env, ...
        "rlAgent", agent, ...
        "scenario", simData.scenario ...
    );
end

function logToSimulationDataInspector(simOut)
    try
        sdiTable = timetable( ...
            seconds(simOut.tVec'), ...
            simOut.errDr', ...
            simOut.errIns', ...
            simOut.errBase', ...
            simOut.errRl', ...
            VariableNames=["DeadReckonErr", "InsFilterErr", "BaseEskfErr", "MblRlEskfErr"] ...
        );
        Simulink.sdi.createRun("NavCore_UAV_Comparison", "vars", sdiTable);
    catch
        % SDI logging optional when Simulink SDI is unavailable
    end
end

function [obs, logged] = navEnvReset(simData)
    noiseCfg = defaultNoiseStruct();
    eskf = eskf21Init(noiseCfg);
    eskf.x(1:3) = simData.posTrue(:, 1);
    eskf.x(4:6) = simData.velTrue(:, 1);
    eskf.x(7:10) = simData.quatTrue(:, 1);
    mbl = mblRlsCompensator(struct(), "init");
    logged = struct( ...
        "k", 1, ...
        "stride", 5, ...
        "eskf", eskf, ...
        "mbl", mbl ...
    );
    obs = buildObsVector(logged.eskf, 0.0, 0.0, 0.0);
end

function [nextObs, reward, isDone, logged] = navEnvStep(action, logged, simData)
    a = min(max(double(action(:)), -1.0), 1.0);
    scales = exp(a * 0.8);
    logged.eskf.qVelScale = scales(1);
    logged.eskf.qAttScale = scales(2);
    logged.eskf.rBaroScale = scales(3);
    logged.eskf.rMagScale = scales(4);
    logged.eskf.rGpsScale = scales(5);

    nTotal = numel(simData.tVec);
    kEnd = min(logged.k + logged.stride, nTotal);
    dt = simData.dt;

    for k = (logged.k + 1):kEnd
        t = simData.tVec(k);
        vib = simData.vibProfile(k);
        vibScale = min(max(1.0 + vib * 8.0, 1.0), 10.0);
        logged.eskf.Q = logged.eskf.qBase;
        logged.eskf.Q(4:6, 4:6) = logged.eskf.qBase(4:6, 4:6) * vibScale * scales(1);
        logged.eskf.Q(7:9, 7:9) = logged.eskf.qBase(7:9, 7:9) * vibScale * scales(2);

        vPrev = logged.eskf.x(4:6);
        aIn = simData.accelAerospace(:, k);
        gIn = simData.gyroMeas(:, k);
        [logged.mbl, resCorr] = mblRlsCompensator(logged.mbl, "predict", vPrev, aIn, gIn);
        logged.eskf = eskf21Predict(logged.eskf, aIn, gIn, dt, resCorr);

        if mod(k, 2) == 0
            [logged.eskf, ~] = eskf21UpdateSensor(logged.eskf, "baro", simData.baroNed(k));
        end
        if mod(k, 3) == 0
            mVec = simData.magMeas(:, k);
            yawMeas = atan2(-mVec(2), mVec(1));
            [logged.eskf, ~] = eskf21UpdateSensor(logged.eskf, "mag", yawMeas, struct("tNow", t, "magNorm", norm(mVec)));
        end
        if simData.gpsValid(k)
            [logged.eskf, okGps] = eskf21UpdateSensor(logged.eskf, "gps", simData.gpsLla(:, k));
            if okGps
                velErr = (simData.gpsVel(:, k) - logged.eskf.x(4:6)) * 0.25;
                logged.mbl = mblRlsCompensator(logged.mbl, "update", vPrev, aIn, gIn, velErr);
            end
        end
    end

    logged.k = kEnd;
    posErr = norm(logged.eskf.x(1:3) - simData.posTrue(:, kEnd));
    reward = -0.35 * posErr - 0.02 * sum(a.^2);
    isDone = (kEnd >= nTotal);
    vibCur = simData.vibProfile(kEnd);
    nextObs = buildObsVector(logged.eskf, vibCur * 2.0, vibCur, logged.mbl.lastErrNorm);
end

function simOut = runFourWayComparison(simData, agent)
    nSteps = numel(simData.tVec);
    dt = simData.dt;
    noiseCfg = defaultNoiseStruct();

    % A. NavCore Baseline 21-State ESKF
    eskfBase = eskf21Init(noiseCfg);
    eskfBase.x(1:3) = simData.posTrue(:, 1);
    eskfBase.x(4:6) = simData.velTrue(:, 1);
    eskfBase.x(7:10) = simData.quatTrue(:, 1);

    % B. NavCore ESKF + MBL RLS + RL PPO Tuner
    eskfRl = eskf21Init(noiseCfg);
    eskfRl.x(1:3) = simData.posTrue(:, 1);
    eskfRl.x(4:6) = simData.velTrue(:, 1);
    eskfRl.x(7:10) = simData.quatTrue(:, 1);
    mbl = mblRlsCompensator(struct(), "init");

    % C. MATLAB Sensor Fusion Toolbox insfilterErrorState
    insFilt = insfilterErrorState(IMUSampleRate=simData.fs, ReferenceFrame="NED", ...
        ReferenceLocation=simData.refLla);
    insFilt.State(1:4) = simData.quatTrue(:, 1);
    insFilt.State(11:13) = simData.posTrue(:, 1);
    insFilt.State(14:16) = simData.velTrue(:, 1);

    % D. Pure Inertial Biased Dead Reckoning (no aiding)
    drPos = simData.posTrue(:, 1);
    drVel = simData.velTrue(:, 1);
    drEul = simData.eulTrue(:, 1);

    posBaseHist = zeros(3, nSteps);
    posRlHist = zeros(3, nSteps);
    posInsHist = zeros(3, nSteps);
    posDrHist = zeros(3, nSteps);
    posBaseHist(:, 1) = simData.posTrue(:, 1);
    posRlHist(:, 1) = simData.posTrue(:, 1);
    posInsHist(:, 1) = simData.posTrue(:, 1);
    posDrHist(:, 1) = simData.posTrue(:, 1);

    for k = 2:nSteps
        t = simData.tVec(k);
        aAero = simData.accelAerospace(:, k);
        aTool = simData.accelImuTool(:, k);
        gMeas = simData.gyroMeas(:, k);
        vib = simData.vibProfile(k);

        % Dead Reckoning integrating biased IMU + attitude drift
        rDr = eul2DcmLocal(drEul(1), drEul(2), drEul(3));
        aNedDr = rDr * aAero + [0.0; 0.0; 9.80665];
        drPos = drPos + drVel * dt + 0.5 * aNedDr * dt^2;
        drVel = drVel + aNedDr * dt;
        drEul = drEul + gMeas * dt;
        posDrHist(:, k) = drPos;

        % MATLAB insfilterErrorState predict + fusegps
        predict(insFilt, aTool', gMeas');
        if simData.gpsValid(k)
            fusegps(insFilt, simData.gpsLla(:, k)', 1.5, simData.gpsVel(:, k)', 0.25);
        end
        posInsHist(:, k) = insFilt.State(11:13);

        % Baseline ESKF
        eskfBase = eskf21Predict(eskfBase, aAero, gMeas, dt);
        if mod(k, 2) == 0
            [eskfBase, ~] = eskf21UpdateSensor(eskfBase, "baro", simData.baroNed(k));
        end
        if mod(k, 3) == 0
            mVec = simData.magMeas(:, k);
            [eskfBase, ~] = eskf21UpdateSensor(eskfBase, "mag", atan2(-mVec(2), mVec(1)), ...
                struct("tNow", t, "magNorm", norm(mVec)));
        end

        % RL + MBL ESKF
        obsVec = buildObsVector(eskfRl, vib * 2.0, vib, mbl.lastErrNorm);
        actCell = getAction(agent, obsVec);
        act = min(max(double(actCell{1}(:)), -1.0), 1.0);
        scales = exp(act * 0.8);
        vibScale = min(max(1.0 + vib * 8.0, 1.0), 10.0);
        eskfRl.Q = eskfRl.qBase;
        eskfRl.Q(4:6, 4:6) = eskfRl.qBase(4:6, 4:6) * vibScale * scales(1);
        eskfRl.Q(7:9, 7:9) = eskfRl.qBase(7:9, 7:9) * vibScale * scales(2);
        eskfRl.rBaroScale = scales(3);
        eskfRl.rMagScale = scales(4);
        eskfRl.rGpsScale = scales(5);

        vPrev = eskfRl.x(4:6);
        [mbl, resCorr] = mblRlsCompensator(mbl, "predict", vPrev, aAero, gMeas);
        eskfRl = eskf21Predict(eskfRl, aAero, gMeas, dt, resCorr);
        if mod(k, 2) == 0
            [eskfRl, ~] = eskf21UpdateSensor(eskfRl, "baro", simData.baroNed(k));
        end
        if mod(k, 3) == 0
            mVec = simData.magMeas(:, k);
            [eskfRl, ~] = eskf21UpdateSensor(eskfRl, "mag", atan2(-mVec(2), mVec(1)), ...
                struct("tNow", t, "magNorm", norm(mVec)));
        end

        if simData.gpsValid(k)
            [eskfBase, ~] = eskf21UpdateSensor(eskfBase, "gps", simData.gpsLla(:, k));
            [eskfRl, okGps] = eskf21UpdateSensor(eskfRl, "gps", simData.gpsLla(:, k));
            if okGps
                velErr = (simData.gpsVel(:, k) - eskfRl.x(4:6)) * 0.25;
                mbl = mblRlsCompensator(mbl, "update", vPrev, aAero, gMeas, velErr);
            end
        end

        posBaseHist(:, k) = eskfBase.x(1:3);
        posRlHist(:, k) = eskfRl.x(1:3);
    end

    errDr = vecnorm(posDrHist - simData.posTrue, 2, 1);
    errIns = vecnorm(posInsHist - simData.posTrue, 2, 1);
    errBase = vecnorm(posBaseHist - simData.posTrue, 2, 1);
    errRl = vecnorm(posRlHist - simData.posTrue, 2, 1);

    simOut = struct( ...
        "tVec", simData.tVec, ...
        "posTrue", simData.posTrue, ...
        "posIns", posInsHist, ...
        "posBase", posBaseHist, ...
        "posRl", posRlHist, ...
        "errDr", errDr, ...
        "errIns", errIns, ...
        "errBase", errBase, ...
        "errRl", errRl, ...
        "drRmse", sqrt(mean(errDr.^2)), ...
        "insFiltRmse", sqrt(mean(errIns.^2)), ...
        "baseRmse", sqrt(mean(errBase.^2)), ...
        "rlRmse", sqrt(mean(errRl.^2)) ...
    );
end

function noiseCfg = defaultNoiseStruct()
    noiseCfg = struct( ...
        "accelStd", 0.05, "accelBiasStd", 0.02, "accelBiasTau", 300.0, ...
        "gyroStd", 0.005, "gyroBiasStd", 0.001, "gyroBiasTau", 300.0, ...
        "baroStd", 0.30, "magStd", 0.02, "gpsPosStd", 1.50, "flowStd", 0.25 ...
    );
end

function obs = buildObsVector(eskf, vibLevel, accelVar, mblErr)
    pMat = eskf.U' * eskf.U;
    obs = [ ...
        vibLevel / 5.0; ...
        min(accelVar, 5.0) / 2.0; ...
        min(norm(eskf.x(14:16)), 0.1) * 10.0; ...
        log1p(max(trace(pMat(1:3, 1:3)), 0.0)) / 5.0; ...
        log1p(max(trace(pMat(4:6, 4:6)), 0.0)) / 4.0; ...
        log1p(max(trace(pMat(7:9, 7:9)), 0.0)) * 2.0; ...
        min(eskf.nisEma.baro, 15.0) / 5.0; ...
        min(eskf.nisEma.mag, 15.0) / 5.0; ...
        min(eskf.nisEma.gps, 15.0) / 5.0; ...
        min(mblErr, 5.0) / 2.0 ...
    ];
    obs = min(max(obs, -5.0), 5.0);
end

function saveComparisonPlot(plotPath, simOut)
    outDir = fileparts(plotPath);
    if ~isfolder(outDir)
        mkdir(outDir);
    end
    fig = figure(Visible="off", Position=[100, 100, 1100, 430]);
    subplot(1, 2, 1);
    plot(simOut.posTrue(2, :), simOut.posTrue(1, :), "k-", LineWidth=1.8);
    hold on;
    plot(simOut.posIns(2, :), simOut.posIns(1, :), "g:", LineWidth=1.4);
    plot(simOut.posBase(2, :), simOut.posBase(1, :), "r--", LineWidth=1.2);
    plot(simOut.posRl(2, :), simOut.posRl(1, :), "b-", LineWidth=1.4);
    grid on;
    xlabel("East (m)");
    ylabel("North (m)");
    title("UAV Toolbox SITL: GPS Outage + Vibration");
    legend("Truth", "MATLAB insfilterErrorState", "Base ESKF21", "ESKF21+MBL+RL", Location="best");

    subplot(1, 2, 2);
    plot(simOut.tVec, simOut.errIns, "g:", LineWidth=1.4);
    hold on;
    plot(simOut.tVec, simOut.errBase, "r--", LineWidth=1.2);
    plot(simOut.tVec, simOut.errRl, "b-", LineWidth=1.4);
    grid on;
    xlabel("Time (s)");
    ylabel("3D Position Error (m)");
    title(sprintf("RMSE: DR=%.1fm | insFilt=%.2fm | Base=%.2fm | MBL+RL=%.2fm", ...
        simOut.drRmse, simOut.insFiltRmse, simOut.baseRmse, simOut.rlRmse));
    legend("insfilterErrorState", "Base ESKF21", "ESKF21+MBL+RL", Location="best");

    saveas(fig, plotPath);
    close(fig);
end

function rMat = eul2DcmLocal(r, p, y)
    cr = cos(r); sr = sin(r);
    cp = cos(p); sp = sin(p);
    cy = cos(y); sy = sin(y);
    rMat = [ ...
        cp*cy, sr*sp*cy - cr*sy, cr*sp*cy + sr*sy; ...
        cp*sy, sr*sp*sy + cr*cy, cr*sp*sy - sr*cy; ...
        -sp, sr*cp, cr*cp ...
    ];
end
