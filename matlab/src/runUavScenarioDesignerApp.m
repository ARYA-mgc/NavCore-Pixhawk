function appReport = runUavScenarioDesignerApp(opts)
% runUavScenarioDesignerApp Build, simulate, and evaluate NavCore inside UAV Scenario Designer.
%   appReport = runUavScenarioDesignerApp(opts) exports NavCore's UAV Toolbox scenario
%   to UAV Scenario Designer's DataModel, saves a native openable session (.mat),
%   executes ScenarioExportHandler + SimulatorSpecification simulation records, reads the
%   app-simulated platform and GPS/INS sensors, evaluates 21-state ESKF + MBL + RL,
%   and writes telemetry, plots, and summary JSON.

    arguments
        opts.TrajectoryType (1, 1) string = "figure8"
        opts.SampleRateHz (1, 1) double = 50.0
        opts.DurationS (1, 1) double = 20.0
        opts.OpenApp (1, 1) logical = false
        opts.AutoSimulateApp (1, 1) logical = false
        opts.PlotPath (1, 1) string = ""
        opts.SummaryPath (1, 1) string = ""
        opts.SessionPath (1, 1) string = ""
        opts.Seed (1, 1) double = 7
    end

    rootDir = fileparts(fileparts(fileparts(mfilename("fullpath"))));
    addpath(fullfile(rootDir, "matlab", "src"));
    addpath(fullfile(rootDir, "matlab", "tuning"));

    if strlength(opts.PlotPath) == 0
        opts.PlotPath = fullfile(rootDir, "results", "uav_scenario_designer_output.png");
    end
    if strlength(opts.SummaryPath) == 0
        opts.SummaryPath = fullfile(rootDir, "results", "uav_scenario_app_summary.json");
    end
    if strlength(opts.SessionPath) == 0
        opts.SessionPath = fullfile(rootDir, "matlab", "navcore_uav_session.mat");
    end

    rng(opts.Seed);
    outageStartS = 0.40 * opts.DurationS;
    outageEndS = 0.65 * opts.DurationS;
    vibStartS = 0.50 * opts.DurationS;
    vibEndS = 0.70 * opts.DurationS;

    % 1. Construct un-advanced UAV Toolbox design scenario with arena obstacles and sensors
    simData = buildUavScenarioSim( ...
        TrajectoryType=opts.TrajectoryType, ...
        SampleRateHz=opts.SampleRateHz, ...
        DurationS=opts.DurationS, ...
        GpsOutageStartS=outageStartS, ...
        GpsOutageEndS=outageEndS, ...
        VibBurstStartS=vibStartS, ...
        VibBurstEndS=vibEndS, ...
        Seed=opts.Seed ...
    );
    designScenario = simData.designScenario;

    % 2. Load into UAV Scenario Designer DataModel and save native SessionData (.mat)
    dmodel = uav.scenarioapp.internal.model.DataModel;
    dmodel.loadScenarioData(designScenario);

    nPlatforms = numel(dmodel.PlatformSpecifications);
    nSensors = numel(dmodel.SensorSpecifications);
    nPolygons = numel(dmodel.PolygonSpecifications);
    nCylinders = numel(dmodel.CylinderSpecifications);
    refLocation = [ ...
        dmodel.SceneData.GeoOrigin(1), ...
        dmodel.SceneData.GeoOrigin(2), ...
        dmodel.SceneData.GeoOrigin(3) ...
    ];

    sessionStruct = struct("data", dmodel.getSessionData(), "tag", char("default"));
    save(opts.SessionPath, "-fromstruct", sessionStruct);

    % 3. Run ScenarioExportHandler + SimulatorSpecification simulation loop (app engine)
    exportHandler = uav.scenarioapp.internal.utility.ScenarioExportHandler;
    exportHandler.convertAppToScenario(dmodel);
    assert(exportHandler.SuccesfulTranslation, "ScenarioExportHandler failed to convert DataModel.");

    simSpec = dmodel.SimulatorSpecification;
    simSpec.StopTimeMax = max(opts.DurationS, 10.0 / opts.SampleRateHz);
    simSpec.SimulationObject = exportHandler.ScenarioObj;
    simObj = simSpec.SimulationObject;
    setup(simObj);

    % Log initial frame at t = 0
    simSpec.logRecordEntry(simSpec.generateRecordEntry());

    platObj = simObj.Platforms(1);
    gpsSensorObj = findAppSensor(platObj, "GPS", "gpsSensor");
    insSensorObj = findAppSensor(platObj, "INS", "insSensor");
    imuModel = createAppImuModel(opts.SampleRateHz);

    maxSteps = round(opts.DurationS * opts.SampleRateHz) + 5;
    tLog = zeros(1, maxSteps);
    enuAppTrue = zeros(3, maxSteps);
    nedAppTrue = zeros(3, maxSteps);
    velAppTrue = zeros(3, maxSteps);
    quatAppTrue = zeros(4, maxSteps);
    eulAppTrue = zeros(3, maxSteps);
    accelAerospace = zeros(3, maxSteps);
    gyroMeas = zeros(3, maxSteps);
    magMeas = zeros(3, maxSteps);
    baroNed = zeros(1, maxSteps);
    vibProfile = zeros(1, maxSteps);
    appGpsLla = nan(3, maxSteps);
    appGpsVel = nan(3, maxSteps);
    appGpsValid = false(1, maxSteps);
    gpsFixCount = 0;
    insUpdateCount = 0;

    stepIdx = 1;
    tLog(stepIdx) = simObj.CurrentTime;
    rec0 = simSpec.Record(end);
    enuAppTrue(:, stepIdx) = rec0.ENUBodyTransforms(1:3, 4, 1);
    mot0 = read(platObj);
    [nedAppTrue(:, stepIdx), velAppTrue(:, stepIdx), quatAppTrue(:, stepIdx), ...
        eulAppTrue(:, stepIdx), accelAerospace(:, stepIdx), gyroMeas(:, stepIdx), ...
        magMeas(:, stepIdx), baroNed(stepIdx), vibProfile(stepIdx)] = ...
        sampleAppStepSensors(mot0, tLog(stepIdx), imuModel, vibStartS, vibEndS);

    [gpsOk0, lla0, gVel0] = readGpsIfUpdated(gpsSensorObj, tLog(stepIdx), outageStartS, outageEndS);
    if gpsOk0
        appGpsLla(:, stepIdx) = lla0;
        appGpsVel(:, stepIdx) = gVel0;
        appGpsValid(stepIdx) = true;
        gpsFixCount = gpsFixCount + 1;
    end
    if readInsIfUpdated(insSensorObj)
        insUpdateCount = insUpdateCount + 1;
    end

    while simObj.CurrentTime < opts.DurationS - 1.0e-9 && advance(simObj)
        updateSensors(simObj);
        entry = simSpec.generateRecordEntry();
        simSpec.logRecordEntry(entry);

        stepIdx = stepIdx + 1;
        tNow = entry.SimulationTime;
        tLog(stepIdx) = tNow;
        enuAppTrue(:, stepIdx) = entry.ENUBodyTransforms(1:3, 4, 1);

        mot = read(platObj);
        [nedAppTrue(:, stepIdx), velAppTrue(:, stepIdx), quatAppTrue(:, stepIdx), ...
            eulAppTrue(:, stepIdx), accelAerospace(:, stepIdx), gyroMeas(:, stepIdx), ...
            magMeas(:, stepIdx), baroNed(stepIdx), vibProfile(stepIdx)] = ...
            sampleAppStepSensors(mot, tNow, imuModel, vibStartS, vibEndS);

        [gpsOk, lla, gVel] = readGpsIfUpdated(gpsSensorObj, tNow, outageStartS, outageEndS);
        if gpsOk
            appGpsLla(:, stepIdx) = lla;
            appGpsVel(:, stepIdx) = gVel;
            appGpsValid(stepIdx) = true;
            gpsFixCount = gpsFixCount + 1;
        end
        if readInsIfUpdated(insSensorObj)
            insUpdateCount = insUpdateCount + 1;
        end
    end

    tLog = tLog(1:stepIdx);
    enuAppTrue = enuAppTrue(:, 1:stepIdx);
    nedAppTrue = nedAppTrue(:, 1:stepIdx);
    velAppTrue = velAppTrue(:, 1:stepIdx);
    quatAppTrue = quatAppTrue(:, 1:stepIdx);
    eulAppTrue = eulAppTrue(:, 1:stepIdx);
    accelAerospace = accelAerospace(:, 1:stepIdx);
    gyroMeas = gyroMeas(:, 1:stepIdx);
    magMeas = magMeas(:, 1:stepIdx);
    baroNed = baroNed(1:stepIdx);
    vibProfile = vibProfile(1:stepIdx);
    appGpsLla = appGpsLla(:, 1:stepIdx);
    appGpsVel = appGpsVel(:, 1:stepIdx);
    appGpsValid = appGpsValid(1:stepIdx);
    numRecords = numel(simSpec.Record);

    % 4. Run Dead Reckon, Baseline ESKF21, and ESKF21+MBL+RL on the app-simulated stream
    appStream = struct( ...
        "dt", 1.0 / opts.SampleRateHz, ...
        "refLla", refLocation, ...
        "tVec", tLog, ...
        "posTrue", nedAppTrue, ...
        "velTrue", velAppTrue, ...
        "quatTrue", quatAppTrue, ...
        "eulTrue", eulAppTrue, ...
        "accelAerospace", accelAerospace, ...
        "gyroMeas", gyroMeas, ...
        "magMeas", magMeas, ...
        "baroNed", baroNed, ...
        "vibProfile", vibProfile, ...
        "gpsLla", appGpsLla, ...
        "gpsVel", appGpsVel, ...
        "gpsValid", appGpsValid ...
    );

    rlAgent = loadRlAgentIfAvailable(rootDir);
    evalOut = evaluateFiltersOnAppScenario(appStream, rlAgent);

    enuRl = [evalOut.posRl(2, :); evalOut.posRl(1, :); -evalOut.posRl(3, :)];
    enuDr = [evalOut.posDr(2, :); evalOut.posDr(1, :); -evalOut.posDr(3, :)];

    saveAppOutputFigure( ...
        opts.PlotPath, dmodel, enuAppTrue, enuRl, enuDr, ...
        appGpsLla, refLocation, evalOut, outageStartS, outageEndS ...
    );

    driftReductionPct = 100.0 * (1.0 - evalOut.rlRmse / max(evalOut.drRmse, 1.0e-6));
    maxSpeedMs = max(vecnorm(velAppTrue, 2, 1));
    maxAltM = max(enuAppTrue(3, :));

    appReport = struct( ...
        "trajectoryType", opts.TrajectoryType, ...
        "sampleRateHz", opts.SampleRateHz, ...
        "durationS", opts.DurationS, ...
        "finalSimTimeS", tLog(end), ...
        "numRecords", numRecords, ...
        "platformsLoaded", nPlatforms, ...
        "sensorsLoaded", nSensors, ...
        "sceneObjectsLoaded", nPolygons + nCylinders, ...
        "gpsFixCount", gpsFixCount, ...
        "insUpdateCount", insUpdateCount, ...
        "gpsOutageWindowS", [outageStartS, outageEndS], ...
        "maxSpeedMs", maxSpeedMs, ...
        "maxAltitudeM", maxAltM, ...
        "drRmseM", evalOut.drRmse, ...
        "baseEskfRmseM", evalOut.baseRmse, ...
        "eskfMblRlRmseM", evalOut.rlRmse, ...
        "driftReductionPct", driftReductionPct, ...
        "sessionPath", opts.SessionPath, ...
        "plotPath", opts.PlotPath, ...
        "summaryPath", opts.SummaryPath ...
    );

    saveSummaryJson(opts.SummaryPath, appReport);
    fprintf("UAV Scenario Designer App Sim: Records=%d FinalT=%.2fs GPSFixes=%d INS=%d Objs=%d\n", ...
        numRecords, tLog(end), gpsFixCount, insUpdateCount, nPolygons + nCylinders);
    fprintf("  DR RMSE=%.3fm | Base ESKF21 RMSE=%.3fm | ESKF21+MBL+RL RMSE=%.3fm (%.2f%% reduction)\n", ...
        evalOut.drRmse, evalOut.baseRmse, evalOut.rlRmse, driftReductionPct);

    % 5. Interactive UAV Scenario Designer UI launch when running in desktop session
    if opts.OpenApp
        app = uav.scenarioapp.internal.UAVScenarioDesigner;
        app.AppController.Messenger.openFileTopLayer(char(opts.SessionPath));
        drawnow;
        if opts.AutoSimulateApp
            app.AppController.PreSimulationController.onStartSimulationPressed();
            liveSpec = app.AppController.DataModel.SimulatorSpecification;
            togglePlay(liveSpec);
        end
    end
end

function sens = findAppSensor(platObj, shortName, modelClass)
    sens = [];
    for k = 1:numel(platObj.Sensors)
        s = platObj.Sensors(k);
        sName = string(s.Name);
        if strcmp(sName, shortName) || endsWith(sName, "/" + shortName) || isa(s.SensorModel, modelClass)
            sens = s;
            return
        end
    end
end

function imuModel = createAppImuModel(fs)
    imuModel = imuSensor("accel-gyro-mag", SampleRate=fs, ReferenceFrame="NED");
    imuModel.Accelerometer.MeasurementRange = 16.0 * 9.81;
    imuModel.Accelerometer.NoiseDensity = 0.005;
    imuModel.Accelerometer.BiasInstability = 0.015;
    imuModel.Accelerometer.ConstantBias = [0.06, -0.05, 0.04];
    imuModel.Gyroscope.MeasurementRange = deg2rad(2000.0);
    imuModel.Gyroscope.NoiseDensity = 0.0007;
    imuModel.Gyroscope.BiasInstability = 0.0015;
    imuModel.Gyroscope.ConstantBias = [0.004, -0.003, 0.005];
    imuModel.Magnetometer.NoiseDensity = 0.15;
end

function [pos, vel, qCol, eul, aAero, gNoisy, magVec, baroZ, vibExtra] = ...
    sampleAppStepSensors(mot, tNow, imuModel, vibStartS, vibEndS)
    pos = mot(1:3)';
    vel = mot(4:6)';
    acc = mot(7:9);
    qRow = mot(10:13);
    qCol = qRow';
    angVel = mot(14:16);
    eul = quatToEulLocal(qCol);

    [aImu, gImu, mImu] = imuModel(acc, angVel, quaternion(qRow));
    vibExtra = 0.0;
    if tNow >= vibStartS && tNow <= vibEndS
        vibExtra = 0.35;
    end
    aImuNoisy = aImu' + vibExtra * randn(3, 1);
    gNoisy = gImu' + 0.02 * vibExtra * randn(3, 1);
    aAero = -aImuNoisy;
    magVec = mImu' / max(norm(mImu), 1.0e-6) * 0.5;
    baroZ = pos(3) + 0.20 * randn();
end

function [ok, llaCol, velCol] = readGpsIfUpdated(gpsSensorObj, tNow, outStart, outEnd)
    ok = false;
    llaCol = zeros(3, 1);
    velCol = zeros(3, 1);
    if isempty(gpsSensorObj)
        return
    end
    [isUpd, ~, lla, gVel] = read(gpsSensorObj);
    if isUpd && ~(tNow >= outStart && tNow <= outEnd)
        ok = true;
        llaCol = lla';
        velCol = gVel';
    end
end

function ok = readInsIfUpdated(insSensorObj)
    ok = false;
    if ~isempty(insSensorObj)
        [isUpd, ~] = read(insSensorObj);
        ok = isUpd;
    end
end

function rlAgent = loadRlAgentIfAvailable(rootDir)
    rlAgent = [];
    matPath = fullfile(rootDir, "matlab", "navcore_prebuilt_workspace.mat");
    if isfile(matPath)
        info = who("-file", matPath);
        if any(strcmp(info, "navcoreAgent"))
            loaded = load(matPath, "navcoreAgent");
            rlAgent = loaded.navcoreAgent;
        end
    end
end

function evalOut = evaluateFiltersOnAppScenario(appStream, rlAgent)
    nSteps = numel(appStream.tVec);
    dt = appStream.dt;
    refLla = appStream.refLla;
    nedTrue = appStream.posTrue;

    noiseCfg = struct( ...
        "accelStd", 0.05, "accelBiasStd", 0.02, "accelBiasTau", 300.0, ...
        "gyroStd", 0.005, "gyroBiasStd", 0.001, "gyroBiasTau", 300.0, ...
        "baroStd", 0.30, "magStd", 0.02, "gpsPosStd", 1.50, "flowStd", 0.25 ...
    );
    originStruct = struct("isSet", true, "lat", refLla(1), "lon", refLla(2), "alt", refLla(3));

    eskfBase = eskf21Init(noiseCfg);
    eskfBase.gpsOrigin = originStruct;
    eskfBase.x(1:3) = nedTrue(:, 1);
    eskfBase.x(4:6) = appStream.velTrue(:, 1);
    eskfBase.x(7:10) = appStream.quatTrue(:, 1);

    eskfRl = eskf21Init(noiseCfg);
    eskfRl.gpsOrigin = originStruct;
    eskfRl.x(1:3) = nedTrue(:, 1);
    eskfRl.x(4:6) = appStream.velTrue(:, 1);
    eskfRl.x(7:10) = appStream.quatTrue(:, 1);
    mbl = mblRlsCompensator(struct(), "init");

    drPos = nedTrue(:, 1);
    drVel = appStream.velTrue(:, 1);
    drEul = appStream.eulTrue(:, 1);

    posDr = zeros(3, nSteps);
    posBase = zeros(3, nSteps);
    posRl = zeros(3, nSteps);
    posDr(:, 1) = nedTrue(:, 1);
    posBase(:, 1) = nedTrue(:, 1);
    posRl(:, 1) = nedTrue(:, 1);

    for k = 2:nSteps
        t = appStream.tVec(k);
        aAero = appStream.accelAerospace(:, k);
        gMeas = appStream.gyroMeas(:, k);
        vib = appStream.vibProfile(k);

        rDr = eul2DcmLocal(drEul(1), drEul(2), drEul(3));
        aNedDr = rDr * aAero + [0.0; 0.0; 9.80665];
        drPos = drPos + drVel * dt + 0.5 * aNedDr * dt^2;
        drVel = drVel + aNedDr * dt;
        drEul = drEul + gMeas * dt;
        posDr(:, k) = drPos;

        eskfBase = eskf21Predict(eskfBase, aAero, gMeas, dt);
        if mod(k, 2) == 0
            [eskfBase, ~] = eskf21UpdateSensor(eskfBase, "baro", appStream.baroNed(k));
        end
        if mod(k, 3) == 0
            mVec = appStream.magMeas(:, k);
            [eskfBase, ~] = eskf21UpdateSensor(eskfBase, "mag", atan2(-mVec(2), mVec(1)), ...
                struct("tNow", t, "magNorm", norm(mVec)));
        end

        if ~isempty(rlAgent)
            obsVec = buildObsVec(eskfRl, vib * 2.0, vib, mbl.lastErrNorm);
            actCell = getAction(rlAgent, obsVec);
            act = min(max(double(actCell{1}(:)), -1.0), 1.0);
        else
            act = [min(vib * 2.0, 0.8); min(vib * 1.5, 0.6); 0.0; 0.0; 0.0];
        end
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
            [eskfRl, ~] = eskf21UpdateSensor(eskfRl, "baro", appStream.baroNed(k));
        end
        if mod(k, 3) == 0
            mVec = appStream.magMeas(:, k);
            [eskfRl, ~] = eskf21UpdateSensor(eskfRl, "mag", atan2(-mVec(2), mVec(1)), ...
                struct("tNow", t, "magNorm", norm(mVec)));
        end

        if appStream.gpsValid(k) && ~any(isnan(appStream.gpsLla(:, k)))
            [eskfBase, ~] = eskf21UpdateSensor(eskfBase, "gps", appStream.gpsLla(:, k));
            [eskfRl, okGps] = eskf21UpdateSensor(eskfRl, "gps", appStream.gpsLla(:, k));
            if okGps
                velErr = (appStream.gpsVel(:, k) - eskfRl.x(4:6)) * 0.25;
                mbl = mblRlsCompensator(mbl, "update", vPrev, aAero, gMeas, velErr);
            end
        end

        posBase(:, k) = eskfBase.x(1:3);
        posRl(:, k) = eskfRl.x(1:3);
    end

    errDr = vecnorm(posDr - nedTrue, 2, 1);
    errBase = vecnorm(posBase - nedTrue, 2, 1);
    errRl = vecnorm(posRl - nedTrue, 2, 1);

    evalOut = struct( ...
        "tVec", appStream.tVec, ...
        "posDr", posDr, ...
        "posBase", posBase, ...
        "posRl", posRl, ...
        "errDr", errDr, ...
        "errBase", errBase, ...
        "errRl", errRl, ...
        "drRmse", sqrt(mean(errDr.^2)), ...
        "baseRmse", sqrt(mean(errBase.^2)), ...
        "rlRmse", sqrt(mean(errRl.^2)) ...
    );
end

function obs = buildObsVec(eskf, vibLevel, accelVar, mblErr)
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

function saveAppOutputFigure(plotPath, dmodel, enuTrue, enuRl, enuDr, gpsLla, refLla, evalOut, outStart, outEnd)
    outDir = fileparts(plotPath);
    if ~isfolder(outDir)
        mkdir(outDir);
    end

    validIdx = ~isnan(gpsLla(1, :));
    rEarth = 6371000.0;
    gpsNorth = deg2rad(gpsLla(1, validIdx) - refLla(1)) * rEarth;
    gpsEast = deg2rad(gpsLla(2, validIdx) - refLla(2)) * rEarth * cosd(refLla(1));
    gpsUp = gpsLla(3, validIdx) - refLla(3);

    fig = figure(Visible="off", Position=[80, 80, 1280, 820]);

    % Top-Left: 3D UAV Scenario Designer Scene + Flight Path
    subplot(2, 2, 1);
    hold on;
    for idx = 1:numel(dmodel.PolygonSpecifications)
        poly = dmodel.PolygonSpecifications(idx);
        pts = poly.CornerPoints;
        zTop = poly.ZLimits(2);
        patch(pts(:, 1), pts(:, 2), repmat(zTop, size(pts, 1), 1), ...
            [0.22, 0.65, 0.38], FaceAlpha=0.45, EdgeColor="none", HandleVisibility="off");
    end
    for idx = 1:numel(dmodel.CylinderSpecifications)
        cyl = dmodel.CylinderSpecifications(idx);
        [cx, cy, cz] = cylinder(cyl.Radius, 24);
        cx = cx + cyl.Center(1);
        cy = cy + cyl.Center(2);
        cz = cz * (cyl.ZLimits(2) - cyl.ZLimits(1)) + cyl.ZLimits(1);
        hv = "off";
        if idx == 1
            hv = "on";
        end
        surf(cx, cy, cz, FaceColor=[0.6, 0.65, 0.72], EdgeColor="none", ...
            FaceAlpha=0.55, HandleVisibility=hv);
    end
    plot3(enuTrue(1, :), enuTrue(2, :), enuTrue(3, :), "k-", LineWidth=2.0);
    plot3(enuRl(1, :), enuRl(2, :), enuRl(3, :), "b--", LineWidth=1.8);
    scatter3(gpsEast, gpsNorth, gpsUp, 14, [0.1, 0.65, 0.25], "filled");
    grid on;
    view(38, 28);
    xlabel("X East (m)");
    ylabel("Y North (m)");
    zlabel("Z Up (m)");
    title("UAV Scenario Designer 3D View + ESKF21+MBL+RL");
    legend("Obstacles", "True Path", "ESKF21+MBL+RL", "GPS Fixes", Location="best");

    % Top-Right: 2D Scenario Canvas (X East vs Y North)
    subplot(2, 2, 2);
    hold on;
    for idx = 1:numel(dmodel.PolygonSpecifications)
        pts = dmodel.PolygonSpecifications(idx).CornerPoints;
        patch(pts(:, 1), pts(:, 2), [0.22, 0.65, 0.38], FaceAlpha=0.35, ...
            EdgeColor="none", HandleVisibility="off");
    end
    thetaGrid = linspace(0.0, 2.0 * pi, 32);
    for idx = 1:numel(dmodel.CylinderSpecifications)
        cyl = dmodel.CylinderSpecifications(idx);
        px = cyl.Center(1) + cyl.Radius * cos(thetaGrid);
        py = cyl.Center(2) + cyl.Radius * sin(thetaGrid);
        patch(px, py, [0.6, 0.65, 0.72], FaceAlpha=0.45, EdgeColor="none", HandleVisibility="off");
    end
    plot(enuTrue(1, :), enuTrue(2, :), "k-", LineWidth=2.0);
    plot(enuRl(1, :), enuRl(2, :), "b--", LineWidth=1.6);
    plot(enuDr(1, :), enuDr(2, :), "r:", LineWidth=1.2);
    scatter(gpsEast, gpsNorth, 14, [0.1, 0.65, 0.25], "filled");
    grid on;
    axis equal;
    xlabel("X East (m)");
    ylabel("Y North (m)");
    title("UAV Scenario Canvas (2D Horizontal Track)");
    legend("True Path", "ESKF21+MBL+RL", "Dead Reckon", "GPS Fixes", Location="best");

    % Bottom-Left: Altitude Profile & Outage Window
    subplot(2, 2, 3);
    plot(evalOut.tVec, enuTrue(3, :), "k-", LineWidth=2.0);
    hold on;
    plot(evalOut.tVec, enuRl(3, :), "b--", LineWidth=1.6);
    xline(outStart, "--r", "GPS Outage Start");
    xline(outEnd, "--g", "GPS Recovery");
    grid on;
    xlabel("Simulation Time (s)");
    ylabel("Altitude Z Up (m)");
    title("Altitude Tracking Through GPS Outage");
    legend("Truth", "ESKF21+MBL+RL", Location="best");

    % Bottom-Right: Position Error vs Time
    subplot(2, 2, 4);
    plot(evalOut.tVec, evalOut.errDr, "r:", LineWidth=1.4);
    hold on;
    plot(evalOut.tVec, evalOut.errBase, "m--", LineWidth=1.3);
    plot(evalOut.tVec, evalOut.errRl, "b-", LineWidth=1.8);
    grid on;
    xlabel("Simulation Time (s)");
    ylabel("3D Position Error (m)");
    title(sprintf("RMSE: DR=%.2fm | Base=%.2fm | MBL+RL=%.2fm", ...
        evalOut.drRmse, evalOut.baseRmse, evalOut.rlRmse));
    legend("Dead Reckon", "Base ESKF21", "ESKF21+MBL+RL", Location="best");

    saveas(fig, plotPath);
    close(fig);
end

function saveSummaryJson(summaryPath, report)
    outDir = fileparts(summaryPath);
    if ~isfolder(outDir)
        mkdir(outDir);
    end
    jsonTxt = jsonencode(report, PrettyPrint=true);
    fid = fopen(summaryPath, "w");
    assert(fid > 0, "Could not open JSON output file.");
    fprintf(fid, "%s\n", jsonTxt);
    fclose(fid);
end

function eul = quatToEulLocal(q)
    q = q / norm(q);
    w = q(1);
    x = q(2);
    y = q(3);
    z = q(4);
    r = atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y));
    p = asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))));
    yaw = atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
    eul = [r; p; yaw];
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
