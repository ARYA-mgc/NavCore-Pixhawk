function simData = buildUavScenarioSim(opts)
% buildUavScenarioSim Generate UAV Toolbox scenario ground truth and MEMS sensor streams.
%   simData = buildUavScenarioSim(opts) builds a UAV Toolbox uavScenario with
%   uavPlatform, waypointTrajectory, uavSensor(gpsSensor), and imuSensor in NED.

    arguments
        opts.TrajectoryType (1, 1) string = "figure8"
        opts.SampleRateHz (1, 1) double = 50.0
        opts.DurationS (1, 1) double = 20.0
        opts.GpsOutageStartS (1, 1) double = 8.0
        opts.GpsOutageEndS (1, 1) double = 13.0
        opts.VibBurstStartS (1, 1) double = 11.0
        opts.VibBurstEndS (1, 1) double = 15.0
        opts.Seed (1, 1) double = 42
    end

    rng(opts.Seed);
    fs = opts.SampleRateHz;
    dt = 1.0 / fs;
    refLla = [13.0827, 80.2707, 50.0];

    [waypoints, toa] = makeTrajectoryWaypoints(opts.TrajectoryType, opts.DurationS);
    [scenario, plat, gpsUavSensor] = createConfiguredScenario(refLla, fs, opts.DurationS, waypoints, toa);
    [designScenario, ~, ~] = createConfiguredScenario(refLla, fs, opts.DurationS, waypoints, toa);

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

    setup(scenario);
    nSteps = floor(opts.DurationS * fs) + 1;
    tVec = (0:(nSteps - 1)) * dt;

    posTrue = zeros(3, nSteps);
    velTrue = zeros(3, nSteps);
    accTrue = zeros(3, nSteps);
    quatTrue = zeros(4, nSteps);
    eulTrue = zeros(3, nSteps);
    angVelTrue = zeros(3, nSteps);

    accelImuTool = zeros(3, nSteps);
    accelAerospace = zeros(3, nSteps);
    gyroMeas = zeros(3, nSteps);
    magMeas = zeros(3, nSteps);
    gpsLla = nan(3, nSteps);
    gpsVel = nan(3, nSteps);
    gpsValid = false(1, nSteps);
    baroNed = zeros(1, nSteps);
    vibProfile = zeros(1, nSteps);

    for k = 1:nSteps
        motion = read(plat);
        [isGpsUpd, ~, lla, gVel] = read(gpsUavSensor);

        posTrue(:, k) = motion(1:3)';
        velTrue(:, k) = motion(4:6)';
        accTrue(:, k) = motion(7:9)';
        qRow = motion(10:13);
        quatTrue(:, k) = qRow';
        angVelTrue(:, k) = motion(14:16)';
        eulTrue(:, k) = quatToEulLocal(quatTrue(:, k));

        [aImu, gImu, mImu] = imuModel(motion(7:9), motion(14:16), quaternion(qRow));

        vibExtra = 0.0;
        if tVec(k) >= opts.VibBurstStartS && tVec(k) <= opts.VibBurstEndS
            vibExtra = 0.35;
        end
        vibProfile(k) = vibExtra;

        aImuNoisy = aImu' + vibExtra * randn(3, 1);
        gImuNoisy = gImu' + 0.02 * vibExtra * randn(3, 1);

        % MATLAB imuSensor NED outputs +9.81 m/s^2 upward reaction at rest;
        % NavCore/ArduPilot aerospace body specific force uses -9.80665 at rest.
        accelImuTool(:, k) = aImuNoisy;
        accelAerospace(:, k) = -aImuNoisy;
        gyroMeas(:, k) = gImuNoisy;
        magMeas(:, k) = mImu' / max(norm(mImu), 1.0e-6) * 0.5;
        baroNed(k) = posTrue(3, k) + 0.20 * randn();

        inOutage = (tVec(k) >= opts.GpsOutageStartS && tVec(k) <= opts.GpsOutageEndS);
        if isGpsUpd && ~inOutage
            gpsLla(:, k) = lla';
            gpsVel(:, k) = gVel';
            gpsValid(k) = true;
        end

        if k < nSteps
            advance(scenario);
            updateSensors(scenario);
        end
    end

    sensorTimetable = timetable( ...
        seconds(tVec'), ...
        posTrue', ...
        velTrue', ...
        accelAerospace', ...
        gyroMeas', ...
        baroNed', ...
        VariableNames=["PosTrue", "VelTrue", "AccelAero", "GyroMeas", "BaroNed"] ...
    );

    simData = struct( ...
        "scenario", scenario, ...
        "designScenario", designScenario, ...
        "refLla", refLla, ...
        "fs", fs, ...
        "dt", dt, ...
        "tVec", tVec, ...
        "posTrue", posTrue, ...
        "velTrue", velTrue, ...
        "accTrue", accTrue, ...
        "quatTrue", quatTrue, ...
        "eulTrue", eulTrue, ...
        "angVelTrue", angVelTrue, ...
        "accelImuTool", accelImuTool, ...
        "accelAerospace", accelAerospace, ...
        "gyroMeas", gyroMeas, ...
        "magMeas", magMeas, ...
        "baroNed", baroNed, ...
        "gpsLla", gpsLla, ...
        "gpsVel", gpsVel, ...
        "gpsValid", gpsValid, ...
        "vibProfile", vibProfile, ...
        "sensorTimetable", sensorTimetable ...
    );
end

function [waypoints, toa] = makeTrajectoryWaypoints(trajType, durationS)
    switch trajType
        case "square"
            waypoints = [ ...
                0, 0, -5; ...
                20, 0, -10; ...
                20, 20, -12; ...
                0, 20, -10; ...
                0, 0, -8 ...
            ];
            toa = linspace(0.0, durationS, size(waypoints, 1))';
        case "spiral"
            tGrid = linspace(0.0, 2.0 * pi, 9)';
            waypoints = [ ...
                12.0 * sin(tGrid), ...
                12.0 * (1.0 - cos(tGrid)), ...
                -5.0 - 8.0 * (tGrid / (2.0 * pi)) ...
            ];
            toa = linspace(0.0, durationS, size(waypoints, 1))';
        otherwise
            waypoints = [ ...
                0, 0, -6; ...
                15, 10, -10; ...
                30, 0, -12; ...
                15, -10, -10; ...
                0, 0, -8 ...
            ];
            toa = linspace(0.0, durationS, size(waypoints, 1))';
    end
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

function [scn, plat, gpsUavSensor] = createConfiguredScenario(refLla, fs, durationS, waypoints, toa)
    traj = waypointTrajectory(waypoints, TimeOfArrival=toa, SampleRate=fs);
    scn = uavScenario(UpdateRate=fs, StopTime=durationS, ReferenceLocation=refLla);

    % Launch pad and urban cylindrical obstacles in ENU scene coordinates
    addMesh(scn, "polygon", {[-4.0, -4.0; 4.0, -4.0; 4.0, 4.0; -4.0, 4.0], [0.0, 0.3]}, [0.22, 0.65, 0.38]);
    addMesh(scn, "cylinder", {[16.0, 12.0, 2.2], [0.0, 14.0]}, [0.52, 0.56, 0.62]);
    addMesh(scn, "cylinder", {[16.0, -12.0, 2.0], [0.0, 12.0]}, [0.52, 0.56, 0.62]);
    addMesh(scn, "cylinder", {[-8.0, 6.0, 1.8], [0.0, 10.0]}, [0.52, 0.56, 0.62]);
    addMesh(scn, "cylinder", {[36.0, 0.0, 2.4], [0.0, 15.0]}, [0.52, 0.56, 0.62]);

    plat = uavPlatform("NavCoreUAV", scn, Trajectory=traj, ReferenceFrame="NED");
    updateMesh(plat, "quadrotor", {1.2}, [0.1, 0.45, 0.85], eye(4));

    gpsModel = gpsSensor( ...
        UpdateRate=5.0, ...
        ReferenceLocation=refLla, ...
        HorizontalPositionAccuracy=1.2, ...
        VerticalPositionAccuracy=2.2, ...
        VelocityAccuracy=0.1 ...
    );
    gpsUavSensor = uavSensor("GPS", plat, gpsModel);
    uavSensor("INS", plat, insSensor());
end
