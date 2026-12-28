function state = eskf21Init(noiseCfg)
% eskf21Init Initialize a 21-state Square-Root Error-State Kalman Filter.
%   state = eskf21Init(noiseCfg) creates the nominal 21-element state vector,
%   20x20 upper-triangular Cholesky covariance factor U, and process noise Q.

    arguments
        noiseCfg (1, 1) struct = defaultNoiseCfg()
    end

    state = struct();
    state.noise = noiseCfg;
    state.x = zeros(21, 1);
    state.x(7) = 1.0;

    pInit = diag([ ...
        1.0, 1.0, 1.0, ...
        0.25, 0.25, 0.25, ...
        0.04, 0.04, 0.04, ...
        0.05, 0.05, 0.05, ...
        0.005, 0.005, 0.005, ...
        4.0, 1.0e4, 100.0, 10.0, 10.0 ...
    ]);
    state.U = chol(pInit, "upper");

    qBase = zeros(20, 20);
    sa = noiseCfg.accelStd^2;
    sg = noiseCfg.gyroStd^2;
    sab = max(2.0 * noiseCfg.accelBiasStd^2 / max(noiseCfg.accelBiasTau, 1.0), ...
        0.25 * noiseCfg.accelBiasStd^2);
    sgb = max(2.0 * noiseCfg.gyroBiasStd^2 / max(noiseCfg.gyroBiasTau, 1.0), ...
        0.25 * noiseCfg.gyroBiasStd^2);

    qBase(1:3, 1:3) = eye(3) * 1.0e-4;
    qBase(4:6, 4:6) = eye(3) * sa;
    qBase(7:9, 7:9) = eye(3) * sg;
    qBase(10:12, 10:12) = eye(3) * sab;
    qBase(13:15, 13:15) = eye(3) * sgb;
    qBase(16, 16) = 0.01^2;
    qBase(17, 17) = 0.1^2;
    qBase(18, 18) = 0.3^2;
    qBase(19:20, 19:20) = eye(2) * 0.5^2;

    state.qBase = qBase;
    state.Q = qBase;
    state.vibrationScale = 1.0;
    state.qVelScale = 1.0;
    state.qAttScale = 1.0;
    state.rBaroScale = 1.0;
    state.rMagScale = 1.0;
    state.rGpsScale = 1.0;

    state.calibratedMagNorm = 0.5;
    state.magRejectUntil = 0.0;
    state.magGoodCount = 0;
    state.gpsOrigin = struct("isSet", false, "lat", 0.0, "lon", 0.0, "alt", 0.0);
    state.stepCount = 0;
    state.initialized = true;
    state.nisEma = struct("baro", 1.0, "mag", 1.0, "gps", 1.0);
end

function cfg = defaultNoiseCfg()
    cfg = struct( ...
        "accelStd", 0.05, ...
        "accelBiasStd", 0.02, ...
        "accelBiasTau", 300.0, ...
        "gyroStd", 0.005, ...
        "gyroBiasStd", 0.001, ...
        "gyroBiasTau", 300.0, ...
        "baroStd", 0.30, ...
        "magStd", 0.02, ...
        "gpsPosStd", 1.50, ...
        "flowStd", 0.25 ...
    );
end
